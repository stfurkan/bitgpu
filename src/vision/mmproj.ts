// Reads a vision file (GGUF `mmproj`, the Qwen3-VL tower and projector PrismML ships next to
// the Bonsai 2 and 27B models) into GPU buffers. The file is streamed once: the header is
// parsed from the first bytes, then every tensor is cut out of the stream in file order, turned
// into the layout the kernels read, uploaded and dropped, so the page never holds more than one
// tensor (18 MB at most) besides the GPU copy.
import { fetchStream, lengthOf } from '../fetch'
import { OutOfData, parseHeader, type Header } from '../gguf-header'

/** A weight matrix on the GPU, in vit_linear's terms. */
export interface Lin {
  /** 0 = f32 bits, 1 = f16 pairs, 2 = int8 with a scale per 32 (GGUF Q8_0) */
  fmt: 0 | 1 | 2
  nIn: number
  nOut: number
  w: GPUBuffer
  /** fmt 2: [nOut, nIn / 32] f32 */
  sc: GPUBuffer | null
  bias: GPUBuffer
}
export interface Norm { gain: GPUBuffer; bias: GPUBuffer }
export interface VisionCfg {
  /** tower width */
  C: number
  blocks: number
  heads: number
  ffn: number
  patch: number
  merge: number
  /** side of the stored position grid (48) */
  side: number
  eps: number
  mean: number[]
  std: number[]
  /** width of an output row (the language model's hidden size) */
  proj: number
}
export interface VisionWeights {
  cfg: VisionCfg
  patch: Lin
  /** [side * side, C], on the CPU: resized per image */
  positions: Float32Array
  patchBias: Float32Array
  layers: Array<{ ln1: Norm; ln2: Norm; qkv: Lin; out: Lin; up: Lin; down: Lin }>
  postLn: Norm
  mm0: Lin
  mm2: Lin
  /** bytes held on the GPU */
  gpuBytes: number
  destroy(): void
}

const T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_BF16 = 30
const typeBytes = (type: number, n: number, name: string): number => {
  if (type === T_F32) return n * 4
  if (type === T_F16 || type === T_BF16) return n * 2
  if (type === T_Q8_0) {
    if (n % 32 !== 0) throw new Error(`bitgpu/vision: tensor ${name} is Q8_0 with ${n} values (not a multiple of 32)`)
    return (n / 32) * 34
  }
  throw new Error(`bitgpu/vision: tensor ${name} has GGUF type ${type}, which this reader does not handle`)
}

const F16 = new Float32Array(65536)
let f16Ready = false
function f16Table(): Float32Array {
  if (f16Ready) return F16
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023
    F16[h] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15))
  }
  f16Ready = true
  return F16
}

// (The two checks below are functions of their own: written inline in loadMmproj they made its
// streaming slower in most loads - Chrome 159, M1, the 2B vision file: about 1.1 s in place of
// 0.7 s - and as functions they do not.)

/** Counts, the position grid and the normalization: what the shape check leaves open and up
 *  to 0.30.0 ran as NaN or out-of-bounds reads (a tower of no blocks, a negative head count or
 *  patch size, a position table that is not side x side rows of the width, fewer than three
 *  means, a zero deviation). */
function checkTower(cfg: VisionCfg, posDims: number[]): void {
  const okStats = (a: number[]): boolean => a.length >= 3 && a.slice(0, 3).every(Number.isFinite)
  if (![cfg.C, cfg.heads, cfg.blocks, cfg.patch, cfg.ffn, cfg.proj].every((v) => Number.isSafeInteger(v) && v > 0) || posDims.length !== 2 || posDims[0] !== cfg.C || cfg.side * cfg.side !== posDims[1]
    || !okStats(cfg.mean) || !okStats(cfg.std) || cfg.std.slice(0, 3).includes(0) || !Number.isFinite(cfg.eps))
    throw new Error(`bitgpu/vision: unsupported tower description (width ${cfg.C}, ${cfg.heads} heads, ${cfg.blocks} blocks, patch ${cfg.patch}, positions [${posDims}], mean [${cfg.mean}], std [${cfg.std}], eps ${cfg.eps})`)
}

/** Before anything is read: no tensor larger than a GPU buffer can be (up to 0.30.0 a hostile
 *  size was allocated as it streamed in), and no two overlapping (the second was cut from before
 *  the chunk it starts in: bytes from the chunk's end, silently). `order` is sorted by offset. */
function checkLayout(order: Array<{ name: string; off: number; size: number }>, maxBytes: number): void {
  for (let i = 0, end = 0; i < order.length; end = order[i].off + order[i].size, i++)
    if (!(order[i].size <= maxBytes) || order[i].off < end) throw new Error(`bitgpu/vision: tensor ${order[i].name} (${order[i].size} bytes at ${order[i].off}) ${order[i].off < end ? 'overlaps the one before it' : `is larger than a GPU buffer can be (${maxBytes} bytes)`}`)
}

export interface MmprojLoadOptions {
  fetchStream?: (url: string) => Promise<ReadableStream<Uint8Array>>
  onProgress?: (loaded: number, total: number) => void
  signal?: AbortSignal
}

export async function loadMmproj(device: GPUDevice, url: string, opts: MmprojLoadOptions = {}): Promise<VisionWeights> {
  let total = 0
  let stream: ReadableStream<Uint8Array>
  if (opts.fetchStream) {
    stream = await opts.fetchStream(url)
    total = lengthOf(stream) // known when the override records it (bitgpu/cache does)
  } else ({ stream, total } = await fetchStream(url, 'bitgpu/vision', { signal: opts.signal }))
  const reader = stream.getReader()
  const made: GPUBuffer[] = []
  let gpuBytes = 0
  // Each buffer is made inside its own error scope, closed in the same call: a scope left open
  // across an await would interleave with the scopes the engine pushes on this device.
  const scopes: Promise<GPUError | null>[] = []
  const gpu = (bytes: Uint8Array | Float32Array): GPUBuffer => {
    const size = Math.ceil(bytes.byteLength / 4) * 4
    device.pushErrorScope('out-of-memory')
    let b: GPUBuffer
    try {
      b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mappedAtCreation: true })
      made.push(b) // (before the mapping, which can throw: then destroy() still frees it)
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength))
      b.unmap()
    } finally {
      scopes.push(device.popErrorScope())
    }
    gpuBytes += size
    return b
  }
  const destroy = (): void => { for (const b of made) b.destroy() }
  try {
    // ---- header: grow a prefix until it parses ----
    // Chunks are kept as they arrive and joined, and the header parsed again, only once the
    // prefix has doubled since the last try (as fromGguf grows its ranges): linear in the
    // header size, where joining and parsing at every network chunk was quadratic.
    let have = new Uint8Array(0)
    let parts: Uint8Array[] = []
    let seen = 0
    let tryAt = 0 // parse when this many bytes are in
    let h: Header | null = null
    for (;;) {
      const { done, value } = await reader.read()
      if (done) throw new Error(`bitgpu/vision: ${url} ends inside its header`)
      parts.push(value)
      seen += value.byteLength
      opts.onProgress?.(seen, total)
      if (opts.signal?.aborted) throw new DOMException('aborted', 'AbortError')
      if (seen < tryAt) continue
      if (parts.length > 1) {
        have = new Uint8Array(seen)
        let at = 0
        for (const x of parts) {
          have.set(x, at)
          at += x.byteLength
        }
      } else have = new Uint8Array(parts[0]) // an exactly-sized buffer of its own
      parts = [have]
      try {
        h = parseHeader(have.buffer as ArrayBuffer)
        break
      } catch (e) {
        if (!(e instanceof OutOfData)) throw e
        if (seen > 64 << 20) throw new Error('bitgpu/vision: GGUF header over 64 MiB')
        tryAt = Math.min(seen * 2, (64 << 20) + 1) // the last try at just over the cap
      }
    }
    const meta = h.meta
    const M = (k: string): unknown => {
      if (meta[k] === undefined) throw new Error(`bitgpu/vision: the file has no ${k}`)
      return meta[k]
    }
    if (meta['general.architecture'] !== 'clip' || meta['clip.projector_type'] !== 'qwen3vl_merger')
      throw new Error(`bitgpu/vision: not a Qwen3-VL vision file (architecture '${meta['general.architecture']}', projector '${meta['clip.projector_type']}')`)
    if ((meta['clip.vision.is_deepstack_layers'] as boolean[] | undefined)?.some(Boolean)) throw new Error('bitgpu/vision: towers with deepstack layers are not supported')
    if (meta['clip.use_gelu'] !== true) throw new Error('bitgpu/vision: only GELU towers are supported')
    const C = Number(M('clip.vision.embedding_length'))
    const posDims = h.tensors['v.position_embd.weight']?.dims
    if (!posDims) throw new Error('bitgpu/vision: the file has no v.position_embd.weight')
    const cfg: VisionCfg = {
      C,
      blocks: Number(M('clip.vision.block_count')),
      heads: Number(M('clip.vision.attention.head_count')),
      ffn: Number(M('clip.vision.feed_forward_length')),
      patch: Number(M('clip.vision.patch_size')),
      merge: Number(meta['clip.vision.spatial_merge_size'] ?? 2),
      side: Math.round(Math.sqrt(posDims[1])),
      eps: Number(M('clip.vision.attention.layer_norm_epsilon')),
      mean: (M('clip.vision.image_mean') as number[]).map(Number),
      std: (M('clip.vision.image_std') as number[]).map(Number),
      proj: Number(M('clip.vision.projection_dim')),
    }
    if (C % 32 !== 0 || (C / cfg.heads) % 8 !== 0 || C / cfg.heads > 72 || cfg.merge !== 2) throw new Error(`bitgpu/vision: unsupported tower shape (width ${C}, ${cfg.heads} heads, merge ${cfg.merge})`)
    checkTower(cfg, posDims)

    // ---- tensors, in file order ----
    const order = Object.entries(h.tensors)
      .map(([name, t]) => ({ name, dims: t.dims, type: t.type, off: h!.dataStart + t.off, size: typeBytes(t.type, t.dims.reduce((a, b) => a * b, 1), name) }))
      .sort((a, b) => a.off - b.off)
    checkLayout(order, Number(device.limits.maxBufferSize))
    const cpu = new Map<string, Float32Array>() // small f32 tensors kept by name
    const mats = new Map<string, { fmt: 0 | 1 | 2; nIn: number; nOut: number; w: GPUBuffer; sc: GPUBuffer | null }>()
    const place = (t: (typeof order)[number], bytes: Uint8Array): void => {
      const isMat = t.name.endsWith('.weight') && t.dims.length === 2 && t.name !== 'v.position_embd.weight'
      if (!isMat) {
        if (t.type !== T_F32) throw new Error(`bitgpu/vision: ${t.name} must be F32`)
        cpu.set(t.name, new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)))
        return
      }
      const [nIn, nOut] = t.dims
      if (t.type === T_Q8_0) {
        if (nIn % 32 !== 0) throw new Error(`bitgpu/vision: ${t.name} is Q8_0 with rows of ${nIn} (not a multiple of 32)`)
        const nb = (nIn * nOut) / 32
        const q = new Uint8Array(nIn * nOut)
        const sc = new Float32Array(nb)
        const tab = f16Table()
        for (let b = 0, s = 0; b < nb; b++, s += 34) {
          sc[b] = tab[bytes[s] | (bytes[s + 1] << 8)]
          q.set(bytes.subarray(s + 2, s + 34), b * 32)
        }
        mats.set(t.name, { fmt: 2, nIn, nOut, w: gpu(q), sc: gpu(sc) })
      } else if (t.type === T_F16) {
        if (nIn % 4 !== 0) throw new Error(`bitgpu/vision: ${t.name} has rows of ${nIn} (not a multiple of 4)`)
        mats.set(t.name, { fmt: 1, nIn, nOut, w: gpu(bytes), sc: null })
      } else if (t.type === T_F32) {
        mats.set(t.name, { fmt: 0, nIn, nOut, w: gpu(bytes), sc: null })
      } else throw new Error(`bitgpu/vision: ${t.name} is stored as BF16; use the model's mmproj-Q8_0 file`)
    }
    let filePos = have.byteLength // bytes of the file consumed so far
    let chunk: Uint8Array = have // unconsumed tail starts at chunkOff
    let chunkStart = 0 // file offset of chunk[0]
    have = new Uint8Array(0)
    for (const t of order) {
      const buf = new Uint8Array(t.size)
      let filled = 0
      while (filled < t.size) {
        const want = t.off + filled // file offset needed next
        if (want >= chunkStart + chunk.byteLength) {
          const { done, value } = await reader.read()
          if (done) throw new Error(`bitgpu/vision: ${url} ends inside tensor ${t.name}`)
          chunkStart = filePos
          chunk = value
          filePos += value.byteLength
          opts.onProgress?.(filePos, total)
          if (opts.signal?.aborted) throw new DOMException('aborted', 'AbortError')
          continue
        }
        const at = want - chunkStart
        const take = Math.min(chunk.byteLength - at, t.size - filled)
        buf.set(chunk.subarray(at, at + take), filled)
        filled += take
      }
      place(t, buf)
    }
    // Read on to the end of the stream before letting go (at most 1 MiB more; the last tensor
    // normally ends the file, a writer may pad it to the alignment): bitgpu/cache stores a file
    // only once every byte of it has gone through, and it commits the entry before it hands out
    // the last byte, so after this read a cached vision file is stored, padding or not.
    for (let extra = 0; extra < 1 << 20; ) {
      const { done, value } = await reader.read()
      if (done) break
      filePos += value.byteLength
      extra += value.byteLength
      opts.onProgress?.(filePos, total)
    }
    reader.cancel().catch(() => {})

    const need = <T>(m: Map<string, T>, k: string): T => {
      const v = m.get(k)
      if (v === undefined) throw new Error(`bitgpu/vision: the file has no ${k}`)
      return v
    }
    // a vector the kernels read `n` values of (a shorter one was read past its end)
    const vec = (k: string, n: number): Float32Array => {
      const v = need(cpu, k)
      if (v.length < n) throw new Error(`bitgpu/vision: ${k} has ${v.length} values, expected ${n}`)
      return v
    }
    const lin = (name: string, nIn: number, nOut: number): Lin => {
      const m = need(mats, `${name}.weight`)
      if (m.nIn !== nIn || m.nOut !== nOut) throw new Error(`bitgpu/vision: ${name}.weight is [${m.nIn}, ${m.nOut}], expected [${nIn}, ${nOut}]`)
      return { ...m, bias: gpu(vec(`${name}.bias`, nOut)) }
    }
    const norm = (name: string): Norm => ({ gain: gpu(vec(`${name}.weight`, C)), bias: gpu(vec(`${name}.bias`, C)) })
    // patch embedding: the two kernels of the (temporal) convolution see the same still image,
    // so their sum is the kernel; as a matrix [C, 3 * patch * patch]
    const k0 = need(cpu, 'v.patch_embd.weight'), k1 = need(cpu, 'v.patch_embd.weight.1')
    const pin = 3 * cfg.patch * cfg.patch
    if (k0.length !== C * pin || k1.length !== k0.length) throw new Error('bitgpu/vision: unexpected patch embedding shape')
    const ksum = new Float32Array(k0.length)
    for (let i = 0; i < ksum.length; i++) ksum[i] = k0[i] + k1[i]
    const zero = gpu(new Float32Array(C))
    const layers = []
    for (let i = 0; i < cfg.blocks; i++) {
      const p = `v.blk.${i}`
      layers.push({ ln1: norm(`${p}.ln1`), ln2: norm(`${p}.ln2`), qkv: lin(`${p}.attn_qkv`, C, 3 * C), out: lin(`${p}.attn_out`, C, C), up: lin(`${p}.ffn_up`, C, cfg.ffn), down: lin(`${p}.ffn_down`, cfg.ffn, C) })
    }
    const w: VisionWeights = {
      cfg,
      patch: { fmt: 0, nIn: pin, nOut: C, w: gpu(ksum), sc: null, bias: zero },
      positions: need(cpu, 'v.position_embd.weight'),
      patchBias: vec('v.patch_embd.bias', C),
      layers,
      postLn: norm('v.post_ln'),
      mm0: lin('mm.0', 4 * C, 4 * C),
      mm2: lin('mm.2', 4 * C, cfg.proj),
      gpuBytes,
      destroy,
    }
    if ((await Promise.all(scopes)).some(Boolean)) throw new Error('bitgpu/vision: GPU out of memory while loading the vision file')
    return w
  } catch (e) {
    reader.cancel().catch(() => {})
    await Promise.allSettled(scopes)
    destroy()
    throw e instanceof RangeError ? new Error(`bitgpu/vision: GPU out of memory while loading the vision file (${e.message})`) : e
  }
}
