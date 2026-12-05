// Model loading: the manifest contract, the device-limit plan, and the streaming weight loader
// that turns the data file into GPU buffers. Nothing here runs a kernel.
//
//   checkManifest       refuse manifests the kernels cannot run; resolve Q1_0 regions
//   signTables          the byte -> sign-bits table and the two weight values, from luts.tgt2
//   planWeights         every weight buffer's size, before the device exists (limits negotiation)
//   createWeightLoader  create the weight buffers and stream the data file into them
import type { EngineOptions, Manifest, ManifestArch, ManifestRef as Ref, ManifestTensor } from './types'

export interface GpuWeight {
  buf?: GPUBuffer
  sign?: GPUBuffer
  scales?: GPUBuffer
  N?: number
  K?: number
  nb?: number
  N0?: number
  N1?: number
  N2?: number
  /** 1-bit head dequant: a 0 bit is `lo`, a 1 bit is `hi` (see matmul_b1_sg.wgsl) */
  lo?: number
  hi?: number
}

type TypedArrayCtor = Float32ArrayConstructor | Uint8ArrayConstructor | Uint16ArrayConstructor
const VIEW: Record<string, TypedArrayCtor> = { FLOAT: Float32Array, UINT8: Uint8Array, FLOAT16: Uint16Array }
/** Synthesize f32 rope tables ([positions, head_dim/2]) from arch.rope for manifests without
 *  baked caches (v2/GGUF). Plain rope or YaRN (transformers formula: beta_fast 32, beta_slow 1,
 *  mscale = 0.1*ln(factor)+1). Angles accumulate in f64 and round once to f32 per entry -
 *  tools/reference.py implements the identical recipe for fixture generation. */
export function synthRope(A: { head_dim: number; rope?: { rope_theta: number; rope_type?: string; factor?: number; original_max_position_embeddings?: number } }, positions: number, rotaryDim = A.head_dim): [Float32Array, Float32Array] {
  const half = rotaryDim / 2
  const rope = A.rope!
  const base = rope.rope_theta
  const factor = rope.rope_type === 'yarn' ? (rope.factor ?? 1) : 1
  const inv = new Float64Array(half)
  // YaRN ramp bounds (only used when factor > 1): dims below lo keep the original
  // frequencies (extrapolation), dims above hi interpolate by 1/factor, between them blends.
  const orig = rope.original_max_position_embeddings ?? 0
  const lo = factor === 1 ? 0 : Math.max(0, Math.floor((rotaryDim * Math.log(orig / (32 * 2 * Math.PI))) / (2 * Math.log(base))))
  const hi = factor === 1 ? 0 : Math.min(half - 1, Math.ceil((rotaryDim * Math.log(orig / (2 * Math.PI))) / (2 * Math.log(base))))
  for (let j = 0; j < half; j++) {
    const pf = base ** ((2 * j) / rotaryDim)
    if (factor === 1) {
      inv[j] = 1 / pf
      continue
    }
    const ramp = Math.min(1, Math.max(0, (j - lo) / (hi - lo)))
    inv[j] = (1 / (factor * pf)) * ramp + (1 / pf) * (1 - ramp)
  }
  const mscale = factor === 1 ? 1 : Math.fround(0.1 * Math.log(factor) + 1)
  const cos = new Float32Array(positions * half)
  const sin = new Float32Array(positions * half)
  for (let p = 0; p < positions; p++)
    for (let j = 0; j < half; j++) {
      const a = p * inv[j]
      cos[p * half + j] = Math.fround(Math.cos(a) * mscale)
      sin[p * half + j] = Math.fround(Math.sin(a) * mscale)
    }
  return [cos, sin]
}

export const finalNormName = (A: ManifestArch): string => `layers.${A.layers}.final_norm_layernorm`

/** Validate a manifest against what the kernels implement, and resolve each 1-bit tensor's Q1_0
 *  region into the weight/scales refs of the two GPU buffers it demuxes into (in place). */
export function checkManifest(manifest: Manifest): void {
  const A = manifest.arch
  const T = manifest.tensors
  // Fail loud on manifests the kernels cannot run, instead of producing silent garbage: the WGSL
  // assumes silu activation, head_dim <= 128 (per-thread register arrays), and 128-wide scale blocks.
  const FINAL_NORM = `layers.${A.layers}.final_norm_layernorm`
  if (A.act !== 'silu') throw new Error(`bitgpu: unsupported activation '${A.act}' (kernels implement silu/SwiGLU)`)
  // Dense models use the register-array attention kernels (head_dim <= 128); the qwen3_5 hybrid
  // uses the online-softmax attention kernel, which streams keys and allows head_dim up to 256.
  if (A.head_dim > (A.hybrid ? 256 : 128)) throw new Error(`bitgpu: unsupported head_dim ${A.head_dim}`)
  if (A.heads % A.kv_heads !== 0) throw new Error(`bitgpu: heads ${A.heads} not divisible by kv_heads ${A.kv_heads} (GQA kernels assume an integer group size)`)
  if (!T[FINAL_NORM]) throw new Error(`bitgpu: manifest is missing the final norm tensor '${FINAL_NORM}'`)
  // Version 2 is the GGUF-derived manifest (bitgpu/gguf, npm run convert:gguf). Version 1 was
  // the ONNX-derived planar layout, removed in 0.20.0.
  if (manifest.version !== 2)
    throw new Error(
      manifest.version === 1 || manifest.version === undefined
        ? 'bitgpu: this is an ONNX-derived (version 1) manifest, which bitgpu no longer reads (removed in 0.20.0). Load the GGUF instead: fromGguf() from bitgpu/gguf, or a manifest written by `npm run convert:gguf`'
        : `bitgpu: unsupported manifest version ${manifest.version} (this engine reads version 2)`,
    )
  // RoPE tables are synthesized at load from arch.rope; manifests bake none.
  if (!(A.rope && A.rope.rope_theta)) throw new Error('bitgpu: manifest is missing the arch.rope parameters')
  for (const [name, t] of Object.entries(T)) {
    if (t.block !== undefined && t.block !== 128) throw new Error(`bitgpu: tensor ${name} has block ${t.block} (kernels assume 128)`)
    if (t.kind === 'f32') continue
    // Every 1-bit tensor is a GGUF Q1_0 region. Keep the raw interleaved region aside (q1_0)
    // and synthesize weight/scales refs carrying the byte lengths of the two GPU buffers it
    // demuxes into, so the size computations below (limits, buffer creation, fusion) work on
    // buffer sizes. The streaming loader splits the region into both sinks in-flight (wireQ10).
    if (t.container !== 'q1_0') throw new Error(`bitgpu: tensor ${name} has ${t.container === undefined ? 'no container' : `unknown container '${t.container}'`} (1-bit tensors must be GGUF 'q1_0' regions)`)
    const N = t.N ?? t.rows
    const K = t.K ?? t.cols
    if (!N || !K || K % 128 !== 0) throw new Error(`bitgpu: tensor ${name}: q1_0 container needs N/K (or rows/cols) with K a multiple of 128`)
    const r = t.weight
    if (!r || r.src !== 'data' || r.len !== N * (K / 128) * 18)
      throw new Error(`bitgpu: tensor ${name}: q1_0 region is ${r?.len} bytes in '${r?.src}', expected ${N * (K / 128) * 18} in the data file`)
    t.q1_0 = r
    t.weight = { dtype: 'UINT8', src: r.src, off: r.off, len: N * (K / 8) }
    t.scales = { dtype: 'FLOAT16', src: r.src, off: r.off, len: N * (K / 128) * 2 } // kept as f16 on the GPU
  }
}

/** Reads aux-file refs (LUTs). `release()` drops the aux bytes once the weights are loaded. */
export function createAuxReader(auxIn: ArrayBuffer) {
  let aux = auxIn
  const readRef = (ref: Ref): Float32Array | Uint8Array | Uint16Array => {
    if (ref.src !== 'aux') throw new Error('bitgpu: internal - readRef reads aux-file refs; data-file tensors stream through routes')
    if (ref.off + ref.len > aux.byteLength)
      throw new Error(`bitgpu: tensor range ${ref.off}+${ref.len} exceeds the aux file (${aux.byteLength} bytes); the download is truncated or the manifest does not match it`)
    const V = VIEW[ref.dtype]!
    if (V === Uint8Array) return new Uint8Array(aux, ref.off, ref.len)
    const bpe = V.BYTES_PER_ELEMENT
    if (ref.off % bpe === 0) return new V(aux, ref.off, ref.len / bpe)
    return new V(aux.slice(ref.off, ref.off + ref.len))
  }
  const readU8 = (ref: Ref): Uint8Array => readRef(ref) as Uint8Array
  return { readRef, readU8, release: (): void => void (aux = null as unknown as ArrayBuffer) }
}

export interface SignTables {
  /** stored weight byte -> its eight sign bits */
  signTable: Uint8Array
  /** the 2-bit code a 0 bit / a 1 bit stands for */
  codeOf: number[]
  /** a stored byte already is its sign byte (the standard Q1_0 table) */
  signIdentity: boolean
}
export function signTables(manifest: Manifest, readU8: (ref: Ref) => Uint8Array): SignTables {
  if (manifest.luts.tgt2.src !== 'aux')
    throw new Error('bitgpu: luts.tgt2 must live in the aux file (the streaming loader needs it before the weights arrive)')
  // tgt2 expands a weight byte to eight 2-bit codes. Every kernel consumes the weights as 1 bit
  // each (the code's high bit), so the table must describe a 1-bit recipe: exactly one code value
  // per bit value. Derive the byte -> 8-sign-bits table and the two code values, and refuse a
  // table that carries more than one bit per weight instead of silently dropping the rest.
  const signTable = new Uint8Array(256)
  const codeOf = [-1, -1] // the 2-bit code a 0 bit / a 1 bit stands for
  {
    const tgt2 = readU8(manifest.luts.tgt2) // load-time only
    for (let b = 0; b < 256; b++) {
      let bits = 0
      for (let j = 0; j < 8; j++) {
        const code = (tgt2[2 * b + (j >> 2)] >> (2 * (j & 3))) & 3
        const bit = code >> 1
        if (codeOf[bit] < 0) codeOf[bit] = code
        else if (codeOf[bit] !== code) throw new Error('bitgpu: luts.tgt2 is not a 1-bit table (more than two distinct 2-bit codes); this engine runs 1-bit weights only')
        bits |= bit << j
      }
      signTable[b] = bits
    }
  }
  // Q1_0 weight bytes are already LSB-first sign bits with the standard table; then a stored
  // byte IS its sign byte and tables can be shared.
  const signIdentity = signTable.every((v, b) => v === b)
  return { signTable, codeOf, signIdentity }
}

  const sameRef = (a?: Ref, b?: Ref): boolean => !!a && !!b && a.src === b.src && a.off === b.off && a.len === b.len
// Tied lm_head: its weight and scale bytes are the embedding's. With identity sign bytes the
// embedding's GPU buffers already hold exactly what the head kernel reads, so the head binds
// them and owns no memory. (Tied tensors carry the same synthesized refs for the same region.)
export const isHeadShared = (T: Record<string, ManifestTensor>, signIdentity: boolean): boolean =>
  signIdentity && sameRef(T.lm_head?.weight, T.embed_tokens.weight) && sameRef(T.lm_head?.scales, T.embed_tokens.scales)
// embed zero-points: a synthesized constant table, one 4-bit value per block (2 blocks/byte)
const embZpBytes = (T: Record<string, ManifestTensor>): number => (T.embed_tokens.rows! * (T.embed_tokens.cols! / 128)) / 2

/** Size every weight buffer the loader will create: the largest single binding and the total. */
export function planWeights(manifest: Manifest, headShared: boolean): { needBind: number; weightBytes: number } {
  const A = manifest.arch
  const T = manifest.tensors
  let needBind = 0 // largest single storage buffer/binding the loader will create
  let weightBytes = 0 // total weight VRAM, for the OOM message
  const track = (bytes: number): void => {
    const b = (bytes + 3) & ~3 // gbuf pads to 4
    needBind = Math.max(needBind, b)
    weightBytes += b
  }
  for (const t of Object.values(T)) {
    if (t.kind === 'q2') {
      if (headShared) continue // bound to the embedding's buffers (tracked below)
      track(t.weight!.len) // 1 bit per weight
      track(t.scales!.len)
    } else if (t.kind === 'f32' && t.weight) track(t.weight.len)
  }
  const fusedLen = (names: string[], f: 'weight' | 'scales'): number => names.reduce((n, nm) => n + T[nm][f]!.len, 0)
  for (let li = 0; li < A.layers; li++) {
    let groups: string[][]
    if (A.hybrid) {
      // hybrid: no fusion; each projection is its own binding. Roles differ per layer type.
      const roles = A.hybrid.layer_types[li] === 'full'
        ? ['attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.o_proj']
        : ['linear.in_qkv', 'linear.z', 'linear.a', 'linear.b', 'linear.out_proj']
      groups = [...roles, 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'].map((s) => [`layers.${li}.${s}`])
    } else {
      groups = [
        [`layers.${li}.attn.q_proj`, `layers.${li}.attn.k_proj`, `layers.${li}.attn.v_proj`],
        [`layers.${li}.mlp.gate_proj`, `layers.${li}.mlp.up_proj`],
        [`layers.${li}.attn.o_proj`],
        [`layers.${li}.mlp.down_proj`],
      ]
    }
    for (const g of groups) {
      track(fusedLen(g, 'weight'))
      track(fusedLen(g, 'scales'))
    }
  }
  const embZpLen = embZpBytes(T)
  for (const r of [T.embed_tokens.weight!, T.embed_tokens.scales!, manifest.luts.tgt4]) track(r.len)
  track(embZpLen)
  return { needBind, weightBytes }
}

/** The data file as a byte stream (the engine's fetch options decide how it is obtained). */
export async function openDataStream(opts: EngineOptions, dataUrl: string): Promise<ReadableStream<Uint8Array>> {
  if (opts.fetchStream) return opts.fetchStream(dataUrl)
  if (opts.fetchArrayBuffer) return new Response(await opts.fetchArrayBuffer(dataUrl)).body as ReadableStream<Uint8Array>
  const res = await fetch(dataUrl)
  if (!res.ok) throw new Error(`bitgpu: fetch ${dataUrl} failed: HTTP ${res.status}`)
  return res.body ?? (new Response(await res.arrayBuffer()).body as ReadableStream<Uint8Array>)
}

/** Create every weight buffer and wire it to its byte range of the data file. `stream()` then
 *  runs the file through those routes in one sequential pass. */
export function createWeightLoader(device: GPUDevice, manifest: Manifest, readRef: (ref: Ref) => Float32Array | Uint8Array | Uint16Array, tables: SignTables, headShared: boolean) {
  const A = manifest.arch
  const T = manifest.tensors
  const { signTable, codeOf } = tables
  const S_ = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST
  const embZpLen = embZpBytes(T)
  // ---- streaming weight loader ----
  // Every data-file tensor is wired as a ROUTE: a byte range of the file feeding a GPU buffer
  // (optionally through a per-byte transform: the binary sign table) and/or a CPU array. The file then streams through the routes in ONE sequential
  // pass, so the ~290MB download never exists in memory at once. (The old path materialized the
  // whole file plus an expanded lm_head transient: a CPU peak that read as "loads fine, then the
  // OS kills the tab at the first keyboard" on phones.) aux-file refs are tiny and feed the same
  // sinks synchronously from the aux buffer at wiring time.
  interface Route { off: number; len: number; push: (b: Uint8Array) => void; finish: () => void }
  const routes: Route[] = []
  const gbuf = (len: number): GPUBuffer => device.createBuffer({ size: (len + 3) & ~3, usage: S_ | CD })
  const gpuSink = (buf: GPUBuffer, base: number): { push: (b: Uint8Array) => void; finish: () => void } => {
    let written = 0
    let carry = new Uint8Array(0) // writeBuffer needs 4-byte-aligned offsets/sizes; chunks split anywhere
    return {
      push(bytes: Uint8Array): void {
        let all = bytes
        if (carry.length) {
          all = new Uint8Array(carry.length + bytes.length)
          all.set(carry)
          all.set(bytes, carry.length)
        }
        const n = all.length & ~3
        if (n) device.queue.writeBuffer(buf, base + written, all, 0, n) // writeBuffer copies synchronously
        carry = all.subarray(n).slice()
        written += n
      },
      finish(): void {
        if (!carry.length) return
        const pad = new Uint8Array(4)
        pad.set(carry)
        device.queue.writeBuffer(buf, base + written, pad) // gbuf pads buffers to 4 bytes
        written += 4
        carry = new Uint8Array(0)
      },
    }
  }
  // Wire a ref to a sink: data-file refs register a stream route; aux refs feed the sink NOW.
  const wire = (ref: Ref, push: (b: Uint8Array) => void, finish: () => void): void => {
    if (ref.src === 'aux') {
      push(new Uint8Array(readRef(ref).buffer, ref.off, ref.len))
      finish()
    } else routes.push({ off: ref.off, len: ref.len, push, finish })
  }
  const wireRaw = (ref: Ref, buf: GPUBuffer, base = 0): void => {
    const s = gpuSink(buf, base)
    wire(ref, s.push, s.finish)
  }
  // Per-byte weight transform: stored byte -> its eight sign bits. With the standard table a
  // stored byte already is its sign byte, so the bytes pass straight through (a table pass over
  // every weight byte was a measurable part of the load).
  const xfSign = tables.signIdentity
    ? (push: (b: Uint8Array) => void): ((b: Uint8Array) => void) => push
    : (push: (b: Uint8Array) => void) =>
        (b: Uint8Array): void => {
          const o = new Uint8Array(b.length)
          for (let i = 0; i < b.length; i++) o[i] = signTable[b[i]]
          push(o)
        }
  // container 'q1_0' (GGUF): ONE region streams BOTH GPU buffers. Each 18-byte block is
  // [f16 scale][16 sign bytes]; the two scale bytes go to the scales sink UNCHANGED (the
  // kernels read the scales as packed f16, see scale_at in the matmul shaders) and the sign
  // bytes feed the weight sink. Block phase carries across pushed chunks, which split
  // anywhere - including mid-scale.
  const wireQ10 = (region: Ref, signPush: (b: Uint8Array) => void, signFinish: () => void, scalePush: (b: Uint8Array) => void, scaleFinish: () => void): void => {
    let phase = 0 // byte position inside the current 18-byte block
    const push = (b: Uint8Array): void => {
      const n = b.length
      const signs = new Uint8Array(n)
      const scales = new Uint8Array((n >> 3) + 4)
      let sn = 0
      let cn = 0
      let i = 0
      // This loop sees every weight byte of the model, so it is the CPU cost of a load from
      // disk or cache: finish the block a previous chunk left open byte by byte, copy whole
      // blocks with no per-byte branch (3x faster than the byte-wise state machine: 0.23 s vs
      // 0.72 s for the 1.7B on an M1, together with the table pass above), then start the
      // block this chunk leaves open.
      for (; i < n && phase !== 0; i++) {
        if (phase < 2) scales[cn++] = b[i]
        else signs[sn++] = b[i]
        phase = phase === 17 ? 0 : phase + 1
      }
      for (; i + 18 <= n; i += 18) {
        scales[cn] = b[i]
        scales[cn + 1] = b[i + 1]
        cn += 2
        for (let k = 2; k < 18; k++) signs[sn++] = b[i + k]
      }
      for (; i < n; i++) {
        // fewer than 18 bytes from a block start: the phase cannot wrap here
        if (phase < 2) scales[cn++] = b[i]
        else signs[sn++] = b[i]
        phase++
      }
      if (sn) signPush(signs.subarray(0, sn))
      if (cn) scalePush(scales.subarray(0, cn))
    }
    routes.push({ off: region.off, len: region.len, push, finish: () => { signFinish(); scaleFinish() } })
  }
  const W: Record<string, GpuWeight> = {}
  for (const [name, t] of Object.entries(T)) {
    if (t.kind === 'q2') {
      // The lm_head: 1 bit per weight on the GPU, in sign-byte layout (see matmul_b1_sg.wgsl).
      // A tied head's buffers are the embedding's and are attached once those exist (below).
      let sign: GPUBuffer | undefined
      let scales: GPUBuffer | undefined
      if (!headShared) {
        sign = gbuf(t.weight!.len)
        scales = gbuf(t.scales!.len)
        const ws = gpuSink(sign, 0)
        const ss = gpuSink(scales, 0)
        wireQ10(t.q1_0!, xfSign(ws.push), ws.finish, ss.push, ss.finish)
      }
      // A weight is (code - midpoint) for the 2-bit code its bit stands for; the 1-bit recipe's
      // midpoint is 2, so the two values are -1 and +1 with the standard table.
      const w: GpuWeight = { N: t.N!, K: t.K!, nb: t.K! / 128, sign, scales, lo: codeOf[0] - 2, hi: codeOf[1] - 2 }
      W[name] = w
    } else if (t.kind === 'f32' && t.weight) {
      const buf = gbuf(t.weight.len)
      wireRaw(t.weight, buf)
      W[name] = { buf }
    }
  }
  // fuse per-layer matmul weights: qkv (3), gate/up (2); o_proj + down_proj stay individual
  // (residual-folded). Fusion needs no CPU concat: each part streams into its fused-buffer slice.
  const fuse = (parts: ManifestTensor[]): { sign: GPUBuffer; scales: GPUBuffer } => {
    const sign = gbuf(parts.reduce((n, p) => n + p.weight!.len, 0))
    const scales = gbuf(parts.reduce((n, p) => n + p.scales!.len, 0))
    let so = 0
    let co = 0
    for (const p of parts) {
      // Each part streams into its own slice, and GPU writes start on 4-byte boundaries. Sign
      // slices are N*K/8 bytes (K is a multiple of 128) and scale slices 2 bytes per block, so
      // this only fails for a tensor with an odd number of scale blocks (odd N and odd K/128)
      // placed before another part - no known model has one.
      if ((so & 3) !== 0 || (co & 3) !== 0)
        throw new Error('bitgpu: a fused weight slice does not start on a 4-byte boundary (a fused tensor has an odd number of scale blocks); this layout is not supported')
      const ws = gpuSink(sign, so)
      const ss = gpuSink(scales, co)
      wireQ10(p.q1_0!, xfSign(ws.push), ws.finish, ss.push, ss.finish)
      so += p.weight!.len
      co += p.scales!.len
    }
    return { sign, scales }
  }
  if (manifest.arch.hybrid) {
    // Hybrid backbone: no q/k/v or gate/up fusion (the layers differ per type and the linear layer
    // already ships a fused in_qkv). Each projection is an individual GEMV; N0=N lets fusedMM (with
    // dummy sinks) run it, while N lets residMM fold the residual for out/o_proj.
    const bin = (nm: string): void => {
      const r = T[nm]
      W[nm] = { N: r.N!, K: r.K!, nb: r.K! / 128, N0: r.N!, N1: 0, N2: 0, ...fuse([r]) }
    }
    for (let li = 0; li < A.layers; li++) {
      for (const s of ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']) bin(`layers.${li}.${s}`)
      if (manifest.arch.hybrid.layer_types[li] === 'full')
        for (const s of ['attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.o_proj']) bin(`layers.${li}.${s}`)
      else for (const s of ['linear.in_qkv', 'linear.z', 'linear.a', 'linear.b', 'linear.out_proj']) bin(`layers.${li}.${s}`)
    }
  } else {
    for (let li = 0; li < A.layers; li++) {
      const q = T[`layers.${li}.attn.q_proj`],
        k = T[`layers.${li}.attn.k_proj`],
        v = T[`layers.${li}.attn.v_proj`]
      W[`layers.${li}.attn.qkv`] = { K: q.K!, nb: q.K! / 128, N0: q.N!, N1: k.N!, N2: v.N!, ...fuse([q, k, v]) }
      const g = T[`layers.${li}.mlp.gate_proj`],
        u = T[`layers.${li}.mlp.up_proj`]
      W[`layers.${li}.mlp.gateup`] = { K: g.K!, nb: g.K! / 128, N0: g.N!, N1: u.N!, N2: 0, ...fuse([g, u]) }
      for (const nm of [`layers.${li}.attn.o_proj`, `layers.${li}.mlp.down_proj`]) {
        const r = T[nm]
        W[nm] = { N: r.N!, K: r.K!, nb: r.K! / 128, ...fuse([r]) }
      }
    }
  }

  // Embedding tables are GPU-ONLY: decode gathers one token (embed_gather.wgsl) and prefill
  // gathers a whole segment (embed_gather_batch.wgsl) straight from the packed tables, so no
  // CPU copy exists (~50-100 MB RAM saved per model; uint8 arrays are uploaded as bytes and
  // read as u32, byte-extracted). cos/sin caches are CPU-only.
  const wireGpu = (ref: Ref): GPUBuffer => {
    const buf = gbuf(ref.len)
    wireRaw(ref, buf)
    return buf
  }
  const embWqG = gbuf(T.embed_tokens.weight!.len)
  const embScalesG = gbuf(T.embed_tokens.scales!.len)
  {
    const ws = gpuSink(embWqG, 0)
    const ss = gpuSink(embScalesG, 0)
    wireQ10(T.embed_tokens.q1_0!, ws.push, ws.finish, ss.push, ss.finish)
  }
  // q4 zero-points: the 1-bit recipe's 4-bit codes sit at {7,9} around the midpoint 8. A Q1_0
  // region carries no zp tensor, so synthesize the constant table the gather kernels read
  // (two 4-bit 8s per byte, one nibble per 128-wide block).
  const embZpG = gbuf(embZpLen)
  device.queue.writeBuffer(embZpG, 0, new Uint8Array((embZpLen + 3) & ~3).fill(0x88))
  const tgt4G = wireGpu(manifest.luts.tgt4)
  if (headShared) {
    W.lm_head.sign = embWqG
    W.lm_head.scales = embScalesG
  }

  /** Stream the data file through the routes; `onProgress(loaded, total)` in bytes. */
  let reading: ReadableStreamDefaultReader<Uint8Array> | null = null
  /** Stop a stream() in flight (a failed load must not keep downloading the weights). */
  const cancel = (): void => void reading?.cancel().catch(() => {})
  async function stream(dataStream: ReadableStream<Uint8Array>, onProgress?: (loaded: number, total: number) => void): Promise<void> {
    // ONE sequential pass of the data file through the routes. Tied tensors (e.g. lm_head sharing
    // the embedding bytes) produce EXACT-duplicate ranges: those fan out to every consumer; partial
    // overlaps have no defined streaming order and stay fatal.
    routes.sort((a, b) => a.off - b.off || a.len - b.len)
    const merged: Route[] = []
    for (const r of routes) {
      const last = merged[merged.length - 1]
      if (last && last.off === r.off && last.len === r.len) {
        const lp = last.push,
          lf = last.finish
        last.push = (b): void => {
          lp(b)
          r.push(b)
        }
        last.finish = (): void => {
          lf()
          r.finish()
        }
      } else if (last && r.off < last.off + last.len) {
        throw new Error('bitgpu: partially overlapping data-file tensor ranges (unsupported by the streaming loader)')
      } else merged.push(r)
    }
    const needed = merged.length ? merged[merged.length - 1].off + merged[merged.length - 1].len : 0
    const reader = dataStream.getReader()
    reading = reader
    let cursor = 0
    let ri = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      let bo = 0
      while (bo < value.byteLength && ri < merged.length) {
        const r = merged[ri]
        if (cursor >= r.off + r.len) {
          ri++
          continue
        }
        if (cursor < r.off) {
          const skip = Math.min(r.off - cursor, value.byteLength - bo)
          cursor += skip
          bo += skip
          continue
        }
        const n = Math.min(r.off + r.len - cursor, value.byteLength - bo)
        r.push(value.subarray(bo, bo + n))
        cursor += n
        bo += n
        if (cursor === r.off + r.len) {
          r.finish()
          ri++
        }
      }
      cursor += value.byteLength - bo
      onProgress?.(Math.min(cursor, needed), needed)
    }
    if (cursor < needed)
      throw new Error(`bitgpu: the data file ended at ${cursor} bytes but tensors extend to ${needed}; the download is truncated or the manifest does not match it`)
  }
  return { W, embWqG, embScalesG, embZpG, tgt4G, stream, cancel }
}
