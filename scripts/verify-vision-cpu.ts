// Headless checks for bitgpu/vision's CPU side (src/vision/preprocess.ts, mmproj.ts, index.ts,
// encoder.ts), against a mocked GPUDevice and a vision file built here (no browser, no GPU):
//
//  1. The size rule: every size the 0.30.0 rule (llama.cpp's) gave within maxTokens is kept, on a
//     grid of sides from 1 to 4096 under ten token ranges; the sizes it gave over maxTokens (a long
//     thin picture, a narrow token range) now fit. plan() refuses a NaN token limit, a minTokens
//     of Infinity and a size that is not two positive numbers.
//  2. Raw pixels in elements wider than a byte are read by value, each 0 to 255.
//  3. The vision file reader refuses what it used to read as garbage or allocate unchecked:
//     overlapping tensors, a Q8_0 tensor of a size that is not a multiple of 32, a tensor larger
//     than a GPU buffer (before its bytes are read), bias and norm vectors shorter than read, a
//     tower of no blocks, negative counts, a position table that is not side x side rows, means
//     and deviations that are not three usable numbers; a buffer whose mapping fails is freed. What
//     0.30.0 read correctly (longer vectors, a fourth mean) still loads.
//  4. Abort and loss: an encode whose signal is aborted before it runs does no GPU work, the
//     readback buffer of an encode whose map fails is freed, and a lost device stops the vision
//     file's download.
//
// Run: npx tsx scripts/verify-vision-cpu.ts
/// <reference types="@webgpu/types" />
import { targetSize, toRgb } from '../src/vision/preprocess'
import { loadMmproj } from '../src/vision/mmproj'
import { createVision } from '../src/vision/index'
import type { Engine } from '../src/types'

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
const errOf = async (p: Promise<unknown> | (() => unknown)): Promise<unknown> => {
  try {
    await (typeof p === 'function' ? p() : p)
    return null
  } catch (e) {
    return e
  }
}
const msg = (e: unknown): string => (e instanceof Error ? e.message : String(e))
;(globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage ??= { STORAGE: 0x80, COPY_DST: 0x8, COPY_SRC: 0x4, MAP_READ: 0x1, UNIFORM: 0x40 }

// ── 1. the size rule ──
console.log('the size rule')
{
  // 0.30.0's rule, which is llama.cpp's (tools/vision_numpy.py target_size)
  const rule030 = (width: number, height: number, align: number, minPixels: number, maxPixels: number): [number, number] => {
    const f = Math.fround
    const halfEven = (q: number): number => {
      const r = Math.round(q)
      return Math.abs(q % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
    }
    let w = Math.max(align, halfEven(f(width / align)) * align)
    let h = Math.max(align, halfEven(f(height / align)) * align)
    if (maxPixels > 0 && h * w > maxPixels) {
      const beta = f(Math.sqrt(f(f(height * width) / maxPixels)))
      h = Math.max(align, Math.floor(f(f(height / beta) / align)) * align)
      w = Math.max(align, Math.floor(f(f(width / beta) / align)) * align)
    } else if (minPixels > 0 && h * w < minPixels) {
      const beta = f(Math.sqrt(f(minPixels / f(height * width))))
      h = Math.ceil(f(f(height * beta) / align)) * align
      w = Math.ceil(f(f(width * beta) / align)) * align
    }
    return [w, h]
  }
  const sides: number[] = []
  for (let v = 1; v <= 128; v++) sides.push(v)
  for (let v = 160; v <= 4096; v += 32) sides.push(v, v + 7)
  const ranges: Array<[number, number]> = [[8, 2116], [8, 300], [8, 576], [8, 1024], [64, 64], [1, 1], [8, 16], [100, 100], [0, 2116], [8, 4096]]
  const align = 32
  let kept = 0, fitted = 0, moved = 0, over = 0
  const bad: string[] = []
  for (const [lo, hi] of ranges)
    for (const w of sides)
      for (const h of sides) {
        const maxT = Math.max(lo, hi)
        const [ow, oh] = rule030(w, h, align, lo * align * align, maxT * align * align)
        const [nw, nh] = targetSize(w, h, align, lo * align * align, maxT * align * align)
        const oT = (ow / align) * (oh / align), nT = (nw / align) * (nh / align)
        if (oT <= maxT) {
          if (ow === nw && oh === nh) kept++
          else { moved++; if (bad.length < 4) bad.push(`${w}x${h} [${lo},${hi}]: ${ow}x${oh} -> ${nw}x${nh}`) }
        } else {
          fitted += nT <= maxT && nw % align === 0 && nh % align === 0 ? 1 : 0
          over++
          if (nT > maxT && bad.length < 4) bad.push(`${w}x${h} [${lo},${hi}]: still ${nT} tokens`)
        }
      }
  check(`${kept + moved} sizes within maxTokens under 0.30.0's rule: all kept`, moved === 0 && kept > 0, `${kept} kept${bad.length ? '; ' + bad.join('; ') : ''}`)
  check(`${over} sizes over maxTokens under 0.30.0's rule: all fit now`, over > 0 && fitted === over, `${fitted} of ${over}`)
  const at = (w: number, h: number): string => targetSize(w, h, align, 8 * 1024, 2116 * 1024).join('x')
  check('100000 x 10 at the default limits: 2,116 tokens (0.30.0: 4,600)', at(100000, 10) === '67712x32' && at(10, 100000) === '32x67712', `${at(100000, 10)}, ${at(10, 100000)}`)
  check('1000000 x 1: 2,116 tokens (0.30.0: 46,000)', at(1000000, 1) === '67712x32', at(1000000, 1))
  check('ordinary pictures as before: 6000 x 4000, 640 x 480, 500 x 333, 1 x 1', at(6000, 4000) === '1792x1184' && at(640, 480) === '640x480' && at(500, 333) === '512x320' && at(1, 1) === '96x96')
}

// ── 2. raw pixels ──
console.log('raw pixels')
await (async () => {
  const w = 5, h = 3
  const rgb = Uint8Array.from({ length: w * h * 3 }, (_, i) => (i * 37 + 11) & 255)
  const rgba = new Uint8Array(w * h * 4)
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) rgba.set([rgb[i], rgb[i + 1], rgb[i + 2], 255], j)
  const same = (a: Uint8Array, b: Uint8Array): boolean => a.length === b.length && a.every((v, i) => v === b[i])
  const want = (await toRgb({ width: w, height: h, data: rgb })).data
  check('Uint8Array RGBA and RGB read the same', same((await toRgb({ width: w, height: h, data: rgba })).data, want))
  for (const T of [Float32Array, Uint16Array, Int32Array, Float64Array]) {
    const a = (await toRgb({ width: w, height: h, data: T.from(rgb) as unknown as Uint8Array })).data
    const b = (await toRgb({ width: w, height: h, data: T.from(rgba) as unknown as Uint8Array })).data
    check(`${T.name} with values 0 to 255: RGB and RGBA read by value (0.30.0 read the RGB form as bytes)`, same(a, want) && same(b, want))
  }
  for (const [what, v] of [['256', 256], ['-1', -1], ['NaN', NaN]] as const) {
    const d = Float32Array.from(rgba)
    d[6] = v
    check(`a value of ${what} is refused`, /0 to 255/.test(msg(await errOf(toRgb({ width: w, height: h, data: d as unknown as Uint8Array })))))
  }
  check('a Uint8ClampedArray is still read as bytes', same((await toRgb({ width: w, height: h, data: new Uint8ClampedArray(rgb) })).data, want))
  check('0 x 0 is refused', /positive integers/.test(msg(await errOf(toRgb({ width: 0, height: 0, data: new Uint8Array(0) })))))
})()

// ── a vision file and a mocked device ──
type Meta = Array<[string, 'u32' | 'i32' | 'f32' | 'bool' | 'str' | 'f32s', unknown]>
interface Tn { n: string; d: number[]; t: number; off?: number }
let seed = 7
const rnd = (): number => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296) * 0.2 - 0.1
const C = 32, FFN = 64, PROJ = 16
/** A Qwen3-VL vision file: width 32, 4 heads, 1 block, patch 2 (a 2 x 2 position grid), F32
 *  matrices; `tweak` edits the metadata and tensor list before it is written. */
function mmproj(tweak: (meta: Meta, tn: Tn[]) => void = () => {}): Uint8Array {
  const meta: Meta = [
    ['general.architecture', 'str', 'clip'], ['clip.projector_type', 'str', 'qwen3vl_merger'], ['clip.use_gelu', 'bool', true],
    ['clip.vision.embedding_length', 'u32', C], ['clip.vision.block_count', 'u32', 1], ['clip.vision.attention.head_count', 'u32', 4],
    ['clip.vision.feed_forward_length', 'u32', FFN], ['clip.vision.patch_size', 'u32', 2], ['clip.vision.spatial_merge_size', 'u32', 2],
    ['clip.vision.attention.layer_norm_epsilon', 'f32', 1e-6], ['clip.vision.image_mean', 'f32s', [0.5, 0.5, 0.5]],
    ['clip.vision.image_std', 'f32s', [0.5, 0.5, 0.5]], ['clip.vision.projection_dim', 'u32', PROJ],
  ]
  const tn: Tn[] = [
    { n: 'v.patch_embd.weight', d: [2, 2, 3, C], t: 0 }, { n: 'v.patch_embd.weight.1', d: [2, 2, 3, C], t: 0 }, { n: 'v.patch_embd.bias', d: [C], t: 0 },
    { n: 'v.position_embd.weight', d: [C, 4], t: 0 },
    { n: 'v.blk.0.ln1.weight', d: [C], t: 0 }, { n: 'v.blk.0.ln1.bias', d: [C], t: 0 }, { n: 'v.blk.0.ln2.weight', d: [C], t: 0 }, { n: 'v.blk.0.ln2.bias', d: [C], t: 0 },
    { n: 'v.blk.0.attn_qkv.weight', d: [C, 3 * C], t: 8 }, { n: 'v.blk.0.attn_qkv.bias', d: [3 * C], t: 0 },
    { n: 'v.blk.0.attn_out.weight', d: [C, C], t: 0 }, { n: 'v.blk.0.attn_out.bias', d: [C], t: 0 },
    { n: 'v.blk.0.ffn_up.weight', d: [C, FFN], t: 0 }, { n: 'v.blk.0.ffn_up.bias', d: [FFN], t: 0 },
    { n: 'v.blk.0.ffn_down.weight', d: [FFN, C], t: 1 }, { n: 'v.blk.0.ffn_down.bias', d: [C], t: 0 },
    { n: 'v.post_ln.weight', d: [C], t: 0 }, { n: 'v.post_ln.bias', d: [C], t: 0 },
    { n: 'mm.0.weight', d: [4 * C, 4 * C], t: 0 }, { n: 'mm.0.bias', d: [4 * C], t: 0 }, { n: 'mm.2.weight', d: [4 * C, PROJ], t: 0 }, { n: 'mm.2.bias', d: [PROJ], t: 0 },
  ]
  tweak(meta, tn)
  const b: number[] = []
  const u8 = (v: number): void => void b.push(v & 255)
  const u32 = (v: number): void => { for (let i = 0; i < 4; i++) u8(v >>> (8 * i)) }
  const u64 = (v: number): void => { let x = BigInt(v); for (let i = 0; i < 8; i++) { u8(Number(x & 255n)); x >>= 8n } }
  const f32 = (v: number): void => { const dv = new DataView(new ArrayBuffer(4)); dv.setFloat32(0, v, true); for (let i = 0; i < 4; i++) u8(dv.getUint8(i)) }
  const str = (s: string): void => { const e = new TextEncoder().encode(s); u64(e.length); e.forEach(u8) }
  for (const c of 'GGUF') u8(c.charCodeAt(0))
  u32(3); u64(tn.length); u64(meta.length)
  for (const [k, ty, v] of meta) {
    str(k)
    if (ty === 'u32') { u32(4); u32(v as number) } else if (ty === 'i32') { u32(5); u32((v as number) >>> 0) } else if (ty === 'f32') { u32(6); f32(v as number) }
    else if (ty === 'bool') { u32(7); u8(v ? 1 : 0) } else if (ty === 'str') { u32(8); str(v as string) } else { u32(9); u32(6); u64((v as number[]).length); (v as number[]).forEach(f32) }
  }
  const bytes = (t: Tn): number => { const n = t.d.reduce((a, x) => a * x, 1); return t.t === 0 ? n * 4 : t.t === 1 ? n * 2 : Math.ceil(n / 32) * 34 }
  let at = 0
  for (const t of tn) { str(t.n); u32(t.d.length); t.d.forEach(u64); u32(t.t); const off = t.off ?? at; u64(off); at = Math.max(at, Math.ceil((off + bytes(t)) / 32) * 32) }
  while (b.length % 32) u8(0)
  const start = b.length
  const out = new Uint8Array(start + at)
  out.set(b)
  const dv = new DataView(out.buffer)
  for (let i = start; i + 4 <= out.length; i += 4) dv.setFloat32(i, rnd(), true)
  // Q8_0 blocks: a small f16 scale and int8 codes
  let p = 0
  for (const t of tn) {
    const off = start + (t.off ?? p)
    p = Math.max(p, Math.ceil(((t.off ?? p) + bytes(t)) / 32) * 32)
    if (t.t === 8) for (let q = 0; q < bytes(t); q += 34) { dv.setUint16(off + q, 0x2000, true); for (let k = 2; k < 34; k++) out[off + q + k] = (k * 13 + q) & 255 }
    if (t.t === 1) for (let q = 0; q < bytes(t); q += 2) dv.setUint16(off + q, 0x2000 + (q & 255), true)
  }
  return out
}
interface Mock { device: GPUDevice; made: number; destroyed: number; encoders: number; failMap: boolean; failMappedRangeAt: number }
function mockDevice(): Mock {
  const m: Mock = { device: null as unknown as GPUDevice, made: 0, destroyed: 0, encoders: 0, failMap: false, failMappedRangeAt: -1 }
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }
  m.device = {
    limits: { maxBufferSize: 256 << 20, maxStorageBufferBindingSize: 128 << 20 },
    features: new Set<string>(),
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer(d: GPUBufferDescriptor) {
      const n = m.made++
      let gone = false
      return {
        size: d.size,
        getMappedRange: () => { if (n === m.failMappedRangeAt) throw new Error('mapping failed'); return new ArrayBuffer(d.size) },
        unmap() {},
        mapAsync: async () => { if (m.failMap) throw new DOMException('map failed', 'OperationError') },
        destroy() { if (!gone) { gone = true; m.destroyed++ } },
      }
    },
    createShaderModule: () => ({}),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createCommandEncoder() { m.encoders++; return { beginComputePass: () => pass, copyBufferToBuffer() {}, finish: () => ({}) } },
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: async () => {} },
  } as unknown as GPUDevice
  return m
}
/** A stream of `bytes` in `chunk`-byte pieces, counting the pieces read and whether it was cancelled. */
function streamOf(bytes: Uint8Array, chunk = 4096, delayMs = 0): { stream: ReadableStream<Uint8Array>; pulled: () => number; cancelled: () => boolean } {
  let at = 0, pulled = 0, cancelled = false
  const stream = new ReadableStream<Uint8Array>({
    async pull(c) {
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs))
      if (at >= bytes.length) return c.close()
      pulled++
      c.enqueue(bytes.slice(at, at + chunk))
      at += chunk
    },
    cancel() { cancelled = true },
  }, { highWaterMark: 0 })
  return { stream, pulled: () => pulled, cancelled: () => cancelled }
}
const load = async (file: Uint8Array, mock = mockDevice()): Promise<unknown> => {
  const s = streamOf(file)
  return loadMmproj(mock.device, 'mem://mmproj.gguf', { fetchStream: async () => s.stream })
}

// ── 3. the vision file reader ──
console.log('the vision file reader')
await (async () => {
  const ok = mockDevice()
  const w = (await load(mmproj(), ok)) as { cfg: { C: number; side: number }; destroy(): void }
  check('the test file loads', w?.cfg?.C === C && w.cfg.side === 2, JSON.stringify(w?.cfg))
  const refused = async (name: string, tweak: (meta: Meta, tn: Tn[]) => void, re: RegExp): Promise<void> => {
    const e = await errOf(load(mmproj(tweak)))
    check(`refused: ${name}`, re.test(msg(e)), msg(e).slice(0, 110))
  }
  const T = (tn: Tn[], n: string): Tn => tn.find((t) => t.n === n)!
  const M = (meta: Meta, k: string, v: unknown): void => { meta.find((x) => x[0] === k)![2] = v }
  await refused('two tensors overlapping', (_, tn) => { T(tn, 'v.blk.0.attn_out.bias').off = 64 }, /overlaps the one before it/)
  await refused('a Q8_0 tensor of 33 values', (_, tn) => { Object.assign(T(tn, 'v.patch_embd.bias'), { d: [33], t: 8 }) }, /Q8_0 with 33 values \(not a multiple of 32\)/)
  {
    // a tensor larger than a GPU buffer: refused after the header, before its bytes stream in
    const file = mmproj((_, tn) => { T(tn, 'mm.2.weight').d = [4 * C, 1 << 20] })
    const s = streamOf(file.subarray(0, 8192), 1024)
    const e = await errOf(loadMmproj(mockDevice().device, 'mem://x', { fetchStream: async () => s.stream }))
    check('refused before streaming: a tensor larger than a GPU buffer', /larger than a GPU buffer can be/.test(msg(e)) && s.pulled() < 8, `${msg(e).slice(0, 90)}; ${s.pulled()} chunks read`)
  }
  await refused('a bias shorter than its matrix', (_, tn) => { T(tn, 'v.blk.0.attn_out.bias').d = [C - 4] }, /attn_out\.bias has 28 values, expected 32/)
  await refused('a norm narrower than the tower', (_, tn) => { T(tn, 'v.post_ln.weight').d = [C - 8] }, /post_ln\.weight has 24 values/)
  check('a norm or bias with values past the width still loads (0.30.0 read the first ones)', !!(await load(mmproj((_, tn) => { T(tn, 'v.post_ln.weight').d = [C + 4]; T(tn, 'mm.2.bias').d = [PROJ + 4] }))))
  check('four means still load (the first three are used)', !!(await load(mmproj((meta) => M(meta, 'clip.vision.image_mean', [0.5, 0.5, 0.5, 0.5])))))
  await refused('a patch bias of the wrong width', (_, tn) => { T(tn, 'v.patch_embd.bias').d = [16] }, /patch_embd\.bias has 16 values/)
  await refused('a tower of no blocks', (meta) => M(meta, 'clip.vision.block_count', 0), /unsupported tower description/)
  await refused('a negative head count', (meta) => { const i = meta.findIndex((x) => x[0] === 'clip.vision.attention.head_count'); meta[i] = [meta[i][0], 'i32', -4] }, /unsupported tower/)
  await refused('a position table that is not side x side rows', (_, tn) => { T(tn, 'v.position_embd.weight').d = [C, 5] }, /positions \[32,5\]/)
  await refused('a position table of another width', (_, tn) => { T(tn, 'v.position_embd.weight').d = [16, 8] }, /positions \[16,8\]/)
  await refused('two means', (meta) => M(meta, 'clip.vision.image_mean', [0.5, 0.5]), /mean \[0\.5,0\.5\]/)
  await refused('a deviation of 0', (meta) => M(meta, 'clip.vision.image_std', [0.5, 0, 0.5]), /std \[0\.5,0,0\.5\]/)
  {
    // a mapping that throws: every buffer made so far is destroyed, that one included
    const mk = mockDevice()
    mk.failMappedRangeAt = 5
    const e = await errOf(load(mmproj(), mk))
    check('a buffer whose mapping throws is destroyed with the others', /mapping failed/.test(msg(e)) && mk.made === 6 && mk.destroyed === mk.made, `${mk.destroyed} of ${mk.made} destroyed`)
  }
})()

// ── 4. abort and loss ──
console.log('abort and loss')
await (async () => {
  const fake = (mock: Mock, guard?: <R>(p: Promise<R>) => Promise<R>): Engine =>
    ({ device: mock.device, visionHost: { hidden: PROJ, mmprojUrl: 'mem://mmproj.gguf', ok: true, alive() {}, ...(guard ? { guard } : {}) } }) as unknown as Engine
  const file = mmproj()
  const mock = mockDevice()
  const vision = await createVision(fake(mock), { fetchStream: async () => streamOf(file).stream })
  // (this tower's patch is 2: a token is 4 x 4 pixels)
  const p = vision.plan(64, 48)
  check('plan(64, 48): 64 x 48, 192 tokens', p.width === 64 && p.height === 48 && p.tokens === 192, JSON.stringify(p))
  for (const [what, f] of [
    ['maxTokens NaN', () => vision.plan(640, 480, { maxTokens: NaN })],
    ['minTokens NaN', () => vision.plan(640, 480, { minTokens: NaN })],
    ['minTokens Infinity', () => vision.plan(640, 480, { minTokens: Infinity })],
    ['a 0 x 0 picture', () => vision.plan(0, 0)],
    ['a NaN width', () => vision.plan(NaN, 480)],
    ['a negative height', () => vision.plan(640, -1)],
  ] as const) check(`plan refuses ${what}`, (await errOf(f)) instanceof RangeError, msg(await errOf(f)).slice(0, 90))
  check('plan keeps maxTokens Infinity (no cap) and a negative minTokens', vision.plan(400, 300, { maxTokens: Infinity }).tokens === 100 * 75 && vision.plan(8, 8, { minTokens: -5 }).tokens === 4)
  const px = { width: 64, height: 64, data: new Uint8Array(64 * 64 * 3).fill(100) }
  const ac = new AbortController()
  ac.abort()
  const before = { made: mock.made, enc: mock.encoders }
  const e1 = await errOf(vision.encode(px, { signal: ac.signal }))
  check('an encode aborted before it runs: AbortError, no GPU work', e1 instanceof DOMException && e1.name === 'AbortError' && mock.made === before.made && mock.encoders === before.enc, `${msg(e1)}; ${mock.made - before.made} buffers, ${mock.encoders - before.enc} encoders`)
  mock.failMap = true
  const d0 = mock.made - mock.destroyed
  const e2 = await errOf(vision.encode(px))
  check('an encode whose readback map fails frees every buffer it made', /map failed/.test(msg(e2)) && mock.made - mock.destroyed === d0, `${mock.made - mock.destroyed - d0} left`)
  mock.failMap = false
  vision.dispose()

  // a device lost while the vision file downloads: the call rejects and the download stops
  let lose!: (e: unknown) => void
  const lost = new Promise<never>((_, rej) => (lose = rej))
  lost.catch(() => {})
  const guard = <R>(q: Promise<R>): Promise<R> => Promise.race([q.catch((e) => { throw e }), lost])
  const s = streamOf(file, 256, 2)
  const pending = createVision(fake(mockDevice(), guard), { fetchStream: async () => s.stream })
  while (s.pulled() < 4) await new Promise((r) => setTimeout(r, 1))
  lose(new Error('the device was lost'))
  const e3 = await errOf(pending)
  const atLoss = s.pulled()
  await new Promise((r) => setTimeout(r, 120))
  const total = Math.ceil(file.length / 256)
  check('a device lost during the download: rejected, and the stream is cancelled', /device was lost/.test(msg(e3)) && s.cancelled() && s.pulled() <= atLoss + 2 && s.pulled() < total, `cancelled ${s.cancelled()}, ${s.pulled()} of ${total} chunks read`)
})()

console.log(failures === 0 ? 'ALL VISION CPU CHECKS PASSED' : `${failures} VISION CPU CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
