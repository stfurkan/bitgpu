// Model loading: the manifest contract, the device-limit plan, and the streaming weight loader
// that turns the data file into GPU buffers. Nothing here runs a kernel.
//
//   checkManifest       refuse manifests the kernels cannot run; resolve packed regions
//   weightFormat        1-bit or ternary, and the scale-group size
//   signTables          the byte -> sign-bits table and the two weight values, from luts.tgt2
//   planWeights         every weight buffer's size, before the device exists (limits negotiation)
//   createWeightLoader  create the weight buffers and stream the data file into them
import { fetchStream } from './fetch'
import type { EngineOptions, Manifest, ManifestArch, ManifestRef as Ref, ManifestTensor } from './types'
import { splitPtq10, splitScaleFirst, ternaryPlanes, widenBf16, type Push } from './unpack'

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
  /** ternary weights: `sign` holds the +1 / -1 bit planes (see ternaryPlanes in unpack.ts; a
   *  weight is ((+1 bit) - (-1 bit)) * scale) and `nb` counts scale groups of `group` weights per row */
  ternary?: boolean
  group?: number
  /** the stored weight is in the Hadamard basis: its input activation is rotated first */
  rot?: boolean
}

/** The packed weight containers: weights per scale group, bytes per group in the GGUF, and bits
 *  per weight on the GPU. */
const PACK: Record<string, { group: number; bytes: number; bits: number }> = {
  q1_0: { group: 128, bytes: 18, bits: 1 }, //   [f16 scale][16 sign bytes]
  q2_0: { group: 64, bytes: 18, bits: 2 }, //    [f16 scale][16 code bytes]
  pq2_0: { group: 128, bytes: 34, bits: 2 }, //  [f16 scale][32 code bytes]
  ptq1_0: { group: 128, bytes: 28, bits: 2 }, // [24 + 2 trit bytes][f16 scale], expanded to 2 bits per weight at load
}

/** The model's weight format: 1-bit or ternary, and how many weights share one scale. One
 *  packing per model (the kernels are compiled for one group size). */
export function weightFormat(manifest: Manifest): { container: string; ternary: boolean; group: number } {
  const container = manifest.tensors.embed_tokens.container!
  return { container, ternary: PACK[container].bits === 2, group: PACK[container].group }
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
  let hi = factor === 1 ? 0 : Math.min(half - 1, Math.ceil((rotaryDim * Math.log(orig / (2 * Math.PI))) / (2 * Math.log(base))))
  // equal bounds would make the ramp 0 / 0 at j = lo (a NaN angle); transformers widens the
  // range by 0.001 there, which gives the same ramp everywhere else
  if (hi === lo) hi += 0.001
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

/** Largest Hadamard block the rotation kernel transforms (two passes of up to 64 terms). */
const HADAMARD_MAX_BLOCK = 4096

/** `x` rounded up to a multiple of 4 (GPU buffer sizes and writes). Not `(x + 3) & ~3`, which
 *  is 32-bit arithmetic and goes negative from 2 GiB; the same value below that. */
export const pad4 = (x: number): number => Math.ceil(x / 4) * 4

export const finalNormName = (A: ManifestArch): string => `layers.${A.layers}.final_norm_layernorm`

/** The refs of the two GPU buffers a packed tensor's region splits into (and the region), by
 *  tensor entry: set by checkManifest, read by the sizing and streaming code below. Kept here,
 *  not written onto the manifest: up to 0.30.0 they replaced the entry's own `weight`, so a
 *  second load from the same in-memory manifest object (a retry after running out of memory, an
 *  engine made again after a device loss) was refused as not matching its own region. */
const packedRefs = new WeakMap<ManifestTensor, { region: Ref; weight: Ref; scales: Ref }>()
const refsOf = (t: ManifestTensor): { weight?: Ref; scales?: Ref; region?: Ref } => packedRefs.get(t) ?? t
const isCount = (v: unknown): boolean => Number.isSafeInteger(v) && (v as number) > 0
const isOffset = (v: unknown): boolean => Number.isSafeInteger(v) && (v as number) >= 0
/** A byte range that is read must be two whole numbers: up to 0.30.0 a NaN, negative or
 *  fractional one read nothing or the wrong bytes, and the load went on. */
const checkRange = (r: Ref): void => {
  if (!isOffset(r.off) || !isOffset(r.len)) throw new Error(`bitgpu: the byte range ${r.off} + ${r.len} in the ${r.src} file is not two whole numbers`)
}

/** Validate a manifest against what the kernels implement, and resolve each packed tensor's
 *  region into the weight/scales refs of the two GPU buffers it splits into (kept beside the
 *  manifest, which is not changed). */
export function checkManifest(manifest: Manifest): void {
  const A = manifest.arch
  const T = manifest.tensors
  // Fail loud on manifests the kernels cannot run, instead of producing silent garbage: the WGSL
  // assumes silu activation, head_dim <= 128 (per-thread register arrays), and 128-wide scale blocks.
  const FINAL_NORM = finalNormName(A)
  // shapes are counts: a NaN, fractional or negative one sized buffers and loops wrongly
  for (const k of ['layers', 'hidden', 'intermediate', 'heads', 'kv_heads', 'head_dim', 'vocab'] as const)
    if (!isCount(Number(A[k]))) throw new Error(`bitgpu: arch.${k} ${A[k]} is not a positive whole number`)
  for (const name of ['embed_tokens', 'lm_head']) if (!Object.hasOwn(T, name)) throw new Error(`bitgpu: manifest is missing the tensor '${name}'`)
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
  const containers = new Set<string>()
  for (const [name, t] of Object.entries(T)) {
    if (t.kind === 'f32') {
      // Dense tensors: norms, conv / decay parameters, and (Ternary-Bonsai-2) the DeltaNet a/b
      // projections, which may be stored as BF16 and are widened to f32 while streaming.
      if (t.weight && t.weight.dtype !== 'FLOAT' && t.weight.dtype !== 'BFLOAT16') throw new Error(`bitgpu: tensor ${name} is dense with dtype '${t.weight.dtype}' (dense tensors must be FLOAT or BFLOAT16)`)
      if (t.block !== undefined) throw new Error(`bitgpu: dense tensor ${name} has a scale block`)
      continue
    }
    // Every packed tensor is a GGUF region in one of the known containers. Keep the raw region
    // aside (region) and synthesize weight/scales refs carrying the byte lengths of the two GPU
    // buffers it splits into, so the size computations (limits, buffer creation, fusion) work
    // on buffer sizes. The streaming loader splits the region into both sinks in-flight.
    const pk = t.container !== undefined && Object.hasOwn(PACK, t.container) ? PACK[t.container] : undefined
    if (!pk) throw new Error(`bitgpu: tensor ${name} has ${t.container === undefined ? 'no container' : `unknown container '${t.container}'`} (packed tensors must be GGUF 'q1_0', 'q2_0', 'pq2_0' or 'ptq1_0' regions)`)
    if (t.block !== undefined && t.block !== pk.group) throw new Error(`bitgpu: tensor ${name} has block ${t.block} (container '${t.container}' has ${pk.group} weights per scale)`)
    const N = t.N ?? t.rows
    const K = t.K ?? t.cols
    if (!isCount(Number(N)) || !isCount(Number(K)) || K! % 128 !== 0) throw new Error(`bitgpu: tensor ${name}: ${t.container} container needs N/K (or rows/cols) with K a multiple of 128`)
    const r = t.weight
    if (!r || r.src !== 'data' || r.len !== N! * (K! / pk.group) * pk.bytes)
      throw new Error(`bitgpu: tensor ${name}: ${t.container} region is ${r?.len} bytes in '${r?.src}', expected ${N! * (K! / pk.group) * pk.bytes} in the data file`)
    packedRefs.set(t, {
      region: r,
      weight: { dtype: 'UINT8', src: r.src, off: r.off, len: (N! * K! * pk.bits) / 8 },
      scales: { dtype: 'FLOAT16', src: r.src, off: r.off, len: N! * (K! / pk.group) * 2 }, // kept as f16 on the GPU
    })
    containers.add(t.container!)
    if (t.hadamard !== undefined && t.hadamard !== 'input' && t.hadamard !== 'inverse') throw new Error(`bitgpu: tensor ${name} has unknown hadamard mode '${t.hadamard}'`)
  }
  if (containers.size !== 1) throw new Error(`bitgpu: mixed weight containers in one model (${[...containers].join(', ')}); the kernels are compiled for one`)
  const ternary = PACK[[...containers][0]].bits === 2
  // The dense qwen3 backbone runs 1-bit weights only (its fused decode kernels are 1-bit).
  if (ternary && !A.hybrid) throw new Error('bitgpu: ternary weights are supported on the qwen3_5 hybrid backbone only (the Ternary-Bonsai-2 family)')
  // Hadamard basis: a rotated tensor read without its transform produces fluent garbage with no
  // error, so the description must be complete and within what the kernels implement.
  const rotated = Object.entries(T).filter(([, t]) => t.hadamard !== undefined)
  const Hd = A.hadamard
  if (rotated.length && !Hd) throw new Error(`bitgpu: tensor ${rotated[0][0]} is Hadamard-rotated but the manifest has no arch.hadamard`)
  if (Hd) {
    if (!ternary) throw new Error('bitgpu: a Hadamard basis is supported for ternary weights only')
    if (Hd.version !== 1 && Hd.version !== 2) throw new Error(`bitgpu: unsupported arch.hadamard.version ${Hd.version} (this engine implements 1 and 2)`)
    const B = Hd.block_size
    if (!Number.isInteger(B) || !(B >= 2 && B <= HADAMARD_MAX_BLOCK) || (B & (B - 1)) !== 0) throw new Error(`bitgpu: arch.hadamard.block_size ${B} must be a power of two up to ${HADAMARD_MAX_BLOCK}`)
    for (const [w, ref] of Object.entries(Hd.signs)) {
      if (ref.src !== 'aux' || ref.dtype !== 'INT8' || ref.len !== Number(w) || Number(w) % B !== 0)
        throw new Error(`bitgpu: arch.hadamard.signs['${w}'] must be ${w} int8 values in the aux file, a multiple of block_size ${B}`)
    }
    for (const [name, t] of rotated) {
      if (!Hd.signs[String(t.K)]) throw new Error(`bitgpu: tensor ${name} is Hadamard-rotated but arch.hadamard.signs has no vector for width ${t.K}`)
    }
    if (T.embed_tokens.hadamard !== 'inverse') throw new Error('bitgpu: a Hadamard-basis model must mark embed_tokens as inverse-rotated')
    if ((Hd.version === 2) !== (A.tie_word_embeddings === true)) throw new Error(`bitgpu: arch.hadamard.version ${Hd.version} does not match tie_word_embeddings ${A.tie_word_embeddings} (version 2 = tied head)`)
  }
}

/** Reads aux-file refs (LUTs). `release()` drops the aux bytes once the weights are loaded. */
export function createAuxReader(auxIn: ArrayBuffer) {
  let aux = auxIn
  const readRef = (ref: Ref): Float32Array | Uint8Array | Uint16Array => {
    if (ref.src !== 'aux') throw new Error('bitgpu: internal - readRef reads aux-file refs; data-file tensors stream through routes')
    checkRange(ref)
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
  signIdentity && !!T.lm_head && sameRef(refsOf(T.lm_head).weight, refsOf(T.embed_tokens).weight) && sameRef(refsOf(T.lm_head).scales, refsOf(T.embed_tokens).scales)
// 1-bit embed zero-points: a synthesized constant table, one 4-bit value per block (2 blocks/byte)
const embZpBytes = (T: Record<string, ManifestTensor>): number => (T.embed_tokens.rows! * (T.embed_tokens.cols! / 128)) / 2
/** GPU bytes of a dense tensor (BF16 is widened to f32 while streaming). */
const denseBytes = (r: Ref): number => (r.dtype === 'BFLOAT16' ? r.len * 2 : r.len)

/** Size every weight buffer the loader will create: the largest single binding and the total. */
export function planWeights(manifest: Manifest, headShared: boolean): { needBind: number; weightBytes: number } {
  const A = manifest.arch
  const T = manifest.tensors
  let needBind = 0 // largest single storage buffer/binding the loader will create
  let weightBytes = 0 // total weight VRAM, for the OOM message
  const track = (bytes: number): void => {
    const b = pad4(bytes) // gbuf pads to 4
    needBind = Math.max(needBind, b)
    weightBytes += b
  }
  const ternary = weightFormat(manifest).ternary
  for (const [name, t] of Object.entries(T)) {
    if (name === 'lm_head') {
      if (headShared) continue // bound to the embedding's buffers (tracked below)
      track(refsOf(t).weight!.len) // 1 or 2 bits per weight
      track(refsOf(t).scales!.len)
    } else if (t.kind === 'f32' && t.weight) track(denseBytes(t.weight))
  }
  const fusedLen = (names: string[], f: 'weight' | 'scales'): number => names.reduce((n, nm) => n + refsOf(T[nm])[f]!.len, 0)
  for (let li = 0; li < A.layers; li++) {
    let groups: string[][]
    if (A.hybrid) {
      // hybrid: the projections of one input share a buffer (see the weight loader); roles
      // differ per layer type. A dense a/b projection (Ternary-Bonsai-2) was tracked above with
      // the other f32 tensors.
      const L = (s: string): string => `layers.${li}.${s}`
      groups = [[L('mlp.gate_proj'), L('mlp.up_proj')], [L('mlp.down_proj')]]
      if (A.hybrid.layer_types[li] === 'full') groups.push([L('attn.q_proj'), L('attn.k_proj'), L('attn.v_proj')], [L('attn.o_proj')])
      else groups.push([L('linear.in_qkv'), L('linear.z')], [L('linear.out_proj')], ...[[L('linear.a')], [L('linear.b')]].filter(([nm]) => T[nm].kind !== 'f32'))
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
  track(refsOf(T.embed_tokens).weight!.len)
  track(refsOf(T.embed_tokens).scales!.len)
  if (!ternary) {
    // the 1-bit embedding gather reads a 4-bit expansion table and synthesized zero-points
    track(manifest.luts.tgt4.len)
    track(embZpBytes(T))
  }
  // Hadamard sign vectors, one f32 per element
  for (const ref of Object.values(A.hadamard?.signs ?? {})) track(ref.len * 4)
  return { needBind, weightBytes }
}

/** The KV window when `maxSeqLen` is not given. */
export const DEFAULT_MAX_SEQ = 2048
/** Prefill segment length; see the engine's runPrefill for why prefills are segmented. */
export const PREFILL_SEG = 256

/** Layers that keep a KV cache: every layer of a dense model, only the full-attention layers of
 *  the hybrid (its gated-DeltaNet layers carry a fixed recurrent state instead). */
export function kvLayerIndices(A: ManifestArch): number[] {
  const out: number[] = []
  for (let li = 0; li < A.layers; li++) if (!A.hybrid || A.hybrid.layer_types[li] === 'full') out.push(li)
  return out
}

/** The largest single storage binding a load needs: the largest weight buffer (`weightBind`,
 *  from planWeights), a layer's K or V buffer at full `maxSeqLen` capacity, the largest
 *  prefill-segment activation, or the widest logits scratch. `kvBytesPerValue`: 4 (f32 cache),
 *  2 (f16), 1 (q8; its block scales are separate, smaller buffers). */
export function largestBinding(A: ManifestArch, weightBind: number, maxSeqLen: number, kvBytesPerValue: number): number {
  const kvLayerBytes = maxSeqLen * A.kv_heads * A.head_dim * kvBytesPerValue
  return Math.max(fixedBinding(A, weightBind), kvLayerBytes)
}

/** The part of {@link largestBinding} that does not depend on the KV window: the largest weight
 *  buffer, prefill-segment activation or logits scratch (bitgpu/models carries it, so
 *  checkModelFit can size any window and cache precision the same way). */
function fixedBinding(A: ManifestArch, weightBind: number): number {
  return Math.max(weightBind, PREFILL_SEG * Math.max(A.heads * A.head_dim, A.intermediate) * 4, 32 * A.vocab * 4)
}

/** GPU bytes one cached position takes over all KV layers (its K and V rows, and with q8 their
 *  block scales: one f32 per 32 values). */
function kvBytesPerPosition(A: ManifestArch, kvBytesPerValue: number, q8: boolean): number {
  const row = A.kv_heads * A.head_dim * kvBytesPerValue + (q8 ? A.kv_heads * (A.head_dim / 32) * 4 : 0)
  return kvLayerIndices(A).length * 2 * row
}

/** A model's memory figures by the engine's own arithmetic, from its manifest and aux file,
 *  without a GPU (bitgpu/models' generator bakes them into the presets): the weight buffers'
 *  total, the KV bytes per position, and the largest binding, at the given window and cache
 *  precision (default: the engine's defaults, 2048 positions of f32). `manifest` is checked as
 *  createEngine checks it, and not changed. */
export function memoryPlan(manifest: Manifest, aux: ArrayBuffer, o: { maxSeqLen?: number; kvBytesPerValue?: number; q8?: boolean } = {}): { weightBytes: number; weightBind: number; kvBytesPerToken: number; largestBufferBytes: number; buffers: { fixedBytes: number; kvValuesPerToken: number; kvLayers: number }; maxPositions: number } {
  checkManifest(manifest)
  const tables = signTables(manifest, createAuxReader(aux).readU8)
  const plan = planWeights(manifest, isHeadShared(manifest.tensors, tables.signIdentity))
  const kvb = o.kvBytesPerValue ?? 4
  return {
    weightBytes: plan.weightBytes,
    weightBind: plan.needBind,
    kvBytesPerToken: kvBytesPerPosition(manifest.arch, kvb, o.q8 ?? false),
    largestBufferBytes: largestBinding(manifest.arch, plan.needBind, o.maxSeqLen ?? DEFAULT_MAX_SEQ, kvb),
    // what the window-dependent sizing needs (see checkModelFit's third argument)
    buffers: { fixedBytes: fixedBinding(manifest.arch, plan.needBind), kvValuesPerToken: manifest.arch.kv_heads * manifest.arch.head_dim, kvLayers: kvLayerIndices(manifest.arch).length },
    // the longest window createEngine accepts (its RoPE tables stop there; the engine's default)
    maxPositions: manifest.arch.max_positions ?? 40960,
  }
}

/** The data file as a byte stream (the engine's fetch options decide how it is obtained). */
export async function openDataStream(opts: EngineOptions, dataUrl: string): Promise<ReadableStream<Uint8Array>> {
  if (opts.fetchStream) return opts.fetchStream(dataUrl)
  if (opts.fetchArrayBuffer) return new Response(await opts.fetchArrayBuffer(dataUrl)).body as ReadableStream<Uint8Array>
  return (await fetchStream(dataUrl, 'bitgpu', { noBody: 'empty' })).stream
}

/** Create every weight buffer and wire it to its byte range of the data file. `stream()` then
 *  runs the file through those routes in one sequential pass. */
export function createWeightLoader(device: GPUDevice, manifest: Manifest, readRef: (ref: Ref) => Float32Array | Uint8Array | Uint16Array, tables: SignTables, headShared: boolean) {
  const A = manifest.arch
  const T = manifest.tensors
  const { signTable, codeOf } = tables
  const S_ = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST
  const fmt = weightFormat(manifest)
  // ---- streaming weight loader ----
  // Every data-file tensor is wired as a ROUTE: a byte range of the file feeding a GPU buffer
  // (optionally through a per-byte transform: the binary sign table) and/or a CPU array. The file then streams through the routes in ONE sequential
  // pass, so the ~290MB download never exists in memory at once. (The old path materialized the
  // whole file plus an expanded lm_head transient: a CPU peak that read as "loads fine, then the
  // OS kills the tab at the first keyboard" on phones.) aux-file refs are tiny and feed the same
  // sinks synchronously from the aux buffer at wiring time.
  interface Route { off: number; len: number; push: (b: Uint8Array) => void; finish: () => void }
  const routes: Route[] = []
  const gbuf = (len: number): GPUBuffer => device.createBuffer({ size: pad4(len), usage: S_ | CD })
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
        const n = all.length - (all.length % 4)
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
      // the ref's own bytes (up to 0.30.0: `ref.off` into the buffer of the view readRef made,
      // which is a copy starting at 0 for a 2- or 4-byte type at an unaligned offset, and no
      // view at all for BFLOAT16)
      push(readRef({ ...ref, dtype: 'UINT8' }) as Uint8Array)
      finish()
    } else {
      checkRange(ref)
      routes.push({ off: ref.off, len: ref.len, push, finish })
    }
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
  // A packed tensor: ONE region of the data file streams BOTH of its GPU buffers. The split by
  // container lives in src/unpack.ts (block phase carries across chunks, which cut anywhere):
  // the scale bytes go to the scales sink unchanged (the kernels read them as packed f16, see
  // scale_at in the matmul shaders) and the code bytes - sign bits, or ternary codes (regrouped
  // into bit planes on the way) -
  // feed the weight sink.
  const wirePacked = (t: ManifestTensor, codePush: Push, codeFinish: () => void, scalePush: Push, scaleFinish: () => void): void => {
    const region = refsOf(t).region!
    checkRange(region)
    // ternary: the 2-bit codes are regrouped into +1 / -1 bit planes (ternaryPlanes), whole
    // 128-weight blocks at a time, so a row must be a whole number of blocks
    if (fmt.ternary && t.K! % 128 !== 0) throw new Error(`bitgpu: ternary tensor with an input width of ${t.K} (not a multiple of 128) is not supported`)
    const codes = fmt.ternary ? ternaryPlanes(codePush) : codePush
    const push = t.container === 'ptq1_0' ? splitPtq10(codes, scalePush) : splitScaleFirst(t.container === 'pq2_0' ? 32 : 16, codes, scalePush)
    routes.push({ off: region.off, len: region.len, push, finish: () => { codeFinish(); scaleFinish() } })
  }
  const W: Record<string, GpuWeight> = {}
  for (const [name, t] of Object.entries(T)) {
    if (name === 'lm_head') {
      // The lm_head: 1 bit per weight on the GPU in sign-byte layout (see matmul_b1_sg.wgsl), or
      // ternary bit planes. A tied head's buffers are the embedding's and are attached once
      // those exist (below).
      let sign: GPUBuffer | undefined
      let scales: GPUBuffer | undefined
      if (!headShared) {
        sign = gbuf(refsOf(t).weight!.len)
        scales = gbuf(refsOf(t).scales!.len)
        const ws = gpuSink(sign, 0)
        const ss = gpuSink(scales, 0)
        wirePacked(t, xfSign(ws.push), ws.finish, ss.push, ss.finish)
      }
      // A weight is (code - midpoint) for the 2-bit code its bit stands for; the 1-bit recipe's
      // midpoint is 2, so the two values are -1 and +1 with the standard table.
      const w: GpuWeight = fmt.ternary
        ? { N: t.N!, K: t.K!, nb: t.K! / fmt.group, sign, scales, ternary: true, group: fmt.group, rot: t.hadamard === 'input' }
        : { N: t.N!, K: t.K!, nb: t.K! / 128, sign, scales, lo: codeOf[0] - 2, hi: codeOf[1] - 2 }
      W[name] = w
    } else if (t.kind === 'f32' && t.weight) {
      // Dense tensors. N/K are set on dense PROJECTIONS (the Ternary-Bonsai-2 DeltaNet a/b
      // inputs); BF16 is widened to f32 while it streams, so every dense buffer is f32.
      if (t.weight.dtype === 'BFLOAT16') {
        const buf = gbuf(t.weight.len * 2)
        const sink = gpuSink(buf, 0)
        wire(t.weight, widenBf16(sink.push), sink.finish)
        W[name] = { buf, N: t.N, K: t.K }
      } else {
        const buf = gbuf(t.weight.len)
        wireRaw(t.weight, buf)
        W[name] = { buf, N: t.N, K: t.K }
      }
    }
  }
  // fuse per-layer matmul weights: qkv (3), gate/up (2); o_proj + down_proj stay individual
  // (residual-folded). Fusion needs no CPU concat: each part streams into its fused-buffer slice.
  const fuse = (parts: ManifestTensor[]): { sign: GPUBuffer; scales: GPUBuffer } => {
    const sign = gbuf(parts.reduce((n, p) => n + refsOf(p).weight!.len, 0))
    const scales = gbuf(parts.reduce((n, p) => n + refsOf(p).scales!.len, 0))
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
      wirePacked(p, xfSign(ws.push), ws.finish, ss.push, ss.finish)
      so += refsOf(p).weight!.len
      co += refsOf(p).scales!.len
    }
    return { sign, scales }
  }
  if (manifest.arch.hybrid) {
    // Hybrid backbone: the projections that read the same input are fused into one buffer, so
    // one dispatch serves them: gate|up (SwiGLU in the same dispatch where a kernel has it),
    // q|k|v, and in_qkv|z. The others are single weights: N0 = N lets fusedMM (with dummy sinks)
    // run one, N lets residMM fold the residual for out_proj / o_proj / down_proj. The linear
    // layers' decay / beta projections are 1-bit on Bonsai-27B and dense on Ternary-Bonsai-2.
    const kind = (r: ManifestTensor): Partial<GpuWeight> => (fmt.ternary ? { ternary: true, group: fmt.group, rot: r.hadamard === 'input' } : {})
    const bin = (nm: string): void => {
      const r = T[nm]
      if (r.kind === 'f32') return // a dense projection: wired above with the other f32 tensors
      W[nm] = { N: r.N!, K: r.K!, nb: r.K! / fmt.group, N0: r.N!, N1: 0, N2: 0, ...kind(r), ...fuse([r]) }
    }
    const fused = (nm: string, parts: string[]): void => {
      const rs = parts.map((p) => T[p])
      W[nm] = { K: rs[0].K!, nb: rs[0].K! / fmt.group, N0: rs[0].N!, N1: rs[1].N!, N2: rs[2]?.N ?? 0, ...kind(rs[0]), ...fuse(rs) }
    }
    for (let li = 0; li < A.layers; li++) {
      const L = (s: string): string => `layers.${li}.${s}`
      fused(L('mlp.gateup'), [L('mlp.gate_proj'), L('mlp.up_proj')])
      bin(L('mlp.down_proj'))
      if (manifest.arch.hybrid.layer_types[li] === 'full') {
        fused(L('attn.qkv'), [L('attn.q_proj'), L('attn.k_proj'), L('attn.v_proj')])
        bin(L('attn.o_proj'))
      } else {
        fused(L('linear.inz'), [L('linear.in_qkv'), L('linear.z')])
        for (const s of ['linear.a', 'linear.b', 'linear.out_proj']) bin(L(s))
      }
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
  const embWqG = gbuf(refsOf(T.embed_tokens).weight!.len)
  const embScalesG = gbuf(refsOf(T.embed_tokens).scales!.len)
  {
    const ws = gpuSink(embWqG, 0)
    const ss = gpuSink(embScalesG, 0)
    wirePacked(T.embed_tokens, ws.push, ws.finish, ss.push, ss.finish)
  }
  // The 1-bit embedding gather reads the weights through a 4-bit expansion table (tgt4) around
  // zero-points: the recipe's 4-bit codes sit at {7,9} around the midpoint 8. A Q1_0 region
  // carries no zp tensor, so synthesize the constant table (two 4-bit 8s per byte, one nibble
  // per 128-wide block). The ternary gather reads its 2-bit codes directly and binds neither.
  let embZpG: GPUBuffer | null = null
  let tgt4G: GPUBuffer | null = null
  if (!fmt.ternary) {
    const embZpLen = embZpBytes(T)
    embZpG = gbuf(embZpLen)
    device.queue.writeBuffer(embZpG, 0, new Uint8Array(pad4(embZpLen)).fill(0x88))
    tgt4G = wireGpu(manifest.luts.tgt4)
  }
  // Hadamard sign vectors (Ternary-Bonsai-2): one f32 +1/-1 per element, keyed by input width.
  const hadamardSigns: Record<number, GPUBuffer> = {}
  for (const [w, ref] of Object.entries(A.hadamard?.signs ?? {})) {
    const s8 = new Int8Array(readRef({ ...ref, dtype: 'UINT8' }) as Uint8Array)
    const buf = gbuf(s8.length * 4)
    device.queue.writeBuffer(buf, 0, Float32Array.from(s8))
    hadamardSigns[Number(w)] = buf
  }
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
  return { W, embWqG, embScalesG, embZpG, tgt4G, hadamardSigns, stream, cancel }
}
