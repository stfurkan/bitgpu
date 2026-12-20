// The kernel set: which WGSL kernels a model + device configuration needs, under which names
// the layer runners look them up, and their compilation.
import { SHADERS } from './shaders.generated'
import type { ManifestArch } from './types'
import { specialize, type UnrollOpt } from './unroll'
import { isWebKit } from './runtime'

// The weight-scale kernels are written in core WGSL: scales bound as packed u32, read through
// scale_at(). Where the device has shader-f16 this rewrites that one binding and helper to a
// native f16 array (same buffer bytes, same f32 value, no unpack per read: measured 6-16% of
// decode time on Apple silicon, the scale being read once per inner-loop step). Both patterns
// match code only: the bundled kernels carry no comments (scripts/gen-shaders.ts), the files in
// shaders/ do, and the rewrite is the same for either.
const SCALE_DECL = /^(@group\(0\) @binding\(\d+\) var<storage, read> (scales|embScales): array<)u32(>;)/m
const SCALE_READ = /^fn scale_at\(i: u32\) -> f32 \{ let v = unpack2x16float\((scales|embScales)\[i >> 1u\]\); return select\(v\.x, v\.y, \(i & 1u\) == 1u\); \}$/m
function nativeF16Scales(code: string, name: string): string {
  if (!SCALE_DECL.test(code)) return code // not a weight-scale kernel
  if (!SCALE_READ.test(code)) throw new Error(`bitgpu: internal - ${name} binds packed f16 scales without the standard scale_at() reader`)
  const out = code.replace(SCALE_DECL, '$1f16$3').replace(SCALE_READ, 'fn scale_at(i: u32) -> f32 { return f32($1[i]); }')
  return /^enable f16;/m.test(out) ? out : `enable f16;\n${out}`
}

/** Whether the gated-DeltaNet layers of a head size run the scan kernels (deltanet_qk_norm +
 *  deltanet_scan, and deltanet_recur1 for a decode step: 32 columns x 4 threads per workgroup)
 *  or the general recurrence (slice_cols + deltanet_recur). */
export const deltanetScan = (headDim: number): boolean => headDim % 32 === 0 && headDim <= 128

export interface KernelCfg {
  A: ManifestArch
  useSG: boolean
  sgMax: number
  attSG: number
  attFl: { nsg: number; ln: number } | null
  /** compile the four attention stages (false: only the fused kernel runs past a short context) */
  attStages: boolean
  /** compile the two-kernel short-context form (attn1_scores + attn1_softmix) */
  attShort: boolean
  /** workgroup size of the no-subgroup reduction kernels */
  WG_NS: number
  kv16: boolean
  kv8: boolean
  actF16: boolean
  roll: boolean
  /** ternary weights (Ternary-Bonsai-2): compile the matmul_t2 family for `group` weights per scale */
  ternary: boolean
  group: number
  /** integer decode (matmul_pop), null = float decode */
  pop: PopCfg | null
}
/** Integer decode setup: magnitude bit planes of the int8 activation, and the kernel shape
 *  [outputs per thread group, threads per group] per use - keyed `<mode>:<input width>` (mode 0
 *  split, 1 residual, 2 SwiGLU) or `head` - with `def` for any use not listed. */
export interface PopCfg {
  /** bits per weight of the planes the kernel reads: 2 ternary (+1 / -1 planes), 1 one sign bit */
  wbits: 1 | 2
  mb: number
  def: [number, number]
  shapes: Record<string, [number, number]>
  /** shapes to compile for every mode besides the ones in use: the micro-tuner's candidates */
  tune?: Array<[number, number]>
  /** integer prefill: also compile the batched kernels (matmul_pop_rows) */
  rows?: boolean
}
/** vec4 words per 128 activation elements: sign, magnitude planes, unit scales and, for 1-bit
 *  weights, the unit sums of |q| (MAGP). */
export const popStride = (pop: PopCfg): number => pop.mb + 2 + (pop.wbits === 1 ? 1 : 0)
/** Activation rows per thread of the batched integer kernel for an S-row pass. */
export const popRowsX = (S: number): number => (S <= 2 ? 2 : 4)
/** The compiled name of matmul_pop_rows for a mode and its activation rows per thread. */
export const popRowsKernel = (mode: number, xr: number): string => `matmul_pop_rows_m${mode}x${xr}`
/** Decode attention (attn1_*): positions per chunk of the weighted value sum. Measured on an M1
 *  (1.7B and 8B geometry, f16 and q8): 128 is the fastest at 1000 - 2000 positions, 256 a few
 *  percent ahead at 4000. */
export const ATT_P = 128
/** Positions per workgroup of the subgroup scores kernel: 8 is as fast as 16 or 32 at depth and
 *  the fastest on a short context. */
export const ATT_PC = 8
/** Position lanes of attn1_mix: its workgroup is head_dim / 4 columns x lanes, 64 threads or more. */
export const attLanes = (headDim: number): number => Math.max(1, Math.floor(256 / headDim))
/** Subgroups per workgroup of the scores stage's subgroup form (attn1_scores_sg), or 0 for the
 *  thread-per-row kernel. The columns of a key row must fill whole subgroups and a thread holds
 *  at most 8 query heads; both forms have the rolling window's form (keys rotated at read). A
 *  head wider than one subgroup's columns (head_dim 256 at subgroup size 32: the hybrids)
 *  takes several subgroups per workgroup, where `split` says the device lays subgroups out as
 *  the kernel assumes (probeSubgroupSplit). */
export const attScoresSG = (A: { heads: number; kv_heads: number; head_dim: number }, useSG: boolean, sgMax: number, split: boolean): number => {
  const D4 = A.head_dim / 4,
    G = A.heads / A.kv_heads
  if (!(useSG && sgMax > 0 && D4 % sgMax === 0 && G <= 8 && ATT_PC * G <= 64)) return 0
  const n = D4 / sgMax
  return n === 1 || (split && n <= 4) ? n : 0
}
/** The fused decode attention (attn1_flash: scores, softmax and value sum in one dispatch, a
 *  second only past ATT_P positions): subgroups per position lane and position lanes, or null
 *  where only the four stages can run. Same conditions as attScoresSG, except that it has the
 *  rolling-window form for the f32 / f16 cache (not for q8: one binding too many). The lanes
 *  fill a workgroup of 128 threads where the kernel's workgroup memory allows; `split(n)` says
 *  whether the device lays a workgroup of n subgroups out as the kernel assumes
 *  (probeSubgroupSplit).
 *
 *  Whether a device runs it is decided in engine.ts (it wins on NVIDIA and loses on Apple
 *  silicon). */
export const attFlash = (A: { heads: number; kv_heads: number; head_dim: number; hybrid?: unknown }, useSG: boolean, sgMax: number, roll: boolean, kv8: boolean, split: (n: number) => boolean): { nsg: number; ln: number } | null => {
  const D4 = A.head_dim / 4,
    G = A.heads / A.kv_heads
  if (!(useSG && sgMax > 0 && D4 % sgMax === 0 && G <= 8) || (roll && !A.hybrid && kv8)) return null
  const nsg = D4 / sgMax
  const fits = (ln: number): boolean => D4 * ln <= 256 && 4 * nsg * ATT_P * G + 16 * D4 * ln * G + 4 * D4 * ln <= 16384 && (nsg * ln === 1 || split(nsg * ln))
  let ln = Math.max(1, Math.floor(128 / D4))
  while (ln > 1 && !fits(ln)) ln >>= 1
  return fits(ln) ? { nsg, ln } : null
}
/** Whether a workgroup of nsg * sg threads is nsg subgroups of consecutive threads, which
 *  attn1_scores_sg assumes when it runs more than one subgroup per workgroup. */
export async function probeSubgroupSplit(device: GPUDevice, sg: number, nsg: number): Promise<boolean> {
  const made: GPUBuffer[] = [] // released however the probe ends (up to 0.30.0 a failed map left both buffers to the garbage collector)
  try {
    const module = device.createShaderModule({ code: SHADERS.attn1_sg_probe, label: 'attn1_sg_probe' })
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main', constants: { SG: sg, NSG: nsg } } })
    const n = sg * nsg
    const out = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
    made.push(out)
    const rd = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    made.push(rd)
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] }))
    pass.dispatchWorkgroups(1)
    pass.end()
    enc.copyBufferToBuffer(out, 0, rd, 0, n * 4)
    device.queue.submit([enc.finish()])
    await rd.mapAsync(GPUMapMode.READ)
    const ok = new Uint32Array(rd.getMappedRange()).every((v) => v === 1)
    rd.unmap()
    return ok
  } catch {
    return false
  } finally {
    for (const b of made) b.destroy()
  }
}
/** The compiled name of matmul_pop for a mode and shape. */
export const popKernel = (mode: number, [rows, ks]: [number, number]): string => `matmul_pop_m${mode}r${rows}k${ks}`
/** A shape as the kernel accepts it for a mode: threads per group 1, 2, 4, 8 or 16, and weight
 *  rows per thread (two per output in SwiGLU mode) at most 8 and at most 4 per thread of the
 *  group (its workgroup memory). */
export const popNorm = (mode: number, [rows, ks]: [number, number]): [number, number] => {
  const k = Math.max(1, Math.min(16, 1 << Math.floor(Math.log2(Math.max(1, ks)))))
  const per = mode === 2 ? 2 : 1
  return [Math.max(1, Math.min(rows, Math.floor(8 / per), Math.floor((4 * k) / per))), k]
}
/** The shape a use runs with (see PopCfg). */
export const popShape = (pop: PopCfg, mode: number, K: number, head: boolean): [number, number] => popNorm(mode, pop.shapes[head ? 'head' : `${mode}:${K}`] ?? pop.def)

/** A pipeline to compile: kernel, pipeline constants, and the name it is looked up by when one
 *  kernel is compiled more than once with different constants. */
export type KernelSpec = [name: string, constants?: Record<string, number>, as?: string]

/** The pipelines to compile for this configuration, and the kernel names that depend on it.
 *
 *  A load compiles only what its model family can dispatch: the 1-bit weight kernels are not
 *  compiled for a ternary model (one container per model, src/loader.ts), and the dense layer's
 *  own kernels not for a hybrid one, whose full-attention layers run their own norm + RoPE
 *  (norm_rope) and the decode attention (attn1) for every row, and which never runs prompt
 *  lookup (the small-batch _sm kernels serve its verify rows). Everything a load can still reach
 *  later - the float kernels behind integer decode when a check turns it off, the sampler
 *  kernels behind any generate option, the f32 KV copy - is compiled up front as before. */
export function planKernels(cfg: KernelCfg) {
  const { A, useSG, sgMax, WG_NS, kv16, kv8, actF16, roll, ternary, group, pop, attSG, attFl, attStages, attShort } = cfg
  const ROWS_MR = 4 // output rows per workgroup in the multi-row GEMV
  const dense = !A.hybrid
  const b1 = !ternary // 1-bit weights
  const specs: KernelSpec[] = [['swiglu'], ['copy'], ['argmax_chunks'], ['argmax_pick'], ['sampler_penalty'], ['topk_scan'], ['topk_merge'], ['logsumexp'], ['sampler_sigma'], ['sampler_draw'], ['sampler_penalty_set'], ['quant32']]
  if (b1) specs.push(['matmul_split'], ['matmul_resid'], ['matmul_b1'], ['matmul_split_tiled'], ['matmul_resid_tiled'], ['embed_gather'], ['embed_gather_batch'])
  if (dense) specs.push(['rope'])
  if (useSG) {
    specs.push(['rmsnorm_sg', { SG: sgMax }])
    if (dense) specs.push(['rmsnorm_rope_sg', { SG: sgMax }])
    if (b1) {
      specs.push(['matmul_split_sg', { SG: sgMax }], ['matmul_b1_sg', { SG: sgMax, ROWS: ROWS_MR }], ['matmul_resid_mr_sg', { SG: sgMax, ROWS: ROWS_MR }])
      if (dense) {
        for (const n of ['matmul_split_sm', 'matmul_resid_sm', 'matmul_b1_sm']) specs.push([n, { SG: sgMax }]) // small-batch (M=2..9) verify-pass GEMVs
        specs.push(['matmul_swiglu_mr_sg', { SG: sgMax, ROWS: ROWS_MR }])
      }
    }
  } else {
    if (b1) for (const n of ['matmul_split_wg', 'matmul_resid_wg', 'matmul_b1_wg']) specs.push([n, { WG: WG_NS }])
    specs.push(['rmsnorm_wg', { WG: WG_NS }])
  }
  if (kv16) {
    // f16-KV variants (compiled only when the device has shader-f16; `enable f16;` fails otherwise)
    specs.push(['copy_kv16'])
    if (useSG) specs.push(['rmsnorm_rope_sg_kv16', { SG: sgMax }])
  }
  if (kv8) {
    // q8-KV variants (pure core WGSL: pack4x8snorm; no adapter feature needed)
    specs.push(['copy_kv8'])
    if (dense && useSG) specs.push(['rmsnorm_rope_sg_kv8', { SG: sgMax }])
  }
  if (actF16) {
    // f16-activation decode matmuls (shader-f16; subgroup path only) - the input-side f16 variants
    // of the 1-bit layer GEMVs, plus the rmsnorm that feeds them an f16 activation (the hybrid
    // runs those two; the SwiGLU and residual forms are the dense layer's).
    for (const n of ['rmsnorm_sg_af16', 'matmul_split_sg_af16']) specs.push([n, { SG: sgMax }])
    if (dense) for (const n of ['matmul_swiglu_mr_sg_af16', 'matmul_resid_mr_sg_af16']) specs.push([n, { SG: sgMax, ROWS: ROWS_MR }])
  }
  // Rolling-window (sinks) attention reads rotate K at read time, so it has its own kernel per
  // mode+path. The sg roll kernels keep the rotate partner in-lane only when SG <= head_dim/2;
  // outside that geometry the wg roll kernel takes over (attention only - everything else
  // keeps the sg path).
  const rollSG = useSG && sgMax <= A.head_dim / 2
  // Cache-touching kernel names resolve once by KV storage mode. q8's writers need extra
  // bindings (the block-scale buffers), so its call sites branch instead of renaming.
  const ATT =
    roll ?
      kv16 ? (rollSG ? 'attention_sg_kv16_roll' : 'attention_wg_kv16_roll')
      : kv8 ? (rollSG ? 'attention_sg_kv8_roll' : 'attention_wg_kv8_roll')
      : rollSG ? 'attention_sg_roll' : 'attention_wg_roll'
    : kv16 ? (useSG ? 'attention_sg_kv16' : 'attention_wg_kv16')
    : kv8 ? (useSG ? 'attention_sg_kv8' : 'attention_wg_kv8')
    : useSG ? 'attention_sg' : 'attention_wg'
  // The prefill attention of the dense layer (dense.ts): only the kernel of this KV mode and
  // window (up to 0.30.0 the f32 form was compiled beside the f16 / q8 / rolling one it never ran).
  // The _wg kernels have a fixed 64-thread workgroup (per-thread acc covers head_dim <= 128).
  if (dense) specs.push(ATT.includes('_sg') ? [ATT, { SG: sgMax }] : [ATT])
  const ROPE_K = kv16 ? 'rmsnorm_rope_sg_kv16' : 'rmsnorm_rope_sg' // fused-path K write into the cache (f32/f16; q8 branches)
  const COPY_KV = kv16 ? 'copy_kv16' : 'copy' //                      K/V append into the cache (f32/f16; q8 branches)
  if (A.hybrid) {
    // qwen3_5 hybrid backbone kernels (gated DeltaNet linear layers + gated full attention).
    for (const n of ['conv1d_causal', 'deltanet_gbeta', 'norm_rope', 'split_head', 'gate_sigmoid']) specs.push([n])
    // the recurrence: the scan kernels (and the decode step's single-token form), or the general one
    // (the scan is built for the model's key head dim: see deltanet_scan.wgsl)
    if (deltanetScan(A.hybrid.linear_head_dim)) specs.push(['deltanet_qk_norm'], ['deltanet_scan', { DK: A.hybrid.linear_head_dim }], ['deltanet_recur1'])
    else specs.push(['slice_cols'], ['deltanet_recur', { WGV: A.hybrid.linear_head_dim }])
    specs.push(['deltanet_ab_gbeta'])
    specs.push(['deltanet_norm_gate', { WG: 64 }])
  }
  // the decode step's attention, whose time does not grow with the context (every model)
  {
    const sfx = kv8 ? '_kv8' : kv16 ? '_kv16' : ''
    const G = A.heads / A.kv_heads,
      D4 = A.head_dim / 4,
      LN = attLanes(A.head_dim)
    if (attFl) specs.push([`attn1_flash${sfx}`, { SG: sgMax, NSG: attFl.nsg, LN: attFl.ln, G, P: ATT_P, ...(kv8 ? {} : { ROLL: roll && !A.hybrid ? 1 : 0 }) }], ['attn1_flash_reduce', { P: ATT_P }])
    // the thread-per-row scores kernel: the short form's, and the four stages' where the subgroup one cannot run
    if (attShort || (attStages && !attSG)) specs.push([`attn1_scores${sfx}`, { ROLL: roll && !A.hybrid ? 1 : 0, G }])
    if (attShort) specs.push([`attn1_softmix${sfx}`])
    if (attStages) {
      if (attSG) specs.push([`attn1_scores_sg${sfx}`, { ROLL: roll && !A.hybrid ? 1 : 0, SG: sgMax, G, PC: ATT_PC, NSG: attSG }])
      specs.push(['attn1_soft'], [`attn1_mix${sfx}`, { G, P: ATT_P, D4, LN }], ['attn1_reduce', { P: ATT_P, LN }])
    }
  }
  // short-segment prefill GEMMs: the multi-row scalar kernels at 4 and 8 rows per thread
  if (b1) for (const n of ['matmul_split_mr', 'matmul_resid_mr']) for (const rows of [4, 8]) specs.push([n, { ROWS: rows }, `${n}${rows}`])
  if (ternary) {
    // The Ternary-Bonsai-2 family: its own matmul kernels (GROUP = weights per f16 scale), the
    // embedding gather, the Hadamard rotation, the dense a/b projection and the value-head regroup.
    const G = { GROUP: group }
    for (const n of ['matmul_t2_split', 'matmul_t2_resid', 'matmul_t2_split_tiled', 'matmul_t2_resid_tiled', 'embed_gather_t2', 'embed_gather_t2_batch']) specs.push([n, G])
    for (const n of ['matmul_t2_split_mr', 'matmul_t2_resid_mr']) for (const rows of [4, 8]) specs.push([n, { ...G, ROWS: rows }, `${n}${rows}`])
    if (useSG) {
      for (const n of ['matmul_t2_split_sg', 'matmul_t2_swiglu_sg']) specs.push([n, { ...G, SG: sgMax }])
      specs.push(['matmul_t2_resid_mr_sg', { ...G, SG: sgMax, ROWS: ROWS_MR }])
    } else {
      for (const n of ['matmul_t2_split_wg', 'matmul_t2_swiglu_wg', 'matmul_t2_resid_wg']) specs.push([n, { ...G, WG: WG_NS }])
    }
    for (const n of ['hadamard', 'matmul_f32', 'gdn_regroup']) specs.push([n])
    if (A.hadamard) specs.push(['hadamard_wg', { LN: hadamardThreads(A.hadamard.block_size), BSZ: A.hadamard.block_size, MB: pop?.mb ?? 7 }])
  }
  if (pop) {
    // integer decode: one matmul_pop pipeline per (mode, shape) in use; the 1-bit models also
    // need the quantizer (the ternary ones quantize in their rotation)
    const want = new Map<string, KernelSpec>()
    const magp = pop.wbits === 1 ? 1 : 0
    const add = (mode: number, sh: [number, number]): void => {
      const shape = popNorm(mode, sh)
      want.set(popKernel(mode, shape), ['matmul_pop', { GROUP: group, WBITS: pop.wbits, MB: pop.mb, MAGP: magp, MODE: mode, ROWS: shape[0], KS: shape[1] }, popKernel(mode, shape)])
    }
    for (const mode of [0, 1, 2]) add(mode, pop.def)
    for (const [key, sh] of Object.entries(pop.shapes)) add(key === 'head' ? 0 : Number(key.split(':')[0]), sh)
    for (const sh of pop.tune ?? []) for (const mode of [0, 1, 2]) add(mode, sh)
    specs.push(...want.values())
    // Integer prefill: a thread takes 4 activation rows x 2 outputs (one SwiGLU feature, which
    // is two weight rows), the fastest shape measured on an M1 for 1-bit and ternary weights;
    // 2 activation rows for a two-row pass.
    if (pop.rows) for (const mode of [0, 1, 2]) for (const xr of [2, 4]) specs.push(['matmul_pop_rows', { GROUP: group, WBITS: pop.wbits, MB: pop.mb, MAGP: magp, MODE: mode, ROWS: mode === 2 ? 1 : 2, XR: xr }, popRowsKernel(mode, xr)])
    if (pop.wbits === 1) specs.push(['quant_planes', { MB: pop.mb, MAGP: magp, TPU: quantThreads() }])
  }
  return { specs, ROWS_MR, ATT, ROPE_K, COPY_KV }
}

/** Threads per 32-element unit of quant_planes (its TPU): 4, and 8 on WebKit, where the unrolled
 *  kernel runs a third faster with them (Safari 27.2, M1: 11 us per dispatch against 16; Chrome
 *  is level between the two). The result is the same bit for bit at every setting. */
export const quantThreads = (): number => (isWebKit() ? 8 : 4)

/** Threads per workgroup of hadamard_wg for a block size: as many as a workgroup may hold (256).
 *  Each owns block / threads elements (at most 16, its register stage); a GPU thread is slow in
 *  series, so more threads with less work each is faster (M1, block 512: 1.65 ms per token of
 *  rotation at 128 threads, 1.27 ms at 256). */
const hadamardThreads = (block: number): number => Math.min(256, block)

/** What to unroll in one kernel: fixed, or chosen from the constants it is compiled with. */
export type UnrollPlan = UnrollOpt | ((constants: Record<string, number>) => UnrollOpt)

/** The kernels whose loops WebKit gets written out (src/unroll.ts), each with the loops that stay
 *  loops. Listed one by one, each measured in Safari 27.2 on an M1 and checked bit for bit
 *  against its source form (scripts/verify-kernels.mjs):
 *    matmul_pop       every loop but the block loop (its count comes from a uniform)
 *    matmul_pop_rows  the lane loop `j` and the activation-row loop `x` stay: with them written
 *                     out a thread holds more values than it has registers (2-5x slower). With
 *                     two scales per block (GROUP = 64) the accumulate loop `ra` stays too:
 *                     written out, its two-product sum is fused differently (Chrome on Metal)
 *                     and the rows stop matching matmul_pop
 *    attn1_mix_kv8    is not listed for the same reason: unrolled, its values change in the last bit
 *    quant_planes     the element, plane and reduction loops
 *    hadamard_wg, rmsnorm_wg  the stage and reduction loops
 *    deltanet_scan    the state-row loops
 *  Every name here needs a comparison in scripts/verify-kernels.mjs (it fails without one). */
export const WEBKIT_UNROLL: Record<string, UnrollPlan> = {
  matmul_pop: {},
  matmul_pop_rows: (c) => ({ skip: c.GROUP === 64 ? ['j', 'x', 'ra'] : ['j', 'x'] }),
  quant_planes: {},
  hadamard_wg: {},
  rmsnorm_wg: {},
  // the prefill DeltaNet scan's state-row loops (the token loop's bound is a uniform: it stays a
  // loop): Safari 27.2 / M1, 2B, 256-token prefill 1,184-1,198 ms as written, 1,135-1,143 unrolled
  deltanet_scan: {},
  // decode attention, the four stages (their softmax tree and per-head loops): 5% of a 1.7B step
  attn1_scores: {},
  attn1_scores_kv8: {},
  attn1_scores_kv16: {},
  attn1_soft: {},
  attn1_mix: {},
  attn1_mix_kv16: {},
  attn1_reduce: {},
}

/** Compile every planned pipeline in parallel. `scaleF16`: read weight scales as a native f16
 *  array. `unroll`: the kernels to specialize first (WebKit), by shader name; '*' = any other. */
export async function compilePipelines(device: GPUDevice, specs: KernelSpec[], scaleF16: boolean, unroll: Record<string, UnrollPlan> | null = null): Promise<Record<string, GPUComputePipeline>> {
  const pipelines: Record<string, GPUComputePipeline> = {}
  // async pipeline creation: compile in parallel, non-blocking -> faster, stall-free cold start (MDN-recommended)
  const mkPipe = async (name: string, constants?: Record<string, number>, as = name): Promise<void> => {
    let code = SHADERS[name]
    if (code === undefined) throw new Error(`shader not found: ${name}`)
    if (scaleF16) code = nativeF16Scales(code, name)
    const un = unroll ? (unroll[name] ?? unroll['*']) : undefined
    if (un) ({ code, constants } = specialize(code, constants, typeof un === 'function' ? un(constants ?? {}) : un))
    const module = device.createShaderModule({ code, label: name }) // label so errors name the shader
    const info = await module.getCompilationInfo()
    const err = info.messages.find((m) => m.type === 'error')
    if (err) throw new Error(`WGSL compile error in ${name} (L${err.lineNum}:${err.linePos}): ${err.message}`)
    pipelines[as] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main', constants } })
  }
  await Promise.all(specs.map(([n, c, as]) => mkPipe(n, c, as))) // parallel compile of all pipelines
  return pipelines
}
