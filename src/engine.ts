// WebGPU runtime for 1-bit Qwen3-family models (Bonsai 1.7B/4B/8B and any q1 export whose
// manifest passes the load-time contract). Loads binary (1-bit) weights via the manifest,
// runs the forward with the validated kernels, keeps a persistent KV cache, and generates
// autoregressively. Decode is dispatch-overhead-bound, so the matmuls are fused (q/k/v in one
// dispatch, gate/up in one, the residual add folded into o_proj/down_proj) and the decode loop
// is GPU-resident (GPU argmax + embedding gather) with deferred CPU sync + pooled resources.
//
// This is a faithful port of the validated engine.js: the kernel sequence and numerics are
// unchanged (bit-exact). Only the shader source (now inlined, not fetched), the configuration
// (now typed options, not URL params), and the public surface differ.
//
// This file is the orchestration: options, device negotiation, the KV cache, prefill, the
// decode loops and snapshots. Loading lives in src/loader.ts, the kernel set in
// src/pipelines.ts, dispatch in src/runtime.ts, the kernel choice per op in src/ops.ts, and
// the per-architecture layer runners in src/layers/.
import { deviceRequest, probeAdapter } from './adapter'
import { DeviceLostError, GpuOutOfMemoryError, WebGPUUnavailableError } from './errors'
import { fetchBytes, fetchJson } from './fetch'
import { createDenseLayer } from './layers/dense'
import { createHybridLayer, hybridScratchPerTok as hybridScratchBytesPerTok, RECUR_FLUSH } from './layers/hybrid'
import { checkManifest, createAuxReader, createWeightLoader, DEFAULT_MAX_SEQ, finalNormName, isHeadShared, kvLayerIndices, largestBinding, openDataStream, planWeights, PREFILL_SEG, signTables, synthRope, weightFormat } from './loader'
import { createOps, type KvCache, type LayerEnv } from './ops'
import { attFlash, attScoresSG, compilePipelines, planKernels, probeSubgroupSplit, WEBKIT_UNROLL, type PopCfg } from './pipelines'
import { POP_CANDIDATES, POP_WEBKIT, staleFail, tuneGet, tuneKey, tunePop, tuneSet, type PopUse } from './tune'
import { draftNgram, pldWorthIt, PLD_PROBATION } from './pld'
import { createRuntime, isWebKit } from './runtime'
import { MT19937, affectedIds, applyDry, ngramBans, sampleFromCandidates } from './sampler'
import type {
  DeviceLostInfo,
  Engine,
  EngineCapabilities,
  EngineOptions,
  ForwardResult,
  GenerateOptions,
  GenerateResult,
  KvSnapshot,
  Manifest,
  PromptEmbeds,
  TokenLogprobs,
} from './types'


interface RawGenResult {
  prefillMs: number
  decodeMs: number
  tokPerSec: number
  tokens: number[]
  firstArgmax: number
  recMs: number
  gpuMs: number
  rbMs: number
  spec?: { steps: number; drafted: number; accepted: number; bailed?: boolean }
  /** The sampler RNG as it stands after this call - promptLookup:'auto' hands it to the plain
   *  continuation so the draw stream continues exactly where the probation left off. */
  rng?: MT19937
  /** Hybrid backbone: the turn stopped before emitting anything, so the recurrent state holds the
   *  prompt's last token (see rebuildState). */
  stale?: boolean
  /** Per-emitted-token logprob records (sampled path only, when GenerateOptions.logprobs set). */
  lp?: TokenLogprobs[]
  /** True GPU time per decoded token (ms), from timestamp-query - populated only by profileDecode
   *  on a timestamp-capable device; 0 otherwise. Unlike gpuMs (CPU wall-clock around the submit,
   *  which includes queue latency) this is the actual on-GPU compute time of the decode passes. */
  tsMs?: number
}

/** Internal engine handle: the public {@link Engine} surface plus diagnostics used by the
 *  correctness/benchmark harness. The diagnostics are intentionally not in the public type. */
interface EngineInternal extends Engine {
  device: GPUDevice
  /** Throws the engine's DeviceLostError once its device is lost (bitgpu/chat checks it first). */
  alive(): void
  /** The conversation's tokens in the KV window (bitgpu/chat's ChatResult.contextTokens): the
   *  history (its last token's K/V is written by the next turn); under overflow 'sinks' the
   *  filled slots plus that token, at most maxSeqLen. 0 with no conversation. */
  readonly contextTokens: number
  adapter: GPUAdapter
  /** What bitgpu/vision needs from the engine: the width of an embedding row, and the URL of
   *  the model's vision file when the manifest names one (resolved next to the weights). */
  visionHost: {
    hidden: number
    mmprojUrl: string | null
    ok: boolean
    /** throws the engine's DeviceLostError once the device is lost */
    alive(): void
    /** `p`, or the engine's DeviceLostError when the device is lost first (or `p` fails because of
     *  it); an error `notLoss` accepts is thrown without waiting for a loss */
    guard<R>(p: Promise<R>, notLoss?: (e: unknown) => boolean): Promise<R>
  }
  /** Raw decode with the per-kernel profiling switch (`full`) and sync depth exposed. */
  profileDecode(ids: number[], nTokens: number, full?: Set<string> | null, syncN?: number): Promise<RawGenResult>
  /** Debug: GPU base + penalized logits + top-K for a prefill, to diff the sampler kernels vs CPU math. */
  debugSampler(ids: number[], genOpts: GenerateOptions): Promise<{ base: Float32Array; penalized: Float32Array; candIds: Uint32Array; candVals: Float32Array }>
  /** Debug: integer decode on or off for everything that follows (the float kernels are always compiled). */
  debugPop(on: boolean): void
  /** Debug: the integer decode kernel's shape per kind of matrix (see PopCfg), null on the float path. */
  popShapes: Record<string, [number, number]> | null
  /** Debug: the decode attention scores kernel: 'rows' (thread per key row), 'sg<n>' (n subgroups per workgroup) or 'flash<n>' (the fused kernel). */
  attScores: string
  /** Debug: integer prefill is live (the prompt rows run matmul_pop_rows). */
  popPrefill: boolean
  /** Debug: what reusePrefix may reuse: the exact rows, the checkpoints, a checkpoint's bytes,
   *  and whether decode-written rows count (see `rows` in createEngine). */
  readonly debugReuse: { rows: number; checkpoints: Array<{ pos: number; prefix: boolean }>; ckBytes: number; rowsExact: boolean }
  /** Debug: `ids` prefilled from an empty cache as ONE segment, in prefill's arithmetic; the logits of every row. */
  debugPrefill(ids: number[]): Promise<Float32Array>
  /** Debug: one teacher-forced decode step and its logits (the integer-decode quality check). */
  debugStep(tok: number, pos: number, o?: { pop?: boolean; snr?: boolean; sim?: boolean }): Promise<{ logits: Float32Array; snr: Array<[string, number]> }>
}

// WebKit (Safari, and every browser on iOS) loses the GPU device when ONE submission runs for
// about 3 seconds: measured on Safari 27.2 / M1, a 1.7B prefill segment passes at 128 tokens
// (2.7 s) and dies at 144 (3.0 s); the 4B passes at 40 (2.5 s) and dies at 56 (3.5 s). The failure
// is not a clean error - popErrorScope/mapAsync reject with WebKit-internal messages or the turn
// simply hangs. A fixed smaller segment cannot be right for every model and device, so prefill
// segments there are sized by TIME: see segSizer. Chromium runs the same segments for much
// longer without trouble and gets real throughput from large ones, so it keeps the full segment.
const WEBKIT_SEG_BUDGET_MS = 1000 // target GPU time per prefill segment (3x under the observed limit)
const SEG_PROBE = 4 // first segment under a time budget: small, so even a slow device's probe stays far under the limit
// Prefill submissions (one layer each, outside WebKit) the GPU may hold at once: two keep it busy
// while the next layer is encoded (one in flight left it idle between layers: 2.7 % slower on
// the Ternary-Bonsai-2 2B), and an abort waits for at most these to finish.
const PREFILL_IN_FLIGHT = 2
// The buffer wake (see wake in createEngine): after a pause this long, a call first reads one word
// of each of the engine's buffers in submissions sized by time, each of at most WAKE_MAX bytes (a
// larger buffer alone). M1, 8 GB, Safari 27.2 under memory pressure: 16 MB took up to 0.7 s,
// 64 MB 2.9 to 6.6 s (one of those lost the device).
const WAKE_IDLE_MS = 2000
const WAKE_BUDGET_MS = 500
const WAKE_MAX = 16 << 20
// Magnitude bit planes of the quantized activation on the 1-bit models: 8 (values in -255..255)
// where the rotated ternary models use 7. Their activations are not Hadamard-rotated, so a unit
// of 32 is less evenly filled; with 7 planes the worst projection measured 37.7 dB on the 1.7B
// gate prompt, under the 38 dB bar. A plane costs no measurable time (the matmul is memory-bound).
const POP_MB_B1 = 8
// NVIDIA: up to how many cached positions a query takes the two-kernel short attention form (see createEngine).
const ATT_SHORT_NVIDIA = 1024
const POP_SELFCHECK_ROWS_COS = 0.9999 // integer prefill vs integer decode steps on the same tokens: the same arithmetic, so 1 up to float summation order
const POP_SELFCHECK_COS = 0.995 // integer vs float logits at load: 20 dB; measured values are far above, broken kernels far below
// How long a call that failed waits for a device loss to be reported before throwing its own
// error (a mapAsync on a lost device can reject before device.lost resolves). Error paths only.
// Firefox 162 (M1) resolves device.lost 92-96 ms after destroy() while a pending mapAsync rejects
// at once ("Buffer unmapped"); Chrome within 1 ms.
const LOST_GRACE_MS = 250
// Errors that cannot be a device loss skip that wait: a call's refusal of its own inputs or of
// the engine's state for them, and what the caller's onToken / candidateFilter throw (up to
// 0.30.1 they all reached the caller LOST_GRACE_MS late). Any other error keeps the wait.
const notLost = new WeakSet<object>()
const refuse = <E>(e: E): E => {
  if (e instanceof Object) notLost.add(e)
  return e
}
// An input refusal (see refuse).
const no = (m: string, T: ErrorConstructor = Error): Error => refuse(new T(m))
const SINKS_ = " under overflow 'sinks'"
const HYB = ' the qwen3_5 hybrid backbone'
const own = <F extends (...a: never[]) => unknown>(f: F | undefined): F | undefined =>
  f &&
  (((...a: Parameters<F>) => {
    try {
      return f(...a)
    } catch (e) {
      throw refuse(e)
    }
  }) as F)
const TOPK_CHUNK = 128 // logits per thread in the top-K scans (topk_scan): short loops, a GPU thread is slow in series
// Target GPU time for ONE submission, 0 = no limit. Prefill segments, chained decode steps and
// prompt-lookup verify rows are all sized against it. __SEG_BUDGET_MS forces it on any browser
// (the gates use it to run the WebKit sizing in Chrome).
const submitBudgetMs = (): number => (globalThis as { __SEG_BUDGET_MS?: number }).__SEG_BUDGET_MS ?? (isWebKit() ? WEBKIT_SEG_BUDGET_MS : 0)

/** What the GPU draw needs (sampler_draw): see generateImpl. */
interface GpuSample {
  K: number
  temperature: number
  topP: number
  minP: number
  /** no draw: the best candidate after the penalties */
  greedy: boolean
  penalty: number
  presence: number
  seed: number | undefined
  /** the whole conversation up to this turn's prompt (the penalty set's seed) */
  history: number[]
}
// Whether a sampled (or penalized greedy) turn can take the GPU draw: only when every option it
// sets is implemented there identically. Anything else - a full-vocabulary draw (topK outside
// 1..256), a penalty window (penaltyLastN), no-repeat n-grams, DRY, top-n-sigma - keeps the
// per-step CPU path; candidateFilter and logprobs are ruled out by the caller.
// globalThis.__GPU_SAMPLE = false: the CPU path always.
function gpuSampleOk(o: GenerateOptions): boolean {
  if ((globalThis as { __GPU_SAMPLE?: boolean }).__GPU_SAMPLE === false) return false
  const k = o.topK
  if (k !== undefined && !(Number.isInteger(k) && k >= 1 && k <= 256)) return false
  if ((o.noRepeatNgramSize ?? 0) > 0 || (o.dryMultiplier ?? 0) > 0 || (o.topNSigma ?? 0) > 0) return false
  if (Math.floor(o.penaltyLastN ?? 0) > 0) return false
  const t = o.temperature
  // the kernel multiplies by 1 / T in f32: a temperature whose reciprocal overflows f32 (under
  // about 2.9e-39) takes the CPU path, which handles that limit (sampleFromCandidates)
  if (t != null && t > 0 && !Number.isFinite(Math.fround(1 / t))) return false
  for (const v of [o.topP ?? 1, o.minP ?? 0, o.repetitionPenalty ?? 1, o.presencePenalty ?? 0]) if (!Number.isFinite(v)) return false
  return true
}
// The token ids a call was given: an array or typed array of numbers in [0, vocab). What 0.30.0
// read as an id still passes: an id that is not a whole number but lies in that range (the GPU
// reads it truncated) and a numeric string (converted). Anything else gathered a row outside
// the embedding table (an id at or past the vocabulary, a negative one), or row 0 (NaN,
// Infinity, null, a boolean), or failed later with a TypeError (no array).
function checkIds(ids: unknown, vocab: number, what: string): void {
  if (!Array.isArray(ids) && !(ArrayBuffer.isView(ids) && !(ids instanceof DataView))) throw no(`${what}: token ids must be an array`, TypeError)
  const a = ids as ArrayLike<unknown>
  for (let i = 0; i < a.length; i++) {
    const t = a[i]
    const v = typeof t === 'number' ? t : typeof t === 'string' && t.trim() ? Number(t) : NaN
    if (!(v >= 0 && v < vocab)) throw no(`${what}: token id ${t} at ${i} is not in [0, ${vocab})`, RangeError)
  }
}
// A generate call's options that 0.30.0 crashed on or turned into garbage, refused up front
// (before anything is changed). Each is checked once per call.
function checkGenerateOptions(o: GenerateOptions, roll: boolean, usesTopK: boolean): void {
  const bad = (what: string): never => {
    throw no(`generate: invalid ${what}`, RangeError)
  }
  const mt = o.maxTokens == null ? 0 : Number(o.maxTokens)
  if (Number.isNaN(mt) || (roll && mt === Infinity)) bad(`maxTokens ${o.maxTokens}${roll ? " (finite under overflow 'sinks')" : ''}`)
  if (o.seed === Infinity) bad('seed Infinity')
  const k = o.topK == null ? 1 : Number(o.topK)
  if (usesTopK && (Number.isNaN(k) || (Number.isFinite(k) && !Number.isInteger(k)))) bad(`topK ${o.topK} (a whole number)`)
  const p = o.repetitionPenalty
  if (p !== undefined && !(p > 0)) bad(`repetitionPenalty ${p} (above 0)`)
  const pl = o.promptLookup
  if (typeof pl === 'object' && pl?.maxDraft !== undefined && Number.isNaN(pl.maxDraft)) bad('promptLookup.maxDraft NaN')
}
/** Load a 1-bit model and return an {@link Engine}. Pass a model URL string for defaults. */
export async function createEngine(options: EngineOptions | string): Promise<Engine> {
  // Any load failure after the device exists (WGSL compile error, manifest validation, truncated
  // download, allocation OOM) must destroy the device, or the partially-loaded weights stay
  // resident until GC collects the GPUDevice - undermining the catch-OOM-and-retry-smaller advice
  // in errors.ts, since the retry contends with the dead engine's VRAM.
  const holder: LoadHolder = {}
  try {
    // A device lost during the load fails it with the DeviceLostError at once, wherever the load
    // waits: WebKit can leave a lost device's mapAsync, onSubmittedWorkDone and popErrorScope
    // pending for good (up to 0.30.2 a loss after the weights were in left createEngine waiting).
    return await Promise.race([createEngineInner(options, holder), new Promise<never>((_, reject) => (holder.die = reject))])
  } catch (e) {
    holder.cancelData?.() // the weights request starts early (see createEngineInner): stop the download
    holder.failed = true // the device destroyed here is not a device loss to report
    holder.device?.destroy()
    throw e
  }
}
/** What a failed load has to release. */
interface LoadHolder {
  device?: GPUDevice
  cancelData?: () => void
  failed?: boolean
  die?: (e: Error) => void
}
async function createEngineInner(options: EngineOptions | string, holder: LoadHolder): Promise<Engine> {
  const opts: EngineOptions = typeof options === 'string' ? { modelUrl: options } : options
  const modelDir = opts.modelUrl ? opts.modelUrl.replace(/\/$/, '') : null
  if (!modelDir && !opts.manifestUrl && !opts.manifest)
    throw new Error('createEngine: provide modelUrl, manifestUrl, or an in-memory manifest')
  if (opts.manifest && !modelDir && !opts.dataUrl)
    throw new Error('createEngine: an in-memory manifest needs dataUrl (or modelUrl) for the weights file')
  // Options that made the first generate (syncSteps) or the load (maxSeqLen) throw a GPU error,
  // refused up front. Values below 1 are raised to 1 as before; a fractional maxSeqLen worked as
  // its whole part and is taken as that.
  const SYNC_N = Math.max(1, opts.syncSteps ?? 4) // decode: chain N steps per CPU sync
  const seqOpt = Math.max(1, opts.maxSeqLen ?? DEFAULT_MAX_SEQ)
  if (!Number.isInteger(SYNC_N) || Number.isNaN(seqOpt)) throw new RangeError(`createEngine: invalid ${Number.isNaN(seqOpt) ? `maxSeqLen ${opts.maxSeqLen}` : `syncSteps ${opts.syncSteps} (a whole number)`}`)
  const maxSeqLen = Math.floor(seqOpt) // KV-cache length cap (VRAM ~ maxSeqLen x layers x kv_heads x head_dim x KVB)
  // recurrent-state checkpoints kept for reusePrefix on the hybrid models (see `cks` below)
  const ckMax = opts.stateCheckpoints ?? 1
  if (!Number.isSafeInteger(ckMax) || ckMax < 0) throw new RangeError(`createEngine: invalid stateCheckpoints ${opts.stateCheckpoints} (a whole number, 0 or more)`)
  const powerPreference = opts.powerPreference ?? 'high-performance'
  const getJson = opts.fetchJson ?? ((url: string) => fetchJson(url, 'bitgpu', { rejectHtml: true }))
  // The aux file is small (1.5-30 KB for the published models). Its download reports progress
  // as its own phase, so a 'weights' event's byte counts are always the weights file's.
  const getBytes = opts.fetchArrayBuffer ?? ((url: string) => fetchBytes(url, 'bitgpu', { onProgress: (loaded, total) => opts.onProgress?.({ phase: 'aux', loaded, total }) }))

  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new WebGPUUnavailableError('WebGPU is not available (no navigator.gpu). Use a WebGPU-capable browser over a secure context.')
  }

  opts.onProgress?.({ phase: 'manifest' })
  const manifest = opts.manifest ?? ((await getJson(opts.manifestUrl ?? `${modelDir}/manifest.json`)) as Manifest)
  opts.onProgress?.({ phase: 'weights' })
  const dataUrl = opts.dataUrl ?? `${modelDir}/${manifest.data_file}`
  // The vision file's URL (bitgpu/vision fetches it), resolved next to the weights. Resolved
  // here, before anything is downloaded: one that does not parse used to fail the load at its
  // very end, after the weights had streamed in.
  let mmprojUrl: string | null = null
  if (manifest.vision?.mmproj) {
    try {
      mmprojUrl = new URL(manifest.vision.mmproj, new URL(dataUrl, globalThis.location?.href ?? 'http://localhost/')).href
    } catch {
      throw new Error(`bitgpu: manifest vision.mmproj ${manifest.vision.mmproj} is not a URL`)
    }
  }
  // Cold-start overlap, part 1: the weights are the long pole of a first load, so their request
  // goes out as soon as the manifest names the file - while the aux file is fetched, the adapter
  // and device are negotiated and the pipelines compile - instead of after all of that. Nothing
  // reads the body until the weight buffers exist (the stream's own backpressure holds it), and
  // a load that fails before then cancels it (holder.cancelData).
  const dataStreamP = openDataStream(opts, dataUrl)
  dataStreamP.catch(() => {}) // reported where the stream is awaited, not as an unhandled rejection
  let cancelRead: (() => void) | null = null
  holder.cancelData = (): void => {
    cancelRead?.() // a stream already being read is locked: cancel through its reader
    void dataStreamP.then((s) => s.cancel()).catch(() => {})
  }
  // Only the SMALL aux file (LUTs, ~160KB) is buffered; the ~290MB data file STREAMS through
  // per-tensor routes straight into GPU buffers further down (see the streaming weight loader).
  let aux: ArrayBuffer
  if (opts.aux) {
    // In-memory aux (bitgpu/gguf computes the LUTs instead of fetching them). Normalize a view
    // to a tight ArrayBuffer so the offset math below stays identical to the fetched path.
    aux = opts.aux instanceof Uint8Array ? new Uint8Array(opts.aux).buffer : opts.aux
  } else {
    aux = await getBytes(opts.auxUrl ?? `${modelDir}/${manifest.aux_file}`)
  }
  const A = manifest.arch
  const T = manifest.tensors
  const FINAL_NORM = finalNormName(A)
  checkManifest(manifest)
  // 1-bit (Bonsai) or ternary (Ternary-Bonsai-2): each format runs its own kernel family.
  const fmt = weightFormat(manifest)
  // Rotary dims actually rotated: full head_dim for dense qwen3, the partial rotary_dim for hybrid.
  const ROPE_D = A.hybrid?.rotary_dim ?? A.head_dim

  const auxReader = createAuxReader(aux)

  const probe = await probeAdapter(powerPreference)
  const { adapter } = probe
  const sgMax = probe.subgroupMaxSize
  const forceNoSG = opts.forceNoSubgroups ?? false
  // No-subgroup reduction workgroup size. Snapped to a power of two in [32, 256]: the _wg kernels'
  // tree reductions halve the stride each step, so any other size silently drops partial sums.
  const WG_NS = Math.min(256, Math.max(32, 1 << Math.round(Math.log2(opts.noSubgroupWorkgroupSize ?? 64))))
  // uniform 16/32/64 (16 = Arm Mali) -> head_dim/SG<=8. The subgroup attention kernel covers
  // dimension lane + t*SG for t in [0, D/SG), so head_dim must divide evenly (128 always does;
  // an exotic head_dim like 80 takes the strided _wg fallback instead of silently dropping dims).
  const useSG = probe.subgroups && probe.subgroupMinSize === sgMax && (sgMax === 16 || sgMax === 32 || sgMax === 64) && A.head_dim % sgMax === 0 && !forceNoSG
  // f16 KV STORAGE (math stays f32; one rounding at cache-write). 'f16' silently falls back to
  // f32 where shader-f16 is missing, so callers can request it unconditionally.
  // On the hybrid only the full-attention layers hold KV (see kvLayers); they read it through
  // the same decode attention kernels as the dense models (attn1, q8 forms included), so 'q8'
  // works there. f16 storage is not enabled for the hybrid (no gate covers it), so 'f16' falls
  // back to f32 on it (use 'q8' for a quantized hybrid cache).
  const kv16 = opts.kvCache === 'f16' && !A.hybrid && probe.shaderF16
  // q8: packed snorm8 K/V with one f32 scale per 32-element block (q8_0-style). Pure core WGSL
  // (pack4x8snorm), so unlike f16 it needs no adapter feature - available everywhere.
  const kv8 = opts.kvCache === 'q8'
  // Rolling window with attention sinks (StreamingLLM): keys cached UNROPED, rotated at read
  // by cache-relative position, middle evicted in batches. See the attention_*_roll shaders.
  const roll = opts.overflow === 'sinks'
  const SINKS = roll ? Math.max(1, Math.floor(opts.sinkTokens ?? 4)) : 0
  if (roll && A.hybrid)
    throw new Error("bitgpu: overflow 'sinks' is not yet supported for the qwen3_5 hybrid backbone (the full-attention read path has no sink/roll K-rotation, and windowing only the full layers while the linear layers keep full-history state is unvalidated)")
  if (roll && maxSeqLen < SINKS + 64)
    throw new Error(`bitgpu: overflow 'sinks' needs maxSeqLen >= sinkTokens + 64 (got ${maxSeqLen} with ${SINKS} sinks)`)
  const KVB = kv16 ? 2 : kv8 ? 1 : 4 // bytes per cached K/V element (q8 block scales tracked separately)
  // f16 activation-compute for the decode matmuls: needs shader-f16 AND the subgroup path; falls
  // back to f32 without them (like kvCache:'f16'). Decode-only precision mode; residual stream f32.
  // (Ternary models run f32 activations: their kernels and the rotation have no f16 variants yet.)
  const actF16 = opts.activation === 'f16' && useSG && !fmt.ternary && probe.shaderF16
  // Weight scales are f16 on the GPU. With shader-f16 the kernels read them as a native f16
  // array; without it the same bytes are read as packed u32 and unpacked in core WGSL (see
  // nativeF16Scales). Both readers produce the same f32 value, so outputs do not depend on it.
  const scaleF16 = opts.nativeF16Scales !== false && probe.shaderF16
  const hasTS = probe.timestampQuery // requested whenever the adapter offers it (see deviceRequest)
  // ---- device limits negotiation (see deviceRequest) ----
  // Every buffer the loader will create is sized here FROM THE MANIFEST, before the device is
  // requested, so a model this adapter cannot hold fails now.
  const tables = signTables(manifest, auxReader.readU8)
  const headShared = isHeadShared(T, tables.signIdentity)
  const plan = planWeights(manifest, headShared)
  let needBind = plan.needBind // largest single storage buffer/binding the loader will create
  const weightBytes = plan.weightBytes // total weight VRAM, for the OOM message
  // attn1_scores reads a key row four vec4 at a time
  if (A.head_dim % 16 !== 0) throw new Error(`bitgpu: head_dim must be divisible by 16 (got ${A.head_dim})`)
  if (kv8 && A.head_dim % 32 !== 0)
    throw new Error(`bitgpu: kvCache 'q8' needs head_dim divisible by 32 (got ${A.head_dim}); use 'f16' or 'f32' for this model`)
  // Non-weight bindings that also count against the limit: a per-layer KV buffer at full
  // maxSeqLen capacity, the largest prefill-segment activation, and the widest logits scratch.
  needBind = largestBinding(A, needBind, maxSeqLen, KVB)
  const device = await adapter.requestDevice(deviceRequest(probe, { subgroups: useSG, shaderF16: kv16 || actF16 || scaleF16, needBind }))
  holder.device = device // createEngine destroys it if anything below throws
  // awareness: shared mem <=8KB < 16KB min, WG <=256; binding sizes negotiated above

  // Surface device loss (driver reset, OS reclaim) instead of hanging: consumers get a promise +
  // an optional callback. dispose() also resolves it, with reason 'destroyed' (no callback then).
  // Any other loss kills the engine: `dead` rejects with a DeviceLostError, which every public
  // call made afterwards throws, and which the calls running or queued at that moment reject
  // with (they race it: a mapAsync or onSubmittedWorkDone on a lost device may never settle).
  // The checks are per call, not per dispatch. dispose() rejects `dead` too, with a plain Error
  // (not a device loss): the calls running or queued then reject with it at once, and later
  // calls are refused with it (up to 0.30.0 they ran on the destroyed device: a generate failed
  // with a mapAsync AbortError, a prefill or restoreCache "succeeded" without doing anything).
  let disposed = false
  const disposedError = (): Error => new Error('bitgpu: this engine was disposed')
  let deadErr: DeviceLostError | null = null
  let markDead: (e: Error) => void = () => {}
  let dropOnLoss = (): void => {} // the reusePrefix checkpoints (set once they exist)
  const dead = new Promise<never>((_, reject) => (markDead = reject))
  dead.catch(() => {}) // observed by the calls that race it
  const lost: Promise<DeviceLostInfo> = device.lost.then((info) => {
    const li = { reason: String(info.reason ?? 'unknown'), message: info.message }
    if (!disposed && !holder.failed) {
      deadErr = new DeviceLostError(li)
      markDead(deadErr)
      dropOnLoss()
      holder.die!(deadErr)
      opts.onDeviceLost?.(li)
    }
    return li
  })
  device.addEventListener('uncapturederror', (ev) => {
    console.error(`[bitgpu] uncaptured WebGPU error: ${(ev as GPUUncapturedErrorEvent).error.message}`)
  })

  opts.onProgress?.({ phase: 'pipelines' })
  // Integer decode (activation: 'int8', the default wherever it exists): int8
  // activations as bit planes, AND + popcount matmuls. Every rotated width is a multiple of 128
  // (the loader checks it for each ternary tensor). globalThis.__POP is the test hook: false
  // turns it off, an object overrides { mb, def, shapes }.
  const popHook = (globalThis as { __POP?: boolean | Partial<PopCfg> }).__POP
  const popO = typeof popHook === 'object' ? popHook : {}
  // The 1-bit dense models have the same kernels (their weights are one sign bit, their
  // activations quantized by quant_planes). Their widths must
  // be multiples of 128 (a head that is not a plain -1 / +1 table stays on its float kernel).
  // Integer prefill: the prompt rows through the same arithmetic as the decode steps
  // (matmul_pop_rows), so a prefilled token and a decoded one leave the same values. On WebKit
  // too since its kernels are compiled with their loops written out (src/unroll.ts): as written
  // the batched integer kernel was slower there than the float prefill kernels (M1, Safari
  // 27.2: 0.58x on the 1.7B), unrolled it is 2.5x faster than them. globalThis.__POP_PREFILL
  // forces it either way.
  const popPrefill = (globalThis as { __POP_PREFILL?: boolean }).__POP_PREFILL ?? true
  const popT2 = fmt.ternary && !!A.hadamard && A.hadamard.block_size % 32 === 0 && (opts.activation ?? 'int8') === 'int8'
  // The 1-bit hybrid (Bonsai 27B) the same way, its layer runner quantizing each projection
  // input (src/layers/hybrid.ts).
  const popB1 =
    !fmt.ternary && (opts.activation ?? 'int8') === 'int8' && fmt.group === 128 &&
    [A.hidden, A.intermediate, A.heads * A.head_dim, (A.hybrid?.linear_value_heads ?? 0) * (A.hybrid?.linear_head_dim ?? 0)].every((n) => n % 128 === 0)
  const pop: PopCfg | null =
    (popT2 || popB1) && popHook !== false
      ? { wbits: popT2 ? 2 : 1, mb: popO.mb ?? (popT2 ? 7 : POP_MB_B1), def: popO.def ?? POP_CANDIDATES[0], shapes: popO.shapes ?? {}, rows: popPrefill }
      : null
  // The kernel shape per kind of matrix: a stored tuning result for this adapter + browser +
  // model, else every candidate is compiled and timed once the weights are in (see src/tune.ts).
  const popKey = pop ? tuneKey(adapter, `w${pop.wbits}|g${fmt.group}|mb${pop.mb}|h${A.hidden}|i${A.intermediate}|v${A.vocab}|L${A.layers}`) : ''
  // WebKit takes one fixed shape instead of timing the candidates (POP_WEBKIT in src/tune.ts);
  // the record then only keeps the outcome of the load-time check.
  const popFixed = !!pop && probe.webkit && !popO.def && !popO.shapes
  if (pop && popFixed) pop.def = POP_WEBKIT
  let popTune = false // time the candidate shapes after the load
  let popStore = false // keep the outcome
  let popChecked = false // the self-check already ran on this adapter + browser + model ...
  let popFailed = false //  ... and failed: float kernels, without checking again
  let rowsExact = false //   integer prefill rows equal the decode steps bit for bit (see `rows`)
  if (pop && (opts.tune ?? true) && !popO.shapes && !popO.def) {
    popStore = true
    const stored = await tuneGet(popKey)
    if (stored) {
      if (!popFixed) pop.shapes = stored.shapes
      const stale = staleFail(stored) // a failed check from before 0.30.2: check again (once)
      // a record from before integer prefill, or (0.32) from before the bit-for-bit comparison of
      // prefill rows and decode steps: check again
      popChecked = !stale && (stored.rows !== undefined || !pop.rows) && (stored.exact !== undefined || !stored.rows)
      popFailed = !stale && !stored.checked
      if (stored.rows === false && !stale) pop.rows = false
      rowsExact = popChecked && stored.exact === true
    } else if (!popFixed) {
      pop.tune = POP_CANDIDATES
      popTune = true
    }
  }
  // decode attention scores: a head wider than one subgroup takes several per workgroup, where
  // the device lays them out as the kernel assumes
  const sgPer = A.head_dim / 4 / sgMax
  const splitOk = new Map<number, boolean>()
  if (useSG && Number.isInteger(sgPer)) for (const n of [sgPer, 2 * sgPer, 4 * sgPer, 8 * sgPer]) if (n > 1 && n * sgMax <= 256) splitOk.set(n, await probeSubgroupSplit(device, sgMax, n))
  const attSG = attScoresSG(A, useSG, sgMax, splitOk.get(sgPer) === true)
  // Decode attention has three forms that give a prefilled row exactly the decode step's
  // values: a two-kernel one that is the lightest on a short context (attn1_softmix), the four
  // stages, and the fused kernel (attn1_flash). Which is fastest where depends on the GPU:
  //   Apple silicon (M1): the four stages at every context length (the fused kernel is 5-10%
  //     slower, the short form no faster at 40 positions and slower from there);
  //   NVIDIA under Vulkan (T4, L4, A100): the short form on a short context (L4, 1.7B, 40
  //     positions: 270 tok/s against 240 fused and 230 staged), the fused kernel from about
  //     1000 positions on (4000: 139 against 128 staged and 94 with the short form).
  // So the choice follows the adapter's vendor, and anything not measured keeps the four
  // stages. (Timing the forms at load was tried instead: within a second or two the
  // differences, 5-10% of a step, did not come out reliably on a shared cloud GPU.)
  // globalThis.__ATT_FLASH (boolean) and __ATT_SHORT (positions) force a choice.
  const attPlan = attFlash(A, useSG, sgMax, roll, kv8, (n) => splitOk.get(n) === true)
  const attHook = globalThis as { __ATT_FLASH?: boolean; __ATT_SHORT?: number }
  const attNvidia = probe.nvidia
  const attFlashOn = !!attPlan && (attHook.__ATT_FLASH ?? attNvidia)
  const attShortMax = attHook.__ATT_SHORT ?? (attNvidia ? ATT_SHORT_NVIDIA : 0)
  const attFl = attFlashOn ? attPlan : null
  const kernels = planKernels({ A, useSG, sgMax, attSG, attFl, attStages: !attFlashOn, attShort: attShortMax > 0, WG_NS, kv16, kv8, actF16, roll, ternary: fmt.ternary, group: fmt.group, pop })
  const { ROWS_MR, ATT, ROPE_K, COPY_KV } = kernels
  // Cold-start overlap, part 2: compilation is not awaited here. It runs while the weights
  // stream into their buffers below, and both are awaited together.
  let compiled = false
  // WebKit: the listed kernels are compiled with their constants folded and their inner loops
  // written out (src/unroll.ts).
  const unroll = probe.webkit ? WEBKIT_UNROLL : null
  const pipelinesP = compilePipelines(device, kernels.specs, scaleF16, unroll).then((p) => {
    compiled = true
    return p
  })
  pipelinesP.catch(() => {}) // reported by the joint await below

  const S_ = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST,
    CS = GPUBufferUsage.COPY_SRC
  const dummy = device.createBuffer({ size: 16, usage: S_ })
  // second unused-output sink for hybrid single-output matmuls: fusedMM binds 3 outputs, and two
  // writable storage bindings may not alias the same buffer, so slots 1 and 2 need distinct sinks.
  const dummy2 = device.createBuffer({ size: 16, usage: S_ })

  // Cross-turn state. fullHistory is the entire conversation's token sequence (prompt turns + replies),
  // needed because the sampler's repetition_penalty / no_repeat_ngram see the FULL sequence (like
  // transformers.js, independent of the KV cache). Derived from it: the cache fill length is
  // fullHistory.length - 1 (the last token's K/V is never written during decode), and that last token
  // is re-fed when resuming so its K/V gets written. The persistent Kc/Vc (below) hold the cached K/V.
  let fullHistory: number[] = []
  // Sink-mode bookkeeping: filled cache SLOTS. Diverges from fullHistory.length-1 once the
  // window rolls (fullHistory keeps the whole conversation for penalties/PLD; the cache holds
  // sinks + recent). Maintained by the decode loops; meaningless while overflow is 'error'.
  let cacheLen = 0
  // Hybrid backbone only. The recurrent state must hold every history token EXCEPT the last (the
  // next turn re-feeds it, and feeding a token twice corrupts the recurrence). A turn that stops
  // on its very first token leaves the prompt's last token in the state, with no earlier state to
  // go back to (the prefill ran it as part of a segment). `staleFor` then names the history array
  // this is true for; the next reuse turn, or a snapshot, rebuilds the state first. Anything that
  // starts a new conversation installs a new history array, which clears it by itself.
  let staleFor: number[] | null = null
  // Embedding rows that stand in for prompt tokens (PromptEmbeds: image tokens). A block is
  // {at: its first cache row = history index, nx, ny, rows}; a conversation's blocks hang on its
  // history ARRAY (spansOf), so whatever replaces or drops that array - resetCache, an aborted
  // prefill, a throw, a new prompt - drops them with it and the two cannot drift apart. `live`
  // is the list of the operation that is running (set by generate / prefill / rebuildState,
  // empty otherwise): embedBatch and ropeBufs read it, by cache row.
  // Positions: a block of nx x ny rows advances the text position by max(nx, ny) only, so after
  // one the RoPE position of a row is no longer its cache row (rowPos). Text rows rotate by
  // (p, p, p), which is plain RoPE at p; a block's row i by (p0, p0 + i / nx, p0 + i % nx).
  interface Span { at: number; nx: number; ny: number; rows: Float32Array }
  const NO_SPANS: Span[] = []
  const spansOf = new WeakMap<number[], Span[]>()
  let live: Span[] = NO_SPANS
  const MROPE = A.hybrid?.mrope_sections ?? null
  const toSpans = (embeds: PromptEmbeds[] | undefined, n: number, shift: number, what: string): Span[] => {
    if (!embeds || embeds.length === 0) return NO_SPANS
    const emb = (m: string): Error => no(`${what}: embeds ${m}`)
    if (!A.hybrid) throw emb('need a Qwen3.5 (hybrid) model')
    if (roll) throw emb('are not supported' + SINKS_)
    const out: Span[] = []
    let end = 0
    for (const e of [...embeds].sort((a, b) => a.at - b.at)) {
      const [nx, ny] = e.grid ?? [0, 0]
      if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx < 1 || ny < 1) throw emb(`grid must be [columns, lines] of positive integers`)
      if (!(e.rows instanceof Float32Array) || e.rows.length !== nx * ny * A.hidden) throw emb(`rows must hold ${nx * ny} x ${A.hidden} values (got ${e.rows?.length})`)
      if (!Number.isInteger(e.at) || e.at < end || e.at + nx * ny > n) throw emb(`at ${e.at} (${nx * ny} rows) does not fit the ${n} prompt tokens, or overlaps another block`)
      end = e.at + nx * ny
      out.push({ at: e.at + shift, nx, ny, rows: e.rows })
    }
    return out
  }
  // [time, line, column] position of cache row r
  const rowPos = (r: number, out: [number, number, number]): void => {
    let shift = 0
    for (const sp of live) {
      const n = sp.nx * sp.ny
      if (r < sp.at) break
      if (r < sp.at + n) {
        const p0 = sp.at - shift, i = r - sp.at
        out[0] = p0
        out[1] = p0 + Math.floor(i / sp.nx)
        out[2] = p0 + (i % sp.nx)
        return
      }
      shift += n - Math.max(sp.nx, sp.ny)
    }
    out[0] = out[1] = out[2] = r - shift
  }
  const resetCache = (): void => {
    fullHistory = []
    cacheLen = 0
    staleFor = null
  }

  // WebGPU allocation errors are DEFERRED: without an error scope the ~300 MB of weight buffers
  // "succeed" as invalid buffers on VRAM-poor devices and every later generate returns garbage.
  // The validation scope backstops the limits negotiation above: any load-time validation error
  // (e.g. a buffer over a granted limit) fails createEngine loudly instead of console noise.
  device.pushErrorScope('validation')
  device.pushErrorScope('out-of-memory')
  const loader = createWeightLoader(device, manifest, auxReader.readRef, tables, headShared)
  const { W, embWqG, embScalesG, embZpG, tgt4G, hadamardSigns } = loader
  // RoPE: synthesize f32 cos/sin for exactly maxSeqLen positions from arch.rope (plain or
  // YaRN) - the same recipe tools/reference.py runs when it generates fixtures, so the
  // reference forward uses the tables the engine uses.
  const ropeCap = A.max_positions ?? 40960
  if (maxSeqLen > ropeCap) throw new Error(`bitgpu: maxSeqLen ${maxSeqLen} exceeds the model's max_positions (${ropeCap})`)
  const [cosCache, sinCache] = synthRope(A, maxSeqLen, ROPE_D)

  cancelRead = loader.cancel
  const [pipelines] = await Promise.race([
    Promise.all([
      pipelinesP,
      loader
        .stream(await dataStreamP, (loaded, total) => opts.onProgress?.({ phase: 'weights', loaded, total }))
        // weights in, pipelines still compiling: say so, instead of leaving the UI at "weights 100%"
        .then(() => void (compiled || opts.onProgress?.({ phase: 'pipelines' }))),
    ]),
    dead, // a device lost while the weights stream fails the load instead of leaving it waiting
  ])
  const rt = createRuntime(device, pipelines)
  const { upload, flushTransients, arenaFree, poolUse, poolInvalidate, actBuf, setup, run, runN, tsQ, tsResolveBuf, tsReadBuf } = rt
  auxReader.release()
  aux = null as unknown as ArrayBuffer

  // The embedding gather, by weight format. gatherOne dequantizes the row of token `idx` of the
  // GPU-resident id buffer (decode); gatherBatch the rows of `n` uploaded ids (prefill).
  // A ternary table in the Hadamard basis yields the row rotated: it is gathered into scratch
  // and rotated back (D .* H(row)) into `out`.
  const embInverse = T.embed_tokens.hadamard === 'inverse'
  const gatherOne = (pass: GPUComputePassEncoder, tokBuf: GPUBuffer, idx: number, out: GPUBuffer): void => {
    if (!fmt.ternary) return runN(pass, 'embed_gather', [['u', Hd], ['u', idx], ['u', 0], ['u', 0]], [tokBuf, embWqG, tgt4G!, embScalesG, embZpG!], out, 1)
    const row = embInverse ? actBuf(Hd) : out
    runN(pass, 'embed_gather_t2', [['u', Hd], ['u', idx], ['u', 0], ['u', 0]], [tokBuf, embWqG, embScalesG], row, 1)
    if (embInverse) ops.rotate(pass, row, 1, Hd, { inverse: true, dst: out })
  }
  // GPU argmax of one row of logits into outTok[outIdx] (the token stays on the GPU), with the
  // winning logit into outMax[outIdx] when given: two dispatches, chunk maxima then the pick
  // (argmax_chunks.wgsl, argmax_pick.wgsl).
  const AMAX_C = 64
  const amaxChunks = Math.ceil(A.vocab / AMAX_C)
  const amaxBuf = device.createBuffer({ size: amaxChunks * 4, usage: S_ })
  const argmaxTo = (pass: GPUComputePassEncoder, lg: GPUBuffer, outTok: GPUBuffer, outIdx: number, outMax: GPUBuffer = dummy): void => {
    runN(pass, 'argmax_chunks', [['u', A.vocab], ['u', AMAX_C], ['u', 0], ['u', 0]], [lg], amaxBuf, Math.ceil(amaxChunks / 64))
    setup(pass, 'argmax_pick', [['u', A.vocab], ['u', amaxChunks], ['u', AMAX_C], ['u', outIdx]], [lg, amaxBuf], [outTok, outMax])
    pass.dispatchWorkgroups(1)
  }
  const gatherBatch = (pass: GPUComputePassEncoder, idBuf: GPUBuffer, n: number, out: GPUBuffer): void => {
    if (!fmt.ternary) return run(pass, 'embed_gather_batch', [['u', n], ['u', Hd], ['u', 0], ['u', 0]], [idBuf, embWqG, tgt4G!, embScalesG, embZpG!], out, n * Hd)
    const rows = embInverse ? actBuf(n * Hd) : out
    run(pass, 'embed_gather_t2_batch', [['u', n], ['u', Hd], ['u', 0], ['u', 0]], [idBuf, embWqG, embScalesG], rows, n * Hd)
    if (embInverse) ops.rotate(pass, rows, n, Hd, { inverse: true, dst: out })
  }
  // GPU embedding gather for a batch of prompt tokens: upload S u32 ids (bytes, not S*H floats)
  // and dequantize the rows on the GPU (embed_gather_batch.wgsl - same math as the decode
  // gather). The returned activation holds [S, H] and belongs to the caller's transient scope.
  // `row0` is the cache row of ids[0]: rows inside a block of `live` are then overwritten with
  // the block's values (after the gather, in the plain basis the layers read).
  function embedBatch(enc: GPUCommandEncoder, ids: number[], row0 = 0): GPUBuffer {
    const idBuf = upload(new Uint32Array(ids))
    const out = actBuf(ids.length * Hd)
    const pass = enc.beginComputePass()
    gatherBatch(pass, idBuf, ids.length, out)
    pass.end()
    for (const sp of live) {
      const a = Math.max(row0, sp.at), b = Math.min(row0 + ids.length, sp.at + sp.nx * sp.ny)
      if (a >= b) continue
      const src = upload(sp.rows.subarray((a - sp.at) * Hd, (b - sp.at) * Hd), S_ | CD | CS)
      enc.copyBufferToBuffer(src, 0, out, (a - row0) * Hd * 4, (b - a) * Hd * 4)
    }
    return out
  }
  function ropeBufs(posBase: number, S: number): { cos: GPUBuffer; sin: GPUBuffer } {
    const D = ROPE_D, // full head_dim for dense qwen3; the partial rotary_dim for the hybrid
      R = D / 2, // rotary halves: caches store [seq, D/2]; the full vector is concat(half, half)
      cos = new Float32Array(S * D),
      sin = new Float32Array(S * D)
    if (live.length === 0) {
      for (let s = 0; s < S; s++)
        for (let d = 0; d < D; d++) {
          cos[s * D + d] = cosCache[(posBase + s) * R + (d % R)]
          sin[s * D + d] = sinCache[(posBase + s) * R + (d % R)]
        }
    } else {
      // rows of a conversation with embedding blocks: each rotary pair k reads the table at the
      // time, line or column position of its row (see `live`); a text row reads one position
      const sec = MROPE ?? [Math.ceil(R / 3), Math.ceil((R - 1) / 3), Math.ceil((R - 2) / 3)]
      const pos: [number, number, number] = [0, 0, 0]
      for (let s = 0; s < S; s++) {
        rowPos(posBase + s, pos)
        for (let d = 0; d < D; d++) {
          const k = d % R, ax = k % 3
          const p = k < 3 * sec[ax] ? pos[ax] : 0
          cos[s * D + d] = cosCache[p * R + k]
          sin[s * D + d] = sinCache[p * R + k]
        }
      }
    }
    const cb = actBuf(S * D),
      sb = actBuf(S * D)
    device.queue.writeBuffer(cb, 0, cos)
    device.queue.writeBuffer(sb, 0, sin)
    return { cos: cb, sin: sb }
  }

  const KV = A.kv_heads,
    Dh = A.head_dim,
    Hd = A.hidden
  // Hybrid prefill segment: MEMORY-bounded, not fixed. One segment encodes ALL layers' transient
  // scratch into a single submission, so live scratch = seg x (every hybridLayer actBuf per token,
  // summed over the 64 layers) - for the 27B that is ~38 MB/token, and exceeding what the device
  // can really allocate does NOT error: WebGPU hands back invalid buffers, writes are discarded,
  // and the model degenerates SILENTLY (this - not scan precision - was the real cause of the 0.15
  // ">50-token gibberish" bug; the 0.17 16-token segment "fix" worked by shrinking scratch).
  // Budget calibrated on the real Bonsai-27B on an 8GB M1 (segment sweep 2026-07-21): 32-seg
  // (~1.2 GB scratch) is correct and token-identical to 16-seg; 64-seg (~2.4 GB) corrupts.
  const HYBRID_SCRATCH_BUDGET = 1.25 * (1 << 30)
  const hybridScratchPerTok = hybridScratchBytesPerTok(A, pop !== null && pop.wbits === 1)
  const PREFILL_SEG_HY = A.hybrid ? Math.max(RECUR_FLUSH, Math.min(PREFILL_SEG, Math.floor(HYBRID_SCRATCH_BUDGET / hybridScratchPerTok / RECUR_FLUSH) * RECUR_FLUSH)) : PREFILL_SEG
  // The KV cache GROWS on demand (doubling, up to maxSeqLen) instead of pinning the full maxSeqLen
  // up front: a short conversation keeps a small cache (~KV_INITIAL positions), so idle VRAM stays
  // low on memory-constrained devices (a full 2048-position f32 cache is ~448 MB at 28 layers,
  // ~576 MB at 36; the 512 floor is a quarter of that).
  // ensureKvCapacity() reallocates + copies the existing K/V when a turn needs more room.
  const KV_INITIAL = 512
  let kvCapacity = Math.min(maxSeqLen, KV_INITIAL)
  const Kc: GPUBuffer[] = [],
    Vc: GPUBuffer[] = []
  // q8 block scales: one f32 per 32 cached elements, per layer, alongside Kc/Vc (empty otherwise)
  const Ksc: GPUBuffer[] = [],
    Vsc: GPUBuffer[] = []
  const kvScaleBytes = (cap: number): number => cap * KV * (Dh / 32) * 4
  // Layers that keep a KV cache: every layer for dense qwen3, but only the FULL-attention layers for
  // the qwen3_5 hybrid - its 48 gated-DeltaNet layers carry O(1) recurrent+conv state (hyRS/hyCS
  // below) instead of a per-position K/V, so allocating KV rows for them would be dead VRAM (~75% of
  // the cache, ~1.5 GB on the 27B at 4096 ctx). Kc/Vc stay indexed BY LAYER INDEX; linear-layer slots
  // are left empty (array holes) and never read - only the full branch of hybridLayer touches
  // Kc[li]/Vc[li]. Every loop that walks the cache iterates kvLayers, not [0, A.layers).
  const kvLayers = kvLayerIndices(A)
  for (const li of kvLayers) {
    Kc[li] = device.createBuffer({ size: kvCapacity * KV * Dh * KVB, usage: S_ | CS | CD })
    Vc[li] = device.createBuffer({ size: kvCapacity * KV * Dh * KVB, usage: S_ | CS | CD })
    if (kv8) {
      Ksc[li] = device.createBuffer({ size: kvScaleBytes(kvCapacity), usage: S_ | CS | CD })
      Vsc[li] = device.createBuffer({ size: kvScaleBytes(kvCapacity), usage: S_ | CS | CD })
    }
  }
  // Sink-mode statics: the aux rope tables ([window, Dh/2]) for the read-time K rotation, and
  // cos=1/sin=0 stand-ins so the K WRITE kernels store the un-roped rmsnorm output unchanged
  // (nd*1 + rot*0 == nd; no separate no-rope kernel variants needed).
  let rollCosT: GPUBuffer | null = null,
    rollSinT: GPUBuffer | null = null,
    rollOnes: GPUBuffer | null = null,
    rollZeros: GPUBuffer | null = null
  if (roll) {
    const R2 = Dh / 2
    rollCosT = device.createBuffer({ size: maxSeqLen * R2 * 4, usage: S_ | CD })
    rollSinT = device.createBuffer({ size: maxSeqLen * R2 * 4, usage: S_ | CD })
    device.queue.writeBuffer(rollCosT, 0, cosCache.buffer, cosCache.byteOffset, maxSeqLen * R2 * 4)
    device.queue.writeBuffer(rollSinT, 0, sinCache.buffer, sinCache.byteOffset, maxSeqLen * R2 * 4)
    rollOnes = device.createBuffer({ size: Dh * 4, usage: S_ | CD })
    rollZeros = device.createBuffer({ size: Dh * 4, usage: S_ | CD })
    device.queue.writeBuffer(rollOnes, 0, new Float32Array(Dh).fill(1))
    device.queue.writeBuffer(rollZeros, 0, new Float32Array(Dh))
  }
  // The model ops and the layer runner for this architecture (src/ops.ts, src/layers/).
  const kv: KvCache = { Kc, Vc, Ksc, Vsc }
  const ops = createOps({ device, A, W, rt, kv, useSG, attSG, attFl, attFlashOn: () => attFlashOn, attShort: () => attShortMax, kv8, roll, COPY_KV, ROWS_MR, prefillTiling: opts.prefillTiling, rollCosT, rollSinT, hadamardSigns, pop, dummy, dummy2 })
  const { rms, lmHead } = ops
  const layerEnv: LayerEnv = { device, A, W, rt, ops, kv, useSG, kv8, roll, actF16, ATT, ROPE_K, ROWS_MR, ROPE_D, rollOnes, rollZeros, pop, dummy, dummy2 }
  const hybrid = A.hybrid ? createHybridLayer(layerEnv) : null
  const layer = hybrid ? hybrid.layer : createDenseLayer(layerEnv)
  // The gated-DeltaNet layers carry O(1) recurrent + conv state instead of KV (see
  // src/layers/hybrid.ts); rsSz/csSz are its per-layer sizes - also the snapshot's linear-state
  // block sizes. All empty/0 for dense qwen3.
  const linearLayers = hybrid?.linearLayers ?? []
  const rsSz = hybrid?.rsSz ?? 0
  const csSz = hybrid?.csSz ?? 0
  const hyRS = hybrid?.st.RS ?? []
  const hyCS = hybrid?.st.CS ?? []

  // ---- what reusePrefix may reuse (0.32) ----
  // `rows` are the tokens of the leading cache positions known to hold exactly what a cold
  // prefill of those tokens writes (with the embedding blocks `rowSpans`; see prefixOk for the
  // arithmetic this needs): rows a prefill wrote on
  // top of such rows, and on the dense models with integer prefill rows a decode step wrote,
  // where the load-time check found prefill rows and decode steps equal bit for bit
  // (`rowsExact`, above). Decode-written rows of the hybrid models never count (their DeltaNet layers
  // use other kernels for a step than for a segment, see deltanetScan). The list survives
  // resetCache() (the rows are not touched) and is cut wherever rows are rewritten.
  // The hybrid models also need the recurrent state at the position reuse starts from:
  // `cks` holds copies of it taken at the end of a prefill that started on such rows, one
  // buffer per checkpoint, allocated when it is taken (ckBytes each), destroyed when its rows
  // are rewritten, when it is evicted, and with the engine. The prefill() one (the prefix a
  // prewarm warms) is kept with stateCheckpoints >= 1 and never evicted; turn checkpoints, at
  // the end of every other such prefill, only with stateCheckpoints >= 2, at most N - 1 of them.
  let rows: number[] = []
  let rowSpans: Span[] = NO_SPANS
  interface Ck { pos: number; tokens: number[]; buf: GPUBuffer; prefix: boolean }
  const cks: Ck[] = []
  const ckBytes = linearLayers.length * (rsSz + csSz)
  // Only a prefill whose rows do not depend on how the prompt is cut into segments can be
  // continued exactly from another position: the integer kernels (each row matmul_pop's values).
  // The float prefill GEMMs round differently in their tiled and multi-row forms, and the 1-bit
  // hybrid (Bonsai 27B) runs its decay / beta projections on them, so there nothing is kept.
  const prefixOk = (): boolean => popLive() && pop!.rows === true && !(hybrid && pop!.wbits === 1)
  const decodeExact = (): boolean => !hybrid && rowsExact && prefixOk()
  /** Rows from position `at` on are rewritten or no longer known: keep the exact ones below it,
   *  and the checkpoints whose rows those are. */
  const cutRows = (at: number): void => {
    if (rows.length > at) rows = rows.slice(0, at)
    rowSpans = rowSpans.filter((sp) => sp.at + sp.nx * sp.ny <= rows.length)
    for (let i = cks.length - 1; i >= 0; i--)
      if (cks[i].pos > rows.length) {
        cks[i].buf.destroy()
        cks.splice(i, 1)
      }
  }
  const sameRows = (a: Float32Array, b: Float32Array): boolean => {
    if (a === b) return true
    if (a.length !== b.length) return false
    const x = new Uint32Array(a.buffer, a.byteOffset, a.length),
      y = new Uint32Array(b.buffer, b.byteOffset, b.length)
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false
    return true
  }
  /** How many leading positions of `ids` (with embedding blocks `spans`) equal what the exact rows
   *  hold: the tokens, and every block starting before the cut is the same block in both lists
   *  (position, grid, rows); a block that crosses the cut moves it to the block's start. */
  const sharedRows = (ids: number[], spans: Span[], lim: number): number => {
    let n = 0
    const m = Math.min(rows.length, ids.length, lim)
    while (n < m && rows[n] === ids[n]) n++
    for (let moved = true; moved; ) {
      moved = false
      for (const [list, other] of [[spans, rowSpans], [rowSpans, spans]] as const)
        for (const sp of list) {
          if (sp.at >= n) continue
          const o = other.find((x) => x.at === sp.at)
          if (sp.at + sp.nx * sp.ny > n || !o || o.nx !== sp.nx || o.ny !== sp.ny || !sameRows(o.rows, sp.rows)) {
            n = sp.at
            moved = true
          }
        }
    }
    return n
  }
  /** Rows [0, end) now hold `hist`'s tokens exactly (the caller checked the rows below where the
   *  call started writing were already exact). */
  const setRows = (hist: number[], spans: Span[], end: number): void => {
    if (!prefixOk()) return cutRows(0)
    rows = hist.slice(0, end)
    rowSpans = spans.filter((sp) => sp.at + sp.nx * sp.ny <= end)
  }
  /** Keep the recurrent state as it is now (after the prefill of tokens[0, pos)) as a checkpoint. */
  async function ckSave(pos: number, tokens: number[], prefix: boolean): Promise<void> {
    if (!hybrid || pos < 1 || ckMax < (prefix ? 1 : 2) || !prefixOk()) return
    for (let i = cks.length - 1; i >= 0; i--)
      if (cks[i].pos === pos || (prefix && cks[i].prefix)) {
        cks[i].buf.destroy()
        cks.splice(i, 1)
      }
    if (!prefix) {
      // at most N - 1 turn checkpoints: drop the one closest to the checkpoint (or position 0)
      // before it, so those left stay spread over the conversation; ties drop the earlier
      for (let turns = cks.filter((c) => !c.prefix); turns.length >= ckMax - 1; turns = cks.filter((c) => !c.prefix)) {
        const all = [...cks].sort((a, b) => a.pos - b.pos)
        let victim: Ck | null = null
        let gap = Infinity
        for (let i = 0; i < all.length; i++) {
          if (all[i].prefix) continue
          const g = all[i].pos - (i > 0 ? all[i - 1].pos : 0)
          if (g < gap) {
            gap = g
            victim = all[i]
          }
        }
        victim!.buf.destroy()
        cks.splice(cks.indexOf(victim!), 1)
      }
    }
    device.pushErrorScope('out-of-memory')
    const buf = device.createBuffer({ size: ckBytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
    const enc = device.createCommandEncoder()
    let o = 0
    for (const li of linearLayers) {
      enc.copyBufferToBuffer(hyRS[li][hybrid.st.par], 0, buf, o, rsSz)
      o += rsSz
      enc.copyBufferToBuffer(hyCS[li][hybrid.st.par], 0, buf, o, csSz)
      o += csSz
    }
    device.queue.submit([enc.finish()])
    if (await device.popErrorScope()) {
      buf.destroy() // no memory for it: no checkpoint (reuse falls back to an earlier one, or to position 0)
      return
    }
    cks.push({ pos, tokens: tokens.slice(0, pos), buf, prefix })
  }
  /** Back to checkpoint `ck`: its state in set 0, which the next stack() reads. */
  function ckLoad(ck: Ck): void {
    const enc = device.createCommandEncoder()
    let o = 0
    for (const li of linearLayers) {
      enc.copyBufferToBuffer(ck.buf, o, hyRS[li][0], 0, rsSz)
      o += rsSz
      enc.copyBufferToBuffer(ck.buf, o, hyCS[li][0], 0, csSz)
      o += csSz
    }
    device.queue.submit([enc.finish()])
    hybrid!.st.par = 0
    hybrid!.st.wr = -1
  }
  const dropCks = (): void => {
    for (const c of cks) c.buf.destroy()
    cks.length = 0
  }
  dropOnLoss = dropCks
  // bumped by eviction (rows move) and by integer decode turning off (prefill turns float)
  let evictions = 0
  let popEpoch = 0
  const loadOom = await device.popErrorScope()
  const loadVal = await device.popErrorScope()
  if (loadOom) throw new GpuOutOfMemoryError(`GPU allocation failed while loading weights (~${Math.round(weightBytes / 1048576)} MB VRAM needed): ${loadOom.message}`)
  if (loadVal) throw new Error(`bitgpu: WebGPU validation error while loading weights: ${loadVal.message}`)
  // Grow every layer's K/V buffer to hold at least `needed` positions, preserving the cached content
  // (so a cross-turn reuse mid-conversation survives a growth). Rare (only when crossing a capacity
  // threshold); the copy is GPU-side and bounded geometrically. Invalidates cached decode bind groups
  // since they referenced the old buffers.
  async function ensureKvCapacity(needed: number): Promise<void> {
    // The cache never holds more than maxSeqLen positions, so clamp before the early-return. In
    // sink mode callers pass posBase + prompt + maxTokens, which legitimately exceeds maxSeqLen
    // (the window rolls mid-turn); unclamped, that made every steady-state turn (kvCapacity
    // already at maxSeqLen) fall through to a full same-size reallocate-and-copy of every layer's
    // K/V - a pointless per-turn 2x-cache VRAM spike that could even throw GpuOutOfMemoryError.
    needed = Math.min(needed, maxSeqLen)
    if (needed <= kvCapacity) return
    const newCap = Math.min(maxSeqLen, Math.max(needed, kvCapacity * 2))
    const copyBytes = kvCapacity * KV * Dh * KVB // preserve all currently-allocated K/V
    const copyScales = kvScaleBytes(kvCapacity)
    // Every cache buffer this layer set held before the growth, keyed by layer index (sparse: only
    // KV-bearing layers - all for dense, the full-attention layers for the hybrid).
    const olds: GPUBuffer[][] = []
    // Back to the old (still valid) buffers, so the engine stays usable at its current size.
    const rollBack = (): void => {
      for (const li of kvLayers) {
        if (!olds[li]) continue
        Kc[li].destroy()
        Vc[li].destroy()
        Kc[li] = olds[li][0]
        Vc[li] = olds[li][1]
        if (kv8) {
          Ksc[li].destroy()
          Vsc[li].destroy()
          Ksc[li] = olds[li][2]
          Vsc[li] = olds[li][3]
        }
      }
      poolInvalidate()
    }
    device.pushErrorScope('out-of-memory')
    try {
      const enc = device.createCommandEncoder()
      for (const li of kvLayers) {
        const nk = device.createBuffer({ size: newCap * KV * Dh * KVB, usage: S_ | CS | CD })
        const nv = device.createBuffer({ size: newCap * KV * Dh * KVB, usage: S_ | CS | CD })
        enc.copyBufferToBuffer(Kc[li], 0, nk, 0, copyBytes)
        enc.copyBufferToBuffer(Vc[li], 0, nv, 0, copyBytes)
        const grp = [Kc[li], Vc[li]]
        Kc[li] = nk
        Vc[li] = nv
        if (kv8) {
          const nks = device.createBuffer({ size: kvScaleBytes(newCap), usage: S_ | CS | CD })
          const nvs = device.createBuffer({ size: kvScaleBytes(newCap), usage: S_ | CS | CD })
          enc.copyBufferToBuffer(Ksc[li], 0, nks, 0, copyScales)
          enc.copyBufferToBuffer(Vsc[li], 0, nvs, 0, copyScales)
          grp.push(Ksc[li], Vsc[li])
          Ksc[li] = nks
          Vsc[li] = nvs
        }
        olds[li] = grp
      }
      device.queue.submit([enc.finish()])
      await device.queue.onSubmittedWorkDone()
    } catch (e) {
      // (a lost or destroyed device: up to 0.30.0 the error scope stayed pushed and the new
      // buffers stayed in place half copied)
      rollBack()
      await device.popErrorScope().catch(() => null)
      throw e
    }
    const oom = await device.popErrorScope()
    if (oom) {
      rollBack()
      throw new GpuOutOfMemoryError(`KV cache growth to ${newCap} positions failed: ${oom.message}`)
    }
    for (const li of kvLayers) for (const b of olds[li]) b.destroy()
    kvCapacity = newCap
    poolInvalidate()
  }

  // ---- sink-mode eviction (overflow: 'sinks') ----
  // Batched StreamingLLM compaction: keep the SINKS anchor positions plus the most recent
  // block, drop the middle. Cache bytes only MOVE (same-buffer copies are forbidden in WebGPU,
  // so each region bounces through one lazily-kept scratch buffer); nothing is re-roped or
  // requantized - the roll attention kernels rotate K by cache slot at read, so a moved row
  // simply reads as "closer". Queue order makes the copies land before any later dispatch, so
  // no CPU sync is needed. Called only from inside a turn (the op is already serialized).
  let evictScratch: GPUBuffer | null = null
  function evict(fill: number, need: number): number {
    evictions++
    cutRows(0) // rows move: no position holds what a prefill of the history there would write
    // free at least `need` slots plus a quarter-of-recent batch, so events stay rare
    const recent = fill - SINKS
    const batch = Math.min(recent, Math.max(need, Math.ceil((maxSeqLen - SINKS) / 4)))
    const keep = recent - batch
    if (keep <= 0) return SINKS // nothing recent survives (giant need): sinks only
    const rowK = KV * Dh * KVB
    const rowS = kv8 ? KV * (Dh / 32) * 4 : 0
    if (!evictScratch || evictScratch.size < keep * rowK) {
      evictScratch?.destroy()
      evictScratch = device.createBuffer({ size: keep * rowK, usage: CS | CD })
    }
    const enc = device.createCommandEncoder()
    const groups: Array<[GPUBuffer, number]> = []
    for (const li of kvLayers) {
      groups.push([Kc[li], rowK], [Vc[li], rowK])
      if (kv8) groups.push([Ksc[li], rowS], [Vsc[li], rowS])
    }
    for (const [buf, row] of groups) {
      enc.copyBufferToBuffer(buf, (SINKS + batch) * row, evictScratch, 0, keep * row)
      enc.copyBufferToBuffer(evictScratch, 0, buf, SINKS * row, keep * row)
    }
    device.queue.submit([enc.finish()])
    return SINKS + keep
  }
  // Make room for `n` more rows before recording a batch; returns the (possibly reduced) fill.
  const evictFor = (fill: number, n: number): number => (roll && fill + n > maxSeqLen ? evict(fill, fill + n - maxSeqLen) : fill)

  async function readback(buf: GPUBuffer, n: number): Promise<Float32Array> {
    const rb = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | CD })
    try {
      const enc = device.createCommandEncoder()
      enc.copyBufferToBuffer(buf, 0, rb, 0, n * 4)
      device.queue.submit([enc.finish()])
      await rb.mapAsync(GPUMapMode.READ)
      const out = new Float32Array(rb.getMappedRange().slice(0))
      rb.unmap()
      return out
    } finally {
      rb.destroy() // also when the map fails (a lost or destroyed device)
    }
  }
  async function readbackU32(buf: GPUBuffer, n: number): Promise<Uint32Array> {
    const rb = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | CD })
    try {
      const enc = device.createCommandEncoder()
      enc.copyBufferToBuffer(buf, 0, rb, 0, n * 4)
      device.queue.submit([enc.finish()])
      await rb.mapAsync(GPUMapMode.READ)
      const out = new Uint32Array(rb.getMappedRange().slice(0))
      rb.unmap()
      return out
    } finally {
      rb.destroy() // also when the map fails (a lost or destroyed device)
    }
  }

  // One pass over the layers for S rows from position posBase, in three steps so that a prefill
  // segment can submit between layers (runSegmentSplit) while every other caller encodes the
  // whole walk into one pass (stack).
  interface Walk { h: GPUBuffer; S: number; posBase: number; cos: GPUBuffer; sin: GPUBuffer; cur: GPUBuffer; layer0: GPUBuffer | null; arena: boolean }
  function walkStart(h: GPUBuffer, S: number, posBase: number): Walk {
    const { cos, sin } = ropeBufs(posBase, S)
    // Arena reuse (see the arena block above) is poolless-path only - the decode loop has its own
    // slot pool. Protected from recycling: the caller's input `h` (forward() reads the embed batch
    // back after submit) and layer 0's output (forward()'s layer0 checkpoint) - and every layer's
    // returned hidden until the NEXT layer has consumed it. A buffer recycled into a later
    // submission is safe too: the queue runs submissions in order.
    const arena = !rt.pool && !rt.SNR // SNR captures buffers for post-submit readback - reuse would overwrite them
    if (arena) rt.arena = rt.arena ?? new Map()
    return { h, S, posBase, cos, sin, cur: h, layer0: null, arena }
  }
  function walkLayer(w: Walk, pass: GPUComputePassEncoder, li: number): void {
    const mine: GPUBuffer[] = []
    if (w.arena) rt.arenaCur = mine
    const inH = w.cur
    w.cur = layer(pass, li, inH, w.S, w.posBase, w.cos, w.sin)
    if (li === 0) w.layer0 = w.cur
    if (w.arena) {
      rt.arenaCur = null
      for (const b of mine) if (b !== w.cur) arenaFree(b) // this layer's temporaries are consumed
      if (inH !== w.h && inH !== w.layer0) arenaFree(inH) //   the hidden this layer just consumed
    }
  }
  /** The final norm into a new buffer; the recurrent state moves on. */
  function walkEnd(w: Walk, pass: GPUComputePassEncoder): GPUBuffer {
    if (hybrid) {
      // advance the recurrent/conv state: what this call wrote is what the next one reads
      const wr = hybrid.writeSet()
      hybrid.st.prev = hybrid.st.par
      hybrid.st.par = wr
      hybrid.st.wr = -1
    }
    const fn = actBuf(w.S * Hd)
    rms(pass, w.cur, FINAL_NORM, w.S, Hd, fn)
    return fn
  }
  function stack(enc: GPUCommandEncoder, h: GPUBuffer, S: number, posBase: number): { fn: GPUBuffer; layer0: GPUBuffer | null } {
    const w = walkStart(h, S, posBase)
    const pass = enc.beginComputePass()
    for (let li = 0; li < A.layers; li++) walkLayer(w, pass, li)
    const fn = walkEnd(w, pass)
    pass.end()
    rt.arena = null // reuse never spans stack() calls (fn/layer0 are read after this submission)
    return { fn, layer0: w.layer0 }
  }

  const noTok = (what: string): Error => no(what + ': no tokens to process')
  const tooLong = (what: string, n: number): Error => no(`${what}: sequence length ${n} exceeds maxSeqLen ${maxSeqLen}`)
  // forward() is the reference path: float kernels for any row count (rt.FLOAT).
  async function forward(ids: number[], o?: { embeds?: PromptEmbeds[] }): Promise<ForwardResult> {
    checkIds(ids, A.vocab, 'forward')
    const spans = toSpans(o?.embeds, ids.length, 0, 'forward')
    rt.FLOAT = true
    try {
      live = spans
      return await forwardFloat(ids)
    } finally {
      rt.FLOAT = false
      live = NO_SPANS
    }
  }
  async function forwardFloat(ids: number[]): Promise<ForwardResult> {
    const S = ids.length
    if (S === 0) throw noTok('forward')
    if (S > maxSeqLen) throw tooLong('forward', S)
    // forward() overwrites K/V at positions 0..S-1 of every layer: whatever conversation the cache
    // held is gone, so nothing may reuse it. Same rule as an aborted prefill.
    fullHistory = []
    cacheLen = 0
    cutRows(0) // (float rows, from position 0)
    await ensureKvCapacity(S)
    const vocab = W.lm_head.N!
    // Segmented like runPrefill (bit-exact by the same composition the reuse gates prove), so a
    // long forward() neither dispatches >65535 workgroups in one dimension (S*heads at full
    // maxSeqLen) nor binds an S x vocab logits buffer beyond the negotiated binding limit. The
    // segment is capped at 32 rows because that is exactly what needBind reserves for logits
    // (32 * vocab * 4): a 256-row segment binds 8x the reserve and only fits today because the
    // lm_head weight binding happens to be >= 1024*vocab bytes when hidden >= 2048 - zero margin
    // at hidden 2048, silently over the limit below it. forward() is a verification path, so the
    // extra segmentation cost is irrelevant.
    const embed = new Float32Array(S * Hd),
      layer0 = new Float32Array(S * Hd),
      finalnorm = new Float32Array(S * Hd),
      logits = new Float32Array(S * vocab)
    rt.transients = []
    const sizer = segSizer(Math.min(PREFILL_SEG_HY, 32), 32) // same time budget as runPrefill: a 32-token segment of a large model outruns WebKit's 3 s limit
    let prefillSeg = sizer.first
    try {
      for (let off = 0; off < S; ) {
        const seg = ids.slice(off, off + prefillSeg)
        const tSeg = performance.now()
        const enc = device.createCommandEncoder()
        const embedOut = embedBatch(enc, seg, off)
        const { fn, layer0: l0 } = stack(enc, embedOut, seg.length, off)
        const lg = device.createBuffer({ size: seg.length * vocab * 4, usage: S_ | CS })
        rt.transients.push(lg)
        const pass = enc.beginComputePass()
        lmHead(pass, fn, seg.length, lg)
        pass.end()
        device.queue.submit([enc.finish()])
        await device.queue.onSubmittedWorkDone()
        const dt = performance.now() - tSeg
        sizer.log?.push([seg.length, dt])
        prefillSeg = sizer.next(prefillSeg, dt, seg.length)
        embed.set(await readback(embedOut, seg.length * Hd), off * Hd)
        layer0.set(await readback(l0!, seg.length * Hd), off * Hd)
        finalnorm.set(await readback(fn, seg.length * Hd), off * Hd)
        logits.set(await readback(lg, seg.length * vocab), off * vocab)
        flushTransients() // this segment's scratch is dead; the peak stays at one segment
        off += seg.length
      }
      return { embed, layer0, finalnorm, logits, vocab, sequenceLength: S }
    } finally {
      flushTransients()
      rt.transients = null
    }
  }

  // Segment sizing shared by runPrefill and forward(). `cap` is the largest segment the caller
  // allows (its memory bound); a pinned size ignores it, up to `pinCap`. Test hooks: __SEG pins the
  // size (verify-hybrid seg-equivalence + the real-27B segment sweep); __SEG_BUDGET_MS forces the time budget on any browser; __SEG_LOG, when
  // set to an array, receives [tokens, ms] for every segment that was waited on (the Safari gate
  // reads it). Under a time budget the first segment is a small probe and every later one is sized
  // from the measured time per token of the segment before it, so it also follows the cost growth
  // of attention over a long context. Never above `cap`. A hybrid segment of RECUR_FLUSH tokens or
  // more is kept to a whole RECUR_FLUSH multiple; under that any size is allowed (the recurrence
  // runs 1..RECUR_FLUSH tokens as one dispatch, as decode does), so a model too slow for 16 tokens
  // inside the budget still gets a segment that fits. Segment size never changes the result (the
  // seg-equivalence gates), only how much work one submission carries.
  function segSizer(cap: number, pinCap = Infinity): { first: number; next: (cur: number, ms: number, n: number) => number; log?: [number, number][] } {
    const hooks = globalThis as { __SEG?: number; __SEG_LOG?: [number, number][] }
    const pinned = hooks.__SEG ?? 0
    const budgetMs = pinned ? 0 : submitBudgetMs()
    const first = pinned ? Math.min(pinned, pinCap) : budgetMs > 0 ? Math.min(cap, SEG_PROBE) : cap
    const next = (cur: number, ms: number, n: number): number => {
      if (budgetMs <= 0) return cur
      const perTok = Math.max(1e-3, ms / n)
      let want = Math.min(Math.floor(budgetMs / perTok), cur * 4) // grow at most 4x per step: one fast reading cannot jump straight to an over-long segment
      if (A.hybrid && want >= RECUR_FLUSH) want = Math.floor(want / RECUR_FLUSH) * RECUR_FLUSH
      return Math.max(1, Math.min(want, cap))
    }
    return { first, next, log: Array.isArray(hooks.__SEG_LOG) ? hooks.__SEG_LOG : undefined }
  }

  // Long prefills run in SEGMENTS. One submission holding all layers' scratch for S tokens keeps
  // ~S x 4.3 MB of VRAM in flight (a 1000-token prompt ~4 GB): on unified-memory devices that
  // stalls the whole system, especially with other models resident. Segments cap the spike at one
  // segment's scratch (flushed between them), stay bit-exact by the same composition the
  // reuse-prefill gates prove (each segment writes K/V at its offset and attends to everything
  // before it), and give an abort a place to land mid-prompt, so a superseded turn no longer
  // blocks the GPU for whole seconds. Returns the LAST segment's final-norm buffer + the final
  // token's row within it, or null when aborted (fullHistory is cleared: K/V is only partially
  // written, so nothing may reuse the sequence).
  // Outside WebKit (no submission time budget) a segment is also SUBMITTED a layer at a time,
  // with at most PREFILL_IN_FLIGHT submissions queued on the GPU while the next layer is encoded
  // (runSegmentSplit): the same dispatches in the same order, so the same values bit for bit, but
  // an abort lands between two layers instead of at the end of a segment (Ternary-Bonsai-2 4B on
  // an M1: a 256-token segment is 2.9 s of GPU work, an abort settled 1.2 to 1.9 s after it was
  // asked for and now 0.23 to 0.25 s), and the CPU encodes while the GPU runs (prefill 0-2 %
  // faster). WebKit keeps one submission per segment, sized by time (segSizer).
  // Prefill runs the float kernels (rt.FLOAT), whatever its segment sizes, unless the batched
  // integer kernels are compiled (pop.rows).
  async function runPrefill(ids: number[], posBase: number, signal?: AbortSignal): Promise<{ fn: GPUBuffer; lastRow: number } | null> {
    rt.FLOAT = !pop?.rows
    try {
      return await runPrefillSegments(ids, posBase, signal)
    } finally {
      rt.FLOAT = false
    }
  }
  // Where the completed segments of the last prefill end (an absolute position: the rows an
  // aborted prefill wrote whole), and a checkpoint for its caller to take when it is through.
  let prefillDone = 0
  let ckAfter: { tokens: number[]; prefix: boolean } | null = null
  async function runPrefillSegments(ids: number[], posBase: number, signal?: AbortSignal): Promise<{ fn: GPUBuffer; lastRow: number } | null> {
    prefillDone = posBase
    const ck = ckAfter
    ckAfter = null
    let fn: GPUBuffer | null = null
    let lastRow = 0
    const sizer = segSizer(PREFILL_SEG_HY)
    let segLen = sizer.first
    // test hook: globalThis.__PREFILL_SPLIT = false submits each segment whole, as WebKit does
    const split = submitBudgetMs() === 0 && (globalThis as { __PREFILL_SPLIT?: boolean }).__PREFILL_SPLIT !== false
    const aborted = (): null => {
      fullHistory = []
      cacheLen = 0
      return null
    }
    for (let off = 0; off < ids.length; ) {
      if (off > 0 && signal?.aborted) return aborted()
      const seg = ids.slice(off, off + segLen)
      // Fail LOUDLY if this segment's transient scratch cannot really be allocated: a failed
      // createBuffer does not throw - WebGPU returns an invalid buffer whose writes are discarded,
      // and the model degenerates silently (the 0.15/0.18 27B corruption class). The scope wraps
      // every transient allocation and the submission. Backends that over-commit without reporting
      // (some Metal configurations) slip past this, which is why the segment size is ALSO
      // memory-budgeted (PREFILL_SEG_HY) - this guard is the backstop for backends that do report.
      const tSeg = performance.now()
      device.pushErrorScope('out-of-memory')
      if (split) {
        const out = await runSegmentSplit(seg, posBase + off, signal)
        if (!out) {
          await device.popErrorScope()
          await device.queue.onSubmittedWorkDone() // what was submitted finishes before the caller frees its scratch
          return aborted()
        }
        fn = out
      } else {
        const enc = device.createCommandEncoder()
        fn = stack(enc, embedBatch(enc, seg, posBase + off), seg.length, posBase + off).fn
        device.queue.submit([enc.finish()])
      }
      lastRow = seg.length - 1
      const oom = await device.popErrorScope()
      if (oom) throw new GpuOutOfMemoryError(`bitgpu: GPU out of memory during prefill (segment of ${seg.length} tokens at position ${posBase + off}) - the output would have been silently corrupted. Lower maxSeqLen, use kvCache: 'q8', or free GPU memory.`)
      off += seg.length
      if (off < ids.length) {
        await device.queue.onSubmittedWorkDone()
        const dt = performance.now() - tSeg
        flushTransients() // this segment's scratch is dead; the peak stays at one segment
        sizer.log?.push([seg.length, dt])
        segLen = sizer.next(segLen, dt, seg.length)
        prefillDone = posBase + off
      }
    }
    prefillDone = posBase + ids.length
    if (ck) await ckSave(posBase + ids.length, ck.tokens, ck.prefix)
    return { fn: fn!, lastRow }
  }
  // One prefill segment submitted a layer at a time (see runPrefillSegments): before a layer's
  // submission waits until fewer than PREFILL_IN_FLIGHT are still running; null when `signal`
  // was aborted between two submissions (the work already submitted still runs).
  async function runSegmentSplit(seg: number[], posBase: number, signal?: AbortSignal): Promise<GPUBuffer | null> {
    let enc = device.createCommandEncoder()
    const w = walkStart(embedBatch(enc, seg, posBase), seg.length, posBase)
    const running: Promise<undefined>[] = []
    let fn: GPUBuffer | null = null
    try {
      for (let li = 0; li < A.layers; li++) {
        const pass = enc.beginComputePass()
        walkLayer(w, pass, li)
        if (li === A.layers - 1) fn = walkEnd(w, pass)
        pass.end()
        while (running.length >= PREFILL_IN_FLIGHT) await running.shift()
        device.queue.submit([enc.finish()])
        if (fn) return fn
        const done = device.queue.onSubmittedWorkDone()
        done.catch(() => {}) // a lost device rejects it; whoever waits on it sees that
        running.push(done)
        if (signal?.aborted) return null
        enc = device.createCommandEncoder()
      }
      return fn
    } finally {
      rt.arena = null
    }
  }

  // Integer decode's run-time guard. Every decode step hands back its winning logit with the
  // token; a value no language model produces (not finite, or absurdly large) means the integer
  // kernels went wrong on this device or input, and the engine drops to the float kernels for
  // good: the caller redoes the step, which is always possible (see the decode loops).
  const popLive = (): boolean => pop !== null && rt.POP
  // test hook: globalThis.__POP_FAULT = n makes the n-th check of an engine fail (read at creation)
  let popFault = (globalThis as { __POP_FAULT?: number }).__POP_FAULT ?? 0
  const logitOk = (m: number): boolean => {
    if (popFault > 0 && popLive() && --popFault === 0) return false
    return Number.isFinite(m) && m > -1e30 && Math.abs(m) < 1e4
  }
  const popOff = (why: string): void => {
    if (!popLive()) return
    popEpoch++
    cutRows(0) // a prefill from now on runs the float kernels: no row holds what it would write
    rt.POP = false
    poolInvalidate() // the pooled bind groups were built for the integer kernels' dispatch sequence
    console.warn(`bitgpu: integer decode gave ${why}; this engine continues on the float kernels`)
  }

  // GPU-resident decode: argmax + embedding gather run on the GPU so the token id never leaves it;
  // chain syncN steps per CPU sync (deferred readback). Bit-exact: only the readback timing changes.
  async function generateImpl(ids: number[], posBase: number, nTokens: number, full: Set<string> | null = null, syncN: number = SYNC_N, ctl?: { stopTokens?: number[]; onToken?: (id: number) => void; signal?: AbortSignal; sample?: GpuSample }): Promise<RawGenResult> {
    await ensureKvCapacity(posBase + ids.length + nTokens)
    const vocab = W.lm_head.N!
    // GPU draw (ctl.sample): the step's token is chosen on the GPU from the top-K (sampler_draw)
    // instead of by argmax, so sampled decode runs this same chained, pipelined loop - stop
    // tokens, aborts, cache reuse and the hybrid state rewind are the greedy loop's. The
    // randomness is one uniform number per decode position from the seeded stream, uploaded up
    // front (a replayed step draws its number again). The repetition / presence set is a bit
    // per vocabulary entry on the GPU, seeded from the whole conversation and extended by each
    // draw; after a cut that keeps decoding it is rebuilt from the tokens kept.
    const sm = ctl?.sample ?? null
    const smBufs: GPUBuffer[] = []
    let pickTo = (pass: GPUComputePassEncoder, idx: number): void => argmaxTo(pass, lg, tokBuf, idx, maxBuf)
    let syncSeen = (_kept: number[]): void => {}
    if (sm) {
      const mkB = (n: number, extra = 0): GPUBuffer => {
        const b = device.createBuffer({ size: Math.max(4, n * 4), usage: S_ | CS | extra })
        smBufs.push(b)
        return b
      }
      const candIds = mkB(sm.K),
        candVals = mkB(sm.K),
        rndBuf = mkB(Math.max(1, nTokens), CD),
        seenBuf = mkB(Math.ceil(vocab / 32), CD)
      const topk = makeTopK(sm.K, vocab)
      smBufs.push(...topk.bufs)
      if (!sm.greedy) {
        const rng = new MT19937(sm.seed)
        const u = new Float32Array(Math.max(1, nTokens))
        for (let i = 0; i < u.length; i++) u[i] = Math.min(rng.random(), 0.99999994) // f32 below 1
        device.queue.writeBuffer(rndBuf, 0, u)
      }
      const pen = sm.penalty !== 1 || sm.presence !== 0
      syncSeen = (kept: number[]): void => {
        if (!pen) return
        const bits = new Uint32Array(Math.ceil(vocab / 32))
        for (const t of sm.history) bits[t >>> 5] |= 1 << (t & 31)
        for (const t of kept) bits[t >>> 5] |= 1 << (t & 31)
        device.queue.writeBuffer(seenBuf, 0, bits)
      }
      syncSeen([])
      const flags = (sm.greedy ? 1 : 0) | (pen ? 2 : 0)
      pickTo = (pass, idx) => {
        if (pen) run(pass, 'sampler_penalty_set', [['u', vocab], ['u', 0], ['f', sm.penalty], ['f', sm.presence]], [seenBuf], lg, vocab)
        topk.run(pass, lg, candIds, candVals)
        setup(pass, 'sampler_draw', [['u', sm.K], ['u', idx], ['f', 1 / sm.temperature], ['f', sm.topP], ['f', sm.minP], ['u', flags], ['u', 0], ['u', 0]], [candIds, candVals, rndBuf], [tokBuf, maxBuf, seenBuf])
        pass.dispatchWorkgroups(1)
      }
    }
    const tokBuf = device.createBuffer({ size: Math.max(1, nTokens) * 4, usage: S_ | CS }) // GPU-resident token ids
    const maxBuf = device.createBuffer({ size: Math.max(1, nTokens) * 4, usage: S_ | CS }) // each token's logit (the step's sanity check)
    const embG = device.createBuffer({ size: Hd * 4, usage: S_ | CS | CD }) // GPU embedding of the current token (lives across the whole call)
    const lg = device.createBuffer({ size: vocab * 4, usage: S_ | CS })
    const rbFree: GPUBuffer[] = [] // token readback buffers: idle, and every one created (for cleanup)
    const rbAll: GPUBuffer[] = []
    // set where the finally below restores it (up to 0.30.0 it was set first, so a throw while the
    // buffers above were made - profileDecode with a token count that is not a number - left the
    // profiling switch on for every later call)
    rt.FULL = full
    rt.transients = [] // track prefill scratch so it can be destroyed once the prefill completes
    try {
      const t0 = performance.now()
      // prefill (CPU embed of the known prompt, segmented) -> last hidden -> lm_head -> GPU argmax
      const pfx = await runPrefill(ids, posBase, ctl?.signal)
      if (!pfx) return { prefillMs: performance.now() - t0, decodeMs: 0, tokPerSec: 0, tokens: [], firstArgmax: -1, recMs: 0, gpuMs: 0, rbMs: 0 }
      const lastP = actBuf(Hd)
      const headFirst = async (copy: boolean): Promise<number> => {
        const encP = device.createCommandEncoder()
        if (copy) encP.copyBufferToBuffer(pfx.fn, pfx.lastRow * Hd * 4, lastP, 0, Hd * 4)
        let pp = encP.beginComputePass()
        lmHead(pp, lastP, 1, lg)
        pp.end()
        pp = encP.beginComputePass()
        pickTo(pp, 0)
        pp.end()
        device.queue.submit([encP.finish()])
        await device.queue.onSubmittedWorkDone()
        return (await readbackU32(tokBuf, 1))[0]
      }
      let firstTok = await headFirst(true)
      if (popLive() && !logitOk((await readback(maxBuf, 1))[0])) {
        popOff('an out-of-range logit')
        syncSeen([]) // the rejected pick is not part of the conversation
        firstTok = await headFirst(false) // the head again, float (the prefill itself is float)
      }
      flushTransients() // the last segment's scratch is dead now
      const prefillMs = performance.now() - t0

      const gen: number[] = []
      let recMs = 0,
        gpuMs = 0,
        rbMs = 0,
        tsNs = 0
      const tsOn = rt.TS_PROFILE && hasTS
      const t1 = performance.now()
      let total = 1 // decode positions consumed (incl. prefill's first)
      const stopSet = ctl?.stopTokens ? new Set(ctl.stopTokens) : null
      let stopped = stopSet?.has(firstTok) ?? false
      if (!stopped) {
        gen.push(firstTok) // a stop token is never emitted, even at position 0
        ctl?.onToken?.(firstTok)
      }
      poolInvalidate() // rebuild cached bind groups against this call's buffers
      // cache slot where the next fed token's K/V lands; a first token that is a stop token
      // leaves the prompt's last token as the history's last, already in its slot (see generatePldImpl)
      let slot = posBase + ids.length - (stopped ? 1 : 0)
      // Under a submission time budget (WebKit) the chain starts at one step and grows to syncN
      // only while the measured time per step keeps the whole batch inside the budget: four
      // chained steps of a large model on a slow device are one multi-second submission.
      const budgetMs = submitBudgetMs()
      let chain = budgetMs > 0 ? 1 : syncN
      const stale = stopped && !!hybrid // the prompt's last token is in the recurrent state (see rebuildState)
      // Batches are PIPELINED: the next batch is encoded and submitted before the previous one's
      // tokens have been read back, so the GPU does not sit idle through the readback round trip
      // (about 2-3 ms per token on an M1 at four steps per batch). This needs nothing from the
      // CPU: the token a step feeds is gathered on the GPU from tokBuf. The price is that a stop
      // token or an abort is noticed with later steps already run, so the loop can TRUNCATE:
      //   - the KV cache needs nothing (rows past the cut are overwritten before they are read);
      //   - the hybrid backbone's recurrent state cannot be un-advanced, so every batch leaves the
      //     state it started from untouched (its steps alternate between two OTHER state sets,
      //     see hybrid.st) and a truncation goes back to that set and replays the steps before
      //     the cut. This also fixes plain (unpipelined) greedy decode, where a stop token used
      //     to leave the state advanced past the last emitted token.
      // One batch in flight (the old behaviour, minus one round trip per batch) under a WebKit
      // time budget and GPU-timestamp profiling. A rolling window evicts between batches, moving
      // cache rows down, and a truncation sets the slot from the slots its batch was given, so
      // there a batch that has to evict first waits until nothing is in flight (once per
      // quarter of the window; the batches between evictions stay pipelined).
      const pipeHook = (globalThis as { __DECODE_PIPE?: number }).__DECODE_PIPE
      let PIPE = tsOn || budgetMs > 0 ? 1 : Math.max(1, Math.min(2, pipeHook ?? 2))
      // each batch in flight pins one more state set: stay unpipelined when that is a lot of memory (the 27B)
      if (hybrid && PIPE > 1 && linearLayers.length * (rsSz + csSz) > 128 * 1048576) PIPE = 1
      if (hybrid) hybrid.ensureSets(PIPE + 2)
      interface Flight { total0: number; n: number; slot0: number; ck: number; toks: Promise<{ out: Uint32Array; max: Float32Array; dt: number }> }
      const flights: Flight[] = []
      let sched = total // decode positions scheduled (submitted)
      let schedSlot = slot
      // one decode step into `enc`: feed token idxOut-1 at cache position pos; with `head`, write token idxOut
      const step = (enc: GPUCommandEncoder, idxOut: number, pos: number, head: boolean, tsFirst = false, tsLast = false): void => {
        // profiling: stamp the GPU clock at the start of the batch's first pass and the end of its
        // last pass -> the delta is the batch's true on-GPU decode time (shipping path: tsOn=false).
        let pass = enc.beginComputePass(tsFirst ? { timestampWrites: { querySet: tsQ(), beginningOfPassWriteIndex: 0 } } : undefined)
        gatherOne(pass, tokBuf, idxOut - 1, embG)
        pass.end()
        const r = stack(enc, embG, 1, pos)
        if (!head) return
        const last = actBuf(Hd)
        enc.copyBufferToBuffer(r.fn, 0, last, 0, Hd * 4)
        pass = enc.beginComputePass(tsLast ? { timestampWrites: { querySet: tsQ(), endOfPassWriteIndex: 1 } } : undefined)
        lmHead(pass, last, 1, lg)
        pickTo(pass, idxOut)
        pass.end()
      }
      const submitBatch = (): void => {
        const batch = Math.min(chain, nTokens - sched)
        schedSlot = evictFor(schedSlot, batch) // sink mode: roll the window before the batch needs the room
        poolUse('decode') // reuse decode scratch + uniforms across batches; resets the slot indices
        const t = performance.now()
        const enc = device.createCommandEncoder()
        // the state this batch starts from, and two sets that are neither it nor a pending batch's
        const ck = hybrid ? hybrid.st.par : 0
        const pair: number[] = []
        if (hybrid) {
          const keep = new Set([ck, ...flights.map((f) => f.ck)])
          for (let i = 0; pair.length < 2; i++) if (!keep.has(i)) pair.push(i)
        }
        for (let j = 0; j < batch; j++) {
          if (hybrid) hybrid.st.wr = pair[j & 1]
          step(enc, sched + j, schedSlot + j, true, tsOn && j === 0, tsOn && j === batch - 1)
        }
        if (tsOn) {
          enc.resolveQuerySet(tsQ(), 0, 2, tsResolveBuf(), 0)
          enc.copyBufferToBuffer(tsResolveBuf(), 0, tsReadBuf(), 0, 16)
        }
        // the batch's tokens ride back in the same submission (mapAsync waits for it)
        // (tokens, then their logits)
        const rb = rbFree.pop() ?? device.createBuffer({ size: syncN * 8, usage: GPUBufferUsage.MAP_READ | CD })
        if (!rbAll.includes(rb)) rbAll.push(rb)
        enc.copyBufferToBuffer(tokBuf, sched * 4, rb, 0, batch * 4)
        enc.copyBufferToBuffer(maxBuf, sched * 4, rb, syncN * 4, batch * 4)
        device.queue.submit([enc.finish()])
        recMs += performance.now() - t
        const t2 = performance.now()
        const toks = rb.mapAsync(GPUMapMode.READ).then(() => {
          const m = rb.getMappedRange()
          const out = new Uint32Array(m.slice(0, batch * 4))
          const max = new Float32Array(m.slice(syncN * 4, syncN * 4 + batch * 4))
          rb.unmap()
          rbFree.push(rb)
          return { out, max, dt: performance.now() - t2 }
        })
        toks.catch(() => {}) // a batch still in flight when the device is lost is never awaited: no unhandled rejection
        flights.push({ total0: sched, n: batch, slot0: schedSlot, ck, toks })
        sched += batch
        schedSlot += batch
      }
      // Cut the run before step j of batch f: wait out everything submitted, rewind the hybrid
      // state to the batch's start and replay its first j steps (no head: their tokens are known).
      const truncate = async (f: Flight, j: number, pending: Flight[]): Promise<void> => {
        await Promise.all(pending.map((x) => x.toks))
        if (hybrid) {
          hybrid.st.par = f.ck
          hybrid.st.wr = -1
          if (j > 0) {
            poolUse('decode')
            const enc = device.createCommandEncoder()
            for (let jj = 0; jj < j; jj++) step(enc, f.total0 + jj, f.slot0 + jj, false)
            device.queue.submit([enc.finish()])
            await device.queue.onSubmittedWorkDone()
          }
        }
        total = f.total0 + j
        slot = f.slot0 + j
      }
      while (!stopped) {
        const aborted = ctl?.signal?.aborted ?? false
        while (!aborted && flights.length < PIPE && sched < nTokens && !(roll && flights.length > 0 && schedSlot + Math.min(chain, nTokens - sched) > maxSeqLen)) submitBatch()
        if (flights.length === 0) break
        if (aborted) {
          // drop what is in flight: the tokens returned so far are exactly what the state holds
          const pending = flights.splice(0)
          await truncate(pending[0], 0, pending)
          break
        }
        const f = flights.shift()!
        let t = performance.now()
        const { out, max, dt } = await f.toks
        gpuMs += PIPE > 1 ? performance.now() - t : dt // pipelined: the wait for THIS batch, which overlaps the next one's run
        if (budgetMs > 0) chain = Math.max(1, Math.min(syncN, Math.floor(budgetMs / Math.max(1e-3, dt / f.n))))
        if (tsOn) {
          await tsReadBuf().mapAsync(GPUMapMode.READ)
          const ticks = new BigUint64Array(tsReadBuf().getMappedRange())
          tsNs += Number(ticks[1] - ticks[0]) // timestamp-query values are nanoseconds
          tsReadBuf().unmap()
        }
        t = performance.now()
        let j = 0
        let bad = false
        for (; j < f.n; j++) {
          if (popLive() && !logitOk(max[j])) { bad = true; break } // nothing from this step on is kept
          const tk = out[j]
          if (stopSet?.has(tk)) { stopped = true; break } // a stop token is never emitted
          gen.push(tk)
          ctl?.onToken?.(tk)
        }
        rbMs += performance.now() - t
        if (bad) {
          // integer decode went out of range at step j: float kernels from here on. The steps
          // before j are replayed (float) from the batch's starting state, then decoding resumes.
          popOff('an out-of-range logit')
          await truncate(f, j, flights.splice(0))
          syncSeen(gen) // the discarded steps' picks are not part of the conversation
          sched = total
          schedSlot = slot
          continue
        }
        if (stopped) {
          // step j fed the last emitted token to produce the stop token: the state must end before it
          await truncate(f, j, flights.splice(0))
          break
        }
        total = f.total0 + f.n
        slot = f.slot0 + f.n
      }
      cacheLen = slot // sink-mode bookkeeping: the last history token's (re-feed) slot
      const decodeMs = performance.now() - t1,
        nd = Math.max(1, gen.length - 1)
      return { prefillMs, decodeMs, tokPerSec: nd / (decodeMs / 1000), tokens: gen, firstArgmax: firstTok, recMs: recMs / nd, gpuMs: gpuMs / nd, rbMs: rbMs / nd, tsMs: tsOn ? tsNs / 1e6 / nd : 0, stale }
    } finally {
      // Restore the shared flags even when a step throws (a stuck active pool would corrupt every
      // later call), and release this call's GPU scratch instead of waiting on GC.
      poolUse(null)
      rt.FULL = null
      flushTransients()
      rt.transients = null
      tokBuf.destroy()
      maxBuf.destroy()
      embG.destroy()
      lg.destroy()
      for (const b of rbAll) b.destroy()
      for (const b of smBufs) b.destroy()
    }
  }

  // Sampled decode (do_sample): the GPU pre-filters the logits in place (repetition_penalty +
  // no_repeat_ngram bans) and selects the top-K on the GPU (makeTopK); only K (id, logit) pairs
  // are read back, and the CPU does temperature + softmax + MT19937 multinomial (exact transformers.js
  // semantics). Per-step (syncN=1) because the chosen token is picked on the CPU and feeds the next
  // step's embed gather. A GREEDY turn with processors (repetition_penalty / no_repeat_ngram) also
  // runs here - the chain filters, then pick() takes the penalized argmax without touching the RNG.
  // Plain greedy decode (generateImpl) is the separate, untouched GPU-resident path.
  // Exact top-K of one row of logits into candIds/candVals, in descending order (lowest id first
  // among equals): four dispatches that read the vocabulary twice, in parallel, instead of K
  // single-workgroup scans (see topk_scan.wgsl). Same result as K rounds of a masked argmax
  // (scripts/verify-kernels.mjs compares them with shaders/reference/argmax_masked.wgsl).
  function makeTopK(K: number, vocab: number): { bufs: GPUBuffer[]; run: (pass: GPUComputePassEncoder, lg: GPUBuffer, candIds: GPUBuffer, candVals: GPUBuffer) => void } {
    const C = TOPK_CHUNK
    const chunks = Math.ceil(vocab / C)
    const cap = Math.max(1024, 8 * K)
    const mk = (n: number): GPUBuffer => device.createBuffer({ size: n * 4, usage: S_ })
    const chunkMax = mk(chunks), topIds = mk(K), topVals = mk(K), count = mk(1), listIds = mk(cap), listVals = mk(cap)
    const scan = (pass: GPUComputePassEncoder, lg: GPUBuffer, mode: number): void => {
      setup(pass, 'topk_scan', [['u', vocab], ['u', K], ['u', C], ['u', mode], ['u', cap], ['u', 0], ['u', 0], ['u', 0]], [lg, topVals], [chunkMax, count, listIds, listVals])
      pass.dispatchWorkgroups(Math.ceil(chunks / 64))
    }
    return {
      bufs: [chunkMax, topIds, topVals, count, listIds, listVals],
      run: (pass, lg, candIds, candVals) => {
        scan(pass, lg, 0) // chunk maxima
        setup(pass, 'topk_merge', [['u', 0], ['u', K], ['u', chunks], ['u', 2]], [listIds, listVals, chunkMax, count], [topIds, topVals]) // threshold = the K-th largest
        pass.dispatchWorkgroups(1)
        scan(pass, lg, 1) // candidates: every logit >= threshold
        setup(pass, 'topk_merge', [['u', cap], ['u', K], ['u', vocab], ['u', 1]], [listIds, listVals, lg, count], [candIds, candVals])
        pass.dispatchWorkgroups(1)
      },
    }
  }

  async function generateSampledImpl(ids: number[], posBase: number, nTokens: number, genOpts: GenerateOptions, history: number[], rngIn?: MT19937): Promise<RawGenResult> {
    await ensureKvCapacity(posBase + ids.length + nTokens)
    // `ids` = the tokens to prefill this turn (the whole prompt, or [lastToken, ...delta] on reuse).
    // `history` = the FULL conversation token sequence (shared, mutated): the sampler's penalty/ngram
    // see the entire sequence, like transformers.js; generated tokens are pushed onto it.
    const sampled = genOpts.temperature != null && genOpts.temperature > 0
    const vocab = W.lm_head.N!
    const K = Math.max(1, Math.min(genOpts.topK ?? 20, vocab))
    // logprobs: run extra argmax rounds when N exceeds the sampling top-K, but NEVER let it widen
    // the sampling pool - the draw stays over the first K candidates, bit-identical with or
    // without logprobs on.
    const lpN = Math.max(0, Math.min(Math.floor(genOpts.logprobs ?? 0), 32, vocab))
    const KT = Math.max(K, lpN)
    const temperature = genOpts.temperature ?? 1
    const penalty = genOpts.repetitionPenalty ?? 1
    const presence = genOpts.presencePenalty ?? 0
    const lastN = Math.max(0, Math.floor(genOpts.penaltyLastN ?? 0))
    const topP = genOpts.topP ?? 1
    const minP = genOpts.minP ?? 0
    const ngramN = genOpts.noRepeatNgramSize ?? 0
    // DRY (applyDry): CPU-side over the candidates, needs the live history - so it lives here in
    // the sampler chain, applied to both the sampled draw and the penalized-argmax greedy pick.
    const dryO = (genOpts.dryMultiplier ?? 0) > 0 ? { multiplier: genOpts.dryMultiplier!, base: genOpts.dryBase ?? 1.75, allowedLength: genOpts.dryAllowedLength ?? 2, range: genOpts.dryRange ?? 0, breakers: new Set(genOpts.dryBreakers ?? []) } : null
    const topNS = genOpts.topNSigma ?? 0 // top-n-sigma: keep candidates with logit >= max - n*sigma (sigma over the FULL penalized logits, GPU-reduced)
    const stopSet = genOpts.stopTokens ? new Set(genOpts.stopTokens) : null
    const onToken = genOpts.onToken
    const signal = genOpts.signal
    const rng = rngIn ?? new MT19937(genOpts.seed)

    // persistent buffers (stable across steps for bind-group caching; not via actBuf)
    const tokBuf = device.createBuffer({ size: Math.max(1, nTokens) * 4, usage: S_ | CS | CD })
    const lg = device.createBuffer({ size: vocab * 4, usage: S_ | CS })
    const candIds = device.createBuffer({ size: KT * 4, usage: S_ | CS })
    const candVals = device.createBuffer({ size: KT * 4, usage: S_ | CS })
    const topk = makeTopK(KT, vocab)
    const lseBuf = device.createBuffer({ size: 4, usage: S_ | CS }) // log-sum-exp normalizer (logprobs)
    const sigBuf = device.createBuffer({ size: 12, usage: S_ | CS }) // top-n-sigma moments [sum, sumsq, count] centered on max
    const sigOff = KT * 8 + (lpN ? 4 : 0)
    // Sized for the common case, grown on demand: under overflow 'sinks' the penalty history is
    // the WHOLE conversation (unbounded by maxSeqLen), so distinct-token/ngram-ban counts can
    // exceed any fixed bound; an oversized writeBuffer would be silently DROPPED (validation
    // error) and the sampler would keep penalizing the previous step's ids.
    let affBuf = device.createBuffer({ size: maxSeqLen * 4, usage: S_ | CD })
    let banBuf = device.createBuffer({ size: maxSeqLen * 4, usage: S_ | CD })
    const grow = (b: GPUBuffer, bytes: number): GPUBuffer => {
      if (bytes <= b.size) return b
      b.destroy() // safe: destruction defers until submitted work using it completes
      return device.createBuffer({ size: 1 << (32 - Math.clz32(bytes - 1)), usage: S_ | CD })
    }
    const rbBuf = device.createBuffer({ size: sigOff + (topNS > 0 ? 12 : 0), usage: GPUBufferUsage.MAP_READ | CD })
    const embG = device.createBuffer({ size: Hd * 4, usage: S_ | CS | CD })

    // upload the CPU-computed deduped id set + ngram bans for the current history; return their lengths
    const writeAffBan = (history: number[]): { affLen: number; banLen: number } => {
      const aff = penalty !== 1 || presence !== 0 ? affectedIds(history, lastN) : new Uint32Array(0)
      if (aff.length) device.queue.writeBuffer((affBuf = grow(affBuf, aff.byteLength)), 0, aff)
      const ban = ngramN > 0 ? ngramBans(history, ngramN) : []
      if (ban.length) device.queue.writeBuffer((banBuf = grow(banBuf, ban.length * 4)), 0, Uint32Array.from(ban))
      return { affLen: aff.length, banLen: ban.length }
    }
    // penalty pre-filter (+ logprobs normalizer) + top-KT, all in the given pass (after
    // lm_head wrote lg). The log-sum-exp and sigma run first, on the same logits.
    const samplerChain = (pass: GPUComputePassEncoder, affLen: number, banLen: number): void => {
      setup(pass, 'sampler_penalty', [['u', affLen], ['u', banLen], ['f', penalty], ['u', 0xff800000], ['f', presence]], [affBuf, banBuf], [lg])
      pass.dispatchWorkgroups(1)
      if (lpN) {
        setup(pass, 'logsumexp', [['u', vocab], ['u', 0], ['u', 0], ['u', 0]], [lg], [lseBuf])
        pass.dispatchWorkgroups(1)
      }
      if (topNS > 0) {
        setup(pass, 'sampler_sigma', [['u', vocab], ['u', 0], ['u', 0], ['u', 0]], [lg], [sigBuf])
        pass.dispatchWorkgroups(1)
      }
      topk.run(pass, lg, candIds, candVals)
    }
    const copyCands = (enc: GPUCommandEncoder): void => {
      enc.copyBufferToBuffer(candIds, 0, rbBuf, 0, KT * 4)
      enc.copyBufferToBuffer(candVals, 0, rbBuf, KT * 4, KT * 4)
      if (lpN) enc.copyBufferToBuffer(lseBuf, 0, rbBuf, KT * 8, 4)
      if (topNS > 0) enc.copyBufferToBuffer(sigBuf, 0, rbBuf, sigOff, 12)
    }
    let sigma = 0 // stddev of the current step's penalized logits (set per readback when topNS > 0)
    const readCands = async (): Promise<{ ci: Uint32Array; cv: Float32Array; lse: number }> => {
      await rbBuf.mapAsync(GPUMapMode.READ)
      const mapped = rbBuf.getMappedRange()
      const ci = new Uint32Array(mapped.slice(0, KT * 4))
      const cv = new Float32Array(mapped.slice(KT * 4, KT * 8))
      const lse = lpN ? new Float32Array(mapped.slice(KT * 8, KT * 8 + 4))[0] : 0
      if (topNS > 0) {
        const [sm, sq, c] = new Float32Array(mapped.slice(sigOff, sigOff + 12))
        sigma = c > 0 ? Math.sqrt(Math.max(0, sq / c - (sm / c) ** 2)) : 0
      }
      rbBuf.unmap()
      return { ci, cv, lse }
    }
    // top-n-sigma prefix cut: candidates are descending, so the kept set is the prefix with
    // logit >= (subset max) - n*sigma; never empties (the max itself always survives)
    const sigTrim = (ids: ArrayLike<number>, vals: ArrayLike<number>): { ids: number[]; vals: number[] } | null => {
      if (!(topNS > 0) || vals.length === 0) return null
      const cut = vals[0] - topNS * sigma
      let m = 1
      while (m < vals.length && vals[m] >= cut) m++
      return { ids: Array.prototype.slice.call(ids, 0, m), vals: Array.prototype.slice.call(vals, 0, m) }
    }
    // logprobs bookkeeping: the chosen token's logit (set by every chooseToken path) and the
    // per-emitted-token records (aligned with the returned tokens)
    let chosenLogit = 0
    const lpOut: TokenLogprobs[] | null = lpN ? [] : null
    const recordLp = (ci: Uint32Array, cv: Float32Array, lse: number): void => {
      if (!lpOut) return
      const top: { id: number; logprob: number }[] = []
      for (let i = 0; i < lpN; i++) top.push({ id: ci[i], logprob: cv[i] - lse })
      lpOut.push({ logprob: chosenLogit - lse, top })
    }
    // candidates are descending, so ci[0] is the argmax of the penalized logits (greedy+processors);
    // sampling and filtering see only the first K candidates (KT > K rounds exist for logprobs only)
    const pick = (ciAll: Uint32Array, cvAll: Float32Array): number => {
      const ci = ciAll.subarray(0, K)
      const cv = cvAll.subarray(0, K)
      let ids: ArrayLike<number> = ci, vals: ArrayLike<number> = cv
      const st = sigTrim(ci, cv)
      if (st) { ids = st.ids; vals = st.vals }
      if (dryO) { const a = applyDry(ids as number[], vals as number[], history, dryO); ids = a.ids; vals = a.vals }
      const tk = sampled ? sampleFromCandidates(ids as number[], vals as number[], temperature, rng, topP, minP) : (ids as number[])[0]
      chosenLogit = cv[ci.indexOf(tk)] // pre-DRY logit: reported logprobs stay consistent with the GPU lse
      return tk
    }
    const filter = genOpts.candidateFilter
    // Constrained pick (candidateFilter): keep the permitted subset in rank order and pick within
    // it - greedy takes the best permitted, sampling renormalizes the draw over them (exactly one
    // RNG draw per emitted token, like the unconstrained path). When the whole top-K is rejected,
    // walk the FULL vocabulary in logit order (rare: valid grammars almost always admit a top-K
    // token) and rebuild up to K permitted candidates; a grammar that admits nothing is a bug in
    // the filter and fails loudly.
    const chooseToken = async (ciAll: Uint32Array, cvAll: Float32Array): Promise<number> => {
      if (!filter) return pick(ciAll, cvAll)
      const ci = ciAll.subarray(0, K)
      const cv = cvAll.subarray(0, K)
      const perm = new Set(filter(ci, cv))
      {
        const pIds: number[] = []
        const pVals: number[] = []
        for (let i = 0; i < ci.length; i++)
          if (perm.has(ci[i])) {
            pIds.push(ci[i])
            pVals.push(cv[i])
          }
        // A filter may return ids OUTSIDE the candidates it was shown (e.g. chat's thinkBudget
        // forcing </think> when it is not in the top-K). An empty intersection must fall through
        // to the full-vocabulary walk below - which re-invokes the filter batch by batch until
        // the forced id is actually in view - never pick from an empty list.
        if (pIds.length === 0) return chooseTokenSlow()
        let ids = pIds, vals = pVals
        const st = sigTrim(pIds, pVals) // vs the permitted subset's max: the global max may be filtered out
        if (st) { ids = st.ids; vals = st.vals }
        if (dryO) { const a = applyDry(ids, vals, history, dryO); ids = a.ids; vals = a.vals }
        const tk = sampled ? sampleFromCandidates(ids, vals, temperature, rng, topP, minP) : ids[0]
        chosenLogit = pVals[pIds.indexOf(tk)] // pre-DRY
        return tk
      }
    }
    const chooseTokenSlow = async (): Promise<number> => {
      // The penalized logits, which the candidates were read from (nothing writes lg between the
      // top-K and this readback), so the filter-rejected top-K re-check and fail again (filters
      // are deterministic) and the extra logprobs-only rounds (K..KT) stay reachable.
      const all = await readback(lg, vocab)
      const order = Array.from(all.keys()).sort((a, b) => all[b] - all[a] || a - b)
      const pIds: number[] = []
      const pVals: number[] = []
      const B = 512
      for (let i = 0; i < order.length && pIds.length < K; i += B) {
        // Once at least one finite permitted token exists, the -inf tail (ngram-banned entries;
        // which no candidate is) cannot outrank it - stop. With NOTHING
        // permitted yet, keep walking INTO the -inf tail: a grammar/filter-required token that an
        // n-gram ban soft-banned must stay reachable (constraint outranks repetition heuristic) -
        // otherwise a schema needing e.g. one more ',' in a repetitive array throws mid-turn.
        if (all[order[i]] === -Infinity && pIds.length > 0) break
        const batch = order.slice(i, i + B)
        const ok = new Set(filter!(Uint32Array.from(batch), Float32Array.from(batch.map((id) => all[id]))))
        for (const id of batch) {
          if (ok.has(id)) {
            pIds.push(id)
            pVals.push(all[id])
            if (pIds.length >= K) break
          }
        }
        // Only reachable when nothing finite was permitted: keep exactly one banned token so the
        // pick is deterministic (a softmax over several -inf logits is NaN).
        if (pVals[0] === -Infinity) { pIds.length = 1; pVals.length = 1; break }
      }
      if (pIds.length === 0) throw no('bitgpu: candidateFilter permitted no token in the entire vocabulary')
      let ids = pIds, vals = pVals
      const st = sigTrim(pIds, pVals)
      if (st) { ids = st.ids; vals = st.vals }
      if (dryO) { const a = applyDry(ids, vals, history, dryO); ids = a.ids; vals = a.vals }
      const tk = sampled ? sampleFromCandidates(ids, vals, temperature, rng, topP, minP) : ids[0]
      chosenLogit = pVals[pIds.indexOf(tk)] // pre-DRY
      return tk
    }

    rt.transients = [] // track prefill scratch so it can be destroyed once the prefill completes
    try {
      const t0 = performance.now()
      // prefill (segmented) -> last hidden -> lm_head -> sampler chain, CPU samples the first token
      const pfx = await runPrefill(ids, posBase, signal)
      if (!pfx) return { prefillMs: performance.now() - t0, decodeMs: 0, tokPerSec: 0, tokens: [], firstArgmax: -1, recMs: 0, gpuMs: 0, rbMs: 0, rng }
      const lastP = actBuf(Hd)
      const pf = writeAffBan(history)
      const headFirst = (copy: boolean): ReturnType<typeof readCands> => {
        const encP = device.createCommandEncoder()
        if (copy) encP.copyBufferToBuffer(pfx.fn, pfx.lastRow * Hd * 4, lastP, 0, Hd * 4)
        const pass = encP.beginComputePass()
        lmHead(pass, lastP, 1, lg)
        samplerChain(pass, pf.affLen, pf.banLen)
        pass.end()
        copyCands(encP)
        device.queue.submit([encP.finish()])
        return readCands() // mapAsync waits for the submitted work; no separate sync needed
      }
      let first = await headFirst(true)
      if (popLive() && !logitOk(first.cv[0])) {
        popOff('an out-of-range logit')
        first = await headFirst(false) // the head again, float (the prefill itself is float)
      }
      const firstTok = await chooseToken(first.ci, first.cv)
      flushTransients() // the last segment's scratch is dead now (the map wait proved the GPU is done with it)
      const prefillMs = performance.now() - t0

      const gen: number[] = []
      let stopped = stopSet?.has(firstTok) ?? false
      const stale = stopped && !!hybrid // the prompt's last token is in the recurrent state (see rebuildState)
      if (!stopped) {
        gen.push(firstTok) // a stop token is never emitted or recorded, even at position 0
        history.push(firstTok)
        recordLp(first.ci, first.cv, first.lse)
        onToken?.(firstTok)
        device.queue.writeBuffer(tokBuf, 0, new Uint32Array([firstTok]))
      }

      let recMs = 0, gpuMs = 0, rbMs = 0
      const t1 = performance.now()
      let total = 1
      poolInvalidate() // rebuild cached bind groups against this call's buffers
      // cache slot where the next fed token's K/V lands; a first token that is a stop token
      // leaves the prompt's last token as the history's last, already in its slot (see generatePldImpl)
      let slot = posBase + ids.length - (stopped ? 1 : 0)
      while (total < nTokens && !stopped) {
        if (signal?.aborted) break
        poolUse('decode')
        slot = evictFor(slot, 1) // sink mode: roll the window before this step needs the room
        const idxOut = total, pos = slot
        let t = performance.now()
        const { affLen, banLen } = writeAffBan(history)
        const enc = device.createCommandEncoder()
        let p2 = enc.beginComputePass()
        gatherOne(p2, tokBuf, idxOut - 1, embG)
        p2.end()
        const r = stack(enc, embG, 1, pos)
        const last = actBuf(Hd)
        enc.copyBufferToBuffer(r.fn, 0, last, 0, Hd * 4)
        p2 = enc.beginComputePass()
        lmHead(p2, last, 1, lg)
        samplerChain(p2, affLen, banLen)
        p2.end()
        copyCands(enc)
        device.queue.submit([enc.finish()])
        recMs += performance.now() - t
        t = performance.now()
        // ONE sync per token: mapAsync on the readback buffer already waits for the submitted
        // work its copy depends on, so a separate onSubmittedWorkDone is a second full CPU-GPU
        // round-trip for nothing. The map wait is dominated by GPU time, so it is attributed to
        // gpuMs; the post-map array slicing is microseconds (rbMs stays for API stability).
        const { ci, cv, lse } = await readCands()
        gpuMs += performance.now() - t
        if (popLive() && !logitOk(cv[0])) {
          // integer decode went out of range: redo this step on the float kernels. The recurrent
          // state goes back to what the step read; its K/V row is simply rewritten.
          popOff('an out-of-range logit')
          if (hybrid) hybrid.st.par = hybrid.st.prev
          continue
        }
        t = performance.now()
        const tk = await chooseToken(ci, cv)
        rbMs += performance.now() - t
        total += 1
        if (stopSet?.has(tk)) {
          // EOS: stop without emitting the stop token. This step fed the last emitted token to get
          // here; the next turn re-feeds it, so the hybrid's recurrent state goes back one step
          // (the set the step read is intact). K/V needs nothing: the re-feed rewrites the row.
          if (hybrid) hybrid.st.par = hybrid.st.prev
          stopped = true
          break
        }
        gen.push(tk)
        history.push(tk)
        recordLp(ci, cv, lse)
        onToken?.(tk)
        device.queue.writeBuffer(tokBuf, idxOut * 4, new Uint32Array([tk])) // feed the next step's embed gather
        slot += 1
      }
      cacheLen = slot // sink-mode bookkeeping (filled slots; the last emitted token is unfed)
      const decodeMs = performance.now() - t1
      const nd = Math.max(1, gen.length - 1)
      return { prefillMs, decodeMs, tokPerSec: nd / (decodeMs / 1000), tokens: gen, firstArgmax: firstTok, recMs: recMs / nd, gpuMs: gpuMs / nd, rbMs: rbMs / nd, rng, stale, ...(lpOut ? { lp: lpOut } : {}) }
    } finally {
      // Restore the shared flags even when a step throws, and release this call's GPU buffers.
      poolUse(null)
      flushTransients()
      rt.transients = null
      for (const b of [tokBuf, lg, candIds, candVals, lseBuf, sigBuf, affBuf, banBuf, rbBuf, embG, ...topk.bufs]) b.destroy()
    }
  }

  // Prompt-lookup speculative decoding, greedy AND sampled. Each step drafts the continuation
  // from an n-gram match in the sequence so far (draftNgram; no draft model), then verifies all
  // drafts in ONE batched forward through the prefill path: it writes K/V for every drafted
  // position and yields logits for every row, so the accepted prefix plus one model-chosen token
  // are emitted for the cost of a single pass. K/V written for rejected positions is overwritten
  // by later steps before anything ever attends to it (attention at position p reads only 0..p).
  // Exactness: row j is only consumed when drafts 0..j-1 were accepted, so its logits (and, when
  // sampling, its penalty/ban lists, computed assuming those drafts) describe the true sequence;
  // the sampler draws sequentially on the CPU, so the MT19937 stream advances exactly one draw
  // per EMITTED token, in order - the output equals non-speculative decoding for the same seed.
  // With no match the step degenerates to a normal single-token pass (S=1 keeps the fused path).
  async function generatePldImpl(ids: number[], posBase: number, nTokens: number, genOpts: GenerateOptions, history: number[], rngIn?: MT19937): Promise<RawGenResult> {
    await ensureKvCapacity(posBase + ids.length + nTokens)
    const sampled = genOpts.temperature != null && genOpts.temperature > 0
    const vocab = W.lm_head.N!
    const K = Math.max(1, Math.min(genOpts.topK ?? 20, vocab))
    const temperature = genOpts.temperature ?? 1
    const penalty = genOpts.repetitionPenalty ?? 1
    const presence = genOpts.presencePenalty ?? 0
    const lastN = Math.max(0, Math.floor(genOpts.penaltyLastN ?? 0))
    const topP = genOpts.topP ?? 1
    const minP = genOpts.minP ?? 0
    const ngramN = genOpts.noRepeatNgramSize ?? 0
    const pl = typeof genOpts.promptLookup === 'object' && genOpts.promptLookup !== null ? genOpts.promptLookup : {}
    // Whole numbers: a fractional maxDraft sized the verify buffers fractionally (every token came
    // back 0) and a fractional ngramSize drafted between tokens. Drafts never change the output.
    const ngramSize = Math.max(2, Math.floor(pl.ngramSize ?? 3))
    // Clamped to 31: lgAll binds (maxDraft + 1) rows of logits, and needBind reserves exactly 32
    // rows (32 * vocab * 4). An unclamped user value would exceed the negotiated binding limit and
    // fail as a DEFERRED validation error - silent garbage. >9 already falls back to slow kernels.
    const maxDraft = Math.max(1, Math.min(Math.floor(pl.maxDraft ?? 8), 31))
    const stopSet = genOpts.stopTokens ? new Set(genOpts.stopTokens) : null
    const onToken = genOpts.onToken
    const signal = genOpts.signal
    const rng = rngIn ?? new MT19937(genOpts.seed)
    // Greedy with processors (repetition_penalty / presence_penalty / no_repeat_ngram) also needs the
    // per-row sampler chain - the penalties see each row's history - but picks the penalized argmax.
    const useChain = sampled || penalty !== 1 || presence !== 0 || ngramN > 0

    const lg = device.createBuffer({ size: vocab * 4, usage: S_ | CS | CD }) // one row, target of the per-row copy
    const lgAll = device.createBuffer({ size: (maxDraft + 1) * vocab * 4, usage: S_ | CS }) // lm_head over all rows
    const idsOut = device.createBuffer({ size: (maxDraft + 1) * 4, usage: S_ | CS }) // greedy: argmax per row
    const maxOut = device.createBuffer({ size: (maxDraft + 1) * 4, usage: S_ | CS }) // greedy: each row's largest logit (integer decode's check)
    const candIds = device.createBuffer({ size: K * 4, usage: S_ | CS })
    const candVals = device.createBuffer({ size: K * 4, usage: S_ | CS })
    const topk = makeTopK(K, vocab)
    let affBuf = device.createBuffer({ size: (maxSeqLen + maxDraft + 1) * 4, usage: S_ | CD })
    let banBuf = device.createBuffer({ size: (maxSeqLen + maxDraft + 1) * 4, usage: S_ | CD })
    const grow = (b: GPUBuffer, bytes: number): GPUBuffer => {
      if (bytes <= b.size) return b
      b.destroy()
      return device.createBuffer({ size: 1 << (32 - Math.clz32(bytes - 1)), usage: S_ | CD })
    }
    const rbAll = device.createBuffer({ size: (maxDraft + 1) * K * 8, usage: GPUBufferUsage.MAP_READ | CD })
    // Step input token ids + their gathered embeddings, written per step (never re-created: the
    // pooled bind groups cache buffer identities, so a per-step upload would go stale the moment
    // it was destroyed). The embeddings are gathered ON the GPU (embed_gather_batch) from the
    // uploaded ids - only S u32s cross the bus per step, and no CPU embedding tables exist.
    const pldIds = device.createBuffer({ size: (maxDraft + 1) * 4, usage: S_ | CD })
    const embIn = device.createBuffer({ size: (maxDraft + 1) * Hd * 4, usage: S_ | CD })

    const writeAffBan = (h: number[]): { affLen: number; banLen: number } => {
      const aff = penalty !== 1 || presence !== 0 ? affectedIds(h, lastN) : new Uint32Array(0)
      if (aff.length) device.queue.writeBuffer((affBuf = grow(affBuf, aff.byteLength)), 0, aff)
      const ban = ngramN > 0 ? ngramBans(h, ngramN) : []
      if (ban.length) device.queue.writeBuffer((banBuf = grow(banBuf, ban.length * 4)), 0, Uint32Array.from(ban))
      return { affLen: aff.length, banLen: ban.length }
    }
    const samplerChain = (pass: GPUComputePassEncoder, affLen: number, banLen: number): void => {
      setup(pass, 'sampler_penalty', [['u', affLen], ['u', banLen], ['f', penalty], ['u', 0xff800000], ['f', presence]], [affBuf, banBuf], [lg])
      pass.dispatchWorkgroups(1)
      topk.run(pass, lg, candIds, candVals)
    }
    // draw the row-j candidates from a mapped copy of rbAll (candidates are descending, so
    // index 0 is the penalized argmax for a greedy-with-processors turn - no RNG draw)
    const rowDraw = (m: ArrayBuffer, j: number): number =>
      sampled
        ? sampleFromCandidates(new Uint32Array(m, j * K * 8, K), new Float32Array(m, j * K * 8 + K * 4, K), temperature, rng, topP, minP)
        : new Uint32Array(m, j * K * 8, 1)[0]
    // Integer decode's run-time guard (logitOk), as in the other decode loops: row j's largest
    // logit, penalized (the candidates) or raw (the greedy argmax). Checked only for the rows
    // reached, before their draw, so a failed row costs no RNG draw.
    const rowMax = (m: ArrayBuffer, j: number): number => new Float32Array(m, j * K * 8 + K * 4, 1)[0]
    // the greedy rows' tokens and largest logits, in one readback
    const readIdsMax = async (n: number): Promise<{ toks: Uint32Array; max: Float32Array }> => {
      const rb = device.createBuffer({ size: n * 8, usage: GPUBufferUsage.MAP_READ | CD })
      try {
        const enc = device.createCommandEncoder()
        enc.copyBufferToBuffer(idsOut, 0, rb, 0, n * 4)
        enc.copyBufferToBuffer(maxOut, 0, rb, n * 4, n * 4)
        device.queue.submit([enc.finish()])
        await rb.mapAsync(GPUMapMode.READ)
        const m = rb.getMappedRange().slice(0)
        rb.unmap()
        return { toks: new Uint32Array(m, 0, n), max: new Float32Array(m, n * 4, n) }
      } finally {
        rb.destroy()
      }
    }

    rt.transients = []
    try {
      const t0 = performance.now()
      // prefill (segmented) -> last hidden -> lm_head -> argmax (greedy) or sampler chain (sampled)
      const pfx = await runPrefill(ids, posBase, signal)
      if (!pfx) return { prefillMs: performance.now() - t0, decodeMs: 0, tokPerSec: 0, tokens: [], firstArgmax: -1, recMs: 0, gpuMs: 0, rbMs: 0, spec: { steps: 0, drafted: 0, accepted: 0 }, rng }
      const lastP = actBuf(Hd)
      const pf = useChain ? writeAffBan(history) : null
      // the first token from the prompt's last row; null when integer decode's check fails
      const headFirst = async (copy: boolean): Promise<number | null> => {
        const encP = device.createCommandEncoder()
        if (copy) encP.copyBufferToBuffer(pfx.fn, pfx.lastRow * Hd * 4, lastP, 0, Hd * 4)
        const pass = encP.beginComputePass()
        lmHead(pass, lastP, 1, lg)
        if (pf) samplerChain(pass, pf.affLen, pf.banLen)
        else argmaxTo(pass, lg, idsOut, 0, maxOut)
        pass.end()
        if (pf) {
          encP.copyBufferToBuffer(candIds, 0, rbAll, 0, K * 4)
          encP.copyBufferToBuffer(candVals, 0, rbAll, K * 4, K * 4)
        }
        device.queue.submit([encP.finish()])
        await device.queue.onSubmittedWorkDone()
        if (pf) {
          await rbAll.mapAsync(GPUMapMode.READ)
          const m = rbAll.getMappedRange().slice(0)
          rbAll.unmap()
          return popLive() && !logitOk(rowMax(m, 0)) ? null : rowDraw(m, 0)
        }
        const { toks, max } = await readIdsMax(1)
        return popLive() && !logitOk(max[0]) ? null : toks[0]
      }
      let first = await headFirst(true)
      if (first === null) {
        popOff('an out-of-range logit')
        first = await headFirst(false) // the head again, float
      }
      const firstTok = first!
      flushTransients()
      const prefillMs = performance.now() - t0

      const gen: number[] = []
      let stopped = stopSet?.has(firstTok) ?? false
      if (!stopped) {
        gen.push(firstTok)
        history.push(firstTok)
        onToken?.(firstTok)
      }
      poolInvalidate() // rebuild cached bind groups against THIS call's persistent buffers
      let total = 1
      let tLast = firstTok
      // where tLast's K/V lands on the next step: past the prompt, or - when the first token
      // was a stop token and the prompt's last token is the history's last - that token's own
      // slot, which the next reuse turn re-feeds (up to 0.30.0 one past it: under overflow
      // 'sinks' that turn fed the token a second time, at a new slot)
      let pos = posBase + ids.length - (stopped ? 1 : 0)
      let pass: GPUComputePassEncoder
      let specSteps = 0,
        drafted = 0,
        accepted = 0
      let recMs = 0,
        gpuMs = 0,
        rbMs = 0
      const t1 = performance.now()
      // Under a submission time budget (WebKit) the number of verify rows is sized by time like a
      // prefill segment: start small, then as many rows as the measured time per row allows.
      // Draft length never changes the output (rows are drawn only as they are reached).
      const budgetMs = submitBudgetMs()
      let draftCap = budgetMs > 0 ? Math.min(maxDraft, SEG_PROBE - 1) : maxDraft
      while (total < nTokens && !stopped) {
        if (signal?.aborted) break
        pos = evictFor(pos, maxDraft + 1) // sink mode: roll before a full drafting step needs the room
        const kMax = Math.min(draftCap, nTokens - total - 1, maxSeqLen - 1 - pos)
        const drafts = kMax > 0 ? draftNgram(history, ngramSize, kMax) : []
        const S = drafts.length + 1
        await ensureKvCapacity(pos + S)
        let t = performance.now()
        // Pools: 'pld1' = the fused single-token sequence, 'pldm' = the verify sequence (identical
        // dispatch order for every S in 2..9; buffers rounded to 9 rows so sizes are S-invariant).
        // S > 9 (a raised maxDraft) falls back to unpooled scalar kernels - correct, just slower.
        if (S === 1) poolUse('pld1')
        else if (useSG && S <= 9) poolUse('pldm', S, 9)
        else poolUse(null)
        device.queue.writeBuffer(pldIds, 0, new Uint32Array([tLast, ...drafts]))
        // shared forward: [tLast, ...drafts] at pos -> K/V for pos..pos+S-1 + logits for every row.
        // Routed through the small-batch kernels (weights read once for all S rows); S=1 keeps
        // the fused decode path via the S===1 branches.
        rt.SMALLM = useSG && S >= 2 && S <= 9 ? S : 0
        const enc = device.createCommandEncoder()
        const gp = enc.beginComputePass()
        gatherBatch(gp, pldIds, S, embIn)
        gp.end()
        const r = stack(enc, embIn, S, pos)
        pass = enc.beginComputePass()
        lmHead(pass, r.fn, S, lgAll)
        pass.end()
        rt.SMALLM = 0
        if (!useChain) {
          for (let j = 0; j < S; j++) {
            enc.copyBufferToBuffer(lgAll, j * vocab * 4, lg, 0, vocab * 4)
            const p = enc.beginComputePass()
            argmaxTo(p, lg, idsOut, j, maxOut)
            p.end()
          }
          device.queue.submit([enc.finish()])
        } else {
          device.queue.submit([enc.finish()])
          // per row: upload that row's penalty state (queue order puts it before the row's
          // dispatches), copy the row into lg, run the chain, stash the K candidates in rbAll
          for (let j = 0; j < S; j++) {
            const rowHist = j === 0 ? history : [...history, ...drafts.slice(0, j)]
            const { affLen, banLen } = writeAffBan(rowHist)
            const e2 = device.createCommandEncoder()
            e2.copyBufferToBuffer(lgAll, j * vocab * 4, lg, 0, vocab * 4)
            const p = e2.beginComputePass()
            samplerChain(p, affLen, banLen)
            p.end()
            e2.copyBufferToBuffer(candIds, 0, rbAll, j * K * 8, K * 4)
            e2.copyBufferToBuffer(candVals, 0, rbAll, j * K * 8 + K * 4, K * 4)
            device.queue.submit([e2.finish()])
          }
        }
        recMs += performance.now() - t
        t = performance.now()
        await device.queue.onSubmittedWorkDone()
        const dtGpu = performance.now() - t
        gpuMs += dtGpu
        if (budgetMs > 0) draftCap = Math.max(0, Math.min(maxDraft, Math.floor(budgetMs / Math.max(1e-3, dtGpu / S)) - 1))
        t = performance.now()
        // acceptance: emit row draws in order while they agree with the drafts; the first
        // disagreement is itself a valid emission (it came from the true distribution)
        const emitted: number[] = []
        let bad = false // integer decode went out of range at a reached row: nothing from it on is kept
        if (!useChain) {
          const { toks: outs, max } = await readIdsMax(S)
          for (let j = 0; j < S; j++) {
            if (popLive() && !logitOk(max[j])) { bad = true; break }
            const tk = outs[j]
            if (stopSet?.has(tk)) { stopped = true; break }
            emitted.push(tk)
            if (j < drafts.length && tk !== drafts[j]) break
          }
        } else {
          await rbAll.mapAsync(GPUMapMode.READ)
          const m = rbAll.getMappedRange().slice(0)
          rbAll.unmap()
          for (let j = 0; j < S; j++) {
            if (popLive() && !logitOk(rowMax(m, j))) { bad = true; break }
            const tk = rowDraw(m, j) // draws only for rows actually reached: one per emitted token
            if (stopSet?.has(tk)) { stopped = true; break }
            emitted.push(tk)
            if (j < drafts.length && tk !== drafts[j]) break
          }
        }
        rbMs += performance.now() - t
        specSteps++
        drafted += drafts.length
        accepted += Math.max(0, emitted.length - 1)
        for (const tk of emitted) {
          gen.push(tk)
          history.push(tk)
          onToken?.(tk)
        }
        total += emitted.length
        flushTransients()
        // The rows before a failed one are kept; the step goes on from there on the float
        // kernels (a dense model: the K/V rows past the cut are rewritten by the next step).
        if (bad) popOff('an out-of-range logit')
        else if (emitted.length === 0) break // stop token at row 0
        if (emitted.length === 0) continue
        pos += emitted.length
        tLast = emitted[emitted.length - 1]
      }
      cacheLen = pos // sink-mode bookkeeping: the last history token's (re-feed) slot
      const decodeMs = performance.now() - t1
      const nd = Math.max(1, gen.length - 1)
      return {
        prefillMs,
        decodeMs,
        tokPerSec: nd / (decodeMs / 1000),
        tokens: gen,
        firstArgmax: firstTok,
        recMs: recMs / nd,
        gpuMs: gpuMs / nd,
        rbMs: rbMs / nd,
        spec: { steps: specSteps, drafted, accepted },
        rng,
      }
    } finally {
      rt.SMALLM = 0 // encode-time flag; a throw mid-encode must not leak it into other paths
      poolUse(null)
      flushTransients()
      rt.transients = null
      for (const b of [lg, lgAll, idsOut, maxOut, candIds, candVals, affBuf, banBuf, rbAll, embIn, pldIds, ...topk.bufs]) b.destroy()
    }
  }

  // Debug hook for the integer-decode quality check: one teacher-forced decode step. Feeds `tok`
  // at position `pos` (0 restarts from an empty cache; positions must then follow in order)
  // through the decode kernels and returns the logits. `pop: false` runs the float kernels on an
  // engine that has the integer ones. `sim: true` (1-bit models, a study mode) rounds every
  // decode matmul input to int8 per 32 values in float instead. `snr: true` also runs, beside
  // every integer matmul, the float kernel on the same unquantized input, and returns each
  // pair's signal-to-noise ratio in dB.
  async function debugPrefill(ids: number[]): Promise<Float32Array> {
    fullHistory = []
    cacheLen = 0
    cutRows(0)
    await ensureKvCapacity(ids.length)
    rt.transients = []
    rt.FLOAT = !pop?.rows
    try {
      const enc = device.createCommandEncoder()
      const r = stack(enc, embedBatch(enc, ids), ids.length, 0)
      const lg = device.createBuffer({ size: ids.length * W.lm_head.N! * 4, usage: S_ | CS })
      rt.transients?.push(lg)
      const pass = enc.beginComputePass()
      lmHead(pass, r.fn, ids.length, lg)
      pass.end()
      device.queue.submit([enc.finish()])
      return await readback(lg, ids.length * W.lm_head.N!)
    } finally {
      rt.FLOAT = false
      flushTransients()
      rt.transients = null
    }
  }
  async function debugStep(tok: number, pos: number, o: { pop?: boolean; snr?: boolean; sim?: boolean } = {}): Promise<{ logits: Float32Array; snr: Array<[string, number]> }> {
    if (pos === 0) {
      fullHistory = []
      cacheLen = 0
    }
    cutRows(pos)
    await ensureKvCapacity(pos + 1)
    rt.transients = []
    rt.FLOAT = o.pop === false
    rt.Q8SIM = o.sim ?? false
    if (o.snr) rt.SNR = []
    try {
      const enc = device.createCommandEncoder()
      const r = stack(enc, embedBatch(enc, [tok]), 1, pos)
      const lg = device.createBuffer({ size: W.lm_head.N! * 4, usage: S_ | CS })
      rt.transients?.push(lg)
      const pass = enc.beginComputePass()
      let fnq = r.fn
      if (rt.Q8SIM) {
        // the study mode's rounding of the head's input (a 1-bit head reads the final norm directly)
        fnq = actBuf(Hd)
        run(pass, 'quant32', [['u', Hd], ['u', 0], ['u', 0], ['u', 0]], [r.fn], fnq, Math.ceil(Hd / 32))
      }
      lmHead(pass, fnq, 1, lg)
      pass.end()
      device.queue.submit([enc.finish()])
      const snr: Array<[string, number]> = []
      for (const [name, a, b, n] of rt.SNR ?? []) {
        const x = await readback(a, n),
          y = await readback(b, n)
        let sig = 0,
          err = 0
        for (let i = 0; i < n; i++) {
          sig += y[i] * y[i]
          err += (x[i] - y[i]) * (x[i] - y[i])
        }
        snr.push([name, 10 * Math.log10(sig / Math.max(err, 1e-30))])
      }
      return { logits: await readback(lg, W.lm_head.N!), snr }
    } finally {
      rt.FLOAT = false
      rt.Q8SIM = false
      rt.SNR = null
      flushTransients()
      rt.transients = null
    }
  }

  // Debug hook for the browser harness: run a prefill for `ids` (history = ids), then return the GPU
  // lm_head logits (base, pre-penalty), the GPU penalized logits, and the GPU top-K. The page penalizes
  // `base` on the CPU and diffs vs `penalized` (exact, same input), and compares its top-K vs candIds,
  // validating sampler_penalty.wgsl and the top-K kernels in isolation against the headless-checked math.
  async function debugSampler(ids: number[], genOpts: GenerateOptions): Promise<{ base: Float32Array; penalized: Float32Array; candIds: Uint32Array; candVals: Float32Array }> {
    fullHistory = [] // clobbers K/V from position 0, like forward()
    cacheLen = 0
    cutRows(0)
    rt.transients = []
    try {
      const vocab = W.lm_head.N!
      const K = Math.max(1, Math.min(genOpts.topK ?? 20, vocab))
      const penalty = genOpts.repetitionPenalty ?? 1
      const presence = genOpts.presencePenalty ?? 0
      const lastN = Math.max(0, Math.floor(genOpts.penaltyLastN ?? 0))
      const ngramN = genOpts.noRepeatNgramSize ?? 0
      const lg = device.createBuffer({ size: vocab * 4, usage: S_ | CS })
      const candIds = device.createBuffer({ size: K * 4, usage: S_ | CS })
      const candVals = device.createBuffer({ size: K * 4, usage: S_ | CS })
      const topk = makeTopK(K, vocab)
      rt.transients?.push(lg, candIds, candVals, ...topk.bufs)
      const aff = penalty !== 1 || presence !== 0 ? affectedIds(ids, lastN) : new Uint32Array(0)
      const ban = ngramN > 0 ? ngramBans(ids, ngramN) : []
      const affBuf = upload(aff.length ? aff : new Uint32Array(1), S_ | CD)
      const banBuf = upload(ban.length ? Uint32Array.from(ban) : new Uint32Array(1), S_ | CD)
      // pass 1: prefill -> lm_head -> base logits
      const enc1 = device.createCommandEncoder()
      const { fn } = stack(enc1, embedBatch(enc1, ids), ids.length, 0)
      const lastP = device.createBuffer({ size: Hd * 4, usage: S_ | CS | CD })
      rt.transients?.push(lastP)
      enc1.copyBufferToBuffer(fn, (ids.length - 1) * Hd * 4, lastP, 0, Hd * 4)
      let pass = enc1.beginComputePass()
      lmHead(pass, lastP, 1, lg)
      pass.end()
      device.queue.submit([enc1.finish()])
      await device.queue.onSubmittedWorkDone()
      const base = await readback(lg, vocab)
      // pass 2: penalty (in place on lg) + top-K
      const enc2 = device.createCommandEncoder()
      pass = enc2.beginComputePass()
      setup(pass, 'sampler_penalty', [['u', aff.length], ['u', ban.length], ['f', penalty], ['u', 0xff800000], ['f', presence]], [affBuf, banBuf], [lg])
      pass.dispatchWorkgroups(1)
      topk.run(pass, lg, candIds, candVals)
      pass.end()
      device.queue.submit([enc2.finish()])
      await device.queue.onSubmittedWorkDone()
      return { base, penalized: await readback(lg, vocab), candIds: await readbackU32(candIds, K), candVals: await readback(candVals, K) }
    } finally {
      flushTransients()
      rt.transients = null
    }
  }

  const capabilities: EngineCapabilities = {
    useSubgroups: useSG,
    subgroupSize: sgMax,
    kvCache: kv16 ? 'f16' : kv8 ? 'q8' : 'f32',
    get activation(): 'f32' | 'f16' | 'int8' {
      return actF16 ? 'f16' : popLive() ? 'int8' : 'f32'
    },
    nativeF16Scales: scaleF16,
    overflow: roll ? 'sinks' : 'error',
    maxSeqLen,
    adapter: { vendor: probe.vendor, architecture: probe.architecture, device: probe.device, description: probe.description },
    limits: {
      // the DEVICE limits (what dispatches are actually validated against), not the adapter's maximums
      maxStorageBufferBindingSize: Number(device.limits.maxStorageBufferBindingSize),
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
    },
    timestampQuery: hasTS,
    ...(manifest.sampling ? { sampling: { ...manifest.sampling } } : {}),
  }

  // Public generate: routes to sampled decode when a sampling temperature is set, else greedy.
  // Both honor stopTokens / onToken / signal. With reuseCache, `promptTokenIds` is the DELTA to append
  // to the cached conversation (the prior turn's last token is re-fed so its K/V lands); otherwise the
  // cache resets and `promptTokenIds` is the full prompt. The KV cache lives across calls in Kc/Vc.
  async function generate(promptTokenIds: number[], genOpts: GenerateOptions = {}): Promise<GenerateResult> {
    const sampled = genOpts.temperature != null && genOpts.temperature > 0
    // transformers.js applies repetition_penalty / no_repeat_ngram under greedy search too, so a
    // greedy turn that requests them routes through the sampler-chain path (which picks the
    // penalized argmax instead of drawing); the plain GPU-resident greedy loop can't see history.
    const hasProcessors = (genOpts.repetitionPenalty ?? 1) !== 1 || (genOpts.noRepeatNgramSize ?? 0) > 0 || (genOpts.presencePenalty ?? 0) !== 0 || (genOpts.dryMultiplier ?? 0) > 0
    // (presencePenalty was missing from this list until 0.18: a GREEDY call with only presence set
    // silently ignored it - the plain GPU greedy loop never runs the penalty chain.)
    if (((genOpts.dryMultiplier ?? 0) > 0 || (genOpts.topNSigma ?? 0) > 0) && genOpts.promptLookup && genOpts.promptLookup !== 'auto')
      throw no('bitgpu: dryMultiplier/topNSigma are not supported with promptLookup (they need per-position statistics; auto simply disables lookup)')
    // Speculation is unsound on the hybrid backbone: draft verification runs the whole batch
    // through the DeltaNet recurrence, and a rejected draft's contribution to the cumulative
    // recurrent/conv state cannot be rewound (unlike K/V rows, which later steps overwrite).
    // Every token after the first rejection would decode from state polluted by tokens that were
    // never emitted. 'auto' quietly skips speculation; an explicit request fails loudly.
    if (A.hybrid && genOpts.promptLookup && genOpts.promptLookup !== 'auto')
      throw no('bitgpu: promptLookup is not supported on' + HYB + " (rejected drafts would corrupt the linear-attention recurrent state); use promptLookup: 'auto' or omit it")
    const reuse = (genOpts.reuseCache ?? false) && fullHistory.length > 0
    if (reuse && staleFor === fullHistory) await rebuildState()
    if (genOpts.signal?.aborted) {
      // aborted before any work: don't touch fullHistory (the cache still matches it)
      return { tokens: [], prefillMs: 0, decodeMs: 0, tokensPerSecond: 0, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 }, reusedTokens: 0 }
    }

    // Validate BEFORE mutating fullHistory: a throw must leave the reuse state exactly as it was,
    // or a caller that catches and retries decodes against K/V that was never written.
    checkIds(promptTokenIds, A.vocab, 'generate')
    checkGenerateOptions(genOpts, roll, sampled || hasProcessors || !!genOpts.candidateFilter || (genOpts.logprobs ?? 0) > 0)
    // what the caller's callbacks throw is theirs, not a device loss (see notLost)
    if (genOpts.onToken || genOpts.candidateFilter) genOpts = { ...genOpts, onToken: own(genOpts.onToken), candidateFilter: own(genOpts.candidateFilter) }
    // Sink mode: the cache slot no longer tracks fullHistory once the window has rolled, so
    // posBase comes from cacheLen; if the incoming turn does not fit, evict FIRST (the prompt
    // itself must still fit the window - prompt-side trimming stays the caller's job).
    let posBase = reuse ? (roll ? cacheLen : fullHistory.length - 1) : 0 // reuse: the prior last token (uncached) is re-fed, then the delta
    let prefillTokens = reuse ? [fullHistory[fullHistory.length - 1], ...promptTokenIds] : promptTokenIds
    // The conversation this turn extends (resetCache waits in the queue behind a running call,
    // so it cannot swap fullHistory under the turn).
    const hist = reuse ? fullHistory : [...promptTokenIds]
    if (prefillTokens.length === 0) throw noTok('generate')
    // this call's embedding blocks, at their cache rows (a reuse turn's delta starts at history.length)
    const added = toSpans(genOpts.embeds, promptTokenIds.length, reuse ? fullHistory.length : 0, 'generate')
    const spans = reuse ? [...(spansOf.get(hist) ?? NO_SPANS), ...added] : added
    // reusePrefix: start from the longest prefix the exact rows hold (a whole prompt that needs no
    // eviction to fit the window), on the hybrid models from the latest checkpoint within it
    let keep = 0
    let ck: Ck | null = null
    if (!reuse && genOpts.reusePrefix === true && !(roll && promptTokenIds.length + 1 > maxSeqLen)) {
      keep = sharedRows(promptTokenIds, added, promptTokenIds.length - 1)
      if (hybrid) {
        for (const c of cks) if (c.pos <= keep && (!ck || c.pos > ck.pos) && c.tokens.every((t, i) => t === promptTokenIds[i])) ck = c
        keep = ck ? ck.pos : 0
      }
      if (keep > 0) {
        posBase = keep
        prefillTokens = promptTokenIds.slice(keep)
      }
    }
    if (roll && posBase + prefillTokens.length + 1 > maxSeqLen) {
      if (SINKS + prefillTokens.length + 1 > maxSeqLen)
        throw no(`generate: prompt length ${prefillTokens.length} exceeds the rolling window (maxSeqLen ${maxSeqLen} minus ${SINKS} sinks); trim the prompt`)
      await ensureKvCapacity(Math.min(maxSeqLen, posBase + prefillTokens.length)) // eviction copies within allocated rows
      posBase = evict(posBase, posBase + prefillTokens.length + 1 - maxSeqLen)
      cacheLen = posBase
    }
    const room = maxSeqLen - posBase - prefillTokens.length // decode positions left in the KV window
    if (room < 1) throw no(`generate: prompt length ${posBase + prefillTokens.length} exceeds maxSeqLen ${maxSeqLen}; trim history or raise maxSeqLen`)
    // In sink mode the window rolls mid-turn, so maxTokens is honored as-is (no window clamp).
    const maxReq = roll ? (genOpts.maxTokens ?? 256) : Math.min(genOpts.maxTokens ?? 256, room) // clamp instead of throwing: fill the window, stop there
    // A fractional count of 1 or more is rounded up: promptLookup's loop and the CPU sampler
    // always emitted that many, the other paths threw on the fractional buffer sizes.
    const maxTokens = maxReq >= 1 ? Math.ceil(maxReq) : maxReq
    // whether this call writes on top of exact rows (then what it prefills is exact too)
    const exactStart = keep > 0 || posBase === 0 || (posBase <= rows.length && sharedRows(hist, spans, posBase) >= posBase)
    if (reuse) hist.push(...promptTokenIds) // the delta is now part of the conversation (last token already present)
    else {
      fullHistory = hist
      staleFor = null
    }
    if (spans.length) spansOf.set(hist, spans)
    live = spans
    if (roll && keep > 0) cacheLen = keep
    if (ck) ckLoad(ck)
    cutRows(posBase) // what this call writes is no longer what the rows held
    const marks = [evictions, popEpoch]
    if (hybrid && exactStart && ckMax >= 2) ckAfter = { tokens: hist, prefix: false }
    // after the call: the rows it wrote exactly (an aborted prefill: its completed segments;
    // decode-written rows where they equal a prefill's), unless the window rolled or integer
    // decode was turned off during it
    const settle = (prefillEnd: number, decoded: boolean): void => {
      if (!exactStart || evictions !== marks[0] || popEpoch !== marks[1]) return
      const end = fullHistory !== hist ? prefillDone : decoded && decodeExact() ? Math.max(prefillEnd, hist.length - 1) : prefillEnd
      setRows(hist, spans, Math.min(end, hist.length))
    }
    const reusedTokens = reuse ? posBase : keep
    // From here on the conversation state is mutated: any THROW below (scratch/KV OOM mid-
    // prefill, a GPU validation failure) may leave hist ahead of the K/V actually written.
    // Invalidate the cache so a caller that catches cannot silently reuse poisoned state
    // (the abort path already does this inside runPrefill). Conservative by design: an
    // options-validation throw from an impl also clears - safe, merely un-cached.
    try {

      if (maxTokens < 1) {
        // maxTokens: 0 - behave like prefill(): write K/V for the prompt (so a later reuseCache
        // turn continues correctly), record the history above, emit nothing. Previously this
        // emitted one token anyway.
        await ensureKvCapacity(posBase + prefillTokens.length)
        rt.transients = []
        try {
          const t0 = performance.now()
          // Feed all but the LAST token: the next reuse turn re-feeds it (writing its K/V then).
          // Feeding it here too would double-apply it to the hybrid backbone's cumulative DeltaNet
          // recurrence (harmless-idempotent for dense K/V, silently divergent for the hybrid).
          if (prefillTokens.length > 1) {
            await runPrefill(prefillTokens.slice(0, -1), posBase, genOpts.signal)
            await device.queue.onSubmittedWorkDone()
          }
          cacheLen = posBase + prefillTokens.length - 1 // positions fed/written (last token re-feeds)
          settle(posBase + prefillTokens.length - 1, false)
          return { tokens: [], prefillMs: performance.now() - t0, decodeMs: 0, tokensPerSecond: 0, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 }, reusedTokens }
        } finally {
          ckAfter = null
          flushTransients()
          rt.transients = null
        }
      }

      // A candidateFilter needs the per-step sampler-chain path (candidates on the CPU every
      // token) and cannot speculate (draft verification has no per-row filter state) - so it
      // forces that path and disables promptLookup, as documented on the option. logprobs need
      // the same per-step candidate readback, so they route identically.
      const hasFilter = !!genOpts.candidateFilter || (genOpts.logprobs ?? 0) > 0
      // Prompt lookup verifies its drafts in one batched forward. With integer prefill that
      // batch runs the decode steps' arithmetic (matmul_pop_rows), so lookup works as it does
      // in float. Without it (WebKit, or a failed prefill check) the batch would be float: its
      // tokens would come from two different arithmetics (and a float batch is slower than the
      // integer steps it replaces), so lookup stays off there while integer decode is live.
      const pld = popLive() && !pop!.rows ? false : genOpts.promptLookup
      let r: RawGenResult
      if (!hasFilter && !A.hybrid && (genOpts.dryMultiplier ?? 0) === 0 && (genOpts.topNSigma ?? 0) === 0 && pld === 'auto' && maxTokens > PLD_PROBATION) {
        // Probation: speculate for the first PLD_PROBATION tokens, then keep PLD only if the
        // measured tokens-per-verify-step clears the plain-decode break-even for this mode;
        // otherwise the rest of the turn runs the plain path. Output is IDENTICAL either way:
        // the continuation re-feeds the last emitted token at its position (the composition the
        // reuse gates prove bit-exact), and a sampled continuation takes over the probation's
        // RNG mid-stream, so the draw sequence is exactly a single run's.
        const r1 = await generatePldImpl(prefillTokens, posBase, PLD_PROBATION, genOpts, hist)
        const E = r1.tokens.length
        if (E < PLD_PROBATION) {
          r = r1 // stopped or aborted inside the window: nothing left to decide
        } else {
          const keep = pldWorthIt(E, r1.spec?.steps ?? 0, sampled || hasProcessors)
          const ids2 = [r1.tokens[E - 1]] // re-feed the last emitted token (its K/V is unwritten)
          // its slot: where the probation left it (a rolling window may have evicted during the
          // probation, moving every slot down; up to 0.30.0 the slot was computed as if not)
          const pos2 = roll ? cacheLen : posBase + prefillTokens.length + E - 1
          const n2 = maxTokens - E
          let r2: RawGenResult
          if (keep) {
            r2 = await generatePldImpl(ids2, pos2, n2, genOpts, hist, r1.rng)
          } else if (sampled || hasProcessors) {
            r2 = await generateSampledImpl(ids2, pos2, n2, genOpts, hist, r1.rng)
          } else {
            r2 = await generateImpl(ids2, pos2, n2, null, SYNC_N, { stopTokens: genOpts.stopTokens, onToken: genOpts.onToken, signal: genOpts.signal })
            hist.push(...r2.tokens) // plain greedy does not touch history; the PLD/sampled impls push their own
          }
          const total = E + r2.tokens.length
          const decodeMs = r1.decodeMs + r2.prefillMs + r2.decodeMs // the 1-token re-feed is decode work
          const w1 = Math.max(1, E - 1)
          const w2 = Math.max(0, r2.tokens.length)
          r = {
            prefillMs: r1.prefillMs,
            decodeMs,
            tokPerSec: Math.max(1, total - 1) / (decodeMs / 1000),
            tokens: [...r1.tokens, ...r2.tokens],
            firstArgmax: r1.firstArgmax,
            recMs: (r1.recMs * w1 + r2.recMs * w2) / (w1 + w2),
            gpuMs: (r1.gpuMs * w1 + r2.gpuMs * w2) / (w1 + w2),
            rbMs: (r1.rbMs * w1 + r2.rbMs * w2) / (w1 + w2),
            spec: {
              steps: (r1.spec?.steps ?? 0) + (r2.spec?.steps ?? 0),
              drafted: (r1.spec?.drafted ?? 0) + (r2.spec?.drafted ?? 0),
              accepted: (r1.spec?.accepted ?? 0) + (r2.spec?.accepted ?? 0),
              bailed: !keep,
            },
          }
        }
      } else if (!hasFilter && !A.hybrid && (genOpts.dryMultiplier ?? 0) === 0 && (genOpts.topNSigma ?? 0) === 0 && pld) {
        r = await generatePldImpl(prefillTokens, posBase, maxTokens, genOpts, hist) // pushes generated tokens onto hist
      } else if ((sampled || hasProcessors) && !hasFilter && gpuSampleOk(genOpts)) {
        // the draw on the GPU: the pipelined loop, with the pick sampled instead of argmax
        const sample: GpuSample = {
          K: Math.max(1, Math.min(genOpts.topK ?? 20, A.vocab)),
          temperature: sampled ? genOpts.temperature! : 1,
          topP: genOpts.topP ?? 1,
          minP: genOpts.minP ?? 0,
          greedy: !sampled,
          penalty: genOpts.repetitionPenalty ?? 1,
          presence: genOpts.presencePenalty ?? 0,
          seed: genOpts.seed,
          history: [...hist],
        }
        r = await generateImpl(prefillTokens, posBase, maxTokens, null, SYNC_N, { stopTokens: genOpts.stopTokens, onToken: genOpts.onToken, signal: genOpts.signal, sample })
        hist.push(...r.tokens)
      } else if (sampled || hasProcessors || hasFilter) {
        r = await generateSampledImpl(prefillTokens, posBase, maxTokens, genOpts, hist) // pushes generated tokens onto hist
      } else {
        // Capture the history array like the sampled/PLD paths do: a resetCache() racing this turn
        // installs a fresh array, and these tokens must land on the OLD one (then next turn falls
        // back to a clean full prefill) instead of populating the reset history against stale K/V.
        r = await generateImpl(prefillTokens, posBase, maxTokens, null, SYNC_N, { stopTokens: genOpts.stopTokens, onToken: genOpts.onToken, signal: genOpts.signal })
        hist.push(...r.tokens) // greedy doesn't touch history; record the generated tokens for the next turn
      }
      if (r.stale) staleFor = hist
      settle(posBase + prefillTokens.length, true)
      return {
        tokens: r.tokens,
        prefillMs: r.prefillMs,
        decodeMs: r.decodeMs,
        tokensPerSecond: r.tokPerSec,
        timing: { recordMs: r.recMs, gpuMs: r.gpuMs, readbackMs: r.rbMs },
        ...(r.spec ? { speculation: r.spec } : {}),
        ...(r.lp ? { logprobs: r.lp } : {}),
        reusedTokens,
      }
    } catch (e) {
      fullHistory = []
      cacheLen = 0
      throw e
    } finally {
      ckAfter = null
      live = NO_SPANS
    }
  }

  // Prefill a prompt PREFIX into the KV cache without decoding, then stop. A later
  // generate(delta, {reuseCache:true}) continues from it, so a static system prompt can be warmed at
  // load and the user's first turn becomes a cheap cache-append instead of a full prefill. Like a
  // non-reuse generate's prefill it resets the cache (this prefix becomes the whole history). It
  // feeds ids[0 .. len-1): the reuse path re-feeds the LAST history token, which writes position
  // len-1's K/V then - feeding it here too would be merely redundant for dense K/V (idempotent
  // overwrite) but WRONG for the hybrid backbone, whose cumulative DeltaNet recurrence would
  // apply that token twice (once here, once on the re-feed) and silently diverge from a cold
  // full prefill for the rest of the conversation.
  async function prefill(ids: number[], o?: { embeds?: PromptEmbeds[] }): Promise<{ prefillMs: number }> {
    checkIds(ids, A.vocab, 'prefill')
    if (ids.length === 0) throw noTok('prefill')
    if (ids.length > maxSeqLen) throw tooLong('prefill', ids.length)
    const spans = toSpans(o?.embeds, ids.length, 0, 'prefill')
    // Invalidate BEFORE touching the cache: a mid-prefill throw (e.g. scratch OOM) must not leave
    // the old history pointing at partially overwritten K/V rows. Same guard as forward().
    fullHistory = []
    cacheLen = 0
    staleFor = null
    // what the exact rows already hold of the prefix is not prefilled again (on the hybrid
    // models: from the latest checkpoint within it), exactly as reusePrefix does
    let keep = roll ? 0 : sharedRows(ids, spans, ids.length - 1)
    let ck: Ck | null = null
    if (hybrid) {
      for (const c of cks) if (c.pos <= keep && (!ck || c.pos > ck.pos) && c.tokens.every((t, i) => t === ids[i])) ck = c
      keep = ck ? ck.pos : 0
    }
    await ensureKvCapacity(ids.length)
    if (ck) ckLoad(ck)
    cutRows(keep)
    const epoch = popEpoch
    rt.transients = []
    try {
      const t0 = performance.now()
      if (ids.length - 1 > keep) {
        live = spans
        if (hybrid && ckMax >= 1) ckAfter = { tokens: ids, prefix: true }
        await runPrefill(ids.slice(keep, -1), keep) // fresh prefix from position `keep` (segmented)
        await device.queue.onSubmittedWorkDone()
      } else if (ck && !ck.prefix && ckMax >= 1) {
        // the whole prefix came from a turn checkpoint: it becomes the prefill one
        ck.prefix = true
        for (let i = cks.length - 1; i >= 0; i--) if (cks[i].prefix && cks[i] !== ck) (cks[i].buf.destroy(), cks.splice(i, 1))
      }
      fullHistory = [...ids]
      if (spans.length) spansOf.set(fullHistory, spans)
      cacheLen = ids.length - 1 // positions actually fed/written; the last token re-feeds on reuse
      if (popEpoch === epoch) setRows(fullHistory, spans, ids.length - 1)
      return { prefillMs: performance.now() - t0 }
    } finally {
      ckAfter = null
      live = NO_SPANS
      flushTransients()
      rt.transients = null
    }
  }

  // ---- KV snapshot / restore ----
  // The engine's entire cross-turn state is fullHistory plus the first (fullHistory.length - 1)
  // cached positions of each layer's K/V (the last token's K/V is re-written by the reuse path's
  // re-fed token; see the fullHistory comment). A snapshot captures exactly that, packed into one
  // ArrayBuffer, so restoring it - into this engine or a fresh one on the same model + mode - is
  // bit-identical to having kept the conversation alive. Layout: per KV-bearing layer, K then V
  // region (then Ksc, Vsc under q8), each sized len positions; all region sizes are multiples of 4.
  // Hybrid: only the full-attention layers contribute K/V, then each linear layer's DeltaNet
  // recurrent + conv state (which already reflects those tokens) is appended as a fixed-size block.
  const kvRowBytes = KV * Dh * KVB // one position of K (or V), per layer
  const scRowBytes = kv8 ? KV * (Dh / 32) * 4 : 0 // one position of q8 block scales
  // Snapshot data size for `len` cached positions. Dense: K/V (+q8 scales) for every layer. Hybrid:
  // K/V only for the full-attention layers (kvLayers), plus a fixed per-linear-layer block of the
  // DeltaNet recurrent + conv state (rsSz + csSz) - position-independent, so it never scales with len.
  const snapshotBytes = (len: number): number =>
    (A.hybrid ? kvLayers.length : A.layers) * 2 * len * (kvRowBytes + scRowBytes) + linearLayers.length * (rsSz + csSz)

  // Re-run the conversation up to (not including) its last token, from position 0: the exact
  // state a reuse turn or a snapshot expects. Only after a turn that stopped on its first token
  // on the hybrid backbone (see staleFor), so the cost of a full prefill is paid rarely.
  async function rebuildState(): Promise<void> {
    const hist = fullHistory
    staleFor = null
    await ensureKvCapacity(hist.length)
    cutRows(0)
    const epoch = popEpoch
    rt.transients = []
    try {
      if (hist.length > 1) {
        live = spansOf.get(hist) ?? NO_SPANS
        await runPrefill(hist.slice(0, -1), 0)
        await device.queue.onSubmittedWorkDone()
        if (popEpoch === epoch && fullHistory === hist) setRows(hist, live, hist.length - 1)
      }
    } finally {
      live = NO_SPANS
      flushTransients()
      rt.transients = null
    }
    cacheLen = hist.length - 1
  }

  async function saveCache(opts?: { from?: number }): Promise<KvSnapshot | null> {
    if (fullHistory.length === 0) return null
    if (staleFor === fullHistory) await rebuildState()
    const len = roll ? cacheLen : fullHistory.length - 1 // rolled cache: slots, not history
    // DELTA: exclude the first `base` cache positions (a shared prewarmed prefix). Each cache
    // position is a whole, independent K/V row (q8 block scales included), so slicing at any
    // position is byte-aligned. Not supported in sinks mode (positions no longer map to history),
    // nor for the hybrid (its cumulative recurrent state cannot be sliced by position).
    const base = Math.max(0, Math.min(Math.floor(opts?.from ?? 0), len))
    if (base > 0 && roll) throw no('saveCache: delta snapshots ({ from }) are not supported' + SINKS_)
    if (base > 0 && A.hybrid) throw no('saveCache: delta snapshots ({ from }) are not supported for' + HYB)
    const count = len - base
    const bytes = snapshotBytes(count)
    const data = new ArrayBuffer(bytes)
    if (bytes > 0) {
      // The total snapshot (all layers) can exceed the device's maxBufferSize (256 MiB unless the
      // weights needed more) - a 4B q8 cache passes it at ~3.2k tokens. Read back through a bounded
      // staging buffer instead of one snapshot-sized MAP_READ allocation: peak extra VRAM stays
      // constant and no limit above WebGPU's guaranteed minimum is ever required. __RBCAP = test
      // hook to force multi-chunk on small snapshots.
      const cap = Math.max(4, Math.min(((globalThis as { __RBCAP?: number }).__RBCAP ?? 0) || 128 << 20, device.limits.maxBufferSize) & ~3)
      const pieces: { src: GPUBuffer; off: number; size: number }[] = []
      if (count > 0)
        for (const li of kvLayers) {
          pieces.push({ src: Kc[li], off: base * kvRowBytes, size: count * kvRowBytes })
          pieces.push({ src: Vc[li], off: base * kvRowBytes, size: count * kvRowBytes })
          if (kv8) {
            pieces.push({ src: Ksc[li], off: base * scRowBytes, size: count * scRowBytes })
            pieces.push({ src: Vsc[li], off: base * scRowBytes, size: count * scRowBytes })
          }
        }
      // hybrid: each linear layer's DeltaNet recurrent + conv state (the current ping-pong half),
      // which already reflects tokens [0, len) - the re-fed last token continues it exactly like KV.
      for (const li of linearLayers) {
        pieces.push({ src: hyRS[li][hybrid!.st.par], off: 0, size: rsSz })
        pieces.push({ src: hyCS[li][hybrid!.st.par], off: 0, size: csSz })
      }
      const rb = device.createBuffer({ size: Math.min(bytes, cap), usage: GPUBufferUsage.MAP_READ | CD })
      try {
        let pi = 0
        let pOff = 0 // progress inside pieces[pi] (a piece larger than cap spans chunks)
        for (let dst = 0; dst < bytes; ) {
          const sz = Math.min(cap, bytes - dst)
          const enc = device.createCommandEncoder()
          for (let fill = 0; fill < sz; ) {
            const p = pieces[pi]
            const take = Math.min(p.size - pOff, sz - fill)
            enc.copyBufferToBuffer(p.src, p.off + pOff, rb, fill, take)
            fill += take
            pOff += take
            if (pOff === p.size) {
              pi++
              pOff = 0
            }
          }
          device.queue.submit([enc.finish()])
          await rb.mapAsync(GPUMapMode.READ, 0, sz)
          new Uint8Array(data, dst, sz).set(new Uint8Array(rb.getMappedRange(0, sz)))
          rb.unmap()
          dst += sz
        }
      } finally {
        rb.destroy() // also when a map fails (a lost or destroyed device)
      }
    }
    return {
      version: roll ? 2 : 1, // v2 = unroped keys + rolled window; only restores into sink mode
      kvCache: capabilities.kvCache,
      model: { layers: A.layers, kvHeads: KV, headDim: Dh, hidden: Hd, vocab: A.vocab },
      ids: [...fullHistory],
      ...(base > 0 ? { base } : {}),
      ...(roll ? { roll: { sinkTokens: SINKS, cacheLen } } : {}),
      ...(spansOf.has(fullHistory) ? { embeds: spansOf.get(fullHistory)!.map((sp) => ({ at: sp.at, rows: sp.rows, grid: [sp.nx, sp.ny] as [number, number] })) } : {}),
      data,
    }
  }

  async function restoreCache(snap: KvSnapshot): Promise<void> {
    const rc = (m: string, T?: ErrorConstructor): Error => no('restoreCache: ' + m, T)
    const rs = (m: string, T?: ErrorConstructor): Error => rc('snapshot ' + m, T)
    if (!snap || (snap.version !== 1 && snap.version !== 2)) throw rc(`unsupported snapshot version ${snap?.version}`)
    if ((snap.version === 2) !== roll)
      throw rs(snap.version === 2 ? "was saved under overflow 'sinks' (unroped keys); this engine runs overflow 'error'" : "was saved under overflow 'error' (roped keys); this engine runs overflow 'sinks'")
    if (snap.version === 2 && snap.roll?.sinkTokens !== SINKS)
      throw rs(`uses ${snap.roll?.sinkTokens} sink tokens but this engine uses ${SINKS}`)
    if (snap.kvCache !== capabilities.kvCache)
      throw rs(`was saved under kvCache '${snap.kvCache}' but this engine runs '${capabilities.kvCache}' - snapshots do not convert across modes`)
    const m = snap.model
    if (!m || m.layers !== A.layers || m.kvHeads !== KV || m.headDim !== Dh || m.hidden !== Hd || m.vocab !== A.vocab)
      throw rs('is from a different model (architecture mismatch)')
    if (!Array.isArray(snap.ids) || snap.ids.length === 0) throw rs('holds no tokens')
    checkIds(snap.ids, A.vocab, 'restoreCache')
    // The bytes as a Uint8Array view (writeBuffer then counts offsets in bytes): an ArrayBuffer as
    // saveCache makes it, or a view of one (a Uint8Array always worked; a wider view was read
    // with its offsets counted in elements).
    const raw = snap.data as unknown
    const bytes =
      ArrayBuffer.isView(raw) ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
      : /ArrayBuffer]$/.test(Object.prototype.toString.call(raw)) ? new Uint8Array(raw as ArrayBuffer)
      : null
    if (!bytes) throw rs('data must be an ArrayBuffer', TypeError)
    const snapSpans = toSpans(snap.embeds, snap.ids.length, 0, 'restoreCache')
    if (snap.version === 2 && !(Number.isInteger(snap.roll!.cacheLen) && snap.roll!.cacheLen >= 0)) throw rc(`invalid roll.cacheLen ${snap.roll!.cacheLen}`)
    const len = snap.version === 2 ? snap.roll!.cacheLen : snap.ids.length - 1
    // DELTA restore: `data` holds only positions [base, len); [0, base) must already be present
    // (a fresh prewarm of the same prefix). Splice the delta on top of it. base=0 = full restore.
    const base = Math.max(0, Math.floor(snap.base ?? 0))
    if (base > 0 && A.hybrid) throw rc('delta snapshots are not supported for' + HYB)
    if (base > 0 && snap.version === 2) throw rc('delta snapshots are not supported' + SINKS_)
    const count = len - base
    // v1 needs one spare slot for the reuse turn's re-fed last token; v2 (sink mode) does not -
    // a reuse turn there evicts to make its own room first, and a rolled cache legitimately ends
    // a turn exactly full (cacheLen == maxSeqLen), which must stay restorable.
    if (len + (snap.version === 2 ? 0 : 1) > maxSeqLen)
      throw rs(`needs ${len + (snap.version === 2 ? 0 : 1)} cache slots but maxSeqLen is ${maxSeqLen}`)
    if (bytes.byteLength !== snapshotBytes(count))
      throw rs(`data is ${bytes.byteLength} bytes, expected ${snapshotBytes(count)}`)
    if (base > 0) {
      // the cache must be exactly at the delta boundary with a matching token prefix (i.e. freshly
      // prewarmed with the same shared prefix). Otherwise the spliced positions would not align.
      if (cacheLen !== base)
        throw rc(`delta snapshot expects the cache at position ${base} (prewarm the shared prefix first); it is at ${cacheLen}`)
      for (let i = 0; i < base; i++)
        if (fullHistory[i] !== snap.ids[i])
          throw rc(`delta snapshot prefix does not match the current prewarm (token ${i})`)
    }
    await ensureKvCapacity(len)
    // the rows from `base` on now hold the snapshot's bytes, which may not be what a prefill here
    // writes (decode-written rows, another engine): reusePrefix keeps none of them
    cutRows(base)
    let off = 0
    if (count > 0)
      for (const li of kvLayers) {
        device.queue.writeBuffer(Kc[li], base * kvRowBytes, bytes, off, count * kvRowBytes)
        off += count * kvRowBytes
        device.queue.writeBuffer(Vc[li], base * kvRowBytes, bytes, off, count * kvRowBytes)
        off += count * kvRowBytes
        if (kv8) {
          device.queue.writeBuffer(Ksc[li], base * scRowBytes, bytes, off, count * scRowBytes)
          off += count * scRowBytes
          device.queue.writeBuffer(Vsc[li], base * scRowBytes, bytes, off, count * scRowBytes)
          off += count * scRowBytes
        }
      }
    // hybrid: restore each linear layer's DeltaNet recurrent + conv state into ping-pong half 0 and
    // point hyPar there, so the next stack() reads the restored state (and writes the other half).
    for (const li of linearLayers) {
      device.queue.writeBuffer(hyRS[li][0], 0, bytes, off, rsSz)
      off += rsSz
      device.queue.writeBuffer(hyCS[li][0], 0, bytes, off, csSz)
      off += csSz
    }
    if (hybrid) hybrid.st.par = 0
    fullHistory = [...snap.ids]
    staleFor = null
    if (snapSpans.length) spansOf.set(fullHistory, snapSpans)
    cacheLen = len
  }

  // The engine shares one KV cache, buffer pool, and flag set across calls, so concurrent
  // generate/prefill/forward would corrupt each other. Serialize them: overlapping calls queue
  // instead of interleaving (npm consumers do not all have the app's single-flight worker).
  // After a device loss a call rejects at once (see `dead`), and a call running or queued races
  // the loss: whichever settles first, the loss wins once it is known.
  // resetCache() is synchronous, and it is queued too: with nothing queued or running it clears
  // the conversation at once (as it always did); otherwise the clear happens at its place in the
  // queue, after the calls made before it, so it can no longer land inside one (up to 0.30.0 a
  // reset during the await of a reuse turn's state rebuild or a snapshot's readback gave that
  // call an empty history half way: a reuse turn fed token 0 at position -1, a snapshot came
  // back with no tokens). `queued` counts the calls and resets in the queue.
  let opChain: Promise<unknown> = Promise.resolve()
  let queued = 0
  let resetPending = 0 // queued resets not yet run: contextTokens reads 0 meanwhile, as it did at once before
  const gone = (): Error | null => deadErr ?? (disposed ? disposedError() : null)
  // WebKit: under memory pressure macOS compresses or swaps out an idle engine's buffers, and the
  // next submission that uses one waits until all of it is paged back in, however little the
  // kernels read (one word read = the whole buffer), inside WebKit's 3 s limit (see
  // WEBKIT_SEG_BUDGET_MS): on an 8 GB M1 a 1.7B's first prefill segment after a pause took 1.4 to
  // 5.9 s and lost the device; weights just uploaded too (an 8B's first prefill: up to 7.2 s). So
  // the first call, a call after a pause of WAKE_IDLE_MS or more and the load-time self-check
  // first read one word of each buffer, in waited submissions: the first of at most 4 MB, each
  // next one sized from the time per byte of the one before (WAKE_BUDGET_MS), growing at most 2x,
  // never above WAKE_MAX and never under one buffer. __WAKE_MS sets the pause on any browser
  // (0: every call; negative: off).
  const wakeMs = (globalThis as { __WAKE_MS?: number }).__WAKE_MS ?? (probe.webkit ? WAKE_IDLE_MS : -1)
  let lastOp = -Infinity
  let wakeP: GPUComputePipeline | undefined
  const wake = async (): Promise<void> => {
    const p = (wakeP ??= await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: '@group(0)@binding(0)var<storage>a:array<u32>;@group(0)@binding(1)var<storage,read_write>o:u32;@compute@workgroup_size(1)fn main(){o=a[0];}' }), entryPoint: 'main' } }))
    const set = new Set<GPUBuffer | null | undefined>([embWqG, embScalesG, embZpG, tgt4G, rollCosT, rollSinT, ...Object.values(hadamardSigns), ...Kc, ...Vc, ...Ksc, ...Vsc, ...hyRS.flat(), ...hyCS.flat()])
    for (const w of Object.values(W)) set.add(w.buf).add(w.sign).add(w.scales)
    const all = [...set].filter((b) => b && b.size > 3) as GPUBuffer[]
    const out = device.createBuffer({ size: 4, usage: S_ })
    let lim = 4 << 20
    try {
      for (let i = 0; i < all.length; ) {
        const t = performance.now()
        const enc = device.createCommandEncoder()
        const pass = enc.beginComputePass()
        pass.setPipeline(p)
        let bytes = 0
        do {
          pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: all[i], size: 4 } }, { binding: 1, resource: { buffer: out } }] }))
          pass.dispatchWorkgroups(1)
          bytes += all[i++].size
        } while (i < all.length && bytes + all[i].size <= lim)
        pass.end()
        device.queue.submit([enc.finish()])
        await device.queue.onSubmittedWorkDone()
        lim = Math.min(WAKE_MAX, 2 * lim, (bytes * WAKE_BUDGET_MS) / Math.max(1, performance.now() - t))
      }
    } finally {
      out.destroy()
    }
  }
  const serialize = <Args extends unknown[], R>(fn: (...args: Args) => Promise<R>): ((...args: Args) => Promise<R>) => {
    return (...args: Args) => {
      const g = gone()
      if (g) return Promise.reject(g)
      const start = async (): Promise<R> => {
        const g2 = gone() // the engine went away while this call waited
        if (g2) throw g2
        try {
          if (wakeMs >= 0 && performance.now() - lastOp >= wakeMs) await wake()
          return await fn(...args)
        } finally {
          lastOp = performance.now()
        }
      }
      queued++
      const run = opChain.then(start, start) // a failed predecessor must not poison the queue
      opChain = run.then(
        () => void queued--,
        () => void queued--,
      )
      return guard(run)
    }
  }
  const guard = <R>(p: Promise<R>, notLoss?: (e: unknown) => boolean): Promise<R> => Promise.race([p.catch((e) => lostOr(notLoss?.(e) ? refuse(e) : e)), dead])
  // A call that failed because the device went away can fail before device.lost settles (a
  // mapAsync rejects first): wait briefly for the loss before reporting the call's own error,
  // unless it cannot be one (see notLost).
  const lostOr = async (e: unknown): Promise<never> => {
    if (!deadErr && !disposed && !notLost.has(e as object)) await Promise.race([lost, new Promise((r) => setTimeout(r, LOST_GRACE_MS))])
    throw deadErr ?? (disposed ? disposedError() : e)
  }
  const alive = (): void => {
    if (deadErr) throw deadErr
  }
  const resetQueued = (): void => {
    if (queued === 0) return resetCache()
    queued++
    resetPending++
    opChain = opChain.then(() => {
      resetCache()
      resetPending--
      queued--
    })
  }

  // qwen3_5 plain RMSNorm is (1 + weight), but the 1-bit GGUF ships those five norm types
  // (input/post_attention/q/k/final) with the +1 ALREADY baked in - verified against the real
  // Bonsai-27B: gguf_norm - hf_raw == 1.0 exactly, tensor-wide. So the weight-multiply RMSNorm
  // kernels reproduce the model as-is; no load-time bake. (The gated DeltaNet norm ships raw.)

  const api: EngineInternal = {
    generate: serialize(generate),
    prefill: serialize(prefill),
    forward: serialize(forward),
    saveCache: serialize(saveCache),
    restoreCache: serialize(restoreCache),
    resetCache: () => {
      alive()
      resetQueued()
    },
    capabilities,
    get contextTokens(): number {
      // (a rolled window never holds more than the history; snapshots saved by 0.30.0 after a
      // turn that stopped on its first token hold a cacheLen one past the last-token slot)
      if (resetPending > 0 || fullHistory.length === 0) return 0
      return roll ? Math.min(cacheLen + 1, maxSeqLen, fullHistory.length) : fullHistory.length
    },
    lost,
    dispose: () => {
      // a dispose after a loss changes nothing; before one, the loss it causes is not reported
      // and the calls running or queued reject with the disposed error at once
      if (!deadErr && !disposed) {
        disposed = true
        markDead(disposedError())
      }
      dropCks()
      device.destroy()
    },
    device,
    adapter,
    alive,
    visionHost: {
      alive,
      guard,
      hidden: Hd,
      ok: !!A.hybrid && !roll,
      mmprojUrl,
    },
    // The debug/profile trio overwrites K/V from position 0 and shares every flag and buffer the
    // main ops use - serialized like them so a queued generate can never interleave, and each one
    // invalidates fullHistory so a later reuse/save cannot touch the clobbered cache.
    profileDecode: serialize(async (ids: number[], nTokens: number, full: Set<string> | null = null, syncN: number = SYNC_N) => {
      fullHistory = []
      cacheLen = 0
      cutRows(0)
      rt.TS_PROFILE = hasTS // collect true GPU time this run (no-op without the feature)
      try { return await generateImpl(ids, 0, nTokens, full, syncN) } finally { rt.TS_PROFILE = false }
    }),
    debugSampler: serialize(debugSampler),
    debugStep: serialize(debugStep),
    debugPrefill: serialize(debugPrefill),
    get attScores(): string {
      return `${attFl && attFlashOn ? `flash${attFl.nsg}x${attFl.ln}` : attSG ? `sg${attSG}` : 'rows'}${attShortMax > 0 ? `, short<=${attShortMax}` : ''}`
    },
    get popPrefill(): boolean {
      return popLive() && pop!.rows === true
    },
    get debugReuse() {
      return { rows: rows.length, checkpoints: cks.map((c) => ({ pos: c.pos, prefix: c.prefix })).sort((a, b) => a.pos - b.pos), ckBytes, rowsExact: decodeExact() }
    },
    get popShapes(): Record<string, [number, number]> | null {
      return pop ? pop.shapes : null
    },
    debugPop: (on: boolean): void => {
      rt.POP = on
      poolInvalidate()
    },
  }
  // Integer decode, first load on this adapter + browser: time the candidate kernel shapes on
  // the model's own matrices - the largest of each kind - and keep the fastest (src/tune.ts).
  if (pop && popTune) {
    const uses = new Map<string, PopUse>()
    for (const [name, w] of Object.entries(W)) {
      if (pop.wbits === 2 ? !w.ternary || !w.rot : w.ternary) continue
      if (!w.sign || w.K! % 128 !== 0) continue
      const head = name === 'lm_head'
      // the 1-bit hybrid's decay / beta projections stay on the float kernels
      if (A.hybrid && pop.wbits === 1 && /\.linear\.[ab]$/.test(name)) continue
      const mode = head ? 0 : name.endsWith('mlp.gateup') ? 2 : w.N1 || name.endsWith('.qkv') || name.endsWith('.inz') ? 0 : 1
      const n: [number, number, number] = head ? [w.N!, 0, 0] : mode === 2 ? [w.N0!, 0, 0] : mode === 1 ? [w.N!, 0, 0] : [w.N0!, w.N1!, w.N2!]
      const key = head ? 'head' : `${mode}:${w.K}`
      const had = uses.get(key)
      if (!had || n[0] + n[1] + n[2] > had.n[0] + had.n[1] + had.n[2]) uses.set(key, { key, mode, w, n })
    }
    pop.shapes = await tunePop(device, pipelines, pop, [...uses.values()], POP_CANDIDATES)
    poolInvalidate()
  }
  // Integer decode's load-time self-check: two decode steps from an empty cache on the float
  // kernels and on the integer ones must give the same logits up to the int8 rounding (a cosine
  // of 0.9995 or more on every model measured; a broken popcount path on some driver gives
  // noise). Failing it, the engine runs the float kernels. The outcome is stored with the
  // tuning record, so the check runs once per adapter + browser version + model.
  if (pop && popFailed) popOff('logits that did not match the float kernels when this device was first checked')
  if (pop && !popChecked) {
    if (wakeMs >= 0) await wake() // the weights were just uploaded (see wake)
    // Five decode steps, or as many as the cache holds: up to 0.30.0 an engine with maxSeqLen
    // under 5 ran the steps past its RoPE table and cache, failed the check with NaN logits and
    // stored the failure for the adapter + browser + model, so every later load of the model
    // there ran the float kernels. A shortened check is not stored.
    const toks = [A.eos % A.vocab, 100 % A.vocab, 1000 % A.vocab, 100 % A.vocab, 10 % A.vocab].slice(0, maxSeqLen)
    let f: Float32Array = new Float32Array(0),
      q: Float32Array = f
    for (let i = 0; i < toks.length; i++) f = (await debugStep(toks[i], i, { pop: false })).logits
    for (let i = 0; i < toks.length; i++) q = (await debugStep(toks[i], i)).logits
    let dot = 0,
      nf = 0,
      nq = 0
    for (let i = 0; i < f.length; i++) {
      dot += f[i] * q[i]
      nf += f[i] * f[i]
      nq += q[i] * q[i]
    }
    const cos = dot / Math.sqrt(nf * nq)
    if (!(cos >= POP_SELFCHECK_COS) || (globalThis as { __POP_FAULT_LOAD?: boolean }).__POP_FAULT_LOAD === true) popOff(`logits that do not match the float kernels at load (cosine ${cos.toFixed(4)})`)
    // Integer prefill: the same tokens as one prefill segment must give the decode steps' last
    // logits (on the devices measured they are equal bit for bit). Failing it, prefill stays on
    // the float kernels and decode keeps the integer ones.
    let cosRows = 1
    if (popLive() && pop.rows) {
      const r = (await debugPrefill(toks)).subarray((toks.length - 1) * q.length)
      let d = 0,
        nr = 0
      for (let i = 0; i < q.length; i++) {
        d += r[i] * q[i]
        nr += r[i] * r[i]
      }
      cosRows = d / Math.sqrt(nr * nq)
      if (!(cosRows >= POP_SELFCHECK_ROWS_COS) || (globalThis as { __POP_FAULT_ROWS?: boolean }).__POP_FAULT_ROWS === true) {
        pop.rows = false
        console.warn(`bitgpu: integer prefill gave logits that do not match the decode steps at load (cosine ${cosRows.toFixed(4)}); prefill runs the float kernels`)
      } else {
        // equal bit for bit: rows a decode step writes are what a prefill writes (reusePrefix
        // keeps them); test hook __ROWS_INEXACT makes them count as different
        const a = new Uint32Array(r.buffer, r.byteOffset, q.length), b = new Uint32Array(q.buffer, q.byteOffset, q.length)
        rowsExact = a.every((v, i) => v === b[i]) && (globalThis as { __ROWS_INEXACT?: boolean }).__ROWS_INEXACT !== true
      }
    }
    fullHistory = []
    cacheLen = 0
    if (popStore && toks.length === 5) void tuneSet(popKey, { shapes: pop.shapes, checked: popLive(), rows: popLive() && pop.rows === true, ...(popLive() && pop.rows ? { exact: rowsExact } : {}), v: 2 })
    lastOp = performance.now()
  }
  return api
}
