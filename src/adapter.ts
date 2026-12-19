// What the engine learns about the GPU before it asks for a device: the adapter, the features
// that change which kernels run, the subgroup sizes, the vendor and browser, and the limits a
// model is checked against. `probeAdapter` reads them into a plain record; `deviceRequest` turns
// a model's needs into the device descriptor. createEngine (src/engine.ts) runs both; neither is
// exported from the package. `checkWebGPU` and `checkModelFit` (exported) give an app the same
// reading and the same limit rule before it loads anything.
import { GpuOutOfMemoryError, WebGPUUnavailableError } from './errors'
import { isWebKit } from './runtime'
import { DEFAULT_MAX_SEQ } from './loader'

/** The adapter and everything the engine reads from it. */
export interface AdapterProbe {
  adapter: GPUAdapter
  /** adapter identification as the browser reports it (fields may be empty strings) */
  vendor?: string
  architecture?: string
  device?: string
  description?: string
  /** the adapter offers the `subgroups` feature */
  subgroups: boolean
  /** subgroup sizes from GPUAdapterInfo; 32 / the max size when the browser does not report them */
  subgroupMinSize: number
  subgroupMaxSize: number
  /** the adapter offers `shader-f16` */
  shaderF16: boolean
  /** the adapter offers `timestamp-query` */
  timestampQuery: boolean
  /** the adapter's vendor is NVIDIA (picks the decode attention form, see createEngine) */
  nvidia: boolean
  /** WebKit (Safari, and every browser on iOS): its own segment budget, unrolled kernels, fixed integer kernel shape */
  webkit: boolean
  /** the adapter's maximums the engine checks a model's buffers against */
  maxStorageBufferBindingSize: number
  maxBufferSize: number
  /** the browser marks the adapter as a software / fallback implementation */
  isFallback: boolean
}

/** Ask for an adapter and read it. Throws WebGPUUnavailableError when there is no adapter. */
export async function probeAdapter(powerPreference: 'low-power' | 'high-performance'): Promise<AdapterProbe> {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference }) // pick the discrete GPU on multi-GPU machines, not the weak iGPU
  if (!adapter) throw new WebGPUUnavailableError('No suitable WebGPU adapter was found.')
  const info = (adapter.info ?? {}) as GPUAdapterInfo & { subgroupMinSize?: number; subgroupMaxSize?: number } // subgroup sizes live on GPUAdapterInfo
  const sgMax = info.subgroupMaxSize ?? 32
  return {
    adapter,
    vendor: info.vendor,
    architecture: info.architecture,
    device: info.device,
    description: info.description,
    subgroups: adapter.features.has('subgroups' as GPUFeatureName),
    subgroupMinSize: info.subgroupMinSize ?? sgMax,
    subgroupMaxSize: sgMax,
    shaderF16: adapter.features.has('shader-f16' as GPUFeatureName),
    timestampQuery: adapter.features.has('timestamp-query' as GPUFeatureName),
    nvidia: /nvidia/i.test(info.vendor ?? ''),
    webkit: isWebKit(),
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    isFallback: !!(info.isFallbackAdapter ?? (adapter as { isFallbackAdapter?: boolean }).isFallbackAdapter),
  }
}

const DEFAULT_BINDING = 134217728 // maxStorageBufferBindingSize guaranteed minimum (128 MiB)
const DEFAULT_BUFFER = 268435456 // maxBufferSize guaranteed minimum (256 MiB)

/** The device descriptor for a model: the features it uses, in this order (subgroups,
 *  shader-f16, timestamp-query), and raised limits only where its largest buffer needs them.
 *  Throws GpuOutOfMemoryError when the adapter cannot grant them.
 *
 *  Limits: run at WebGPU's guaranteed-minimum limits whenever the model fits them (low-end and
 *  mobile devices keep working exactly as before), and request precisely the raised limits a
 *  bigger model needs, gated on what the adapter can grant. `needBind` is the largest single
 *  buffer or binding the loader will create, sized from the manifest before the device exists:
 *  a model this adapter cannot hold fails loudly here, instead of "loading fine" with invalid
 *  buffers and generating garbage (binding-limit violations are deferred validation errors,
 *  which no out-of-memory scope ever catches). */
export function deviceRequest(p: AdapterProbe, want: { subgroups: boolean; shaderF16: boolean; needBind: number }): GPUDeviceDescriptor {
  const features: GPUFeatureName[] = []
  if (want.subgroups) features.push('subgroups' as GPUFeatureName)
  if (want.shaderF16) features.push('shader-f16' as GPUFeatureName)
  // timestamp-query: purely diagnostic (true GPU-side kernel timing for the dev profiler).
  // Requested whenever the adapter offers it; it never changes decode behavior and shipping
  // paths never use it.
  if (p.timestampQuery) features.push('timestamp-query' as GPUFeatureName)
  const { needBind } = want
  const short = limitShortfall(p, needBind)
  if (short) throw new GpuOutOfMemoryError(short)
  const requiredLimits: Record<string, number> = {}
  if (needBind > DEFAULT_BINDING) requiredLimits.maxStorageBufferBindingSize = needBind
  if (needBind > DEFAULT_BUFFER) requiredLimits.maxBufferSize = needBind
  return { requiredFeatures: features, requiredLimits: Object.keys(requiredLimits).length ? requiredLimits : undefined }
}

/** Why an adapter with these limits cannot hold a buffer / binding of `needBind` bytes, or null
 *  when it can. Up to WebGPU's guaranteed minimums every adapter can; above them the adapter's
 *  own maximum decides. The engine refuses a load with this message (GpuOutOfMemoryError). */
function limitShortfall(p: { maxStorageBufferBindingSize: number; maxBufferSize: number }, needBind: number): string | null {
  const mib = (n: number): string => `${Math.floor(n / 1048576)} MiB`
  const need = `${Math.ceil(needBind / 1048576)} MiB`
  if (needBind > DEFAULT_BINDING && needBind > p.maxStorageBufferBindingSize)
    return `this model needs a ${need} storage binding but the adapter's maxStorageBufferBindingSize is ${mib(p.maxStorageBufferBindingSize)}`
  if (needBind > DEFAULT_BUFFER && needBind > p.maxBufferSize) return `this model needs a ${need} buffer but the adapter's maxBufferSize is ${mib(p.maxBufferSize)}`
  return null
}

/** What {@link checkWebGPU} reads: plain data (structured-cloneable, no GPU objects). */
export interface WebGPUSupport {
  /** A WebGPU adapter was found. */
  available: boolean
  /** Why not: no `navigator.gpu` ('no-webgpu'), a page that is not a secure context
   *  ('insecure-context': WebGPU exists only on https and localhost), or no adapter. */
  reason?: 'no-webgpu' | 'insecure-context' | 'no-adapter'
  /** The adapter's identification as the browser reports it (often shortened or empty). */
  vendor?: string
  architecture?: string
  device?: string
  description?: string
  /** The browser marks the adapter as a software / fallback implementation (slow). */
  isFallback: boolean
  /** The adapter offers `shader-f16` / `subgroups`. */
  f16: boolean
  subgroups: boolean
  /** WebKit (Safari, and every browser on iOS). */
  webkit: boolean
  /** The adapter's maximums a model's largest buffer is checked against (0 when unavailable). */
  maxBufferSize: number
  maxStorageBufferBindingSize: number
  /** `navigator.deviceMemory` where the browser has it (Chromium): the device's memory in GiB,
   *  rounded down to a power of two and capped (at 8 in Chrome). */
  deviceMemoryGB?: number
}

/** Is WebGPU usable here, and on what adapter? Asks for an adapter as createEngine would (no
 *  device is created) and reads it. Never throws: no WebGPU gives `available: false` with a
 *  `reason`. Works in a page and in a worker. */
export async function checkWebGPU(o: { powerPreference?: 'low-power' | 'high-performance' } = {}): Promise<WebGPUSupport> {
  const nav = typeof navigator !== 'undefined' ? (navigator as Navigator & { deviceMemory?: number }) : undefined
  const out: WebGPUSupport = { available: false, isFallback: false, f16: false, subgroups: false, webkit: isWebKit(), maxBufferSize: 0, maxStorageBufferBindingSize: 0 }
  if (typeof nav?.deviceMemory === 'number') out.deviceMemoryGB = nav.deviceMemory
  if (!nav?.gpu) return { ...out, reason: (globalThis as { isSecureContext?: boolean }).isSecureContext === false ? 'insecure-context' : 'no-webgpu' }
  try {
    const p = await probeAdapter(o.powerPreference ?? 'high-performance')
    return {
      ...out, available: true, vendor: p.vendor, architecture: p.architecture, device: p.device, description: p.description,
      isFallback: p.isFallback, f16: p.shaderF16, subgroups: p.subgroups, maxBufferSize: p.maxBufferSize, maxStorageBufferBindingSize: p.maxStorageBufferBindingSize,
    }
  } catch {
    return { ...out, reason: 'no-adapter' } // no adapter, or requestAdapter itself failed
  }
}

/** The load {@link checkModelFit} sizes when given its third argument: the engine's `maxSeqLen`
 *  and `kvCache` options (unset: the engine's defaults, 2048 positions of `'f32'`). */
export interface ModelFitSizing {
  maxSeqLen?: number
  kvCache?: 'f32' | 'f16' | 'q8'
}

/** Does a model fit this adapter? `need` is what a `bitgpu/models` preset carries (pass the
 *  preset): `largestBufferBytes`, the largest buffer the engine binds, and optionally
 *  `gpuBytes`, the weight buffers' total.
 *
 *  - `'no'`: WebGPU is unavailable, or the largest buffer is over the adapter's limits (the
 *    engine would refuse the load with the same message), or the device reports so little
 *    memory that the weights cannot fit: `deviceMemoryGB` below 8 (so not capped) and
 *    `gpuBytes` over twice it (the reported figure is rounded down to a power of two, so the
 *    device has less than twice it).
 *  - `'yes'`: the limits pass and `gpuBytes` is at most a quarter of `deviceMemoryGB`.
 *  - `'unknown'`: the limits pass and memory decides; WebGPU reports no GPU memory figure, so
 *    only a load can tell.
 *
 *  Without `sizing` the preset's figures are those of the engine's defaults (2048 positions,
 *  `kvCache: 'f32'`). With it (0.31.0) the check sizes the load you will make, by the engine's
 *  own arithmetic: the largest buffer at that window and cache precision (a layer's K or V
 *  cache at full `maxSeqLen`, or the largest buffer that does not depend on the window), and
 *  for memory the weights plus a full window of KV cache. `'f16'` counts as `'f32'` where the
 *  engine stores f32 instead (a hybrid model, or an adapter without `shader-f16`). The result
 *  then also carries `sized`: those figures and the cache precision used. A `maxSeqLen` past
 *  the preset's `maxPositions` is `'no'` (createEngine refuses it). Needs a preset from
 *  `bitgpu/models` 0.31 or later (its `buffers`); throws otherwise. */
export function checkModelFit(
  s: WebGPUSupport,
  need: { largestBufferBytes: number; gpuBytes?: number; family?: 'dense' | 'hybrid'; buffers?: { fixedBytes: number; kvValuesPerToken: number; kvLayers: number }; maxPositions?: number },
  sizing?: ModelFitSizing,
): { fits: 'yes' | 'no' | 'unknown'; reason?: string; sized?: { maxSeqLen: number; kvCache: 'f32' | 'f16' | 'q8'; largestBufferBytes: number; kvBytes: number } } {
  let largest = need.largestBufferBytes
  let memory = need.gpuBytes
  let sized: { maxSeqLen: number; kvCache: 'f32' | 'f16' | 'q8'; largestBufferBytes: number; kvBytes: number } | undefined
  if (sizing) {
    const b = need.buffers
    if (!b) throw new TypeError("checkModelFit: sizing a load needs the preset's `buffers` (a preset from bitgpu/models 0.31 or later)")
    // createEngine's own reading of the two options
    const seq = Math.max(1, sizing.maxSeqLen ?? DEFAULT_MAX_SEQ)
    if (Number.isNaN(seq)) throw new RangeError(`checkModelFit: invalid maxSeqLen ${sizing.maxSeqLen}`)
    const maxSeqLen = Math.floor(seq)
    const kvCache = sizing.kvCache === 'q8' ? 'q8' : sizing.kvCache === 'f16' && need.family !== 'hybrid' && s.f16 ? 'f16' : 'f32'
    const kvb = kvCache === 'q8' ? 1 : kvCache === 'f16' ? 2 : 4
    largest = Math.max(b.fixedBytes, maxSeqLen * b.kvValuesPerToken * kvb)
    // a position's K and V rows on every KV layer, and with q8 their block scales (one f32 per 32 values)
    const kvBytes = maxSeqLen * b.kvLayers * 2 * (b.kvValuesPerToken * kvb + (kvCache === 'q8' ? (b.kvValuesPerToken / 32) * 4 : 0))
    if (memory !== undefined) memory += kvBytes
    sized = { maxSeqLen, kvCache, largestBufferBytes: largest, kvBytes }
  }
  const out = (fits: 'yes' | 'no' | 'unknown', reason?: string): ReturnType<typeof checkModelFit> => ({ fits, ...(reason !== undefined ? { reason } : {}), ...(sized ? { sized } : {}) })
  if (!s.available) return out('no', `WebGPU is not available (${s.reason ?? 'no-webgpu'})`)
  const short = limitShortfall(s, largest)
  if (short) return out('no', short)
  // (createEngine refuses a window past the model's positions, after the device request)
  if (sized && need.maxPositions !== undefined && sized.maxSeqLen > need.maxPositions) return out('no', `maxSeqLen ${sized.maxSeqLen} exceeds the model's max_positions (${need.maxPositions})`)
  const gb = s.deviceMemoryGB
  const what = sized ? 'the weights and a full KV cache' : 'the weights'
  if (memory === undefined || gb === undefined) return out('unknown', `the buffer limits pass; ${memory === undefined ? 'no gpuBytes given' : 'the browser reports no device memory'}`)
  const GiB = 1073741824
  if (gb < 8 && memory > 2 * gb * GiB) return out('no', `${what} take ${(memory / GiB).toFixed(2)} GiB but the device has less than ${2 * gb} GiB of memory`)
  if (memory <= (gb * GiB) / 4) return out('yes')
  return out('unknown', `the buffer limits pass; ${what} take ${(memory / GiB).toFixed(2)} GiB of a device that reports ${gb} GiB`)
}
