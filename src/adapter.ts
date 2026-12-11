// What the engine learns about the GPU before it asks for a device: the adapter, the features
// that change which kernels run, the subgroup sizes, the vendor and browser, and the limits a
// model is checked against. `probeAdapter` reads them into a plain record; `deviceRequest` turns
// a model's needs into the device descriptor. createEngine (src/engine.ts) runs both; neither is
// exported from the package.
import { GpuOutOfMemoryError, WebGPUUnavailableError } from './errors'
import { isWebKit } from './runtime'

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
  const requiredLimits: Record<string, number> = {}
  if (needBind > DEFAULT_BINDING) {
    if (needBind > p.maxStorageBufferBindingSize)
      throw new GpuOutOfMemoryError(
        `this model needs a ${Math.ceil(needBind / 1048576)} MiB storage binding but the adapter's maxStorageBufferBindingSize is ${Math.floor(p.maxStorageBufferBindingSize / 1048576)} MiB`,
      )
    requiredLimits.maxStorageBufferBindingSize = needBind
  }
  if (needBind > DEFAULT_BUFFER) {
    if (needBind > p.maxBufferSize)
      throw new GpuOutOfMemoryError(
        `this model needs a ${Math.ceil(needBind / 1048576)} MiB buffer but the adapter's maxBufferSize is ${Math.floor(p.maxBufferSize / 1048576)} MiB`,
      )
    requiredLimits.maxBufferSize = needBind
  }
  return { requiredFeatures: features, requiredLimits: Object.keys(requiredLimits).length ? requiredLimits : undefined }
}
