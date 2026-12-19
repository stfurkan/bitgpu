// Headless checks for checkWebGPU() and checkModelFit() (no browser, no GPU):
//
//  1. checkModelFit's limit rule is the engine's: for buffer sizes around WebGPU's guaranteed
//     minimums and an adapter's maximums, 'no' exactly when deviceRequest (what createEngine
//     asks the device with) refuses, with the same message; the descriptors deviceRequest builds
//     are unchanged.
//  2. The memory rule (deviceMemoryGB): 'no', 'yes' and 'unknown' at their documented edges.
//  3. Every bitgpu/models preset passes as `need` and gets the verdict its numbers give, at the
//     guaranteed-minimum limits and at large ones.
//  4. checkWebGPU with a stubbed navigator: no navigator.gpu, an insecure context, no adapter, a
//     requestAdapter that throws, a fake adapter (fields read, low limits), deviceMemory; the
//     result is plain data (structuredClone keeps it whole) and the call never throws.
//
// Run: npx tsx scripts/verify-webgpu.ts
import { checkModelFit, checkWebGPU, deviceRequest, type AdapterProbe, type WebGPUSupport } from '../src/adapter'
import { GpuOutOfMemoryError } from '../src/errors'
import { MODELS, preset } from '../src/models/index'

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
const MiB = 1048576
const GiB = 1073741824
const support = (o: Partial<WebGPUSupport> = {}): WebGPUSupport => ({
  available: true, isFallback: false, f16: true, subgroups: true, webkit: false,
  maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 4 * GiB - 4, ...o,
})
const probe = (s: WebGPUSupport): AdapterProbe => ({
  adapter: null as never, subgroups: s.subgroups, subgroupMinSize: 32, subgroupMaxSize: 32, shaderF16: s.f16, timestampQuery: false,
  nvidia: false, webkit: s.webkit, maxStorageBufferBindingSize: s.maxStorageBufferBindingSize, maxBufferSize: s.maxBufferSize, isFallback: s.isFallback,
})
/** What createEngine's device request does with a model of largest binding `n`: null = asks, else the message. */
const engineVerdict = (s: WebGPUSupport, n: number): string | null => {
  try {
    deviceRequest(probe(s), { subgroups: false, shaderF16: false, needBind: n })
    return null
  } catch (e) {
    return e instanceof GpuOutOfMemoryError ? e.message : `other: ${(e as Error).message}`
  }
}

console.log('(1) the limit rule is the engine\'s')
{
  const adapters: Array<[string, WebGPUSupport]> = [
    ['minimum limits', support({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB })],
    ['Firefox 162 (M1)', support({ maxBufferSize: 2 * GiB, maxStorageBufferBindingSize: 2 * GiB - 4 })],
    ['binding below buffer', support({ maxBufferSize: 1 * GiB, maxStorageBufferBindingSize: 512 * MiB })],
    ['large', support()],
  ]
  const sizes = [1, 37 * MiB, 128 * MiB, 128 * MiB + 1, 256 * MiB, 256 * MiB + 1, 303 * MiB, 512 * MiB, 512 * MiB + 1, 1 * GiB, 1 * GiB + 1, 2 * GiB - 4, 2 * GiB - 3, 2 * GiB, 4 * GiB, 5 * GiB]
  for (const [name, s] of adapters) {
    let agree = 0
    const bad: string[] = []
    for (const n of sizes) {
      const eng = engineVerdict(s, n)
      const fit = checkModelFit(s, { largestBufferBytes: n })
      const ok = eng === null ? fit.fits !== 'no' : fit.fits === 'no' && fit.reason === eng
      if (ok) agree++
      else bad.push(`${n}: engine ${eng ?? 'asks'}, checkModelFit ${JSON.stringify(fit)}`)
    }
    check(`${name}: 'no' exactly where the engine refuses, with its message (${sizes.length} sizes)`, agree === sizes.length, bad.join('; '))
  }
  const s = support()
  const d = (n: number): string => JSON.stringify(deviceRequest(probe(s), { subgroups: true, shaderF16: true, needBind: n }))
  check('deviceRequest: within the minimums, no raised limits', d(128 * MiB) === JSON.stringify({ requiredFeatures: ['subgroups', 'shader-f16'] }), d(128 * MiB))
  check('deviceRequest: over the binding minimum, the binding limit only', d(200 * MiB) === JSON.stringify({ requiredFeatures: ['subgroups', 'shader-f16'], requiredLimits: { maxStorageBufferBindingSize: 200 * MiB } }), d(200 * MiB))
  check('deviceRequest: over both minimums, both limits', d(300 * MiB) === JSON.stringify({ requiredFeatures: ['subgroups', 'shader-f16'], requiredLimits: { maxStorageBufferBindingSize: 300 * MiB, maxBufferSize: 300 * MiB } }), d(300 * MiB))
  const mins = support({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB })
  check('binding message', engineVerdict(mins, 200 * MiB) === "this model needs a 200 MiB storage binding but the adapter's maxStorageBufferBindingSize is 128 MiB", String(engineVerdict(mins, 200 * MiB)))
  const bufOnly = support({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 1 * GiB })
  check('buffer message', engineVerdict(bufOnly, 300 * MiB) === "this model needs a 300 MiB buffer but the adapter's maxBufferSize is 256 MiB", String(engineVerdict(bufOnly, 300 * MiB)))
  check('WebGPU unavailable: no, with the reason', JSON.stringify(checkModelFit({ ...support({ available: false, maxBufferSize: 0, maxStorageBufferBindingSize: 0 }), reason: 'insecure-context' }, { largestBufferBytes: 1 })) === JSON.stringify({ fits: 'no', reason: 'WebGPU is not available (insecure-context)' }))
}

console.log('(2) the memory rule')
{
  const at = (gb: number | undefined, bytes: number | undefined): string => checkModelFit(support({ deviceMemoryGB: gb }), { largestBufferBytes: 37 * MiB, gpuBytes: bytes }).fits
  check('no gpuBytes: unknown', at(8, undefined) === 'unknown')
  check('no deviceMemoryGB (Firefox, Safari): unknown', at(undefined, 1) === 'unknown')
  check('8 GiB reported: up to 2 GiB of weights is yes', at(8, 2 * GiB) === 'yes' && at(8, 2 * GiB + 1) === 'unknown')
  check('8 GiB reported (capped in Chrome): never no on memory', at(8, 64 * GiB) === 'unknown')
  check('4 GiB reported: over 8 GiB of weights is no, 8 GiB is unknown, 1 GiB is yes', at(4, 8 * GiB + 1) === 'no' && at(4, 8 * GiB) === 'unknown' && at(4, 1 * GiB) === 'yes')
  check('0.5 GiB reported: 1 GiB + 1 byte is no', at(0.5, GiB + 1) === 'no' && at(0.5, 128 * MiB) === 'yes')
  const r = checkModelFit(support({ deviceMemoryGB: 2 }), { largestBufferBytes: 37 * MiB, gpuBytes: 5 * GiB })
  check('a memory no says why', r.fits === 'no' && r.reason === 'the weights take 5.00 GiB but the device has less than 4 GiB of memory', JSON.stringify(r))
  const lim = checkModelFit(support({ deviceMemoryGB: 8, maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB }), { largestBufferBytes: 300 * MiB, gpuBytes: 1 })
  check('the limits decide before memory', lim.fits === 'no' && /storage binding/.test(lim.reason ?? ''), JSON.stringify(lim))
}

console.log('(3) bitgpu/models presets as `need`')
{
  const all = [...Object.values(MODELS), ...(['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'] as const).map((id) => preset(id, { packing: 'PQ2_0' }))]
  const mins = support({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB })
  const rows = all.map((p) => [p.id, p.packing, checkModelFit(mins, p).fits, engineVerdict(mins, p.largestBufferBytes) === null ? 'asks' : 'refuses'] as const)
  check(`${all.length} presets at the minimum limits: no exactly where the engine refuses`, rows.every(([, , fit, eng]) => (fit === 'no') === (eng === 'refuses')), rows.map((r) => r.join(' ')).join('; '))
  check('at the minimum limits the 1.7B fits and the 27B ternary models do not', checkModelFit(mins, MODELS['bonsai-1.7b']).fits !== 'no' && checkModelFit(mins, MODELS['ternary-bonsai-2-27b']).fits === 'no' && checkModelFit(mins, MODELS['ternary-bonsai-2.5-27b']).fits === 'no')
  const m1 = support({ deviceMemoryGB: 8 })
  const yes = all.filter((p) => checkModelFit(m1, p).fits === 'yes').map((p) => `${p.id}/${p.packing}`)
  const want = all.filter((p) => p.gpuBytes <= 2 * GiB).map((p) => `${p.id}/${p.packing}`)
  check('large limits, 8 GiB reported: yes for the presets with at most 2 GiB of weights, unknown for the rest', JSON.stringify(yes) === JSON.stringify(want) && all.every((p) => checkModelFit(m1, p).fits !== 'no'), yes.join(', '))
}

console.log('(5) sizing a load: checkModelFit(support, preset, { maxSeqLen, kvCache }) (0.31.0)')
{
  const all = [...Object.values(MODELS), ...(['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'] as const).map((id) => preset(id, { packing: 'PQ2_0' }))]
  // the limit rule at the sized largest buffer, around the adapter's limits: 'no' exactly where
  // the engine's device request (with that binding) refuses, with its message
  let agree = 0, cases = 0
  const bad: string[] = []
  for (const p of all)
    for (const maxSeqLen of [2048, 16384, 32768, 65536, 131072])
      for (const kvCache of ['f32', 'f16', 'q8'] as const) {
        const big = checkModelFit(support(), p, { maxSeqLen, kvCache }).sized!.largestBufferBytes
        for (const lim of [big - 1, big, big + 1]) {
          const s = support({ maxBufferSize: Math.max(256 * MiB, lim), maxStorageBufferBindingSize: lim })
          const fit = checkModelFit(s, p, { maxSeqLen, kvCache })
          const eng = engineVerdict(s, big)
          cases++
          // (past the model's positions createEngine refuses after the device request: 'no' with that reason)
          const past = maxSeqLen > p.maxPositions
          if (eng === null ? (past ? fit.fits === 'no' && fit.reason === `maxSeqLen ${maxSeqLen} exceeds the model's max_positions (${p.maxPositions})` : fit.fits !== 'no') : fit.fits === 'no' && fit.reason === eng) agree++
          else bad.push(`${p.id} ${maxSeqLen} ${kvCache} limit ${lim}: ${JSON.stringify(fit)} vs ${eng}`)
        }
      }
  check(`the sized largest buffer meets the limits as the engine's device request does (${agree}/${cases})`, agree === cases, bad.slice(0, 2).join(' | '))
  const p17 = MODELS['bonsai-1.7b'], p8 = MODELS['bonsai-8b'], p2 = MODELS['ternary-bonsai-2-2b']
  const d = checkModelFit(support(), p17, {})
  check('{} sizes the engine\'s defaults: the preset\'s largestBufferBytes, 2048 positions of f32', d.sized?.largestBufferBytes === p17.largestBufferBytes && d.sized.maxSeqLen === 2048 && d.sized.kvCache === 'f32' && d.sized.kvBytes === p17.kvBytesPerToken * 2048, JSON.stringify(d.sized))
  check('without the third argument: no `sized`, and the verdicts of 0.30.4 (weights only)', checkModelFit(support({ deviceMemoryGB: 8 }), p8).sized === undefined && checkModelFit(support({ deviceMemoryGB: 8 }), p8).fits === 'yes')
  // memory: the weights plus a full window of KV cache
  const m8 = support({ deviceMemoryGB: 8 }), m4 = support({ deviceMemoryGB: 4 })
  const f32 = checkModelFit(m4, p8, { maxSeqLen: 32768 }), q8 = checkModelFit(m4, p8, { maxSeqLen: 32768, kvCache: 'q8' })
  check('8B, 32K positions, 4 GiB reported: f32 (9.0 GiB of KV) does not fit, q8 (2.5 GiB) is unknown', f32.fits === 'no' && /the weights and a full KV cache take 10\.08 GiB/.test(f32.reason ?? '') && q8.fits === 'unknown' && f32.sized!.kvBytes === p8.kvBytesPerToken * 32768, `${f32.reason} | ${q8.reason}`)
  check('1.7B, 4096 positions of q8, 8 GiB reported: yes', checkModelFit(m8, p17, { maxSeqLen: 4096, kvCache: 'q8' }).fits === 'yes')
  check("'f16' on a hybrid, or without shader-f16, sizes f32 (what the engine stores)", checkModelFit(support(), p2, { kvCache: 'f16' }).sized?.kvCache === 'f32' && checkModelFit(support({ f16: false }), p17, { kvCache: 'f16' }).sized?.kvCache === 'f32' && checkModelFit(support(), p17, { kvCache: 'f16' }).sized?.kvCache === 'f16')
  const q = checkModelFit(support(), p17, { maxSeqLen: 1000, kvCache: 'q8' }).sized!
  check('q8 counts its block scales (one f32 per 32 values) in kvBytes', q.kvBytes === 1000 * p17.buffers.kvLayers * 2 * (p17.buffers.kvValuesPerToken + p17.buffers.kvValuesPerToken / 8), String(q.kvBytes))
  check('maxSeqLen is read as createEngine reads it: below 1 is 1, a fraction is floored', checkModelFit(support(), p17, { maxSeqLen: 0 }).sized?.maxSeqLen === 1 && checkModelFit(support(), p17, { maxSeqLen: 4096.7 }).sized?.maxSeqLen === 4096)
  const err = (f: () => unknown): string => { try { f(); return '' } catch (e) { return `${(e as Error).name}: ${(e as Error).message}` } }
  check('maxSeqLen NaN throws a RangeError, as createEngine does', /RangeError/.test(err(() => checkModelFit(support(), p17, { maxSeqLen: NaN }))))
  check('a `need` without buffers (a hand-made one) throws when sizing is asked for, and works without it', /TypeError: .*buffers/.test(err(() => checkModelFit(support(), { largestBufferBytes: 1 }, { maxSeqLen: 4096 }))) && checkModelFit(support(), { largestBufferBytes: 1 }).fits === 'unknown')
  check("a window past the model's maxPositions is 'no' with createEngine's reason; up to it the limits decide", checkModelFit(support(), p17, { maxSeqLen: 32769 }).reason === "maxSeqLen 32769 exceeds the model's max_positions (32768)" && checkModelFit(support(), p17, { maxSeqLen: 32768 }).fits !== 'no' && checkModelFit(support(), p8, { maxSeqLen: 65536, kvCache: 'q8' }).fits !== 'no' && checkModelFit(support(), p2, { maxSeqLen: 262144, kvCache: 'q8' }).fits !== 'no')
  check('WebGPU unavailable: no, with `sized` still given', checkModelFit({ ...support({ available: false }), reason: 'no-webgpu' }, p17, { maxSeqLen: 8192 }).sized?.maxSeqLen === 8192)
}

console.log('(4) checkWebGPU with a stubbed navigator')
await (async () => {
  const desc = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const secure = Object.getOwnPropertyDescriptor(globalThis, 'isSecureContext')
  const setNav = (nav: unknown): void => void Object.defineProperty(globalThis, 'navigator', { value: nav, configurable: true, writable: true })
  const setSecure = (v: boolean | undefined): void => void (v === undefined ? delete (globalThis as { isSecureContext?: boolean }).isSecureContext : Object.defineProperty(globalThis, 'isSecureContext', { value: v, configurable: true, writable: true }))
  const fake = (o: { limits?: Partial<GPUSupportedLimits>; features?: string[]; info?: Record<string, unknown>; legacyFallback?: boolean } = {}): unknown => ({
    features: new Set(o.features ?? ['shader-f16', 'subgroups']),
    limits: { maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 4 * GiB - 4, ...o.limits },
    info: o.info ?? { vendor: 'apple', architecture: 'common-3', device: '', description: 'Apple M1' },
    ...(o.legacyFallback !== undefined ? { isFallbackAdapter: o.legacyFallback } : {}),
    requestDevice: () => { throw new Error('checkWebGPU must not create a device') },
  })
  const run = async (nav: unknown, isSecure?: boolean): Promise<WebGPUSupport | string> => {
    setNav(nav)
    setSecure(isSecure)
    try {
      return await checkWebGPU()
    } catch (e) {
      return `threw: ${(e as Error).message}`
    }
  }
  const UA = 'Mozilla/5.0 (Macintosh) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0 Safari/537.36'
  try {
    let r = await run({ userAgent: UA })
    check('no navigator.gpu: available false, no-webgpu', typeof r === 'object' && !r.available && r.reason === 'no-webgpu' && r.maxBufferSize === 0, JSON.stringify(r))
    r = await run({ userAgent: UA }, false)
    check('no navigator.gpu in an insecure context: insecure-context', typeof r === 'object' && !r.available && r.reason === 'insecure-context', JSON.stringify(r))
    r = await run(undefined)
    check('no navigator at all: no-webgpu', typeof r === 'object' && !r.available && r.reason === 'no-webgpu', JSON.stringify(r))
    r = await run({ userAgent: UA, gpu: { requestAdapter: async () => null } })
    check('requestAdapter gives null: no-adapter', typeof r === 'object' && !r.available && r.reason === 'no-adapter', JSON.stringify(r))
    r = await run({ userAgent: UA, gpu: { requestAdapter: async () => { throw new Error('boom') } } })
    check('requestAdapter rejects: no-adapter, no throw', typeof r === 'object' && !r.available && r.reason === 'no-adapter', JSON.stringify(r))
    r = await run({ userAgent: UA, gpu: { requestAdapter: () => { throw new Error('sync boom') } } })
    check('requestAdapter throws synchronously: no-adapter, no throw', typeof r === 'object' && !r.available && r.reason === 'no-adapter', JSON.stringify(r))
    let asked: unknown = null
    r = await run({ userAgent: UA, deviceMemory: 8, gpu: { requestAdapter: async (o: unknown) => ((asked = o), fake()) } })
    check('an adapter: fields read', typeof r === 'object' && r.available && r.reason === undefined && r.vendor === 'apple' && r.description === 'Apple M1' && r.f16 && r.subgroups && !r.isFallback && !r.webkit && r.maxBufferSize === 4 * GiB && r.deviceMemoryGB === 8, JSON.stringify(r))
    check('asks with powerPreference high-performance by default, as createEngine', JSON.stringify(asked) === JSON.stringify({ powerPreference: 'high-performance' }), JSON.stringify(asked))
    check('the result is plain data (structuredClone keeps it whole)', typeof r === 'object' && JSON.stringify(structuredClone(r)) === JSON.stringify(r) && !Object.values(r).some((v) => typeof v === 'object' && v !== null))
    setNav({ userAgent: UA, gpu: { requestAdapter: async (o: unknown) => ((asked = o), fake()) } })
    await checkWebGPU({ powerPreference: 'low-power' })
    check('powerPreference passes through', JSON.stringify(asked) === JSON.stringify({ powerPreference: 'low-power' }))
    r = await run({ userAgent: UA, gpu: { requestAdapter: async () => fake({ features: [], info: { vendor: '', isFallbackAdapter: true }, limits: { maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB } }) } })
    check('a fallback adapter with minimum limits', typeof r === 'object' && r.available && r.isFallback && !r.f16 && !r.subgroups && r.maxStorageBufferBindingSize === 128 * MiB && r.deviceMemoryGB === undefined, JSON.stringify(r))
    check('... and checkModelFit on it: the 27B ternary does not fit', typeof r === 'object' && checkModelFit(r, MODELS['ternary-bonsai-2-27b']).fits === 'no' && checkModelFit(r, MODELS['bonsai-1.7b']).fits === 'unknown')
    r = await run({ userAgent: UA, gpu: { requestAdapter: async () => fake({ legacyFallback: true, info: {} }) } })
    check('isFallbackAdapter on the adapter (older browsers)', typeof r === 'object' && r.available && r.isFallback, JSON.stringify(r))
    r = await run({ userAgent: 'Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15', gpu: { requestAdapter: async () => fake() } })
    check('WebKit detected from the user agent', typeof r === 'object' && r.webkit, JSON.stringify(r))
  } finally {
    if (desc) Object.defineProperty(globalThis, 'navigator', desc)
    if (secure) Object.defineProperty(globalThis, 'isSecureContext', secure)
    else delete (globalThis as { isSecureContext?: boolean }).isSecureContext
  }
})()

console.log(failures === 0 ? '\nALL WEBGPU CHECKS PASSED' : `\n${failures} WEBGPU CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
