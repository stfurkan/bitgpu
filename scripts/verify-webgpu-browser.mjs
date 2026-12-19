// Browser checks for checkWebGPU() and checkModelFit() (`npm run test:webgpu:browser`; no model
// weights needed). Chrome by default; BROWSER=firefox or safari runs the same page there
// (scripts/lib/harness.mjs):
//
//  1. The real adapter: available, not a fallback, and the features and limits a direct
//     requestAdapter() reports; the same in a module worker, whose result arrives through
//     postMessage (so it is plain data).
//  2. Every manifest in models/ against its bitgpu/models preset on this adapter: createEngine
//     on the committed manifest and aux file (the weights are never read: the device request is
//     stopped in the page) refuses exactly the presets checkModelFit calls 'no', with the same
//     message, and asks for exactly the preset's largestBufferBytes when it raises a limit.
//  3. Stubbed in the page: no navigator.gpu, a requestAdapter() that gives null, and an adapter
//     with WebGPU's minimum limits (256 MiB buffer, 128 MiB binding), where the engine's verdict
//     and checkModelFit's must again agree for all twelve presets.
//  2 and 3 also at six maxSeqLen / kvCache settings (16K to 256K positions, f32, f16, q8): the
//     engine created with those options agrees with checkModelFit(support, preset, sizing), and
//     asks for exactly the largest binding it sizes.
//
//   npm run build && node scripts/verify-webgpu-browser.mjs
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, runInBrowser, serveRepo } from './lib/harness.mjs'

if (!existsSync(join(REPO, 'dist', 'models.js'))) { console.log('build first: npm run build'); process.exit(2) }
const srv = await serveRepo({
  pages: {
    '/': blankPage('webgpu check'),
    '/__webgpu-worker.js': { type: 'text/javascript', body: "import { checkWebGPU } from '/dist/index.js'\nself.postMessage(await checkWebGPU())\n" },
  },
})

async function job({ base }) {
  const rows = []
  const check = (name, ok, detail = '') => rows.push([name, !!ok, String(detail)])
  const { checkWebGPU, checkModelFit, createEngine, GpuOutOfMemoryError } = await import(`${base}/dist/index.js`)
  const { MODELS, preset } = await import(`${base}/dist/models.js`)
  const presets = [...Object.values(MODELS), ...['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'].map((id) => preset(id, { packing: 'PQ2_0' }))]
  const dirOf = (p) => /\/models\/([^/]+)\/manifest\.json$/.exec(p.urls.manifest)[1]
  const pick = (s) => ({ available: s.available, reason: s.reason, f16: s.f16, subgroups: s.subgroups, isFallback: s.isFallback, maxBufferSize: s.maxBufferSize, maxStorageBufferBindingSize: s.maxStorageBufferBindingSize })
  // the engine's verdict on a preset: its manifest and aux load, the device request is stopped
  // (it would go on to create the weight buffers) and the limits it asked for kept
  const engineVerdict = async (p, sizing = {}) => {
    const real = GPUAdapter.prototype.requestDevice
    let asked = null
    const stop = async function (d) { asked = d?.requiredLimits ?? {}; throw new Error('stopped at the device request') }
    GPUAdapter.prototype.requestDevice = stop
    globalThis.__stopDevice = stop
    try {
      const e = await createEngine({ modelUrl: `${base}/models/${dirOf(p)}`, fetchStream: () => new Promise(() => {}), tune: false, ...sizing })
      e.dispose()
      return { other: 'loaded' }
    } catch (err) {
      if (asked) return { asked }
      if (err instanceof GpuOutOfMemoryError) return { refused: err.message }
      return { other: String(err?.message ?? err).slice(0, 200) }
    } finally {
      GPUAdapter.prototype.requestDevice = real
      delete globalThis.__stopDevice
    }
  }
  // with `sizings`, each preset is also loaded (up to the device request) with those maxSeqLen /
  // kvCache options and compared with checkModelFit(s, p, sizing) (0.31.0)
  const agree = async (s, label, sizings = [null]) => {
    const bad = []
    let n = 0, total = 0
    for (const sz of sizings)
      for (const p of presets) {
        total++
        const fit = sz ? checkModelFit(s, p, sz) : checkModelFit(s, p)
        const largest = sz ? fit.sized.largestBufferBytes : p.largestBufferBytes
        if (sz && sz.maxSeqLen > p.maxPositions) {
          // createEngine refuses such a window after its device request (with real weight buffers
          // made by then: not done here; test:models:browser does it for the staged models): when
          // the device request is refused first, the same verdict as any other; else the
          // manifest's max_positions must be the preset's, and the verdict 'no' with that reason
          const v = await engineVerdict(p, sz)
          const man = await (await fetch(`${base}/models/${dirOf(p)}/manifest.json`)).json()
          const ok = v.refused !== undefined
            ? fit.fits === 'no' && fit.reason === v.refused
            : v.asked !== undefined && man.arch.max_positions === p.maxPositions && fit.fits === 'no' && fit.reason === `maxSeqLen ${sz.maxSeqLen} exceeds the model's max_positions (${p.maxPositions})`
          if (ok) n++
          else bad.push(`${p.id}/${p.packing} ${JSON.stringify(sz)}: engine ${JSON.stringify(v)}, ${JSON.stringify(fit)}, max_positions ${man.arch.max_positions}`)
          continue
        }
        const v = await engineVerdict(p, sz ?? {})
        const raised = v.asked ? Math.max(v.asked.maxStorageBufferBindingSize ?? 0, v.asked.maxBufferSize ?? 0) : 0
        const ok = v.refused !== undefined
          ? fit.fits === 'no' && fit.reason === v.refused
          : v.asked !== undefined && fit.fits !== 'no' && (raised === 0 ? largest <= 134217728 : raised === largest)
        if (ok) n++
        else bad.push(`${p.id}/${p.packing}${sz ? ` ${JSON.stringify(sz)}` : ''}: engine ${JSON.stringify(v)}, checkModelFit ${JSON.stringify(fit)}, largest ${largest}`)
      }
    check(`${label}: the engine refuses exactly the ${sizings[0] ? 'loads' : 'presets'} checkModelFit calls 'no'${sizings[0] ? ` (${sizings.length} maxSeqLen / kvCache settings)` : ''}, and asks for the binding it sizes (${n}/${total} agree)`, n === total, bad.slice(0, 3).join('; '))
  }
  const SIZINGS = [{ maxSeqLen: 16384, kvCache: 'q8' }, { maxSeqLen: 32768, kvCache: 'f32' }, { maxSeqLen: 32768, kvCache: 'f16' }, { maxSeqLen: 65536, kvCache: 'q8' }, { maxSeqLen: 131072, kvCache: 'f16' }, { maxSeqLen: 262144, kvCache: 'q8' }]

  // 1. the real adapter, in the page and in a worker
  const s = await checkWebGPU()
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  const info = a?.info ?? {}
  check('page: available, not a fallback adapter', s.available && s.reason === undefined && s.isFallback === false, JSON.stringify(pick(s)))
  check('page: features and limits == requestAdapter()', a && s.f16 === a.features.has('shader-f16') && s.subgroups === a.features.has('subgroups') && s.maxBufferSize === a.limits.maxBufferSize && s.maxStorageBufferBindingSize === a.limits.maxStorageBufferBindingSize && (s.vendor ?? '') === (info.vendor ?? ''), `vendor "${s.vendor}" architecture "${s.architecture}", deviceMemoryGB ${s.deviceMemoryGB}`)
  check('page: deviceMemoryGB == navigator.deviceMemory', s.deviceMemoryGB === navigator.deviceMemory, `${s.deviceMemoryGB} vs ${navigator.deviceMemory}`)
  const w = await new Promise((resolve) => {
    const wk = new Worker(`${base}/__webgpu-worker.js`, { type: 'module' })
    const t = setTimeout(() => resolve({ err: 'no answer from the worker in 20 s' }), 20000)
    wk.onmessage = (ev) => { clearTimeout(t); wk.terminate(); resolve(ev.data) }
    wk.onerror = (ev) => { clearTimeout(t); wk.terminate(); resolve({ err: ev.message || 'worker error' }) }
  })
  check('worker: the same reading, delivered through postMessage', !w.err && JSON.stringify(pick(w)) === JSON.stringify(pick(s)), w.err ?? JSON.stringify(pick(w)))
  await agree(s, 'this adapter')
  await agree(s, 'this adapter, sized', SIZINGS)
  for (const id of ['bonsai-1.7b', 'ternary-bonsai-2-27b']) globalThis.__log?.(`${id}: ${JSON.stringify(checkModelFit(s, MODELS[id]))}`)

  // 2. stubs: no navigator.gpu, no adapter, minimum limits
  {
    Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
    let r
    try { r = await checkWebGPU() } catch (e) { r = { threw: String(e) } } finally { delete navigator.gpu }
    check('stub, no navigator.gpu: available false, no-webgpu, no throw', r.available === false && r.reason === 'no-webgpu' && navigator.gpu !== undefined, JSON.stringify(r))
    check('... and checkModelFit says no', checkModelFit(r, MODELS['bonsai-1.7b']).fits === 'no')
  }
  {
    Object.defineProperty(navigator.gpu, 'requestAdapter', { value: async () => null, configurable: true })
    let r
    try { r = await checkWebGPU() } catch (e) { r = { threw: String(e) } } finally { delete navigator.gpu.requestAdapter }
    check('stub, requestAdapter() gives null: available false, no-adapter', r.available === false && r.reason === 'no-adapter', JSON.stringify(r))
  }
  {
    // the real adapter seen through minimum limits; requestDevice goes through the stop in agree()
    const MIN = { maxBufferSize: 268435456, maxStorageBufferBindingSize: 134217728 }
    // (held for the whole block: WebKit may drop the wrapper object navigator.gpu returns, the
    // stub with it, when nothing references it, and give the engine a fresh one without it)
    const gpu = navigator.gpu
    globalThis.__gpuHeld = gpu
    Object.defineProperty(gpu, 'requestAdapter', {
      configurable: true,
      value: async (o) => {
        const ad = await GPU.prototype.requestAdapter.call(navigator.gpu, o)
        return { features: ad.features, info: ad.info, limits: new Proxy(ad.limits, { get: (t, k) => (k in MIN ? MIN[k] : t[k]) }), requestDevice: (d) => globalThis.__stopDevice(d) }
      },
    })
    try {
      const r = await checkWebGPU()
      check('stub, minimum limits: read as such', r.available && r.maxBufferSize === MIN.maxBufferSize && r.maxStorageBufferBindingSize === MIN.maxStorageBufferBindingSize, JSON.stringify(pick(r)))
      check('... the 1.7B is not refused, the 27B ternary is', checkModelFit(r, MODELS['bonsai-1.7b']).fits !== 'no' && checkModelFit(r, MODELS['ternary-bonsai-2-27b']).fits === 'no')
      await agree(r, 'minimum limits')
      await agree(r, 'minimum limits, sized', SIZINGS)
      check('... and the stub held throughout (the engine saw the minimum limits)', navigator.gpu === gpu, navigator.gpu === gpu ? '' : 'navigator.gpu is another object now')
    } finally { delete gpu.requestAdapter; delete globalThis.__gpuHeld }
  }
  return rows
}
console.log(`===== checkWebGPU / checkModelFit in ${browserName()} =====`)
const r = await runInBrowser(srv, job, { base: srv.base }, { timeoutMs: 10 * 60000 })
srv.close()
let fail = 0
if (!Array.isArray(r)) {
  console.log(`  [FAIL] the page ran  ${r?.err ?? JSON.stringify(r)}`)
  fail++
} else
  for (const [name, ok, detail] of r) {
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`)
    if (!ok) fail++
  }
console.log(fail ? `\nWEBGPU CHECK: ${fail} FAILED` : '\nWEBGPU CHECK PASS')
process.exit(fail ? 1 : 0)
