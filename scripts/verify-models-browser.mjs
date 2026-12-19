// GPU checks for bitgpu/models (`npm run test:models:browser`; needs staged weights). Chrome by
// default; BROWSER=firefox or safari runs the same page there (scripts/lib/harness.mjs):
//
//  1. Bonsai-1.7B loaded purely from its preset: createEngine({ ...engineOptions(p) }) and
//     createChat(engine, { ...chatOptions(p) }) with the page's fetch redirecting the preset's
//     jsDelivr and Hugging Face URLs to this repo's models/ and the staged files (no download):
//     the greedy tokens equal the committed known-good ids, the chat layer answers, and every
//     request was one of the preset's URLs.
//  2. The preset numbers against what a real load allocates, for every staged model (the
//     committed manifest and aux file, the staged weights): createBuffer and requestDevice are
//     wrapped in the page, and each buffer is attributed by the line of dist/index.js that
//     created it (the weight loader's `gbuf`, the K and V cache buffers). The weight buffers must
//     total gpuBytes, the K/V buffers (created for 512 positions at load) must be 512 x
//     kvBytesPerToken, no buffer may exceed largestBufferBytes, and when the load asks for a
//     larger maxStorageBufferBindingSize than the default it must ask for exactly
//     largestBufferBytes.
//  3. The same loads at six maxSeqLen / kvCache settings against checkModelFit(support, preset,
//     { maxSeqLen, kvCache }) (0.31.0): the cache precision the engine runs, the binding it asks
//     for, its largest buffer and its first K/V buffers (q8 scales included) are what it sizes.
//
//   npm run build && node scripts/verify-models-browser.mjs
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, runInBrowser, serveRepo } from './lib/harness.mjs'

if (!existsSync(join(REPO, 'dist', 'models.js'))) { console.log('build first: npm run build'); process.exit(2) }
const staged = (tag, file) => existsSync(join(REPO, 'examples', `model-${tag}`, file))
// preset id, packing, models/ directory, staged directory, weights file
const LOADS = [
  ['bonsai-1.7b', 'Q1_0', 'bonsai-1.7b-gguf', '1.7b-gguf', 'Bonsai-1.7B-Q1_0.gguf'],
  ['bonsai-4b', 'Q1_0', 'bonsai-4b-gguf', '4b-gguf', 'Bonsai-4B-Q1_0.gguf'],
  ['bonsai-8b', 'Q1_0', 'bonsai-8b-gguf', '8b-gguf', 'Bonsai-8B-Q1_0.gguf'],
  ['ternary-bonsai-2-2b', 'PTQ1_0', 'ternary-bonsai-2-2b-ptq1_0-gguf', 't2-2b-gguf', 'Ternary-Bonsai-2-2B-PTQ1_0.gguf'],
  ['ternary-bonsai-2-2b', 'PQ2_0', 'ternary-bonsai-2-2b-gguf', 't2-2b-gguf', 'Ternary-Bonsai-2-2B-PQ2_0.gguf'],
  ['ternary-bonsai-2-4b', 'PQ2_0', 'ternary-bonsai-2-4b-gguf', 't2-4b-gguf', 'Ternary-Bonsai-2-4B-PQ2_0.gguf'],
  ['ternary-bonsai-2-9b', 'PQ2_0', 'ternary-bonsai-2-9b-gguf', 't2-9b-gguf', 'Ternary-Bonsai-2-9B-PQ2_0.gguf'],
].filter(([, , , tag, file]) => staged(tag, file))
  // MODELS=<preset id>[,<preset id>...] keeps only those loads (to run one large model on its own)
  .filter(([id]) => !process.env.MODELS || process.env.MODELS.split(',').includes(id))
  .map(([id, packing, dir, tag, file]) => ({ id, packing, dir, data: `/examples/model-${tag}/${file}` }))
// the lines of dist/index.js whose createBuffer calls make the weight buffers and the K/V buffers
const built = readFileSync(join(REPO, 'dist', 'index.js'), 'utf8').split('\n')
const lineOf = (re) => built.findIndex((l) => re.test(l)) + 1
// (JavaScriptCore runs ES modules with proper tail calls, so in Safari the frame of gbuf, whose
// body is the createBuffer call, is gone and its callers' lines show instead: count those too)
const gbufCalls = built.flatMap((l, i) => (/\bgbuf\(/.test(l) && !/const gbuf =/.test(l) ? [i + 1] : []))
const LINES = { weights: [lineOf(/const gbuf = \(len\) => device\.createBuffer\(/), ...gbufCalls], kv: [lineOf(/Kc\[li\] = device\.createBuffer\(/), lineOf(/Vc\[li\] = device\.createBuffer\(/)], kvScales: [lineOf(/Ksc\[li\] = device\.createBuffer\(/), lineOf(/Vsc\[li\] = device\.createBuffer\(/)] }
if ([...LINES.weights, ...LINES.kv, ...LINES.kvScales].some((n) => n === 0)) { console.log('dist/index.js: the weight or K/V createBuffer line was not found; update this script'); process.exit(1) }
const has17 = staged('1.7b-gguf', 'Bonsai-1.7B-Q1_0.gguf') && staged('1.7b-gguf', 'tokenizer.json')
const fx = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-1.7b-gguf', 'params.json'), 'utf8'))
const dir17 = join(REPO, 'examples', 'model-1.7b-gguf') + '/'
const srv = await serveRepo({
  pages: { '/': blankPage('models gate') },
  mounts: { '/__hub/prism-ml/Bonsai-1.7B-gguf/': dir17, '/__hub/onnx-community/Bonsai-1.7B-ONNX/': dir17 },
})

async function job({ base, has17, ids, known, loads, lines, sizings }) {
  const rows = []
  const check = (name, ok, detail = '') => rows.push([name, !!ok, String(detail)])
  const log = (s) => globalThis.__log?.(s)
  const { createEngine, checkModelFit, checkWebGPU } = await import(`${base}/dist/index.js`)
  const { createChat } = await import(`${base}/dist/chat.js`)
  const { preset, engineOptions, chatOptions } = await import(`${base}/dist/models.js`)
  try {
    if (has17) {
      log('1.7B from its preset')
      const p = preset('bonsai-1.7b')
      const asked = []
      const realFetch = globalThis.fetch
      globalThis.fetch = (input, init) => {
        const url = String(input instanceof Request ? input.url : input)
        asked.push(url)
        let local = null
        const cdn = /^https:\/\/cdn\.jsdelivr\.net\/gh\/stfurkan\/bitgpu@v[\d.]+\/models\/(.+)$/.exec(url)
        const hub = /^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/resolve\/[0-9a-f]{40}\/([\w.-]+)$/.exec(url)
        if (cdn) local = `${base}/models/${cdn[1]}`
        else if (hub) local = `${base}/__hub/${hub[1]}/${hub[2]}`
        if (!local) return Promise.reject(new TypeError(`unexpected request ${url}`))
        return realFetch(local, init)
      }
      try {
        const engine = await createEngine({ ...engineOptions(p), tune: false })
        const got = (await engine.generate(ids, { maxTokens: known.length })).tokens
        check('1.7B from engineOptions(preset): greedy tokens = the known-good ids', got.join() === known.join(), `[${got.slice(0, 10)}...]`)
        const chat = await createChat(engine, { ...chatOptions(p) })
        const r = await chat.send([{ role: 'user', content: 'What is the capital of France?' }], { maxTokens: 12 })
        check('1.7B with chatOptions(preset): the chat layer answers', /Paris/.test(r.text), JSON.stringify(r.text))
        engine.dispose()
      } finally {
        globalThis.fetch = realFetch
      }
      const want = new Set(Object.values(p.urls))
      check('every request was one of the preset\'s URLs, and all five were asked for', asked.every((u) => want.has(u)) && want.size === new Set(asked).size, asked.map((u) => u.replace(/^https:\/\/[^/]+\//, '')).join(' | '))
    }

    // ---- numbers against a real load ----
    const P = GPUDevice.prototype, origCreate = P.createBuffer
    const A = GPUAdapter.prototype, origReq = A.requestDevice
    let rec = null, limits = null
    // which line of dist/index.js called createBuffer (the frame below this wrapper)
    const caller = () => {
      const f = String(new Error().stack).split('\n').find((x) => /\/dist\/index\.js:\d+:\d+/.test(x))
      return f ? Number(/\/dist\/index\.js:(\d+):\d+/.exec(f)[1]) : 0
    }
    P.createBuffer = function (d) { if (rec) rec.push({ size: d.size, line: caller() }); return origCreate.call(this, d) }
    A.requestDevice = function (d) { limits = d?.requiredLimits ?? null; return origReq.call(this, d) }
    try {
      for (const l of loads) {
        log(`${l.id} ${l.packing}`)
        const p = preset(l.id, l.packing === 'Q1_0' || l.packing === 'PTQ1_0' ? {} : { packing: l.packing })
        if (p.packing !== l.packing) { check(`${l.id} ${l.packing}: preset`, false, p.packing); continue }
        const man = await (await fetch(`${base}/models/${l.dir}/manifest.json`)).json()
        rec = []
        limits = null
        const e = await createEngine({ manifestUrl: `${base}/models/${l.dir}/manifest.json`, auxUrl: `${base}/models/${l.dir}/${man.aux_file}`, dataUrl: `${base}${l.data}`, tune: false })
        const made = rec
        rec = null
        e.dispose()
        const weights = made.filter((b) => lines.weights.includes(b.line)).reduce((n, b) => n + b.size, 0)
        const kv = made.filter((b) => lines.kv.includes(b.line)).reduce((n, b) => n + b.size, 0)
        const biggest = Math.max(...made.map((b) => b.size))
        const bind = limits?.maxStorageBufferBindingSize
        check(`${l.id} ${l.packing}: gpuBytes = the weight buffers a load creates`, weights === p.gpuBytes, `${weights} vs ${p.gpuBytes}`)
        check(`${l.id} ${l.packing}: kvBytesPerToken x 512 = the K/V buffers at load`, kv === p.kvBytesPerToken * 512, `${kv} vs ${p.kvBytesPerToken * 512}`)
        check(`${l.id} ${l.packing}: no buffer over largestBufferBytes${bind ? ', and the load asks for exactly that binding' : ''}`, biggest <= p.largestBufferBytes && (!bind || bind === p.largestBufferBytes), `largest created ${biggest}, asked ${bind ?? 'the default (128 MiB)'}, preset ${p.largestBufferBytes}`)
        // checkModelFit's sizing (0.31.0) against real loads with other maxSeqLen / kvCache options:
        // the binding the load asks for, the largest buffer it creates, and the K/V buffers (with
        // q8 their scales) it creates for its first min(maxSeqLen, 512) positions
        const support = await checkWebGPU()
        for (const sz of sizings) {
          const fit = checkModelFit(support, p, sz)
          const z = fit.sized
          rec = []
          limits = null
          if (z.maxSeqLen > p.maxPositions) {
            // past the model's positions: createEngine refuses, with checkModelFit's reason
            let msg = ''
            try { (await createEngine({ manifestUrl: `${base}/models/${l.dir}/manifest.json`, auxUrl: `${base}/models/${l.dir}/${man.aux_file}`, dataUrl: `${base}${l.data}`, tune: false, ...sz })).dispose() } catch (e) { msg = String(e?.message ?? e) }
            rec = null
            check(`${l.id} ${l.packing} at ${JSON.stringify(sz)}: past maxPositions, checkModelFit says no with the reason createEngine refuses with`, fit.fits === 'no' && msg === `bitgpu: ${fit.reason}`, `${fit.reason} | ${msg}`)
            continue
          }
          const e2 = await createEngine({ manifestUrl: `${base}/models/${l.dir}/manifest.json`, auxUrl: `${base}/models/${l.dir}/${man.aux_file}`, dataUrl: `${base}${l.data}`, tune: false, ...sz })
          const kvMode = e2.capabilities.kvCache
          const made2 = rec
          rec = null
          e2.dispose()
          const kv2 = made2.filter((b) => lines.kv.includes(b.line) || lines.kvScales.includes(b.line)).reduce((n, b) => n + b.size, 0)
          const big2 = Math.max(...made2.map((b) => b.size))
          const bind2 = limits?.maxStorageBufferBindingSize
          const at = Math.min(z.maxSeqLen, 512)
          check(`${l.id} ${l.packing} at ${JSON.stringify(sz)}: the cache precision, the binding asked for, the largest buffer and the K/V buffers are checkModelFit's sizing`, kvMode === z.kvCache && big2 <= z.largestBufferBytes && (bind2 ? bind2 === z.largestBufferBytes : z.largestBufferBytes <= 134217728) && kv2 === (z.kvBytes / z.maxSeqLen) * at && made2.filter((b) => lines.weights.includes(b.line)).reduce((n, b) => n + b.size, 0) === p.gpuBytes, `${kvMode}, asked ${bind2 ?? 'the default'}, largest created ${big2}, sized ${z.largestBufferBytes}; K/V ${kv2} vs ${(z.kvBytes / z.maxSeqLen) * at}`)
        }
      }
    } finally {
      P.createBuffer = origCreate
      A.requestDevice = origReq
    }
  } catch (e) {
    check('unexpected error', false, String((e && e.stack) || e).slice(0, 600))
  }
  return rows
}

console.log(`bitgpu/models in ${browserName()}: ${has17 ? '1.7B from its preset, ' : '(1.7B not staged) '}${LOADS.length} staged model(s) against their presets`)
// the maxSeqLen / kvCache settings each staged model is also loaded with (0.31.0)
const SIZINGS = [{ maxSeqLen: 4096, kvCache: 'q8' }, { maxSeqLen: 16384, kvCache: 'f16' }, { maxSeqLen: 32768, kvCache: 'q8' }, { maxSeqLen: 65536, kvCache: 'f32' }, { maxSeqLen: 131072 }, { maxSeqLen: 300 }]
const out = await runInBrowser(srv, job, { base: srv.base, has17, ids: fx.ids, known: fx.known_good, loads: LOADS, lines: LINES, sizings: SIZINGS }, { timeoutMs: 30 * 60000 })
srv.close()
let failed = 0
if (out?.err) { console.log(`  [FAIL] ${out.err}`); failed++ } else for (const [name, ok, detail] of out) {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failed++
}
console.log(failed ? `\nMODELS (browser): ${failed} FAILED` : '\nMODELS (browser): PASS')
process.exit(failed ? 1 : 0)
