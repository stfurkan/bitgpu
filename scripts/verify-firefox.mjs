// Firefox smoke test (`npm run test:firefox`): the built engine in the installed Firefox, which has
// no WebDriver setup here. The page is opened with `open -a Firefox` (macOS; elsewhere the
// `firefox` binary, or FIREFOX=<binary or .app>), fetches its job from this script's server, and
// posts its logs and result back (scripts/lib/harness.mjs). Firefox is never quit; the tab it
// opened is left showing "done".
//
// What it checks, each part only when its files are staged:
//   1. hardware WebGPU: an adapter that is not a software fallback; prints its limits
//   2. the fast package gate on Bonsai-1.7B (examples/verify.html?fast=1 in a frame: forward
//      cosines, known-good greedy ids, sampler, reuse, prompt lookup, chat)
//   3. Bonsai-1.7B: greedy tokens == the committed known-good ids, decode tok/s
//   4. device loss: the device destroyed mid-decode, DeviceLostError for that call and the next,
//      a fresh engine gives the same tokens
//   5. Ternary-Bonsai-2 2B: greedy tokens == llama.cpp's (the fixture test:t2 uses), decode and
//      512-token prefill speed
//   6. one picture through bitgpu/vision on the 2B: embeddings vs numpy, 300-token encode time, a
//      reply about the picture
//   7. which of the manifests in models/ ask for a buffer over the adapter's maxBufferSize (the
//      load is refused before any weight is fetched)
//
//   npm run build && node scripts/verify-firefox.mjs
//   BROWSER=chrome node scripts/verify-firefox.mjs     the same job in Chrome, for comparison
//
// Exit codes: 0 pass, 1 a check failed, 77 skipped (no Firefox found; the automake convention for
// a skipped test), 2 not built.
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, firefoxOpener, runInBrowser, serveRepo } from './lib/harness.mjs'

if (!process.env.BROWSER) process.env.BROWSER = 'firefox'
const browser = browserName()
if (browser === 'firefox' && !firefoxOpener()) {
  console.log('SKIP: Firefox not found (looked for Firefox.app on macOS, `firefox` on PATH elsewhere; set FIREFOX=<binary or .app>)')
  process.exit(77)
}
if (!existsSync(join(REPO, 'dist', 'index.js'))) { console.log('build first: npm run build'); process.exit(2) }

const staged = (tag, ...files) => ['manifest.json', ...files].every((f) => existsSync(join(REPO, 'examples', `model-${tag}`, f)))
const fixture = (tag) => JSON.parse(readFileSync(join(REPO, 'test-fixtures', `forward-${tag}`, 'params.json'), 'utf8'))
const has17 = staged('1.7b-gguf', 'tokenizer.json')
const t2 = staged('t2-2b-gguf') ? JSON.parse(readFileSync(join(REPO, 'examples', 'model-t2-2b-gguf', 'manifest.json'), 'utf8')) : null
const visionFx = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-t2-2b-gguf', 'vision.json'), 'utf8'))
const hasVision = !!t2?.vision?.mmproj && staged('t2-2b-gguf', t2.vision.mmproj, 'tokenizer.json')
const manifests = readdirSync(join(REPO, 'models'), { withFileTypes: true }).filter((d) => d.isDirectory() && existsSync(join(REPO, 'models', d.name, 'manifest.json'))).map((d) => d.name).sort()

// Runs in the page. Each part catches its own failure so the others still run.
async function job({ has17, kg17, ids17, t2, kg2, ids2, vision, manifests }) {
  const log = (s) => globalThis.__log?.(s)
  const out = { ua: navigator.userAgent }
  const part = async (name, fn) => {
    const t0 = performance.now()
    log(`${name}...`)
    try { out[name] = await fn() } catch (e) { out[name] = { err: String((e && e.stack) || e).slice(0, 600) } }
    log(`${name} done in ${((performance.now() - t0) / 1000).toFixed(1)} s`)
  }
  await part('adapter', async () => {
    if (!navigator.gpu) return { err: 'navigator.gpu is missing' }
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!a) return { err: 'requestAdapter() returned null' }
    const i = a.info ?? {}
    const L = a.limits
    return {
      vendor: i.vendor, architecture: i.architecture, description: i.description, fallback: i.isFallbackAdapter ?? a.isFallbackAdapter ?? null,
      subgroups: a.features.has('subgroups'), f16: a.features.has('shader-f16'),
      limits: { maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize },
    }
  })
  if (out.adapter.err) return out
  const { createEngine, DeviceLostError } = await import('/dist/index.js')
  const lead = (a, b) => { let n = 0; while (n < b.length && a[n] === b[n]) n++; return n }
  if (has17) {
    await part('gate', async () => {
      const f = document.createElement('iframe')
      f.style.cssText = 'width:900px;height:400px'
      f.src = '/examples/verify.html?model=1.7b-gguf&fast=1'
      document.body.appendChild(f)
      await new Promise((r) => f.addEventListener('load', r, { once: true }))
      await new Promise((r) => setTimeout(r, 300))
      const t0 = performance.now()
      f.contentDocument.getElementById('run').click()
      let text = ''
      for (;;) {
        await new Promise((r) => setTimeout(r, 1000))
        text = f.contentDocument?.getElementById('out')?.textContent ?? ''
        if (/PACKAGE OK|REGRESSION|^ERROR:|\nERROR:/.test(text)) break
        if (performance.now() - t0 > 20 * 60000) { text += '\n(timed out after 20 minutes)'; break }
      }
      f.remove()
      await new Promise((r) => setTimeout(r, 1000)) // let the frame's engines go
      return { text, secs: (performance.now() - t0) / 1000 }
    })
    await part('dense', async () => {
      const t0 = performance.now()
      const e = await createEngine({ modelUrl: '/examples/model-1.7b-gguf' })
      const loadMs = performance.now() - t0
      const g = await e.generate(ids17, { maxTokens: kg17.length })
      e.resetCache()
      await e.generate(ids17, { maxTokens: 64 }) // warm
      e.resetCache()
      const g2 = await e.generate(ids17, { maxTokens: 128 })
      const r = { loadMs, act: e.capabilities.activation, sg: e.capabilities.useSubgroups, lead: lead(g.tokens, kg17), n: kg17.length, tps: g2.tokensPerSecond, prefillMs: g.prefillMs }
      e.dispose()
      return r
    })
    await part('lost', async () => {
      const lostOf = (p) => Promise.race([p.then(() => 'resolved', (x) => (x instanceof DeviceLostError ? 'DeviceLostError' : 'other error: ' + (x && x.message))), new Promise((r) => setTimeout(() => r('timeout'), 5000))])
      const e = await createEngine({ modelUrl: '/examples/model-1.7b-gguf', maxSeqLen: 256 })
      const want = (await e.generate(ids17, { maxTokens: 6 })).tokens
      e.resetCache()
      let nt = 0
      const inflight = await lostOf(e.generate(ids17, { maxTokens: 200, onToken: () => { if (++nt === 3) e.device.destroy() } }))
      const after = await lostOf(e.generate(ids17.slice(0, 4), { maxTokens: 2 }))
      e.dispose()
      const e2 = await createEngine({ modelUrl: '/examples/model-1.7b-gguf', maxSeqLen: 256 })
      const fresh = (await e2.generate(ids17, { maxTokens: 6 })).tokens.join() === want.join()
      e2.dispose()
      return { inflight, after, fresh }
    })
  }
  if (t2) {
    let e
    await part('ternary', async () => {
      const t0 = performance.now()
      e = await createEngine({ modelUrl: '/examples/model-t2-2b-gguf' })
      const loadMs = performance.now() - t0
      const g = await e.generate(ids2, { maxTokens: kg2.length })
      e.resetCache()
      await e.generate(ids2, { maxTokens: 64 }) // warm
      e.resetCache()
      const g2 = await e.generate(ids2, { maxTokens: 128 })
      const long = []
      let x = 12345
      for (let i = 0; i < 512; i++) { x = (x * 1103515245 + 12345) >>> 0; long.push(1000 + (x >>> 8) % 40000) }
      e.resetCache()
      const p = await e.generate(long, { maxTokens: 1 })
      e.resetCache()
      return { loadMs, act: e.capabilities.activation, sg: e.capabilities.useSubgroups, lead: lead(g.tokens, kg2), n: kg2.length, tps: g2.tokensPerSecond, prefill512Ms: p.prefillMs }
    })
    if (vision && e) {
      await part('vision', async () => {
        const { createVision } = await import('/dist/vision.js')
        const { createChat } = await import('/dist/chat.js')
        const v = await createVision(e)
        const small = await (await fetch(`/test-fixtures/vision/${vision.image}`)).blob()
        const s = await v.encode(small)
        const gold = new Float32Array((await (await fetch(`/test-fixtures/forward-t2-2b-gguf/${vision.emb}`)).arrayBuffer()).slice(8))
        let d2 = 0, n2 = 0
        for (let i = 0; i < gold.length; i++) { d2 += (s.rows[i] - gold[i]) ** 2; n2 += gold[i] ** 2 }
        const big = await (await fetch('/test-fixtures/vision/shapes-640x480.png')).blob()
        const runs = []
        for (let i = 0; i < 3; i++) { const b = await v.encode(big); runs.push({ ms: b.ms, tokens: b.tokens, slowest: b.stats.slowestMs }) }
        const chat = await createChat(e, { modelUrl: '/examples/model-t2-2b-gguf', vision: v })
        const r = await chat.send([{ role: 'user', content: [{ type: 'image', image: small }, { type: 'text', text: vision.question }] }], { maxTokens: 40 })
        v.dispose()
        return { grid: s.grid, gridWant: vision.grid, len: s.rows.length === gold.length, rel: Math.sqrt(d2 / n2), runs, text: r.text }
      })
    }
    e?.dispose()
  }
  await part('limits', async () => {
    // A model whose largest buffer is over maxBufferSize is refused before the device is
    // requested. For the others the device request is stopped here (it would go on to create
    // the weight buffers), keeping the size it asked for. Nothing fetches weights.
    const rows = []
    const real = GPUAdapter.prototype.requestDevice
    GPUAdapter.prototype.requestDevice = async function (d) { throw Object.assign(new Error('stopped at the device request'), { asked: d?.requiredLimits?.maxBufferSize ?? 0 }) }
    try {
      for (const m of manifests) {
        try {
          const x = await createEngine({ modelUrl: `/models/${m}`, fetchStream: () => new Promise(() => {}) })
          x.dispose()
          rows.push([m, 'loaded?'])
        } catch (err) {
          const msg = String(err && err.message || err)
          rows.push([m, err.asked !== undefined ? `fits (largest buffer ${err.asked ? Math.ceil(err.asked / 1048576) + ' MiB' : 'within the default 256 MiB'})` : /needs a \d+ MiB/.test(msg) ? msg.replace(/^bitgpu: /, '') : `other error: ${msg.slice(0, 200)}`])
        }
      }
    } finally { GPUAdapter.prototype.requestDevice = real }
    return rows
  })
  return out
}

const srv = await serveRepo({ pages: { '/': blankPage('firefox smoke') }, range: true })
const k17 = has17 ? fixture('1.7b-gguf') : null
const k2 = t2 ? fixture('t2-2b-gguf') : null
console.log(`===== ${browser} smoke: ${[has17 && '1.7B', t2 && '2B', hasVision && 'vision'].filter(Boolean).join(', ') || 'no models staged'} =====`)
const t0 = Date.now()
const r = await runInBrowser(srv, job, {
  has17, kg17: k17?.known_good, ids17: k17?.ids, t2: !!t2, kg2: k2?.known_good, ids2: k2?.ids,
  vision: hasVision ? visionFx : null, manifests,
}, { timeoutMs: 45 * 60000 })
srv.close()
console.log(`(${((Date.now() - t0) / 1000).toFixed(0)} s)`)

let fail = 0
const check = (name, ok, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`); if (!ok) fail++ }
const skip = (s) => console.log(`  [skip] ${s}`)
const errOf = (x) => x?.err ? `error: ${x.err.split('\n')[0]}` : ''
if (r.err) { check('the page ran and posted its result back', false, r.err); process.exit(1) }
console.log(`  ${r.ua}`)
const A = r.adapter
check('hardware WebGPU adapter (not a software fallback)', !A.err && A.fallback === false, A.err ? errOf(A) : `vendor "${A.vendor}" architecture "${A.architecture}", subgroups ${A.subgroups}, shader-f16 ${A.f16}`)
if (!A.err) console.log(`  limits: ${Object.entries(A.limits).map(([k, v]) => `${k} ${v}`).join(', ')}`)
if (!has17) skip('Bonsai-1.7B not staged with its tokenizer (npm run stage:model -- 1.7b-gguf)')
if (r.gate) {
  const text = r.gate.text ?? ''
  const fin = /(PACKAGE OK|REGRESSION)[^\n]*/.exec(text)?.[0] ?? (errOf(r.gate) || text.split('\n').filter(Boolean).slice(-2).join(' | '))
  const passes = (text.match(/\[PASS\]/g) ?? []).length, fails = (text.match(/\[FAIL\]/g) ?? []).length
  check('1.7B fast package gate (verify.html?fast=1)', /PACKAGE OK/.test(text), `${passes} passes, ${fails} failures, ${r.gate.secs?.toFixed(0)} s: ${fin}`)
  if (!/PACKAGE OK/.test(text)) console.log(text.split('\n').filter((l) => /FAIL|ERROR|REGRESSION/.test(l)).slice(0, 20).join('\n'))
  for (const l of text.split('\n').filter((l) => /^path:|^decode =|per-token breakdown|skeleton|^prefill \(TTFT|long-prompt prefill|sampled decode =/.test(l.trim()))) console.log(`    gate: ${l.trim()}`)
}
if (r.dense) {
  const d = r.dense
  check('1.7B greedy tokens == known-good ids', !d.err && d.lead === d.n, d.err ? errOf(d) : `${d.lead}/${d.n}; ${d.act} decode, subgroups ${d.sg}; load ${(d.loadMs / 1000).toFixed(1)} s, decode ${d.tps.toFixed(1)} tok/s (128 tokens)`)
}
if (r.lost) {
  const l = r.lost
  check('device destroyed mid-decode: DeviceLostError for that call and the next, a fresh engine gives the same tokens', l.inflight === 'DeviceLostError' && l.after === 'DeviceLostError' && l.fresh === true, l.err ? errOf(l) : `${l.inflight}, ${l.after}, fresh ${l.fresh}`)
}
if (!t2) skip('Ternary-Bonsai-2 2B not staged (npm run stage:model -- t2-2b-gguf)')
if (r.ternary) {
  const t = r.ternary
  check(`2B (${t2.data_file}) greedy tokens == llama.cpp`, !t.err && t.lead === t.n, t.err ? errOf(t) : `${t.lead}/${t.n}; ${t.act} decode, subgroups ${t.sg}; load ${(t.loadMs / 1000).toFixed(1)} s, decode ${t.tps.toFixed(1)} tok/s (128 tokens), prefill 512 tokens ${(t.prefill512Ms / 1000).toFixed(2)} s (${(512 / t.prefill512Ms * 1000).toFixed(0)} tok/s)`)
}
if (t2 && !hasVision) skip(`pictures: ${t2.vision?.mmproj ?? 'the vision file'} not staged beside the 2B`)
if (r.vision) {
  const v = r.vision
  if (v.err) check('picture through bitgpu/vision', false, errOf(v))
  else {
    check(`picture ${visionFx.image}: embeddings == numpy`, v.len && v.grid.join() === v.gridWant.join() && v.rel < 5e-4, `rel ${v.rel.toExponential(2)}`)
    const ms = v.runs.map((x) => x.ms)
    check('picture shapes-640x480: 300 tokens, encoded three times', v.runs.every((x) => x.tokens === 300), `${ms.map((x) => (x / 1000).toFixed(2)).join(' / ')} s, longest submission ${Math.round(Math.max(...v.runs.map((x) => x.slowest)))} ms`)
    check('a reply about the picture', /red|blue|rectangle|circle/i.test(v.text), JSON.stringify(v.text.slice(0, 100)))
  }
}
if (r.limits) {
  if (r.limits.err) check('manifests against the buffer limit', false, errOf(r.limits))
  else {
    console.log(`  manifests in models/ against maxBufferSize ${A.limits?.maxBufferSize}:`)
    for (const [m, s] of r.limits) console.log(`    ${m.padEnd(36)} ${s}`)
    check('every manifest either fits or is refused with the buffer-size message', r.limits.every(([, s]) => s.startsWith('fits') || /needs a \d+ MiB/.test(s)))
  }
}
console.log(fail ? `\n${browser.toUpperCase()} SMOKE: ${fail} FAILED` : `\n${browser.toUpperCase()} SMOKE PASS`)
process.exit(fail ? 1 : 0)
