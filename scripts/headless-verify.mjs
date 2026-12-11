// Headless driver for the bitgpu verify.html gate: serves the repo root itself (no manual
// http.server step), launches system Chrome with WebGPU, clicks Run, waits for the final
// PACKAGE OK / REGRESSION marker, prints the transcript.
//
//   node scripts/headless-verify.mjs [url]
//
// With no url argument, runs the gate once per locally staged model (examples/model-<tag>)
// that has a matching test-fixtures/forward-<tag>, plus one no-subgroup fallback run
// (?nosg=1) on the baseline model ("1.7b-gguf"), so the workgroup-reduction path (Firefox
// and older adapters) is release-gated too. Set NOSG=all to add the fallback run to every
// planned model (use before releases that touch the _wg kernels or dispatch/geometry code).
// Exits non-zero unless every run prints PACKAGE OK. PLAN=1 prints the planned runs and
// exits (driver self-check).
// A Ternary-Bonsai-2 model (stage-model's gate: 'ternary') is not run on the verify page: this
// driver starts scripts/verify-t2.mjs for it and counts its exit code.
// MODELS=<tag>,<tag> limits the plan to those tags (the model-gate workflow runs one tag per
// job; examples/model-<tag> for the known tags can be created with scripts/stage-model.mjs).
//
// With a url argument, that single URL is run against whatever server it points at
// (no server is started).
import { existsSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { spawnSync } from 'node:child_process'
import { MODELS } from './stage-model.mjs'
import { REPO as root, launchChrome, serveRepo } from './lib/harness.mjs'

const BASELINE = '1.7b-gguf' // verify.html's default model; also gets the no-subgroup run

let urls
let server = null
if (process.argv[2]) {
  urls = [process.argv[2]]
} else {
  server = await serveRepo()
  const BASE = `${server.base}/examples/verify.html`
  const nosgAll = process.env.NOSG === 'all'
  const only = process.env.MODELS ? new Set(process.env.MODELS.split(',').map((t) => t.trim()).filter(Boolean)) : null
  urls = []
  for (const d of readdirSync(join(root, 'examples'), { withFileTypes: true })) {
    const m = d.name.match(/^model-(.+)$/)
    if (m && m[1].startsWith('synth')) {
      console.log(`[skip] examples/${d.name}: synthetic fixture - covered by its dedicated gate (npm run verify:hybrid), not the dense plan`)
      continue
    }
    if (!m) continue
    if (only && !only.has(m[1])) continue
    if (!existsSync(join(root, 'examples', d.name, 'manifest.json'))) continue
    if (!existsSync(join(root, `test-fixtures/forward-${m[1]}/params.json`))) {
      console.log(`[skip] examples/${d.name}: no test-fixtures/forward-${m[1]}`)
      continue
    }
    // A Ternary-Bonsai-2 model has its own gate (numpy + llama.cpp references), not the dense page.
    if (MODELS[m[1]]?.gate === 'ternary') {
      urls.push(`t2:${m[1]}`)
      continue
    }
    // every dense model twice: the default (integer decode) and the float kernels (?act=f32).
    // GATE_ACT=int8 or f32 runs one of the two (the model-gate workflow gives each its own job).
    const acts = [['int8', ''], ['f32', '&act=f32']].filter(([a]) => !process.env.GATE_ACT || process.env.GATE_ACT === a)
    for (const [, q] of acts) urls.push(`${BASE}?model=${encodeURIComponent(m[1])}${q}`)
    // release-gate the no-subgroup fallback path on the baseline model (all models with NOSG=all)
    if (m[1] === BASELINE || nosgAll) for (const [, q] of acts) urls.push(`${BASE}?model=${encodeURIComponent(m[1])}&nosg=1${q}`)
  }
  if (only) {
    // An explicit list must run in full: a tag that is not staged is an error, not a skip.
    const planned = new Set(urls.map((u) => (u.startsWith('t2:') ? u.slice(3) : new URL(u).searchParams.get('model'))))
    const missing = [...only].filter((t) => !planned.has(t))
    if (missing.length) {
      console.error(`MODELS names ${missing.join(', ')} but no gate run was planned for it (not staged, or no fixtures)`)
      process.exit(2)
    }
  } else if (!existsSync(join(root, `examples/model-${BASELINE}/manifest.json`)))
    console.log(`[skip] examples/model-${BASELINE} not staged: the baseline 1.7B gate (and the nosg fallback run) WILL NOT RUN`)
  if (urls.length === 0) {
    console.error('no staged models found (examples/model-<tag>)')
    process.exit(2)
  }
  if (process.env.FAST === '1') {
    // Development iteration: ONE run - the baseline model, subgroup path, core sections only
    // (?fast=1 skips the KV-mode/snapshot/sinks sections). Not a release gate.
    urls = [`${BASE}?fast=1`]
  }
  if (process.env.PLAN === '1') {
    console.log(urls.map((u) => u.replace(/^.*verify\.html/, 'verify.html')).join('\n'))
    server.close()
    process.exit(0)
  }
}

const browser = await launchChrome()
let allOk = true
try {
  for (const url of urls) {
    console.log(`\n===== ${url} =====`)
    if (url.startsWith('t2:')) {
      // its own driver and browser; it prints its checks and exits non-zero on any failure
      const r = spawnSync(process.execPath, [join(root, 'scripts', 'verify-t2.mjs'), url.slice(3)], { stdio: 'inherit' })
      if (r.status !== 0) allOk = false
      continue
    }
    const page = await browser.newPage()
    page.on('pageerror', (e) => console.log('[pageerror]', e.message))
    // A WebGPU validation error (e.g. a binding over the negotiated limit) does not throw: the
    // engine logs it and the kernel is skipped. Any such message fails the run.
    let gpuErrors = 0
    page.on('console', (m) => {
      if (!m.text().includes('uncaptured WebGPU error')) return
      if (gpuErrors++ < 5) console.log('[gpu error]', m.text())
    })
    await page.goto(url, { waitUntil: 'load', timeout: 30000 })
    const gpu = await page.evaluate(async () => {
      if (!navigator.gpu) return 'NO navigator.gpu'
      const a = await navigator.gpu.requestAdapter()
      if (!a) return 'NO adapter'
      const i = a.info ?? {}
      return `adapter: ${i.vendor ?? '?'} ${i.architecture ?? '?'} sgMax=${i.subgroupMaxSize ?? '?'}`
    })
    console.log('[gpu]', gpu)
    if (gpu.startsWith('NO')) process.exit(2)
    await page.click('#run')
    try {
      await page.waitForFunction(
        () => /PACKAGE OK|REGRESSION|^ERROR:|\nERROR:/.test(document.getElementById('out').textContent),
        undefined,
        { timeout: 2700000, polling: 1000 },
      )
    } catch (e) {
      // Timeout: dump the partial transcript so the stall point is visible, then fail the gate.
      const partial = await page.evaluate(() => document.getElementById('out').textContent).catch(() => '(page unresponsive)')
      console.log(`TIMED OUT after 2700s; partial transcript:\n${partial}`)
      allOk = false
      await page.close()
      continue
    }
    const transcript = await page.evaluate(() => document.getElementById('out').textContent)
    console.log(transcript)
    if (!/PACKAGE OK/.test(transcript)) allOk = false
    if (gpuErrors) {
      console.log(`${gpuErrors} WebGPU validation error(s) during the run`)
      allOk = false
    }
    await page.close()
  }
} finally {
  await browser.close()
  server?.close()
}
if (!allOk) {
  console.error('\nGATE FAILED: at least one model did not print PACKAGE OK')
  process.exit(1)
}
