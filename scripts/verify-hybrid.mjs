// End-to-end gate for the qwen3_5 hybrid backbone: load the tiny synthetic 1-bit model through the
// built engine, run forward(), and compare every stage (embed/layer0/finalnorm/logits) to the numpy
// golden. Stage it first: `python tools/gen-synth-qwen35.py && npm run build` (== npm run test:hybrid).
// Needs system Chrome + WebGPU (a local GPU gate, like verify:headless).
//
//   node scripts/verify-hybrid.mjs --write-unfused-ref <dist>   writes UNFUSED_REF (below) from
//                                                               the build in <dist>, then exits
import { chromium } from 'playwright-core'
import { readFileSync, existsSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join, dirname, extname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:http'

const REPO = join(dirname(fileURLToPath(import.meta.url)), '..')
const MODEL = join(REPO, 'examples', 'model-synth-qwen35')
const FX = join(REPO, 'test-fixtures', 'forward-synth-qwen35')
// The 1-bit hybrid's projections of one input run fused (one integer dispatch for gate|up with
// the SwiGLU, q|k|v, in_qkv|z) since 0.29. This file holds what 0.28, which ran them one at a
// time, computed on the synthetic model: SHA-256 of the logits of each scenario in
// unfusedScenarios, and the tokens. Written on one device and browser (its `device`), it is
// compared bit for bit there and skipped elsewhere; recipe in docs/development.md.
const UNFUSED_REF = join(FX, 'unfused-0.28.json')
const WRITE_REF = process.argv.includes('--write-unfused-ref') ? resolve(process.argv[process.argv.indexOf('--write-unfused-ref') + 1] ?? '') : null
if (!existsSync(join(MODEL, 'manifest.json'))) { console.log('stage the model first: python tools/gen-synth-qwen35.py'); process.exit(1) }
if (!existsSync(join(WRITE_REF ?? join(REPO, 'dist'), 'index.js'))) { console.log(WRITE_REF ? `no build in ${WRITE_REF}` : 'build first: npm run build'); process.exit(1) }
const CT = { '.js': 'text/javascript', '.json': 'application/json', '.bin': 'application/octet-stream', '.map': 'application/json' }

const server = createServer((req, res) => {
  try {
    const p = decodeURIComponent(req.url.split('?')[0])
    if (p === '/') { res.setHeader('content-type', 'text/html'); return res.end('<!doctype html><title>h</title>') }
    const body = WRITE_REF && p.startsWith('/ref-dist/') ? readFileSync(join(WRITE_REF, p.slice('/ref-dist/'.length))) : readFileSync(join(REPO, p))
    res.setHeader('content-type', CT[extname(p)] || 'application/octet-stream')
    res.end(body)
  } catch { res.statusCode = 404; res.end('nf') }
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const port = server.address().port
const params = JSON.parse(readFileSync(join(FX, 'params.json'), 'utf8'))
const f32 = (n) => new Float32Array(readFileSync(join(FX, n)).buffer.slice(0))
const golden = { embed: f32('embed.bin'), layer0: f32('layer0.bin'), finalnorm: f32('finalnorm.bin'), logits: f32('logits.bin') }

const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal'],
})
// The synthetic 1-bit hybrid through every arithmetic (float f32 and f16, integer; with and
// without subgroups): decode steps from an empty cache, prefill passes of several row counts
// (each row-count kernel: one row, the multi-row ones, the tiled one with leftover rows) and
// greedy turns. Logits are reduced to a SHA-256 of their bytes, so equal means bit for bit.
const unfusedScenarios = async ({ dist, url, ids }) => {
  const { createEngine } = await import(`${dist}/index.js`)
  const hex = async (arrs) => {
    const all = new Float32Array(arrs.reduce((n, a) => n + a.length, 0))
    let k = 0
    for (const a of arrs) { all.set(a, k); k += a.length }
    return [...new Uint8Array(await crypto.subtle.digest('SHA-256', all.buffer))].map((b) => b.toString(16).padStart(2, '0')).join('')
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  const ai = adapter.info ?? {}
  const device = [ai.vendor, ai.architecture, ai.device, ai.description, (/(Chrome|Version)\/\d+/.exec(navigator.userAgent) ?? ['?'])[0]].join('|')
  const r = {}
  for (const [tag, opts] of [['f32', { activation: 'f32' }], ['f16', { activation: 'f16' }], ['int8', {}], ['f32, no subgroups', { activation: 'f32', forceNoSubgroups: true }], ['int8, no subgroups', { forceNoSubgroups: true }]]) {
    const e = await createEngine({ modelUrl: url, tune: false, ...opts })
    const int8 = e.capabilities.activation === 'int8'
    r[`${tag}: arithmetic`] = e.capabilities.activation
    const steps = []
    for (let i = 0; i < 8; i++) steps.push((await e.debugStep(ids[i], i)).logits)
    r[`${tag}: decode steps 1-8`] = await hex(steps)
    // integer prefill rows (debugPrefill: one segment in prefill's arithmetic), else the float rows of forward()
    for (const n of [1, 2, 3, 7, 12, 64, 100, ids.length]) r[`${tag}: ${n}-row ${int8 ? 'prefill' : 'forward'}`] = await hex([int8 ? await e.debugPrefill(ids.slice(0, n)) : (await e.forward(ids.slice(0, n))).logits])
    e.resetCache()
    r[`${tag}: greedy, 4-token prompt`] = (await e.generate(ids.slice(0, 4), { maxTokens: 8 })).tokens
    e.resetCache()
    r[`${tag}: greedy, ${ids.length}-token prompt`] = (await e.generate(ids, { maxTokens: 8 })).tokens
    e.dispose()
  }
  return { device, results: r }
}
const modelHash = () => createHash('sha256').update(readFileSync(join(MODEL, 'manifest.json'))).update(readFileSync(join(MODEL, 'aux.bin'))).update(readFileSync(join(MODEL, 'data.bin'))).digest('hex')
if (WRITE_REF) {
  const page = await browser.newPage()
  page.on('pageerror', (e) => console.log('  [pageerror]', String(e)))
  await page.goto(`http://127.0.0.1:${port}/`)
  const base = `http://127.0.0.1:${port}`
  const out = await page.evaluate(unfusedScenarios, { dist: `${base}/ref-dist`, url: `${base}/examples/model-synth-qwen35`, ids: params.ids })
  await browser.close(); server.close()
  writeFileSync(UNFUSED_REF, JSON.stringify({ written: `node scripts/verify-hybrid.mjs --write-unfused-ref <dist of a build of 9f081bf (0.28.0)>`, model: modelHash(), ...out }, null, 1) + '\n')
  console.log(`wrote ${UNFUSED_REF} (${Object.keys(out.results).length} entries, ${out.device})`)
  process.exit(0)
}
let fail = 0
try {
  const page = await browser.newPage()
  if (process.env.SEG) await page.addInitScript((s) => { globalThis.__SEG = s }, Number(process.env.SEG)) // TEMP: C1 experiment knob
  page.on('pageerror', (e) => console.log('  [pageerror]', String(e)))
  await page.goto(`http://127.0.0.1:${port}/`)
  const out = await page.evaluate(async ({ base, ids }) => {
    try {
      const { createEngine } = await import(`${base}/dist/index.js`)
      const engine = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      const r = await engine.forward(ids)
      // decode gate: incremental stateful generate() must equal teacher-forced greedy via forward()
      const K = Math.max(1, Math.min(4, ids.length - 1)), N = Math.min(5, ids.length - K)
      const gen = (await engine.generate(ids.slice(0, K), { maxTokens: N })).tokens
      const seq = ids.slice(0, K), ref = []
      for (let i = 0; i < N; i++) {
        const fr = await engine.forward(seq); const V = fr.logits.length / seq.length
        const last = fr.logits.slice((seq.length - 1) * V); let am = 0
        for (let j = 1; j < V; j++) if (last[j] > last[am]) am = j
        ref.push(am); seq.push(am)
      }
      // SAMPLED-PATH decode gate: the sampled/constrained loop (generateSampledImpl) runs ONE stack()
      // per step, flipping the hybrid state ping-pong every step - the pooled bind groups must follow
      // the alternating state buffers or the recurrence silently freezes (each step re-reads the same
      // state_in; caught live on the 27B as decode stuck at the prompt-end distribution). topK:1 with a
      // tiny temperature is deterministic, so it must match the plain-greedy tokens exactly.
      const sampGen = (await engine.generate(ids.slice(0, K), { maxTokens: N, temperature: 0.01, topK: 1, seed: 1 })).tokens
      // KV-grow gate: force ensureKvCapacity past the 512-position initial cap. generate() reserves
      // capacity for the whole run upfront, so a >512-token generation grows the cache - which for the
      // hybrid grows KV ONLY for the full-attention layers (kvLayers in src/engine.ts). Re-check that
      // incremental decode still equals teacher-forced greedy ACROSS the grow boundary.
      const pad = Array.from({ length: 510 }, (_, i) => ids[i % ids.length]), GN = 8
      const growGen = (await engine.generate(pad, { maxTokens: GN })).tokens
      const gseq = pad.slice(), growRef = []
      for (let i = 0; i < GN; i++) {
        const fr = await engine.forward(gseq), Vv = fr.logits.length / gseq.length
        const last = fr.logits.slice((gseq.length - 1) * Vv)
        let am = 0; for (let j = 1; j < Vv; j++) if (last[j] > last[am]) am = j
        growRef.push(am); gseq.push(am)
      }
      // q8 KV cache for the full-attention layers: the q8 dequant read (the attn1 kernels' _kv8 forms)
      // must round-trip what copy_kv8 wrote - q8 must actually engage (not silently fall back to f32),
      // decode must still equal teacher-forced greedy, and logits stay close to f32 (one snorm8 rounding).
      const eq8 = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, kvCache: 'q8' })
      const q8mode = eq8.capabilities.kvCache
      const rq8 = await eq8.forward(ids)
      const genQ8 = (await eq8.generate(ids.slice(0, K), { maxTokens: N })).tokens
      const s2 = ids.slice(0, K), refQ8 = []
      for (let i = 0; i < N; i++) {
        const fr = await eq8.forward(s2), Vv = fr.logits.length / s2.length
        const last = fr.logits.slice((s2.length - 1) * Vv)
        let am = 0; for (let j = 1; j < Vv; j++) if (last[j] > last[am]) am = j
        refQ8.push(am); s2.push(am)
      }
      // f16 activations for hybrid decode (activation:'f16'): the projection GEMVs read f16 norm
      // outputs (matmuls accumulate + output f32); the DeltaNet recurrence stays f32. Must actually
      // engage on a shader-f16 adapter and stay greedy-exact vs f32 (one f16 rounding of the norm).
      const ef16 = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f16' })
      const af16mode = ef16.capabilities.activation
      const hasF16 = !!(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }))?.features.has('shader-f16')
      const rf16 = await ef16.forward(ids)
      const genF16 = (await ef16.generate(ids.slice(0, K), { maxTokens: N })).tokens
      const s3 = ids.slice(0, K), refF16 = []
      for (let i = 0; i < N; i++) {
        const fr = await ef16.forward(s3), Vv = fr.logits.length / s3.length
        const last = fr.logits.slice((s3.length - 1) * Vv)
        let am = 0; for (let j = 1; j < Vv; j++) if (last[j] > last[am]) am = j
        refF16.push(am); s3.push(am)
      }
      // snapshot persistence: save after turn 1, restore into a FRESH engine, continue with reuse -
      // must equal a cold full-prefill of [history, delta] then generate. Proves saveCache captured the
      // full-attention KV AND the DeltaNet recurrent/conv state, and restore + the re-fed reuse path
      // reconstruct it exactly (a linear layer keeps no KV, only its O(1) state - the real test here).
      const sp = ids.slice(0, 3), delta = [ids[1] % 256]
      const g1 = (await engine.generate(sp, { maxTokens: 6 })).tokens
      const snap = await engine.saveCache()
      const hist = [...sp, ...g1]
      const eFull = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      const snapFull = (await eFull.generate([...hist, ...delta], { maxTokens: 5 })).tokens
      // reuse-only (no snapshot): continue THIS engine (still at [sp,g1] - saveCache doesn't mutate)
      const reuseOnly = (await engine.generate(delta, { reuseCache: true, maxTokens: 5 })).tokens
      const eR = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      await eR.restoreCache(snap)
      const snapRestored = (await eR.generate(delta, { reuseCache: true, maxTokens: 5 })).tokens
      // seg-cadence equivalence: the full 256-token segment with the SUB-CHUNKED scan (current
      // default) must reproduce the 0.17-known-good 16-token-segment prefill - same recurrence
      // flush cadence by construction, so only GEMM batching rounding may differ. __SEG is the
      // engine's test hook (read per prefill call); cleared afterwards.
      globalThis.__SEG = 16
      const eSeg = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      const rSeg = await eSeg.forward(ids)
      const segGen = (await eSeg.generate(pad, { maxTokens: GN })).tokens
      globalThis.__SEG = 0
      // time-budgeted segments (the WebKit path, forced here through its test hook, which the
      // engine reads per call - so one engine serves both): a tiny budget drops every segment
      // after the probe to ONE token (under the 16-token recurrence cadence, as a model too slow
      // for 16 tokens would need) and decodes one step per submission; a huge one grows
      // probe -> 4x -> full. Both must continue the 510-token prompt exactly like the default
      // single-size prefill, and the segment log must show the sizes really were those.
      const budGen = [], budSegs = []
      for (const ms of [1e-6, 1e9]) {
        globalThis.__SEG_BUDGET_MS = ms
        globalThis.__SEG_LOG = []
        budGen.push((await eSeg.generate(pad, { maxTokens: GN })).tokens)
        budSegs.push(globalThis.__SEG_LOG.map((x) => x[0]))
      }
      delete globalThis.__SEG_BUDGET_MS
      delete globalThis.__SEG_LOG
      // 0.19.1 regressions:
      // (a) prefill()+reuse == cold: prefill() must feed all-but-last so the reuse re-feed applies
      //     the last token to the DeltaNet recurrence exactly ONCE (it used to apply twice).
      const eP = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      await eP.prefill([...hist])
      const prefillReuse = (await eP.generate(delta, { reuseCache: true, maxTokens: 5 })).tokens
      // (b) promptLookup on the hybrid: 'auto' silently skips speculation, explicit throws.
      const eAuto = await createEngine({ modelUrl: `${base}/examples/model-synth-qwen35`, activation: 'f32' })
      const rAuto = await eAuto.generate(ids.slice(0, K), { maxTokens: N, promptLookup: 'auto' })
      const pldAutoGen = rAuto.tokens
      const pldAutoSkipped = rAuto.speculation === undefined
      let pldExplicitThrew = false
      try { await eAuto.generate([ids[0]], { maxTokens: 2, promptLookup: true }) } catch { pldExplicitThrew = true }
      return { ok: true, hasF16, budGen, budSegs, prefillReuse, pldAutoGen, pldAutoSkipped, pldExplicitThrew, embed: [...r.embed], layer0: [...r.layer0], finalnorm: [...r.finalnorm], logits: [...r.logits], gen, ref, sampGen, growGen, growRef, q8mode, q8logits: [...rq8.logits], genQ8, refQ8, af16mode, af16logits: [...rf16.logits], genF16, refF16, snapFull, snapRestored, reuseOnly, snapBytes: snap.data.byteLength, seg16logits: [...rSeg.logits], segGen }
    } catch (e) { return { ok: false, err: String((e && e.stack) || e) } }
  }, { base: `http://127.0.0.1:${port}`, ids: params.ids })
  if (!out.ok) { console.log('ENGINE ERROR:', out.err); process.exit(1) }
  const cmp = (name, a, b) => {
    let mad = 0, dot = 0, na = 0, nb = 0
    for (let i = 0; i < b.length; i++) { mad = Math.max(mad, Math.abs(a[i] - b[i])); dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
    const cos = dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9)
    const ok = mad < 5e-3 && cos > 0.9999
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name.padEnd(11)} max|Δ|=${mad.toExponential(2)} cos=${cos.toFixed(6)}`)
    if (!ok) fail++
  }
  cmp('embed', out.embed, golden.embed)
  cmp('layer0', out.layer0, golden.layer0)
  cmp('finalnorm', out.finalnorm, golden.finalnorm)
  cmp('logits', out.logits, golden.logits)
  const V = params.vocab, last = out.logits.slice((params.S - 1) * V)
  const myArg = last.indexOf(Math.max(...last))
  console.log(`  argmax(last): engine=${myArg} golden=${params.argmax_last} ${myArg === params.argmax_last ? 'MATCH' : 'MISMATCH'}`)
  if (myArg !== params.argmax_last) fail++
  // decode == prefill: stateful incremental decode must equal teacher-forced greedy
  const decOk = JSON.stringify(out.gen) === JSON.stringify(out.ref)
  console.log(`  [${decOk ? 'PASS' : 'FAIL'}] decode==prefill  gen=${JSON.stringify(out.gen)} ref=${JSON.stringify(out.ref)}`)
  if (!decOk) fail++
  const sampOk = JSON.stringify(out.sampGen) === JSON.stringify(out.gen)
  console.log(`  [${sampOk ? 'PASS' : 'FAIL'}] sampled-path decode == plain greedy (state ping-pong under pooled bind groups)  samp=${JSON.stringify(out.sampGen)}`)
  if (!sampOk) fail++
  const growOk = JSON.stringify(out.growGen) === JSON.stringify(out.growRef)
  console.log(`  [${growOk ? 'PASS' : 'FAIL'}] decode==prefill across KV grow (>512)  gen=${JSON.stringify(out.growGen)} ref=${JSON.stringify(out.growRef)}`)
  if (!growOk) fail++
  // q8 KV cache for the hybrid full-attention layers
  const q8on = out.q8mode === 'q8'
  console.log(`  [${q8on ? 'PASS' : 'FAIL'}] q8 KV engaged for hybrid (capabilities.kvCache=${out.q8mode})`)
  if (!q8on) fail++
  let q8mad = 0, q8dot = 0, q8na = 0, q8nb = 0
  for (let i = 0; i < golden.logits.length; i++) { q8mad = Math.max(q8mad, Math.abs(out.q8logits[i] - golden.logits[i])); q8dot += out.q8logits[i] * golden.logits[i]; q8na += out.q8logits[i] ** 2; q8nb += golden.logits[i] ** 2 }
  const q8cos = q8dot / (Math.sqrt(q8na) * Math.sqrt(q8nb) + 1e-9)
  const q8cosOk = q8cos > 0.99
  console.log(`  [${q8cosOk ? 'PASS' : 'FAIL'}] q8 logits vs f32 golden  cos=${q8cos.toFixed(6)} max|Δ|=${q8mad.toExponential(2)} (q8 is lossy; want cos>0.99)`)
  if (!q8cosOk) fail++
  const q8decOk = JSON.stringify(out.genQ8) === JSON.stringify(out.refQ8)
  console.log(`  [${q8decOk ? 'PASS' : 'FAIL'}] q8 decode==prefill  gen=${JSON.stringify(out.genQ8)} ref=${JSON.stringify(out.refQ8)}`)
  if (!q8decOk) fail++
  // f16 activations for the hybrid decode
  // (an adapter without shader-f16, NVIDIA under Chrome's Vulkan backend for one, runs f32: the
  // two checks below then compare f32 with f32)
  const af16on = out.af16mode === 'f16'
  if (!out.hasF16 && out.af16mode === 'f32') console.log('  [skip] f16 activations for hybrid: no shader-f16 on this adapter, the engine fell back to f32')
  else {
    console.log(`  [${af16on ? 'PASS' : 'FAIL'}] f16 activations engaged for hybrid (capabilities.activation=${out.af16mode})`)
    if (!af16on) fail++
  }
  let afmad = 0, afdot = 0, afna = 0, afnb = 0, afArg = 0, gArg = 0
  for (let i = 0; i < golden.logits.length; i++) { afmad = Math.max(afmad, Math.abs(out.af16logits[i] - golden.logits[i])); afdot += out.af16logits[i] * golden.logits[i]; afna += out.af16logits[i] ** 2; afnb += golden.logits[i] ** 2; if (out.af16logits[i] > out.af16logits[afArg]) afArg = i; if (golden.logits[i] > golden.logits[gArg]) gArg = i }
  const afcos = afdot / (Math.sqrt(afna) * Math.sqrt(afnb) + 1e-9), afArgOk = afArg === gArg
  console.log(`  [${afcos > 0.99 && afArgOk ? 'PASS' : 'FAIL'}] f16-act logits vs f32 golden  cos=${afcos.toFixed(6)} max|Δ|=${afmad.toExponential(2)} argmax ${afArg}${afArgOk ? '==' : '!='}${gArg} (greedy-exact)`)
  if (!(afcos > 0.99 && afArgOk)) fail++
  const af16decOk = JSON.stringify(out.genF16) === JSON.stringify(out.refF16)
  console.log(`  [${af16decOk ? 'PASS' : 'FAIL'}] f16-act decode==prefill  gen=${JSON.stringify(out.genF16)} ref=${JSON.stringify(out.refF16)}`)
  if (!af16decOk) fail++
  const reuseOk = JSON.stringify(out.reuseOnly) === JSON.stringify(out.snapFull)
  console.log(`  [${reuseOk ? 'PASS' : 'FAIL'}] reuseCache continue == cold full-prefill  reuse=${JSON.stringify(out.reuseOnly)} full=${JSON.stringify(out.snapFull)}`)
  if (!reuseOk) fail++
  const snapOk = JSON.stringify(out.snapRestored) === JSON.stringify(out.snapFull)
  console.log(`  [${snapOk ? 'PASS' : 'FAIL'}] snapshot restore+continue == cold full-prefill  restored=${JSON.stringify(out.snapRestored)} full=${JSON.stringify(out.snapFull)} (${out.snapBytes}B)`)
  const pfrOk = JSON.stringify(out.prefillReuse) === JSON.stringify(out.snapFull)
  if (!pfrOk) fail++
  console.log(`  [${pfrOk ? 'PASS' : 'FAIL'}] prefill()+reuse == cold full-prefill (single recurrence feed)  pr=${JSON.stringify(out.prefillReuse)} full=${JSON.stringify(out.snapFull)}`)
  const pldOk = JSON.stringify(out.pldAutoGen) === JSON.stringify(out.gen) && out.pldAutoSkipped && out.pldExplicitThrew
  if (!pldOk) fail++
  console.log(`  [${pldOk ? 'PASS' : 'FAIL'}] promptLookup gates on hybrid: auto skips (tokens identical, no spec), explicit throws  skipped=${out.pldAutoSkipped} threw=${out.pldExplicitThrew}`)
  if (!snapOk) fail++
  // seg-256 sub-chunked scan vs the 0.17-known-good seg-16 cadence (direct A/B, not vs golden)
  let sgmad = 0, sgdot = 0, sgna = 0, sgnb = 0
  for (let i = 0; i < out.logits.length; i++) { sgmad = Math.max(sgmad, Math.abs(out.seg16logits[i] - out.logits[i])); sgdot += out.seg16logits[i] * out.logits[i]; sgna += out.seg16logits[i] ** 2; sgnb += out.logits[i] ** 2 }
  const sgcos = sgdot / (Math.sqrt(sgna) * Math.sqrt(sgnb) + 1e-9)
  const segGenOk = JSON.stringify(out.segGen) === JSON.stringify(out.growGen)
  const segOk = sgmad < 5e-3 && sgcos > 0.9999 && segGenOk
  console.log(`  [${segOk ? 'PASS' : 'FAIL'}] seg-256 sub-chunked == seg-16 cadence  logits cos=${sgcos.toFixed(6)} max|Δ|=${sgmad.toExponential(2)}, 510-tok continuation ${segGenOk ? 'identical' : `DIFFERS seg16=${JSON.stringify(out.segGen)} vs ${JSON.stringify(out.growGen)}`}`)
  const budOk = out.budGen.every((g) => JSON.stringify(g) === JSON.stringify(out.growGen))
  console.log(`  [${budOk ? 'PASS' : 'FAIL'}] time-budgeted segments (min-size and growing) == default prefill  ${budOk ? '' : JSON.stringify(out.budGen)}`)
  if (!budOk) fail++
  const [tiny, huge] = out.budSegs
  const tinyOk = tiny.length > 100 && tiny[0] === 4 && tiny.slice(1).every((n) => n === 1)
  console.log(`  [${tinyOk ? 'PASS' : 'FAIL'}] tiny budget: probe of 4, then one-token segments  ${tiny.length} segments, first ${tiny.slice(0, 4).join(',')}`)
  if (!tinyOk) fail++
  const hugeOk = huge.length >= 3 && huge[0] === 4 && huge[1] === 16 && huge[2] === 64 && huge.every((n, i) => i === 0 || n >= huge[i - 1])
  console.log(`  [${hugeOk ? 'PASS' : 'FAIL'}] huge budget: segments grow 4x per step from the probe  sizes ${huge.join(',')}`)
  if (!hugeOk) fail++
  if (!segOk) fail++

  // ── the fused 1-bit projections give 0.28's bits (its projections one at a time) ──
  {
    console.log('\n===== 1-bit hybrid: fused projections vs 0.28 unfused (bit for bit) =====')
    const ref = JSON.parse(readFileSync(UNFUSED_REF, 'utf8'))
    const base = `http://127.0.0.1:${port}`
    const got = await page.evaluate(unfusedScenarios, { dist: `${base}/dist`, url: `${base}/examples/model-synth-qwen35`, ids: params.ids })
    if (ref.model !== modelHash()) { console.log(`  [FAIL] the synthetic model is not the one ${UNFUSED_REF} was written for: rewrite it (docs/development.md)`); fail++ }
    else if (got.device !== ref.device || process.env.CI) console.log(`  [skip] the reference was written on ${ref.device}; this is ${process.env.CI ? 'a CI runner' : got.device}. Bits can differ between GPUs, systems and browser versions (rewrite it locally to compare: docs/development.md)`)
    else {
      const keys = Object.keys(ref.results)
      for (const k of keys) {
        const ok = JSON.stringify(got.results[k]) === JSON.stringify(ref.results[k])
        if (!ok) { console.log(`  [FAIL] ${k}: ${JSON.stringify(got.results[k])} != ${JSON.stringify(ref.results[k])}`); fail++ }
      }
      const tags = [...new Set(keys.map((k) => k.split(':')[0]))]
      for (const t of tags) {
        const mine = keys.filter((k) => k.startsWith(`${t}:`))
        const ok = mine.every((k) => JSON.stringify(got.results[k]) === JSON.stringify(ref.results[k]))
        console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${t} (${ref.results[`${t}: arithmetic`]}): ${mine.length - 1} logits / token checks identical to 0.28`)
      }
      if (Object.keys(got.results).length !== keys.length) { console.log('  [FAIL] the scenarios differ from the reference file\'s'); fail++ }
    }
  }

  // ── Ternary-Bonsai-2 layouts ──────────────────────────────────────────────────────────────
  // Three synthetic models (tools/gen-synth-qwen35.py --variant), one per packing, between them
  // covering both Hadamard versions, one- and two-pass rotations, the value-head regroup, and
  // F32 and BF16 decay projections. The golden comes from the numpy oracle on UNROTATED weights
  // (W_f H D), so agreeing with it checks the engine's activation rotation, sign vectors,
  // embedding inverse and tied head against an independent formulation.
  //
  // The 1-bit model (the Bonsai-27B layout) runs the same checks, for its integer decode: the
  // section above is its float path (activation 'f32').
  for (const [variant, what] of [
    ['', '1-bit (the Bonsai-27B layout), no rotation, 1-bit a/b'],
    ['pq2', 'PQ2_0, Hadamard v1 (untied), block 128 (two passes), F32 a/b, gdn_v_grouped'],
    ['ptq1', 'PTQ1_0 (expanded at load), Hadamard v2 (tied head), block 256, BF16 a/b'],
    ['q2', 'Q2_0 (64 weights per scale), Hadamard v1, block 64 (one pass), F32 a/b'],
  ]) {
    const name = variant ? `synth-qwen35-${variant}` : 'synth-qwen35'
    const fx = join(REPO, 'test-fixtures', `forward-${name}`)
    if (!existsSync(join(REPO, 'examples', `model-${name}`, 'manifest.json'))) { console.log(`  [FAIL] ${name}: not staged (python tools/gen-synth-qwen35.py --variant ${variant})`); fail++; continue }
    const tp = JSON.parse(readFileSync(join(fx, 'params.json'), 'utf8'))
    const tg = (n) => new Float32Array(readFileSync(join(fx, n)).buffer.slice(0))
    const gold = { embed: tg('embed.bin'), layer0: tg('layer0.bin'), finalnorm: tg('finalnorm.bin'), logits: tg('logits.bin') }
    console.log(`\n===== ${variant ? `ternary ${variant}` : 'integer decode, 1-bit hybrid'}: ${what} =====`)
    const t = await page.evaluate(async ({ base, name, ids }) => {
      try {
        const { createEngine } = await import(`${base}/dist/index.js`)
        const url = `${base}/examples/model-${name}`
        const greedyRef = async (e, prompt, n) => { // teacher-forced greedy through forward()
          const seq = prompt.slice(), ref = []
          for (let i = 0; i < n; i++) {
            const fr = await e.forward(seq), V = fr.logits.length / seq.length
            const last = fr.logits.slice((seq.length - 1) * V)
            let am = 0; for (let j = 1; j < V; j++) if (last[j] > last[am]) am = j
            ref.push(am); seq.push(am)
          }
          return ref
        }
        const out = {}
        const engine = await createEngine({ modelUrl: url, activation: 'f32' })
        out.sg = engine.capabilities.useSubgroups
        const r = await engine.forward(ids)
        Object.assign(out, { embed: [...r.embed], layer0: [...r.layer0], finalnorm: [...r.finalnorm], logits: [...r.logits] })
        const K = 4, N = 6
        out.gen = (await engine.generate(ids.slice(0, K), { maxTokens: N })).tokens
        out.ref = await greedyRef(engine, ids.slice(0, K), N)
        out.samp = (await engine.generate(ids.slice(0, K), { maxTokens: N, temperature: 0.01, topK: 1, seed: 1 })).tokens
        // long prompt: the default (memory-bounded) segments vs pinned 16-token segments, and a
        // 510-token prompt across the KV grow boundary
        const pad = Array.from({ length: 510 }, (_, i) => ids[i % ids.length])
        out.long = (await engine.generate(pad, { maxTokens: 8 })).tokens
        out.longRef = await greedyRef(engine, pad, 8)
        globalThis.__SEG = 16
        out.long16 = (await engine.generate(pad, { maxTokens: 8 })).tokens
        delete globalThis.__SEG
        // snapshot: save, restore into a fresh engine, continue == cold full prefill
        const sp = ids.slice(0, 3), delta = [ids[1] % 256]
        const g1 = (await engine.generate(sp, { maxTokens: 6 })).tokens
        const snap = await engine.saveCache()
        const eR = await createEngine({ modelUrl: url, activation: 'f32' })
        await eR.restoreCache(snap)
        out.snapRestored = (await eR.generate(delta, { maxTokens: 5, reuseCache: true })).tokens
        eR.dispose()
        engine.resetCache()
        out.snapFull = (await engine.generate([...sp, ...g1, ...delta], { maxTokens: 5 })).tokens
        engine.dispose()
        // no-subgroup path (the _wg decode kernels)
        const eN = await createEngine({ modelUrl: url, activation: 'f32', forceNoSubgroups: true })
        out.nosgLogits = [...(await eN.forward(ids)).logits]
        out.nosgGen = (await eN.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eN.dispose()
        // q8 KV cache on the full-attention layers
        const e8 = await createEngine({ modelUrl: url, activation: 'f32', kvCache: 'q8' })
        out.q8mode = e8.capabilities.kvCache
        out.q8Gen = (await e8.generate(ids.slice(0, K), { maxTokens: N })).tokens
        out.q8Ref = await greedyRef(e8, ids.slice(0, K), N)
        e8.dispose()
        // activation 'f16' is not implemented for ternary models: it must fall back, not corrupt
        const eA = await createEngine({ modelUrl: url, activation: 'f16' })
        out.actMode = eA.capabilities.activation
        out.actGen = (await eA.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eA.dispose()
        // integer decode (activation 'int8', what a ternary model runs unless told otherwise):
        // engaged, deterministic, the same through the sampled path and without subgroups, and
        // close to the float kernels - every matmul's signal-to-noise on the same input, and the
        // logits after six teacher-forced steps
        const eI = await createEngine({ modelUrl: url })
        out.intMode = eI.capabilities.activation
        out.intGen = (await eI.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eI.resetCache()
        out.intGen2 = (await eI.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eI.resetCache()
        out.intSamp = (await eI.generate(ids.slice(0, K), { maxTokens: N, temperature: 0.01, topK: 1, seed: 1 })).tokens
        let f, q
        out.intSnr = Infinity
        for (let i = 0; i < 6; i++) f = (await eI.debugStep(ids[i], i, { pop: false })).logits
        for (let i = 0; i < 6; i++) {
          const r = await eI.debugStep(ids[i], i, { snr: true })
          q = r.logits
          for (const [, db] of r.snr) out.intSnr = Math.min(out.intSnr, db)
        }
        let dot = 0, nf = 0, nq = 0
        for (let i = 0; i < f.length; i++) { dot += f[i] * q[i]; nf += f[i] * f[i]; nq += q[i] * q[i] }
        out.intCos = dot / Math.sqrt(nf * nq)
        out.intShapes = eI.popShapes
        eI.resetCache()
        out.intGen10 = (await eI.generate(ids.slice(0, K), { maxTokens: 10 })).tokens
        eI.dispose()
        const eIN = await createEngine({ modelUrl: url, forceNoSubgroups: true })
        out.intNosg = (await eIN.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eIN.dispose()
        // the two fallbacks to the float kernels. A failed self-check at load: the engine is a
        // float engine. A step whose logit is out of range (forced here: the n-th check fails):
        // the tokens before it stand, and from that step on the run is what the float kernels
        // give for the same history - through the greedy loop (pipelined and one batch at a
        // time, so a fault lands at every place in a batch) and through the sampled path.
        // These engines prefill in float (__POP_PREFILL = false): only then is the history's
        // state the float kernels' own, which is what the reference run starts from.
        {
          const eF = await createEngine({ modelUrl: url, activation: 'f32' })
          const P = ids.slice(0, K), M = 10
          const floatFrom = async (hist, n) => { eF.resetCache(); return (await eF.generate(hist, { maxTokens: n })).tokens }
          globalThis.__POP_FAULT_LOAD = true
          const eL = await createEngine({ modelUrl: url, tune: false })
          delete globalThis.__POP_FAULT_LOAD
          out.faultLoad = [eL.capabilities.activation, (await eL.generate(P, { maxTokens: M })).tokens]
          out.faultLoadWant = ['f32', await floatFrom(P, M)]
          eL.dispose()
          globalThis.__POP_PREFILL = false
          const eIF = await createEngine({ modelUrl: url, tune: false })
          delete globalThis.__POP_PREFILL
          const intF = (await eIF.generate(P, { maxTokens: M })).tokens // integer decode over a float prefill
          eIF.dispose()
          out.faults = []
          for (const [label, go, pipe1] of [['greedy', {}, false], ['greedy, one batch at a time', {}, true], ['sampled path', { temperature: 0.01, topK: 1, seed: 1 }, false]]) {
            for (const n of [1, 2, 3, 5, 6, 8]) {
              globalThis.__POP_FAULT = n
              globalThis.__POP_PREFILL = false
              const e = await createEngine({ modelUrl: url, tune: false })
              delete globalThis.__POP_FAULT
              delete globalThis.__POP_PREFILL
              if (pipe1) globalThis.__DECODE_PIPE = 1
              const before = e.capabilities.activation
              const g = (await e.generate(P, { maxTokens: M, ...go })).tokens
              delete globalThis.__DECODE_PIPE
              // check n guards token n-1: tokens 0 .. n-2 are integer decode's, the rest float's
              const want = [...intF.slice(0, n - 1), ...(await floatFrom([...P, ...intF.slice(0, n - 1)], M - (n - 1)))]
              const ok = before === 'int8' && e.capabilities.activation === 'f32' && JSON.stringify(g) === JSON.stringify(want)
              if (!ok) out.faults.push(`${label} @${n}: ${before}->${e.capabilities.activation} ${JSON.stringify(g)} want ${JSON.stringify(want)}`)
              e.dispose()
            }
          }
          eF.dispose()
        }
        // a tuned engine (shapes timed at load, or read back) decodes the same tokens as the default shapes
        const eT = await createEngine({ modelUrl: url, tune: false })
        out.intUntuned = (await eT.generate(ids.slice(0, K), { maxTokens: N })).tokens
        eT.dispose()
        return { ok: true, ...out }
      } catch (e) { return { ok: false, error: String(e && e.stack || e) } }
    }, { base: `http://127.0.0.1:${port}`, name, ids: tp.ids })
    if (!t.ok) { console.log(`  [FAIL] ${name} threw: ${t.error}`); fail++; continue }
    const cmp = (a, b) => { let mad = 0, dot = 0, na = 0, nb = 0; for (let i = 0; i < b.length; i++) { mad = Math.max(mad, Math.abs(a[i] - b[i])); dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] } return { mad, cos: dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9) } }
    const stage = (label, got, want, tol) => { const c = cmp(got, want); const ok = got.length === want.length && c.mad < tol && c.cos > 0.9999; console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label.padEnd(11)} max|Δ|=${c.mad.toExponential(2)} cos=${c.cos.toFixed(6)}`); if (!ok) fail++ }
    const same = (label, a, b) => { const ok = JSON.stringify(a) === JSON.stringify(b); console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}  ${JSON.stringify(a)}${ok ? '' : ' != ' + JSON.stringify(b)}`); if (!ok) fail++ }
    stage('embed', t.embed, gold.embed, 1e-4) //       gathered row rotated back: D .* H(row)
    stage('layer0', t.layer0, gold.layer0, 2e-3)
    stage('finalnorm', t.finalnorm, gold.finalnorm, 2e-3)
    stage('logits', t.logits, gold.logits, 5e-3)
    let am = 0, gm = 0
    const V = tp.vocab, o = (tp.S - 1) * V
    for (let j = 1; j < V; j++) { if (t.logits[o + j] > t.logits[o + am]) am = j; if (gold.logits[o + j] > gold.logits[o + gm]) gm = j }
    same('argmax(last) == golden', am, gm)
    same('decode == prefill', t.gen, t.ref)
    same('sampled path == greedy', t.samp, t.gen)
    same('510-token prompt: decode == prefill', t.long, t.longRef)
    same('default segments == 16-token segments', t.long, t.long16)
    same('snapshot restore + continue == cold prefill', t.snapRestored, t.snapFull)
    stage('no-subgroup', t.nosgLogits, gold.logits, 5e-3)
    same('no-subgroup decode == subgroup decode', t.nosgGen, t.gen)
    same('q8 KV engaged', t.q8mode, 'q8')
    same('q8 decode == q8 prefill', t.q8Gen, t.q8Ref)
    if (variant) same("activation 'f16' falls back to f32 for ternary", [t.actMode, t.actGen], ['f32', t.gen])
    same("integer decode engaged (activation 'int8' is the default)", t.intMode, 'int8')
    same('integer decode is deterministic', t.intGen2, t.intGen)
    same('integer decode: sampled path == greedy', t.intSamp, t.intGen)
    same('integer decode: no-subgroup device == subgroup device', t.intNosg, t.intGen)
    same('integer decode: tuned kernel shapes == default shapes', t.intUntuned, t.intGen)
    same('integer decode: a failed self-check at load leaves a float engine', t.faultLoad, t.faultLoadWant)
    { const ok = t.faults.length === 0; console.log(`  [${ok ? 'PASS' : 'FAIL'}] integer decode: an out-of-range step at checks 1,2,3,5,6,8 (greedy, one batch at a time, sampled path) falls back to float from that step${ok ? '' : '\n      ' + t.faults.join('\n      ')}`); if (!ok) fail++ }
    // 35 dB here: these tiny random models (hidden 256, Hadamard blocks down to 64) quantize a little
    // worse than real ones, which are held to 38 dB by scripts/quality-int8.mjs (the 2B measures 42.7)
    const snrOk = t.intSnr >= 35, cosOk = t.intCos >= 0.999
    console.log(`  [${snrOk ? 'PASS' : 'FAIL'}] integer vs float kernel on the same input, every matmul: worst ${t.intSnr.toFixed(1)} dB (>= 35)`)
    console.log(`  [${cosOk ? 'PASS' : 'FAIL'}] integer vs float logits after 6 steps: cosine ${t.intCos.toFixed(6)} (>= 0.999)   shapes ${JSON.stringify(t.intShapes)}`)
    if (!snrOk) fail++
    if (!cosOk) fail++
  }
  // ── where a turn ends: stop tokens, maxTokens, aborts ──
  // The recurrent state must hold exactly the history minus its last token whenever a turn
  // returns, however it ended: a later reuse turn, or a snapshot, continues from it. Greedy decode
  // runs several steps per submission and pipelines submissions, so it has to rewind and replay;
  // the per-step sampled path undoes one step; a turn that stops on its first token rebuilds.
  // Every case below ends a turn some way and then requires a reuse turn to equal a cold prefill
  // of the same conversation.
  //
  // The ternary models run every case twice. With float decode ('f32') the reference is a cold
  // prefill of the same conversation, token for token. With integer decode ('int8') a decoded
  // token's state differs from a prefilled one by the int8 rounding, so the reference is the
  // plain way to reach the same point on the same kernels: the prompt decoded one batch at a
  // time up to the same number of tokens, then the same reuse turn.
  for (const [name, mode] of [['synth-qwen35', 'f32'], ['synth-qwen35', 'int8'], ...['synth-qwen35-pq2', 'synth-qwen35-ptq1', 'synth-qwen35-q2'].flatMap((n) => [[n, 'f32'], [n, 'int8']])]) {
    if (!existsSync(join(REPO, 'examples', `model-${name}`, 'manifest.json'))) { console.log(`  [FAIL] ${name}: not staged`); fail++; continue }
    console.log(`\n===== turn endings: ${name}, ${mode} decode =====`)
    const ids = JSON.parse(readFileSync(join(REPO, 'test-fixtures', `forward-${name}`, 'params.json'), 'utf8')).ids
    const t = await page.evaluate(async ({ base, name, ids, mode }) => {
      try {
        const { createEngine } = await import(`${base}/dist/index.js`)
        const url = `${base}/examples/model-${name}`
        const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b)
        const checks = []
        const int8 = mode === 'int8'
        const e = await createEngine({ modelUrl: url, activation: mode })
        if (int8 && e.capabilities.activation !== 'int8') throw new Error('integer decode did not engage')
        const prompt = ids.slice(0, 9), delta = ids.slice(2, 5)
        const N = 14
        const free = (await e.generate(prompt, { maxTokens: N })).tokens
        // the follow-up turn after `hist` = prompt + the tokens generated so far, by the reference route
        const cold = async (hist) => {
          e.resetCache()
          if (!int8) return (await e.generate([...hist, ...delta], { maxTokens: 6 })).tokens
          globalThis.__DECODE_PIPE = 1
          await e.generate(prompt, { maxTokens: hist.length - prompt.length })
          delete globalThis.__DECODE_PIPE
          return (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
        }
        const cont = async () => (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
        // unpipelined == pipelined
        globalThis.__DECODE_PIPE = 1
        e.resetCache()
        const one = (await e.generate(prompt, { maxTokens: N })).tokens
        delete globalThis.__DECODE_PIPE
        checks.push(['greedy: pipelined batches == one batch at a time', eq(one, free), JSON.stringify(free)])
        // maxTokens at every batch offset
        let bad = []
        for (let n = 1; n <= 10; n++) {
          e.resetCache()
          const g = (await e.generate(prompt, { maxTokens: n })).tokens
          if (!eq(g, free.slice(0, n)) || !eq(await cont(), await cold([...prompt, ...g]))) bad.push(n)
        }
        checks.push(['greedy: maxTokens 1..10, then reuse == cold', bad.length === 0, bad.join(',')])
        // a stop token at every position where the free run's token is new (0 = the very first token)
        for (const [label, opts] of [['greedy', {}], ['greedy, one batch at a time', { pipe1: true }], ['sampled, GPU draw (top-1)', { temperature: 0.01, topK: 1, seed: 1 }], ['sampled, CPU draw (top-1)', { temperature: 0.01, topK: 1, seed: 1, cpu: true }]]) {
          bad = []
          const tried = []
          for (let pos = 0; pos <= 10; pos++) {
            if (free.indexOf(free[pos]) !== pos) continue
            tried.push(pos)
            const { pipe1, cpu, ...go } = opts
            if (pipe1) globalThis.__DECODE_PIPE = 1
            if (cpu) globalThis.__GPU_SAMPLE = false
            e.resetCache()
            const g = (await e.generate(prompt, { maxTokens: N, stopTokens: [free[pos]], ...go })).tokens
            delete globalThis.__GPU_SAMPLE
            const c = await cont()
            delete globalThis.__DECODE_PIPE
            if (!eq(g, free.slice(0, pos)) || !eq(c, await cold([...prompt, ...g]))) bad.push(pos)
          }
          checks.push([`${label}: stop token at positions ${tried.join(',')}, then reuse == cold`, bad.length === 0 && tried.length >= 4, `failed at ${bad.join(',') || '-'}`])
        }
        // Real sampling with the draw on the GPU (sampler_draw), which runs the pipelined loop:
        // deterministic, equal to one batch at a time, and a turn cut by maxTokens or by a stop
        // token leaves the state (recurrent state, K/V, the penalty set of the next turn) that
        // the reference route reaches. The follow-up turn samples with the same options.
        {
          const SO = { temperature: 1, topK: 8, topP: 0.9, repetitionPenalty: 1.1, presencePenalty: 0.2, seed: 11 }
          const runS = async (o = {}) => { e.resetCache(); return (await e.generate(prompt, { ...SO, maxTokens: N, ...o })).tokens }
          const freeS = await runS()
          globalThis.__DECODE_PIPE = 1
          const oneS = await runS()
          delete globalThis.__DECODE_PIPE
          checks.push(['sampled, GPU draw: deterministic, pipelined batches == one batch at a time', eq(freeS, await runS()) && eq(freeS, oneS) && !eq(freeS, await runS({ seed: 12 })), JSON.stringify([freeS, oneS])])
          const contS = async () => (await e.generate(delta, { ...SO, maxTokens: 6, reuseCache: true })).tokens
          const coldS = async (hist) => {
            e.resetCache()
            if (!int8) return (await e.generate([...hist, ...delta], { ...SO, maxTokens: 6 })).tokens
            globalThis.__DECODE_PIPE = 1
            await e.generate(prompt, { ...SO, maxTokens: hist.length - prompt.length })
            delete globalThis.__DECODE_PIPE
            return (await e.generate(delta, { ...SO, maxTokens: 6, reuseCache: true })).tokens
          }
          let badS = []
          for (let n = 1; n <= 9; n++) {
            const g = await runS({ maxTokens: n })
            if (!eq(g, freeS.slice(0, n)) || !eq(await contS(), await coldS([...prompt, ...g]))) badS.push(n)
          }
          checks.push(['sampled, GPU draw: maxTokens 1..9, then a sampled reuse turn == cold', badS.length === 0, badS.join(',')])
          badS = []
          const triedS = []
          for (let pos = 0; pos <= 10; pos++) {
            if (freeS.indexOf(freeS[pos]) !== pos) continue
            triedS.push(pos)
            const g = await runS({ stopTokens: [freeS[pos]] })
            const c = await contS()
            if (!eq(g, freeS.slice(0, pos)) || !eq(c, await coldS([...prompt, ...g]))) badS.push(pos)
          }
          checks.push([`sampled, GPU draw: stop token at positions ${triedS.join(',')}, then a sampled reuse turn == cold`, badS.length === 0 && triedS.length >= 4, `failed at ${badS.join(',') || '-'}`])
        }
        // a stop on the first token of a REUSE turn (the state rebuild), then another turn
        {
          e.resetCache()
          const g1 = (await e.generate(prompt, { maxTokens: 5 })).tokens
          const next = (await e.generate(delta, { maxTokens: 3, reuseCache: true })).tokens
          e.resetCache()
          await e.generate(prompt, { maxTokens: 5 })
          const g2 = (await e.generate(delta, { maxTokens: 3, reuseCache: true, stopTokens: [next[0]] })).tokens
          const c = (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
          e.resetCache()
          let want
          if (!int8) want = (await e.generate([...prompt, ...g1, ...delta, ...delta], { maxTokens: 6 })).tokens
          else {
            // the rebuild prefills the whole conversation, the first turn's decoded tokens
            // included: the same conversation as one prefill-only turn, then the last turn
            await e.generate([...prompt, ...g1, ...delta], { maxTokens: 0 })
            want = (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
          }
          checks.push(['a reuse turn that stops on its first token, then reuse == cold', g2.length === 0 && eq(c, want), JSON.stringify([c, want])])
        }
        // aborts raised from onToken after k tokens: whatever was returned is what the state holds
        bad = []
        for (const k of [1, 2, 3, 4, 5, 6, 7, 9]) {
          for (const go of [{}, { temperature: 0.01, topK: 1, seed: 1 }]) {
            const ac = new AbortController()
            let seen = 0
            e.resetCache()
            const g = (await e.generate(prompt, { maxTokens: N, signal: ac.signal, onToken: () => { if (++seen === k) ac.abort() }, ...go })).tokens
            if (g.length < k || g.length > k + 8 || !eq(g, free.slice(0, g.length)) || !eq(await cont(), await cold([...prompt, ...g]))) bad.push(`${k}${go.seed ? 's' : ''}:${g.length}`)
          }
        }
        checks.push(['abort after 1..9 tokens (greedy and sampled path), then reuse == cold', bad.length === 0, bad.join(' ')])
        // snapshot taken after a stop-terminated turn (the state sits in a non-default set)
        {
          const pos = [3, 4, 5, 6, 7].find((q) => free.indexOf(free[q]) === q)
          e.resetCache()
          const g = (await e.generate(prompt, { maxTokens: N, stopTokens: [free[pos]] })).tokens
          const snap = await e.saveCache()
          const eR = await createEngine({ modelUrl: url, activation: mode })
          await eR.restoreCache(snap)
          const c = (await eR.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
          eR.dispose()
          checks.push(['snapshot after a stop-terminated turn: restore + continue == cold', eq(c, await cold([...prompt, ...g])), JSON.stringify(c)])
        }
        e.dispose()
        return { ok: true, checks }
      } catch (e) { return { ok: false, error: String(e && e.stack || e) } }
    }, { base: `http://127.0.0.1:${port}`, name, ids, mode })
    if (!t.ok) { console.log(`  [FAIL] ${name} threw: ${t.error}`); fail++; continue }
    for (const [label, ok, detail] of t.checks) {
      console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}${ok ? '' : '  ' + detail}`)
      if (!ok) fail++
    }
  }
} finally {
  await browser.close(); server.close()
}
console.log(fail === 0 ? '\nHYBRID FORWARD + DECODE PASS' : `\n${fail} CHECK(S) FAILED`)
process.exit(fail === 0 ? 0 : 1)
