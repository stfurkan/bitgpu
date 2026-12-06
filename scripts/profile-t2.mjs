// Dev profiler for the Ternary-Bonsai-2 models (not a gate): where a decode step or a prefill
// spends its GPU time, and one-line before/after numbers for a build.
//
//   node scripts/profile-t2.mjs <tag> <mode> [prefill tokens] [engine options as JSON]
//     tag    a staged model with fixtures, e.g. t2-2b-gguf (node scripts/stage-model.mjs <tag>)
//     mode   bench     decode ms (GPU timestamps) + tok/s, dispatches per token, prefill tok/s,
//                      greedy tokens vs the reference
//            without   decode: cost of each part = the full step minus the step with that
//                      part's dispatches not issued (separates real work from dispatch count)
//            decode    decode: each part at full size with every other dispatch cut to one
//                      workgroup (what the older "floor" numbers were)
//            prefill   the same one-workgroup breakdown for a prefill
//            prefill-without   prefill: cost of each part = full minus without it
//            seq       every dispatch of one decode step, by kernel and size
//            sampled   generate() tok/s: greedy vs the per-step sampler path
//   PROFILE_PROMPT=429 runs the decode modes after a prompt of that many tokens.
//   PROFILE_GLOBALS='{"__HADAMARD2":true}' sets engine test hooks in the page (here: the older
//   two-pass rotation kernel), for A/B runs of one build.
//
// It instruments WebGPU in the page (dispatchWorkgroups, beginComputePass, ...) and drives
// engine.profileDecode, so it needs no engine support beyond the pipeline labels. Run it on the
// built package: npm run build first. Numbers drift with temperature: compare builds back to back.
import { chromium } from 'playwright-core'
import { createServer } from 'node:http'
import { createReadStream, existsSync, statSync, realpathSync } from 'node:fs'
import { dirname, extname, join, normalize, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const [tag, mode = 'decode', pfArg = '256', extraArg = ''] = process.argv.slice(2)
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' }
const server = createServer((req, res) => {
  const rel = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^([/\\])+/, '')
  let path = join(root, rel)
  if (rel.split(sep).includes('..') || !existsSync(path)) return void res.writeHead(404).end()
  path = realpathSync(path)
  res.writeHead(200, { 'content-type': MIME[extname(path)] ?? 'application/octet-stream', 'content-length': statSync(path).size, 'cache-control': 'no-store' })
  createReadStream(path).pipe(res)
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--enable-webgpu-developer-features', ...(process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split(' ') : [])] })
try {
  const page = await browser.newPage()
  page.on('pageerror', (e) => console.log('[pageerror]', e.message))
  page.on('console', (m) => console.log(m.text()))
  await page.goto(`${base}/examples/worker.html`, { waitUntil: 'load' })
  await page.evaluate(async ({ tag, mode, PF, extra, globals, promptLen }) => {
    for (const [k, v] of Object.entries(globals)) globalThis[k] = v // engine test hooks, e.g. PROFILE_GLOBALS='{"__HADAMARD2":true}'
    const log = (...a) => console.log(...a)
    // ---- instrumentation ----
    const labelOf = new WeakMap()
    const origCP = GPUDevice.prototype.createComputePipelineAsync
    GPUDevice.prototype.createComputePipelineAsync = async function (d) { const p = await origCP.call(this, d); labelOf.set(p, d.compute.module.label); return p }
    const P = GPUComputePassEncoder.prototype
    const st = { cur: '', seq: null, keep: null, passes: 0, disp: 0, copies: 0, writes: 0 }
    const origSet = P.setPipeline, origDisp = P.dispatchWorkgroups
    P.setPipeline = function (p) { st.cur = labelOf.get(p) ?? '?'; return origSet.call(this, p) }
    P.dispatchWorkgroups = function (x, y = 1, z = 1) {
      st.disp++
      const role = roleOf(st.cur, x * y * z)
      if (st.seq) st.seq.push([st.cur, x * y * z, role])
      if (st.skip && st.skip(role, st.cur, x * y * z)) return
      if (st.keep && !st.keep(role)) return origDisp.call(this, 1)
      return origDisp.call(this, x, y, z)
    }
    const E = GPUCommandEncoder.prototype
    const origBP = E.beginComputePass, origCopy = E.copyBufferToBuffer
    E.beginComputePass = function (d) { st.passes++; return origBP.call(this, d) }
    E.copyBufferToBuffer = function (...a) { st.copies++; return origCopy.apply(this, a) }
    const Q = GPUQueue.prototype, origW = Q.writeBuffer
    Q.writeBuffer = function (...a) { st.writes++; return origW.apply(this, a) }
    let VOCAB = 0
    // role of a dispatch: by kernel, and for the ternary matmuls by size (the head has one workgroup or thread group per vocab row)
    function roleOf(label, n) {
      if (/^hadamard/.test(label)) return 'rotation'
      if (/^attn1/.test(label)) return 'full attention + glue'
      if (/^quant_planes/.test(label)) return 'rmsnorm'
      if (/^matmul_(t2|pop)/.test(label)) return n >= VOCAB * 0.9 ? 'lm_head' : 'layer matmul'
      if (/^embed_gather/.test(label)) return 'embed'
      if (/^(argmax|sampler|topk)/.test(label)) return 'argmax'
      if (/^attention/.test(label) || /^(rope|norm_rope|rmsnorm_rope|copy_kv|split_head|gate_sigmoid|slice_cols)/.test(label)) return 'full attention + glue'
      if (/^(deltanet|conv1d|gdn_regroup|matmul_f32)/.test(label)) return 'GDN recurrence + glue'
      if (/^rmsnorm/.test(label)) return 'rmsnorm'
      if (/^(swiglu|copy|add)/.test(label)) return 'swiglu + copies'
      return `other:${label}`
    }
    const { createEngine } = await import('../dist/index.js')
    const fp = await (await fetch(`../test-fixtures/forward-${tag}/params.json`)).json()
    const man = await (await fetch(`./model-${tag}/manifest.json`)).json()
    VOCAB = man.arch.vocab
    const opts = extra ? JSON.parse(extra) : {}
    const engine = await createEngine({ modelUrl: `./model-${tag}`, ...opts })
    const cap = engine.capabilities
    log(`${tag}: ${man.arch.layers} layers, hidden ${man.arch.hidden}, subgroups=${cap.useSubgroups} (${cap.subgroupSize}), timestamp-query=${cap.timestampQuery}, kv ${cap.kvCache}`)
    // decode modes run after this prompt: the fixture's, or with PROFILE_PROMPT=<n> the fixture's
    // prompt and reply repeated to n tokens (decode cost grows with the context on the
    // full-attention layers)
    let ids = fp.ids
    if (promptLen > 0) { const long = []; while (long.length < promptLen) long.push(...fp.ids, ...fp.known_good); ids = long.slice(0, promptLen) }
    const src = (r) => (cap.timestampQuery ? r.tsMs : r.gpuMs)
    if (mode === 'seq' || mode === 'decode') {
      await engine.profileDecode(ids, 6, null)
      // dispatch census of ONE decode step: run 1+4 and 1+8 tokens, take the difference
      const census = async (n) => { st.seq = []; Object.assign(st, { passes: 0, disp: 0, copies: 0, writes: 0 }); await engine.profileDecode(ids, n, null); const s = st.seq; st.seq = null; return { s, passes: st.passes, disp: st.disp, copies: st.copies, writes: st.writes } }
      const a = await census(5), b = await census(9)
      const per = (k) => (b[k] - a[k]) / 4
      log(`per decoded token: ${per('disp')} dispatches in ${per('passes')} compute passes, ${per('copies')} buffer copies, ${per('writes')} uniform writes`)
      const tally = (s) => { const m = new Map(); for (const [l, n, r] of s) { const k = `${r} | ${l} | ${n}`; m.set(k, (m.get(k) ?? 0) + 1) } return m }
      const ta = tally(a.s), tb = tally(b.s)
      const rows = [...tb].map(([k, v]) => [k, (v - (ta.get(k) ?? 0)) / 4]).filter(([, v]) => v > 0)
      const byRole = new Map()
      for (const [k, v] of rows) { const r = k.split(' | ')[0]; byRole.set(r, (byRole.get(r) ?? 0) + v) }
      log('dispatches per token by role: ' + [...byRole].map(([r, v]) => `${r}=${v}`).join(', '))
      if (mode === 'seq') for (const [k, v] of rows.sort()) log(`  ${v} x  ${k}`)
    }
    if (mode === 'decode') {
      const N = 24, REP = 3
      const roles = ['layer matmul', 'lm_head', 'rotation', 'GDN recurrence + glue', 'full attention + glue', 'rmsnorm', 'swiglu + copies', 'embed', 'argmax']
      const run = async (keep) => { st.keep = keep; const r = await engine.profileDecode(ids, N, null); st.keep = null; return r }
      const best = {}
      const meas = async (name, keep) => { const r = await run(keep); const v = src(r); best[name] = Math.min(best[name] ?? 1e9, v); best[name + ':wall'] = Math.min(best[name + ':wall'] ?? 1e9, 1000 / r.tokPerSec); best[name + ':rec'] = Math.min(best[name + ':rec'] ?? 1e9, r.recMs / (N - 1)); best[name + ':rb'] = Math.min(best[name + ':rb'] ?? 1e9, r.rbMs / (N - 1)) }
      for (let i = 0; i < REP; i++) {
        await meas('full', null)
        await meas('floor', () => false)
        for (const r of roles) await meas(r, (x) => x === r)
      }
      const full = best.full, floor = best.floor
      log(`\nDECODE ${tag} (best of ${REP} interleaved rounds, ${N} tokens each, ${cap.timestampQuery ? 'GPU timestamps' : 'wall clock'})`)
      log(`  full step            ${full.toFixed(2)} ms GPU  | wall ${best['full:wall'].toFixed(2)} ms/token = ${(1000 / best['full:wall']).toFixed(1)} tok/s | CPU encode ${best['full:rec'].toFixed(2)} ms, readback ${best['full:rb'].toFixed(2)} ms`)
      let sum = floor
      const rows = roles.map((r) => [r, Math.max(0, best[r] - floor)]).sort((x, y) => y[1] - x[1])
      for (const [r, v] of rows) { sum += v; log(`  ${r.padEnd(24)} ${v.toFixed(2)} ms  ${(100 * v / full).toFixed(0).padStart(3)}%`) }
      log(`  ${'dispatch floor (all 1 wg)'.padEnd(24)} ${floor.toFixed(2)} ms  ${(100 * floor / full).toFixed(0).padStart(3)}%   (wall ${best['floor:wall'].toFixed(2)} ms/token)`)
      log(`  sum of parts ${sum.toFixed(2)} ms vs full ${full.toFixed(2)} ms`)
    }
    if (mode === 'bench') {
      // one line per build: decode GPU ms + wall tok/s, 256-token prefill tok/s, tokens vs the reference
      const g = await engine.generate(ids, { maxTokens: fp.known_good.length })
      let same = 0
      while (same < fp.known_good.length && g.tokens[same] === fp.known_good[same]) same++
      await engine.profileDecode(ids, 6, null)
      Object.assign(st, { passes: 0, disp: 0 }); await engine.profileDecode(ids, 5, null); const d5 = st.disp
      Object.assign(st, { passes: 0, disp: 0 }); await engine.profileDecode(ids, 9, null); const dispPerTok = (st.disp - d5) / 4
      let gpu = 1e9, wall = 1e9
      for (let i = 0; i < 4; i++) { const r = await engine.profileDecode(ids, 32, null); gpu = Math.min(gpu, src(r)); wall = Math.min(wall, 1000 / r.tokPerSec) }
      let gen = 0
      for (let i = 0; i < 3; i++) { engine.resetCache(); gen = Math.max(gen, (await engine.generate(ids, { maxTokens: 48 })).tokensPerSecond) }
      const long = []
      while (long.length < PF) long.push(...ids, ...fp.known_good)
      let pf = 1e9
      for (let i = 0; i < 3; i++) { engine.resetCache(); pf = Math.min(pf, (await engine.generate(long.slice(0, PF), { maxTokens: 1 })).prefillMs) }
      log(`BENCH ${tag}: decode ${gpu.toFixed(2)} ms GPU, ${wall.toFixed(2)} ms wall (profile) | generate() ${gen.toFixed(1)} tok/s | ${dispPerTok} dispatches/token | prefill ${PF} tokens ${pf.toFixed(0)} ms = ${(1000 * PF / pf).toFixed(0)} tok/s | tokens ${same}/${fp.known_good.length}`)
    }
    if (mode === 'sampled') {
      // generate() tok/s by decode path: plain greedy (GPU-resident, pipelined) and the per-step
      // sampler path (top-K read back and picked on the CPU each token), with and without logprobs
      const run = async (o) => { let best = 0; for (let i = 0; i < 3; i++) { engine.resetCache(); best = Math.max(best, (await engine.generate(ids, { maxTokens: 48, ...o })).tokensPerSecond) } return best }
      log(`SAMPLED ${tag}: greedy ${(await run({})).toFixed(1)} tok/s | sampled (temperature 0.7, top-k 20, top-p 0.8, presence 1.5) ${(await run({ temperature: 0.7, topK: 20, topP: 0.8, presencePenalty: 1.5, penaltyLastN: 64, seed: 1 })).toFixed(1)} tok/s | + logprobs 5: ${(await run({ temperature: 0.7, topK: 20, topP: 0.8, presencePenalty: 1.5, penaltyLastN: 64, seed: 1, logprobs: 5 })).toFixed(1)} tok/s | top-k 1: ${(await run({ temperature: 0.7, topK: 1, seed: 1 })).toFixed(1)} tok/s`)
    }
    if (mode === 'without') {
      // cost of a part = full step minus the step with that part's dispatches not issued at all
      await engine.profileDecode(ids, 6, null)
      const N = 24, REP = 3
      const cases = { 'layer matmul': (r) => r === 'layer matmul', lm_head: (r) => r === 'lm_head', rotation: (r) => r === 'rotation', 'GDN recurrence + glue': (r) => r === 'GDN recurrence + glue',
        'full attention + glue': (r) => r === 'full attention + glue', rmsnorm: (r) => r === 'rmsnorm', 'swiglu + copies': (r) => r === 'swiglu + copies',
        '  conv1d_causal': (r, l) => l === 'conv1d_causal', '  deltanet_recur': (r, l) => /^deltanet_recur/.test(l), '  ab_gbeta': (r, l) => l === 'deltanet_ab_gbeta', '  deltanet_gbeta': (r, l) => l === 'deltanet_gbeta', '  deltanet_norm_gate': (r, l) => l === 'deltanet_norm_gate', '  matmul_f32 (a, b)': (r, l) => l === 'matmul_f32',
        '  slice_cols': (r, l) => l === 'slice_cols', '  attention kernel': (r, l) => /^attention/.test(l), '  rope/split/gate': (r, l) => /^(rope|split_head|gate_sigmoid)/.test(l),
        '  quant_planes': (r, l) => l === 'quant_planes', '  rmsnorm_rope': (r, l) => /^rmsnorm_rope/.test(l), '  copy/append': (r, l) => /^copy/.test(l),
        'everything but matmuls + head': (r) => r !== 'layer matmul' && r !== 'lm_head' && r !== 'embed' && r !== 'argmax' }
      // integer decode (matmul_pop): one line per matrix size, by its workgroup count
      if (globalThis.__POP || opts.activation === 'int8') {
        st.seq = []; await engine.profileDecode(ids, 2, null); const sizes = [...new Set(st.seq.filter(([l]) => l === 'matmul_pop').map(([, n]) => n))].sort((a, b) => a - b); st.seq = null
        for (const n of sizes) cases[`  integer matmul, ${n} workgroups`] = (r, l, k) => l === 'matmul_pop' && k === n
      }
      const best = {}
      const run = async (name, skip) => { st.skip = skip; const r = await engine.profileDecode(ids, N, null); st.skip = null; best[name] = Math.min(best[name] ?? 1e9, src(r)); best[name + ':wall'] = Math.min(best[name + ':wall'] ?? 1e9, 1000 / r.tokPerSec) }
      for (let i = 0; i < REP; i++) { await run('full', null); for (const [n, d] of Object.entries(cases)) await run(n, d); await run('nothing issued', (r) => r !== 'argmax') }
      log(`\nDECODE ${tag}: cost of each part = full step minus the step without it (best of ${REP}, GPU timestamps)`)
      log(`  full step ${best.full.toFixed(2)} ms GPU, wall ${best['full:wall'].toFixed(2)} ms/token`)
      for (const n of Object.keys(cases)) log(`  ${n.padEnd(30)} ${(best.full - best[n]).toFixed(2).padStart(6)} ms GPU ${(100 * (best.full - best[n]) / best.full).toFixed(0).padStart(3)}%   wall ${(best['full:wall'] - best[n + ':wall']).toFixed(2).padStart(6)} ms`)
      log(`  with only the argmax issued: ${best['nothing issued'].toFixed(2)} ms GPU, wall ${best['nothing issued:wall'].toFixed(2)} ms/token (submit, sync and readback)`)
    }
    if (mode === 'prefill-without') {
      // prefill: cost of a part = the full prefill minus the prefill with that part not issued
      const long = []
      while (long.length < PF) long.push(...ids, ...fp.known_good)
      const prompt = long.slice(0, PF)
      const cases = { 'layer matmul': (r) => r === 'layer matmul', rotation: (r) => r === 'rotation', 'GDN recurrence + glue': (r) => r === 'GDN recurrence + glue',
        '  deltanet_recur': (r, l) => /^deltanet_recur/.test(l), '  conv1d_causal': (r, l) => l === 'conv1d_causal', '  matmul_f32 (a, b)': (r, l) => l === 'matmul_f32', '  slice_cols': (r, l) => l === 'slice_cols',
        'full attention + glue': (r) => r === 'full attention + glue', '  attention kernel': (r, l) => /^attention/.test(l), rmsnorm: (r) => r === 'rmsnorm', 'swiglu + copies': (r) => r === 'swiglu + copies', embed: (r) => r === 'embed',
        'everything but matmuls': (r) => r !== 'layer matmul' && r !== 'lm_head' && r !== 'argmax' && r !== 'embed' }
      const run = async (skip) => { st.skip = skip; const r = await engine.profileDecode(prompt, 1, null); st.skip = null; return r.prefillMs }
      await run(null)
      const best = {}, REP = 2
      for (let i = 0; i < REP; i++) {
        best.full = Math.min(best.full ?? 1e9, await run(null))
        for (const [n, d] of Object.entries(cases)) best[n] = Math.min(best[n] ?? 1e9, await run(d))
      }
      log(`\nPREFILL ${tag}, ${PF} tokens: cost of each part = full minus without it (best of ${REP}, wall clock)`)
      log(`  full ${best.full.toFixed(0)} ms = ${(1000 * PF / best.full).toFixed(0)} tok/s`)
      for (const n of Object.keys(cases)) log(`  ${n.padEnd(26)} ${(best.full - best[n]).toFixed(0).padStart(6)} ms ${(100 * (best.full - best[n]) / best.full).toFixed(0).padStart(3)}%`)
    }
    if (mode === 'prefill') {
      const long = []
      while (long.length < PF) long.push(...ids, ...fp.known_good)
      const prompt = long.slice(0, PF)
      const roles = ['layer matmul', 'rotation', 'GDN recurrence + glue', 'full attention + glue', 'rmsnorm', 'swiglu + copies', 'embed', 'lm_head']
      const run = async (keep) => { st.keep = keep; Object.assign(st, { passes: 0, disp: 0 }); const r = await engine.profileDecode(prompt, 1, null); st.keep = null; return r.prefillMs }
      await run(null)
      log(`prefill of ${PF} tokens: ${st.disp} dispatches in ${st.passes} compute passes`)
      const best = {}, REP = 2
      for (let i = 0; i < REP; i++) {
        best.full = Math.min(best.full ?? 1e9, await run(null))
        best.floor = Math.min(best.floor ?? 1e9, await run(() => false))
        for (const r of roles) best[r] = Math.min(best[r] ?? 1e9, await run((x) => x === r))
      }
      log(`\nPREFILL ${tag}, ${PF} tokens (best of ${REP}, wall clock incl. submit waits)`)
      log(`  full                 ${best.full.toFixed(0)} ms = ${(1000 * PF / best.full).toFixed(0)} tok/s`)
      let sum = best.floor
      for (const [r, v] of roles.map((r) => [r, Math.max(0, best[r] - best.floor)]).sort((x, y) => y[1] - x[1])) { sum += v; log(`  ${r.padEnd(24)} ${v.toFixed(0).padStart(6)} ms  ${(100 * v / best.full).toFixed(0).padStart(3)}%`) }
      log(`  ${'floor (all 1 wg)'.padEnd(24)} ${best.floor.toFixed(0).padStart(6)} ms  ${(100 * best.floor / best.full).toFixed(0).padStart(3)}%`)
      log(`  sum of parts ${sum.toFixed(0)} ms vs full ${best.full.toFixed(0)} ms`)
    }
    engine.dispose()
  }, { tag, mode, PF: Number(pfArg), extra: extraArg, globals: JSON.parse(process.env.PROFILE_GLOBALS || '{}'), promptLen: Number(process.env.PROFILE_PROMPT || 0) })
} finally { await browser.close(); server.close() }
