// Safari gate (`npm run test:safari`): the built engine in the real Safari, driven through
// safaridriver. Chrome gates cannot stand in for it - WebKit has its own WGSL compiler, no
// subgroups before 27.3, and since 27.2 a watchdog that crashes its GPU process when a command
// buffer is still running 3 s after it was committed (the "popErrorScope failed" / "map async was
// not successful" failures of 0.19.2). This gate runs a LONG prompt with default settings on the
// real Bonsai-1.7B, which is exactly the case that died.
//
// What it checks:
//   1. a long prompt prefills and decodes with default settings (no device loss, no error)
//   2. the time budget is active: the prefill went out as time-sized segments, each well under
//      the watchdog
//   3. time-sized segments decode the same tokens as a pinned small segment
//   4. engine.forward() on a multi-segment input completes with finite logits
//   5. overflow: 'sinks': before an eviction the f32 cache's logits are the default's bit for
//      bit, with the same decode attention form; runs past the window repeat exactly
//   6. a device destroyed while a turn decodes: DeviceLostError for that turn and the next call,
//      and a fresh engine afterwards gives the same tokens
//
// Needs macOS with Safari 26+ and remote automation allowed once: Safari > Settings > Developer >
// "Allow remote automation" (or `sudo safaridriver --enable`). An automation window opens; leave
// it alone. The weights (~250 MB) stream from the Hugging Face Hub unless BITGPU_MODEL_DIR points
// at a folder that holds Bonsai-1.7B-Q1_0.gguf (BITGPU_MODEL_FILE overrides the file stem, with
// BITGPU_MODEL=4b-gguf|8b-gguf for the other dense models).
import { createServer } from 'node:http'
import { createReadStream, existsSync, statSync } from 'node:fs'
import { spawn } from 'node:child_process'
import { extname, join, normalize, sep, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
if (!existsSync(join(root, 'dist', 'index.js'))) {
  console.log('build first: npm run build')
  process.exit(1)
}
const MODELS = {
  '1.7b-gguf': { dir: 'bonsai-1.7b-gguf', file: 'Bonsai-1.7B-Q1_0', repo: 'prism-ml/Bonsai-1.7B-gguf' },
  '4b-gguf': { dir: 'bonsai-4b-gguf', file: 'Bonsai-4B-Q1_0', repo: 'prism-ml/Bonsai-4B-gguf' },
  '8b-gguf': { dir: 'bonsai-8b-gguf', file: 'Bonsai-8B-Q1_0', repo: 'prism-ml/Bonsai-8B-gguf' },
}
const model = MODELS[process.env.BITGPU_MODEL ?? '1.7b-gguf']
if (!model) {
  console.log(`unknown BITGPU_MODEL (one of ${Object.keys(MODELS).join(', ')})`)
  process.exit(1)
}
const stem = process.env.BITGPU_MODEL_FILE ?? model.file
const localDir = process.env.BITGPU_MODEL_DIR
const PROMPT_TOKENS = Number(process.env.PROMPT_TOKENS ?? 1024)
const WATCHDOG_MS = 3000 // WebKit's limit; a waited segment must stay clearly under it
const SEG_LIMIT_MS = 2500
const RUN_LIMIT_MS = 12 * 60000 // the whole in-page run; the 1.7B takes about a minute on an M1

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' }
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost')
  if (url.pathname === '/blank.html') return res.writeHead(200, { 'content-type': 'text/html' }).end('<!doctype html><link rel="icon" href="data:,"><title>bitgpu safari gate</title>')
  const rel = normalize(decodeURIComponent(url.pathname)).replace(/^([/\\])+/, '')
  const path = rel.startsWith('ext/') && localDir ? join(localDir, rel.slice(4)) : join(root, rel)
  if (rel.split(sep).includes('..') || !existsSync(path) || !statSync(path).isFile()) return res.writeHead(404).end()
  res.writeHead(200, { 'content-type': MIME[extname(path)] ?? 'application/octet-stream', 'content-length': statSync(path).size, 'cache-control': 'no-store' })
  createReadStream(path).pipe(res)
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
const dataUrl = localDir ? `${base}/ext/${stem}.gguf` : `https://huggingface.co/${model.repo}/resolve/main/${stem}.gguf`

const DP = 4700 + Math.floor(Math.random() * 200)
const drv = spawn('safaridriver', ['-p', String(DP)], { stdio: ['ignore', 'ignore', 'pipe'] })
let drvErr = ''
drv.stderr.on('data', (d) => { drvErr = (drvErr + d).slice(-2000) })
drv.on('error', (e) => { drvErr += `spawn failed: ${e.message}` })
// Ctrl-C or a CI cancel must not leave safaridriver (and its automation window) behind
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { drv.kill(); process.exit(130) })
const wd = async (method, path, body) => {
  const r = await fetch(`http://127.0.0.1:${DP}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined })
  const j = await r.json()
  if (j.value?.error && j.value?.gate === undefined && j.value?.message !== undefined) throw new Error(`${j.value.error}: ${j.value.message}`)
  return j.value
}
let up = false
for (let i = 0; i < 40 && !up; i++) {
  try { await wd('GET', '/status'); up = true } catch { await new Promise((r) => setTimeout(r, 500)) }
}

// Runs in the page. It only STARTS the run and leaves its state in window.__gate, which the
// driver polls: one WebDriver call held open for the whole run would hit the HTTP client's
// five-minute response timeout on a slow machine or a large model.
const pageFn = `
const [base, manifestUrl, auxUrl, dataUrl, N] = arguments;
(async () => {
  const out = window.__gate = { gate: 1, done: false, ua: navigator.userAgent, steps: [] };
  const step = (s) => out.steps.push(s);
  try {
    if (!navigator.gpu) throw new Error('navigator.gpu is missing: this Safari has no WebGPU');
    const { createEngine, DeviceLostError } = await import(base + '/dist/index.js');
    const t0 = performance.now();
    const engine = await createEngine({ manifestUrl, auxUrl, dataUrl, kvCache: 'q8', maxSeqLen: 2048, onDeviceLost: (i) => { out.lost = i; } });
    out.loadMs = Math.round(performance.now() - t0);
    out.subgroups = engine.capabilities.useSubgroups;
    step('loaded');
    // deterministic pseudo-random prompt: plain token ids, no tokenizer needed
    const ids = []; let x = 12345;
    for (let i = 0; i < N; i++) { x = (x * 1103515245 + 12345) >>> 0; ids.push(1000 + (x >>> 8) % 40000); }
    // 1 + 2: default settings, with the segment log on
    globalThis.__SEG_LOG = [];
    const a = await engine.generate(ids, { maxTokens: 8 });
    out.segs = globalThis.__SEG_LOG.map(([n, ms]) => [n, Math.round(ms)]);
    delete globalThis.__SEG_LOG;
    out.defTokens = a.tokens; out.prefillMs = Math.round(a.prefillMs); out.tps = +a.tokensPerSecond.toFixed(1);
    step('default generate');
    // 3: pinned small segments give the same tokens
    globalThis.__SEG = 16;
    const b = await engine.generate(ids, { maxTokens: 8 });
    delete globalThis.__SEG;
    out.pinTokens = b.tokens;
    step('pinned generate');
    // 4: forward() across several segments
    const f = await engine.forward(ids.slice(0, 80));
    // finite everywhere, and every row a real distribution: an all-zero (or constant) buffer,
    // which is what a discarded GPU write reads back as, must not pass
    let finite = true, flatRows = 0;
    for (let r = 0; r < f.sequenceLength && finite; r++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = r * f.vocab, e = i + f.vocab; i < e; i++) { const v = f.logits[i]; if (!Number.isFinite(v)) { finite = false; break; } if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!(hi - lo > 1e-3)) flatRows++;
    }
    out.forwardFinite = finite; out.forwardFlatRows = flatRows; out.forwardLen = f.sequenceLength;
    step('forward');
    engine.dispose();
    // 5: the rolling window (overflow: 'sinks'): before an eviction an f32 cache gives the
    // default's logits bit for bit (150 rows prefilled as one segment, then decode steps), with
    // the same scores kernel; past the window, q8 and f32 runs repeat exactly
    const opts = { manifestUrl, auxUrl, dataUrl };
    const e0 = await createEngine({ ...opts, maxSeqLen: 256 });
    const e1 = await createEngine({ ...opts, maxSeqLen: 256, overflow: 'sinks' });
    const bitsDiff = (x, y) => { const p = new Uint32Array(x.buffer), q = new Uint32Array(y.buffer); let d = p.length === q.length ? 0 : -1; for (let i = 0; d >= 0 && i < p.length; i++) if (p[i] !== q[i]) d++; return d; };
    out.sinkPrefillDiff = bitsDiff(await e0.debugPrefill(ids.slice(0, 150)), await e1.debugPrefill(ids.slice(0, 150)));
    out.sinkStepDiff = 0;
    for (let i = 0; i < 6; i++) out.sinkStepDiff += bitsDiff((await e0.debugStep(ids[200 + i], 150 + i)).logits, (await e1.debugStep(ids[200 + i], 150 + i)).logits);
    out.sinkForms = [e0.attScores, e1.attScores];
    e0.dispose(); e1.dispose();
    for (const kv of ['f32', 'q8']) {
      const e2 = await createEngine({ ...opts, kvCache: kv, maxSeqLen: 68, overflow: 'sinks' });
      const r1 = (await e2.generate(ids.slice(0, 24), { maxTokens: 200 })).tokens; e2.resetCache();
      const r2 = (await e2.generate(ids.slice(0, 24), { maxTokens: 200 })).tokens;
      out['sinkRoll' + kv] = r1.length === 200 && r1.every((t, i) => t === r2[i]);
      e2.dispose();
    }
    step('sinks');
    // 6: device loss: the device destroyed while a turn decodes; that turn and every later call
    // reject with DeviceLostError within 5 s, and a fresh engine gives the tokens of one before
    const lostOf = (p) => Promise.race([p.then(() => 'resolved', (e) => (e instanceof DeviceLostError ? 'DeviceLostError' : 'other error: ' + (e && e.message))), new Promise((r) => setTimeout(() => r('timeout'), 5000))]);
    const e3 = await createEngine({ ...opts, maxSeqLen: 256 });
    const want = (await e3.generate(ids.slice(0, 8), { maxTokens: 6 })).tokens;
    let nt = 0;
    out.lostInflight = await lostOf(e3.generate(ids.slice(0, 32), { maxTokens: 200, onToken: () => { if (++nt === 3) e3.device.destroy(); } }));
    out.lostAfter = await lostOf(e3.generate(ids.slice(0, 4), { maxTokens: 2 }));
    e3.dispose();
    const e4 = await createEngine({ ...opts, maxSeqLen: 256 });
    out.lostFresh = (await e4.generate(ids.slice(0, 8), { maxTokens: 6 })).tokens.join() === want.join();
    e4.dispose();
    step('device loss');
    out.ok = true;
  } catch (e) { out.ok = false; out.error = String(e && e.message || e); await new Promise((r) => setTimeout(r, 3000)); }
  out.done = true;
})();`

let sid
let out
try {
  if (!up) throw new Error(`safaridriver did not start${drvErr ? ': ' + drvErr.trim() : ''}`)
  sid = (await wd('POST', '/session', { capabilities: { alwaysMatch: { browserName: 'safari' } } })).sessionId
  await wd('POST', `/session/${sid}/timeouts`, { script: 900000, pageLoad: 60000 })
  await wd('POST', `/session/${sid}/url`, { url: `${base}/blank.html` })
  const M = `${base}/models/${model.dir}`
  await wd('POST', `/session/${sid}/execute/sync`, { script: pageFn, args: [base, `${M}/manifest.json`, `${M}/${model.file}.aux.bin`, dataUrl, PROMPT_TOKENS] })
  const deadline = Date.now() + RUN_LIMIT_MS
  let seen = 0
  for (;;) {
    await new Promise((r) => setTimeout(r, 2000))
    out = await wd('POST', `/session/${sid}/execute/sync`, { script: 'return window.__gate', args: [] })
    for (; seen < (out?.steps?.length ?? 0); seen++) console.log(`  .. ${out.steps[seen]}`)
    if (out?.done) break
    if (Date.now() > deadline) { out = { ...out, ok: false, error: `no result after ${RUN_LIMIT_MS / 60000} minutes (hang)` }; break }
  }
} catch (e) {
  out = { ok: false, error: `driver: ${e.message}`, steps: [] }
} finally {
  if (sid) await wd('DELETE', `/session/${sid}`).catch(() => {})
  drv.kill()
  server.close()
}

let fail = 0
const check = (name, ok, detail = '') => {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) fail++
}
console.log(`===== Safari gate: ${model.dir}, ${PROMPT_TOKENS}-token prompt =====`)
console.log(`  ${out.ua ?? '(no user agent: the page never ran)'}`)
if (out.loadMs) console.log(`  load ${out.loadMs} ms, subgroups=${out.subgroups}, prefill ${out.prefillMs} ms, decode ${out.tps} tok/s`)
if (out.error) console.log(`  error: ${out.error}  (last step: ${out.steps.at(-1) ?? 'none'})`)
if (out.error?.includes('Allow remote automation') || out.error?.includes('Allow Remote Automation')) console.log('  enable it once: Safari > Settings > Developer > Allow remote automation (or `sudo safaridriver --enable`)')
const segs = out.segs ?? []
const slowest = segs.reduce((m, s) => Math.max(m, s[1]), 0)
check('long prompt runs with default settings', !!out.ok || out.steps.includes('default generate'), out.lost ? `device lost: ${JSON.stringify(out.lost)}` : '')
const sizes = segs.map((s) => s[0])
check('prefill went out as time-sized segments (probe of 4, then adapted)', segs.length >= 3 && sizes[0] === 4 && Math.max(...sizes) > 4 && new Set(sizes).size >= 3, `${segs.length} waited segments, sizes ${segs.slice(0, 6).map((s) => s[0]).join(',')}${segs.length > 6 ? ',...' : ''}`)
check(`every waited segment under ${SEG_LIMIT_MS} ms (watchdog ${WATCHDOG_MS} ms)`, segs.length > 0 && slowest < SEG_LIMIT_MS, `slowest ${slowest} ms`)
check('time-sized segments == pinned 16-token segments', !!out.pinTokens && JSON.stringify(out.defTokens) === JSON.stringify(out.pinTokens), JSON.stringify(out.defTokens ?? null))
check('forward() completes with finite, non-constant logits', out.forwardFinite === true && out.forwardFlatRows === 0 && out.forwardLen === 80, `sequence ${out.forwardLen ?? '-'}, flat rows ${out.forwardFlatRows ?? '-'}`)
check("overflow 'sinks', f32 cache, before an eviction: logits == the default cache's, bit for bit", out.sinkPrefillDiff === 0 && out.sinkStepDiff === 0, `150 prefilled rows: ${out.sinkPrefillDiff ?? '-'} differ, 6 decode steps: ${out.sinkStepDiff ?? '-'} differ`)
check("overflow 'sinks' runs the default's decode attention form", !!out.sinkForms && out.sinkForms[0] === out.sinkForms[1], JSON.stringify(out.sinkForms ?? null))
check("overflow 'sinks' past a 68-token window, f32 and q8: 200 tokens, the same twice", out.sinkRollf32 === true && out.sinkRollq8 === true)
check('device destroyed mid-decode: that turn and the next call reject with DeviceLostError, a fresh engine gives the same tokens', out.lostInflight === 'DeviceLostError' && out.lostAfter === 'DeviceLostError' && out.lostFresh === true, `${out.lostInflight ?? '-'}, ${out.lostAfter ?? '-'}, fresh ${out.lostFresh ?? '-'}`)
check('GPU device not lost', !out.lost)
console.log(fail === 0 ? '\nSAFARI GATE PASS' : `\n${fail} CHECK(S) FAILED`)
process.exit(fail === 0 ? 0 : 1)
