// Image input on the real Ternary-Bonsai-2 2B (`npm run test:vision:live`): bitgpu/vision and the
// engine against two references that share no code with them.
//
//   numpy       tools/reference-vision.py: Pillow for the resize, float64 numpy for the tower
//   llama.cpp   llama-mtmd-cli (embeddings dump, greedy text) and llama-server (a two-turn
//               conversation). Upstream llama.cpp b11556 or newer runs the Q2_0 file.
//
// Per picture (test-fixtures/vision/: 640x480 no resize, 768x768 native size, 500x333 resized):
//   1. the pixels the tower sees == Pillow's, value for value
//   2. embeddings vs numpy (relative error) and vs llama.cpp's Metal backend (cosine). llama.cpp
//      rounds to f16 in several places, and its own CPU and Metal backends agree with each
//      other less well than either does with numpy, so the tight bound is the numpy one
//   3. greedy text for "picture + question" against llama-mtmd-cli --temp 0, in thinking mode
//      (96 tokens: identical on the first picture, identical up to token 93 on the second)
//   4. two turns: the second extends the cache, and the same conversation rendered cold ==
//      llama-server; a restored snapshot continues as the live conversation does; at the engine
//      level a picture prompt prefilled in two calls (reuseCache) == in one
//   5. time per picture and the longest GPU submission (WebKit ends one at about three seconds);
//      a picture encodes to the same bits every time, whatever the time budget cuts the work into
//
// Needs examples/model-t2-2b-gguf with the Q2_0 weights, the mmproj-Q8_0 file and the tokenizer
// beside the manifest; python3 with numpy and pillow; llama.cpp on PATH for the llama parts
// (skipped with a notice otherwise). BROWSER=safari or firefox runs the page in that browser.
//   --write-fixture   also records the small fixture scripts/verify-t2.mjs checks on hosted CI
import { execFileSync, spawn, spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, browserName, blankPage, runInBrowser, serveRepo } from './lib/harness.mjs'

const tag = 't2-2b-gguf'
const dir = join(REPO, 'examples', `model-${tag}`)
const GGUF = 'Ternary-Bonsai-2-2B-Q2_0.gguf', MMPROJ = 'Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf'
for (const f of ['manifest.json', GGUF, MMPROJ, 'tokenizer.json']) if (!existsSync(join(dir, f))) { console.log(`not staged: examples/model-${tag}/${f}`); process.exit(1) }
if (!existsSync(join(REPO, 'dist', 'vision.js'))) { console.log('build first: npm run build'); process.exit(1) }
const cache = join(REPO, 'test-fixtures', '.vision-live')
mkdirSync(cache, { recursive: true })
const QUESTION = 'Describe this image in one sentence.'
const PICS = [
  { name: 'shapes-640x480', text: true },
  { name: 'scene-768x768', text: true },
  { name: 'chart-500x333', text: false },
  { name: 'shapes-256x192', text: false }, // the hosted gate's picture (see --write-fixture)
]
const FIXTURE_PIC = 'shapes-256x192', N_FIX = 40
const N_TEXT = 96
let fail = 0
const check = (name, ok, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`); if (!ok) fail++ }
const fresh = (out, ...deps) => existsSync(out) && deps.every((d) => statSync(out).mtimeMs >= statSync(d).mtimeMs)
const has = (cmd) => { try { execFileSync('which', [cmd], { stdio: 'pipe' }); return true } catch { return false } }
const llama = has('llama-mtmd-cli')
if (!llama) console.log('llama-mtmd-cli is not on PATH: the llama.cpp comparisons are skipped')

// ---- references ----
console.log('references (cached in test-fixtures/.vision-live):')
for (const p of PICS) {
  const img = join(REPO, 'test-fixtures', 'vision', `${p.name}.png`)
  const pre = join(cache, p.name)
  if (!fresh(`${pre}.emb`, img, join(dir, MMPROJ), join(REPO, 'tools', 'vision_numpy.py'))) {
    console.log(`  numpy: ${p.name} ...`)
    execFileSync('python3', [join(REPO, 'tools', 'reference-vision.py'), join(dir, MMPROJ), img, pre], { stdio: ['ignore', 'ignore', 'inherit'] })
  }
  if (!llama) continue
  const cli = (extra, env = {}) => { try { return execFileSync('llama-mtmd-cli', ['-m', join(dir, GGUF), '--mmproj', join(dir, MMPROJ), '-ngl', '99', '--image', img, '-p', QUESTION, '--temp', '0', ...extra], { env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 1 << 26 }).toString() } catch (e) { return e.stdout?.toString() ?? '' } }
  if (!fresh(`${pre}.llama.emb`, img, join(dir, MMPROJ))) { console.log(`  llama.cpp embeddings: ${p.name} ...`); cli(['-n', '1'], { MTMD_DEBUG_EMBEDDINGS: `${pre}.llama.emb` }) }
  if (p.text && !fresh(`${pre}.llama.txt`, img, join(dir, MMPROJ), join(dir, GGUF))) { console.log(`  llama.cpp text: ${p.name} ...`); writeFileSync(`${pre}.llama.txt`, cli(['-n', String(N_TEXT)])) }
}

// ---- the page ----
async function inPage({ dir, GGUF, MMPROJ, pics, question, nText, llama, fixturePic, nFix }) {
  const out = { ua: navigator.userAgent.replace(/.*(Chrome|Version)\/(\d+[.\d]*).*/, '$1 $2'), pics: [] }
  const { createEngine } = await import('/dist/index.js')
  const { fromGguf } = await import('/dist/gguf.js')
  const { createVision } = await import('/dist/vision.js')
  const { createChat } = await import('/dist/chat.js')
  const bin = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer())
  const emb = async (u) => new Float32Array((await bin(u)).buffer.slice(8))
  const bits = (a) => { let h = 2166136261; const u = new Uint32Array(a.buffer, a.byteOffset, a.length); for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619) >>> 0; return h }
  const stat = (a, b) => { let d2 = 0, n2 = 0, m2 = 0, dot = 0, mx = 0; for (let i = 0; i < b.length; i++) { d2 += (a[i] - b[i]) ** 2; n2 += b[i] ** 2; m2 += a[i] ** 2; dot += a[i] * b[i]; mx = Math.max(mx, Math.abs(a[i] - b[i])) } return { rel: Math.sqrt(d2 / n2), cos: dot / Math.sqrt(n2 * m2), max: mx, len: a.length === b.length } }
  let lost = null
  const mk = async (o = {}) => { const p = await fromGguf(`${dir}/${GGUF}`); return createEngine({ manifest: p.manifest, aux: p.aux, dataUrl: `${dir}/${GGUF}`, maxSeqLen: 2048, onDeviceLost: (i) => { lost = String((i && i.message) || i) }, ...o }) }
  const engine = await mk({ activation: 'f32' })
  const t0 = performance.now()
  const vision = await createVision(engine, { mmprojUrl: `${dir}/${MMPROJ}` })
  out.loadMs = performance.now() - t0
  out.gpuMB = vision.info.gpuBytes / 1048576
  const chat = await createChat(engine, { modelUrl: dir, vision })
  const blobs = {}
  globalThis.__VIT_KEEP_RGB = true
  for (const p of pics) {
    const blob = (blobs[p.name] = await (await fetch(`/test-fixtures/vision/${p.name}.png`)).blob())
    const r = { name: p.name }
    globalThis.__VIT_LOG = []
    const e = await vision.encode(blob)
    r.firstMs = e.ms
    r.firstSlowest = Math.max(...globalThis.__VIT_LOG)
    const rgb = globalThis.__VIT_RGB, want = await bin(`/px/${p.name}.rgb`)
    r.size = [rgb.width, rgb.height]
    r.pixelsOff = 0
    for (let i = 0; i < rgb.data.length; i++) if (rgb.data[i] !== want[8 + i]) r.pixelsOff++
    r.sizeOk = new DataView(want.buffer).getUint32(0, true) === rgb.width && new DataView(want.buffer).getUint32(4, true) === rgb.height
    const e2 = await vision.encode(blob)
    // again under a quarter of the time budget (other block sizes): the same bits
    globalThis.__VIT_BUDGET_MS = 150
    const e3 = await vision.encode(blob)
    delete globalThis.__VIT_BUDGET_MS
    r.sameBits = bits(e.rows) === bits(e2.rows) && bits(e.rows) === bits(e3.rows)
    r.ms = e2.ms
    r.submits = e2.stats.submits
    r.slowest = e2.stats.slowestMs
    r.tokens = e.tokens
    r.grid = e.grid
    r.numpy = stat(e.rows, await emb(`/px/${p.name}.emb`))
    if (llama) r.llama = stat(e.rows, await emb(`/px/${p.name}.llama.emb`))
    if (p.text) {
      const turn = await chat.send([{ role: 'user', content: [{ type: 'image', image: blob }, { type: 'text', text: question }] }], { maxTokens: nText, think: true })
      r.think = turn.thinkText
      r.promptTokens = turn.inputTokenIds.length
      r.prefillMs = turn.prefillMs
    }
    out.pics.push(r)
  }
  delete globalThis.__VIT_KEEP_RGB
  // two turns on the first picture
  const u1 = { role: 'user', content: [{ type: 'image', image: blobs[pics[0].name] }, { type: 'text', text: question }] }
  const a1 = await chat.send([u1], { maxTokens: 48 })
  const conv = [u1, { role: 'assistant', content: a1.text }, { role: 'user', content: 'What colors are in it?' }]
  const a2 = await chat.send(conv, { maxTokens: 48 })
  const snap = await chat.save()
  const conv3 = [...conv, { role: 'assistant', content: a2.text }, { role: 'user', content: 'And which shape is on the left?' }]
  const live3 = await chat.send(conv3, { maxTokens: 32 })
  const e2 = await mk({ activation: 'f32' })
  const chat2 = await createChat(e2, { modelUrl: dir, vision })
  await chat2.restore(snap)
  const rest3 = await chat2.send(conv3, { maxTokens: 32 })
  e2.dispose()
  const cold2 = await chat.send(conv, { maxTokens: 48, reuseCache: false })
  // the engine's invariant on the first turn's own prompt: split at the text after the picture
  const first = await chat.send([u1], { maxTokens: 1, reuseCache: false })
  const pids = first.inputTokenIds, at = pids.indexOf(chat.tokenizer.tokenToId('<|image_pad|>'))
  const e1 = await vision.encode(blobs[pics[0].name])
  const embeds = [{ at, rows: e1.rows, grid: e1.grid }], cut = at + e1.tokens + 2
  const whole = (await engine.generate(pids, { embeds, maxTokens: 24 })).tokens
  await engine.generate(pids.slice(0, cut), { embeds, maxTokens: 0 })
  const split = (await engine.generate(pids.slice(cut), { reuseCache: true, maxTokens: 24 })).tokens
  out.turns = { a1: a1.text, a2: a2.text, cold2: cold2.text, splitEqCold: JSON.stringify(split) === JSON.stringify(whole), reused: [a2.reusedCache, live3.reusedCache, rest3.reusedCache], restoreEqLive: JSON.stringify(rest3.tokens) === JSON.stringify(live3.tokens), live3: live3.text, snapMB: snap.engine.data.byteLength / 1048576, snapImages: snap.images?.map((x) => x.length) }
  // the hosted gate's fixture: the small picture, thinking off
  const fx = await chat.send([{ role: 'user', content: [{ type: 'image', image: blobs[fixturePic] }, { type: 'text', text: question }] }], { maxTokens: nFix, reuseCache: false })
  out.fixture = { text: fx.text, grid: out.pics.find((p) => p.name === fixturePic).grid }
  // two pictures in one turn
  const both = await chat.send([{ role: 'user', content: [{ type: 'image', image: blobs[pics[0].name] }, { type: 'image', image: blobs[pics[2].name] }, { type: 'text', text: 'What is in the first picture, and what is in the second?' }] }], { maxTokens: 64 })
  out.both = { text: both.text, promptTokens: both.inputTokenIds.length }
  // the default activation (integer decode): the same picture and question
  const eD = await mk()
  const chatD = await createChat(eD, { modelUrl: dir, vision })
  const d1 = await chatD.send([u1], { maxTokens: 48 })
  out.dflt = { activation: eD.capabilities.activation, text: d1.text, tps: d1.tokensPerSecond, prefillMs: d1.prefillMs }
  out.lost = lost
  out.ok = true
  return out
}

const srv = await serveRepo({ pages: { '/': blankPage('vision gate') }, mounts: { '/px/': cache + '/' }, range: true })
const out = await runInBrowser(srv, inPage, { dir: `/examples/model-${tag}`, GGUF, MMPROJ, pics: PICS, question: QUESTION, nText: N_TEXT, llama, fixturePic: FIXTURE_PIC, nFix: N_FIX })
if (!out?.ok) { srv.close(); console.log('ERROR:', out?.err ?? 'no result'); process.exit(1) }

console.log(`\n${out.ua}: vision file loaded in ${(out.loadMs / 1000).toFixed(1)} s, ${out.gpuMB.toFixed(0)} MB on the GPU`)
const common = (a, b) => { let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++; return i }
for (const r of out.pics) {
  console.log(`${r.name}: ${r.size.join('x')}, ${r.grid.join('x')} = ${r.tokens} tokens, ${(r.ms / 1000).toFixed(2)} s (first ${(r.firstMs / 1000).toFixed(2)} s), ${r.submits} submissions, longest ${Math.round(Math.max(r.slowest, r.firstSlowest))} ms`)
  check('pixels == Pillow', r.sizeOk && r.pixelsOff === 0, r.pixelsOff ? `${r.pixelsOff} values differ` : '')
  check('embeddings == numpy', r.numpy.len && r.numpy.rel < 5e-4, `rel ${r.numpy.rel.toExponential(2)} max|d| ${r.numpy.max.toExponential(2)} cos ${r.numpy.cos.toFixed(7)}`)
  if (r.llama) check('embeddings vs llama.cpp (Metal)', r.llama.len && r.llama.cos > 0.999, `cos ${r.llama.cos.toFixed(6)} rel ${r.llama.rel.toExponential(2)}`)
  check('the same bits when encoded again, and under another time budget', r.sameBits)
  check('longest submission under 2 s', Math.max(r.slowest, r.firstSlowest) < 2000)
  if (r.think !== undefined && llama) {
    // llama-mtmd-cli prints the opened think block and counts its tokens in -n
    const ref = readFileSync(join(cache, `${r.name}.llama.txt`), 'utf8').replace(/^\s*<think>\s*/, '').trimEnd()
    const ours = r.think.trimStart()
    const n = common(ours, ref)
    // Greedy text follows the reference until a near-tie falls the other way: llama.cpp's own
    // two encoder backends (Metal, CPU) part ways too (on the 640x480 picture after 152 of 385
    // characters). The gate asks for 90% of the overlap; the two pictures give 100% and 98%.
    const overlap = Math.min(ours.trimEnd().length, ref.length)
    check(`greedy text follows llama-mtmd-cli (${r.promptTokens} prompt tokens)`, ref.length > 100 && n >= 0.9 * overlap, `${n} of ${overlap} characters identical${n < overlap ? `; then ours "${ours.slice(n, n + 36).replace(/\n/g, '\\n')}", reference "${ref.slice(n, n + 36).replace(/\n/g, '\\n')}"` : ''}`)
  }
}
const t = out.turns
console.log(`two turns: "${t.a1.slice(0, 70)}" / "${t.a2.slice(0, 70)}"`)
check('turns 2 and 3 extend the cache', t.reused.every(Boolean))
check('picture prompt prefilled in two calls (reuseCache) == in one', t.splitEqCold)
check('restored snapshot continues as the live conversation', t.restoreEqLive && t.snapImages?.[0] === 1, `(snapshot ${t.snapMB.toFixed(1)} MB of K/V)`)

// llama-server: the same two-turn conversation (image, our first reply, a second question),
// and the fixture picture's single turn
let fixtureRef = ''
if (has('llama-server')) {
  const port = 18000 + Math.floor(Math.random() * 2000)
  const server = spawn('llama-server', ['-m', join(dir, GGUF), '--mmproj', join(dir, MMPROJ), '-ngl', '99', '--port', String(port), '-c', '4096', '--no-webui'], { stdio: 'ignore' })
  try {
    let up = false
    for (let i = 0; i < 120 && !up; i++) { await new Promise((r) => setTimeout(r, 500)); up = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.ok, () => false) }
    if (!up) throw new Error('llama-server did not come up')
    const pic = (name) => ({ type: 'image_url', image_url: { url: `data:image/png;base64,${readFileSync(join(REPO, 'test-fixtures', 'vision', `${name}.png`)).toString('base64')}` } })
    const ask = async (messages, n) => ((await (await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ messages, temperature: 0, max_tokens: n, cache_prompt: false, chat_template_kwargs: { enable_thinking: false } }) })).json()).choices?.[0]?.message?.content ?? '')
    const ref = (await ask([{ role: 'user', content: [pic(PICS[0].name), { type: 'text', text: QUESTION }] }, { role: 'assistant', content: t.a1 }, { role: 'user', content: 'What colors are in it?' }], 48)).trim()
    check('second turn, the conversation rendered cold == llama-server', ref.length > 0 && ref === t.cold2.trim(), ref === t.cold2.trim() ? `"${ref.slice(0, 80)}"` : `ours "${t.cold2.trim().slice(0, 90)}" / reference "${ref.slice(0, 90)}"`)
    fixtureRef = await ask([{ role: 'user', content: [pic(FIXTURE_PIC), { type: 'text', text: QUESTION }] }], N_FIX)
    check(`${FIXTURE_PIC}: reply == llama-server`, fixtureRef.length > 0 && fixtureRef.trim() === out.fixture.text.trim(), fixtureRef.trim() === out.fixture.text.trim() ? `"${fixtureRef.trim().slice(0, 80)}"` : `ours "${out.fixture.text.trim().slice(0, 90)}" / reference "${fixtureRef.trim().slice(0, 90)}"`)
  } catch (e) {
    check('llama-server reference', false, String(e.message))
  } finally {
    server.kill()
  }
} else console.log('  [skip] llama-server is not on PATH: no reference for the second turn')
console.log(`two pictures in one turn (${out.both.promptTokens} prompt tokens): "${out.both.text.slice(0, 160)}"`)
check('two pictures in one turn: a reply that names both', /rectangle|circle|shape/i.test(out.both.text) && /chart|bar|graph/i.test(out.both.text))
console.log(`default activation (${out.dflt.activation}): "${out.dflt.text.slice(0, 110)}" ${out.dflt.tps.toFixed(0)} tok/s, prefill ${(out.dflt.prefillMs / 1000).toFixed(1)} s`)
check('default activation: a reply about the picture', /rectangle|circle/i.test(out.dflt.text))
check('no GPU device loss', !out.lost, out.lost ?? '')
srv.close()
if (process.argv.includes('--write-fixture')) {
  if (fail || !out.fixture || !has('llama-server')) console.log('fixture NOT written: it needs a passing run and llama-server')
  else {
    const fx = join(REPO, 'test-fixtures', `forward-${tag}`)
    copyFileSync(join(cache, `${FIXTURE_PIC}.emb`), join(fx, 'vision-emb.bin'))
    writeFileSync(join(fx, 'vision.json'), JSON.stringify({
      image: `${FIXTURE_PIC}.png`, grid: out.fixture.grid, question: QUESTION, emb: 'vision-emb.bin',
      emb_source: 'tools/reference-vision.py (Pillow resize, float64 numpy tower) on Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf; i32 tokens, i32 width, f32 rows',
      known_good_text: fixtureRef,
      known_good_source: `llama.cpp ${/build \d+/.exec(spawnSync('llama-server', ['--version'], { encoding: 'utf8' }).stderr ?? '')?.[0] ?? ''} (llama-server, temperature 0, thinking off, ${N_FIX} tokens), ${GGUF} + ${MMPROJ}`,
    }, null, 1) + '\n')
    console.log(`fixture written: test-fixtures/forward-${tag}/vision.json + vision-emb.bin`)
  }
}
console.log(fail ? `\nVISION LIVE GATE (${browserName()}): ${fail} FAILED` : `\nVISION LIVE GATE PASS (${browserName()})`)
process.exit(fail ? 1 : 0)
