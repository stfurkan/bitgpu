// Gate for a real Ternary-Bonsai-2 model (`npm run test:t2`): the built engine against two
// independent references.
//
//   numpy   test-fixtures/forward-<tag>: embed / layer 0 / final norm / logits from
//           tools/reference-qwen35.py, which evaluates the model in the PLAIN basis (it unrotates
//           the weights; the engine rotates activations)
//   llama.cpp   the greedy continuation recorded in the fixture's params.json (known_good)
//
// What it checks, on examples/model-<tag> (the committed manifest + the PQ2_0 weights):
//   1. forward() stages against the numpy fixture, and the same argmax
//   2. greedy decode == the llama.cpp tokens, with subgroups and on the no-subgroup path
//   3. decode == teacher-forced prefill; the sampled path == greedy
//   4. a long prompt: default segments == pinned 16-token segments
//   5. q8 KV cache: engaged, and the greedy tokens still follow the reference
//   6. snapshot: restore into a fresh engine and continue == a cold full prefill
//   7. fromGguf() on the staged .gguf deep-equals the committed manifest and aux, and an engine
//      built from it produces the same tokens; on that engine the chat layer end to end (when the
//      tokenizer is staged): the prompt == llama.cpp's ids, greedy reply, cache reuse, thinking,
//      sampling, and tool calls in the XML protocol (a forced call with $ref'd, nullable and
//      length-bounded parameters, toolChoice 'required' with maxToolCalls, the results of the
//      calls given back extending the cache)
//   8. other packings of the same weights, when the files are staged next to it (they are not on
//      CI): Q2_0 through fromGguf == the llama.cpp tokens; PTQ1_0 (expanded to 2-bit at load)
//      == the PQ2_0 logits bit for bit
//   9. pictures, when the model's vision file is staged and the fixture has a vision.json (the
//      2B): bitgpu/vision's embeddings of a small picture == the numpy reference, the greedy
//      reply about it == llama.cpp's, a follow-up extends the cache, and at the engine level
//      (token ids and rows) a split prompt through reuseCache == the same prompt cold.
//      scripts/verify-vision-live.mjs is the full local version and writes this fixture
//
//   node scripts/verify-t2.mjs [tag]        default tag: t2-2b-gguf
// Needs system Chrome + WebGPU and a staged model (node scripts/stage-model.mjs <tag>).
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { REPO as root, blankPage, launchChrome, serveRepo } from './lib/harness.mjs'

const tag = process.argv[2] ?? 't2-2b-gguf'
const modelDir = join(root, 'examples', `model-${tag}`)
const fx = join(root, 'test-fixtures', `forward-${tag}`)
if (!existsSync(join(root, 'dist', 'index.js'))) { console.log('build first: npm run build'); process.exit(1) }
if (!existsSync(join(modelDir, 'manifest.json'))) { console.log(`stage the model first: node scripts/stage-model.mjs ${tag}`); process.exit(1) }
const manifest = JSON.parse(readFileSync(join(modelDir, 'manifest.json'), 'utf8'))
const params = JSON.parse(readFileSync(join(fx, 'params.json'), 'utf8'))
const f32 = (n) => new Float32Array(readFileSync(join(fx, n)).buffer.slice(0))
const gold = { embed: f32('embed.bin'), layer0: f32('layer0.bin'), finalnorm: f32('finalnorm.bin'), logits: f32('logits.bin') }
// other packings of the same weights, if staged beside the gated file
const sibling = (pack) => manifest.data_file.replace(/-(PQ2_0|Q2_0|PTQ1_0)\.gguf$/, `-${pack}.gguf`)
// the chat check needs the tokenizer next to the manifest (stage-model.mjs puts it there)
const question = existsSync(join(modelDir, 'tokenizer.json')) ? (/<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>/.exec(params.prompt ?? '')?.[1] ?? null) : null
const extra = ['Q2_0', 'PTQ1_0'].map(sibling).filter((f) => f !== manifest.data_file && existsSync(join(modelDir, f)))
// the picture checks: a recorded fixture, the vision file the manifest names, and the tokenizer
const visionFx = existsSync(join(fx, 'vision.json')) ? JSON.parse(readFileSync(join(fx, 'vision.json'), 'utf8')) : null
const vision = visionFx && question !== null && manifest.vision?.mmproj && existsSync(join(modelDir, manifest.vision.mmproj)) ? visionFx : null

// Range requests answered: fromGguf reads the header by range
const server = await serveRepo({ pages: { '/blank.html': blankPage('t2 gate') }, range: true })
const base = server.base

// Runs in the page. One engine alive at a time (the gate also runs on 7 GB hosted runners).
const pageRun = async ({ base, tag, ids, nGen, extra, question, vision, KG }) => {
  const errors = []
  let stage = 'load' // what the run is doing, for the failure message
  try {
    const { createEngine } = await import(`${base}/dist/index.js`)
    const { fromGguf } = await import(`${base}/dist/gguf.js`)
    const url = `${base}/examples/model-${tag}`
    const out = { errors }
    // the engine reports an uncaptured WebGPU error (a validation failure it did not expect) on the console
    { const ce = console.error.bind(console); console.error = (...a) => { if (/uncaptured WebGPU error/.test(String(a[0]))) errors.push(String(a[0]).slice(0, 200)); ce(...a) } }
    // a lost GPU device says why (and what the run was doing) instead of a bare mapAsync failure
    const watch = (e) => { e.device?.addEventListener?.('uncapturederror', (ev) => errors.push(String(ev.error?.message ?? ev))); e.lost?.then((info) => { if (info.reason !== 'destroyed') errors.push(`DEVICE LOST during "${stage}": ${info.reason || '?'} - ${info.message}`) }) } // 'destroyed' is our own dispose()
    const bits = (f) => { const u = new Uint32Array(f.buffer, f.byteOffset, f.length); let h = 2166136261; for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619); return (h >>> 0).toString(16) }
    const greedyRef = async (e, prompt, n) => { // teacher-forced greedy through forward()
      const seq = prompt.slice(), ref = []
      for (let i = 0; i < n; i++) {
        const fr = await e.forward(seq), V = fr.logits.length / seq.length
        const last = fr.logits.subarray((seq.length - 1) * V)
        let am = 0; for (let j = 1; j < V; j++) if (last[j] > last[am]) am = j
        ref.push(am); seq.push(am)
      }
      return ref
    }
    const t0 = performance.now()
    const engine = await createEngine({ modelUrl: url })
    watch(engine)
    out.loadMs = performance.now() - t0
    out.sg = engine.capabilities.useSubgroups
    out.act = engine.capabilities.activation
    stage = 'forward'
    const r = await engine.forward(ids)
    const V = r.vocab
    out.embed = [...r.embed]; out.layer0 = [...r.layer0]; out.finalnorm = [...r.finalnorm]
    out.logitsLast2 = [...r.logits.subarray((ids.length - 2) * V)]
    out.logitsHash = bits(r.logits)
    engine.resetCache()
    stage = 'greedy decode'
    const g = await engine.generate(ids, { maxTokens: nGen })
    out.gen = g.tokens; out.tps = g.tokensPerSecond; out.prefillMs = g.prefillMs
    stage = 'teacher-forced reference'
    out.ref6 = await greedyRef(engine, ids, 6)
    engine.resetCache()
    out.samp = (await engine.generate(ids, { maxTokens: 12, temperature: 0.01, topK: 1, seed: 1 })).tokens
    stage = 'long prompt'
    // long prompt (the reply fed back as context): default segments vs pinned 16-token segments
    const long = []
    while (long.length < 200) long.push(...ids, ...g.tokens)
    engine.resetCache()
    out.long = (await engine.generate(long.slice(0, 200), { maxTokens: 8 })).tokens
    globalThis.__SEG = 16
    engine.resetCache()
    out.long16 = (await engine.generate(long.slice(0, 200), { maxTokens: 8 })).tokens
    delete globalThis.__SEG
    stage = 'decode across 1024 positions'
    // a decode that crosses 1024 cached positions inside a batch of steps (the attention scratch
    // used to be replaced there, which lost the batch): pipelined == one batch at a time
    {
      const deep = []
      while (deep.length < 1016) deep.push(...long)
      out.cross1024 = true
      for (const n of [1013, 1015]) { // the crossing lands inside a batch of four steps, at two offsets
        engine.resetCache()
        const a = (await engine.generate(deep.slice(0, n), { maxTokens: 20 })).tokens
        globalThis.__DECODE_PIPE = 1
        engine.resetCache()
        const b = (await engine.generate(deep.slice(0, n), { maxTokens: 20 })).tokens
        delete globalThis.__DECODE_PIPE
        if (!(JSON.stringify(a) === JSON.stringify(b) && a.length === 20)) out.cross1024 = false
      }
      engine.resetCache()
    }
    stage = 'sampled decode, GPU draw'
    // sampled decode with the draw on the GPU: deterministic, equal to one batch at a time and to
    // the CPU draw, and a stop-cut turn leaves the state the one-batch-at-a-time route reaches
    {
      const SO = { temperature: 0.8, topK: 20, topP: 0.9, minP: 0.02, repetitionPenalty: 1.1, seed: 5 }
      const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b)
      const runS = async (o = {}, hook = {}) => { Object.assign(globalThis, hook); engine.resetCache(); try { return (await engine.generate(ids, { ...SO, maxTokens: 16, ...o })).tokens } finally { for (const k of Object.keys(hook)) delete globalThis[k] } }
      const freeS = await runS()
      const d2 = ids.slice(0, 3)
      const s = { det: eq(freeS, await runS()) && !eq(freeS, await runS({ seed: 6 })), pipe: eq(freeS, await runS({}, { __DECODE_PIPE: 1 })), cpu: eq(freeS, await runS({}, { __GPU_SAMPLE: false })), stops: [], tried: [] }
      for (let pos = 0; pos < 16 && s.tried.length < 4; pos++) {
        if (freeS.indexOf(freeS[pos]) !== pos) continue
        s.tried.push(pos)
        const g = await runS({ stopTokens: [freeS[pos]] })
        const c = (await engine.generate(d2, { ...SO, maxTokens: 6, reuseCache: true })).tokens
        // the reference: the same tokens decoded one batch at a time, then the same reuse turn
        globalThis.__DECODE_PIPE = 1
        engine.resetCache()
        const g1 = (await engine.generate(ids, { ...SO, maxTokens: pos })).tokens
        delete globalThis.__DECODE_PIPE
        const c1 = (await engine.generate(d2, { ...SO, maxTokens: 6, reuseCache: true })).tokens
        if (!eq(g, freeS.slice(0, pos)) || !eq(g, g1) || !eq(c, c1)) s.stops.push(pos)
      }
      out.sampledGpu = s
      engine.resetCache()
    }
    stage = 'snapshot'
    // snapshot: save after a turn, restore into a fresh engine, continue with reuse
    engine.resetCache()
    const g1 = (await engine.generate(ids, { maxTokens: 6 })).tokens
    const snap = await engine.saveCache()
    out.snapBytes = snap.data.byteLength
    const delta = ids.slice(0, 3)
    engine.resetCache()
    out.snapFull = (await engine.generate([...ids, ...g1, ...delta], { maxTokens: 6 })).tokens
    engine.dispose()
    const eR = await createEngine({ modelUrl: url })
    watch(eR)
    await eR.restoreCache(snap)
    out.snapRestored = (await eR.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
    eR.dispose()
    stage = 'float engine'
    // the float decode kernels (activation 'f32'): what the integer path falls back to
    const eF = await createEngine({ modelUrl: url, activation: 'f32' })
    watch(eF)
    out.f32mode = eF.capabilities.activation
    const gF = await eF.generate(ids, { maxTokens: nGen })
    out.f32Gen = gF.tokens; out.f32Tps = gF.tokensPerSecond
    eF.dispose()
    stage = 'integer vs float per matmul'
    // integer decode against the float kernels on the same inputs: every matmul's signal-to-noise
    // over the prompt's first positions
    const eS = await createEngine({ modelUrl: url })
    watch(eS)
    out.snr = Infinity
    for (let i = 0; i < Math.min(8, ids.length); i++) for (const [, db] of (await eS.debugStep(ids[i], i, { snr: i % 2 === 1 })).snr) out.snr = Math.min(out.snr, db)
    eS.dispose()
    stage = 'no-subgroup engine'
    // no-subgroup path
    const eN = await createEngine({ modelUrl: url, forceNoSubgroups: true })
    watch(eN)
    const gN = await eN.generate(ids, { maxTokens: nGen })
    out.nosgGen = gN.tokens; out.nosgTps = gN.tokensPerSecond
    eN.dispose()
    stage = 'q8 engine'
    // q8 KV cache
    const e8 = await createEngine({ modelUrl: url, kvCache: 'q8' })
    watch(e8)
    out.q8mode = e8.capabilities.kvCache
    out.q8scores = e8.attScores
    out.q8Gen = (await e8.generate(ids, { maxTokens: nGen })).tokens
    e8.dispose()
    stage = 'fromGguf engine'
    // the same file through fromGguf (header parse in the page): manifest + aux, and an engine
    const m = await (await fetch(`${url}/manifest.json`)).json()
    const parsed = await fromGguf(`${url}/${m.data_file}`, { mmproj: m.vision?.mmproj })
    out.ggufManifestEq = JSON.stringify(parsed.manifest) === JSON.stringify(m)
    const auxWant = new Uint8Array(await (await fetch(`${url}/${m.aux_file}`)).arrayBuffer())
    out.ggufAuxEq = parsed.aux.length === auxWant.length && parsed.aux.every((v, i) => v === auxWant[i])
    const eG = await createEngine({ ...parsed })
    watch(eG)
    out.ggufGen = (await eG.generate(ids, { maxTokens: 16 })).tokens
    stage = 'chat'
    // the chat layer end to end (tokenizer files + the model's template + this engine)
    if (question !== null) {
      const { createChat, BONSAI2_SAMPLING } = await import(`${base}/dist/chat.js`)
      const chat = await createChat(eG, { modelUrl: url })
      const c1 = await chat.send([{ role: 'user', content: question }], { maxTokens: nGen })
      const turn2 = [{ role: 'user', content: question }, { role: 'assistant', content: c1.text }, { role: 'user', content: 'Now say it in five words.' }]
      const c2 = await chat.send(turn2, { maxTokens: 16 })
      const th = (seed) => chat.send([{ role: 'user', content: 'What is 17 + 26?' }], { think: true, maxTokens: 40, seed, ...BONSAI2_SAMPLING.thinking })
      const t1 = await th(1), t1b = await th(1)
      // temperature 1 must sample: an open-ended prompt under a few seeds cannot give one reply
      const open = []
      for (const seed of [1, 2, 3]) open.push((await chat.send([{ role: 'user', content: 'Write one sentence about any animal you like.' }], { maxTokens: 24, seed, temperature: 1, topK: 20, topP: 0.95 })).text)
      // tools in the XML protocol (0.30 forms): a forced call whose parameters are a $ref'd
      // enum, a nullable integer and a nullable string; toolChoice 'required' with maxToolCalls;
      // the results of several calls given back extend the cache
      const TOOLS = [
        { type: 'function', function: { name: 'get_weather', description: 'Get the current weather for a city.', parameters: { type: 'object', required: ['city', 'unit', 'days'], additionalProperties: false,
          properties: { city: { type: 'string' }, unit: { $ref: '#/$defs/Unit' }, days: { type: ['integer', 'null'], minimum: 1, maximum: 7 }, note: { anyOf: [{ type: 'string', maxLength: 40 }, { type: 'null' }] } },
          $defs: { Unit: { type: 'string', enum: ['celsius', 'fahrenheit'] } } } } },
        { type: 'function', function: { name: 'get_time', description: 'Get the current local time in a city.', parameters: { type: 'object', required: ['city'], additionalProperties: false, properties: { city: { type: 'string' } } } } },
      ]
      const wq = [{ role: 'user', content: 'What is the weather in Paris and what time is it in Tokyo?' }]
      const f = await chat.send(wq, { tools: TOOLS, toolChoice: { name: 'get_weather' }, maxTokens: 96 })
      const rq = await chat.send(wq, { tools: TOOLS, toolChoice: 'required', maxToolCalls: 2, maxTokens: 160 })
      let back = null
      if (rq.toolCalls.length && rq.toolCalls.every((c) => c.name)) {
        const conv = [...wq, { role: 'assistant', content: rq.text, tool_calls: rq.toolCalls }, ...rq.toolCalls.map((c, i) => ({ role: 'tool', content: c.name === 'get_time' ? '{"time": "21:05"}' : `{"temp_c": ${18 + i}, "sky": "clear"}` }))]
        const b = await chat.send(conv, { tools: TOOLS, maxTokens: 40 })
        back = { reused: b.reusedCache, text: b.text, calls: b.toolCalls.length }
      }
      out.chat = { input: c1.inputTokenIds, tokens: c1.tokens, text: c1.text, reuse2: c2.reusedCache, text2: c2.text,
        think: t1.thinkText, thinkVisible: t1.text, sameSeed: JSON.stringify(t1.tokens) === JSON.stringify(t1b.tokens), open,
        sampling: eG.capabilities.sampling ?? null,
        forced: { calls: f.toolCalls.map((c) => ({ name: c.name, arguments: c.arguments })), text: f.text, finish: f.finishReason },
        required: { calls: rq.toolCalls.map((c) => ({ name: c.name, arguments: c.arguments })), text: rq.text, finish: rq.finishReason, firstTokenIsCall: rq.tokens[0] === chat.tokenizer.tokenToId('<tool_call>') },
        back }
    }
    stage = 'vision'
    if (vision) {
      const { createVision } = await import(`${base}/dist/vision.js`)
      const { createChat } = await import(`${base}/dist/chat.js`)
      const v = await createVision(eG) // no URL: the manifest names the file, next to the weights
      const blob = await (await fetch(`${base}/test-fixtures/vision/${vision.image}`)).blob()
      const e = await v.encode(blob)
      const gold = new Float32Array((await (await fetch(`${base}/test-fixtures/forward-${tag}/${vision.emb}`)).arrayBuffer()).slice(8))
      let d2 = 0, n2 = 0
      for (let i = 0; i < gold.length; i++) { d2 += (e.rows[i] - gold[i]) ** 2; n2 += gold[i] ** 2 }
      const chat = await createChat(eG, { modelUrl: url, vision: v })
      const u = { role: 'user', content: [{ type: 'image', image: blob }, { type: 'text', text: vision.question }] }
      const r1 = await chat.send([u], { maxTokens: 40 })
      const conv = [u, { role: 'assistant', content: r1.text }, { role: 'user', content: 'What colors are in it?' }]
      const r2 = await chat.send(conv, { maxTokens: 24 })
      // The engine's own invariant, on the prompt the chat built: the rows of the picture and the
      // text after it prefilled in two calls == in one. (A chat follow-up is not compared with a
      // cold render: the template writes a past assistant turn differently from a live one.)
      const pad = chat.tokenizer.tokenToId('<|image_pad|>'), pids = r1.inputTokenIds, at = pids.indexOf(pad)
      const embeds = [{ at, rows: e.rows, grid: e.grid }], cut = at + e.tokens + 2
      const cold = (await eG.generate(pids, { embeds, maxTokens: 12 })).tokens
      await eG.generate(pids.slice(0, cut), { embeds, maxTokens: 0 })
      const split = (await eG.generate(pids.slice(cut), { reuseCache: true, maxTokens: 12 })).tokens
      out.vision = { grid: e.grid, len: e.rows.length === gold.length, rel: Math.sqrt(d2 / n2), ms: e.ms, slowest: e.stats.slowestMs, text: r1.text, promptTokens: r1.inputTokenIds.length,
        reused: r2.reusedCache, splitEqCold: JSON.stringify(split) === JSON.stringify(cold), text2: r2.text, url: v.info.url, activation: eG.capabilities.activation }
      v.dispose()
    }
    eG.dispose()
    stage = 'other packings'
    // other packings of the same weights
    out.extra = []
    for (const f of extra) {
      const p = await fromGguf(`${url}/${f}`, { mmproj: m.vision?.mmproj })
      const asBuilt = JSON.stringify(p.manifest) // before the engine sees it
      const eX = await createEngine({ ...p })
      watch(eX)
      const rx = await eX.forward(ids)
      eX.resetCache()
      const gx = (await eX.generate(ids, { maxTokens: nGen })).tokens
      const x = { file: f, container: p.manifest.tensors.embed_tokens.container, hash: bits(rx.logits), gen: gx, manifest: asBuilt }
      eX.dispose()
      if (x.container !== 'ptq1_0') {
        // the float kernels on the same file, and where integer decode leaves the reference:
        // the float logits of the two tokens at that step (teacher-forced on the reference)
        const pf = await fromGguf(`${url}/${f}`, { mmproj: m.vision?.mmproj })
        const eF = await createEngine({ ...pf, activation: 'f32' })
        watch(eF)
        x.f32Gen = (await eF.generate(ids, { maxTokens: nGen })).tokens
        let n = 0
        while (n < KG.length && gx[n] === KG[n]) n++
        if (n < KG.length) {
          eF.resetCache()
          const seq = ids.concat(KG.slice(0, n))
          const fr = await eF.forward(seq), V = fr.logits.length / seq.length, o = (seq.length - 1) * V
          x.tie = { at: n, ref: KG[n], got: gx[n], lRef: fr.logits[o + KG[n]], lGot: fr.logits[o + gx[n]] }
        }
        eF.dispose()
      }
      out.extra.push(x)
    }
    return { ok: true, ...out }
  } catch (e) { await new Promise((r) => setTimeout(r, 200)); return { ok: false, error: `during "${stage}": ${String(e && e.stack || e)}`, errors } }
}

const browser = await launchChrome()
let fail = 0
const check = (name, ok, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`); if (!ok) fail++ }
try {
  const page = await browser.newPage()
  page.on('pageerror', (e) => console.log('  [pageerror]', String(e)))
  await page.goto(`${base}/blank.html`)
  const KG = params.known_good
  const t = await page.evaluate(pageRun, { base, tag, ids: params.ids, nGen: KG.length, extra, question, vision, KG })
  const A = manifest.arch
  console.log(`===== ${tag}: ${manifest.data_file} (${manifest.tensors.embed_tokens.container}, ${A.layers} layers, hidden ${A.hidden}, Hadamard v${A.hadamard?.version} block ${A.hadamard?.block_size}) =====`)
  if (!t.ok) {
    console.log(`  [FAIL] the run threw: ${t.error}`)
    for (const m of t.errors ?? []) console.log(`    ${m}`)
    fail++
  } else {
    console.log(`  load ${(t.loadMs / 1000).toFixed(1)} s, subgroups=${t.sg}, prefill ${t.prefillMs.toFixed(0)} ms (${params.ids.length} tokens), decode ${t.tps.toFixed(1)} tok/s integer (no-subgroup ${t.nosgTps.toFixed(1)}), ${t.f32Tps.toFixed(1)} float`)
    const cmp = (a, b) => { let mad = 0, dot = 0, na = 0, nb = 0; for (let i = 0; i < b.length; i++) { mad = Math.max(mad, Math.abs(a[i] - b[i])); dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] } return { mad, cos: dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9) } }
    const stage = (label, got, want, tol) => { const c = cmp(got, want); check(`${label.padEnd(10)} vs numpy  max|Δ|=${c.mad.toExponential(2)} cos=${c.cos.toFixed(6)}`, got.length === want.length && c.mad < tol && c.cos > 0.9999) }
    stage('embed', t.embed, gold.embed, 1e-4)
    stage('layer0', t.layer0, gold.layer0, 1e-3) //       measured on an M1: 5e-6
    stage('finalnorm', t.finalnorm, gold.finalnorm, 1e-2) // 1e-4
    stage('logits', t.logitsLast2, gold.logits, 1e-2) //    4e-5; the fixture keeps the last two positions
    let am = 0
    const o = t.logitsLast2.length - A.vocab
    for (let j = 1; j < A.vocab; j++) if (t.logitsLast2[o + j] > t.logitsLast2[o + am]) am = j
    check('argmax(last) == numpy', am === params.argmax_last, `${am}`)
    const lead = (a) => { let n = 0; while (n < KG.length && a[n] === KG[n]) n++; return n }
    check("integer decode is what runs by default (activation 'int8')", t.act === 'int8', t.act)
    check(`greedy decode == llama.cpp (${KG.length} tokens)`, lead(t.gen) === KG.length, `${lead(t.gen)}/${KG.length}`)
    check(`float decode (activation 'f32') == llama.cpp`, t.f32mode === 'f32' && lead(t.f32Gen) === KG.length, `${lead(t.f32Gen)}/${KG.length}`)
    check('integer vs float kernel on the same input, every matmul >= 38 dB', t.snr >= 38, `worst ${t.snr.toFixed(1)} dB`)
    check('no-subgroup greedy decode == llama.cpp', lead(t.nosgGen) === KG.length, `${lead(t.nosgGen)}/${KG.length}`)
    check('decode == teacher-forced prefill', JSON.stringify(t.ref6) === JSON.stringify(t.gen.slice(0, 6)), JSON.stringify(t.ref6))
    check('sampled path == greedy', JSON.stringify(t.samp) === JSON.stringify(t.gen.slice(0, 12)))
    check('200-token prompt: default segments == 16-token segments', JSON.stringify(t.long) === JSON.stringify(t.long16), JSON.stringify(t.long))
    check('snapshot restore + continue == cold prefill', JSON.stringify(t.snapRestored) === JSON.stringify(t.snapFull), `${JSON.stringify(t.snapRestored)} (${t.snapBytes} B)`)
    // q8 rounds K/V to 8 bits: the tokens follow the reference until the first near-tie
    check(`q8 KV cache engaged, greedy tokens follow the reference`, t.q8mode === 'q8' && lead(t.q8Gen) >= 16, `${lead(t.q8Gen)}/${KG.length}, scores kernel ${t.q8scores}`)
    {
      const s = t.sampledGpu
      check('sampled, GPU draw: same seed same tokens, another seed other tokens', s.det)
      check('decode across 1024 positions: pipelined batches == one batch at a time', t.cross1024 === true)
      check('sampled, GPU draw: pipelined batches == one batch at a time', s.pipe)
      check('sampled, GPU draw (f32) == CPU draw (f64), same seed', s.cpu)
      check(`sampled, GPU draw: stop token at positions ${s.tried.join(',')}, then a sampled reuse turn == the unpipelined route`, s.stops.length === 0 && s.tried.length >= 3, `failed at ${s.stops.join(',') || '-'}`)
    }
    check('fromGguf(staged .gguf) == committed manifest and aux', t.ggufManifestEq && t.ggufAuxEq)
    check('engine from fromGguf: same tokens', JSON.stringify(t.ggufGen) === JSON.stringify(t.gen.slice(0, 16)))
    if (t.chat) {
      const c = t.chat
      check('chat: the rendered prompt tokenizes to the llama.cpp ids', JSON.stringify(c.input) === JSON.stringify(params.ids))
      check('chat: greedy reply == llama.cpp', lead(c.tokens) === KG.length, `${lead(c.tokens)}/${KG.length} ${JSON.stringify(c.text.slice(0, 60))}`)
      check('chat: second turn extends the cache and answers', c.reuse2 === true && c.text2.trim().length > 0, JSON.stringify(c.text2.slice(0, 60)))
      check('chat: thinking turn at the card settings reasons into the think channel', c.think.trim().length > 0, JSON.stringify(c.think.slice(0, 60)))
      check('chat: a seeded sampled turn repeats exactly', c.sameSeed)
      check('chat: temperature 1 samples (three seeds, not one reply)', new Set(c.open).size > 1, JSON.stringify(c.open.map((x) => x.slice(0, 40))))
      check('manifest carries the publisher sampling', c.sampling?.temperature === 1 && c.sampling?.topK === 20 && c.sampling?.topP === 0.95, JSON.stringify(c.sampling))
      // the call's structure is guaranteed; which tool and values the model picks is its judgment
      const weatherOk = (a) => typeof a.city === 'string' && a.city.length > 0 && ['celsius', 'fahrenheit'].includes(a.unit) && (a.days === null || (Number.isInteger(a.days) && a.days >= 1 && a.days <= 7))
        && (a.note === undefined || a.note === null || (typeof a.note === 'string' && [...a.note].length <= 40)) && Object.keys(a).every((k) => ['city', 'unit', 'days', 'note'].includes(k))
      const callOk = (x) => (x.name === 'get_weather' && weatherOk(x.arguments)) || (x.name === 'get_time' && typeof x.arguments.city === 'string' && Object.keys(x.arguments).length === 1)
      const fc = c.forced
      check('chat tools (XML): forced call with a $ref enum, a nullable integer and a nullable string parameter is schema-valid', fc.calls.length === 1 && fc.calls[0].name === 'get_weather' && weatherOk(fc.calls[0].arguments) && fc.text === '' && fc.finish === 'tool_calls', JSON.stringify(fc.calls))
      const rc = c.required
      check("chat tools (XML): toolChoice 'required' opens with a call, maxToolCalls 2 holds, every call valid", rc.firstTokenIsCall && rc.calls.length >= 1 && rc.calls.length <= 2 && rc.calls.every(callOk), `${JSON.stringify(rc.calls)} text ${JSON.stringify(rc.text.slice(0, 60))}`)
      check('chat tools (XML): one result per call given back extends the cache and the model answers', c.back !== null && c.back.reused === true && (c.back.text.trim().length > 0 || c.back.calls > 0), JSON.stringify(c.back))
    } else console.log('  [skip] chat checks: no tokenizer.json staged beside the model')
    for (const x of t.extra) {
      // a packing with its own committed manifest (models/<name>-<packing>-gguf, used by the demo page)
      const own = join(root, 'models', x.file.replace(/\.gguf$/, '-gguf').toLowerCase(), 'manifest.json')
      if (existsSync(own)) check(`${x.file}: fromGguf == its committed manifest`, x.manifest === JSON.stringify(JSON.parse(readFileSync(own, 'utf8'))))
      if (x.container === 'ptq1_0') check(`${x.file}: trits expanded at load == PQ2_0 logits bit for bit, same tokens`, x.hash === t.logitsHash && JSON.stringify(x.gen) === JSON.stringify(t.gen))
      else {
        // Float decode must give llama.cpp's tokens. Integer decode gives them too, or leaves
        // them where the float logits of the two tokens are within NEAR_TIE of each other: the
        // int8 rounding of the activations decides such a step, and on which side it falls
        // differs between GPUs (this file and prompt: all 48 on Apple, token 22 on NVIDIA
        // under Vulkan, where the two logits are 0.021 apart).
        const NEAR_TIE = 0.05
        check(`${x.file} (${x.container}): float decode == llama.cpp`, lead(x.f32Gen) === KG.length, `${lead(x.f32Gen)}/${KG.length}`)
        const gap = x.tie ? Math.abs(x.tie.lRef - x.tie.lGot) : 0
        check(`${x.file} (${x.container}): integer decode == llama.cpp, or leaves it at a near-tie (float logits within ${NEAR_TIE})`, lead(x.gen) === KG.length || gap <= NEAR_TIE,
          x.tie ? `${lead(x.gen)}/${KG.length}: at token ${x.tie.at} the reference's ${x.tie.ref} has ${x.tie.lRef.toFixed(4)}, ours ${x.tie.got} has ${x.tie.lGot.toFixed(4)} (${gap.toFixed(4)} apart)` : `${lead(x.gen)}/${KG.length}`)
      }
    }
    if (extra.length === 0) console.log('  [skip] no other packings staged beside the gated file (Q2_0 / PTQ1_0 run locally)')
    if (t.vision) {
      const v = t.vision, want = vision.known_good_text.trim(), got = v.text.trim()
      console.log(`  picture ${vision.image}: ${v.grid.join('x')} tokens in ${(v.ms / 1000).toFixed(2)} s (longest submission ${Math.round(v.slowest)} ms), ${v.promptTokens} prompt tokens, ${v.activation} decode`)
      check('vision: the manifest names the vision file next to the weights', v.url.endsWith(`/${manifest.vision.mmproj}`))
      check('vision: embeddings == numpy', v.len && v.grid.join() === vision.grid.join() && v.rel < 5e-4, `rel ${v.rel.toExponential(2)}`)
      check('vision: greedy reply about the picture == llama.cpp', got.length > 20 && (got === want || want.startsWith(got) || got.startsWith(want)), got === want ? JSON.stringify(got.slice(0, 90)) : `ours ${JSON.stringify(got.slice(0, 110))} / reference ${JSON.stringify(want.slice(0, 110))}`)
      check('vision: a follow-up extends the cache and answers about the picture', v.reused && /red|blue|white/i.test(v.text2), JSON.stringify(v.text2.slice(0, 80)))
      check('vision: picture prompt prefilled in two calls (reuseCache) == in one', v.splitEqCold)
    } else if (visionFx) console.log(`  [skip] pictures: ${manifest.vision?.mmproj ?? 'the vision file'} is not staged beside the model`)
    check('no uncaptured WebGPU error', t.errors.length === 0, t.errors.slice(0, 3).join(' | '))
  }
} finally {
  await browser.close()
  server.close()
}
console.log(fail === 0 ? '\nTERNARY MODEL GATE PASS' : `\n${fail} CHECK(S) FAILED`)
process.exit(fail === 0 ? 0 : 1)
