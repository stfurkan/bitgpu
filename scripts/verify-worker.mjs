// Gate for bitgpu/worker and bitgpu/worker/host (`npm run test:worker`), in the browser BROWSER
// names (chrome by default, firefox, safari) through scripts/lib/harness.mjs, once without
// cross-origin isolation and once under COOP same-origin + COEP require-corp (the worker scripts
// and every file they import served with the headers too; crossOriginIsolated asserted).
//
// The page side is the built dist/worker.js; the worker is a module worker served by this script
// that calls serveWorker() from dist/worker-host.js (with createVision and openModelCache, or
// text-only), plus test hooks: it records every GPU device the worker requests and whether it was
// destroyed, can destroy the device on the next queue submit or at once (a device loss), can
// leave a rejection unhandled, and can answer a request in its own (malformed) words.
//
//   - parity with bitgpu/chat on the main thread, on the synthetic hybrid (tools/gen-synth-qwen35.py
//     with a byte tokenizer and the Ternary-Bonsai-2 template) and on Bonsai-1.7B when it is staged:
//     the same tokens greedy and with seeded sampling, a cache-reusing second turn, stream(),
//     tools (forced call, XML format), format with a $ref and a nullable member (resolved in the
//     worker), countTokens, save / restore (the same KV bytes; transferred; a second restore of
//     the same snapshot refused), reset, load progress, onText order, checkWebGPU in the worker
//   - pictures: eager and lazy vision (a picture before loadVision rejects; vision progress), as
//     raw pixels, ImageData, a Blob, a transferred ImageBitmap and a canvas, the same tokens as
//     the main thread; a second turn names the picture without sending it again; a text-only host
//     refuses pictures and the cache clearly
//   - a second load(): the replaced chat's running and later calls reject, its device is
//     destroyed before the new model loads, exactly one device lives afterwards; an aborted load
//     rejects with the abort reason and leaves no device
//   - abort mid-stream and before the send, as the main thread does
//   - device loss in the worker: DeviceLostError (instanceof the class bitgpu exports, with info),
//     client.lost, later calls rejected, a new load() works; with recover: a loss before output
//     is retried with the same tokens, one after output rejects and the next call works
//   - recover with a lazily loaded encoder: a loss before output is retried on a new engine with
//     a new encoder (the same tokens), one after output rejects, then pictures work again
//   - pending promises: worker.terminate(), a throw at the top level of the worker, an unhandled
//     rejection in it, a messageerror (synthetic: dispatched on the Worker object; a real one
//     could not be made) and client.dispose() reject load / send / stream / save / countTokens at
//     once and later calls too; an unknown request type and another protocol version are answered
//     with errors; a malformed answer is refused
//   - bitgpu/cache in the worker: the second load (and a lazy vision load) make no request
//
//   npm run build && node scripts/verify-worker.mjs [--measure]
//
// --measure (Chrome, needs the staged 1.7B): decode tok/s of the 1.7B on the main thread and in
// the worker, interleaved, in one page. Let the machine cool first; the numbers are thermal.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, faultyFile, firefoxOpener, runInBrowser, serveRepo } from './lib/harness.mjs'

const MEASURE = process.argv.includes('--measure')
const BROWSER = browserName()
if (BROWSER === 'firefox' && !firefoxOpener()) {
  console.log('SKIP: Firefox not found')
  process.exit(77)
}
if (!existsSync(join(REPO, 'dist', 'worker.js'))) { console.log('build first: npm run build'); process.exit(2) }
const SYNTH = join(REPO, 'examples', 'model-synth-qwen35')
if (!existsSync(join(SYNTH, 'mmproj-synth.gguf'))) { console.log('stage the synthetic model first: python3 tools/gen-synth-qwen35.py'); process.exit(1) }
const M17 = join(REPO, 'examples', 'model-1.7b-gguf')
const dense = existsSync(join(M17, 'manifest.json')) && existsSync(join(M17, 'tokenizer.json'))
const template = readFileSync(join(REPO, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8')

// ---- the worker scripts ----
const HOOKS = `
const devices = []
let tick = 0
const realRequest = GPUAdapter.prototype.requestDevice
GPUAdapter.prototype.requestDevice = async function (...args) {
  const at = ++tick
  const d = await realRequest.apply(this, args)
  const rec = { d, at, gone: 0, destroyed: false, killed: false }
  devices.push(rec)
  const realDestroy = d.destroy.bind(d)
  d.destroy = () => { if (!rec.gone) rec.gone = ++tick; rec.destroyed = true; realDestroy() }
  rec.kill = () => { if (!rec.gone) rec.gone = ++tick; rec.killed = true; realDestroy() }
  return d
}
// a loss right after the host posts its first text event of a turn (after output)
let killOnText = false
const realPost = self.postMessage.bind(self)
self.postMessage = (m, t) => {
  realPost(m, t)
  if (killOnText && m && m.bitgpuWorker === 1 && m.type === 'text') {
    killOnText = false
    devices.findLast((x) => !x.destroyed && !x.killed)?.kill()
  }
}
let killOnSubmit = false
const realSubmit = GPUQueue.prototype.submit
GPUQueue.prototype.submit = function (...args) {
  const r = realSubmit.apply(this, args)
  if (killOnSubmit) {
    const rec = devices.find((x) => x.d.queue === this)
    if (rec && !rec.destroyed && !rec.killed) { killOnSubmit = false; rec.kill() }
  }
  return r
}
let forge = null
self.addEventListener('message', (e) => {
  const m = e.data
  if (forge && m && m.bitgpuWorker === 1 && m.type === 'checkWebGPU') {
    const f = forge
    forge = null
    self.postMessage(f === 'ok' ? { bitgpuWorker: 1, type: 'ok', id: m.id, value: { available: 'yes' } } : { bitgpuWorker: 1, type: 'error', id: m.id, error: { nope: 1 } })
    return
  }
  if (!m || !m.__test) return
  const reply = (value) => self.postMessage({ __testReply: m.__test, value })
  if (m.__test === 'devices') return reply(devices.map((x) => ({ at: x.at, gone: x.gone, destroyed: x.destroyed, killed: x.killed })))
  if (m.__test === 'killOnText') { killOnText = true; return reply(true) }
  if (m.__test === 'kill') { const rec = devices.findLast((x) => !x.destroyed && !x.killed); rec?.kill(); return reply(!!rec) }
  if (m.__test === 'killOnSubmit') { killOnSubmit = true; return reply(true) }
  if (m.__test === 'reject') { Promise.reject(new Error('rejected on purpose')); return reply(true) }
  if (m.__test === 'forgeOk') { forge = 'ok'; return reply(true) }
  if (m.__test === 'forgeErr') { forge = 'err'; return reply(true) }
  if (m.__test === 'protocol') {
    const out = []
    const on = (ev) => { if (ev.data && ev.data.bitgpuWorker === 1 && (ev.data.id === 900001 || ev.data.id === 900002)) out.push(ev.data) }
    // the host answers on self.postMessage; listen by wrapping it for a moment
    const post = self.postMessage.bind(self)
    self.postMessage = (msg, t) => { on({ data: msg }); return post(msg, t) }
    self.dispatchEvent(new MessageEvent('message', { data: { bitgpuWorker: 1, id: 900001, type: 'bogus' } }))
    self.dispatchEvent(new MessageEvent('message', { data: { bitgpuWorker: 2, id: 900002, type: 'send' } }))
    setTimeout(() => { self.postMessage = post; reply(out.map((x) => ({ id: x.id, type: x.type, message: x.error && x.error.message }))) }, 200)
  }
})
`
const workerFull = `import { serveWorker } from '/dist/worker-host.js'
import { createVision } from '/dist/vision.js'
import { openModelCache } from '/dist/cache.js'
${HOOKS}
serveWorker({ vision: createVision, cache: openModelCache })
`
const workerText = `import { serveWorker } from '/dist/worker-host.js'
${HOOKS}
serveWorker()
`
const workerThrow = `import { serveWorker } from '/dist/worker-host.js'
serveWorker()
throw new Error('thrown at the top level on purpose')
`
const JS = (body) => ({ type: 'text/javascript', body })

// ---- request counting and a slow copy of the synthetic model ----
const counts = new Map()
const countRoute = (req, res, url, common) => {
  const prefix = url.searchParams.get('prefix') ?? ''
  let n = 0
  for (const [k, v] of counts) if (k.startsWith(prefix)) n += v
  res.writeHead(200, { ...common, 'content-type': 'application/json' }).end(JSON.stringify(n))
}
const slowData = faultyFile(readFileSync(join(SYNTH, 'data.bin')), { chunk: 32 << 10, delayMs: 30 })
const slowRoute = (req, res, url, common) => {
  const name = decodeURIComponent(url.pathname).slice('/slow/'.length)
  if (name === 'data.bin') return slowData(req, res, url, common)
  if (!['manifest.json', 'aux.bin'].includes(name)) return void res.writeHead(404, common).end()
  const body = readFileSync(join(SYNTH, name))
  res.writeHead(200, { ...common, 'content-type': name.endsWith('.json') ? 'application/json' : 'application/octet-stream', 'content-length': body.length }).end(body)
}
const serve = (isolate) =>
  serveRepo({
    pages: { '/': blankPage('worker gate'), '/__w.js': JS(workerFull), '/__w-text.js': JS(workerText), '/__w-throw.js': JS(workerThrow) },
    routes: { '/__counts': countRoute, '/slow/': slowRoute },
    isolate,
    onRequest: ({ method, path }) => {
      if (method !== 'GET') return
      counts.set(path, (counts.get(path) ?? 0) + 1)
    },
  })

// ======================================================================================
// Runs in the page. Returns [name, ok, detail] rows.
async function pageRun(a) {
  const rows = []
  const check = (name, ok, detail = '') => rows.push([`[${a.mode}] ${name}`, !!ok, String(detail)])
  const log = (s) => globalThis.__log?.(s)
  const TO = 60000
  const settle = async (p, ms = TO) => {
    const t0 = performance.now()
    let timer
    const to = new Promise((r) => (timer = setTimeout(() => r({ timeout: true }), ms)))
    const r = await Promise.race([Promise.resolve(p).then((value) => ({ value }), (error) => ({ error })), to])
    clearTimeout(timer)
    return { ...r, ms: performance.now() - t0 }
  }
  const say = (r) => (r.timeout ? 'TIMEOUT' : r.error ? `${r.error.name}: ${String(r.error.message).slice(0, 160)} (${r.ms.toFixed(0)} ms)` : `resolved (${r.ms.toFixed(0)} ms)`)
  const eq = (x, y) => JSON.stringify(x) === JSON.stringify(y)
  const { connectWorker } = await import(`${a.base}/dist/worker.js`)
  const { createEngine, checkWebGPU, DeviceLostError } = await import(`${a.base}/dist/index.js`)
  const { createChat } = await import(`${a.base}/dist/chat.js`)
  const { createVision } = await import(`${a.base}/dist/vision.js`)
  const { openModelCache } = await import(`${a.base}/dist/cache.js`)
  const W = (name = '__w.js') => new Worker(`${a.base}/${name}`, { type: 'module' })
  const test = (w, cmd) =>
    new Promise((res) => {
      const on = (e) => {
        if (e.data && e.data.__testReply === cmd) {
          w.removeEventListener('message', on)
          res(e.data.value)
        }
      }
      w.addEventListener('message', on)
      w.postMessage({ __test: cmd })
    })
  const live = (ds) => ds.filter((d) => !d.destroyed && !d.killed).length
  const count = async (prefix) => (await fetch(`${a.base}/__counts?prefix=${encodeURIComponent(prefix)}`)).json()

  // a byte tokenizer whose ids fit the synthetic model's 256-token vocabulary (as test:lost's),
  // with the Ternary-Bonsai-2 template (pictures, XML tool calls)
  const miniTokenizer = () => {
    const bs = []
    for (let b = 33; b <= 126; b++) bs.push(b)
    for (let b = 161; b <= 172; b++) bs.push(b)
    for (let b = 174; b <= 255; b++) bs.push(b)
    const cs = [...bs]
    let n = 0
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++) }
    const chr = new Map(bs.map((b, i) => [b, String.fromCharCode(cs[i])]))
    const vocab = {}
    for (let b = 0; b < 240; b++) vocab[chr.get(b)] = b
    const specials = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<|endoftext|>', '<|vision_start|>', '<|vision_end|>', '<|image_pad|>', '<|f0|>', '<|f1|>', '<|f2|>', '<|f3|>', '<|f4|>', '<|f5|>']
    const json = {
      version: '1.0', truncation: null, padding: null, normalizer: null, post_processor: null,
      added_tokens: specials.map((content, i) => ({ id: 240 + i, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: content.startsWith('<|') })),
      pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
      decoder: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
      model: { type: 'BPE', dropout: null, unk_token: null, continuing_subword_prefix: null, end_of_word_suffix: null, fuse_unk: false, byte_fallback: false, vocab, merges: [] },
    }
    return { json, config: { chat_template: a.template, eos_token: '<|im_end|>' } }
  }
  const tokenizer = miniTokenizer()
  const synth = `${a.base}/examples/model-synth-qwen35`
  const mmprojUrl = `${synth}/mmproj-synth.gguf`
  const ENG = { modelUrl: synth, tune: false }
  const CHAT = { tokenizer }

  // the turns both sides run (U1: a prompt whose reply on this random model is long, found below)
  let U1 = null
  const tools = [{ type: 'function', function: { name: 'get_weather', description: 'Weather for a city', parameters: { type: 'object', properties: { city: { type: 'string' }, days: { type: ['integer', 'null'] } }, required: ['city', 'days'] } } }]
  const schema = { type: 'object', properties: { a: { type: ['integer', 'null'] }, b: { $ref: '#/$defs/s' } }, required: ['a', 'b'], additionalProperties: false, $defs: { s: { type: 'string', enum: ['x', 'y'] } } }
  const turns = async (chat, isWorker) => {
    const out = {}
    const deltas = []
    let order = true
    let r1 = null
    const p1 = chat.send(U1, { maxTokens: 24, onText: (d) => { deltas.push(d); if (r1) order = false } })
    r1 = await p1
    out.r1 = r1
    out.deltasOk = deltas.join('') === r1.text && order
    const conv = [...U1, { role: 'assistant', content: r1.text }, { role: 'user', content: 'And more?' }]
    out.r2 = await chat.send(conv, { maxTokens: 16, temperature: 0.8, topK: 20, seed: 7 })
    out.count = await chat.countTokens(conv)
    const snap = await chat.save()
    out.snapBytes = snap ? new Uint8Array(snap.engine.data.slice(0)) : null
    out.snapLen = snap?.engine.data.byteLength
    out.snapIds = snap?.engine.ids.length
    await chat.reset()
    let streamed = ''
    const it = chat.stream(U1, { maxTokens: 24 })
    let fin
    for (;;) { const n = await it.next(); if (n.done) { fin = n.value; break } streamed += n.value }
    out.stream = { tokens: fin.tokens, ok: streamed === fin.text }
    const calls = []
    out.tool = await chat.send([{ role: 'user', content: 'Weather in Paris?' }], { maxTokens: 120, tools, toolChoice: { name: 'get_weather' }, onToolCall: (c) => calls.push(c) })
    out.toolCallsSeen = calls
    out.json = await chat.send([{ role: 'user', content: 'Give JSON.' }], { maxTokens: 48, format: { json: { schema } } })
    // stopAtMaxToolCalls (0.31.0): the reply ends right after the one call allowed
    // (one declared one-digit parameter: the grammar closes the call within a few tokens even on
    // this random model; a tool without declared parameters takes any key, which it could write forever)
    const ping = [{ type: 'function', function: { name: 'ping', description: 'Check the connection', parameters: { type: 'object', properties: { n: { type: 'integer', minimum: 0, maximum: 9 } } } } }]
    out.toolGo = await chat.send([{ role: 'user', content: 'Are you there?' }], { maxTokens: 120, tools: ping, toolChoice: 'required', maxToolCalls: 1 })
    out.toolStop = await chat.send([{ role: 'user', content: 'Are you there?' }], { maxTokens: 120, tools: ping, toolChoice: 'required', maxToolCalls: 1, stopAtMaxToolCalls: true })
    // restore the snapshot taken after turn 2 and go on from it
    await chat.restore(snap)
    const conv3 = [...conv, { role: 'assistant', content: out.r2.text }, { role: 'user', content: 'Thanks.' }]
    out.r3 = await chat.send(conv3, { maxTokens: 12 })
    if (isWorker) out.restoreTwice = await settle(chat.restore(snap))
    return out
  }

  try {
    check('crossOriginIsolated', self.crossOriginIsolated === a.isolated, String(self.crossOriginIsolated))
    // ================= parity on the synthetic model =================
    log('synthetic: main thread')
    const e0 = await createEngine(ENG)
    const c0 = await createChat(e0, CHAT)
    for (const q of ['Tell me something about the sea.', 'hello there', 'tell me something', 'what is this', 'a longer question, please answer it', 'Write a poem about stones.']) {
      c0.reset()
      const r = await c0.send([{ role: 'user', content: q }], { maxTokens: 64 })
      if (r.tokens.length >= 40 && r.text.length >= 20) { U1 = [{ role: 'user', content: q }]; break }
    }
    check('a prompt with a long reply found for the synthetic model', U1 !== null)
    if (!U1) return rows
    c0.reset()
    const ref = await turns(c0, false)
    e0.dispose()
    log('synthetic: worker')
    const w1 = W()
    const client = connectWorker(w1)
    const phases = new Set()
    const chat = await client.load({ engine: ENG, chat: CHAT, onProgress: (p) => phases.add(p.phase) })
    check('load progress reaches the page (manifest, weights, pipelines)', ['manifest', 'weights', 'pipelines'].every((p) => phases.has(p)), [...phases].join())
    check('capabilities arrive with the chat', chat.capabilities && chat.capabilities.maxSeqLen > 0 && typeof chat.capabilities.activation === 'string', JSON.stringify(chat.capabilities?.kvCache))
    const got = await turns(chat, true)
    check('greedy turn: the tokens of the main-thread chat', eq(got.r1.tokens, ref.r1.tokens) && got.r1.text === ref.r1.text, `[${got.r1.tokens.slice(0, 8)}...] vs [${ref.r1.tokens.slice(0, 8)}...]`)
    check('onText deltas arrive in order and all before the result', got.deltasOk)
    check('seeded sampling on a cache-reusing second turn: the same tokens', eq(got.r2.tokens, ref.r2.tokens) && got.r2.reusedCache === ref.r2.reusedCache && got.r2.reusedCache, `reused ${got.r2.reusedCache}`)
    check('countTokens (async): the same count', got.count === ref.count, `${got.count} vs ${ref.count}`)
    check('save(): the same KV bytes, the buffer transferred to the page', got.snapLen === ref.snapLen && got.snapBytes.every((v, i) => v === ref.snapBytes[i]), `${got.snapLen} bytes`)
    check('stream(): the same tokens, the deltas make the text', eq(got.stream.tokens, ref.stream.tokens) && got.stream.ok)
    check('tools, forced call (XML format): the same tokens and calls; onToolCall on the page', eq(got.tool.tokens, ref.tool.tokens) && eq(got.tool.toolCalls, ref.tool.toolCalls) && eq(got.toolCallsSeen, ref.tool.toolCalls.filter((c) => c.name)), JSON.stringify(got.tool.toolCalls).slice(0, 120))
    check('format with $ref and a nullable member (resolved in the worker): the same tokens', eq(got.json.tokens, ref.json.tokens) && got.json.text === ref.json.text, JSON.stringify(got.json.text).slice(0, 80))
    {
      const CLOSE = 245 // </tool_call> in this tokenizer
      const st = ref.toolStop, go = ref.toolGo
      check('stopAtMaxToolCalls through the worker: the main thread\'s tokens and call', eq(got.toolStop.tokens, st.tokens) && eq(got.toolStop.toolCalls, st.toolCalls) && got.toolStop.text === st.text && eq(got.toolGo.tokens, go.tokens), `${st.tokens.length} vs ${go.tokens.length} tokens`)
      check('stopAtMaxToolCalls: the reply ends right after </tool_call> (no text, \'tool_calls\'); without it the same call is followed by more tokens', st.tokens[st.tokens.length - 1] === CLOSE && st.text === '' && st.toolCalls.length === 1 && st.toolCalls[0].name === 'ping' && st.finishReason === 'tool_calls' && eq(go.tokens.slice(0, st.tokens.length), st.tokens) && go.tokens.length > st.tokens.length, JSON.stringify([st.tokens.length, go.tokens.length, st.text, go.text.slice(0, 40)]))
    }
    check('restore() then a clean append: the same tokens as the main thread', eq(got.r3.tokens, ref.r3.tokens) && got.r3.reusedCache === ref.r3.reusedCache, `reused ${got.r3.reusedCache}`)
    check('a second restore() of the same snapshot is refused (its buffer was transferred)', got.restoreTwice.error && /transferred/.test(got.restoreTwice.error.message), say(got.restoreTwice))
    {
      const ct = (o) => [o.r1, o.r2, o.tool, o.json, o.r3].map((r) => r.contextTokens)
      const sum = (r, before = 0) => before + r.inputTokenIds.length + r.tokens.length
      check('contextTokens: the worker gives the main thread\'s counts', eq(ct(got), ct(ref)) && ct(ref).every((n) => Number.isSafeInteger(n) && n > 0), JSON.stringify(ct(got)))
      check('contextTokens (hybrid engine): a cold turn = prompt + reply; a reuse turn adds delta + reply; = the snapshot\'s token history', ref.r1.contextTokens === sum(ref.r1) && ref.r2.reusedCache && ref.r2.contextTokens === sum(ref.r2, ref.r1.contextTokens) && ref.snapIds === ref.r2.contextTokens, `${ref.r1.contextTokens} -> ${ref.r2.contextTokens}, snapshot ${ref.snapIds}`)
      check('contextTokens after restore(): the restored history + delta + reply', ref.r3.reusedCache && ref.r3.contextTokens === sum(ref.r3, ref.snapIds), `${ref.r3.contextTokens}`)
      // 0.32: reusedTokens crosses back like the other fields
      const rt = (o) => [o.r1, o.r2, o.tool, o.json, o.r3].map((r) => r.reusedTokens)
      check('reusedTokens: the worker gives the main thread\'s values (a reuse turn: the cached conversation minus its last token)', eq(rt(got), rt(ref)) && rt(ref).every((n) => Number.isSafeInteger(n) && n >= 0) && ref.r2.reusedTokens === ref.r1.contextTokens - 1, JSON.stringify(rt(got)))
    }
    {
      const [mine, theirs] = await Promise.all([checkWebGPU(), client.checkWebGPU()])
      check("checkWebGPU through the client: the worker's adapter", theirs.available === true && theirs.vendor === mine.vendor && theirs.maxBufferSize === mine.maxBufferSize, `${theirs.vendor} ${theirs.architecture}`)
    }
    // abort mid-stream and before the send
    {
      const coldE = await createEngine(ENG)
      const coldC = await createChat(coldE, CHAT)
      const pre = new AbortController()
      pre.abort()
      const mainPre = await coldC.send(U1, { maxTokens: 24, signal: pre.signal })
      const coldRef = await coldC.send(U1, { maxTokens: 64 })
      coldE.dispose()
      const ac = new AbortController()
      let n = 0
      let fin
      const it = chat.stream(U1, { maxTokens: 64, signal: ac.signal, onText: () => { if (++n === 2) ac.abort() } })
      for (;;) { const x = await it.next(); if (x.done) { fin = x.value; break } }
      check('abort mid-stream: the stream ends with finishReason abort, early', fin.finishReason === 'abort' && fin.tokens.length < coldRef.tokens.length, `${fin.tokens.length} of ${coldRef.tokens.length} tokens`)
      const wPre = await chat.send(U1, { maxTokens: 24, signal: pre.signal })
      check('an already aborted signal: the result the main thread gives', wPre.finishReason === mainPre.finishReason && eq(wPre.tokens, mainPre.tokens), `${wPre.finishReason} / ${mainPre.finishReason}`)
      const after = await chat.send(U1, { maxTokens: 64 })
      check('after the abort the next send gives a cold chat\'s tokens', eq(after.tokens, coldRef.tokens))
      // leaving a stream() loop early aborts the turn (main thread and worker)
      const leave = async (c) => {
        let n = 0
        let first = ''
        const t0 = performance.now()
        for await (const d of c.stream(U1, { maxTokens: 400, onText: () => n++ })) { first = d; break }
        const r = await c.send(U1, { maxTokens: 64 })
        return { n, first, r, ms: performance.now() - t0 }
      }
      const full = await (async () => { let n = 0; const r = await chat.send(U1, { maxTokens: 400, onText: () => n++ }); return { n, tokens: r.tokens.length } })()
      const mainE = await createEngine(ENG)
      const mainC = await createChat(mainE, CHAT)
      const lm = await leave(mainC)
      mainE.dispose()
      const lw = await leave(chat)
      check('stream(): a break ends the turn early on the main thread; the next send gives a cold chat\'s tokens', lm.first.length > 0 && lm.n < full.n && eq(lm.r.tokens, coldRef.tokens) && !lm.r.reusedCache, `${lm.n} of ${full.n} deltas (${full.tokens} tokens) before the abort landed`)
      check('stream(): a break ends the turn early in the worker; the next send gives a cold chat\'s tokens', lw.first.length > 0 && lw.n < full.n && eq(lw.r.tokens, coldRef.tokens) && !lw.r.reusedCache, `${lw.n} of ${full.n} deltas, ${lw.ms.toFixed(0)} ms`)
    }
    // protocol: unknown types, another version, malformed answers
    {
      const answers = await test(w1, 'protocol')
      const bogus = answers.find((x) => x.id === 900001), v2 = answers.find((x) => x.id === 900002)
      check('an unknown request type is answered with an error', bogus?.type === 'error' && /unknown request type/.test(bogus.message), JSON.stringify(bogus))
      check('another protocol version is answered with an error', v2?.type === 'error' && /protocol 2/.test(v2.message), JSON.stringify(v2))
      await test(w1, 'forgeOk')
      const f1 = await settle(client.checkWebGPU())
      check('an answer of the wrong shape is refused', f1.error && /wrong shape/.test(f1.error.message), say(f1))
      await test(w1, 'forgeErr')
      const f2 = await settle(client.checkWebGPU())
      check('an error of the wrong shape is refused', f2.error && /wrong shape/.test(f2.error.message), say(f2))
      const f3 = await settle(chat.countTokens(U1))
      check('the client goes on after them', f3.value > 0, say(f3))
      const f4 = await settle(chat.send(U1, { maxTokens: 4, notAnOption: () => 1 }))
      check('a function in send options is refused on the page, the client goes on', f4.error instanceof TypeError && /function/.test(f4.error.message) && (await chat.countTokens(U1)) > 0, say(f4))
    }

    // ================= a second load() =================
    {
      const before = await test(w1, 'devices')
      const long = settle(chat.send(U1, { maxTokens: 400 }))
      await new Promise((r) => setTimeout(r, 50))
      const t0 = performance.now()
      const chat2p = client.load({ engine: ENG, chat: CHAT, vision: { mmprojUrl } })
      const lr = await long
      check("a second load(): the replaced chat's running send rejects at once", lr.error && /replaced by a later load/.test(lr.error.message) && performance.now() - t0 < 1000, say(lr))
      const chat2 = await chat2p
      const late = await settle(chat.send(U1))
      check('a call on the replaced chat rejects at once', late.error && /replaced/.test(late.error.message) && late.ms < 100, say(late))
      const ds = await test(w1, 'devices')
      check("the replaced engine's device was destroyed before the new one was requested; one device lives", live(before) === 1 && ds.length === before.length + 1 && ds.slice(0, -1).every((d) => (d.destroyed || d.killed) && d.gone < ds.at(-1).at) && live(ds) === 1, JSON.stringify(ds))
      const r = await chat2.send(U1, { maxTokens: 24 })
      check('the new chat works (the same tokens)', eq(r.tokens, ref.r1.tokens))
      // replace a chat whose vision encoder is loaded, then an aborted load
      const ac = new AbortController()
      let sawWeights = false
      const reason = new Error('stopped by the test')
      const ab = settle(client.load({ engine: { modelUrl: `${a.base}/slow`, tune: false }, chat: CHAT, signal: ac.signal, onProgress: (p) => { if (p.phase === 'weights' && p.loaded && !sawWeights) { sawWeights = true; ac.abort(reason) } } }))
      const abr = await ab
      check('an aborted load rejects with the abort reason', abr.error === reason && sawWeights, say(abr))
      const ds2 = await test(w1, 'devices')
      check('after the aborted load no device lives (the replaced chat with its vision and the aborted engine are freed)', live(ds2) === 0 && ds2.length === ds.length + 1, JSON.stringify(ds2))
      const late2 = await settle(chat2.send(U1))
      check('the chat replaced by the aborted load rejects', late2.error && /replaced/.test(late2.error.message), say(late2))
    }

    // ================= pictures =================
    {
      const w = 64, h = 48
      const rgba = new Uint8ClampedArray(w * h * 4)
      for (let i = 0; i < w * h; i++) { rgba[i * 4] = (i * 37) & 255; rgba[i * 4 + 1] = (i * 11) & 255; rgba[i * 4 + 2] = (i * 5) & 255; rgba[i * 4 + 3] = 255 }
      const raw = () => ({ width: w, height: h, data: new Uint8Array(rgba) })
      const canvas = () => {
        const c = new OffscreenCanvas(w, h)
        c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0)
        return c
      }
      const blob = await canvas().convertToBlob({ type: 'image/png' })
      const pic = (image, text = 'What is in this picture?') => [{ role: 'user', content: [{ type: 'image', image }, { type: 'text', text }] }]
      // main thread references: raw pixels (also ImageData and a canvas decode to them) and the PNG
      const me = await createEngine(ENG)
      const mv = await createVision(me, { mmprojUrl })
      const mc = await createChat(me, { ...CHAT, vision: mv })
      const refRaw = await mc.send(pic(raw()), { maxTokens: 12 })
      const rawObj = raw()
      const refA = await mc.send(pic(rawObj), { maxTokens: 12 })
      const refB = await mc.send([...pic(rawObj), { role: 'assistant', content: refA.text }, { role: 'user', content: 'More?' }], { maxTokens: 8 })
      const refBlob = await mc.send(pic(blob), { maxTokens: 12 })
      const refCount = mc.countTokens(pic(rawObj))
      // countTokens of pictures not encoded yet (0.31.0): the encoder's plan for the size the
      // source states, equal to the tokens the turn then uses; a Blob needs imageTokens
      const planned = []
      {
        const img = new Image()
        img.src = URL.createObjectURL(blob)
        await img.decode()
        const big = new OffscreenCanvas(500, 260)
        big.getContext('2d').fillRect(0, 0, 500, 260)
        for (const [label, src] of [['raw pixels', raw()], ['ImageData', new ImageData(new Uint8ClampedArray(rgba), w, h)], ['a canvas', canvas()], ['a larger canvas', big], ['an ImageBitmap', await createImageBitmap(big)], ['an <img>', img]]) {
          const n = mc.countTokens(pic(src))
          const r = await mc.send(pic(src), { maxTokens: 2 })
          planned.push([label, n, r.inputTokenIds.length])
        }
      }
      check('main thread: countTokens of a picture not encoded yet = the tokens its turn uses (raw pixels, ImageData, canvases, an ImageBitmap, an <img>)', planned.every(([, a, b]) => a === b) && planned[3][1] > planned[0][1], JSON.stringify(planned))
      let blobErr = ''
      try { mc.countTokens(pic(new Blob([blob]))) } catch (e) { blobErr = e.message }
      const blobN = mc.countTokens(pic(new Blob([blob])), { imageTokens: 2116 })
      check('main thread: a Blob not encoded yet needs imageTokens (its size is not read without decoding)', /imageTokens/.test(blobErr) && blobN === mc.countTokens(pic(new Blob([blob])), { imageTokens: 1 }) + 2115, `${blobN}`)
      mv.dispose()
      me.dispose()
      check('reference: raw pixels and the PNG of them give the same tokens on the main thread', eq(refRaw.tokens, refBlob.tokens))

      const c2 = connectWorker(W())
      const vp = []
      const eager = await c2.load({ engine: ENG, chat: CHAT, vision: { mmprojUrl }, onVisionProgress: (l, t) => vp.push([l, t]) })
      check('eager vision: progress of the vision file reaches the page', vp.length > 0 && vp.at(-1)[0] === vp.at(-1)[1] && vp.at(-1)[1] > 0, JSON.stringify(vp.at(-1)))
      const sRaw = await eager.send(pic(raw()), { maxTokens: 12 })
      check('a picture as raw pixels: the main thread\'s tokens', eq(sRaw.tokens, refRaw.tokens), `[${sRaw.tokens}]`)
      const sData = await eager.send(pic(new ImageData(new Uint8ClampedArray(rgba), w, h)), { maxTokens: 12 })
      check('a picture as ImageData (copied): the same tokens', eq(sData.tokens, refRaw.tokens))
      const sBlob = await eager.send(pic(blob), { maxTokens: 12 })
      check('a picture as a Blob (cloned): the same tokens', eq(sBlob.tokens, refBlob.tokens))
      const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
      const sBmp = await eager.send(pic(bmp), { maxTokens: 12 })
      check('a picture as an ImageBitmap: the same tokens, and the page\'s bitmap was transferred', eq(sBmp.tokens, refBlob.tokens) && bmp.width === 0, `width after ${bmp.width}`)
      const sCanvas = await eager.send(pic(canvas()), { maxTokens: 12 })
      check('a picture as a canvas (an ImageBitmap made on the page): the same tokens', eq(sCanvas.tokens, refRaw.tokens))
      // the same picture object over two turns: sent once, named by reference after
      const wObj = raw()
      const tA = await eager.send(pic(wObj), { maxTokens: 12 })
      const tB = await eager.send([...pic(wObj), { role: 'assistant', content: tA.text }, { role: 'user', content: 'More?' }], { maxTokens: 8 })
      check('two turns with one picture object: the main thread\'s tokens, the cache reused', eq(tA.tokens, refA.tokens) && eq(tB.tokens, refB.tokens) && tB.reusedCache === refB.reusedCache && tB.reusedCache, `reused ${tB.reusedCache}`)
      const tBmp = await eager.send([...pic(bmp), { role: 'assistant', content: sBmp.text }, { role: 'user', content: 'More?' }], { maxTokens: 8 })
      check('a transferred ImageBitmap in a later turn is named by reference', tBmp.tokens.length > 0)
      const wCount = await eager.countTokens(pic(wObj))
      check('countTokens with a picture sent before: the main thread\'s count', wCount === refCount, `${wCount} vs ${refCount}`)
      {
        const fresh = raw()
        const wc = await eager.countTokens(pic(fresh))
        const big = new OffscreenCanvas(500, 260)
        big.getContext('2d').fillRect(0, 0, 500, 260)
        const wcBig = await eager.countTokens(pic(big)) // becomes an ImageBitmap on the page
        const ws = await eager.send(pic(fresh), { maxTokens: 2 })
        check('worker: countTokens of pictures not encoded yet = the main thread\'s plan (raw pixels, a canvas sent as an ImageBitmap)', wc === refCount && wc === ws.inputTokenIds.length && wcBig === planned[3][1], `${wc} / ${wcBig} vs ${refCount} / ${planned[3][1]}`)
        const wb = await settle(eager.countTokens(pic(new Blob([blob]))))
        const wbN = await eager.countTokens(pic(new Blob([blob])), { imageTokens: 2116 })
        check('worker: a Blob needs imageTokens there too', wb.error && /imageTokens/.test(wb.error.message) && wbN === blobN, `${wbN} vs ${blobN}`)
      }
      // lazy
      const lazy = await c2.load({ engine: ENG, chat: CHAT })
      const early = await settle(lazy.send(pic(raw()), { maxTokens: 12 }))
      check('lazy: a picture before loadVision() rejects clearly', early.error && /loadVision/.test(early.error.message), say(early))
      const ec = await settle(lazy.countTokens(pic(raw())))
      const ecN = await lazy.countTokens(pic(raw()), { imageTokens: 2116 })
      check('lazy: before loadVision() a picture not encoded yet counts imageTokens (nothing to plan with), and rejects without', ec.error && /imageTokens/.test(ec.error.message) && ecN === blobN, `${ecN}`)
      const lp = []
      await lazy.loadVision({ mmprojUrl, onProgress: (l, t) => lp.push([l, t]) })
      check('lazy: after loadVision() the plan counts it', (await lazy.countTokens(pic(raw()))) === refCount)
      await lazy.loadVision({ mmprojUrl })
      check('lazy: loadVision() reports the download; a second call resolves at once', lp.length > 0 && lp.at(-1)[0] === lp.at(-1)[1])
      const sLazy = await lazy.send(pic(raw()), { maxTokens: 12 })
      check('lazy: after loadVision() the main thread\'s tokens', eq(sLazy.tokens, refRaw.tokens))
      c2.dispose()
      // a host without vision and cache
      const c3 = connectWorker(W('__w-text.js'))
      const nv = await settle(c3.load({ engine: ENG, chat: CHAT, vision: true }))
      check('a text-only host refuses load({ vision })', nv.error && /serves no pictures/.test(nv.error.message), say(nv))
      const nc = await settle(c3.load({ engine: ENG, chat: CHAT, cache: {} }))
      check('a text-only host refuses load({ cache })', nc.error && /keeps no cache/.test(nc.error.message), say(nc))
      const t3 = await c3.load({ engine: ENG, chat: CHAT })
      const nl = await settle(t3.loadVision({ mmprojUrl }))
      check('a text-only host refuses loadVision()', nl.error && /serves no pictures/.test(nl.error.message), say(nl))
      const np = await settle(t3.send(pic(raw()), { maxTokens: 4 }))
      check('a text-only host refuses a picture', np.error && /serves no pictures/.test(np.error.message), say(np))
      c3.dispose()
      // recover with a lazily loaded encoder: after a loss the new engine gets an encoder too
      const w4 = W()
      const c4 = connectWorker(w4)
      const recs4 = []
      const lv = await c4.load({ engine: ENG, chat: CHAT, recover: { onRecover: (e) => recs4.push(e) } })
      await lv.loadVision({ mmprojUrl })
      const v1 = await lv.send(pic(raw()), { maxTokens: 12 })
      check('recover + lazy vision: a picture after loadVision() gives the main thread\'s tokens', eq(v1.tokens, refRaw.tokens))
      const mm = new URL(mmprojUrl).pathname
      const m0 = await count(mm)
      await test(w4, 'killOnSubmit')
      const v2 = await settle(lv.send(pic(raw()), { maxTokens: 12 }))
      check('recover + lazy vision: a loss before output is retried on a new engine and a new encoder: the main thread\'s tokens', !v2.error && eq(v2.value?.tokens, refRaw.tokens) && recs4.length === 1, say(v2))
      check('recover + lazy vision: the recovery loaded the vision file again (no cache here)', (await count(mm)) - m0 === 1, `${(await count(mm)) - m0} request(s)`)
      const v3 = await settle(lv.send([...pic(raw()), { role: 'assistant', content: v2.value?.text ?? '' }, { role: 'user', content: 'More?' }], { maxTokens: 8 }))
      check('recover + lazy vision: the next turn with the picture works', !v3.error && v3.value.tokens.length > 0, say(v3))
      await test(w4, 'killOnText')
      const v4 = await settle(lv.send(pic(raw()), { maxTokens: 12 }))
      check('recover + lazy vision: a loss after output rejects that send with DeviceLostError', v4.error?.name === 'DeviceLostError', say(v4))
      const v5 = await settle(lv.send(pic(raw()), { maxTokens: 12 }))
      check('recover + lazy vision: then a picture works again, the main thread\'s tokens', !v5.error && eq(v5.value?.tokens, refRaw.tokens) && recs4.length === 2, say(v5))
      const ds4 = await test(w4, 'devices')
      check('recover + lazy vision: the lost devices are gone, one lives', live(ds4) === 1 && ds4.length === 3, JSON.stringify(ds4))
      c4.dispose()
    }

    // ================= device loss =================
    {
      const w = W()
      const c = connectWorker(w)
      let ch = await c.load({ engine: ENG, chat: CHAT })
      await test(w, 'killOnSubmit')
      const r = await settle(ch.send(U1, { maxTokens: 24 }))
      check('a device loss in the worker rejects the send with DeviceLostError (instanceof the class bitgpu exports)', r.error instanceof DeviceLostError && r.error.name === 'DeviceLostError' && typeof r.error.info?.reason === 'string', `${say(r)} info ${JSON.stringify(r.error?.info)}`)
      const li = await settle(c.lost, 5000)
      check('client.lost resolves with the loss', li.value && typeof li.value.reason === 'string', JSON.stringify(li.value))
      const r2 = await settle(ch.send(U1, { maxTokens: 4 }))
      check('a later call rejects with DeviceLostError at once', r2.error instanceof DeviceLostError && r2.ms < 500, say(r2))
      ch = await c.load({ engine: ENG, chat: CHAT })
      const again = await ch.send(U1, { maxTokens: 24 })
      check('a new load() after the loss gives the same tokens', eq(again.tokens, ref.r1.tokens))
      const ds = await test(w, 'devices')
      check('after the loss and the new load one device lives', live(ds) === 1, JSON.stringify(ds))
      await test(w, 'killOnText')
      const mid = await settle(ch.send(U1, { maxTokens: 64 }))
      check('a loss while the reply streams rejects that send with DeviceLostError', mid.error instanceof DeviceLostError, say(mid))
      c.dispose()
      // with recover, in the worker
      const w2 = W()
      const c2 = connectWorker(w2)
      const recs = []
      const rc = await c2.load({ engine: ENG, chat: CHAT, recover: { onRecover: (e) => recs.push(e) } })
      await test(w2, 'killOnSubmit')
      let text = ''
      const q = await settle(rc.send(U1, { maxTokens: 24, onText: (d) => (text += d) }))
      check('recover: a loss before output is retried silently (the same tokens, nothing twice)', !q.error && eq(q.value?.tokens, ref.r1.tokens) && text === q.value.text, say(q))
      check('recover: onRecover reaches the page (attempt 1, the loss info)', recs.length === 1 && recs[0].attempt === 1 && typeof recs[0].info.reason === 'string', JSON.stringify(recs))
      await test(w2, 'killOnText')
      const q2 = await settle(rc.send(U1, { maxTokens: 64 }))
      check('recover: a loss after output rejects that send with DeviceLostError', q2.error instanceof DeviceLostError, say(q2))
      const q3 = await settle(rc.send(U1, { maxTokens: 24 }))
      check('recover: the next send works (the same tokens)', !q3.error && eq(q3.value.tokens, ref.r1.tokens) && recs.length === 2, say(q3))
      const ds2 = await test(w2, 'devices')
      check('recover: the lost devices are gone, one lives', live(ds2) === 1 && ds2.length === 3, JSON.stringify(ds2))
      c2.dispose()
    }

    // ================= pending promises when the worker goes =================
    const pendingCase = async (label, setup, end) => {
      const w = W(setup.script)
      const c = connectWorker(w)
      const ch = setup.load ? await c.load({ engine: ENG, chat: CHAT }) : null
      const ps = {}
      let t0 = 0
      if (ch) {
        let first
        const gotText = new Promise((r) => (first = r))
        const it = ch.stream(U1, { maxTokens: 400, onText: () => first() })
        ps.stream = (async () => { for await (const _ of it); })()
        ps.send = ch.send(U1, { maxTokens: 400 })
        ps.save = ch.save()
        await Promise.race([gotText, new Promise((r) => setTimeout(r, 10000))])
        // two more, not yet posted when a synchronous end comes
        if (setup.sync) {
          ps.countTokens = ch.countTokens(U1)
          ps.reset = ch.reset()
        }
      } else ps.load = c.load({ engine: ENG, chat: CHAT })
      t0 = performance.now()
      await end(w, c)
      const outs = {}
      for (const [k, p] of Object.entries(ps)) outs[k] = await settle(p, 5000)
      const ok = Object.values(outs).every((r) => r.error && setup.re.test(r.error.message))
      check(`${label}: every pending call rejects (${Object.keys(ps).join(', ')})`, ok && performance.now() - t0 < 5000, Object.entries(outs).map(([k, r]) => `${k}: ${say(r)}`).join(' | ').slice(0, 400))
      const later = await settle(c.checkWebGPU(), 2000)
      const later2 = ch ? await settle(ch.send(U1), 2000) : later
      check(`${label}: later calls reject at once`, later.error && later2.error && later.ms < 200 && later2.ms < 200, `${say(later)} / ${say(later2)}`)
      return c
    }
    await pendingCase('worker.terminate()', { load: true, sync: true, re: /terminated/ }, (w) => w.terminate())
    await pendingCase('a throw at the top level of the worker', { script: '__w-throw.js', load: false, re: /worker failed/ }, async () => {})
    await pendingCase('an unhandled rejection in the worker', { load: true, re: /unhandled rejection/ }, (w) => test(w, 'reject'))
    await pendingCase('client.dispose()', { load: true, sync: true, re: /disposed/ }, (w, c) => c.dispose())
    // A real messageerror could not be made here: what a same-origin dedicated worker can post is
    // either cloned or refused on its own side (a shared WebAssembly memory without isolation
    // throws DataCloneError in the worker). So the event is dispatched on the Worker object:
    // this checks the client's handler, not the browser's delivery of the event.
    await pendingCase('a messageerror (synthetic, dispatched on the Worker object)', { load: true, sync: true, re: /messageerror/ }, (w) => w.dispatchEvent(new MessageEvent('messageerror')))

    // ================= the cache inside the worker =================
    {
      const ns = `wtest-${a.run}`
      const dir = '/examples/model-synth-qwen35/'
      const c = connectWorker(W())
      const n0 = await count(dir)
      const ch1 = await c.load({ engine: ENG, chat: CHAT, cache: { namespace: ns } })
      await ch1.loadVision({ mmprojUrl })
      const n1 = await count(dir)
      const ch2 = await c.load({ engine: ENG, chat: CHAT, cache: { namespace: ns } })
      await ch2.loadVision({ mmprojUrl })
      const n2 = await count(dir)
      const r = await ch2.send(U1, { maxTokens: 24 })
      check('cache in the worker: the first load (and its vision file) downloads, the second load makes no request', n1 - n0 >= 4 && n2 - n1 === 0 && eq(r.tokens, ref.r1.tokens), `${n1 - n0} then ${n2 - n1} request(s)`)
      c.dispose()
      const cache = await openModelCache({ namespace: ns })
      check('the files are in the page origin\'s storage (one cache for page and worker)', (await cache.list()).length >= 4, `${(await cache.list()).length} entries, ${cache.backend}`)
      await cache.clear()
    }

    // ================= Bonsai-1.7B =================
    if (a.dense) {
      const url = `${a.base}/examples/model-1.7b-gguf`
      const E = { modelUrl: url, tune: false }
      const C = { tokenizerJsonUrl: `${url}/tokenizer.json`, tokenizerConfigUrl: `${url}/tokenizer_config.json` }
      const msgs = [{ role: 'user', content: 'What is the capital of France? Answer in one sentence.' }]
      const run = async (chat) => {
        const g = await chat.send(msgs, { maxTokens: 32 })
        const conv = [...msgs, { role: 'assistant', content: g.text }, { role: 'user', content: 'And of Italy?' }]
        const s = await chat.send(conv, { maxTokens: 32, temperature: 0.7, topK: 20, topP: 0.9, seed: 11 })
        return { g, s }
      }
      log('1.7B: main thread')
      const e = await createEngine(E)
      const m = await run(await createChat(e, C))
      e.dispose()
      log('1.7B: worker')
      const c = connectWorker(W())
      const wr = await run(await c.load({ engine: E, chat: C }))
      c.dispose()
      check('1.7B greedy: the tokens of the main-thread chat', eq(wr.g.tokens, m.g.tokens), JSON.stringify(wr.g.text).slice(0, 80))
      check('1.7B seeded sampling, cache-reusing second turn: the same tokens', eq(wr.s.tokens, m.s.tokens) && wr.s.reusedCache === m.s.reusedCache, `reused ${wr.s.reusedCache}`)
      check('1.7B contextTokens: the worker gives the main thread\'s counts', wr.g.contextTokens === m.g.contextTokens && wr.s.contextTokens === m.s.contextTokens && m.s.contextTokens > m.g.contextTokens, `${wr.g.contextTokens}, ${wr.s.contextTokens}`)

      // contextTokens against the engine's own state (the token history a snapshot holds; under
      // overflow 'sinks' the rolled window's filled slots + the last token), on the main thread
      log('1.7B: contextTokens')
      const sum = (r, before = 0) => before + r.inputTokenIds.length + r.tokens.length
      const held = async (chat) => { const sn = await chat.save(); return sn === null ? 0 : sn.engine.version === 2 ? Math.min(sn.engine.roll.cacheLen + 1, E2.maxSeqLen) : sn.engine.ids.length }
      const E2 = { ...E, maxSeqLen: 128, overflow: 'sinks' }
      {
        const en = await createEngine(E)
        const ch = await createChat(en, C)
        const r1 = await ch.send(msgs, { maxTokens: 24 })
        const h1 = await held(ch)
        const conv = [...msgs, { role: 'assistant', content: r1.text }, { role: 'user', content: 'And of Italy?' }]
        const r2 = await ch.send(conv, { maxTokens: 24 })
        const h2 = await held(ch)
        const snap = await ch.save()
        const r3 = await ch.send(conv, { maxTokens: 24, reuseCache: false })
        const h3 = await held(ch)
        check('1.7B contextTokens = the engine\'s history: a cold turn, a reuse turn, a reuseCache:false turn', r1.contextTokens === h1 && h1 === sum(r1) && r2.reusedCache && r2.contextTokens === h2 && h2 === sum(r2, r1.contextTokens) && !r3.reusedCache && r3.contextTokens === h3 && h3 === sum(r3), `${r1.contextTokens}/${h1}, ${r2.contextTokens}/${h2}, ${r3.contextTokens}/${h3}`)
        const sys = { role: 'system', content: 'You are terse.' }
        await ch.prewarm([sys])
        const hp = await held(ch)
        const r4 = await ch.send([sys, ...msgs], { maxTokens: 16 })
        check('1.7B contextTokens after a prewarm: the prewarmed tokens + delta + reply = the engine\'s history', r4.reusedCache && r4.contextTokens === sum(r4, hp) && r4.contextTokens === (await held(ch)), `${hp} -> ${r4.contextTokens}`)
        await ch.restore(snap)
        const r5 = await ch.send([...conv, { role: 'assistant', content: r2.text }, { role: 'user', content: 'Thanks.' }], { maxTokens: 16 })
        check('1.7B contextTokens after restore(): the restored history + delta + reply = the engine\'s history', r5.reusedCache && r5.contextTokens === sum(r5, snap.engine.ids.length) && r5.contextTokens === (await held(ch)), `${snap.engine.ids.length} -> ${r5.contextTokens}`)
        const r6 = await ch.send(msgs, { maxTokens: 40, think: true })
        check('1.7B contextTokens of a think turn (the cache is not kept): prompt + reply, and the engine holds nothing after', r6.contextTokens === sum(r6) && (await ch.save()) === null, `${r6.contextTokens}`)
        en.dispose()
      }
      {
        const en = await createEngine({ ...E, maxSeqLen: 256 })
        const ch = await createChat(en, C)
        const long = 'Please summarise this note. ' + 'The quick brown fox jumps over the lazy dog. '.repeat(14)
        const r1 = await ch.send([{ role: 'user', content: long }], { maxTokens: 16 })
        let info = null
        const conv = [{ role: 'user', content: long }, { role: 'assistant', content: r1.text }, { role: 'user', content: long }]
        const r2 = await ch.send(conv, { maxTokens: 16, onOverflow: (i) => ((info = i), [{ role: 'user', content: 'Say hi.' }]) })
        check('1.7B onOverflow on a turn that would extend the cache: promptTokenCount counts the cached tokens too', info !== null && info.promptTokenCount > info.maxSeqLen && info.promptTokenCount > r1.contextTokens && info.maxSeqLen === 256, JSON.stringify(info))
        check('1.7B contextTokens after the onOverflow retry: the retried turn\'s prompt + reply = the engine\'s history', !r2.reusedCache && r2.contextTokens === sum(r2) && r2.contextTokens === (await held(ch)), `${r2.contextTokens}`)
        en.dispose()
      }
      {
        const en = await createEngine(E2)
        const ch = await createChat(en, C)
        let conv = [{ role: 'user', content: 'Count from one to twenty in words.' }]
        const seen = []
        let arith = 0
        for (let t = 0; t < 4; t++) {
          const r = await ch.send(conv, { maxTokens: 40 })
          arith = r.reusedCache ? sum(r, arith) : sum(r)
          seen.push([r.contextTokens, await held(ch), arith, r.reusedCache])
          conv = [...conv, { role: 'assistant', content: r.text }, { role: 'user', content: 'Go on.' }]
        }
        const ok = seen.every(([c, h]) => c === h && c <= 128) && seen.some(([c, , a]) => a > 128 && c < a) && seen.every(([c, , a]) => a > 128 || c === a)
        check("1.7B overflow 'sinks' (maxSeqLen 128): contextTokens = the rolled window's count (at most 128) after eviction, the plain sum before", ok, JSON.stringify(seen))
        // a turn that stops on its first token (the engine leaves its slot count one further there)
        const q = [{ role: 'user', content: 'Say yes.' }]
        const probe = await ch.send(q, { maxTokens: 1, reuseCache: false })
        const none = await ch.send(q, { maxTokens: 8, reuseCache: false, stopTokens: [probe.tokens[0]] })
        check("1.7B overflow 'sinks': a turn that stops on its first token counts its prompt only", none.tokens.length === 0 && none.contextTokens === none.inputTokenIds.length, `${none.contextTokens} for a ${none.inputTokenIds.length}-token prompt`)
        en.dispose()
      }
    }
  } catch (e) {
    check('unexpected error', false, String((e && e.stack) || e).slice(0, 800))
  }
  return rows
}

// --measure: the 1.7B's decode rate on the main thread and in the worker, interleaved.
async function measureRun(a) {
  const { connectWorker } = await import(`${a.base}/dist/worker.js`)
  const { createEngine } = await import(`${a.base}/dist/index.js`)
  const { createChat } = await import(`${a.base}/dist/chat.js`)
  const url = `${a.base}/examples/model-1.7b-gguf`
  const E = { modelUrl: url }
  const C = { tokenizerJsonUrl: `${url}/tokenizer.json`, tokenizerConfigUrl: `${url}/tokenizer_config.json` }
  const msgs = [{ role: 'user', content: 'Write a long story about a lighthouse keeper.' }]
  const out = []
  const one = async (label, chat) => {
    const t0 = performance.now()
    const r = await chat.send(msgs, { maxTokens: 128, reuseCache: false })
    out.push({ label, tokens: r.tokens.length, tokensPerSecond: +r.tokensPerSecond.toFixed(1), wallMs: Math.round(performance.now() - t0), prefillMs: Math.round(r.prefillMs) })
  }
  const e = await createEngine(E)
  const main = await createChat(e, C)
  const c = connectWorker(new Worker(`${a.base}/__w.js`, { type: 'module' }))
  const wk = await c.load({ engine: E, chat: C })
  await one('warm-up main', main)
  await one('warm-up worker', wk)
  for (let i = 0; i < 3; i++) {
    await one('main thread', main)
    await one('worker', wk)
  }
  e.dispose()
  c.dispose()
  return out
}

// ======================================================================================
let failed = 0
console.log(`bitgpu/worker gate in ${BROWSER}${dense ? '' : ' (examples/model-1.7b-gguf not staged: the 1.7B part is skipped)'}`)
let run = 0
if (MEASURE) {
  if (!dense) { console.log('--measure needs the staged 1.7B'); process.exit(1) }
  const srv = await serve(false)
  const out = await runInBrowser(srv, measureRun, { base: srv.base }, { timeoutMs: 20 * 60000 })
  srv.close()
  if (out?.err) { console.log(`  [FAIL] ${out.err}`); process.exit(1) }
  for (const r of out) console.log(`  ${r.label}: ${r.tokensPerSecond} tok/s decode, ${r.tokens} tokens, prefill ${r.prefillMs} ms, ${r.wallMs} ms on the page`)
  process.exit(0)
}
for (const mode of ['not isolated', 'require-corp']) {
  const srv = await serve(mode === 'not isolated' ? false : 'require-corp')
  console.log(`-- ${mode === 'not isolated' ? 'not isolated' : 'COOP same-origin + COEP require-corp'}`)
  const out = await runInBrowser(srv, pageRun, { base: srv.base, mode: mode === 'not isolated' ? 'plain' : 'coep', isolated: mode !== 'not isolated', template, dense, run: `${++run}${Date.now().toString(36)}` }, { timeoutMs: 30 * 60000 })
  srv.close()
  if (out?.err || !Array.isArray(out)) { console.log(`  [FAIL] the page failed: ${out?.err ?? JSON.stringify(out)}`); failed++; continue }
  for (const [name, ok, detail] of out) {
    console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
    if (!ok) failed++
  }
}
console.log(failed ? `\nWORKER GATE: ${failed} FAILED` : '\nWORKER GATE: PASS')
process.exit(failed ? 1 : 0)
