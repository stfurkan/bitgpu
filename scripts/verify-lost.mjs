// GPU gate for device loss (DeviceLostError): the device is destroyed under a loaded engine,
// at rest and while calls run, the way a driver reset or a GPU process crash takes it away.
// Every engine call made afterwards must reject (or throw) DeviceLostError at once, calls that
// were running or queued must reject with it instead of hanging, the onDeviceLost callback and
// `engine.lost` must report it, bitgpu/vision and bitgpu/chat calls must do the same, a dispose()
// must NOT count as a loss, and a fresh engine created afterwards must give the tokens an engine
// gave before any loss. Nothing may take longer than TIMEOUT_MS (5 s; the in-flight greedy and
// sampled cases: TIMEOUT_MS plus the prefill they run before their kill point), and a call
// running when the device goes must reject within a second of the loss.
//
// bitgpu/chat's createRecoverableChat on the same device losses: a chat that never loses its
// device gives a plain chat's tokens; a loss while idle is recovered at once and the next send
// gives a cold chat's tokens; a loss before any output is retried silently (same tokens, nothing
// twice); a loss after output rejects that call with DeviceLostError and the next call works;
// repeated losses stop at maxRecoveries with DeviceLostError; the old vision encoder and engine
// (or the given dispose) are released; a hidden page waits for visibility before recovering.
//
// Models: the synthetic 1-bit hybrid (and its synthetic vision file), and the dense 1.7B when it
// is staged (examples/model-1.7b-gguf; skipped otherwise). Stage the synthetic model first:
// `python3 tools/gen-synth-qwen35.py && npm run build` (== npm run test:lost). Chrome by default;
// BROWSER=firefox runs the same page in the installed Firefox (scripts/lib/harness.mjs).
import { readFileSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, launchChrome, runInBrowser, serveRepo } from './lib/harness.mjs'

const SYNTH = join(REPO, 'examples', 'model-synth-qwen35')
if (!existsSync(join(SYNTH, 'manifest.json'))) { console.log('stage the model first: python3 tools/gen-synth-qwen35.py'); process.exit(1) }
if (!existsSync(join(REPO, 'dist', 'index.js'))) { console.log('build first: npm run build'); process.exit(1) }
// LOST_DENSE=0 leaves the 1.7B out. The greedy and sampled in-flight cases kill the device at
// their third token, after a 300-token prefill; the wait for them is TIMEOUT_MS plus twice that
// prefill's time measured in the same browser (Firefox 162 takes longer than TIMEOUT_MS for it on
// the 1.7B), and the promptness claim is the separate "within a second of the loss" check.
const dense = process.env.LOST_DENSE !== '0' && existsSync(join(REPO, 'examples', 'model-1.7b-gguf', 'manifest.json'))
const server = await serveRepo({ pages: { '/': blankPage('lost') } })
const base = server.base
const ids = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-synth-qwen35', 'params.json'), 'utf8')).ids
const chrome = browserName() === 'chrome'
const browser = chrome ? await launchChrome() : null

// Runs in the page. Returns [name, ok, detail] rows.
const pageRun = async ({ base, ids, dense }) => {
  const TIMEOUT_MS = 5000
  const rows = []
  const check = (name, ok, detail = '') => rows.push([name, !!ok, detail])
  const { createEngine, DeviceLostError } = await import(`${base}/dist/index.js`)
  const { createVision } = await import(`${base}/dist/vision.js`)
  const { createChat } = await import(`${base}/dist/chat.js`)
  // settle(p): how p ended, within `ms` (TIMEOUT_MS unless a case's wait includes work before
  // its kill point)
  const settle = async (p, ms = TIMEOUT_MS) => {
    const t0 = performance.now()
    let timer
    const to = new Promise((r) => (timer = setTimeout(() => r({ timeout: true, ms }), ms)))
    const r = await Promise.race([Promise.resolve(p).then((v) => ({ value: v }), (e) => ({ error: e })), to])
    clearTimeout(timer)
    return { ...r, ms: performance.now() - t0 }
  }
  const sync = (fn) => {
    try {
      return { value: fn() }
    } catch (e) {
      return { error: e }
    }
  }
  const isLost = (r) => r.error instanceof DeviceLostError
  const say = (r) => (r.timeout ? `TIMEOUT after ${Math.round(r.ms)} ms` : r.error ? `${r.error.name}: ${String(r.error.message).slice(0, 80)}${r.ms !== undefined ? ` (${r.ms.toFixed(1)} ms)` : ''}` : `resolved${r.ms !== undefined ? ` (${r.ms.toFixed(1)} ms)` : ''}`)
  const expectLost = (name, r) => check(name, isLost(r), say(r))

  // a ChatML tokenizer whose ids all fit the synthetic model's 256-token vocabulary: byte tokens
  // 0..239 (prompts are ASCII), the chat markers at 240..249, fillers up to 255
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
    const config = {
      chat_template: "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}",
      eos_token: '<|im_end|>',
    }
    return { json, config }
  }

  const engineCases = async (tag, url) => {
    // reference tokens from an engine that never saw a loss
    const ref = await createEngine({ modelUrl: url, tune: false })
    const want = (await ref.generate(ids.slice(0, 8), { maxTokens: 6 })).tokens
    // the prefill before the greedy / sampled kill point, timed on a fresh engine as theirs are
    const prefillMs = (await ref.prefill(ids)).prefillMs
    const flightMs = TIMEOUT_MS + 2 * prefillMs
    check(`${tag} the 300-token prefill before the in-flight kill points, timed`, prefillMs > 0, `${prefillMs.toFixed(0)} ms; in-flight wait ${flightMs.toFixed(0)} ms`)
    ref.dispose()

    // at rest
    {
      const cb = []
      const e = await createEngine({ modelUrl: url, tune: false, onDeviceLost: (i) => cb.push(i) })
      await e.generate(ids.slice(0, 8), { maxTokens: 2 })
      e.device.destroy()
      const li = await settle(e.lost)
      check(`${tag} at rest: engine.lost resolves`, li.value && typeof li.value.reason === 'string', JSON.stringify(li.value))
      check(`${tag} at rest: onDeviceLost called once`, cb.length === 1, JSON.stringify(cb))
      const g = await settle(e.generate(ids.slice(0, 4), { maxTokens: 4 }))
      expectLost(`${tag} at rest: generate`, g)
      check(`${tag} at rest: the error carries the browser's reason`, g.error?.info?.reason === li.value?.reason && typeof g.error?.info?.message === 'string', JSON.stringify(g.error?.info))
      expectLost(`${tag} at rest: generate, sampled`, await settle(e.generate(ids.slice(0, 4), { maxTokens: 4, temperature: 0.7, seed: 1 })))
      expectLost(`${tag} at rest: prefill`, await settle(e.prefill(ids.slice(0, 4))))
      expectLost(`${tag} at rest: forward`, await settle(e.forward(ids.slice(0, 4))))
      expectLost(`${tag} at rest: saveCache`, await settle(e.saveCache()))
      expectLost(`${tag} at rest: restoreCache`, await settle(e.restoreCache({ version: 1 })))
      expectLost(`${tag} at rest: resetCache throws`, sync(() => e.resetCache()))
      check(`${tag} at rest: dispose after the loss does not throw`, !sync(() => e.dispose()).error)
    }
    // while running, and a call queued behind it
    for (const mode of ['greedy', 'sampled', 'prefill', 'saveCache']) {
      const e = await createEngine({ modelUrl: url, tune: false })
      await e.generate(ids.slice(0, 16), { maxTokens: 2 })
      let n = 0
      let tKill = 0
      const kill = () => { tKill = performance.now(); e.device.destroy() }
      let p
      if (mode === 'greedy') p = e.generate(ids, { maxTokens: 500, onToken: () => { if (++n === 3) kill() } })
      else if (mode === 'sampled') p = e.generate(ids, { maxTokens: 500, temperature: 0.7, topK: 20, seed: 1, onToken: () => { if (++n === 3) kill() } })
      else if (mode === 'prefill') { p = e.prefill([...ids, ...ids, ...ids]); setTimeout(kill, 0) }
      else { p = e.saveCache(); kill() }
      const q = e.generate(ids.slice(0, 4), { maxTokens: 4 })
      const r = await settle(p, mode === 'greedy' || mode === 'sampled' ? flightMs : TIMEOUT_MS)
      const since = performance.now() - tKill
      expectLost(`${tag} ${mode} in flight: rejects`, r)
      check(`${tag} ${mode} in flight: within a second of the loss`, since < 1000, `${since.toFixed(1)} ms`)
      expectLost(`${tag} ${mode}: the call queued behind it`, await settle(q))
      expectLost(`${tag} ${mode}: a call after it`, await settle(e.generate(ids.slice(0, 4), { maxTokens: 4 })))
      e.dispose()
    }
    // dispose is not a loss
    {
      const cb = []
      const e = await createEngine({ modelUrl: url, tune: false, onDeviceLost: (i) => cb.push(i) })
      e.dispose()
      const li = await settle(e.lost)
      await new Promise((r) => setTimeout(r, 100))
      check(`${tag} dispose: engine.lost resolves 'destroyed'`, li.value?.reason === 'destroyed', JSON.stringify(li.value))
      check(`${tag} dispose: onDeviceLost not called`, cb.length === 0)
      const g = await settle(e.generate(ids.slice(0, 4), { maxTokens: 2 }))
      check(`${tag} dispose: a later call is not reported as a device loss`, !g.timeout && !isLost(g), say(g))
    }
    // a fresh engine works and gives the reference tokens
    {
      const e = await createEngine({ modelUrl: url, tune: false })
      const got = (await e.generate(ids.slice(0, 8), { maxTokens: 6 })).tokens
      check(`${tag} a fresh engine after the losses gives the same tokens`, got.join() === want.join(), `[${got}] vs [${want}]`)
      e.dispose()
    }
  }
  const synthUrl = `${base}/examples/model-synth-qwen35`
  await engineCases('synthetic hybrid', synthUrl)
  if (dense) await engineCases('1.7B', `${base}/examples/model-1.7b-gguf`)

  // bitgpu/vision
  {
    const vo = { mmprojUrl: `${synthUrl}/mmproj-synth.gguf` }
    const img = { width: 64, height: 48, data: new Uint8Array(64 * 48 * 3).map((_, i) => (i * 37) & 255) }
    const e = await createEngine({ modelUrl: synthUrl, tune: false })
    const v = await createVision(e, vo)
    const before = await v.encode(img)
    const p = v.encode(img)
    e.device.destroy()
    expectLost('vision: encode in flight', await settle(p))
    expectLost('vision: encode after the loss', await settle(v.encode(img)))
    expectLost('vision: createVision on the lost engine', await settle(createVision(e, vo)))
    check('vision: dispose after the loss does not throw', !sync(() => v.dispose()).error)
    const e2 = await createEngine({ modelUrl: synthUrl, tune: false })
    const v2 = await createVision(e2, vo)
    const again = await v2.encode(img)
    let same = again.rows.length === before.rows.length
    for (let i = 0; same && i < again.rows.length; i++) same = Object.is(again.rows[i], before.rows[i])
    check('vision: a fresh engine encodes the same rows', same)
    v2.dispose()
    e2.dispose()
    // the device lost while the vision file loads
    const e3 = await createEngine({ modelUrl: synthUrl, tune: false })
    const pv = createVision(e3, vo)
    e3.device.destroy()
    const r = await settle(pv)
    check('vision: createVision while the device is lost does not hang', !r.timeout, say(r))
  }

  // the device lost while the load waits on it after the weights are in, with the lost device's
  // popErrorScope / onSubmittedWorkDone / mapAsync never settling, as WebKit can leave them:
  // createEngine rejects with DeviceLostError at once (0.30.2 waited for good)
  {
    const P = { pop: GPUDevice.prototype.popErrorScope, done: GPUQueue.prototype.onSubmittedWorkDone, map: GPUBuffer.prototype.mapAsync, req: GPUAdapter.prototype.requestDevice }
    const never = new Promise(() => {})
    let dev = null, pops = 0, hang = false, at = ''
    const kill = () => { hang = true; dev.destroy(); return never }
    GPUAdapter.prototype.requestDevice = async function (...a) { dev = await P.req.apply(this, a); return dev }
    GPUDevice.prototype.popErrorScope = function () { return hang || (at === 'scope' && pops === 0 && ++pops) ? kill() : (pops++, P.pop.call(this)) }
    GPUQueue.prototype.onSubmittedWorkDone = function () { return hang || (at === 'check' && pops >= 2) ? kill() : P.done.call(this) }
    GPUBuffer.prototype.mapAsync = function (...a) { return hang || (at === 'check' && pops >= 2) ? kill() : P.map.apply(this, a) }
    try {
      for (const [name, where] of [['at its error scope, once the weights are in', 'scope'], ['in its load-time check of integer decode', 'check']]) {
        pops = 0
        hang = false
        at = where
        const r = await settle(createEngine({ modelUrl: synthUrl, tune: false }))
        check(`load: the device lost ${name}, its waits never settling: createEngine rejects with DeviceLostError at once`, isLost(r) && r.ms < 1000 && hang, say(r))
      }
    } finally {
      at = ''
      GPUAdapter.prototype.requestDevice = P.req
      GPUDevice.prototype.popErrorScope = P.pop
      GPUQueue.prototype.onSubmittedWorkDone = P.done
      GPUBuffer.prototype.mapAsync = P.map
    }
  }

  // bitgpu/chat
  {
    const tokenizer = miniTokenizer()
    const e = await createEngine({ modelUrl: synthUrl, tune: false })
    const chat = await createChat(e, { tokenizer })
    const first = await chat.send([{ role: 'user', content: 'hello there' }], { maxTokens: 4 })
    check('chat: a turn before the loss', first.tokens.length > 0, `${first.tokens.length} tokens`)
    // the device goes on the engine's second token of the next turn (chat's own callbacks only
    // see visible text, which this model's random tokens may not produce)
    let n = 0
    const gen = e.generate
    e.generate = (tids, o) => gen(tids, { ...o, onToken: (t) => { o.onToken?.(t); if (++n === 2) e.device.destroy() } })
    const p = chat.send([{ role: 'user', content: 'and again, a longer answer please' }], { maxTokens: 400 })
    const q = chat.send([{ role: 'user', content: 'queued' }], { maxTokens: 4 })
    expectLost('chat: send in flight', await settle(p))
    expectLost('chat: send queued behind it', await settle(q))
    expectLost('chat: send after the loss', await settle(chat.send([{ role: 'user', content: 'x' }])))
    const it = chat.stream([{ role: 'user', content: 'x' }])
    expectLost('chat: stream after the loss', await settle((async () => { for await (const _ of it); })()))
    expectLost('chat: prewarm after the loss', await settle(chat.prewarm([{ role: 'system', content: 's' }])))
    expectLost('chat: save after the loss', await settle(chat.save()))
    expectLost('chat: restore after the loss', await settle(chat.restore({ version: 1 })))
    expectLost('chat: reset throws', sync(() => chat.reset()))
    check('chat: countTokens (no GPU) still works', sync(() => chat.countTokens([{ role: 'user', content: 'x' }])).value > 0)
    const e2 = await createEngine({ modelUrl: synthUrl, tune: false })
    const chat2 = await createChat(e2, { tokenizer })
    const again = await chat2.send([{ role: 'user', content: 'hello there' }], { maxTokens: 4 })
    check('chat: a fresh engine gives the same first turn', again.tokens.join() === first.tokens.join(), `[${again.tokens}] vs [${first.tokens}]`)
    e2.dispose()
  }

  // bitgpu/chat: createRecoverableChat
  {
    const { createRecoverableChat } = await import(`${base}/dist/chat.js`)
    const tokenizer = miniTokenizer()
    const vo = { mmprojUrl: `${synthUrl}/mmproj-synth.gguf` }
    const img = { width: 64, height: 48, data: new Uint8Array(64 * 48 * 3).map((_, i) => (i * 37) & 255) }
    const until = async (cond, ms = TIMEOUT_MS) => { const t0 = performance.now(); while (!cond() && performance.now() - t0 < ms) await new Promise((r) => setTimeout(r, 10)); return cond() }
    // the conversation: a prompt whose reply has visible text early (this model's tokens are
    // random bytes; some prompts end at once or hold back incomplete characters)
    const ref = await createEngine({ modelUrl: synthUrl, tune: false })
    const refChat = await createChat(ref, { tokenizer })
    let P = null, r1 = null
    for (const q of ['hello there', 'tell me something', 'abc', 'what is this', 'a longer question, please answer it']) {
      refChat.reset()
      const deltas = []
      const r = await refChat.send([{ role: 'user', content: q }], { maxTokens: 24, onText: (d) => deltas.push(d) })
      if (deltas.length >= 2 && r.tokens.length >= 8) { P = q; r1 = r; break }
    }
    check('recoverable: a prompt with visible text found for this model', P !== null)
    const U1 = [{ role: 'user', content: P }]
    const conv2 = [...U1, { role: 'assistant', content: r1.text }, { role: 'user', content: 'and more' }]
    const r2 = await refChat.send(conv2, { maxTokens: 12 }) // reuses the cache (live)
    ref.dispose()
    const coldE = await createEngine({ modelUrl: synthUrl, tune: false })
    const cold2 = await (await createChat(coldE, { tokenizer })).send(conv2, { maxTokens: 12 }) // a new engine's full prefill
    coldE.dispose()
    // create(): a new engine + chat (+ vision), with hooks that take the device away
    const mk = (o = {}) => {
      const st = { made: [], recovered: [], killOnCall: false, killEvery: false, disposedVision: 0, disposedEngine: 0, disposedParts: 0 }
      const create = async () => {
        const e = await createEngine({ modelUrl: synthUrl, tune: false })
        const gen = e.generate
        e.generate = (tids, go) => {
          const p = gen(tids, go)
          if (st.killOnCall || st.killEvery) { st.killOnCall = false; e.device.destroy() } // during the prefill: before any output
          return p
        }
        const realDispose = e.dispose
        e.dispose = () => { st.disposedEngine++; realDispose() }
        const parts = { engine: e, chat: await createChat(e, { tokenizer }) }
        if (o.vision) {
          const v = await createVision(e, vo)
          const vd = v.dispose
          v.dispose = () => { st.disposedVision++; vd() }
          parts.vision = v
          st.visions = [...(st.visions ?? []), v]
        }
        if (o.dispose) parts.dispose = () => { st.disposedParts++; parts.vision?.dispose(); realDispose(); throw new Error('throws on purpose') }
        st.made.push(e)
        return parts
      }
      return { st, opts: { create, onRecover: (x) => st.recovered.push(x), ...o.opts } }
    }
    // never lost: a plain chat's tokens
    {
      const { st, opts } = mk()
      const rc = await createRecoverableChat(opts)
      const a = await rc.send(U1, { maxTokens: 24 })
      const b = await rc.send(conv2, { maxTokens: 12 })
      let streamed = ''
      rc.reset()
      const it = rc.stream(U1, { maxTokens: 24 })
      let fin
      for (;;) { const n = await it.next(); if (n.done) { fin = n.value; break } streamed += n.value }
      check('recoverable, never lost: the same tokens as a plain chat (two turns, cache reused, stream)', a.tokens.join() === r1.tokens.join() && b.tokens.join() === r2.tokens.join() && b.reusedCache === r2.reusedCache && fin.tokens.join() === r1.tokens.join() && streamed === fin.text, `[${a.tokens}] [${b.tokens}] reused ${b.reusedCache}`)
      check('recoverable, never lost: one engine, no recovery', st.made.length === 1 && st.recovered.length === 0 && rc.engine === st.made[0])
      rc.dispose()
    }
    // a loss while idle
    {
      const { st, opts } = mk({ vision: true })
      const rc = await createRecoverableChat(opts)
      await rc.send(U1, { maxTokens: 24 })
      const old = rc.engine
      const v0 = await st.visions[0].encode(img)
      old.device.destroy()
      const ok = await until(() => st.recovered.length === 1)
      check('recoverable, loss while idle: recovered without a call', ok && st.made.length === 2 && rc.engine === st.made[1] && typeof st.recovered[0].info.reason === 'string' && st.recovered[0].attempt === 1, JSON.stringify(st.recovered))
      check('recoverable, loss while idle: the old vision encoder and engine were released', st.disposedVision === 1 && st.disposedEngine === 1, `vision ${st.disposedVision}, engine ${st.disposedEngine}`)
      const b = await rc.send(conv2, { maxTokens: 12 })
      check("recoverable, loss while idle: the next send is a new engine's full prefill (a cold chat's tokens)", !b.reusedCache && b.tokens.join() === cold2.tokens.join(), `[${b.tokens}] vs [${cold2.tokens}]`)
      const v1 = await st.visions[1].encode(img)
      let same = v1.rows.length === v0.rows.length
      for (let i = 0; same && i < v1.rows.length; i++) same = Object.is(v1.rows[i], v0.rows[i])
      check('recoverable, loss while idle: the new vision encoder encodes the same rows', same)
      rc.dispose()
      check('recoverable: dispose() releases the current parts', st.disposedVision === 2 && st.disposedEngine === 2)
    }
    // a loss before any output: retried silently
    {
      const { st, opts } = mk()
      const rc = await createRecoverableChat(opts)
      st.killOnCall = true
      let text = ''
      const r = await settle(rc.send(U1, { maxTokens: 24, onText: (d) => (text += d) }))
      check('recoverable, loss before output: the call resolves with the reply a plain chat gives', !r.error && !r.timeout && r.value.tokens.join() === r1.tokens.join() && text === r.value.text, say(r))
      check('recoverable, loss before output: one recovery, nothing emitted twice', st.recovered.length === 1 && st.made.length === 2)
      st.killOnCall = true
      let streamed = ''
      for await (const d of rc.stream(U1, { maxTokens: 24 })) streamed += d
      check('recoverable, loss before output: a stream is retried the same way', streamed === r1.text && st.recovered.length === 2)
      rc.dispose()
    }
    // a loss after output: that call rejects, the next works
    {
      const { st, opts } = mk()
      const rc = await createRecoverableChat(opts)
      let text = '', n = 0
      const r = await settle(rc.send(U1, { maxTokens: 24, onText: (d) => { text += d; if (++n === 1) rc.engine.device.destroy() } }))
      expectLost('recoverable, loss after output: that call rejects with DeviceLostError', r)
      check('recoverable, loss after output: the output so far was emitted once, the chat recovered', text.length > 0 && r1.text.startsWith(text) && st.recovered.length === 1 && st.made.length === 2, JSON.stringify(text))
      const q = await rc.send(U1, { maxTokens: 24 })
      check('recoverable, loss after output: the next call gives the plain reply', q.tokens.join() === r1.tokens.join())
      // a call queued behind a cut one runs again on the new engine
      n = 0
      const p1 = settle(rc.send(U1, { maxTokens: 24, onText: () => { if (++n === 1) rc.engine.device.destroy() } }))
      const p2 = settle(rc.send(U1, { maxTokens: 24 }))
      const [a, b] = [await p1, await p2]
      check('recoverable: a call queued behind a cut one runs on the new engine', isLost(a) && !b.error && b.value?.tokens.join() === r1.tokens.join(), `${say(a)} / ${say(b)}`)
      rc.dispose()
    }
    // repeated losses up to maxRecoveries
    {
      const { st, opts } = mk({ opts: { maxRecoveries: 2 } })
      const rc = await createRecoverableChat(opts)
      st.killEvery = true
      const r = await settle(rc.send(U1, { maxTokens: 24 }))
      expectLost('recoverable, repeated losses: after maxRecoveries the call rejects with DeviceLostError', r)
      check('recoverable, repeated losses: two recoveries (1, 2), three engines', st.recovered.map((x) => x.attempt).join() === '1,2' && st.made.length === 3, JSON.stringify(st.recovered.map((x) => x.attempt)))
      const r2b = await settle(rc.send(U1, { maxTokens: 24 }))
      check('recoverable, repeated losses: a later call rejects with the same error at once', r2b.error === r.error && r2b.ms < 100, say(r2b))
      rc.dispose()
    }
    // a given dispose() is used instead; its throw does not stop the recovery
    {
      const { st, opts } = mk({ vision: true, dispose: true })
      const rc = await createRecoverableChat(opts)
      st.killOnCall = true
      const r = await settle(rc.send(U1, { maxTokens: 24 }))
      check('recoverable: the given dispose() releases the old parts (it throws; the recovery goes on)', !r.error && st.disposedParts === 1 && st.disposedVision === 1 && st.disposedEngine === 0 && r.value.tokens.join() === r1.tokens.join(), `${say(r)} parts ${st.disposedParts} vision ${st.disposedVision} engine ${st.disposedEngine}`)
      rc.dispose()
    }
    // a hidden page waits
    {
      let vis = 'hidden'
      Object.defineProperty(document, 'visibilityState', { get: () => vis, configurable: true })
      try {
        const { st, opts } = mk()
        const rc = await createRecoverableChat(opts)
        rc.engine.device.destroy()
        await new Promise((r) => setTimeout(r, 400))
        check('recoverable, hidden page: no new engine while hidden', st.made.length === 1 && st.recovered.length === 0)
        const p = settle(rc.send(U1, { maxTokens: 24 }))
        await new Promise((r) => setTimeout(r, 50))
        vis = 'visible'
        document.dispatchEvent(new Event('visibilitychange'))
        const r = await p
        check('recoverable, hidden page: recovered once visible; a send made meanwhile gives the plain reply', !r.error && st.recovered.length === 1 && st.made.length === 2 && r.value.tokens.join() === r1.tokens.join(), say(r))
        rc.dispose()
        vis = 'hidden'
        const w = mk({ opts: { waitForVisible: false } })
        const rc2 = await createRecoverableChat(w.opts)
        rc2.engine.device.destroy()
        check('recoverable, waitForVisible false: recovers while hidden', await until(() => w.st.recovered.length === 1))
        rc2.dispose()
      } finally {
        delete document.visibilityState
      }
    }
  }
  return rows
}

let fail = 0
try {
  let rows
  if (chrome) {
    const page = await browser.newPage()
    page.on('pageerror', (e) => { console.log('  [pageerror]', String(e)); fail++ })
    await page.goto(`${base}/`)
    rows = await page.evaluate(pageRun, { base, ids, dense })
  } else {
    // BROWSER=firefox (or safari): the same page through the harness (it posts its rows back)
    console.log(`===== ${browserName()} =====`)
    rows = await runInBrowser(server, pageRun, { base, ids, dense }, { timeoutMs: 30 * 60000 })
    if (!Array.isArray(rows)) rows = [['the page ran and posted its result back', false, rows?.err ?? JSON.stringify(rows)]]
  }
  for (const [name, ok, detail] of rows) {
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`)
    if (!ok) fail++
  }
  if (!dense) console.log(`  [skip] the 1.7B cases: ${process.env.LOST_DENSE === '0' ? 'LOST_DENSE=0' : 'examples/model-1.7b-gguf is not staged'}`)
} finally {
  await browser?.close()
  server.close()
}
console.log(fail ? `\nDEVICE LOSS GATE FAIL (${fail})` : '\nDEVICE LOSS GATE PASS')
process.exit(fail ? 1 : 0)
