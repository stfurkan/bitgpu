// GPU gate for device loss (DeviceLostError): the device is destroyed under a loaded engine,
// at rest and while calls run, the way a driver reset or a GPU process crash takes it away.
// Every engine call made afterwards must reject (or throw) DeviceLostError at once, calls that
// were running or queued must reject with it instead of hanging, the onDeviceLost callback and
// `engine.lost` must report it, bitgpu/vision and bitgpu/chat calls must do the same, a dispose()
// must NOT count as a loss, and a fresh engine created afterwards must give the tokens an engine
// gave before any loss. Nothing may take longer than TIMEOUT_MS.
//
// Models: the synthetic 1-bit hybrid (and its synthetic vision file), and the dense 1.7B when it
// is staged (examples/model-1.7b-gguf; skipped otherwise). Stage the synthetic model first:
// `python3 tools/gen-synth-qwen35.py && npm run build` (== npm run test:lost).
import { chromium } from 'playwright-core'
import { readFileSync, existsSync } from 'node:fs'
import { join, dirname, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:http'

const REPO = join(dirname(fileURLToPath(import.meta.url)), '..')
const SYNTH = join(REPO, 'examples', 'model-synth-qwen35')
if (!existsSync(join(SYNTH, 'manifest.json'))) { console.log('stage the model first: python3 tools/gen-synth-qwen35.py'); process.exit(1) }
if (!existsSync(join(REPO, 'dist', 'index.js'))) { console.log('build first: npm run build'); process.exit(1) }
const dense = existsSync(join(REPO, 'examples', 'model-1.7b-gguf', 'manifest.json'))
const CT = { '.js': 'text/javascript', '.json': 'application/json', '.html': 'text/html' }
const server = createServer((req, res) => {
  try {
    const p = decodeURIComponent(req.url.split('?')[0])
    if (p === '/') { res.setHeader('content-type', 'text/html'); return res.end('<!doctype html><title>lost</title>') }
    const body = readFileSync(join(REPO, p))
    res.setHeader('content-type', CT[extname(p)] || 'application/octet-stream')
    res.end(body)
  } catch { res.statusCode = 404; res.end('nf') }
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
const ids = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-synth-qwen35', 'params.json'), 'utf8')).ids
const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: process.env.BROWSER_HEADLESS !== '0', args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal'],
})

// Runs in the page. Returns [name, ok, detail] rows.
const pageRun = async ({ base, ids, dense }) => {
  const TIMEOUT_MS = 5000
  const rows = []
  const check = (name, ok, detail = '') => rows.push([name, !!ok, detail])
  const { createEngine, DeviceLostError } = await import(`${base}/dist/index.js`)
  const { createVision } = await import(`${base}/dist/vision.js`)
  const { createChat } = await import(`${base}/dist/chat.js`)
  // settle(p): how p ended, within TIMEOUT_MS
  const settle = async (p) => {
    const t0 = performance.now()
    let timer
    const to = new Promise((r) => (timer = setTimeout(() => r({ timeout: true }), TIMEOUT_MS)))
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
  const say = (r) => (r.timeout ? `TIMEOUT after ${TIMEOUT_MS} ms` : r.error ? `${r.error.name}: ${String(r.error.message).slice(0, 80)}${r.ms !== undefined ? ` (${r.ms.toFixed(1)} ms)` : ''}` : `resolved${r.ms !== undefined ? ` (${r.ms.toFixed(1)} ms)` : ''}`)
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
      const r = await settle(p)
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
  return rows
}

let fail = 0
try {
  const page = await browser.newPage()
  page.on('pageerror', (e) => { console.log('  [pageerror]', String(e)); fail++ })
  await page.goto(`${base}/`)
  const rows = await page.evaluate(pageRun, { base, ids, dense })
  for (const [name, ok, detail] of rows) {
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`)
    if (!ok) fail++
  }
  if (!dense) console.log('  [skip] the 1.7B cases: examples/model-1.7b-gguf is not staged')
} finally {
  await browser.close()
  server.close()
}
console.log(fail ? `\nDEVICE LOSS GATE FAIL (${fail})` : '\nDEVICE LOSS GATE PASS')
process.exit(fail ? 1 : 0)
