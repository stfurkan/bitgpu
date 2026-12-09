// Drives the demo page (examples/chat.html?dev: the local build and the manifests in models/)
// through what a visitor does: load a model, call a tool, clear the chat while a reply is being
// written, switch to another model, remove the downloads, switch back. A dev check, not a CI
// gate: it needs system Chrome with WebGPU and the weights of two models on disk.
//
//   npm run build && node scripts/verify-demo.mjs [models-dir]
//     models-dir (default ~/Desktop/bitgpu-models) holds
//       bonsai-1.7b-gguf/Bonsai-1.7B-Q1_0.gguf
//       ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-PTQ1_0.gguf
//     each with its tokenizer.json and tokenizer_config.json. Requests the page makes to the
//     Hugging Face Hub are answered from there, so nothing is downloaded.
//     With ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf there too, the picture
//     checks run: attach, a reply about the picture, the encoder fetched only then, and a
//     reloaded session that continues without it.
import { chromium } from 'playwright-core'
import { createServer } from 'node:http'
import { createReadStream, existsSync, statSync } from 'node:fs'
import { dirname, extname, join, normalize, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const dir = process.argv[2] || join(homedir(), 'Desktop', 'bitgpu-models')
const LOCAL = [
  [/\/Bonsai-1\.7B-(gguf|ONNX)\/resolve\/main\/(.+)$/, 'bonsai-1.7b-gguf'],
  [/\/Ternary-Bonsai-2-(2B-gguf|4B-mlx-2bit)\/resolve\/main\/(.+)$/, 'ternary-bonsai-2-2b-gguf'],
]
for (const f of ['bonsai-1.7b-gguf/Bonsai-1.7B-Q1_0.gguf', 'ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-PTQ1_0.gguf'])
  if (!existsSync(join(dir, f))) { console.log(`missing ${join(dir, f)}`); process.exit(1) }
if (!existsSync(join(root, 'dist', 'index.js'))) { console.log('build first: npm run build'); process.exit(1) }

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' }
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://x')
  // the Hub's files, from disk (the route below redirects the page's Hub requests here)
  const hub = url.pathname.startsWith('/__hub/') ? join(dir, normalize(decodeURIComponent(url.pathname.slice(7)))) : null
  const path = hub ?? join(root, normalize(decodeURIComponent(url.pathname)).replace(/^([/\\])+/, ''))
  if (path.split(sep).includes('..') || !existsSync(path) || !statSync(path).isFile()) return void res.writeHead(404).end()
  res.writeHead(200, { 'content-type': MIME[extname(path)] ?? 'application/octet-stream', 'content-length': statSync(path).size, 'cache-control': 'no-store', 'access-control-allow-origin': '*' })
  createReadStream(path).pipe(res)
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal'] })
let fails = 0
const check = (ok, label, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}${detail ? `  ${detail}` : ''}`); if (!ok) fails++ }
try {
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const visionRequests = [] // the vision bundle and the vision file: nothing asks for them until a picture is sent
  page.on('request', (r) => { if (/mmproj|\/vision(\.js)?(\?|$)/.test(r.url())) visionRequests.push(r.url()) })
  // A deployed (https) copy cannot be redirected to this http server, so it downloads for real.
  if (!process.env.DEMO_URL) await page.route('https://huggingface.co/**', (route) => {
    const u = route.request().url()
    for (const [re, sub] of LOCAL) { const m = re.exec(u); if (m && existsSync(join(dir, sub, m[2]))) return route.fulfill({ status: 302, headers: { location: `${base}/__hub/${sub}/${m[2]}`, 'access-control-allow-origin': '*' } }) }
    return route.abort()
  })
  // DEMO_URL=<url> checks a deployed copy (the published package, weights from the Hub: about
  // 700 MB of downloads) instead of this checkout
  await page.goto(process.env.DEMO_URL || `${base}/examples/chat.html?dev`, { waitUntil: 'load' })
  const state = () => page.evaluate(() => ({
    status: document.getElementById('status').textContent,
    load: document.getElementById('load').textContent, loadOff: document.getElementById('load').disabled,
    modelOff: document.getElementById('model').disabled, promptOff: document.getElementById('prompt').disabled,
    send: document.getElementById('send').textContent, thinkOff: document.getElementById('thinkMode').disabled,
    attachHidden: document.getElementById('attach').hidden, pics: document.querySelectorAll('#log .msg.user img.pic').length,
    metas: [...document.querySelectorAll('#log .msg .meta')].map((m) => m.textContent),
    bubbles: [...document.querySelectorAll('#log .msg')].map((b) => [b.className.replace('msg ', ''), b.textContent.slice(0, 160)]),
    options: [...document.getElementById('model').options].map((o) => o.textContent),
  }))
  const waitReady = async () => {
    // done when the chat is usable, or when the page reports a failure (which the next check prints)
    await page.waitForFunction(() => { const t = document.getElementById('status').textContent; return /load failed|not available|took the GPU/.test(t) || (/ready|session restored/.test(t) && !document.getElementById('prompt').disabled) }, null, { timeout: 300000 })
  }
  const ask = async (q) => {
    await page.fill('#prompt', q)
    await page.click('#send')
    await page.waitForFunction(() => document.getElementById('send').textContent === 'Stop', null, { timeout: 10000 }).catch(() => {})
    await page.waitForFunction(() => document.getElementById('send').textContent === 'Send', null, { timeout: 300000 })
    return state()
  }
  const noError = (s) => !s.bubbles.some(([, t]) => t.startsWith('error:'))

  console.log('1.7B (1-bit, JSON tool protocol)')
  await page.click('#load')
  await waitReady()
  let s = await state()
  check(/ready/.test(s.status) && /int8 decode/.test(s.status), 'loads, status shows the decode mode', s.status.slice(0, 110))
  check(s.load === 'Loaded' && s.loadOff && !s.modelOff, 'Load reads "Loaded"; the model list stays usable')
  check(s.attachHidden, 'a model without a vision file offers no picture button')
  await page.check('#toolMode')
  s = await ask('What is 12.5% of 4,832? Use the calculator.')
  check(noError(s) && s.bubbles.some(([c]) => c.includes('toolcall')), 'tool call round trip', JSON.stringify(s.bubbles.filter(([c]) => c.includes('toolcall'))[0] ?? s.bubbles.at(-1)).slice(0, 150))
  await page.uncheck('#toolMode')
  // Clear while a reply is being written, then talk again
  await page.fill('#prompt', 'Write a long, detailed story about a lighthouse keeper.')
  await page.click('#send')
  await page.waitForFunction(() => document.getElementById('send').textContent === 'Stop' && document.querySelectorAll('#log .msg.assistant').length > 0 && [...document.querySelectorAll('#log .msg.assistant')].at(-1).textContent.length > 20, null, { timeout: 120000 })
  await page.click('#clear')
  await page.waitForFunction(() => document.getElementById('send').textContent === 'Send' && /chat cleared/.test(document.getElementById('status').textContent), null, { timeout: 60000 })
  s = await state()
  check(s.bubbles.length === 0, 'Clear during a reply empties the conversation', `${s.bubbles.length} bubbles left`)
  s = await ask('Reply with the single word: hello')
  check(noError(s) && s.bubbles.length === 2 && s.bubbles[1][1].length > 0, 'the next turn after that Clear works', JSON.stringify(s.bubbles.at(-1)).slice(0, 120))

  console.log('switch to Ternary Bonsai 2 2B (XML tool protocol)')
  await page.selectOption('#model', 'ternary-bonsai-2-2b-ptq1_0-gguf')
  s = await state()
  check(s.load === 'Switch model' && !s.loadOff, 'picking another model offers "Switch model"')
  await page.click('#load')
  await waitReady()
  s = await state()
  check(/ready/.test(s.status) && /ternary-bonsai-2-2b/.test(s.status) && /int8 decode/.test(s.status), 'the second model loads', s.status.slice(0, 110))
  check(s.bubbles.length === 0 && !s.thinkOff, 'its conversation starts empty; Thinking is available')
  await page.check('#toolMode')
  s = await ask('What is 12.5% of 4,832? Use the calculator.')
  check(noError(s), 'tools on an XML-protocol model: no error', JSON.stringify(s.bubbles.at(-1)).slice(0, 160))
  check(s.bubbles.some(([c]) => c.includes('toolcall')), 'tools on an XML-protocol model: the calculator was called', JSON.stringify(s.bubbles.filter(([c]) => c.includes('toolcall'))[0] ?? null).slice(0, 150))
  s = await ask('search internet get me hacker news latest')
  check(noError(s), 'a request no tool covers: answered without an error', JSON.stringify(s.bubbles.at(-1)).slice(0, 160))
  await page.uncheck('#toolMode')

  if (existsSync(join(dir, 'ternary-bonsai-2-2b-gguf', 'Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf'))) {
    console.log('pictures (Ternary Bonsai 2 2B)')
    const pick = async () => { await page.selectOption('#model', 'ternary-bonsai-2-2b-ptq1_0-gguf'); await page.click('#load'); await waitReady() }
    await page.click('#clear')
    await page.waitForFunction(() => /chat cleared/.test(document.getElementById('status').textContent), null, { timeout: 30000 })
    s = await state()
    check(!s.attachHidden, 'a model with a vision file offers the picture button')
    check(visionRequests.length === 0, 'text-only use requested no vision code and no vision file', visionRequests.slice(0, 2).join(' '))
    await page.setInputFiles('#file', join(root, 'test-fixtures', 'vision', 'shapes-640x480.png'))
    check(await page.evaluate(() => !document.getElementById('attachment').hidden && document.getElementById('attThumb').src.startsWith('blob:')), 'a chosen picture shows as an attachment')
    s = await ask('Which shapes are in this picture, and what colours are they?')
    check(noError(s) && s.pics === 1 && /rectangle|square|circle|red|blue/i.test(s.bubbles.at(-1)[1]), 'a reply about the picture', JSON.stringify(s.bubbles.at(-1)).slice(0, 170))
    check(/picture 300 tokens/.test(s.metas.at(-1) ?? ''), 'the reply reports the picture as 300 tokens', (s.metas.at(-1) ?? '').slice(0, 110))
    check(visionRequests.filter((u) => /huggingface\.co.*mmproj/.test(u)).length === 1, 'the vision file was fetched once, when the picture was sent', `${visionRequests.filter((u) => /mmproj/.test(u)).length} request(s) incl. the local redirect`)
    s = await ask('Is the circle on the left or on the right?')
    check(noError(s) && /cache reused/.test(s.metas.at(-1) ?? ''), 'a text follow-up extends the cache', (s.metas.at(-1) ?? '').slice(0, 90))
    // reload: the session comes back with its picture, and continues without the encoder
    await page.waitForTimeout(1500) // the session save is fire-and-forget
    visionRequests.length = 0
    await page.reload({ waitUntil: 'load' })
    await pick()
    s = await state()
    check(/session restored/.test(s.status) && s.pics === 1 && s.bubbles.length === 4, 'after a reload the conversation is restored with its picture', `${s.bubbles.length} bubbles, ${s.pics} picture(s); ${s.status.slice(0, 50)}`)
    s = await ask('And which shape is red?')
    check(noError(s) && /cache reused/.test(s.metas.at(-1) ?? '') && visionRequests.length === 0, 'the restored conversation continues on the saved cache, without loading the encoder', `${(s.metas.at(-1) ?? '').slice(0, 80)}; ${visionRequests.length} vision requests`)
    await page.click('#clear')
    await page.waitForFunction(() => /chat cleared/.test(document.getElementById('status').textContent), null, { timeout: 30000 })
  } else console.log('  [skip] pictures: no Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf in the models directory')

  console.log('remove the downloads, switch back')
  s = await state()
  check(s.options.some((o) => / · downloaded$/.test(o)), 'loaded models are marked as downloaded')
  await page.click('#wipe')
  await page.waitForFunction(() => /downloaded models removed/.test(document.getElementById('status').textContent), null, { timeout: 30000 })
  s = await state()
  check(!s.options.some((o) => / · downloaded$/.test(o)), 'after removing them no model is marked as downloaded')
  check(!s.modelOff && !s.promptOff, 'the model list and the loaded chat stay usable')
  await page.selectOption('#model', 'bonsai-1.7b-gguf')
  await page.click('#load')
  await waitReady()
  s = await state()
  check(/session restored/.test(s.status) && s.bubbles.length === 2, 'switching back restores that model\'s saved conversation', `${s.bubbles.length} bubbles; ${s.status.slice(0, 60)}`)
  s = await ask('And now reply with the single word: goodbye')
  check(noError(s) && s.bubbles.length === 4, 'and the restored conversation continues')
  check(errors.length === 0, 'no uncaught page errors', errors.slice(0, 3).join(' | '))
} finally {
  await browser.close()
  server.close()
}
console.log(fails === 0 ? '\nDEMO PASS' : `\n${fails} DEMO CHECK(S) FAILED`)
process.exit(fails === 0 ? 0 : 1)
