// Drives the two example pages through what a visitor does, in Chrome, against the local build:
// examples/chat.html (load a model, call a tool, lose the GPU device and go on, clear the chat
// while a reply is being written, switch to another model, pictures, remove the downloads,
// switch back) and examples/worker.html (the same package in a worker: load, stream, stop, a
// picture with the encoder loaded only then). A dev check, not a CI gate: it needs system Chrome
// with WebGPU and the weights of two models on disk.
//
//   npm run build && node scripts/verify-demo.mjs [models-dir]
//     models-dir (default ~/Desktop/bitgpu-models) holds
//       bonsai-1.7b-gguf/Bonsai-1.7B-Q1_0.gguf
//       ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-PTQ1_0.gguf
//     each with its tokenizer.json and tokenizer_config.json. Requests the page makes to the
//     Hugging Face Hub are answered from there, so nothing is downloaded.
//     With ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf there too, the picture
//     checks run: attach, a reply about the picture, the encoder fetched only then, and a
//     reloaded session that continues without it. With Ternary-Bonsai-2-2B-PQ2_0.gguf there too,
//     the 2B's second entry (PQ2_0) is loaded and talked to as well.
//
// The pages run as published: their imports name the package on esm.sh at package.json's
// version and their presets name the manifests on jsDelivr at that release tag. The browser's
// requests for those are answered from this checkout (a module on esm.sh is answered with one
// that re-exports the built file from dist/, so every entry shares one copy of the code, as the
// pages' own imports do; a manifest or aux file on jsDelivr with the file in models/). chat.html
// also runs once with ?dev, which imports ../dist and ../models itself.
//
// Every response carries the Content-Security-Policy the pages are meant to run under (CSP
// below: no 'unsafe-eval', no 'unsafe-inline'; the inline script and style of each page by
// hash), and the run fails on any violation report.
//
// It also checks the page's calculator tool without a browser: the function is read out of
// chat.html and compared with the old eval-based one on fixed and random expressions.
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { homedir } from 'node:os'
import { pathToFileURL } from 'node:url'
import { REPO as root, launchChrome, serveRepo } from './lib/harness.mjs'

let fails = 0
const check = (ok, label, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}${detail ? `  ${detail}` : ''}`); if (!ok) fails++ }

// ---- the calculator (no browser) ----
const chatHtml = readFileSync(join(root, 'examples', 'chat.html'), 'utf8')
{
  console.log('calculator tool (read out of examples/chat.html)')
  const from = chatHtml.indexOf('    function calculate(')
  const to = chatHtml.indexOf('// ── end calculator ──')
  if (from < 0 || to < from) { console.log('  [FAIL] calculate() not found in examples/chat.html'); process.exit(1) }
  const src = chatHtml.slice(from, to)
  check(!/\bFunction\b|\beval\b/.test(src), 'it calls neither eval nor Function')
  const calculate = new Function(`${src}; return calculate`)()
  // the page's evaluator before (JavaScript's own reading of the text, through Function)
  const before = (expression) => {
    let ex = String(expression ?? '').replace(/,/g, '').trim()
    if (!ex || ex.length > 200) return 'error: give one arithmetic expression of at most 200 characters'
    ex = ex.replace(/([\d.]+)\s*%\s*(?:of\s*)?/gi, '($1/100)*').replace(/\*\s*$/, '')
    if (!/^[\d\s+\-*/().]+$/.test(ex)) return 'error: only numbers, + - * / and parentheses are allowed'
    try {
      const v = Function(`"use strict"; return (${ex})`)()
      return Number.isFinite(v) ? String(v) : 'error: not a finite number'
    } catch { return 'error: could not evaluate the expression' }
  }
  const LONG = 'error: give one arithmetic expression of at most 200 characters'
  const ONLY = 'error: only numbers, + - * / and parentheses are allowed'
  const NAN = 'error: not a finite number'
  const BAD = 'error: could not evaluate the expression'
  const cases = [
    ['2+3*4', '14'], ['(2+3)*4', '20'], ['2*3+4', '10'], ['10-4-3', '3'], ['100/10/5', '2'], ['2-3+4', '3'],
    ['2**3**2', '512'], ['(2**3)**2', '64'], ['2**-1', '0.5'], ['-2**2', BAD], ['(-2)**2', '4'],
    ['-3*-2', '6'], ['-(2+3)', '-5'], ['- -4', '4'], ['+-+4', '-4'], ['5- -3', '8'], ['5--3', BAD], ['1++2', BAD],
    ['((((1+2))))*3', '9'], ['((2+3)*(4-1))/((1))', '15'], [`${'('.repeat(60)}1${')'.repeat(60)}`, '1'], [`${'('.repeat(70)}1${')'.repeat(70)}`, BAD],
    ['.5+1.', '1.5'], ['4832 * 0.125', '604'], ['12.5% of 4,832', '604'], ['50%', '0.5'], ['1,000,000 / 4', '250000'],
    ['0.1+0.2', '0.30000000000000004'], ['1/3', String(1 / 3)], ['7/2*2', '7'],
    ['1/0', NAN], ['-1/0', NAN], ['0/0', NAN], ['9**999', NAN],
    ['', LONG], ['   ', LONG], [null, LONG], [`${'1+'.repeat(100)}1`, LONG], ['9'.repeat(201), LONG], ['9'.repeat(200), String(Number('9'.repeat(200)))],
    ['abc', ONLY], ['2+x', ONLY], ['alert(1)', ONLY], ['2;3', ONLY], ['2e3', ONLY], ['[1]', ONLY],
    ['2+', BAD], ['()', BAD], ['(1', BAD], ['1)', BAD], ['1.2.3', BAD], ['1..2', BAD], ['.', BAD], ['(1)(2)', BAD], ['2 3', BAD], ['* 2', BAD],
  ]
  let wrong = []
  for (const [ex, want] of cases) { const got = calculate(ex); if (got !== want) wrong.push(`${JSON.stringify(ex)} -> ${got} (want ${want})`) }
  check(wrong.length === 0, `${cases.length} fixed cases: precedence, associativity, unary minus, nested parentheses, division by zero, garbage, long input`, wrong.slice(0, 3).join('; '))
  // The same answers as before on the fixed cases and random expressions, except where the
  // parser is meant to differ: more than 64 nested parentheses or signs are refused (JavaScript
  // took them). Not generated here, also different: JavaScript read 05 as an error in strict
  // mode (the parser reads 5), // and /* as comments and /.../ as a regular expression (the
  // parser refuses them).
  const DIFFERENT = new Set([`${'('.repeat(70)}1${')'.repeat(70)}`])
  wrong = cases.filter(([ex]) => !DIFFERENT.has(ex) && calculate(ex) !== before(ex)).map(([ex]) => `${JSON.stringify(ex)}: ${calculate(ex)} vs ${before(ex)}`)
  let seed = 12345 // mulberry32
  const rnd = (n) => {
    let t = (seed = (seed + 0x6d2b79f5) | 0)
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return (((t ^ (t >>> 14)) >>> 0) % n)
  }
  const num = () => [() => String(1 + rnd(999)), () => `${rnd(100)}.${1 + rnd(99)}`, () => `.${1 + rnd(99)}`, () => `${1 + rnd(50)}.`, () => '0'][rnd(5)]()
  const sp = () => (rnd(3) === 0 ? ' ' : '')
  const expr = (d) => {
    const k = d > 3 ? 0 : rnd(6)
    if (k <= 1) return num()
    if (k === 2) return `(${expr(d + 1)})`
    if (k === 3) return `${['-', '+'][rnd(2)]}${sp()}${expr(d + 1)}`
    return `${expr(d + 1)}${sp()}${['+', '-', '*', '/', '**', '%'][rnd(6)]}${sp()}${expr(d + 1)}`
  }
  const N = 20000
  for (let i = 0; i < N; i++) { const ex = expr(0); if (calculate(ex) !== before(ex)) wrong.push(`${JSON.stringify(ex)}: ${calculate(ex)} vs ${before(ex)}`) }
  check(wrong.length === 0, `the same answer as the old Function-based evaluator on the fixed cases (but the 70-deep one) and ${N} random expressions`, wrong.slice(0, 3).join('; '))
}

// ---- the pages ----
const dir = process.argv[2] || join(homedir(), 'Desktop', 'bitgpu-models')
const LOCAL = [
  [/\/Bonsai-1\.7B-(gguf|ONNX)\/resolve\/[^/]+\/(.+)$/, 'bonsai-1.7b-gguf'],
  [/\/Ternary-Bonsai-2-(2B-gguf|4B-mlx-2bit)\/resolve\/[^/]+\/(.+)$/, 'ternary-bonsai-2-2b-gguf'],
]
for (const f of ['bonsai-1.7b-gguf/Bonsai-1.7B-Q1_0.gguf', 'ternary-bonsai-2-2b-gguf/Ternary-Bonsai-2-2B-PTQ1_0.gguf'])
  if (!existsSync(join(dir, f))) { console.log(`missing ${join(dir, f)}`); process.exit(1) }
if (!existsSync(join(root, 'dist', 'worker-host.js'))) { console.log('build first: npm run build'); process.exit(1) }
const VERSION = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version
const hasMmproj = existsSync(join(dir, 'ternary-bonsai-2-2b-gguf', 'Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf'))

// The policy: the pages' own inline script and style by hash, modules from this origin (?dev, the
// worker file) and esm.sh, fetches to this origin, jsDelivr (manifests) and the Hub (weights,
// tokenizers, vision files; its downloads redirect to hosts under hf.co), workers from this
// origin and the modules they import from esm.sh, pictures from data: and blob: URLs (thumbnails,
// the attachment preview).
const sha = (s) => `'sha256-${createHash('sha256').update(s, 'utf8').digest('base64')}'`
const inline = (html, tag) => [...html.matchAll(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, 'g'))].map((m) => sha(m[1]))
const workerHtml = readFileSync(join(root, 'examples', 'worker.html'), 'utf8')
const CSP = [
  "default-src 'none'",
  `script-src 'self' https://esm.sh ${[...inline(chatHtml, 'script'), ...inline(workerHtml, 'script')].join(' ')}`,
  `style-src ${[...inline(chatHtml, 'style'), ...inline(workerHtml, 'style')].join(' ')}`,
  "img-src 'self' data: blob:",
  "connect-src 'self' https://cdn.jsdelivr.net https://huggingface.co https://*.hf.co",
  // a module worker's imports are fetched as worker scripts, so worker-src names esm.sh too
  "worker-src 'self' https://esm.sh",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
  'report-uri /__csp',
].join('; ')
console.log(`\nContent-Security-Policy on every response:\n  ${CSP.replace(/'sha256-[^']+'/g, "'sha256-...'")}`)

const violations = []
const served = new Map() // path -> requests
const count = (re) => [...served].filter(([p]) => re.test(p)).reduce((s, [, n]) => s + n, 0)
// The downloads the checks count: the pinned Hub URLs of the presets (bitgpu/models). Locally the
// pages' Hub requests are answered by a redirect to /__hub/ on this server, whose request log is
// counted; a deployed page (DEMO_URL) fetches from the Hub itself and never asks this server, so
// there the browser's own requests to those URLs are counted (Playwright request events of the
// context: the pages and their workers). Locally both are counted and must agree.
const LIVE = !!process.env.DEMO_URL
const { preset } = await import(pathToFileURL(join(root, 'dist', 'models.js')).href)
const HUB = { w17: preset('bonsai-1.7b').urls.data, mm2b: preset('ternary-bonsai-2-2b').urls.mmproj }
const LOCAL_PATH = { w17: /^\/__hub\/bonsai-1\.7b-gguf\/Bonsai-1\.7B-Q1_0\.gguf$/, mm2b: /^\/__hub\/ternary-bonsai-2-2b-gguf\/Ternary-Bonsai-2-2B-mmproj-Q8_0\.gguf$/ }
const hubSeen = { w17: 0, mm2b: 0 }
const watchHub = (ctx) => ctx.on('request', (r) => { for (const k of Object.keys(HUB)) if (r.url() === HUB[k]) hubSeen[k]++ })
/** Requests for one of the counted files so far (`key`: 'w17' or 'mm2b'). */
const hits = (key) => (LIVE ? hubSeen[key] : count(LOCAL_PATH[key]))
const server = await serveRepo({
  mounts: { '/__hub/': dir },
  cors: true,
  csp: process.env.DEMO_URL ? null : CSP,
  onRequest: ({ path }) => served.set(path, (served.get(path) ?? 0) + 1),
  routes: {
    '/__csp': (req, res) => {
      let body = ''
      req.on('data', (c) => (body += c))
      req.on('end', () => { violations.push(body.slice(0, 300)); res.writeHead(204).end() })
    },
  },
})
const base = server.base
const ESM = { '': 'index', '/chat': 'chat', '/gguf': 'gguf', '/vision': 'vision', '/cache': 'cache', '/models': 'models', '/worker': 'worker', '/worker/host': 'worker-host' }
const wrongPins = []
/** Answer the pages' CDN and Hub requests from this checkout. */
async function routeCdn(page) {
  if (process.env.DEMO_URL) return // a deployed (https) copy cannot be redirected to this http server, so it downloads for real
  const cors = { 'access-control-allow-origin': '*' }
  await page.route(/^https:\/\/esm\.sh\/bitgpu@/, (route) => {
    const m = /^https:\/\/esm\.sh\/bitgpu@([^/?]+)(\/[^?]*)?$/.exec(route.request().url())
    const file = m && ESM[m[2] ?? '']
    if (!file || m[1] !== VERSION) { wrongPins.push(route.request().url()); return route.abort() }
    return route.fulfill({ status: 200, headers: { ...cors, 'content-type': 'text/javascript' }, body: `export * from '${base}/dist/${file}.js'\n` })
  })
  await page.route(/^https:\/\/cdn\.jsdelivr\.net\/gh\/stfurkan\/bitgpu@/, (route) => {
    const m = /^https:\/\/cdn\.jsdelivr\.net\/gh\/stfurkan\/bitgpu@v([^/]+)\/models\/([^?]+)$/.exec(route.request().url())
    const file = m && join(root, 'models', m[2])
    if (!m || m[1] !== VERSION || m[2].includes('..') || !existsSync(file)) { wrongPins.push(route.request().url()); return route.abort() }
    return route.fulfill({ status: 200, headers: { ...cors, 'content-type': file.endsWith('.json') ? 'application/json' : 'application/octet-stream' }, body: readFileSync(file) })
  })
  await page.route('https://huggingface.co/**', (route) => {
    const u = route.request().url()
    for (const [re, sub] of LOCAL) { const m = re.exec(u); if (m && existsSync(join(dir, sub, m[2]))) return route.fulfill({ status: 302, headers: { location: `${base}/__hub/${sub}/${m[2]}`, ...cors } }) }
    return route.abort()
  })
}
/** Every device the page asks for (to lose one on purpose). */
const recordDevices = () => {
  if (!self.GPUAdapter) return
  const devices = (self.__devices = [])
  const real = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = async function (...a) { const d = await real.apply(this, a); devices.push(d); return d }
}

const browser = await launchChrome()
try {
  // one context for every page: the pages share the origin's storage (the model cache, sessions)
  const ctx = await browser.newContext()
  watchHub(ctx)
  const page = await ctx.newPage()
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (m) => { if (/Content.Security.Policy/i.test(m.text())) violations.push(m.text().slice(0, 300)) })
  await page.addInitScript(recordDevices)
  const visionRequests = [] // the vision bundle and the vision file: nothing asks for them until a picture is sent
  page.on('request', (r) => { if (/mmproj|\/vision(\.js)?(\?|$)/.test(r.url())) visionRequests.push(r.url()) })
  await routeCdn(page)
  // DEMO_URL=<url> checks a deployed copy (the published package, weights from the Hub: about
  // 700 MB of downloads) instead of this checkout
  await page.goto(process.env.DEMO_URL || `${base}/examples/chat.html`, { waitUntil: 'load' })
  const state = () => page.evaluate(() => ({
    status: document.getElementById('status').textContent,
    load: document.getElementById('load').textContent, loadOff: document.getElementById('load').disabled,
    modelOff: document.getElementById('model').disabled, promptOff: document.getElementById('prompt').disabled,
    send: document.getElementById('send').textContent, thinkOff: document.getElementById('thinkMode').disabled,
    attachHidden: document.getElementById('attach').hidden, pics: document.querySelectorAll('#log .msg.user img.pic').length,
    metas: [...document.querySelectorAll('#log .msg .meta')].map((m) => m.textContent),
    bubbles: [...document.querySelectorAll('#log .msg')].map((b) => [b.className.replace('msg ', ''), b.textContent.slice(0, 160)]),
    options: [...document.getElementById('model').options].map((o) => o.textContent),
    values: [...document.getElementById('model').options].map((o) => o.value),
  }))
  const waitReady = async () => {
    // done when the chat is usable, or when the page reports a failure (which the next check prints)
    await page.waitForFunction(() => { const t = document.getElementById('status').textContent; return /load failed|not available|took the GPU|does not fit/.test(t) || (/ready|session restored/.test(t) && !document.getElementById('prompt').disabled) }, null, { timeout: 300000 })
  }
  const ask = async (q) => {
    await page.fill('#prompt', q)
    await page.click('#send')
    await page.waitForFunction(() => document.getElementById('send').textContent === 'Stop', null, { timeout: 10000 }).catch(() => {})
    await page.waitForFunction(() => document.getElementById('send').textContent === 'Send', null, { timeout: 300000 })
    return state()
  }
  const noError = (s) => !s.bubbles.some(([, t]) => t.startsWith('error:'))

  console.log('\nchat.html: the page')
  await page.waitForFunction(() => document.getElementById('model').options.length > 0 && !/loading bitgpu/.test(document.getElementById('status').textContent), null, { timeout: 60000 })
  let s = await state()
  check(/^idle/.test(s.status), 'bitgpu, bitgpu/models and bitgpu/cache load; WebGPU is found', s.status.slice(0, 90))
  {
    // every preset in its default packing, in the presets' order and with the labels 0.30.1 gave
    // them, and after each ternary model published as PQ2_0 too (2B, 4B, 9B) a second entry for it
    const alt = s.values.map((v, i) => [v, i]).filter(([v]) => v.endsWith(':PQ2_0'))
    const plain = s.values.filter((v) => !v.includes(':'))
    const plainOpts = s.options.filter((_, i) => !s.values[i].includes(':'))
    check(plain.length === 9 && plainOpts.filter((o) => /· 24 GB\+/.test(o)).length === 2 && plainOpts.some((o) => /^Ternary Bonsai 2 27B · ~5\.9 GB · 24 GB\+/.test(o)) && plainOpts.some((o) => /^Bonsai 27B · hybrid · ~3\.8 GB · 16 GB\+/.test(o)) && plainOpts.every((o) => !/PQ2_0/.test(o)),
      'the model list comes from the presets (the 27B ternary models say 24 GB+)', plainOpts.join(' | ').slice(0, 220))
    const sizes = { '2b': '~520 MB', '4b': '~1.1 GB', '9b': '~2.4 GB' }
    check(s.values.length === 12 && alt.length === 3 && alt.every(([v, i], k) => {
      const id = ['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'][k]
      const n = id.split('-').at(-1)
      return v === `${id}:PQ2_0` && s.values[i - 1] === id && s.options[i].startsWith(`Ternary Bonsai 2 ${n.toUpperCase()} · PQ2_0, faster load · ${sizes[n]} · `) && !/PQ2_0/.test(s.options[i - 1])
    }), 'the ternary 2B, 4B and 9B are offered in PQ2_0 too, each right after its default entry, labelled apart', alt.map(([, i]) => s.options[i]).join(' | ').slice(0, 240))
  }

  console.log('1.7B (1-bit, JSON tool protocol)')
  await page.selectOption('#model', 'bonsai-1.7b')
  await page.click('#load')
  await waitReady()
  s = await state()
  check(/ready/.test(s.status) && /int8 decode/.test(s.status), 'loads, status shows the decode mode', s.status.slice(0, 110))
  check(s.load === 'Loaded' && s.loadOff && !s.modelOff, 'Load reads "Loaded"; the model list stays usable')
  check(s.attachHidden, 'a model without a vision file offers no picture button')
  await page.check('#toolMode')
  s = await ask('What is 12.5% of 4,832? Use the calculator.')
  const call = s.bubbles.find(([c]) => c.includes('toolcall'))
  check(noError(s) && !!call && !/could not evaluate|only numbers/.test(call[1]), 'tool call round trip (the calculator runs under the policy)', JSON.stringify(call ?? s.bubbles.at(-1)).slice(0, 150))
  await page.uncheck('#toolMode')
  // a device loss while idle: createRecoverableChat loads the model again and the chat goes on
  const devicesBefore = await page.evaluate(() => self.__devices.length)
  await page.evaluate(() => self.__devices.at(-1).destroy())
  await page.waitForFunction(() => /GPU reset|took the GPU/.test(document.getElementById('status').textContent), null, { timeout: 120000 })
  s = await state()
  check(/GPU reset/.test(s.status) && !s.promptOff, 'a lost device is replaced: the page says so and stays usable', s.status.slice(0, 110))
  s = await ask('Reply with the single word: hello')
  check(noError(s) && s.bubbles.at(-1)[1].length > 0 && (await page.evaluate(() => self.__devices.length)) === devicesBefore + 1, 'the next turn runs on the new device (the conversation read again)', JSON.stringify(s.bubbles.at(-1)).slice(0, 120))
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
  await page.selectOption('#model', 'ternary-bonsai-2-2b')
  s = await state()
  check(s.load === 'Switch model' && !s.loadOff, 'picking another model offers "Switch model"')
  await page.click('#load')
  await waitReady()
  s = await state()
  check(/ready/.test(s.status) && /Ternary Bonsai 2 2B/.test(s.status) && /int8 decode/.test(s.status), 'the second model loads', s.status.slice(0, 110))
  check(s.bubbles.length === 0 && !s.thinkOff, 'its conversation starts empty; Thinking is available')
  await page.check('#toolMode')
  s = await ask('What is 12.5% of 4,832? Use the calculator.')
  check(noError(s), 'tools on an XML-protocol model: no error', JSON.stringify(s.bubbles.at(-1)).slice(0, 160))
  check(s.bubbles.some(([c]) => c.includes('toolcall')), 'tools on an XML-protocol model: the calculator was called', JSON.stringify(s.bubbles.filter(([c]) => c.includes('toolcall'))[0] ?? null).slice(0, 150))
  s = await ask('search internet get me hacker news latest')
  check(noError(s), 'a request no tool covers: answered without an error', JSON.stringify(s.bubbles.at(-1)).slice(0, 160))
  await page.uncheck('#toolMode')

  if (hasMmproj) {
    console.log('pictures (Ternary Bonsai 2 2B)')
    const pick = async () => { await page.waitForFunction(() => document.getElementById('model').options.length > 0, null, { timeout: 60000 }); await page.selectOption('#model', 'ternary-bonsai-2-2b'); await page.click('#load'); await waitReady() }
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

  if (!LIVE && existsSync(join(dir, 'ternary-bonsai-2-2b-gguf', 'Ternary-Bonsai-2-2B-PQ2_0.gguf'))) {
    console.log('Ternary Bonsai 2 2B as PQ2_0 (the second entry)')
    const pq = () => count(/^\/__hub\/ternary-bonsai-2-2b-gguf\/Ternary-Bonsai-2-2B-PQ2_0\.gguf$/)
    const ptq = () => count(/^\/__hub\/ternary-bonsai-2-2b-gguf\/Ternary-Bonsai-2-2B-PTQ1_0\.gguf$/)
    const pq0 = pq(), ptq0 = ptq()
    await page.selectOption('#model', 'ternary-bonsai-2-2b:PQ2_0')
    s = await state()
    check(s.load === 'Switch model' && !s.loadOff, 'the PQ2_0 entry is another model to the page: "Switch model"')
    await page.click('#load')
    await waitReady()
    s = await state()
    check(/ready/.test(s.status) && /Ternary Bonsai 2 2B/.test(s.status) && /int8 decode/.test(s.status) && !s.thinkOff, 'it loads, with Thinking available', s.status.slice(0, 110))
    check(pq() === pq0 + 1 && ptq() === ptq0, 'it downloads the PQ2_0 weights file (and not the PTQ1_0 one)', `PQ2_0 ${pq() - pq0}, PTQ1_0 ${ptq() - ptq0}`)
    check(s.bubbles.length === 0, 'its conversation is its own (it starts empty)', `${s.bubbles.length} bubbles`)
    s = await ask('Reply with the single word: hello')
    check(noError(s) && s.bubbles.length === 2 && s.bubbles[1][1].length > 0, 'a turn works', JSON.stringify(s.bubbles.at(-1)).slice(0, 120))
  } else console.log('  [skip] the PQ2_0 entry: ' + (LIVE ? 'DEMO_URL (a 517 MB download)' : 'no Ternary-Bonsai-2-2B-PQ2_0.gguf in the models directory'))

  console.log('remove the downloads, switch back')
  s = await state()
  check(s.options.some((o) => / · downloaded$/.test(o)), 'loaded models are marked as downloaded')
  await page.click('#wipe')
  await page.waitForFunction(() => /downloaded models removed/.test(document.getElementById('status').textContent), null, { timeout: 30000 })
  s = await state()
  check(!s.options.some((o) => / · downloaded$/.test(o)), 'after removing them no model is marked as downloaded')
  check(!s.modelOff && !s.promptOff, 'the model list and the loaded chat stay usable')
  const weights17 = () => hits('w17')
  const before17 = weights17()
  await page.selectOption('#model', 'bonsai-1.7b')
  await page.click('#load')
  await waitReady()
  s = await state()
  check(/session restored/.test(s.status) && s.bubbles.length === 2, 'switching back restores that model\'s saved conversation', `${s.bubbles.length} bubbles; ${s.status.slice(0, 60)}`)
  check(weights17() === before17 + 1, 'after the removal its weights were downloaded again (once)', `${weights17() - before17} request(s)`)
  s = await ask('And now reply with the single word: goodbye')
  check(noError(s) && s.bubbles.length === 4, 'and the restored conversation continues')
  check(errors.length === 0, 'no uncaught page errors', errors.slice(0, 3).join(' | '))
  await page.close()

  if (!process.env.DEMO_URL) {
    console.log('\nchat.html?dev (imports ../dist, manifests from ../models)')
    const dev = await ctx.newPage()
    const devErrors = []
    dev.on('pageerror', (e) => devErrors.push(e.message))
    await routeCdn(dev)
    const esm = []
    dev.on('request', (r) => { if (/esm\.sh|jsdelivr/.test(r.url())) esm.push(r.url()) })
    await dev.goto(`${base}/examples/chat.html?dev`, { waitUntil: 'load' })
    await dev.waitForFunction(() => document.getElementById('model').options.length > 0, null, { timeout: 60000 })
    const at = count(/^\/__hub\/bonsai-1\.7b-gguf\/Bonsai-1\.7B-Q1_0\.gguf$/)
    await dev.selectOption('#model', 'bonsai-1.7b')
    await dev.click('#load')
    await dev.waitForFunction(() => /load failed|ready|session restored|not available/.test(document.getElementById('status').textContent) && !/loading/.test(document.getElementById('status').textContent), null, { timeout: 300000 })
    const st = await dev.evaluate(() => document.getElementById('status').textContent)
    check(/ready|session restored/.test(st) && esm.length === 0 && count(/^\/__hub\/bonsai-1\.7b-gguf\/Bonsai-1\.7B-Q1_0\.gguf$/) === at && count(/^\/models\/bonsai-1\.7b-gguf\/manifest\.json$/) > 0,
      'loads from the checkout, its weights from the cache the page above filled, no CDN request', `${st.slice(0, 70)}; ${esm.length} CDN requests`)
    check(devErrors.length === 0, 'no uncaught page errors', devErrors.slice(0, 3).join(' | '))
    await dev.close()
  }

  console.log('\nworker.html (bitgpu/worker, the worker file examples/worker.js)')
  const wp = await ctx.newPage()
  const wErrors = []
  wp.on('pageerror', (e) => wErrors.push(e.message))
  wp.on('console', (m) => { if (/Content.Security.Policy/i.test(m.text())) violations.push(m.text().slice(0, 300)) })
  await routeCdn(wp)
  await wp.goto(process.env.DEMO_URL ? new URL('worker.html', process.env.DEMO_URL).href : `${base}/examples/worker.html`, { waitUntil: 'load' })
  const wsay = () => wp.evaluate(() => document.getElementById('status').textContent)
  const wdone = () => wp.waitForFunction(() => /^(done|error|the browser took)/.test(document.getElementById('status').textContent), null, { timeout: 300000 })
  await wp.waitForFunction(() => !/starting/.test(document.getElementById('status').textContent), null, { timeout: 60000 })
  let w = await wsay()
  check(/^worker idle - WebGPU in the worker/.test(w), 'the worker starts; checkWebGPU runs in it', w.slice(0, 90))
  const at17 = hits('w17')
  await wp.selectOption('#model', 'bonsai-1.7b')
  await wp.click('#load')
  await wp.waitForFunction(() => /model ready|load failed/.test(document.getElementById('status').textContent), null, { timeout: 300000 })
  w = await wsay()
  check(/model ready: Bonsai 1\.7B \(int8 decode, kv q8\)/.test(w), 'loads the 1.7B in the worker', w.slice(0, 90))
  check(hits('w17') === at17, 'its weights come from the cache chat.html filled (same origin, same namespace): no request', `${hits('w17') - at17} request(s)`)
  await wp.evaluate(() => { self.__frames = 0; const f = () => { self.__frames++; requestAnimationFrame(f) }; requestAnimationFrame(f) })
  const t0 = Date.now()
  await wp.click('#send')
  await wdone()
  const fps = (await wp.evaluate(() => self.__frames)) / ((Date.now() - t0) / 1000)
  w = await wsay()
  const out = await wp.evaluate(() => document.getElementById('out').textContent)
  check(/^done \(.* tok\/s, (stop|length)\)/.test(w) && out.length > 20, 'a streamed reply', `${w}; ${JSON.stringify(out.slice(0, 80))}`)
  check(fps >= 20, 'the main thread keeps drawing frames while the worker generates', `${fps.toFixed(0)} frames/s`)
  await wp.fill('#prompt', 'Write a long, detailed story about a lighthouse keeper.')
  await wp.click('#send')
  await wp.waitForFunction(() => document.getElementById('out').textContent.length > 20, null, { timeout: 120000 })
  await wp.click('#stop')
  await wdone()
  w = await wsay()
  check(/^done \(.*abort\)/.test(w), 'Stop ends the reply in the worker', w)
  await wp.fill('#prompt', 'Reply with the single word: hello')
  await wp.click('#send')
  await wdone()
  w = await wsay()
  check(/^done/.test(w) && (await wp.evaluate(() => document.getElementById('out').textContent)).length > 0, 'the next turn works', w)
  if (hasMmproj) {
    await wp.selectOption('#model', 'ternary-bonsai-2-2b')
    await wp.click('#load')
    await wp.waitForFunction(() => /model ready|load failed/.test(document.getElementById('status').textContent), null, { timeout: 300000 })
    w = await wsay()
    check(/model ready: Ternary Bonsai 2 2B/.test(w) && (await wp.evaluate(() => !document.getElementById('pic').hidden)), 'switches to the 2B in the worker; the picture input is offered', w.slice(0, 80))
    const mm = () => hits('mm2b')
    const mm0 = mm()
    await wp.setInputFiles('#file', join(root, 'test-fixtures', 'vision', 'shapes-640x480.png'))
    await wp.fill('#prompt', 'Which shapes are in this picture, and what colours are they?')
    check(mm() === mm0, 'choosing a picture downloads nothing yet')
    await wp.click('#send')
    await wdone()
    w = await wsay()
    const reply = await wp.evaluate(() => document.getElementById('out').textContent)
    check(/^done/.test(w) && /rectangle|square|circle|red|blue/i.test(reply), 'a reply about the picture', `${w}; ${JSON.stringify(reply.slice(0, 100))}`)
    check(mm() === mm0 + 1, 'the vision file was fetched once, when the picture was sent (loadVision)', `${mm() - mm0} request(s)`)
  }
  check(wErrors.length === 0, 'no uncaught page errors', wErrors.slice(0, 3).join(' | '))
  await wp.close()

  if (!LIVE)
    check(hubSeen.w17 === count(LOCAL_PATH.w17) && hubSeen.mm2b === count(LOCAL_PATH.mm2b) && hubSeen.w17 > 0, 'the browser\'s own requests to the pinned Hub URLs agree with this server\'s log (what DEMO_URL runs count)', `weights ${hubSeen.w17}/${count(LOCAL_PATH.w17)}, vision file ${hubSeen.mm2b}/${count(LOCAL_PATH.mm2b)}`)

  console.log('\nthe policy')
  check(wrongPins.length === 0, `every esm.sh and jsDelivr URL the pages asked for names ${VERSION}`, wrongPins.slice(0, 2).join(' '))
  if (!process.env.DEMO_URL) {
    check(violations.length === 0, 'no Content-Security-Policy violation in either page or the worker', violations.slice(0, 2).join(' | '))
    // that it is enforced: Function() from the page's own event loop (code run by the test
    // directly is exempt from the policy's eval rule) is refused and reported
    const pp = await ctx.newPage()
    await routeCdn(pp)
    await pp.goto(`${base}/examples/chat.html`, { waitUntil: 'load' })
    await pp.waitForFunction(() => document.getElementById('model').options.length > 0, null, { timeout: 60000 })
    const refused = await pp.evaluate(() => new Promise((r) => setTimeout(() => { try { Function('return 1')(); r(false) } catch (e) { r(e?.name === 'EvalError') } })))
    await pp.waitForTimeout(1000)
    check(refused && violations.length > 0, 'the policy is enforced: Function() in the page is refused and reported', `${violations.length} report(s)`)
    await pp.close()
  }
} finally {
  await browser.close()
  server.close()
}
console.log(fails === 0 ? '\nDEMO PASS' : `\n${fails} DEMO CHECK(S) FAILED`)
process.exit(fails === 0 ? 0 : 1)
