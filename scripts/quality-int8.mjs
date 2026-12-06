// Quality gate for the integer decode path (int8 activations as bit planes, AND + popcount
// matmuls) against the float decode kernels, on a real model. A dev tool, not a CI gate: it needs
// a staged model with its tokenizer (node scripts/stage-model.mjs <tag>) and evaluation text.
//
//   node scripts/quality-int8.mjs <tag> [tokens=20480] [options as JSON]
//     options  mb      magnitude bit planes of the activation (default: the engine's, 7 for
//                      the ternary models and 8 for the 1-bit ones)
//              sim     true: a 1-bit model (no integer kernels): the int8 rounding emulated in
//                      float on every decode matmul input (parts 1 and 2 only)
//              window  teacher-forced window length in tokens (default 512)
//              tasks   false skips the task checks
//   QUALITY_TEXT=<file>  evaluation text (default ~/Desktop/bitgpu-models/eval/wikitext2-test-head.txt,
//                        the head of the WikiText-2 raw test split)
//
// What it measures, all on ONE engine that holds both kernel sets (so the weights are the same
// buffers) with the integer path switched per step:
//
//   1. Per matmul: the signal-to-noise ratio of the integer result against the float kernel on
//      the same unquantized input, for every projection of every layer.            gate: >= 38 dB
//   2. Teacher-forced over the text, window by window from an empty cache: the float pass keeps
//      its logits, the integer pass is compared position by position.
//        mean KL(float || integer)                                                  gate: <= 0.002
//        same top-1 token                                                           gate: >= 98.5 %
//        |ln(perplexity integer / perplexity float)|                                gate: <= 0.005
//   3. Tasks, greedy, float against integer: multiple-choice answers that flip      gate: <= 1.5 %
//      (and accuracy on both), forced tool calls and JSON-schema replies that stay valid, and a
//      fact recalled from a long prompt.
//
// The gates are the ones a q8_0-class activation quantization is held to; the run prints every
// number so a failure says by how much.
import { chromium } from 'playwright-core'
import { createServer } from 'node:http'
import { createReadStream, existsSync, readFileSync, statSync, realpathSync } from 'node:fs'
import { dirname, extname, join, normalize, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'
const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const [tag, tokArg = '20480', optArg = '{}'] = process.argv.slice(2)
if (!tag) { console.log('usage: node scripts/quality-int8.mjs <tag> [tokens] [options JSON]'); process.exit(1) }
const O = { window: 512, tasks: true, ...JSON.parse(optArg) }
const textFile = process.env.QUALITY_TEXT || join(homedir(), 'Desktop', 'bitgpu-models', 'eval', 'wikitext2-test-head.txt')
if (!existsSync(textFile)) { console.log(`no evaluation text at ${textFile} (set QUALITY_TEXT)`); process.exit(1) }
const text = readFileSync(textFile, 'utf8')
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
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal'] })
let failed = 0
try {
  const page = await browser.newPage()
  page.on('pageerror', (e) => console.log('[pageerror]', e.message))
  page.on('console', (m) => console.log(m.text()))
  await page.goto(`${base}/examples/worker.html`, { waitUntil: 'load' })
  failed = await page.evaluate(async ({ tag, nTok, O, text }) => {
    const log = (...a) => console.log(...a)
    let fails = 0
    const gate = (name, ok, detail) => { log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}: ${detail}`); if (!ok) fails++ }
    if (O.mb) globalThis.__POP = { mb: O.mb }
    const { createEngine } = await import('../dist/index.js')
    const { createChat } = await import('../dist/chat.js')
    const url = new URL(`./model-${tag}`, location.href).href
    const engine = await createEngine({ modelUrl: url, ...(O.sim ? {} : { activation: 'int8' }) })
    const chat = await createChat(engine, { modelUrl: url })
    const V = (await (await fetch(`${url}/manifest.json`)).json()).arch.vocab
    const act = engine.capabilities.activation
    if (!O.sim && act !== 'int8') throw new Error(`integer decode is not active on this model (activation ${act}); pass {"sim":true} to measure its rounding in float`)
    const INT = O.sim ? { sim: true } : {}        // the path under test
    const FLT = O.sim ? {} : { pop: false }       // the float reference
    log(`${tag}: ${O.sim ? 'int8 activation rounding emulated in float (7 magnitude planes + sign per 32 values)' : `integer decode, ${O.mb ?? 'default'} magnitude planes + sign`}, vocab ${V}`)
    const ids = chat.tokenizer.encode(text).slice(0, nTok)
    const L = O.window

    // ---- 1. per-matmul signal-to-noise ----
    if (ids.length) {
      const worst = new Map()
      const n = Math.min(48, ids.length)
      for (let i = 0; i < n; i++) {
        const { snr } = await engine.debugStep(ids[i], i, { ...INT, snr: i % 6 === 5 })
        for (const [name, db] of snr) worst.set(name, Math.min(worst.get(name) ?? Infinity, db))
      }
      const all = [...worst.values()]
      log(`\nper-matmul SNR, integer vs float kernel on the same input (worst over layers and ${Math.floor(n / 6)} positions):`)
      for (const [name, db] of [...worst].sort()) log(`    ${name.padEnd(24)} ${db.toFixed(1)} dB`)
      gate('every matmul >= 38 dB', Math.min(...all) >= 38, `worst ${Math.min(...all).toFixed(1)} dB over ${all.length} projection kinds`)
    }

    // ---- 2. teacher-forced: float logits kept per window, integer pass compared ----
    if (ids.length >= L) {
      const ref = new Float32Array(L * V)
      let n = 0, kl = 0, klMax = 0, same = 0, nllF = 0, nllQ = 0
      const lse = (x) => { let m = -Infinity; for (let i = 0; i < V; i++) if (x[i] > m) m = x[i]; let s = 0; for (let i = 0; i < V; i++) s += Math.exp(x[i] - m); return [m + Math.log(s), m] }
      const t0 = performance.now()
      for (let w = 0; (w + 1) * L <= ids.length; w++) {
        const win = ids.slice(w * L, (w + 1) * L)
        for (let i = 0; i < L; i++) ref.set((await engine.debugStep(win[i], i, FLT)).logits, i * V)
        for (let i = 0; i < L - 1; i++) {
          const q = (await engine.debugStep(win[i], i, INT)).logits
          const f = ref.subarray(i * V, (i + 1) * V)
          const [zf] = lse(f), [zq] = lse(q)
          let d = 0, af = 0, aq = 0
          for (let v = 0; v < V; v++) {
            const lf = f[v] - zf
            const p = Math.exp(lf)
            if (p > 1e-12) d += p * (lf - (q[v] - zq))
            if (f[v] > f[af]) af = v
            if (q[v] > q[aq]) aq = v
          }
          kl += d; klMax = Math.max(klMax, d); same += af === aq ? 1 : 0
          nllF -= f[win[i + 1]] - zf; nllQ -= q[win[i + 1]] - zq
          n++
        }
        if (w % 4 === 3 || (w + 2) * L > ids.length) log(`    ${n} positions: KL ${(kl / n).toExponential(2)}, same top-1 ${(100 * same / n).toFixed(2)} %, ln PPL ratio ${((nllQ - nllF) / n).toExponential(2)}, PPL float ${Math.exp(nllF / n).toFixed(3)} (${((performance.now() - t0) / 60000).toFixed(1)} min)`)
      }
      log(`\nteacher-forced, ${n} positions in windows of ${L}:`)
      gate('mean KL(float || integer) <= 0.002', kl / n <= 0.002, `${(kl / n).toExponential(3)} (largest single position ${klMax.toExponential(2)})`)
      gate('same top-1 >= 98.5 %', same / n >= 0.985, `${(100 * same / n).toFixed(2)} %`)
      gate('|ln PPL ratio| <= 0.005', Math.abs((nllQ - nllF) / n) <= 0.005, `${((nllQ - nllF) / n).toExponential(3)} (PPL float ${Math.exp(nllF / n).toFixed(4)}, integer ${Math.exp(nllQ / n).toFixed(4)})`)
    }

    // ---- 3. tasks: greedy, float vs integer ----
    if (O.tasks && !O.sim) {
      const both = async (fn) => { engine.debugPop(false); const f = await fn(); engine.debugPop(true); const q = await fn(); return [f, q] }
      // multiple choice: generated arithmetic / ordering / parity questions with one right answer
      let seed = 12345
      const rnd = (n) => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n }
      const qs = []
      // half arithmetic (a small model answers these near chance without reasoning, so the picks
      // sit on thin margins: the sensitive half), half category questions it gets right
      const cats = { color: ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown'], animal: ['dog', 'horse', 'tiger', 'rabbit', 'eagle', 'whale', 'spider', 'monkey'], fruit: ['apple', 'banana', 'mango', 'cherry', 'lemon', 'peach', 'grape', 'pear'],
        country: ['France', 'Japan', 'Brazil', 'Egypt', 'Canada', 'India', 'Norway', 'Mexico'], 'musical instrument': ['piano', 'violin', 'guitar', 'trumpet', 'flute', 'drum', 'cello', 'harp'], 'day of the week': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', 'Monday'],
        'piece of furniture': ['chair', 'table', 'sofa', 'desk', 'bed', 'shelf', 'stool', 'cabinet'], 'body part': ['elbow', 'knee', 'shoulder', 'ankle', 'wrist', 'thumb', 'chin', 'heel'] }
      const names = Object.keys(cats)
      for (let i = 0; i < 100; i++) {
        const cat = names[i % names.length]
        const right = cats[cat][rnd(8)]
        const wrong = []
        while (wrong.length < 3) { const o = names[rnd(names.length)]; const w = cats[o][rnd(8)]; if (o !== cat && !wrong.includes(w)) wrong.push(w) }
        const slot = rnd(4)
        const opts = [...wrong]
        opts.splice(slot, 0, right)
        qs.push({ q: `Which of these is a ${cat}?\nA) ${opts[0]}\nB) ${opts[1]}\nC) ${opts[2]}\nD) ${opts[3]}\nReply in the form "The answer is X." with X the letter.`, right: 'ABCD'[slot], easy: true })
      }
      for (let i = 0; i < 100; i++) {
        const a = 3 + rnd(90), b = 2 + rnd(60), kind = i % 4
        let stem, right, wrong
        if (kind === 0) { stem = `What is ${a} + ${b}?`; right = a + b; wrong = [a + b + 1, a + b - 2, a + b + 10] }
        else if (kind === 1) { stem = `What is ${a} - ${b}?`; right = a - b; wrong = [a - b + 2, a - b - 1, b - a - 3] }
        else if (kind === 2) { const m = 2 + rnd(8), k = 2 + rnd(11); stem = `What is ${m} times ${k}?`; right = m * k; wrong = [m * k + m, m * k - k, m * k + 1] }
        else { const xs = [a, b + 100, a + b, 7 + rnd(50)]; stem = `Which of these numbers is the largest: ${xs.join(', ')}?`; right = Math.max(...xs); wrong = xs.filter((x) => x !== right).slice(0, 3); while (wrong.length < 3) wrong.push(right - 1 - wrong.length) }
        const slot = rnd(4)
        const opts = [...wrong]
        opts.splice(slot, 0, right)
        qs.push({ q: `${stem}\nA) ${opts[0]}\nB) ${opts[1]}\nC) ${opts[2]}\nD) ${opts[3]}\nReply in the form "The answer is X." with X the letter.`, right: 'ABCD'[slot] })
      }
      const letter = (t) => /answer is\s*\(?([ABCD])/i.exec(t)?.[1]?.toUpperCase() ?? /\b([ABCD])\b/.exec(t)?.[1] ?? '?'
      let flips = 0, okF = 0, okQ = 0, easyF = 0, easyQ = 0
      for (const { q, right, easy } of qs) {
        const [f, g] = await both(async () => letter((await chat.send([{ role: 'user', content: q }], { maxTokens: 12, temperature: 0 })).text))
        if (f !== g) flips++
        if (O.debug && qs.indexOf(qs.find((x) => x.q === q)) < 6) { engine.debugPop(false); log('MC>', JSON.stringify((await chat.send([{ role: 'user', content: q }], { maxTokens: 12, temperature: 0 })).text), 'parsed', f, 'right', right); engine.debugPop(true) }
        if (f === right) okF++
        if (g === right) okQ++
        if (easy && f === right) easyF++
        if (easy && g === right) easyQ++
      }
      log(`\ntasks (greedy, float vs integer):`)
      gate('multiple-choice answers that flip <= 1.5 %', flips / qs.length <= 0.015, `${flips}/${qs.length} (accuracy float ${(100 * okF / qs.length).toFixed(1)} %, integer ${(100 * okQ / qs.length).toFixed(1)} %; on the 100 category questions float ${easyF} %, integer ${easyQ} %)`)

      // forced tool calls: valid, schema-conforming arguments in both; same call
      const tools = [{ type: 'function', function: { name: 'get_weather', description: 'Current weather for a city', parameters: { type: 'object', properties: { city: { type: 'string' }, unit: { type: 'string', enum: ['celsius', 'fahrenheit'] } }, required: ['city', 'unit'] } } },
        { type: 'function', function: { name: 'add_event', description: 'Add a calendar event', parameters: { type: 'object', properties: { title: { type: 'string' }, day: { type: 'string' }, hour: { type: 'integer' } }, required: ['title', 'day', 'hour'] } } }]
      const asks = []
      for (const c of ['Tokyo', 'Paris', 'Cairo', 'Lima', 'Oslo', 'Nairobi', 'Toronto', 'Sydney', 'Madrid', 'Seoul']) asks.push([`What is the weather in ${c} in ${asks.length % 2 ? 'fahrenheit' : 'celsius'}?`, 'get_weather'])
      for (const [t, d, h] of [['dentist', 'Monday', 9], ['team lunch', 'Friday', 12], ['gym', 'Sunday', 7], ['call mom', 'Tuesday', 18], ['flight', 'Saturday', 6], ['standup', 'Wednesday', 10], ['piano lesson', 'Thursday', 16], ['book club', 'Monday', 19], ['haircut', 'Friday', 15], ['review', 'Tuesday', 11]]) asks.push([`Put "${t}" on my calendar for ${d} at ${h}:00.`, 'add_event'])
      let validF = 0, validQ = 0, sameCall = 0
      for (const [ask, name] of asks) {
        const run = async () => { try { const r = await chat.send([{ role: 'user', content: ask }], { tools, toolChoice: { name }, maxTokens: 80, temperature: 0 }); return r.toolCalls?.[0] ? JSON.stringify(r.toolCalls[0]) : null } catch { return null } }
        const [f, g] = await both(run)
        if (f) validF++
        if (g) validQ++
        if (f && f === g) sameCall++
      }
      gate('forced tool calls valid (integer no worse than float)', validQ >= validF, `float ${validF}/${asks.length}, integer ${validQ}/${asks.length}, identical call ${sameCall}/${asks.length}`)

      // JSON schema replies
      const schema = { type: 'object', properties: { name: { type: 'string' }, population: { type: 'integer' }, continent: { type: 'string' } }, required: ['name', 'population', 'continent'], additionalProperties: false }
      let jF = 0, jQ = 0, jSame = 0
      const places = ['France', 'Japan', 'Brazil', 'Kenya', 'Canada', 'India', 'Norway', 'Chile', 'Egypt', 'Vietnam']
      for (const c of places) {
        const run = async () => { let txt = ''; try { const r = await chat.send([{ role: 'user', content: `Give the country ${c} as JSON with its name, population and continent.` }], { format: { json: { schema } }, maxTokens: 300, temperature: 0 }); txt = r.text; const v = JSON.parse(r.text); const ok = typeof v.name === 'string' && Number.isInteger(v.population) && typeof v.continent === 'string'; if (!ok && O.debug) log('JSON bad>', txt); return ok ? r.text : null } catch (e) { if (O.debug) log('JSON throw>', String(e).slice(0, 80), '|', txt); return null } }
        const [f, g] = await both(run)
        if (f) jF++
        if (g) jQ++
        if (f && f === g) jSame++
      }
      gate('JSON-schema replies valid (integer no worse than float)', jQ >= jF, `float ${jF}/${places.length}, integer ${jQ}/${places.length}, identical text ${jSame}/${places.length}`)

      // a fact recalled from a long prompt
      const filler = text.slice(4000, 4000 + 5200)
      let nF = 0, nQ = 0
      const codes = ['7391', '2846', '5017', '9624', '1358']
      for (const code of codes) {
        const doc = `${filler.slice(0, 2600)}\nNote for later: the storage room code is ${code}.\n${filler.slice(2600)}`
        const [f, g] = await both(async () => (await chat.send([{ role: 'user', content: `${doc}\n\nWhat is the storage room code mentioned in the text above? Reply with the number only.` }], { maxTokens: 16, temperature: 0 })).text.includes(code))
        if (f) nF++
        if (g) nQ++
      }
      gate('fact recalled from a long prompt', nQ >= nF, `float ${nF}/${codes.length}, integer ${nQ}/${codes.length}`)
    }
    engine.dispose()
    return fails
  }, { tag, nTok: Number(tokArg), O, text: text.slice(0, Number(tokArg) * 8 + 20000) })
} finally { await browser.close(); server.close() }
console.log(failed === 0 ? '\nINTEGER DECODE: ALL QUALITY GATES PASS' : `\nINTEGER DECODE: ${failed} GATE(S) FAILED`)
process.exit(failed === 0 ? 0 : 1)
