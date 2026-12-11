// Shared by the GPU gates and the dev scripts: a static file server over the repo, system Chrome
// through playwright-core, Safari through safaridriver, and Firefox through a page that fetches
// its job from the server and posts its logs and result back (no WebDriver needed).
//
// Environment, honoured by every script that launches a browser:
//   CHROME_BIN        Chrome executable (default: /Applications/Google Chrome.app/...)
//   CHROME_ARGS       extra Chrome switches, split on whitespace, appended after the defaults
//                     (--enable-unsafe-webgpu, and on macOS --enable-gpu --use-angle=metal); a
//                     switch named there replaces a default of the same name (Linux with an
//                     NVIDIA GPU: CHROME_ARGS='--use-angle=vulkan --enable-features=Vulkan
//                     --disable-vulkan-surface')
//   BROWSER_HEADLESS  0 shows the Chrome window (default: headless)
//   BROWSER           chrome (default), safari or firefox, for the scripts that run their page
//                     through runInBrowser(); the scripts that drive Chrome's page directly
//                     (playwright clicks and waits) refuse the other two
//   FIREFOX           a Firefox binary or .app to open job pages with (default: Firefox.app on
//                     macOS, `firefox` on PATH elsewhere)
import { chromium } from 'playwright-core'
import { spawn, spawnSync } from 'node:child_process'
import { createServer } from 'node:http'
import { createServer as createNetServer } from 'node:net'
import { createReadStream, existsSync, statSync } from 'node:fs'
import { dirname, extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

export const REPO = join(dirname(fileURLToPath(import.meta.url)), '..', '..')

const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
  '.map': 'application/json', '.css': 'text/css', '.wgsl': 'text/plain', '.png': 'image/png',
  '.bin': 'application/octet-stream', '.gguf': 'application/octet-stream',
}

/** A blank HTML page (WebGPU needs a secure context; 127.0.0.1 is one). */
export const blankPage = (title = 'bitgpu') => `<!doctype html><link rel="icon" href="data:,"><title>${title}</title>`

/**
 * Serves the repo at http://127.0.0.1:<free port>. Streams files (the weights are several GB),
 * follows the staged model-dir symlinks.
 *   pages   { '/path': html }   answers these paths with the HTML (e.g. { '/': blankPage() })
 *   mounts  { '/prefix/': dir } serves a URL prefix from another directory
 *   range   answer Range requests with 206 (fromGguf reads headers by range)
 *   cors    add access-control-allow-origin: *
 * It also answers /__job, /__log and /__done for runInFirefox(). close() drops open connections
 * first (a keep-alive connection otherwise keeps the process alive).
 */
export async function serveRepo({ root = REPO, pages = {}, mounts = {}, range = false, cors = false } = {}) {
  const jobs = new Map()
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1')
    const p = decodeURIComponent(url.pathname)
    if (p === '/__job' || p === '/__log' || p === '/__done') return postBack(jobs, p, url, req, res)
    if (Object.hasOwn(pages, p)) return void res.writeHead(200, { 'content-type': 'text/html', 'cache-control': 'no-store' }).end(pages[p])
    const abs = normalize(p) // absolute: '..' cannot climb above '/'
    const pre = Object.keys(mounts).find((k) => abs.startsWith(k))
    const path = pre ? join(mounts[pre], abs.slice(pre.length)) : join(root, abs)
    if (abs.split(/[/\\]/).includes('..') || !existsSync(path) || !statSync(path).isFile()) return void res.writeHead(404).end()
    const size = statSync(path).size
    const head = { 'content-type': MIME[extname(path)] ?? 'application/octet-stream', 'cache-control': 'no-store', ...(cors ? { 'access-control-allow-origin': '*' } : {}) }
    const m = range ? /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? '') : null
    if (m) {
      const a = Number(m[1]), b = Math.min(m[2] ? Number(m[2]) : size - 1, size - 1)
      res.writeHead(206, { ...head, 'content-range': `bytes ${a}-${b}/${size}`, 'content-length': b - a + 1 })
      if (req.method === 'HEAD') return void res.end()
      return void createReadStream(path, { start: a, end: b }).pipe(res)
    }
    res.writeHead(200, { ...head, 'content-length': size })
    if (req.method === 'HEAD') return void res.end()
    createReadStream(path).pipe(res)
  })
  await new Promise((r) => server.listen(0, '127.0.0.1', r))
  const port = server.address().port
  return {
    server, port, base: `http://127.0.0.1:${port}`, jobs,
    close: () => { server.closeAllConnections(); server.close() },
  }
}

// The page-posts-back endpoints. GET /__job?id=N is a page that runs job N's function once and
// POSTs its result to /__done?id=N; POST /__log?id=N prints a line.
function postBack(jobs, p, url, req, res) {
  const job = jobs.get(url.searchParams.get('id'))
  if (!job) return void res.writeHead(404).end()
  if (p === '/__job') {
    if (job.served) return void res.writeHead(200, { 'content-type': 'text/html', 'cache-control': 'no-store' }).end(`${blankPage('bitgpu job')}<body>this job already ran`)
    job.served = true
    const q = `?id=${job.id}`
    return void res.writeHead(200, { 'content-type': 'text/html', 'cache-control': 'no-store' }).end(`${blankPage('bitgpu job')}<body>running...<script type="module">
const log = (s) => fetch('/__log${q}', { method: 'POST', body: String(s) });
globalThis.__log = log;
addEventListener('error', (e) => log('[pageerror] ' + e.message));
addEventListener('unhandledrejection', (e) => log('[unhandled] ' + String(e.reason && e.reason.stack || e.reason)));
const post = (r) => fetch('/__done${q}', { method: 'POST', body: JSON.stringify(r, (k, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v)) }).then(() => { document.body.textContent = 'done: this tab can be closed'; window.close(); });
try { post(await (${job.fn})(${JSON.stringify(job.arg)})) } catch (e) { post({ err: String((e && e.stack) || e) }) }
</script>`)
  }
  if (req.method !== 'POST') return void res.writeHead(404).end()
  let body = ''
  req.setEncoding('utf8')
  req.on('data', (c) => (body += c))
  req.on('end', () => {
    res.writeHead(200).end()
    if (p === '/__log') job.log(body)
    else {
      try { job.done(JSON.parse(body)) } catch (e) { job.done({ err: `bad result: ${e.message}` }) }
    }
  })
}

// ---- Chrome ----

const CHROME_DEFAULT = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
// macOS: Metal through ANGLE. Elsewhere only WebGPU is switched on; pass the platform's GPU
// switches in CHROME_ARGS (Linux + NVIDIA: --use-angle=vulkan --enable-features=Vulkan
// --disable-vulkan-surface, with a Vulkan ICD for the driver).
const CHROME_BASE_ARGS = ['--enable-unsafe-webgpu', ...(process.platform === 'darwin' ? ['--enable-gpu', '--use-angle=metal'] : [])]

/** The switches Chrome gets: the defaults, the caller's, then CHROME_ARGS (which replace any
 *  earlier switch of the same name). */
export function chromeArgs(extra = []) {
  const env = (process.env.CHROME_ARGS ?? '').split(/\s+/).filter(Boolean)
  const name = (a) => a.split('=')[0]
  const given = new Set(env.map(name))
  return [...CHROME_BASE_ARGS, ...extra].filter((a) => !given.has(name(a))).concat(env)
}

export const browserName = () => (process.env.BROWSER || 'chrome').toLowerCase()

/** System Chrome with WebGPU through playwright-core. `args` are switches beyond the defaults. */
export async function launchChrome({ args = [] } = {}) {
  if (browserName() !== 'chrome') {
    console.log(`BROWSER=${process.env.BROWSER}: this script drives Chrome only (it uses playwright's page API); unset BROWSER`)
    process.exit(2)
  }
  return chromium.launch({ executablePath: process.env.CHROME_BIN || CHROME_DEFAULT, headless: process.env.BROWSER_HEADLESS !== '0', args: chromeArgs(args) })
}

// ---- Safari (safaridriver) ----

const freePort = () => new Promise((resolve, reject) => {
  const s = createNetServer()
  s.on('error', reject)
  s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => resolve(port)) })
})

/**
 * A safaridriver WebDriver session. Needs Safari's "Allow remote automation" once (Safari >
 * Settings > Developer, or `sudo safaridriver --enable`); an automation window opens while it
 * runs. Returns { go(url), exec(script, args), close() }; throws if the driver or the session
 * does not start (the message includes the driver's stderr). Ctrl-C or a CI cancel kills the
 * driver (and its window).
 */
export async function safariSession({ scriptTimeoutMs = 900000, pageLoadMs = 60000 } = {}) {
  const port = await freePort()
  const drv = spawn('safaridriver', ['-p', String(port)], { stdio: ['ignore', 'ignore', 'pipe'] })
  let drvErr = ''
  drv.stderr.on('data', (d) => { drvErr = (drvErr + d).slice(-2000) })
  drv.on('error', (e) => { drvErr += `spawn failed: ${e.message}` })
  const onSignal = () => { drv.kill(); process.exit(130) }
  for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, onSignal)
  const stop = () => { drv.kill(); for (const sig of ['SIGINT', 'SIGTERM']) process.off(sig, onSignal) }
  const wd = async (method, path, body) => {
    const r = await fetch(`http://127.0.0.1:${port}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined })
    const v = (await r.json()).value
    // a WebDriver error: { error, message, stacktrace } (a page result that carries an `error` field is not one)
    if (v && typeof v === 'object' && typeof v.error === 'string' && typeof v.message === 'string' && (!r.ok || v.stacktrace !== undefined)) throw new Error(`${v.error}: ${v.message}`)
    return v
  }
  let sid
  try {
    let up = false
    for (let i = 0; i < 40 && !up; i++) {
      try { await wd('GET', '/status'); up = true } catch { await new Promise((r) => setTimeout(r, 500)) }
    }
    if (!up) throw new Error(`safaridriver did not start${drvErr ? ': ' + drvErr.trim() : ''}`)
    sid = (await wd('POST', '/session', { capabilities: { alwaysMatch: { browserName: 'safari' } } })).sessionId
    await wd('POST', `/session/${sid}/timeouts`, { script: scriptTimeoutMs, pageLoad: pageLoadMs })
  } catch (e) {
    stop()
    throw e
  }
  return {
    go: (url) => wd('POST', `/session/${sid}/url`, { url }),
    exec: (script, args = []) => wd('POST', `/session/${sid}/execute/sync`, { script, args }),
    close: async () => { await wd('DELETE', `/session/${sid}`).catch(() => {}); stop() },
  }
}

// ---- Firefox (the page posts back) ----

/** How to open a URL in the installed Firefox: { cmd, args } or null when none is found. */
export function firefoxOpener() {
  const onPath = (name) => {
    const found = spawnSync(process.platform === 'win32' ? 'where' : 'which', [name], { encoding: 'utf8' })
    return found.status === 0 && found.stdout.trim() ? found.stdout.trim().split('\n')[0] : null
  }
  const env = process.env.FIREFOX
  if (env) {
    if (env.endsWith('.app')) return existsSync(env) ? { cmd: 'open', args: ['-a', env] } : null
    const bin = existsSync(env) ? env : onPath(env)
    return bin ? { cmd: bin, args: [] } : null
  }
  if (process.platform === 'darwin') {
    for (const app of ['/Applications/Firefox.app', join(process.env.HOME ?? '', 'Applications', 'Firefox.app')])
      if (existsSync(app)) return { cmd: 'open', args: ['-a', app] }
    return null
  }
  const bin = onPath('firefox')
  return bin ? { cmd: bin, args: [] } : null
}

let jobSeq = 0
/**
 * Runs `fn(arg)` (an async function, sent as source) in a new Firefox tab: the tab loads
 * <base>/__job, runs the function, and POSTs the result back. In the page, `__log(text)` prints a
 * line here. Resolves to the result, or { err } on timeout. The tab stays open (showing "done")
 * unless Firefox lets the page close itself; Firefox itself is never quit.
 */
export async function runInFirefox(srv, fn, arg, { timeoutMs = 20 * 60000, onLog = (s) => console.log('  [page]', s) } = {}) {
  const opener = firefoxOpener()
  if (!opener) return { err: 'Firefox not found (install it, or set FIREFOX to its binary or .app)' }
  const id = String(++jobSeq)
  let timer
  const result = new Promise((resolve) => {
    srv.jobs.set(id, { id, fn: fn.toString(), arg, served: false, log: onLog, done: resolve })
    timer = setTimeout(() => resolve({ err: `timed out after ${Math.round(timeoutMs / 1000)} s${srv.jobs.get(id).served ? '' : ' (Firefox never fetched the job page)'}` }), timeoutMs)
  })
  const child = spawn(opener.cmd, [...opener.args, `${srv.base}/__job?id=${id}`], { stdio: 'ignore', detached: true })
  child.on('error', () => {})
  child.unref()
  const out = await result
  clearTimeout(timer)
  srv.jobs.delete(id)
  return out
}

// ---- one function in a page, in any of the three ----

/**
 * Runs `fn(arg)` (an async function, sent as source) in a fresh page of the browser BROWSER names
 * (chrome, safari or firefox), served by `srv` (from serveRepo, with a page at '/'). Returns what
 * it resolves to, or { err }. In the page, `__log(text)` prints a line here (Chrome, Firefox) or
 * to the console (Safari). In Chrome, PAGE_LOG=1 also prints the page's console.
 */
export async function runInBrowser(srv, fn, arg, { timeoutMs = 20 * 60000 } = {}) {
  const name = browserName()
  if (name === 'firefox') return runInFirefox(srv, fn, arg, { timeoutMs })
  if (name === 'safari') {
    let s
    try {
      s = await safariSession({ scriptTimeoutMs: timeoutMs })
      await s.go(srv.base + '/')
      await s.exec(`window.__r = null; globalThis.__log = (s) => console.log(s); (${fn.toString()})(arguments[0]).then((r) => { window.__r = r }, (e) => { window.__r = { err: String((e && e.stack) || e) } })`, [arg])
      for (const t0 = Date.now(); Date.now() - t0 < timeoutMs; ) {
        await new Promise((r) => setTimeout(r, 1000))
        const out = await s.exec('return window.__r')
        if (out) return out
      }
      return { err: 'timed out' }
    } catch (e) {
      return { err: 'safaridriver: ' + e.message }
    } finally {
      await s?.close()
    }
  }
  if (name !== 'chrome') return { err: `unknown BROWSER=${process.env.BROWSER} (chrome, safari or firefox)` }
  const browser = await launchChrome()
  try {
    const page = await browser.newPage()
    page.on('pageerror', (e) => console.log('  [pageerror]', e.message))
    if (process.env.PAGE_LOG) page.on('console', (m) => console.log('  [page]', m.text()))
    await page.exposeFunction('__log', (s) => console.log('  [page]', s))
    await page.goto(srv.base + '/')
    return await page.evaluate(`(${fn.toString()})(${JSON.stringify(arg)})`)
  } catch (e) {
    return { err: String(e.message) }
  } finally {
    await browser.close()
  }
}
