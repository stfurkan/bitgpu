// Shared by the vision gates: a static server over the repo and one call that runs a function
// in a page of Chrome (playwright) or Safari (safaridriver; BROWSER=safari).
import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import { createReadStream, existsSync, realpathSync, statSync } from 'node:fs'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

export const REPO = join(dirname(fileURLToPath(import.meta.url)), '..')
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png' }

/** Serves the repo (ranges included: fromGguf reads headers by range). `extra` maps a URL
 *  prefix to another directory. Returns { base, close }. */
export async function serve(extra = {}) {
  const server = createServer((req, res) => {
    const p = decodeURIComponent(req.url.split('?')[0])
    if (p === '/') return void res.writeHead(200, { 'content-type': 'text/html' }).end('<!doctype html><link rel="icon" href="data:,"><title>vision gate</title>')
    const pre = Object.keys(extra).find((k) => p.startsWith(k))
    let f = pre ? join(extra[pre], p.slice(pre.length)) : join(REPO, p)
    if (p.includes('..') || !existsSync(f)) return void res.writeHead(404).end()
    f = realpathSync(f) // a hand-staged model directory is a symlink
    if (!statSync(f).isFile()) return void res.writeHead(404).end()
    const size = statSync(f).size
    const type = MIME[extname(f)] ?? 'application/octet-stream'
    const m = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? '')
    if (m) {
      const a = Number(m[1]), b = Math.min(m[2] ? Number(m[2]) : size - 1, size - 1)
      res.writeHead(206, { 'content-type': type, 'content-range': `bytes ${a}-${b}/${size}`, 'content-length': b - a + 1 })
      return void createReadStream(f, { start: a, end: b }).pipe(res)
    }
    res.writeHead(200, { 'content-type': type, 'content-length': size, 'cache-control': 'no-store' })
    createReadStream(f).pipe(res)
  })
  await new Promise((r) => server.listen(0, '127.0.0.1', r))
  return { base: `http://127.0.0.1:${server.address().port}`, close: () => server.close() }
}

export const browserName = () => (process.env.BROWSER ?? 'chrome').toLowerCase()

/** Runs `fn(arg)` (an async function, serialized by source) in a fresh page at `base`; returns
 *  what it resolves to, or { err }. */
export async function runInBrowser(base, fn, arg, { timeoutMs = 20 * 60000 } = {}) {
  if (browserName() === 'safari') {
    const port = 4500 + Math.floor(Math.random() * 300)
    const drv = spawn('safaridriver', ['-p', String(port)], { stdio: 'ignore' })
    const wd = async (method, path, body) => {
      const r = await fetch(`http://127.0.0.1:${port}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined })
      const j = await r.json()
      if (j.value && typeof j.value === 'object' && j.value.error && j.value.stacktrace !== undefined) throw new Error(`${j.value.error}: ${j.value.message}`)
      return j.value
    }
    let sid
    try {
      for (let i = 0; i < 40; i++) { try { await wd('GET', '/status'); break } catch { await new Promise((r) => setTimeout(r, 500)) } }
      sid = (await wd('POST', '/session', { capabilities: { alwaysMatch: { browserName: 'safari' } } })).sessionId
      await wd('POST', `/session/${sid}/timeouts`, { script: timeoutMs, pageLoad: 60000 })
      await wd('POST', `/session/${sid}/url`, { url: base + '/' })
      await wd('POST', `/session/${sid}/execute/sync`, { script: `window.__r = null; (${fn.toString()})(arguments[0]).then((r) => { window.__r = r }, (e) => { window.__r = { err: String((e && e.stack) || e) } })`, args: [arg] })
      for (const t0 = Date.now(); Date.now() - t0 < timeoutMs; ) {
        await new Promise((r) => setTimeout(r, 1000))
        const out = await wd('POST', `/session/${sid}/execute/sync`, { script: 'return window.__r', args: [] })
        if (out) return out
      }
      return { err: 'timed out' }
    } catch (e) {
      return { err: 'safaridriver: ' + e.message }
    } finally {
      if (sid) await wd('DELETE', `/session/${sid}`).catch(() => {})
      drv.kill()
    }
  }
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal'] })
  try {
    const page = await browser.newPage()
    page.on('pageerror', (e) => console.log('  [pageerror]', e.message))
    if (process.env.PAGE_LOG) page.on('console', (m) => console.log('  [page]', m.text()))
    await page.goto(base + '/')
    return await page.evaluate(`(${fn.toString()})(${JSON.stringify(arg)})`)
  } catch (e) {
    return { err: String(e.message) }
  } finally {
    await browser.close()
  }
}
