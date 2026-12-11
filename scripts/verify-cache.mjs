// Gate for bitgpu/cache (`npm run test:cache`), in the browser BROWSER names (chrome by default,
// firefox, safari) through scripts/lib/harness.mjs.
//
// Storage part (no GPU needed): the built dist/cache.js on the main thread and in a dedicated
// module worker, once without cross-origin isolation and once each under COOP same-origin with
// COEP require-corp and with COEP credentialless (crossOriginIsolated asserted; under credentialless
// first on a control page without bitgpu code: Chrome and Firefox must isolate it, and a browser
// that does not - Safari 27.2 - gets one SKIP line for that expectation and every storage check
// still runs, comparing crossOriginIsolated with the control page's value). For each backend
// forced ('opfs', 'cache-api'; in the worker also OPFS through sync access handles) and 'auto':
//   - a first read of each kind (fetchJson, fetchArrayBuffer, fetchStream) goes to the network
//     and stores; a second makes no request (counted on the server) and returns the same bytes;
//     range reads at the start, middle and end of a file and past its end, from storage and from
//     the network, and from a server that ignores Range
//   - an interrupted download (connection reset; the reader cancelling; the cache's AbortSignal)
//     leaves no entry, and the next read fetches again and stores
//   - a shortened data file, a missing data file and a missing meta record are found and the
//     file is fetched again
//   - concurrent readers of one file (one cache, and two caches as two tabs would have) all get
//     the whole file and leave one entry; a read while another is writing never sees its part
//   - namespaces: clear() of one leaves the other, an unrelated OPFS file and an unrelated
//     Cache Storage cache untouched; list / delete / has / estimate
//   - no Content-Length; HTTP 500 then 200; an HTML answer to fetchJson; a write that fails
//     with QuotaExceededError (stubbed) still delivers every byte and stores nothing
//   - files on another origin (CORS), and an origin without CORS headers (a clean error, no entry)
//   - neither OPFS nor Cache Storage available (stubbed): backend 'none', network pass-through
//
// Engine part (WebGPU): createEngine with the cache spread into its options on the synthetic
// hybrid (tools/gen-synth-qwen35.py), and on Bonsai-1.7B when examples/model-1.7b-gguf is
// staged: the first load stores, the second makes no request for the manifest, aux or weights
// and generates the tokens an engine without the cache generates; weights progress carries
// totals on both; createVision on the synthetic vision file through fetchStream; and on the
// 1.7B, fromGguf through fetchRange and createChat through fetchJson.
//
//   npm run build && node scripts/verify-cache.mjs [--storage-only | --engine-only] [--measure]
//
// --measure (Chrome or Firefox, needs the staged 1.7B): times the 1.7B's weights read without
// the cache, through it the first time (written to storage while read) and from storage, alone
// and inside createEngine, for both backends, and in Chrome samples the page's JS heap and the
// renderer's resident memory during the loads.
//
// Every file and cache the test makes is removed at the end (Firefox runs in the installed
// browser's profile).
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, browserName, faultyFile, firefoxOpener, runInBrowser, serveRepo } from './lib/harness.mjs'

const argv = process.argv.slice(2)
const STORAGE = !argv.includes('--engine-only')
const ENGINE = !argv.includes('--storage-only')
const MEASURE = argv.includes('--measure')
const BROWSER = browserName()
if (BROWSER === 'firefox' && !firefoxOpener()) {
  console.log('SKIP: Firefox not found')
  process.exit(77)
}
if (!existsSync(join(REPO, 'dist', 'cache.js'))) { console.log('build first: npm run build'); process.exit(2) }
if (MEASURE && BROWSER === 'chrome') process.env.CHROME_ARGS = `${process.env.CHROME_ARGS ?? ''} --enable-precise-memory-info --js-flags=--expose-gc`.trim()

// ---- test files: deterministic bytes, different for every name ----
const MB = 1 << 20
const bytesOf = (name, n) => {
  const out = Buffer.alloc(n)
  let x = createHash('sha256').update(name).digest().readUInt32LE(0) | 1
  for (let i = 0; i < n; i++) {
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5
    out[i] = x & 255
  }
  return out
}
const SLOW = { chunk: 64 << 10, delayMs: 4 }
const FILES = {
  'a.bin': { size: 3 * MB, o: { chunk: 256 << 10 } },
  'b.json': { body: Buffer.from(JSON.stringify({ model: 'cache test', n: [1, 2, 3], s: 'ü' })), o: { type: 'application/json' } },
  'c.bin': { size: 3 * MB, o: { chunk: 256 << 10 } },
  'd.bin': { size: 2 * MB },
  'e.bin': { size: 3 * MB, o: SLOW },
  'f.bin': { size: 3 * MB, o: SLOW },
  'g.bin': { size: 3 * MB, o: SLOW },
  'h.bin': { size: 3 * MB, o: SLOW },
  'q.bin': { size: 3 * MB, o: { chunk: 256 << 10 } },
  'k.bin': { size: 3 * MB, o: { chunk: 256 << 10 } },
  'l.bin': { size: 3 * MB, o: { chunk: 256 << 10 } },
  'html.json': { body: Buffer.from('<!doctype html><title>spa</title>'), o: { type: 'text/html' } },
  'reset.bin': { size: 3 * MB, o: { resetAfter: MB, faultTimes: 1, chunk: 256 << 10 } },
  'stall.bin': { size: 3 * MB, o: { stallAfter: 512 << 10, faultTimes: 1, chunk: 128 << 10 } },
  'norange.bin': { size: 2 * MB, o: { ignoreRange: true, chunk: 256 << 10 } },
  'nolen.bin': { size: 2 * MB, o: { noLength: true, chunk: 256 << 10 } },
  'fail500.bin': { size: MB, o: { failTimes: 1 } },
}
for (const [name, f] of Object.entries(FILES)) f.bytes = f.body ?? bytesOf(name, f.size)
const expect = Object.fromEntries(Object.entries(FILES).map(([name, f]) => [name, { size: f.bytes.length, sha: createHash('sha256').update(f.bytes).digest('hex') }]))

// ---- servers: the page's origin, a CORS origin, an origin without CORS ----
const counts = new Map() // `${label}:${path}` -> requests
const routeState = new Map()
const testFiles = (label) => (req, res, url, common) => {
  const m = /^\/t\/([^/]+)\/([^/]+)$/.exec(decodeURIComponent(url.pathname))
  if (!m || !FILES[m[2]]) return void res.writeHead(404, common).end()
  const k = `${label}:${m[1]}/${m[2]}`
  if (!routeState.has(k)) routeState.set(k, faultyFile(FILES[m[2]].bytes, FILES[m[2]].o ?? {}))
  routeState.get(k)(req, res, url, common)
}
const counter = (label) => ({ method, path }) => {
  if (method === 'OPTIONS') return
  counts.set(`${label}:${path}`, (counts.get(`${label}:${path}`) ?? 0) + 1)
}
const countRoute = (req, res, url, common) => {
  const prefix = url.searchParams.get('prefix') ?? ''
  const out = {}
  for (const [k, n] of counts) if (k.slice(k.indexOf(':') + 1).startsWith(prefix)) out[k] = n
  res.writeHead(200, { ...common, 'content-type': 'application/json' }).end(JSON.stringify(out))
}
const WORKER = `self.onmessage = async (e) => {
  try { self.postMessage(await (0, eval)('(' + e.data.src + ')')(e.data.arg)) }
  catch (err) { self.postMessage([['worker: ' + String((err && err.stack) || err).slice(0, 300), false, '']]) }
}`
const xsrv = await serveRepo({ cors: true, range: true, routes: { '/t/': testFiles('x') }, onRequest: counter('x') })
const nsrv = await serveRepo({ cors: false, range: true, routes: { '/t/': testFiles('n') }, onRequest: counter('n') })
const serveMain = (isolate) => serveRepo({
  pages: { '/': blankPage('cache gate'), '/__worker.js': { type: 'text/javascript', body: WORKER } },
  routes: {
    '/t/': testFiles('main'),
    '/__counts': countRoute,
    // announces 10^12 bytes, sends 7 and closes
    '/lie/': (req, res, url, common) => {
      res.writeHead(200, { ...common, 'content-type': 'application/json', 'content-length': '1000000000000' })
      res.write('{"a":1}')
      setTimeout(() => res.destroy(), 50)
    },
  },
  range: true, isolate, onRequest: counter('main'),
})

// ======================================================================================
// The storage battery. Runs in a page or a worker (no DOM). Returns [name, ok, detail] rows.
async function battery(a) {
  const { openModelCache } = await import(a.mod)
  const rows = []
  const check = (name, ok, detail = '') => rows.push([`${a.label} ${name}`, !!ok, String(detail)])
  const u = (name, o = a.base) => `${o}/t/${a.run}/${name}`
  const cnt = async () => (await fetch(`${a.base}/__counts?prefix=/t/${a.run}/`)).json()
  const nreq = async (fn) => {
    const c0 = await cnt()
    const v = await fn()
    const c1 = await cnt()
    let n = 0
    for (const k of Object.keys(c1)) n += c1[k] - (c0[k] ?? 0)
    return [v, n]
  }
  const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
  const sha = async (b) => hex(await crypto.subtle.digest('SHA-256', b))
  const readAll = async (s) => new Uint8Array(await new Response(s).arrayBuffer())
  const errOf = async (p) => { try { await p; return null } catch (e) { return e } }
  const same = (x, y) => x.byteLength === y.byteLength && x.every((v, i) => v === y[i])
  const say = (e) => (e ? `${e.name}: ${String(e.message).slice(0, 120)}` : 'no error')
  const ns = `t-${a.run}`
  const sync = a.backend === 'opfs-sync'
  const want = a.backend === 'opfs-sync' ? 'opfs' : a.backend
  const saved = sync ? Object.getOwnPropertyDescriptor(FileSystemFileHandle.prototype, 'createWritable') : null
  if (sync) delete FileSystemFileHandle.prototype.createWritable
  const events = []
  const opened = []
  const open = async (o = {}) => {
    const c = await openModelCache({ backend: want, namespace: ns, onProgress: (p) => events.push(p), ...o })
    opened.push(c)
    return c
  }
  const keyOf = async (url) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(url)))
  const nsDir = async (name = ns) => (await (await navigator.storage.getDirectory()).getDirectoryHandle('bitgpu-cache')).getDirectoryHandle(name)
  const names = async (d) => { const o = []; for await (const k of d.keys()) o.push(k); return o }
  try {
    check(a.isolatedAsControl ? 'crossOriginIsolated (as on the control page)' : 'crossOriginIsolated', self.crossOriginIsolated === a.isolated, `${self.crossOriginIsolated}`)
    const cache = await open()
    const B = cache.backend
    check('backend', want === 'auto' ? B !== 'none' : B === want, B)
    check('spreading the cache gives the backend and the four read functions', Object.keys({ ...cache }).sort().join() === 'backend,fetchArrayBuffer,fetchJson,fetchRange,fetchStream', Object.keys({ ...cache }).sort().join())
    check('cache.fetchers', Object.keys(cache.fetchers).sort().join() === 'fetchArrayBuffer,fetchJson,fetchRange,fetchStream' && cache.fetchers.fetchStream === cache.fetchStream)

    // -- first and second reads --
    const reads = [
      ['fetchJson', 'b.json', async (c, url) => new TextEncoder().encode(JSON.stringify(await c.fetchJson(url)))],
      ['fetchArrayBuffer', 'a.bin', async (c, url) => new Uint8Array(await c.fetchArrayBuffer(url))],
      ['fetchStream', 'c.bin', async (c, url) => readAll(await c.fetchStream(url))],
    ]
    const firstBytes = {}
    for (const [fn, name, read] of reads) {
      events.length = 0
      const [b1, n1] = await nreq(() => read(cache, u(name)))
      const ok1 = fn === 'fetchJson' ? new TextDecoder().decode(b1) === JSON.stringify({ model: 'cache test', n: [1, 2, 3], s: 'ü' }) : (await sha(b1)) === a.expect[name].sha
      const ev1 = events.filter((e) => e.url === u(name))
      check(`${fn}: the first read goes to the network, right bytes, stored`, n1 === 1 && ok1 && (await cache.has(u(name))), `${n1} request(s), bytes ${ok1 ? 'right' : 'WRONG'}`)
      check(`${fn}: progress while downloading (cached: false, total = file size)`, ev1.length > 0 && ev1.every((e) => !e.cached) && ev1.at(-1).loaded === a.expect[name].size && ev1.at(-1).total === a.expect[name].size, `${ev1.length} events, last ${JSON.stringify(ev1.at(-1))}`)
      events.length = 0
      const [b2, n2] = await nreq(() => read(cache, u(name)))
      const ev2 = events.filter((e) => e.url === u(name))
      check(`${fn}: the second read makes no request and gives the same bytes`, n2 === 0 && same(b1, b2), `${n2} request(s)`)
      check(`${fn}: progress from storage (cached: true)`, ev2.length > 0 && ev2.every((e) => e.cached) && ev2.at(-1).loaded === a.expect[name].size, `${ev2.length} events`)
      firstBytes[name] = b1
    }
    const fresh = await open() // a new cache object on the same namespace sees the entries
    const [b3, n3] = await nreq(async () => new Uint8Array(await fresh.fetchArrayBuffer(u('a.bin'))))
    check('another cache object on the namespace reads the stored file', n3 === 0 && same(b3, firstBytes['a.bin']), `${n3} request(s)`)
    const s1 = await cache.fetchStream(u('c.bin'))
    check('the stored stream carries its length for progress (Symbol.for(\'bitgpu.streamLength\'))', s1[Symbol.for('bitgpu.streamLength')] === a.expect['c.bin'].size, String(s1[Symbol.for('bitgpu.streamLength')]))
    await s1.cancel()

    // -- range reads --
    const A = firstBytes['a.bin'], size = A.byteLength
    const ranges = [[0, 100], [1234567, 5000], [size - 100, 100], [size - 50, 100]]
    for (const [off, len] of ranges) {
      const [r, n] = await nreq(async () => new Uint8Array(await cache.fetchRange(u('a.bin'), off, len)))
      check(`fetchRange stored ${off}+${len}: no request, right bytes`, n === 0 && same(r, A.subarray(off, off + len)), `${n} request(s), ${r.byteLength} bytes`)
    }
    for (const [off, len] of [[0, 100], [1000000, 4096], [a.expect['d.bin'].size - 30, 100]]) {
      const [r, n] = await nreq(async () => new Uint8Array(await cache.fetchRange(u('d.bin'), off, len)))
      check(`fetchRange not stored ${off}+${len}: one range request, right length`, n === 1 && r.byteLength === Math.min(len, a.expect['d.bin'].size - off), `${n} request(s), ${r.byteLength} bytes`)
    }
    const D = new Uint8Array(await cache.fetchArrayBuffer(u('d.bin')))
    const dr = new Uint8Array(await cache.fetchRange(u('d.bin'), 1000000, 4096))
    check('fetchRange from the network equals the same range from storage', (await sha(D)) === a.expect['d.bin'].sha && same(dr, D.subarray(1000000, 1004096)))
    check('a range read stores nothing by itself', !(await cache.has(u('h.bin'))) && (await cache.fetchRange(u('h.bin'), 10, 10)).byteLength === 10 && !(await cache.has(u('h.bin'))))
    {
      const [r, n] = await nreq(async () => new Uint8Array(await cache.fetchRange(u('norange.bin'), 300000, 1000)))
      const full = new Uint8Array(await cache.fetchArrayBuffer(u('norange.bin')))
      const [r2, n2] = await nreq(async () => new Uint8Array(await cache.fetchRange(u('norange.bin'), 300000, 1000)))
      check('a server that ignores Range: right bytes, then stored and read from storage', n === 1 && n2 === 0 && same(r, full.subarray(300000, 301000)) && same(r, r2) && (await sha(full)) === a.expect['norange.bin'].sha, `${n} / ${n2} request(s)`)
    }

    // -- interrupted downloads --
    {
      const e1 = await errOf(cache.fetchStream(u('reset.bin')).then(readAll))
      check('connection reset mid-body: the read fails', !!e1, say(e1))
      check('connection reset: no entry', !(await cache.has(u('reset.bin'))) && !(await cache.list()).some((x) => x.url === u('reset.bin')))
      const [b, n] = await nreq(async () => readAll(await cache.fetchStream(u('reset.bin'))))
      check('connection reset: the next read fetches again, right bytes, stored', n === 1 && (await sha(b)) === a.expect['reset.bin'].sha && (await cache.has(u('reset.bin'))), `${n} request(s)`)
    }
    {
      const s = await cache.fetchStream(u('g.bin'))
      const r = s.getReader()
      const got = (await r.read()).value.byteLength + (await r.read()).value.byteLength
      await r.cancel()
      check('the reader cancels after two chunks: no entry', got < a.expect['g.bin'].size && !(await cache.has(u('g.bin'))), `${got} bytes read before the cancel`)
      const [b, n] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(u('g.bin'))))
      check('after a cancel the next read fetches again and stores', n === 1 && (await sha(b)) === a.expect['g.bin'].sha && (await cache.has(u('g.bin'))), `${n} request(s)`)
    }
    {
      // a reader that stops after the last byte without waiting for the end (bitgpu/vision does)
      const s = await cache.fetchStream(u('h.bin'))
      const r = s.getReader()
      let got = 0
      while (got < a.expect['h.bin'].size) got += (await r.read()).value.byteLength
      await r.cancel()
      const [, n] = await nreq(async () => readAll(await cache.fetchStream(u('h.bin'))))
      check('a cancel after the last announced byte keeps the entry', (await cache.has(u('h.bin'))) && n === 0, `${n} request(s)`)
    }
    for (const [how, name] of [['cancels without waiting for the cancel', 'k.bin'], ['drops the stream (no cancel, no read to the end)', 'l.bin']]) {
      // the entry is committed before the last announced byte is handed out, so it is there
      // the moment the reader has it, whatever the reader does next
      const s = await cache.fetchStream(u(name))
      const r = s.getReader()
      let got = 0
      while (got < a.expect[name].size) got += (await r.read()).value.byteLength
      if (name === 'k.bin') r.cancel().catch(() => {})
      const stored = await cache.has(u(name))
      const [b, n] = await nreq(async () => readAll(await (await open()).fetchStream(u(name))))
      check(`a reader that takes the last announced byte and ${how}: the entry is there at once, the next read makes no request`, stored && n === 0 && (await sha(b)) === a.expect[name].sha, `stored ${stored}, ${n} request(s)`)
    }
    {
      // what the cancel rule above does not rely on: reader.cancel() settles only after the
      // source's own cancel has (the streams standard), measured here in this browser
      let srcDone = false
      const s = new ReadableStream({ pull: (c) => c.enqueue(new Uint8Array(1)), cancel: async () => { await new Promise((res) => setTimeout(res, 50)); srcDone = true } }, { highWaterMark: 0 })
      const r = s.getReader()
      await r.read()
      await r.cancel()
      check("reader.cancel() resolves after the source's async cancel settled", srcDone)
    }
    {
      const ac = new AbortController()
      const ca = await open({ signal: ac.signal })
      const s = await ca.fetchStream(u('stall.bin'))
      const r = s.getReader()
      let got = 0
      for (;;) {
        const { value } = await r.read()
        got += value.byteLength
        if (got >= 256 << 10) break
      }
      const pending = errOf(r.read().then(() => r.read()).then(() => r.read()).then(() => r.read()))
      ac.abort()
      const e = await pending
      check('the cache\'s AbortSignal stops a stalled download', e?.name === 'AbortError', say(e))
      check('after the abort: no entry', !(await cache.has(u('stall.bin'))))
      const e2 = await errOf(ca.fetchArrayBuffer(u('a.bin')))
      check('an aborted cache rejects later reads with AbortError', e2?.name === 'AbortError', say(e2))
      const [b, n] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(u('stall.bin'))))
      check('after the abort the next read fetches again and stores', n === 1 && (await sha(b)) === a.expect['stall.bin'].sha && (await cache.has(u('stall.bin'))), `${n} request(s)`)
    }

    // -- entries changed behind the cache's back --
    {
      const url = u('a.bin')
      const key = await keyOf(url)
      const tamper = async (what) => {
        if (B === 'opfs') {
          const d = await nsDir()
          const meta = JSON.parse(await (await (await d.getFileHandle(`${key}.json`)).getFile()).text())
          if (what === 'meta') return d.removeEntry(`${key}.json`)
          if (what === 'data') return d.removeEntry(meta.file)
          const fh = await d.getFileHandle(meta.file)
          if (FileSystemFileHandle.prototype.createWritable) {
            const w = await fh.createWritable({ keepExistingData: true })
            await w.truncate(meta.bytes - 10)
            await w.close()
          } else {
            const h = await fh.createSyncAccessHandle()
            h.truncate(meta.bytes - 10)
            h.flush()
            h.close()
          }
          return
        }
        const c = await caches.open(`bitgpu-cache/${ns}`)
        const dk = `https://bitgpu-cache.invalid/data/${key}`
        if (what === 'meta') return c.delete(`https://bitgpu-cache.invalid/meta/${key}`)
        if (what === 'data') return c.delete(dk)
        const body = await (await c.match(dk)).arrayBuffer()
        await c.put(dk, new Response(body.slice(0, body.byteLength - 10)))
      }
      for (const what of ['short', 'meta', 'data']) {
        await cache.fetchArrayBuffer(url)
        await tamper(what)
        const has = await cache.has(url)
        const [b, n] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(url)))
        check(`a ${what === 'short' ? 'shortened data file' : what === 'meta' ? 'missing meta record' : 'missing data file'} is found: fetched again, right bytes`, !has && n === 1 && (await sha(b)) === a.expect['a.bin'].sha && (await cache.has(url)), `has ${has}, ${n} request(s)`)
      }
      if (B === 'opfs') {
        const left = (await names(await nsDir())).filter((x) => x.startsWith(key))
        check('after the tampering one meta and one data file remain for the URL', left.length === 2, left.join(', '))
        // a meta record that names another file: another key's data (same length claimed), a
        // path out of the directory, a name of the wrong shape; and a fractional byte count
        const other = u('c.bin')
        await cache.fetchArrayBuffer(other)
        const d = await nsDir()
        const okey = await keyOf(other)
        const ometa = JSON.parse(await (await (await d.getFileHandle(`${okey}.json`)).getFile()).text())
        const rewrite = async (f) => {
          const meta = JSON.parse(await (await (await d.getFileHandle(`${key}.json`)).getFile()).text())
          const w = await (await d.getFileHandle(`${key}.json`)).createWritable?.()
          const text = JSON.stringify(f(meta))
          if (w) { await w.write(text); await w.close() } else { const h = await (await d.getFileHandle(`${key}.json`)).createSyncAccessHandle(); h.truncate(0); h.write(new TextEncoder().encode(text), { at: 0 }); h.flush(); h.close() }
        }
        for (const [what, f] of [
          ["another key's data file", (m) => ({ ...m, file: ometa.file, bytes: ometa.bytes })],
          ['a path out of the directory', (m) => ({ ...m, file: `../${m.file}` })],
          ['a name with this key but not <key>-<12 hex>.bin', (m) => ({ ...m, file: `${key}-zzzzzzzzzzzz.bin` })],
          ['a fractional byte count', (m) => ({ ...m, bytes: m.bytes + 0.5 })],
        ]) {
          await cache.fetchArrayBuffer(url)
          await rewrite(f)
          const has = await cache.has(url)
          const [b, n] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(url)))
          const otherOk = (await cache.has(other)) && (await sha(new Uint8Array(await cache.fetchArrayBuffer(other)))) === a.expect['c.bin'].sha
          check(`a meta record naming ${what} counts as absent: removed, fetched again, right bytes; the other entry intact`, !has && n === 1 && (await sha(b)) === a.expect['a.bin'].sha && (await cache.has(url)) && otherOk, `has ${has}, ${n} request(s), other ${otherOk}`)
        }
      }
    }

    // -- concurrent readers --
    {
      const url = u('e.bin')
      let hasDuring = null, rangeDuring = null
      const [bs, n] = await nreq(async () => {
        const p1 = cache.fetchStream(url).then(readAll)
        const p2 = cache.fetchStream(url).then(readAll)
        const p3 = cache.fetchArrayBuffer(url).then((b) => new Uint8Array(b))
        await new Promise((r) => setTimeout(r, 60))
        hasDuring = await cache.has(url)
        rangeDuring = new Uint8Array(await cache.fetchRange(url, 5, 10))
        return Promise.all([p1, p2, p3])
      })
      const shas = await Promise.all(bs.map(sha))
      check('three concurrent reads of an unstored file: all whole and right', shas.every((s) => s === a.expect['e.bin'].sha), `${n} request(s)`)
      check('a read while it downloads never sees the partial file (has() false, range from the network)', hasDuring === false && same(rangeDuring, bs[0].subarray(5, 15)))
      const entries = (await cache.list()).filter((x) => x.url === url)
      const [b4, n4] = await nreq(async () => readAll(await cache.fetchStream(url)))
      check('concurrent reads leave one entry, read without a request afterwards', entries.length === 1 && entries[0].bytes === a.expect['e.bin'].size && n4 === 0 && same(b4, bs[0]), `${entries.length} entr(y/ies), ${n4} request(s)`)
      if (B === 'opfs') {
        const k = await keyOf(url)
        const files = (await names(await nsDir())).filter((x) => x.startsWith(k))
        check('concurrent reads leave one data file and one meta record', files.length === 2, files.join(', '))
      }
      // two cache objects, as two tabs have
      const other = await open()
      const [b5, b6] = await Promise.all([cache.fetchStream(u('f.bin')).then(readAll), other.fetchStream(u('f.bin')).then(readAll)])
      const e5 = (await other.list()).filter((x) => x.url === u('f.bin'))
      check('two cache objects reading one file at once: both whole, one entry', (await sha(b5)) === a.expect['f.bin'].sha && same(b5, b6) && e5.length === 1)
    }

    // -- no Content-Length, 500 then 200, HTML for JSON --
    {
      const [b, n] = await nreq(async () => readAll(await cache.fetchStream(u('nolen.bin'))))
      const [, n2] = await nreq(async () => readAll(await cache.fetchStream(u('nolen.bin'))))
      check('no Content-Length: right bytes, stored, then read without a request', n === 1 && n2 === 0 && (await sha(b)) === a.expect['nolen.bin'].sha, `${n} / ${n2} request(s)`)
      const e = await errOf(cache.fetchArrayBuffer(u('fail500.bin')))
      check('HTTP 500: the read fails with the status, no entry', /HTTP 500/.test(e?.message ?? '') && !(await cache.has(u('fail500.bin'))), say(e))
      const b2 = new Uint8Array(await cache.fetchArrayBuffer(u('fail500.bin')))
      check('then HTTP 200: right bytes, stored', (await sha(b2)) === a.expect['fail500.bin'].sha && (await cache.has(u('fail500.bin'))))
      const e3 = await errOf(cache.fetchJson(u('html.json')))
      check('fetchJson of an HTML answer: a clear error, no entry', /returned HTML/.test(e3?.message ?? '') && !(await cache.has(u('html.json'))), say(e3))
      // a Content-Length of 10^12 over a 7-byte body: the length is a hint, nothing is allocated
      // for it; the short body fails as a network error, nothing stored
      const e4 = await errOf(cache.fetchJson(`${a.base}/lie/${a.run}/x.json`))
      check('a Content-Length of 10^12: no allocation for it, the short body fails as a network error, no entry', !!e4 && e4.name !== 'RangeError' && !/allocat|array buffer|invalid.*length/i.test(e4.message ?? '') && !(await cache.has(`${a.base}/lie/${a.run}/x.json`)), say(e4))
    }

    // -- a write that runs out of quota (stubbed) --
    {
      const url = u('q.bin')
      let restore
      if (B === 'opfs' && !sync) {
        const P = FileSystemWritableFileStream.prototype, orig = P.write
        let seen = 0
        P.write = function (d) {
          const n = d?.byteLength ?? 0
          if (n > 4096 && (seen += n) > 1048576) return Promise.reject(new DOMException('stub quota', 'QuotaExceededError'))
          return orig.call(this, d)
        }
        restore = () => (P.write = orig)
      } else if (B === 'opfs') {
        const P = FileSystemSyncAccessHandle.prototype, orig = P.write
        let seen = 0
        P.write = function (d, o) {
          const n = d?.byteLength ?? 0
          if (n > 4096 && (seen += n) > 1048576) throw new DOMException('stub quota', 'QuotaExceededError')
          return orig.call(this, d, o)
        }
        restore = () => (P.write = orig)
      } else {
        const P = Cache.prototype, orig = P.put
        P.put = async function (req, res) {
          if (!String(req.url ?? req).includes('/data/')) return orig.call(this, req, res)
          const r = res.body.getReader()
          let n = 0
          for (;;) {
            const { done, value } = await r.read()
            if (done) break
            if ((n += value.byteLength) > 1048576) {
              await r.cancel()
              throw new DOMException('stub quota', 'QuotaExceededError')
            }
          }
          throw new DOMException('stub quota', 'QuotaExceededError')
        }
        restore = () => (P.put = orig)
      }
      let b
      try {
        b = await readAll(await cache.fetchStream(url))
      } finally {
        restore()
      }
      check('QuotaExceededError while writing: every byte still delivered from the network', (await sha(b)) === a.expect['q.bin'].sha)
      let leftover = []
      const qk = await keyOf(url)
      if (B === 'opfs') leftover = (await names(await nsDir())).filter((x) => x.startsWith(qk))
      else if (await (await caches.open(`bitgpu-cache/${ns}`)).match(`https://bitgpu-cache.invalid/data/${await keyOf(url)}`)) leftover = ['data entry']
      check('QuotaExceededError: no entry and nothing partial left', !(await cache.has(url)) && leftover.length === 0, leftover.join(', '))
      const [, n] = await nreq(async () => readAll(await cache.fetchStream(url)))
      check('after the quota error the next read stores', n === 1 && (await cache.has(url)))
    }

    // -- another origin --
    {
      const url = u('a.bin', a.xbase)
      const [b, n] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(url)))
      const [b2, n2] = await nreq(async () => new Uint8Array(await cache.fetchArrayBuffer(url)))
      check('another origin with CORS: stored, then read without a request', n === 1 && n2 === 0 && (await sha(b)) === a.expect['a.bin'].sha && same(b, b2), `${n} / ${n2} request(s)`)
      const [r, n3] = await nreq(async () => new Uint8Array(await cache.fetchRange(u('d.bin', a.xbase), 4096, 1000)))
      check('another origin with CORS: a range of an unstored file', n3 === 1 && same(r, D.subarray(4096, 5096)), `${n3} request(s)`)
      const e = await errOf(cache.fetchArrayBuffer(u('a.bin', a.nbase)))
      check('an origin without CORS headers: a clean error, no entry', !!e && !(await cache.has(u('a.bin', a.nbase))), say(e))
      const e2 = await errOf(cache.fetchStream(u('c.bin', a.nbase)))
      check('an origin without CORS headers: fetchStream fails too, no entry', !!e2 && !(await cache.has(u('c.bin', a.nbase))), say(e2))
    }

    // -- list / delete / has / estimate --
    {
      const list = await cache.list()
      const want = ['b.json', 'a.bin', 'c.bin', 'd.bin', 'norange.bin', 'reset.bin', 'g.bin', 'h.bin', 'k.bin', 'l.bin', 'stall.bin', 'e.bin', 'f.bin', 'nolen.bin', 'fail500.bin', 'q.bin'].map((x) => u(x)).concat([u('a.bin', a.xbase)])
      const got = list.map((x) => x.url)
      check('list() names every stored file with its size', want.every((x) => got.includes(x)) && got.length === want.length && list.every((x) => typeof x.storedAt === 'number' && x.bytes > 0), `${got.length} entries`)
      const sizeOk = list.filter((x) => x.url.startsWith(`${a.base}/`)).every((x) => x.bytes === a.expect[x.url.split('/').pop()].size)
      check('list() sizes equal the files\'', sizeOk)
      const est = await cache.estimate()
      const sum = list.reduce((n, x) => n + x.bytes, 0)
      check('estimate(): cached = the namespace\'s bytes, usage/quota numbers, persisted boolean', est.cached === sum && typeof est.usage === 'number' && typeof est.quota === 'number' && typeof est.persisted === 'boolean', JSON.stringify(est))
      check('delete(): true, then false; has() false after', (await cache.delete(u('d.bin'))) === true && (await cache.delete(u('d.bin'))) === false && !(await cache.has(u('d.bin'))))
    }

    // -- namespaces --
    {
      const other = await openModelCache({ backend: want, namespace: `${ns}-b` })
      opened.push(other)
      await other.fetchJson(u('b.json'))
      const appFile = `app-file-${a.run}.txt`
      const appCache = `app-cache-${a.run}`
      let root = null
      try { root = await navigator.storage.getDirectory() } catch { /* no OPFS here */ }
      if (root) {
        const fh = await root.getFileHandle(appFile, { create: true })
        if (FileSystemFileHandle.prototype.createWritable) { const w = await fh.createWritable(); await w.write('app'); await w.close() }
        else { const h = await fh.createSyncAccessHandle(); h.write(new TextEncoder().encode('app'), { at: 0 }); h.flush(); h.close() }
      }
      await (await caches.open(appCache)).put(`${a.base}/app-entry`, new Response('app'))
      await cache.clear()
      check('clear(): the namespace is empty', (await cache.list()).length === 0 && !(await cache.has(u('a.bin'))))
      check('clear(): another namespace keeps its files', (await other.list()).length === 1 && (await other.has(u('b.json'))))
      if (root) {
        const t = await (await (await root.getFileHandle(appFile)).getFile()).text().catch(() => null)
        check('clear(): an unrelated file in the OPFS root is untouched', t === 'app', String(t))
        await root.removeEntry(appFile)
      }
      const hit = await (await caches.open(appCache)).match(`${a.base}/app-entry`)
      check('clear(): an unrelated Cache Storage cache is untouched', hit && (await hit.text()) === 'app')
      await caches.delete(appCache)
      const [, n] = await nreq(async () => cache.fetchArrayBuffer(u('a.bin')))
      check('after clear() a read fetches again', n === 1)
    }
  } catch (e) {
    check('unexpected error', false, String((e && e.stack) || e).slice(0, 600))
  } finally {
    if (sync && saved) Object.defineProperty(FileSystemFileHandle.prototype, 'createWritable', saved)
    for (const c of opened) await c.clear().catch(() => {})
  }

  // -- neither OPFS nor Cache Storage (a private window): backend 'none' --
  if (a.backend === 'auto') {
    const sm = navigator.storage
    const gd = Object.getOwnPropertyDescriptor(sm, 'getDirectory')
    const cd = Object.getOwnPropertyDescriptor(self, 'caches')
    Object.defineProperty(sm, 'getDirectory', { configurable: true, value: () => Promise.reject(new DOMException('stub', 'SecurityError')) })
    Object.defineProperty(self, 'caches', { configurable: true, value: undefined })
    try {
      const c = await openModelCache({ namespace: ns })
      check('none: backend', c.backend === 'none', c.backend)
      const [b1, n1] = await nreq(async () => new Uint8Array(await c.fetchArrayBuffer(u('a.bin'))))
      const [b2, n2] = await nreq(async () => readAll(await c.fetchStream(u('a.bin'))))
      const [r, n3] = await nreq(async () => new Uint8Array(await c.fetchRange(u('a.bin'), 100, 50)))
      const j = await c.fetchJson(u('b.json'))
      check('none: every read goes to the network, right bytes', n1 === 1 && n2 === 1 && n3 === 1 && (await sha(b1)) === a.expect['a.bin'].sha && same(b1, b2) && same(r, b1.subarray(100, 150)) && j.model === 'cache test', `${n1} / ${n2} / ${n3} request(s)`)
      check('none: has / list / delete / clear / estimate', !(await c.has(u('a.bin'))) && (await c.list()).length === 0 && (await c.delete(u('a.bin'))) === false && (await c.clear()) === undefined && (await c.estimate()).cached === 0)
      const e1 = await errOf(openModelCache({ namespace: ns, backend: 'opfs' }))
      const e2 = await errOf(openModelCache({ namespace: ns, backend: 'cache-api' }))
      check('none: asking for a backend by name rejects with the reason', /backend 'opfs' cannot be used/.test(e1?.message ?? '') && /backend 'cache-api' cannot be used/.test(e2?.message ?? ''), `${say(e1)} | ${say(e2)}`)
    } catch (e) {
      check('none: unexpected error', false, String((e && e.stack) || e).slice(0, 400))
    } finally {
      if (gd) Object.defineProperty(sm, 'getDirectory', gd)
      else delete sm.getDirectory
      if (cd) Object.defineProperty(self, 'caches', cd)
      else delete self.caches
    }
    const e = await errOf(openModelCache({ namespace: '../x' }))
    check('a namespace with a path in it is refused', /namespace must be/.test(e?.message ?? ''), say(e))
    check('stubs removed: OPFS and Cache Storage back', typeof self.caches !== 'undefined' && typeof navigator.storage.getDirectory === 'function')
  }
  return rows
}

// Runs in the page: the battery on the main thread, then in a dedicated module worker.
async function storageJob(arg) {
  const battery = (0, eval)('(' + arg.src + ')')
  const rows = []
  for (const backend of ['opfs', 'cache-api', 'auto']) {
    globalThis.__log?.(`main thread, ${backend}`)
    rows.push(...(await battery({ ...arg, backend, run: `${arg.run}-m-${backend}`, label: `[${arg.mode} main ${backend}]` })))
  }
  for (const backend of ['opfs', 'opfs-sync', 'cache-api', 'auto']) {
    globalThis.__log?.(`worker, ${backend}`)
    const w = new Worker('/__worker.js', { type: 'module' })
    const r = await new Promise((resolve) => {
      w.onmessage = (e) => resolve(e.data)
      w.onerror = (e) => resolve([[`[${arg.mode} worker ${backend}] worker failed to start: ${e.message ?? ''}`, false, '']])
      w.postMessage({ src: arg.src, arg: { ...arg, backend, run: `${arg.run}-w-${backend}`, label: `[${arg.mode} worker ${backend}]` } })
    })
    w.terminate()
    rows.push(...r)
  }
  // leave nothing behind in this origin's storage
  try {
    const root = await navigator.storage.getDirectory()
    await root.removeEntry('bitgpu-cache', { recursive: true }).catch(() => {})
  } catch { /* none */ }
  for (const k of await caches.keys()) if (k.startsWith('bitgpu-cache/') || k.startsWith('app-cache-')) await caches.delete(k)
  return rows
}

// ======================================================================================
// The engine part. Runs in the page.
async function engineJob(a) {
  const rows = []
  const check = (name, ok, detail = '') => rows.push([`[engine] ${name}`, !!ok, String(detail)])
  const say = (e) => (e ? `${e.name}: ${String(e.message).slice(0, 120)}` : 'no error')
  const log = (s) => globalThis.__log?.(s)
  const { createEngine } = await import(`${a.base}/dist/index.js`)
  const { openModelCache } = await import(`${a.base}/dist/cache.js`)
  const { createVision } = await import(`${a.base}/dist/vision.js`)
  const { createChat } = await import(`${a.base}/dist/chat.js`)
  const { fromGguf } = await import(`${a.base}/dist/gguf.js`)
  const cnt = async (prefix) => Object.values(await (await fetch(`${a.base}/__counts?prefix=${encodeURIComponent(prefix)}`)).json()).reduce((x, y) => x + y, 0)
  const nreq = async (prefix, fn) => {
    const c0 = await cnt(prefix)
    const v = await fn()
    return [v, (await cnt(prefix)) - c0]
  }
  const eq = (x, y) => x.length === y.length && x.every((v, i) => v === y[i])
  const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
  try {
    for (const backend of ['opfs', 'cache-api']) {
      const cache = await openModelCache({ backend, namespace: `e2e-${backend}` })
      await cache.clear()
      for (const m of a.models) {
        const tag = `${m.tag} ${backend}:`
        const dir = `/examples/${m.dir}`
        const url = `${a.base}${dir}`
        log(`${tag} loading`)
        const plain = await createEngine({ modelUrl: url, tune: false })
        const want = (await plain.generate(m.ids, { maxTokens: m.n })).tokens
        plain.dispose()
        const progress = []
        const load = () => createEngine({ modelUrl: url, tune: false, ...cache, onProgress: (p) => progress.push(p) })
        const [e1, n1] = await nreq(`${dir}/`, load)
        const t1 = (await e1.generate(m.ids, { maxTokens: m.n })).tokens
        e1.dispose()
        const w1 = progress.filter((p) => p.phase === 'weights' && p.total)
        check(`${tag} first load with the cache: requests made, the tokens of an engine without it`, n1 >= 3 && eq(t1, want), `${n1} requests, [${t1.slice(0, 8)}...]`)
        check(`${tag} weights progress with totals on the first load`, w1.length > 0 && w1.at(-1).loaded === w1.at(-1).total, `${w1.length} events, last ${JSON.stringify(w1.at(-1))}`)
        check(`${tag} manifest, aux and weights stored`, (await cache.has(`${url}/manifest.json`)) && (await cache.list()).length >= 3)
        progress.length = 0
        const [e2, n2] = await nreq(`${dir}/`, load)
        const t2 = (await e2.generate(m.ids, { maxTokens: m.n })).tokens
        const w2 = progress.filter((p) => p.phase === 'weights' && p.total)
        check(`${tag} second load: no request for the manifest, aux or weights; the same tokens`, n2 === 0 && eq(t2, want), `${n2} requests`)
        check(`${tag} weights progress with totals on the cached load`, w2.length > 0 && w2.at(-1).loaded === w2.at(-1).total, `${w2.length} events`)
        if (m.known) check(`${tag} tokens equal the committed known-good ids`, eq(t2, m.known.slice(0, t2.length)))
        // a load that fails while it reads the weights (its onProgress throws) must cancel the
        // stream, which lets go of the file's write lock: a later load then stores the file
        {
          const man = await (await fetch(`${url}/manifest.json`)).json()
          const du = `${url}/${man.data_file}`
          await cache.delete(du)
          let thrown = null
          try {
            const bad = await createEngine({ modelUrl: url, tune: false, ...cache, onProgress: (p) => { if (p.phase === 'weights' && p.loaded) throw new Error('fails on purpose') } })
            bad.dispose()
          } catch (e) { thrown = e }
          const held = async () => (await navigator.locks?.query())?.held?.filter((l) => l.name.startsWith('bitgpu/cache/')).length ?? 0
          let waited = 0
          while ((await held()) > 0 && waited < 2000) { await new Promise((r) => setTimeout(r, 20)); waited += 20 }
          // (stored or not depends on whether the whole file had gone through when it failed:
          // in Firefox the synthetic weights can arrive as one chunk, which the cache keeps)
          check(`${tag} an engine load that fails mid-stream: its error, no write lock left`, /fails on purpose/.test(thrown?.message ?? '') && (await held()) === 0, `${say(thrown)}; locks after ${waited} ms; stored ${await cache.has(du)}`)
          await cache.delete(du)
          const e3 = await createEngine({ modelUrl: url, tune: false, ...cache })
          e3.dispose()
          check(`${tag} ... and the next load stores the weights`, await cache.has(du))
        }
        if (m.mmproj) {
          const vu = `${url}/${m.mmproj}`
          const img = { width: 64, height: 48, data: new Uint8Array(64 * 48 * 3).map((_, i) => (i * 37) & 255) }
          const v0 = await createVision(e2, { mmprojUrl: vu })
          const r0 = await v0.encode(img)
          v0.dispose()
          const vp = []
          const [v1, nv1] = await nreq(`${dir}/`, () => createVision(e2, { mmprojUrl: vu, ...cache, onProgress: (l, t) => vp.push([l, t]) }))
          const r1 = await v1.encode(img)
          v1.dispose()
          const vp2 = []
          const [v2, nv2] = await nreq(`${dir}/`, () => createVision(e2, { mmprojUrl: vu, ...cache, onProgress: (l, t) => vp2.push([l, t]) }))
          const r2 = await v2.encode(img)
          v2.dispose()
          const h = async (r) => hex(await crypto.subtle.digest('SHA-256', r.rows))
          check(`${tag} createVision through fetchStream: stored once, then no request; the same rows`, nv1 === 1 && nv2 === 0 && (await h(r1)) === (await h(r0)) && (await h(r2)) === (await h(r0)), `${nv1} / ${nv2} requests`)
          check(`${tag} vision progress has the file's total (cached and not)`, vp.length > 0 && vp.at(-1)[1] > 0 && vp2.at(-1)?.[1] === vp.at(-1)[1], `${JSON.stringify(vp.at(-1))} / ${JSON.stringify(vp2.at(-1))}`)
          // the same for a vision load that fails while it reads
          await cache.delete(vu)
          let vthrown = null
          try { (await createVision(e2, { mmprojUrl: vu, ...cache, onProgress: () => { throw new Error('fails on purpose') } })).dispose() } catch (e) { vthrown = e }
          const vheld = async () => (await navigator.locks?.query())?.held?.filter((l) => l.name.startsWith('bitgpu/cache/')).length ?? 0
          let vwaited = 0
          while ((await vheld()) > 0 && vwaited < 2000) { await new Promise((r) => setTimeout(r, 20)); vwaited += 20 }
          const vlocks = await vheld()
          const v3 = await createVision(e2, { mmprojUrl: vu, ...cache })
          v3.dispose()
          // the cache commits before it hands out the last byte: stored once the load is done
          const stored = await cache.has(vu)
          check(`${tag} a vision load that fails mid-stream lets go of the file: no write lock left, the next load stores it`, /fails on purpose/.test(vthrown?.message ?? '') && vlocks === 0 && stored, `${say(vthrown)}; ${vlocks} lock(s) after ${vwaited} ms`)
        }
        if (m.gguf) {
          const gu = `${url}/${m.gguf}`
          const ref = await fromGguf(gu)
          const [g, ng] = await nreq(`${dir}/`, () => fromGguf(gu, { ...cache }))
          check(`${tag} fromGguf through fetchRange on the stored weights: no request, the same manifest`, ng === 0 && JSON.stringify(g.manifest) === JSON.stringify(ref.manifest), `${ng} requests`)
        }
        if (m.tok) {
          const tu = { tokenizerJsonUrl: `${url}/tokenizer.json`, tokenizerConfigUrl: `${url}/tokenizer_config.json` }
          const [c1, nc1] = await nreq(`${dir}/`, () => createChat(e2, { ...tu, ...cache }))
          const [c2, nc2] = await nreq(`${dir}/`, () => createChat(e2, { ...tu, ...cache }))
          const msgs = [{ role: 'user', content: 'What is the capital of France?' }]
          const r1 = await c1.send(msgs, { maxTokens: 8 })
          const r2 = await c2.send(msgs, { maxTokens: 8 })
          check(`${tag} createChat through fetchJson: stored once, then no request; the same reply`, nc1 === 2 && nc2 === 0 && r1.text === r2.text, `${nc1} / ${nc2} requests, ${JSON.stringify(r1.text)}`)
        }
        e2.dispose()
      }
      await cache.clear()
    }
  } catch (e) {
    check('unexpected error', false, String((e && e.stack) || e).slice(0, 800))
  }
  try { await (await navigator.storage.getDirectory()).removeEntry('bitgpu-cache', { recursive: true }) } catch { /* none */ }
  for (const k of await caches.keys()) if (k.startsWith('bitgpu-cache/')) await caches.delete(k)
  return rows
}

// ======================================================================================
// --measure: the 1.7B's weights, timed. Runs in the page.
async function measureJob(a) {
  const out = []
  const log = (s) => globalThis.__log?.(s)
  const { createEngine } = await import(`${a.base}/dist/index.js`)
  const { openModelCache } = await import(`${a.base}/dist/cache.js`)
  const url = `${a.base}/examples/model-1.7b-gguf`
  const data = `${url}/Bonsai-1.7B-Q1_0.gguf`
  let heap = 0
  const mem = () => performance.memory?.usedJSHeapSize ?? 0
  const sampler = setInterval(() => (heap = Math.max(heap, mem())), 20)
  const drain = async (s) => { const r = s.getReader(); let n = 0; for (;;) { const { done, value } = await r.read(); if (done) return n; n += value.byteLength } }
  const timed = async (label, fn) => {
    globalThis.gc?.()
    await new Promise((r) => setTimeout(r, 500))
    heap = mem()
    const h0 = heap
    log(`MARK ${label}`)
    await new Promise((r) => setTimeout(r, 300))
    const t0 = performance.now()
    const v = await fn()
    const ms = performance.now() - t0
    out.push({ label, ms: Math.round(ms), heapPeakMB: +((heap - h0) / 1048576).toFixed(1), heapStartMB: +(h0 / 1048576).toFixed(1) })
    log(`${label}: ${Math.round(ms)} ms, JS heap peak +${((heap - h0) / 1048576).toFixed(1)} MB`)
    return v
  }
  // what a read keeps alive (as opposed to garbage not yet collected): the JS heap right after a
  // forced collection every 16 chunks, the largest such value over the read (Chrome with --expose-gc)
  const retained = async (label, s) => {
    const r = s.getReader()
    let k = 0, most = 0, n = 0
    globalThis.gc?.()
    const h0 = mem()
    for (;;) {
      const { done, value } = await r.read()
      if (done) break
      n += value.byteLength
      if (++k % 16 === 0 && globalThis.gc) { globalThis.gc(); most = Math.max(most, mem() - h0) }
    }
    out.push({ label: `${label}: JS heap kept alive during the read (after forced GCs)`, ms: 0, retainedMB: +(most / 1048576).toFixed(1), bytes: n })
  }
  for (const backend of ['opfs', 'cache-api']) {
    const cache = await openModelCache({ backend, namespace: `measure-${backend}` })
    await cache.clear()
    if (globalThis.gc) {
      await retained(`${backend}: no cache`, (await fetch(data)).body)
      await retained(`${backend}: first visit`, await cache.fetchStream(data))
      await retained(`${backend}: from storage`, await cache.fetchStream(data))
      await cache.clear()
    }
    await timed(`${backend}: weights read, no cache (network)`, async () => drain((await fetch(data)).body))
    await timed(`${backend}: weights read, first visit (network + written to storage)`, async () => drain(await cache.fetchStream(data)))
    await timed(`${backend}: weights read, from storage`, async () => drain(await cache.fetchStream(data)))
    await cache.clear()
    const load = async (o) => { const e = await createEngine({ modelUrl: url, tune: false, ...o }); e.dispose() }
    await timed(`${backend}: createEngine, no cache`, () => load({}))
    await timed(`${backend}: createEngine, first visit with the cache`, () => load({ ...cache }))
    await timed(`${backend}: createEngine, from the cache`, () => load({ ...cache }))
    await timed(`${backend}: createEngine, no cache (again)`, () => load({}))
    await cache.clear()
  }
  clearInterval(sampler)
  try { await (await navigator.storage.getDirectory()).removeEntry('bitgpu-cache', { recursive: true }) } catch { /* none */ }
  for (const k of await caches.keys()) if (k.startsWith('bitgpu-cache/')) await caches.delete(k)
  return out
}

// ======================================================================================
let failed = 0
const report = (rows) => {
  for (const [name, ok, detail] of rows) {
    console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
    if (!ok) failed++
  }
}
let runSeq = 0
console.log(`bitgpu/cache gate in ${BROWSER}`)
if (STORAGE) {
  // COEP credentialless is not implemented everywhere (Safari 27.2 isolates under require-corp
  // only). A control page with no bitgpu code, served with COOP same-origin + COEP
  // credentialless, says what this browser does. Chrome and Firefox must isolate it. Where the
  // browser does not, the storage checks of that mode all run, and only the expectation that
  // the page is isolated is replaced by the control page's answer, with a SKIP line saying so.
  const ctlSrv = await serveRepo({ pages: { '/': blankPage('credentialless control') }, isolate: 'credentialless' })
  const control = await runInBrowser(ctlSrv, async () => ({ isolated: self.crossOriginIsolated, ua: navigator.userAgent }), null, { timeoutMs: 120000 })
  ctlSrv.close()
  const credIsolates = control?.isolated === true
  if (control?.err) { console.log(`  [FAIL] the credentialless control page failed: ${control.err}`); failed++ }
  else if (BROWSER !== 'safari' || credIsolates) report([[`control page (no bitgpu code) under COOP same-origin + COEP credentialless is cross-origin isolated in ${BROWSER}`, credIsolates, `crossOriginIsolated ${control.isolated}`]])
  for (const mode of ['plain', 'require-corp', 'credentialless']) {
    const srv = await serveMain(mode === 'plain' ? false : mode)
    const asControl = mode === 'credentialless' && BROWSER === 'safari' && control && !control.err && !credIsolates
    const arg = { src: battery.toString(), mod: `${srv.base}/dist/cache.js`, base: srv.base, xbase: xsrv.base, nbase: nsrv.base, expect, isolated: asControl ? false : mode !== 'plain', isolatedAsControl: asControl, mode, run: `r${++runSeq}${Date.now().toString(36)}` }
    console.log(`-- storage, ${mode === 'plain' ? 'not isolated' : `COOP same-origin + COEP ${mode}`}`)
    if (asControl) console.log(`  SKIP: ${BROWSER} (${/Version\/[\d.]+/.exec(control.ua)?.[0] ?? control.ua}) does not cross-origin isolate a page under COEP credentialless (the control page with no bitgpu code reports crossOriginIsolated false), so this mode's "crossOriginIsolated is true" expectation is skipped and each battery checks the control page's value instead; every storage check below runs`)
    const out = await runInBrowser(srv, storageJob, arg, { timeoutMs: 10 * 60000 })
    srv.close()
    if (out?.err) { console.log(`  [FAIL] the page failed: ${out.err}`); failed++ } else report(out)
  }
}
const staged17 = existsSync(join(REPO, 'examples', 'model-1.7b-gguf', 'manifest.json'))
if (ENGINE) {
  if (!existsSync(join(REPO, 'examples', 'model-synth-qwen35', 'manifest.json'))) { console.log('stage the synthetic model first: python3 tools/gen-synth-qwen35.py'); process.exit(1) }
  const synthIds = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-synth-qwen35', 'params.json'), 'utf8')).ids
  const models = [{ tag: 'synthetic hybrid', dir: 'model-synth-qwen35', ids: synthIds.slice(0, 8), n: 6, mmproj: 'mmproj-synth.gguf' }]
  if (staged17) {
    const p = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-1.7b-gguf', 'params.json'), 'utf8'))
    const tok = existsSync(join(REPO, 'examples', 'model-1.7b-gguf', 'tokenizer.json'))
    models.push({ tag: '1.7B', dir: 'model-1.7b-gguf', ids: p.ids, n: 16, known: p.known_good, gguf: 'Bonsai-1.7B-Q1_0.gguf', tok })
  } else console.log('  (examples/model-1.7b-gguf not staged: the 1.7B part is skipped)')
  const srv = await serveMain('require-corp')
  console.log('-- engine (COOP same-origin + COEP require-corp)')
  const out = await runInBrowser(srv, engineJob, { base: srv.base, models }, { timeoutMs: 20 * 60000 })
  srv.close()
  if (out?.err) { console.log(`  [FAIL] the page failed: ${out.err}`); failed++ } else report(out)
}
if (MEASURE) {
  if (!staged17) { console.log('--measure needs examples/model-1.7b-gguf'); process.exit(1) }
  const srv = await serveMain(false)
  // the renderer's resident memory, sampled from outside (Chrome started by the harness only)
  let rss = { peak: 0, base: 0 }
  const rssNow = () => {
    try {
      const ps = execFileSync('ps', ['-axo', 'rss=,command='], { encoding: 'utf8', maxBuffer: 64 << 20 })
      let kb = 0
      for (const line of ps.split('\n')) if (line.includes('--type=renderer') && line.includes('playwright')) kb = Math.max(kb, Number(line.trim().split(/\s+/)[0]))
      return kb * 1024
    } catch { return 0 }
  }
  // the page logs 'MARK <label>' before each timed step; the renderer's memory is attributed to
  // the step that runs (its start value is sampled after the mark, before the step begins)
  const marks = []
  const log0 = console.log
  console.log = (...xs) => {
    const m = xs[0] === '  [page]' && /^MARK (.*)$/.exec(String(xs[1]))
    if (m) marks.push({ label: m[1], start: rssNow(), peak: 0 })
    else log0(...xs)
  }
  const timer = setInterval(() => { const r = rssNow(); rss.peak = Math.max(rss.peak, r); if (marks.length) marks.at(-1).peak = Math.max(marks.at(-1).peak, r) }, 50)
  console.log('-- measure (1.7B weights, 248 MB)')
  const out = await runInBrowser(srv, measureJob, { base: srv.base }, { timeoutMs: 20 * 60000 })
  clearInterval(timer)
  console.log = log0
  srv.close()
  if (out?.err) { console.log(`  [FAIL] ${out.err}`); failed++ } else {
    const mb = (b) => (b / 1048576).toFixed(0)
    for (const r of out) {
      if (r.retainedMB !== undefined) { console.log(`  ${r.label}: at most ${r.retainedMB} MB (${mb(r.bytes)} MB read)`); continue }
      const m = marks.find((x) => x.label === r.label)
      console.log(`  ${r.label}: ${r.ms} ms${BROWSER === 'chrome' ? `, JS heap peak +${r.heapPeakMB} MB over ${r.heapStartMB} MB; renderer resident ${m ? `${mb(m.start)} MB at the start, peak ${mb(Math.max(m.peak, m.start))} MB` : 'not sampled'}` : ''}`)
    }
    if (BROWSER === 'chrome') console.log(`  renderer resident memory peak over the whole run: ${mb(rss.peak)} MB`)
  }
}
xsrv.close()
nsrv.close()
console.log(failed ? `\nCACHE GATE: ${failed} FAILED` : '\nCACHE GATE: PASS')
process.exit(failed ? 1 : 0)
