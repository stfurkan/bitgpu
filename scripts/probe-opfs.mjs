// What a browser offers for storing model files, as bitgpu/cache uses it: the origin-private file
// system (OPFS), Cache Storage, Web Locks and the storage estimate. Runs the same probe on the
// main thread and in a dedicated module worker, on a page without cross-origin isolation and on
// one with it (COOP same-origin + COEP require-corp), in the browser BROWSER names:
//
//   node scripts/probe-opfs.mjs                     Chrome (default)
//   BROWSER=firefox node scripts/probe-opfs.mjs     the installed Firefox (a tab is opened)
//   BROWSER=safari node scripts/probe-opfs.mjs      Safari through safaridriver
//
// Per context it reports: navigator.storage.getDirectory (and the error a call gives),
// FileSystemFileHandle.createWritable, whether a written file stays unchanged until close()
// (atomic commit) and whether abort() discards the writes, createSyncAccessHandle (workers only
// by spec), FileSystemHandle.move, Cache Storage (open, put, match), navigator.locks,
// storage.estimate, persisted / persist(), and crossOriginIsolated. Every file and cache it
// creates is removed again. Prints one JSON object per context and a summary table.
import { blankPage, browserName, runInBrowser, serveRepo } from './lib/harness.mjs'

// Runs in a page or in a worker (no DOM use). Returns a plain object.
async function probe() {
  const out = { context: typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope ? 'worker' : 'main', crossOriginIsolated: self.crossOriginIsolated === true, secure: self.isSecureContext === true }
  const err = (e) => `${e?.name ?? 'Error'}: ${String(e?.message ?? e).slice(0, 160)}`
  const tag = Math.random().toString(16).slice(2, 10)
  out.getDirectory = typeof navigator.storage?.getDirectory === 'function'
  out.createWritable = typeof FileSystemFileHandle !== 'undefined' && 'createWritable' in FileSystemFileHandle.prototype
  out.createSyncAccessHandle = typeof FileSystemFileHandle !== 'undefined' && 'createSyncAccessHandle' in FileSystemFileHandle.prototype
  out.move = (typeof FileSystemHandle !== 'undefined' && 'move' in FileSystemHandle.prototype) || (typeof FileSystemFileHandle !== 'undefined' && 'move' in FileSystemFileHandle.prototype)
  out.locks = typeof navigator.locks?.request === 'function'
  const text = async (fh) => new TextDecoder().decode(await (await fh.getFile()).arrayBuffer())
  if (out.getDirectory) {
    let root
    try {
      root = await navigator.storage.getDirectory()
      out.getDirectoryCall = 'ok'
    } catch (e) {
      out.getDirectoryCall = err(e)
    }
    if (root) {
      const dir = await root.getDirectoryHandle(`bitgpu-probe-${tag}`, { create: true })
      try {
        if (out.createWritable) {
          // close() commits: before it the file reads as before (empty, then 'abc')
          const fh = await dir.getFileHandle('w', { create: true })
          try {
            const w = await fh.createWritable()
            await w.write(new TextEncoder().encode('abc'))
            const before = (await fh.getFile()).size
            await w.close()
            const after = await text(fh)
            const w2 = await fh.createWritable()
            await w2.write(new TextEncoder().encode('xyz12'))
            const before2 = await text(fh)
            await w2.close()
            const after2 = await text(fh)
            out.writableCommitsOnClose = before === 0 && after === 'abc' && before2 === 'abc' && after2 === 'xyz12'
            out.writableDetail = `size before close ${before}, after '${after}'; rewrite: before close '${before2}', after '${after2}'`
            const w3 = await fh.createWritable()
            await w3.write(new TextEncoder().encode('discard me'))
            await w3.abort()
            const afterAbort = await text(fh)
            out.writableAbortDiscards = afterAbort === 'xyz12'
            out.writableAbortDetail = `after abort '${afterAbort}'`
            // a write that throws mid-way (a closed stream) must leave the old content
            out.writableWorks = true
          } catch (e) {
            out.writableWorks = err(e)
          }
        }
        if (out.createSyncAccessHandle) {
          const fh = await dir.getFileHandle('s', { create: true })
          try {
            const h = await fh.createSyncAccessHandle()
            const n = h.write(new TextEncoder().encode('sync!'), { at: 0 })
            h.flush()
            const size = h.getSize()
            h.close()
            out.syncAccessHandle = n === 5 && size === 5 ? 'ok' : `wrote ${n}, size ${size}`
          } catch (e) {
            out.syncAccessHandle = err(e)
          }
        }
        if (out.move) {
          try {
            const fh = await dir.getFileHandle('m1', { create: true })
            await fh.move('m2')
            await dir.getFileHandle('m2')
            out.moveWorks = 'ok'
          } catch (e) {
            out.moveWorks = err(e)
          }
        }
      } finally {
        await root.removeEntry(`bitgpu-probe-${tag}`, { recursive: true }).catch((e) => (out.cleanup = err(e)))
      }
    }
  }
  out.caches = typeof caches !== 'undefined'
  if (out.caches) {
    const name = `bitgpu-probe-${tag}`
    try {
      const c = await caches.open(name)
      await c.put('https://bitgpu-cache.invalid/probe', new Response(new Uint8Array([1, 2, 3])))
      const hit = await c.match('https://bitgpu-cache.invalid/probe')
      const size = hit ? (await hit.arrayBuffer()).byteLength : -1
      out.cachesWork = size === 3 ? 'ok' : `match gave ${size} bytes`
    } catch (e) {
      out.cachesWork = err(e)
    } finally {
      await caches.delete(name).catch(() => {})
    }
  }
  try {
    const est = await navigator.storage?.estimate?.()
    out.estimate = est ? { usage: est.usage ?? null, quota: est.quota ?? null } : 'missing'
  } catch (e) {
    out.estimate = err(e)
  }
  try {
    out.persisted = typeof navigator.storage?.persisted === 'function' ? await navigator.storage.persisted() : 'missing'
  } catch (e) {
    out.persisted = err(e)
  }
  out.persist = typeof navigator.storage?.persist === 'function' ? 'function' : 'missing'
  return out
}

// A module worker that runs a function sent as source and posts its result back.
const WORKER = `self.onmessage = async (e) => {
  try { self.postMessage(await (0, eval)('(' + e.data.src + ')')(e.data.arg)) }
  catch (err) { self.postMessage({ err: String((err && err.stack) || err) }) }
}`

// Runs in the page: the probe here, then in a dedicated module worker.
async function job({ src }) {
  const main = await (0, eval)('(' + src + ')')()
  let worker
  try {
    const w = new Worker('/__probe-worker.js', { type: 'module' })
    worker = await new Promise((resolve) => {
      const t = setTimeout(() => resolve({ err: 'worker gave no answer in 20 s' }), 20000)
      w.onmessage = (e) => { clearTimeout(t); resolve(e.data) }
      w.onerror = (e) => { clearTimeout(t); resolve({ err: `worker error: ${e.message ?? 'script did not load'}` }) }
      w.postMessage({ src })
    })
    w.terminate()
  } catch (e) {
    worker = { err: String(e) }
  }
  return { ua: navigator.userAgent, main, worker }
}

const rows = []
for (const isolate of [false, 'require-corp']) {
  const srv = await serveRepo({ pages: { '/': blankPage('opfs probe'), '/__probe-worker.js': { type: 'text/javascript', body: WORKER } }, isolate })
  const r = await runInBrowser(srv, job, { src: probe.toString() }, { timeoutMs: 120000 })
  srv.close()
  const label = isolate ? `COOP+COEP ${isolate}` : 'not isolated'
  if (r.err) {
    console.log(`${label}: ${r.err}`)
    rows.push({ label, err: r.err })
    continue
  }
  console.log(`== ${browserName()} (${r.ua}), ${label}`)
  console.log('main:  ', JSON.stringify(r.main))
  console.log('worker:', JSON.stringify(r.worker))
  rows.push({ label, main: r.main, worker: r.worker })
}

const keys = ['crossOriginIsolated', 'getDirectory', 'getDirectoryCall', 'createWritable', 'writableCommitsOnClose', 'writableAbortDiscards', 'createSyncAccessHandle', 'syncAccessHandle', 'move', 'moveWorks', 'caches', 'cachesWork', 'locks', 'persisted', 'persist']
console.log(`\nsummary (${browserName()})`)
console.log(['', ...rows.flatMap((r) => [`${r.label} main`, `${r.label} worker`])].join(' | '))
for (const k of keys) console.log([k, ...rows.flatMap((r) => [r.main?.[k] ?? r.err ?? '-', r.worker?.[k] ?? r.worker?.err ?? '-'])].map(String).join(' | '))
console.log(['estimate', ...rows.flatMap((r) => [JSON.stringify(r.main?.estimate ?? '-'), JSON.stringify(r.worker?.estimate ?? '-')])].join(' | '))
