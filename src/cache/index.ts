// bitgpu/cache: model files kept in the browser's storage, so a model downloads once.
//
//   import { openModelCache } from 'bitgpu/cache'
//   const cache = await openModelCache()                       // OPFS, else Cache Storage, else none
//   const engine = await createEngine({ ...urls, ...cache })   // fetchJson / fetchArrayBuffer / fetchStream
//   const chat = await createChat(engine, { ...tokenizerUrls, ...cache })
//
// The four read functions have the signatures of the fetch overrides that createEngine,
// createChat (fetchJson), createVision (fetchStream) and fromGguf (fetchRange) take, and are
// bound, so the cache object (or `cache.fetchers`) can be spread into those options. A file that
// is not stored yet is fetched with plain CORS-mode `fetch` and written to storage while the
// caller reads it, chunk by chunk (the weights never sit whole in memory); it is stored only if
// the whole body arrived. A range read of a file that is not stored goes to the network and
// stores nothing. See docs/cache.md.
//
// Pure browser I/O: no engine code, no GPU. Works on the main thread and in a dedicated worker.
import { fetchOk, fetchRange as netRange, withLength } from '../fetch'
import { openCacheApi, openOpfs, type Hit, type Store, type Writer } from './store'

const WHO = 'bitgpu/cache'

/** A read in progress or finished: `cached` is true when the bytes come from storage. `total` is
 *  0 when it is not known (a server that sends no length). */
export interface CacheProgress {
  url: string
  loaded: number
  total: number
  cached: boolean
}

/** One stored file. */
export interface CacheEntry {
  url: string
  bytes: number
  /** When it was stored (milliseconds since the epoch). */
  storedAt: number
}

/** Storage figures: the origin's `usage` and `quota` from `navigator.storage.estimate()` (0 where
 *  that is missing), whether the origin's storage is persistent, and the bytes this cache's
 *  namespace holds. */
export interface CacheEstimate {
  usage: number
  quota: number
  persisted: boolean
  cached: number
}

/** The four read functions, with the signatures of the engine's, chat's, vision's and gguf's
 *  fetch overrides. Bound: they can be passed around on their own. */
export interface CacheFetchers {
  readonly fetchJson: (url: string) => Promise<unknown>
  readonly fetchArrayBuffer: (url: string) => Promise<ArrayBuffer>
  readonly fetchStream: (url: string) => Promise<ReadableStream<Uint8Array>>
  readonly fetchRange: (url: string, off: number, len: number) => Promise<ArrayBuffer>
}

export interface ModelCacheOptions {
  /** Keeps this app's models apart from other caches of the same origin: OPFS directory
   *  `bitgpu-cache/<namespace>/`, Cache Storage cache `bitgpu-cache/<namespace>`. 1 to 64 of
   *  `A-Z a-z 0-9 . _ -`, starting with a letter or digit. Default `'default'`. */
  namespace?: string
  /** `'auto'` (default): OPFS where files can be written there, else Cache Storage, else none
   *  (reads go to the network and nothing is stored; never an error). `'opfs'` or `'cache-api'`
   *  use that one and reject when it is not usable here. */
  backend?: 'auto' | 'opfs' | 'cache-api'
  /** Ask for persistent storage (`navigator.storage.persist()`, main thread only), so the
   *  browser does not evict the files under storage pressure. The answer is in `estimate()`. */
  persist?: boolean
  /** Called for every chunk read, from the network or from storage. */
  onProgress?: (p: CacheProgress) => void
  /** Aborts every read of this cache in flight and every later one; a download it stops is not
   *  stored. */
  signal?: AbortSignal
}

/** What {@link openModelCache} returns. */
export interface ModelCache extends CacheFetchers {
  /** Where files are stored: `'none'` = nowhere (every read goes to the network). */
  readonly backend: 'opfs' | 'cache-api' | 'none'
  /** The four read functions on their own object, to spread when the other members are not
   *  wanted in an options object. */
  readonly fetchers: CacheFetchers
  /** Whether the URL is stored, whole. */
  has(url: string): Promise<boolean>
  /** Every stored file of this namespace. */
  list(): Promise<CacheEntry[]>
  /** Removes the URL's file; true when it was stored. */
  delete(url: string): Promise<boolean>
  /** Removes every file of this namespace (and nothing else). */
  clear(): Promise<void>
  estimate(): Promise<CacheEstimate>
}

const NAMESPACE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/

/** Opens the cache (see {@link ModelCacheOptions}). Rejects only for a bad namespace, an
 *  aborted signal, or a backend asked for by name that cannot be used here. */
export async function openModelCache(o: ModelCacheOptions = {}): Promise<ModelCache> {
  o.signal?.throwIfAborted()
  const ns = o.namespace ?? 'default'
  if (!NAMESPACE.test(ns) || ns === '.' || ns === '..')
    throw new Error(`${WHO}: namespace must be 1 to 64 of A-Z a-z 0-9 . _ - starting with a letter or digit (got ${JSON.stringify(ns)})`)
  const want = o.backend ?? 'auto'
  if (want !== 'auto' && want !== 'opfs' && want !== 'cache-api') throw new Error(`${WHO}: backend must be 'auto', 'opfs' or 'cache-api' (got ${JSON.stringify(want)})`)
  if (o.persist) await (typeof navigator !== 'undefined' ? navigator.storage?.persist?.() : undefined)?.catch(() => false)
  let store: Store | null = null
  const why: string[] = []
  if (want !== 'cache-api') {
    try {
      store = await openOpfs(ns)
    } catch (e) {
      why.push(`OPFS: ${msg(e)}`)
    }
  }
  if (!store && want !== 'opfs') {
    try {
      store = await openCacheApi(ns)
    } catch (e) {
      why.push(`Cache Storage: ${msg(e)}`)
    }
  }
  if (!store && want !== 'auto') throw new Error(`${WHO}: backend '${want}' cannot be used here (${why.join('; ')})`)
  return new Cache(store, ns, o)
}

const msg = (e: unknown): string => (e instanceof Error || e instanceof DOMException ? `${e.name}: ${e.message}` : String(e))

const hex = (b: ArrayBuffer): string => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
/** The storage key of a URL: SHA-256 of it, in hex. */
const keyOf = async (url: string): Promise<string> => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(url)))

/** The byte length the server announced, 0 when unknown. A body the browser decodes (a
 *  content-encoding it can see) is longer than the announced length, which then says nothing. */
function announced(res: Response): number {
  const ce = res.headers.get('content-encoding')
  if (ce && ce !== 'identity') return 0
  return Number(res.headers.get('content-length') ?? 0) || 0
}

/** Keys being written in this context, where Web Locks are missing. */
const writing = new Set<string>()

/** Takes the write lock of a key, or returns null when another reader (this context or another
 *  tab or worker of the origin) is writing it: that reader then reads from the network without
 *  storing, so it never waits for the other download and never sees its partial file. */
function lock(name: string): Promise<(() => void) | null> {
  const once = (f: () => void): (() => void) => {
    let done = false
    return () => {
      if (done) return
      done = true
      f()
    }
  }
  const locks = typeof navigator !== 'undefined' ? navigator.locks : undefined
  if (typeof locks?.request === 'function') {
    return new Promise((resolve) => {
      locks
        .request(name, { ifAvailable: true }, (l) => {
          if (!l) return resolve(null)
          return new Promise<void>((release) => resolve(once(release)))
        })
        .catch(() => resolve(null))
    })
  }
  if (writing.has(name)) return Promise.resolve(null)
  writing.add(name)
  return Promise.resolve(once(() => writing.delete(name)))
}

/** The announced length is a hint: the first allocation takes at most this, and grows as bytes
 *  arrive, so a wrong or hostile Content-Length cannot throw or commit memory up front. */
const READ_ALL_FIRST = 16 << 20

async function readAll(stream: ReadableStream<Uint8Array>, total: number): Promise<ArrayBuffer> {
  const reader = stream.getReader()
  let out = new Uint8Array(Number.isSafeInteger(total) && total > 0 ? Math.min(total, READ_ALL_FIRST) : 0)
  let n = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (n + value.byteLength > out.byteLength) {
      const g = new Uint8Array(Math.max(n + value.byteLength, out.byteLength * 2))
      g.set(out.subarray(0, n))
      out = g
    }
    out.set(value, n)
    n += value.byteLength
  }
  return n === out.byteLength ? out.buffer : out.buffer.slice(0, n)
}

class Cache implements ModelCache {
  readonly backend: 'opfs' | 'cache-api' | 'none'
  readonly #store: Store | null
  readonly #ns: string
  readonly #o: ModelCacheOptions

  constructor(store: Store | null, ns: string, o: ModelCacheOptions) {
    this.backend = store?.kind ?? 'none'
    this.#store = store
    this.#ns = ns
    this.#o = o
  }

  readonly fetchJson = async (url: string): Promise<unknown> => {
    const text = new TextDecoder().decode(await this.#bytes(url, true))
    try {
      return JSON.parse(text)
    } catch (e) {
      await this.delete(url).catch(() => false)
      throw new Error(`${WHO}: ${url} is not valid JSON (${msg(e)})`)
    }
  }

  readonly fetchArrayBuffer = (url: string): Promise<ArrayBuffer> => this.#bytes(url, false)

  readonly fetchStream = async (url: string): Promise<ReadableStream<Uint8Array>> => (await this.#open(url, false)).stream

  readonly fetchRange = async (url: string, off: number, len: number): Promise<ArrayBuffer> => {
    this.#check()
    const hit = await this.#hit(url)
    if (hit) {
      const out = await hit.slice(off, len)
      this.#check()
      return out
    }
    return netRange(url, off, len, WHO, this.#o.signal ? { signal: this.#o.signal } : {})
  }

  get fetchers(): CacheFetchers {
    return { fetchJson: this.fetchJson, fetchArrayBuffer: this.fetchArrayBuffer, fetchStream: this.fetchStream, fetchRange: this.fetchRange }
  }

  async has(url: string): Promise<boolean> {
    return !!(await this.#hit(url))
  }

  async list(): Promise<CacheEntry[]> {
    if (!this.#store) return []
    return (await this.#store.entries()).map((m) => ({ url: m.url, bytes: m.bytes, storedAt: m.storedAt })).sort((a, b) => a.storedAt - b.storedAt)
  }

  async delete(url: string): Promise<boolean> {
    if (!this.#store) return false
    return this.#store.remove(await keyOf(url))
  }

  async clear(): Promise<void> {
    await this.#store?.clear()
  }

  async estimate(): Promise<CacheEstimate> {
    const storage = typeof navigator !== 'undefined' ? navigator.storage : undefined
    let usage = 0,
      quota = 0,
      persisted = false
    try {
      const e = await storage?.estimate?.()
      usage = e?.usage ?? 0
      quota = e?.quota ?? 0
    } catch {
      /* not available here */
    }
    try {
      persisted = (await storage?.persisted?.()) ?? false
    } catch {
      /* not available here */
    }
    const cached = (await this.list()).reduce((n, e) => n + e.bytes, 0)
    return { usage, quota, persisted, cached }
  }

  #check(): void {
    this.#o.signal?.throwIfAborted()
  }

  /** The URL's valid entry, or null (storage errors count as not stored). */
  async #hit(url: string, key?: string): Promise<Hit | null> {
    if (!this.#store) return null
    try {
      const hit = await this.#store.get(key ?? (await keyOf(url)))
      return hit && hit.meta.url === url ? hit : null
    } catch {
      return null
    }
  }

  async #bytes(url: string, json: boolean): Promise<ArrayBuffer> {
    const { stream, total } = await this.#open(url, json)
    return readAll(stream, total)
  }

  /** The URL's bytes as a stream: from storage when stored, else from the network (stored
   *  while it is read, when this reader holds the key's write lock). */
  async #open(url: string, json: boolean): Promise<{ stream: ReadableStream<Uint8Array>; total: number }> {
    this.#check()
    if (!this.#store) return this.#download(url, await this.#fetch(url, json), null, null)
    const key = await keyOf(url)
    const hit = await this.#hit(url, key)
    if (hit) return this.#serve(url, hit, key)
    const release = await lock(`${WHO}/${this.#ns}/${key}`)
    try {
      if (release) {
        const again = await this.#hit(url, key) // stored by another reader before the lock came free
        if (again) {
          release()
          return this.#serve(url, again, key)
        }
      }
      const res = await this.#fetch(url, json)
      let writer: Writer | null = null
      if (release) {
        try {
          writer = await this.#store.writer(key, url, announced(res))
        } catch (e) {
          notStored(url, e)
        }
      }
      return this.#download(url, res, writer, release, key)
    } catch (e) {
      release?.()
      throw e
    }
  }

  async #fetch(url: string, json: boolean): Promise<Response> {
    const res = await fetchOk(url, WHO, this.#o.signal ? { signal: this.#o.signal } : undefined)
    if (json && (res.headers.get('content-type') ?? '').includes('text/html')) {
      await res.body?.cancel().catch(() => {})
      throw new Error(`${WHO}: ${url} returned HTML, not JSON (a SPA fallback is probably serving index.html for missing model files)`)
    }
    return res
  }

  /** A stored file, read chunk by chunk. If it ends at another length than its meta records
   *  (changed behind the cache's back while being read), the read fails and the entry is removed. */
  #serve(url: string, hit: Hit, key: string): { stream: ReadableStream<Uint8Array>; total: number } {
    const total = hit.meta.bytes
    let src: ReadableStreamDefaultReader<Uint8Array> | null = null
    const signal = this.#o.signal
    const onProgress = this.#o.onProgress
    const store = this.#store!
    let loaded = 0
    const stream = new ReadableStream<Uint8Array>(
      {
        pull: async (c) => {
          try {
            signal?.throwIfAborted()
            src ??= (await hit.stream()).getReader()
            const { done, value } = await src.read()
            if (done || loaded + value.byteLength > total) {
              if (done && loaded === total) return c.close()
              await store.remove(key).catch(() => false)
              throw new Error(`${WHO}: the stored copy of ${url} does not have the ${total} bytes recorded for it; it was removed (read it again to fetch it)`)
            }
            loaded += value.byteLength
            c.enqueue(value)
            onProgress?.({ url, loaded, total, cached: true })
          } catch (e) {
            await src?.cancel().catch(() => {})
            c.error(e)
          }
        },
        cancel: async (r) => void (await src?.cancel(r).catch(() => {})),
      },
      { highWaterMark: 0 },
    )
    return { stream: withLength(stream, total), total }
  }

  /** A network body handed to the caller chunk by chunk. With a writer, each chunk is written to
   *  storage before it is handed on, and the next one is read only when the caller asks for it,
   *  so the file never accumulates in memory. The entry is committed, and the write lock
   *  released, before the chunk holding the last announced byte is handed on (when the server
   *  announced no length: when the body ends). So once a caller holds every byte the entry
   *  exists, whatever the caller does next: read to the end, cancel with or without waiting for
   *  the cancel, or drop the stream. A network error, an abort, the caller cancelling earlier,
   *  or a failed write (quota) discards it - the caller's read goes on from the network in the
   *  last case. */
  #download(url: string, res: Response, writer: Writer | null, release: (() => void) | null, key?: string): { stream: ReadableStream<Uint8Array>; total: number } {
    const total = announced(res)
    const reader = (res.body ?? new Response(new Uint8Array(0)).body!).getReader()
    const onProgress = this.#o.onProgress
    const store = this.#store
    let w = writer
    let loaded = 0
    let committed = false
    const drop = async (): Promise<void> => {
      const x = w
      w = null
      await x?.abort().catch(() => {})
    }
    const end = (): void => release?.()
    const commit = async (): Promise<void> => {
      const x = w
      w = null
      if (!x) return
      try {
        await x.commit(loaded)
        committed = true
      } catch (e) {
        notStored(url, e)
      }
    }
    const stream = new ReadableStream<Uint8Array>(
      {
        pull: async (c) => {
          try {
            const { done, value } = await reader.read()
            if (done) {
              if (w && total && loaded !== total) {
                await drop()
                notStored(url, `the body had ${loaded} bytes, the server announced ${total}`)
              } else await commit()
              end()
              return c.close()
            }
            if (committed && key && store) {
              // more bytes than announced (a server that cannot happen with HTTP framing, kept
              // honest anyway): the stored copy is not this body, remove it
              committed = false
              await store.remove(key).catch(() => false)
              notStored(url, `the body went on past the ${total} bytes the server announced`)
            }
            if (w) {
              try {
                await w.write(value)
              } catch (e) {
                w = null // the writer has discarded its partial entry
                notStored(url, e)
              }
            }
            loaded += value.byteLength
            if (w && total && loaded === total) {
              await commit()
              end()
            }
            c.enqueue(value)
            onProgress?.({ url, loaded, total, cached: false })
          } catch (e) {
            await drop()
            end()
            c.error(e)
          }
        },
        cancel: async (r) => {
          await reader.cancel(r).catch(() => {})
          // a writer still open here has not seen every announced byte: discard it
          await drop()
          end()
        },
      },
      { highWaterMark: 0 },
    )
    return { stream: withLength(stream, total), total }
  }
}

/** A download that was read but not stored (quota, a storage error, a short body) is reported
 *  once on the console; the read itself is not affected. */
function notStored(url: string, why: unknown): void {
  console.warn(`${WHO}: ${url} was read from the network but not stored (${msg(why)})`)
}
