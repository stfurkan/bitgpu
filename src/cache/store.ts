// The two places bitgpu/cache keeps files: the origin-private file system (OPFS) and Cache
// Storage. Both hold, per URL, one data entry and one small meta record; the meta record is
// written last and is what makes an entry exist. An entry is served only when its data is there
// and has exactly the meta's byte length; anything else found under a key (a data file without
// meta, a meta without data, a length that disagrees, a meta that does not parse) is deleted and
// counts as not cached.

/** The meta record of one entry. */
export interface Meta {
  v: 1
  url: string
  bytes: number
  storedAt: number
  /** OPFS: the data file's name in the namespace directory. */
  file?: string
}

/** A valid entry: its meta and its bytes (an OPFS File or a Cache Storage body). */
export interface Hit {
  meta: Meta
  /** The bytes as a stream. */
  stream(): Promise<ReadableStream<Uint8Array>>
  /** `len` bytes from `off` (fewer past the end). */
  slice(off: number, len: number): Promise<ArrayBuffer>
}

const blobHit = (meta: Meta, blob: Blob): Hit => ({
  meta,
  stream: async () => blob.stream(),
  slice: (off, len) => blob.slice(off, off + len).arrayBuffer(),
})

/** Writes one new entry. Nothing is visible until commit() resolves; abort() (or a failed
 *  write or commit) leaves no trace of it. */
export interface Writer {
  write(chunk: Uint8Array): Promise<void>
  commit(bytes: number): Promise<void>
  abort(): Promise<void>
}

export interface Store {
  readonly kind: 'opfs' | 'cache-api'
  get(key: string): Promise<Hit | null>
  /** `length`: the byte length the server announced (0 = unknown). */
  writer(key: string, url: string, length: number): Promise<Writer>
  remove(key: string): Promise<boolean>
  entries(): Promise<Meta[]>
  clear(): Promise<void>
}

/** The directory in the OPFS root that holds one subdirectory per namespace. */
export const OPFS_ROOT = 'bitgpu-cache'

const enc = new TextEncoder()
const rand = (): string => Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => b.toString(16).padStart(2, '0')).join('')
const isMeta = (m: unknown): m is Meta => {
  const r = m as Record<string, unknown> | null
  return !!r && r.v === 1 && typeof r.url === 'string' && Number.isSafeInteger(r.bytes) && (r.bytes as number) >= 0 && typeof r.storedAt === 'number'
}
const quota = (): DOMException => new DOMException('the storage quota was exceeded while writing', 'QuotaExceededError')
// The DOM typings of the bundled TypeScript take ArrayBuffer-backed views only.
const view = (b: Uint8Array): Uint8Array<ArrayBuffer> => b as Uint8Array<ArrayBuffer>

// OPFS handles, typed for what is used here (the async iterator and the sync access handle are
// not in every DOM typing).
interface Dir extends FileSystemDirectoryHandle {
  keys(): AsyncIterableIterator<string>
}
interface SyncHandle {
  write(b: Uint8Array<ArrayBuffer>, o: { at: number }): number
  truncate(n: number): void
  getSize(): number
  flush(): void
  close(): void
}
type FileHandle = FileSystemFileHandle & { createSyncAccessHandle?(): Promise<SyncHandle> }

/**
 * OPFS: `bitgpu-cache/<namespace>/` in the origin's OPFS root. Per key `<key>.json` (the meta
 * record) and `<key>-<random>.bin` (the data; a fresh name for every write, so a new write never
 * touches a file a reader may hold). Files are written with createWritable() (the browser writes
 * to a swap file and puts it in place on close(); abort() drops it) or, where only a dedicated
 * worker's sync access handle exists, with that. Throws when OPFS cannot be written here.
 */
export async function openOpfs(ns: string): Promise<Store> {
  const storage = typeof navigator !== 'undefined' ? navigator.storage : undefined
  if (typeof storage?.getDirectory !== 'function') throw new Error('navigator.storage.getDirectory is missing')
  if (typeof FileSystemFileHandle === 'undefined') throw new Error('FileSystemFileHandle is missing')
  if (!globalThis.crypto?.subtle) throw new Error('crypto.subtle is missing (not a secure context)')
  const proto = FileSystemFileHandle.prototype
  const mode = 'createWritable' in proto ? 'writable' : 'createSyncAccessHandle' in proto ? 'sync' : null
  if (!mode) throw new Error('neither FileSystemFileHandle.createWritable nor createSyncAccessHandle exists here')
  // Resolved for every operation: clear() removes the directory, which invalidates held handles.
  const dir = async (): Promise<Dir> => (await (await storage.getDirectory()).getDirectoryHandle(OPFS_ROOT, { create: true })).getDirectoryHandle(ns, { create: true }) as Promise<Dir>

  /** A small file, replaced whole (meta records). */
  const writeSmall = async (d: Dir, name: string, text: string): Promise<void> => {
    const fh = (await d.getFileHandle(name, { create: true })) as FileHandle
    const bytes = view(enc.encode(text))
    if (mode === 'writable') {
      const w = await fh.createWritable()
      try {
        await w.write(bytes)
        await w.close()
      } catch (e) {
        await w.abort().catch(() => {})
        throw e
      }
      return
    }
    const h = await fh.createSyncAccessHandle!()
    try {
      h.truncate(0)
      if (h.write(bytes, { at: 0 }) !== bytes.byteLength) throw quota()
      h.flush()
    } finally {
      h.close()
    }
  }
  const readMeta = async (d: Dir, key: string): Promise<Meta | null | 'bad'> => {
    let text: string
    try {
      text = await (await (await d.getFileHandle(`${key}.json`)).getFile()).text()
    } catch {
      return null
    }
    try {
      const m = JSON.parse(text) as unknown
      // the data file must be this key's own `<key>-<12 hex>.bin`: a record naming anything else
      // (another key's file, a path) is treated as absent and removed
      return isMeta(m) && typeof m.file === 'string' && m.file.length === key.length + 17 && m.file.startsWith(`${key}-`) && /^-[0-9a-f]{12}\.bin$/.test(m.file.slice(key.length)) ? m : 'bad'
    } catch {
      return 'bad'
    }
  }
  const drop = (d: Dir, name: string): Promise<void> => d.removeEntry(name).catch(() => {})
  /** Remove `<key>-*.bin` files other than `keep` (left by an interrupted write). */
  const sweep = async (d: Dir, key: string, keep?: string): Promise<void> => {
    const stale: string[] = []
    for await (const name of d.keys()) if (name.startsWith(`${key}-`) && name !== keep) stale.push(name)
    for (const name of stale) await drop(d, name)
  }
  const remove = async (key: string): Promise<boolean> => {
    const d = await dir()
    const m = await readMeta(d, key)
    if (m) await drop(d, `${key}.json`)
    await sweep(d, key)
    return !!m && m !== 'bad'
  }
  const get = async (key: string): Promise<Hit | null> => {
    const d = await dir()
    const m = await readMeta(d, key)
    if (!m) return null
    if (m === 'bad') {
      await remove(key)
      return null
    }
    let file: File
    try {
      file = await (await d.getFileHandle(m.file!)).getFile()
    } catch {
      await remove(key)
      return null
    }
    if (file.size !== m.bytes) {
      await remove(key)
      return null
    }
    return blobHit(m, file)
  }

  // Can a file be written and removed here at all (private windows can refuse)?
  {
    const d = await dir()
    const name = `.probe-${rand()}`
    try {
      await writeSmall(d, name, '1')
    } finally {
      await drop(d, name)
    }
  }

  return {
    kind: 'opfs',
    get,
    remove,
    async writer(key, url) {
      const d = await dir()
      const cur = await readMeta(d, key)
      await sweep(d, key, cur && cur !== 'bad' ? cur.file : undefined)
      const name = `${key}-${rand()}.bin`
      const fh = (await d.getFileHandle(name, { create: true })) as FileHandle
      let put: (chunk: Uint8Array) => Promise<void>
      let close: () => Promise<number>
      let cancel: () => Promise<void>
      if (mode === 'writable') {
        const w = await fh.createWritable({ keepExistingData: false })
        put = (chunk) => w.write(view(chunk))
        close = async () => {
          await w.close()
          return (await fh.getFile()).size
        }
        cancel = () => w.abort().catch(() => {})
      } else {
        const h = await fh.createSyncAccessHandle!()
        let at = 0
        let open = true
        put = async (chunk) => {
          const n = h.write(view(chunk), { at })
          at += n
          if (n !== chunk.byteLength) throw quota()
        }
        close = async () => {
          h.flush()
          const size = h.getSize()
          h.close()
          open = false
          return size
        }
        cancel = async () => {
          if (open) h.close()
          open = false
        }
      }
      const fail = async (): Promise<void> => {
        await cancel()
        await drop(d, name)
      }
      return {
        write: async (chunk) => {
          try {
            await put(chunk)
          } catch (e) {
            await fail()
            throw e
          }
        },
        commit: async (bytes) => {
          try {
            const size = await close()
            if (size !== bytes) throw new Error(`wrote ${size} bytes, expected ${bytes}`)
            const prev = await readMeta(d, key)
            const meta: Meta = { v: 1, url, bytes, storedAt: Date.now(), file: name }
            await writeSmall(d, `${key}.json`, JSON.stringify(meta))
            if (prev && prev !== 'bad' && prev.file !== name) await drop(d, prev.file!)
          } catch (e) {
            await fail()
            throw e
          }
        },
        abort: fail,
      }
    },
    async entries() {
      const d = await dir()
      const keys: string[] = []
      for await (const name of d.keys()) if (name.endsWith('.json')) keys.push(name.slice(0, -5))
      const out: Meta[] = []
      for (const k of keys) {
        const hit = await get(k)
        if (hit) out.push(hit.meta)
      }
      return out
    },
    async clear() {
      let top: FileSystemDirectoryHandle
      try {
        top = await (await storage.getDirectory()).getDirectoryHandle(OPFS_ROOT)
      } catch {
        return // nothing was ever stored
      }
      await top.removeEntry(ns, { recursive: true }).catch((e: unknown) => {
        if ((e as DOMException)?.name !== 'NotFoundError') throw e
      })
    },
  }
}

/** Cache Storage keys live under this host, which is never fetched (only the cache sees it). */
const KEY_BASE = 'https://bitgpu-cache.invalid/'
/** The header of a stored data response that records its byte length. */
const LENGTH_HEADER = 'x-bitgpu-bytes'

/**
 * Cache Storage: the cache named `bitgpu-cache/<namespace>`, holding per key a data response
 * (`https://bitgpu-cache.invalid/data/<key>`) and a meta response (`.../meta/<key>`). `put` of
 * the data stores it only once its body has been read to the end; the meta goes in after.
 */
export async function openCacheApi(ns: string): Promise<Store> {
  if (typeof caches === 'undefined') throw new Error('caches (Cache Storage) is missing')
  if (!globalThis.crypto?.subtle) throw new Error('crypto.subtle is missing (not a secure context)')
  const name = `${OPFS_ROOT}/${ns}`
  const dataKey = (k: string): string => `${KEY_BASE}data/${k}`
  const metaKey = (k: string): string => `${KEY_BASE}meta/${k}`
  {
    const c = await caches.open(name)
    const probe = `${KEY_BASE}probe-${rand()}`
    try {
      await c.put(probe, new Response('1'))
    } finally {
      await c.delete(probe).catch(() => false)
    }
  }
  const remove = async (key: string): Promise<boolean> => {
    const c = await caches.open(name)
    const had = await c.delete(metaKey(key))
    await c.delete(dataKey(key))
    return had
  }
  const get = async (key: string): Promise<Hit | null> => {
    const c = await caches.open(name)
    const mr = await c.match(metaKey(key))
    if (!mr) return null
    let m: unknown
    try {
      m = await mr.json()
    } catch {
      m = null
    }
    const dr = isMeta(m) ? await c.match(dataKey(key)) : undefined
    if (!isMeta(m) || !dr) {
      await remove(key)
      return null
    }
    // The data response records the length it was stored with when the server announced one
    // (`put` stores a response whole or not at all), which spares reading it as a Blob here:
    // Firefox 162 copies a 248 MB body for that (0.9 s). Without the record, the Blob's size.
    if (dr.headers.get(LENGTH_HEADER) === String(m.bytes)) {
      const meta = m
      let blob: Promise<Blob> | null = null
      const fresh = async (): Promise<Response> => {
        const r = await c.match(dataKey(key))
        if (!r) throw new Error('the stored file was removed while it was read')
        return r
      }
      return {
        meta,
        stream: async () => (await fresh()).body ?? new Response(new Uint8Array(0)).body!,
        slice: async (off, len) => (await (blob ??= fresh().then((r) => r.blob()))).slice(off, off + len).arrayBuffer(),
      }
    }
    const blob = await dr.blob()
    if (blob.size !== m.bytes) {
      await remove(key)
      return null
    }
    return blobHit(m, blob)
  }
  return {
    kind: 'cache-api',
    get,
    remove,
    async writer(key, url, length) {
      const c = await caches.open(name)
      await c.delete(dataKey(key)) // a stored body whose meta is gone (the meta check removes the pair otherwise)
      let ctl!: ReadableStreamDefaultController<Uint8Array>
      let wake: (() => void) | null = null
      let failed: unknown = null
      const body = new ReadableStream<Uint8Array>(
        {
          start: (cc) => void (ctl = cc),
          pull: () => {
            wake?.()
            wake = null
          },
          cancel: (r) => {
            failed ??= r ?? new Error('the cache stopped reading the body')
            wake?.()
          },
        },
        { highWaterMark: 4 },
      )
      const headers: Record<string, string> = { 'content-type': 'application/octet-stream' }
      if (length > 0) headers[LENGTH_HEADER] = String(length) // committed only if the body had exactly this many bytes
      const put = c.put(dataKey(key), new Response(body, { headers }))
      put.catch((e: unknown) => {
        failed ??= e
        wake?.()
      })
      const fail = async (): Promise<void> => {
        try {
          ctl.error(new Error('aborted'))
        } catch {
          /* already closed or errored */
        }
        await put.catch(() => {})
        await c.delete(dataKey(key)).catch(() => false)
      }
      return {
        write: async (chunk) => {
          if (failed) throw failed
          ctl.enqueue(chunk.slice()) // the caller gets `chunk` itself next and may transfer it
          while (!failed && (ctl.desiredSize ?? 1) <= 0) await new Promise<void>((r) => (wake = r))
          if (failed) {
            await fail()
            throw failed
          }
        },
        commit: async (bytes) => {
          try {
            ctl.close()
            await put
            const meta: Meta = { v: 1, url, bytes, storedAt: Date.now() }
            await c.put(metaKey(key), new Response(JSON.stringify(meta), { headers: { 'content-type': 'application/json' } }))
          } catch (e) {
            await fail()
            await c.delete(metaKey(key)).catch(() => false)
            throw e
          }
        },
        abort: fail,
      }
    },
    async entries() {
      const c = await caches.open(name)
      const out: Meta[] = []
      for (const req of await c.keys()) {
        if (!req.url.startsWith(`${KEY_BASE}meta/`)) continue
        const hit = await get(req.url.slice(`${KEY_BASE}meta/`.length))
        if (hit) out.push(hit.meta)
      }
      return out
    },
    async clear() {
      await caches.delete(name)
    },
  }
}
