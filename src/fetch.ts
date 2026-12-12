// The package's network reads, in one place: the engine's manifest, aux and weights files,
// bitgpu/chat's tokenizer files, bitgpu/gguf's header ranges and bitgpu/vision's vision file.
// Every entry that reads over the network imports this module (the build puts it in a small
// chunk of its own); none of them exports it. Each caller passes the name its error messages
// start with ('bitgpu', 'bitgpu/chat', ...), so an error says which entry made the request:
//
//   <who>: fetch <url> failed: HTTP <status>
//
// The caller-supplied overrides (fetchJson, fetchArrayBuffer, fetchStream, fetchRange) replace
// these functions where the options name them; the callers choose between the two.

/** The byte length a stream returned by a `fetchStream` override will deliver, when its
 *  provider knows it (bitgpu/cache records it on the streams it returns, as a non-enumerable
 *  property under this registered symbol). The override's signature is a plain
 *  `ReadableStream`, so this is how a total for progress reports travels with it. */
const STREAM_LENGTH = Symbol.for('bitgpu.streamLength')

/** `stream` with its length recorded (see STREAM_LENGTH). */
export function withLength<T extends ReadableStream<Uint8Array>>(stream: T, length: number): T {
  if (length > 0) Object.defineProperty(stream, STREAM_LENGTH, { value: length })
  return stream
}

/** The length recorded on a stream, 0 when none is. */
export const lengthOf = (stream: ReadableStream<Uint8Array>): number => Number((stream as unknown as Record<symbol, unknown>)[STREAM_LENGTH] ?? 0) || 0

/** Options every read takes. */
export interface ReadOptions {
  /** Aborts the request and the reading of its body. */
  signal?: AbortSignal
}

// Lets go of a response body that will not be read (its connection is released at once
// instead of when the garbage collector finds the response).
const discard = (res: Response): void => void res.body?.cancel().catch(() => {})

/** `fetch` with the status checked: anything outside 200-299 throws (and its body is let go). */
export async function fetchOk(url: string, who: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(url, init)
  if (!res.ok) {
    discard(res)
    throw new Error(`${who}: fetch ${url} failed: HTTP ${res.status}`)
  }
  return res
}

const initOf = (o: ReadOptions): RequestInit | undefined => (o.signal ? { signal: o.signal } : undefined)

/** A JSON file. `rejectHtml`: an HTML answer throws a message that names the usual cause, a
 *  single-page-app fallback serving index.html for a file that is not there. */
export async function fetchJson(url: string, who: string, o: ReadOptions & { rejectHtml?: boolean } = {}): Promise<unknown> {
  const res = await fetchOk(url, who, initOf(o))
  if (o.rejectHtml && (res.headers.get('content-type') ?? '').includes('text/html')) {
    discard(res)
    throw new Error(`${who}: ${url} returned HTML, not JSON (a SPA fallback is probably serving index.html for missing model files)`)
  }
  return res.json()
}

/** A whole file as one ArrayBuffer. When the server sends a length, the body is read chunk by
 *  chunk and `onProgress(loaded, total)` is called after each one; without a length (or without
 *  a readable body) it is read in one piece and no progress is reported. */
export async function fetchBytes(url: string, who: string, o: ReadOptions & { onProgress?: (loaded: number, total: number) => void } = {}): Promise<ArrayBuffer> {
  const res = await fetchOk(url, who, initOf(o))
  const total = Number(res.headers.get('content-length') ?? 0)
  if (!res.body || !total) return res.arrayBuffer()
  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      chunks.push(value)
      loaded += value.byteLength
      o.onProgress?.(loaded, total)
    }
  } catch (e) {
    // a read that failed, or an onProgress that threw: stop the download (up to 0.30.0 it went
    // on in the background, the stream locked to a reader no one read)
    reader.cancel().catch(() => {})
    throw e
  }
  const out = new Uint8Array(loaded)
  let p = 0
  for (const c of chunks) {
    out.set(c, p)
    p += c.byteLength
  }
  return out.buffer
}

/** A file as a byte stream, with the length the server announced (0 when it sent none). A
 *  response without a body is read as an empty buffer (`noBody: 'empty'`) or is an error
 *  (`noBody: 'error'`, the default). */
export async function fetchStream(url: string, who: string, o: ReadOptions & { noBody?: 'error' | 'empty' } = {}): Promise<{ stream: ReadableStream<Uint8Array>; total: number }> {
  const res = await fetchOk(url, who, initOf(o))
  const total = Number(res.headers.get('content-length') ?? 0)
  if (res.body) return { stream: res.body, total }
  if (o.noBody === 'empty') return { stream: new Response(await res.arrayBuffer()).body as ReadableStream<Uint8Array>, total }
  throw new Error(`${who}: fetch ${url} failed: HTTP ${res.status}`)
}

/** `len` bytes of a file from offset `off`, by an HTTP Range request. A server that ignores the
 *  range (status 200, the whole file) is read only up to the bytes needed and then cancelled, so
 *  the rest of the file is never downloaded; so is a 206 that sends more than was asked for.
 *  Fewer bytes come back when the file ends first. */
export async function fetchRange(url: string, off: number, len: number, who: string, o: ReadOptions = {}): Promise<ArrayBuffer> {
  if (!Number.isSafeInteger(off) || !Number.isSafeInteger(len) || off < 0 || len < 0) throw new RangeError(`${who}: invalid byte range ${off} + ${len} of ${url}`)
  // Nothing to read: no request (up to 0.30.0 this sent the header "bytes=<off>-<off - 1>",
  // which is not a valid range; a server answered 416, which threw)
  if (len === 0) {
    o.signal?.throwIfAborted()
    return new ArrayBuffer(0)
  }
  const res = await fetchOk(url, who, { headers: { Range: `bytes=${off}-${off + len - 1}` }, ...(o.signal ? { signal: o.signal } : {}) })
  const partial = res.status === 206
  if (partial && !res.body) return res.arrayBuffer()
  // Range ignored (200): take the first off+len bytes off the stream, then cancel the rest. A
  // 206 body starts at `off` and is read the same way, so one longer than the range asked for
  // (up to 0.30.0 read whole: a server that sent the rest of the file put all of it in memory)
  // gives `len` bytes.
  if (!res.body) throw new Error(`${who}: ${url} has no readable body`)
  const reader = res.body.getReader()
  const out = new Uint8Array(len)
  let seen = partial ? off : 0 // bytes of the FILE consumed so far
  let filled = 0 // bytes of `out` filled so far
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const start = Math.max(off - seen, 0)
      if (value.byteLength > start) {
        const take = Math.min(value.byteLength - start, len - filled)
        out.set(value.subarray(start, start + take), filled)
        filled += take
      }
      seen += value.byteLength
      if (filled >= len) {
        reader.cancel().catch(() => {})
        break
      }
    }
  } catch (e) {
    reader.cancel().catch(() => {}) // (see fetchBytes)
    throw e
  }
  return filled === len ? out.buffer : (out.buffer.slice(0, filled) as ArrayBuffer)
}
