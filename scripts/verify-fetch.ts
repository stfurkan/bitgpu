// Headless checks for the network reads (src/fetch.ts) and the entries that use them, against a
// mocked `fetch` (no browser, no GPU, no network):
//
//  1. Load progress: createEngine reports 'manifest', 'weights', the aux file's bytes under
//     'aux' (never under 'weights'), and cancels the weights request it opened early when the
//     load fails (here: no WebGPU adapter, which is where a GPU-less run stops).
//  2. HTTP errors: each entry's message (`<entry>: fetch <url> failed: HTTP <status>`), the
//     engine's HTML-instead-of-JSON message, and the data stream's.
//  3. Abort: a signal aborted before the request and one aborted while the body streams.
//  4. Range reads: a server that honours Range (206), one that ignores it (200: the stream is
//     read up to the bytes needed and cancelled), a 206 longer than the range (read the same
//     way), a file shorter than the range, and fromGguf's first request.
//  5. Bodies let go: an HTTP error's body, an HTML answer's body and a download whose progress
//     callback threw are cancelled; an empty range makes no request; a range that is not two
//     whole numbers is refused.
//
// Run: npx tsx scripts/verify-fetch.ts
/// <reference lib="dom" />
/// <reference types="@webgpu/types" />
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createEngine, WebGPUUnavailableError, type LoadProgress } from '../src/index'
import { createChat } from '../src/chat/index'
import { fromGguf } from '../src/gguf'
import { loadMmproj } from '../src/vision/mmproj'
import { openDataStream } from '../src/loader'
import { fetchBytes, fetchJson, fetchRange, fetchStream } from '../src/fetch'
import type { Engine } from '../src/types'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
const errOf = async (p: Promise<unknown>): Promise<unknown> => {
  try {
    await p
    return null
  } catch (e) {
    return e
  }
}
const msg = (e: unknown): string => (e instanceof Error ? e.message : String(e))

// ── the mocked server ──
interface Route {
  status?: number
  body?: Uint8Array
  type?: string
  /** answer Range requests with 206 */
  ranges?: boolean
  /** with `ranges`: a 206 that runs from the range's start to the end of the file */
  overlong?: boolean
  /** send no content-length */
  noLength?: boolean
  /** bytes per body chunk */
  chunk?: number
}
const routes = new Map<string, Route>()
interface Seen {
  url: string
  range: string | null
  /** the body stream was cancelled by the reader */
  cancelled: boolean
  /** chunks the reader pulled */
  pulled: number
}
const seen: Seen[] = []
const abortError = (): DOMException => new DOMException('The operation was aborted.', 'AbortError')
globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
  const url = String(input)
  const signal = init?.signal ?? null
  if (signal?.aborted) throw abortError()
  const range = new Headers(init?.headers).get('range')
  const rec: Seen = { url, range, cancelled: false, pulled: 0 }
  seen.push(rec)
  const r = routes.get(url)
  if (!r) return new Response('not found', { status: 404 })
  let body = r.body ?? new Uint8Array(0)
  let status = r.status ?? 200
  const m = range && r.ranges ? /^bytes=(\d+)-(\d+)$/.exec(range) : null
  if (m) {
    body = body.subarray(Number(m[1]), r.overlong ? body.byteLength : Math.min(body.byteLength, Number(m[2]) + 1))
    status = 206
  }
  const headers: Record<string, string> = { 'content-type': r.type ?? 'application/octet-stream' }
  if (!r.noLength) headers['content-length'] = String(body.byteLength)
  const chunk = r.chunk ?? 4096
  let at = 0
  const stream = new ReadableStream<Uint8Array>({
    start(ctl) {
      signal?.addEventListener('abort', () => ctl.error(abortError()))
    },
    pull(ctl) {
      if (signal?.aborted) return ctl.error(abortError())
      if (at >= body.byteLength) return ctl.close()
      rec.pulled++
      ctl.enqueue(body.slice(at, at + chunk))
      at += chunk
    },
    cancel() {
      rec.cancelled = true
    },
  })
  return new Response(status === 204 ? null : stream, { status, headers })
}) as typeof fetch

const bytes = (n: number): Uint8Array => Uint8Array.from({ length: n }, (_, i) => (i * 7 + 3) & 255)
/** A GGUF header with one key (general.architecture = 'none') and no tensors. */
const tinyGguf = (): Uint8Array => {
  const out: number[] = []
  const u32 = (v: number): void => { for (let i = 0; i < 4; i++) out.push((v >>> (8 * i)) & 255) }
  const u64 = (v: number): void => { u32(v); u32(0) }
  const str = (s: string): void => { const b = new TextEncoder().encode(s); u64(b.length); out.push(...b) }
  out.push(0x47, 0x47, 0x55, 0x46) // 'GGUF'
  u32(3)
  u64(0)
  u64(1)
  str('general.architecture')
  u32(8)
  str('none')
  return Uint8Array.from(out)
}
const same = (a: Uint8Array, b: Uint8Array): boolean => a.byteLength === b.byteLength && a.every((v, i) => v === b[i])

// ── 1. load progress ──
console.log('load progress')
{
  const dir = join(root, 'models', 'bonsai-1.7b-gguf')
  const manifestText = readFileSync(join(dir, 'manifest.json'), 'utf8')
  const manifest = JSON.parse(manifestText) as { data_file: string; aux_file: string }
  const aux = new Uint8Array(readFileSync(join(dir, manifest.aux_file)))
  const base = 'https://example.test/m'
  routes.set(`${base}/manifest.json`, { body: new TextEncoder().encode(manifestText), type: 'application/json' })
  routes.set(`${base}/${manifest.aux_file}`, { body: aux, chunk: 256 })
  routes.set(`${base}/${manifest.data_file}`, { body: bytes(1 << 20), chunk: 65536 })
  // a WebGPU implementation without an adapter: the load stops right after the downloads start
  Object.defineProperty(globalThis.navigator, 'gpu', { value: { requestAdapter: async () => null }, configurable: true })
  const events: LoadProgress[] = []
  seen.length = 0
  const e = await errOf(createEngine({ modelUrl: base, onProgress: (p) => events.push({ ...p }) }))
  check('no adapter -> WebGPUUnavailableError', e instanceof WebGPUUnavailableError, msg(e))
  const phases = events.map((p) => p.phase)
  const auxEv = events.filter((p) => p.phase === 'aux')
  const collapsed = phases.filter((p, i) => i === 0 || p !== phases[i - 1])
  check('phases in order: manifest, weights, aux', collapsed.join(',') === 'manifest,weights,aux', collapsed.join(','))
  check('aux events carry the aux file size', auxEv.length > 1 && auxEv.every((p) => p.total === aux.byteLength), `${auxEv.length} events of ${aux.byteLength} bytes`)
  check('aux progress ends at its total', auxEv.at(-1)?.loaded === aux.byteLength && auxEv.every((p, i) => i === 0 || p.loaded! > auxEv[i - 1].loaded!))
  check('no weights event carries byte counts before the weights stream', events.filter((p) => p.phase === 'weights').every((p) => p.loaded === undefined && p.total === undefined))
  const data = seen.find((s) => s.url.endsWith(manifest.data_file))
  check('the weights request went out before the failure', !!data)
  await new Promise((r) => setTimeout(r, 0))
  check('a failed load cancels the weights request', !!data?.cancelled && data.pulled < 16, `pulled ${data?.pulled} of 16 chunks`)
  // overrides: an in-memory aux and a fetchArrayBuffer override report no aux bytes
  events.length = 0
  await errOf(createEngine({ modelUrl: base, aux, onProgress: (p) => events.push({ ...p }) }))
  check('in-memory aux: no aux phase', !events.some((p) => p.phase === 'aux'))
  events.length = 0
  await errOf(createEngine({ modelUrl: base, fetchArrayBuffer: async () => aux.slice().buffer, onProgress: (p) => events.push({ ...p }) }))
  check('fetchArrayBuffer override: no aux phase', !events.some((p) => p.phase === 'aux'))
  // no content-length: read in one piece, no byte counts
  routes.set(`${base}/${manifest.aux_file}`, { body: aux, noLength: true })
  events.length = 0
  await errOf(createEngine({ modelUrl: base, onProgress: (p) => events.push({ ...p }) }))
  check('aux without a length: no aux events', !events.some((p) => p.phase === 'aux'))
}

// ── 2. HTTP errors ──
console.log('HTTP errors')
{
  const u = 'https://example.test/missing'
  check('engine manifest 404', msg(await errOf(createEngine({ manifestUrl: `${u}/manifest.json`, dataUrl: `${u}/d.bin` }))) === `bitgpu: fetch ${u}/manifest.json failed: HTTP 404`)
  routes.set('https://example.test/spa/manifest.json', { body: new TextEncoder().encode('<!doctype html>'), type: 'text/html; charset=utf-8' })
  check('engine manifest served as HTML', msg(await errOf(createEngine({ modelUrl: 'https://example.test/spa' }))).startsWith('bitgpu: https://example.test/spa/manifest.json returned HTML, not JSON'))
  check('engine data stream 404', msg(await errOf(openDataStream({}, `${u}/data.bin`))) === `bitgpu: fetch ${u}/data.bin failed: HTTP 404`)
  routes.set('https://example.test/s500', { status: 500 })
  check('500 is an error too', msg(await errOf(fetchBytes('https://example.test/s500', 'bitgpu'))) === 'bitgpu: fetch https://example.test/s500 failed: HTTP 500')
  check('chat tokenizer 404', msg(await errOf(createChat({} as Engine, { modelUrl: u }))) === `bitgpu/chat: fetch ${u}/tokenizer.json failed: HTTP 404`)
  check('gguf 404', msg(await errOf(fromGguf(`${u}/x.gguf`))) === `bitgpu/gguf: fetch ${u}/x.gguf failed: HTTP 404`)
  check('vision 404', msg(await errOf(loadMmproj(null as unknown as GPUDevice, `${u}/mmproj.gguf`))) === `bitgpu/vision: fetch ${u}/mmproj.gguf failed: HTTP 404`)
  routes.set('https://example.test/empty', { status: 204 })
  check('vision: no body is an error', msg(await errOf(loadMmproj(null as unknown as GPUDevice, 'https://example.test/empty'))) === 'bitgpu/vision: fetch https://example.test/empty failed: HTTP 204')
  const empty = await openDataStream({}, 'https://example.test/empty')
  check('engine data stream: no body reads as empty', (await empty.getReader().read()).done === true)
}

// ── 3. abort ──
console.log('abort')
{
  const url = 'https://example.test/big'
  routes.set(url, { body: bytes(1 << 20), chunk: 16384 })
  const pre = new AbortController()
  pre.abort()
  const e1 = await errOf(fetchBytes(url, 'bitgpu', { signal: pre.signal }))
  check('aborted before the request', e1 instanceof DOMException && e1.name === 'AbortError', msg(e1))
  const e2 = await errOf(loadMmproj(null as unknown as GPUDevice, url, { signal: pre.signal }))
  check('vision: aborted before the request', e2 instanceof DOMException && e2.name === 'AbortError', msg(e2))
  const mid = new AbortController()
  let calls = 0
  seen.length = 0
  const e3 = await errOf(fetchBytes(url, 'bitgpu', { signal: mid.signal, onProgress: () => { if (++calls === 3) mid.abort() } }))
  check('aborted while the body streams', e3 instanceof DOMException && e3.name === 'AbortError' && seen[0].pulled < 64, `${msg(e3)}; pulled ${seen[0]?.pulled} of 64 chunks`)
  const mid2 = new AbortController()
  const st = await fetchStream(url, 'bitgpu', { signal: mid2.signal })
  check('stream: total from content-length', st.total === 1 << 20, String(st.total))
  const rd = st.stream.getReader()
  await rd.read()
  mid2.abort()
  const e4 = await errOf(rd.read())
  check('stream: abort errors the reader', e4 instanceof DOMException && e4.name === 'AbortError', msg(e4))
}

// ── 4. Range reads ──
console.log('Range reads')
{
  const file = bytes(300000)
  routes.set('https://example.test/r206', { body: file, ranges: true })
  routes.set('https://example.test/r200', { body: file, chunk: 10000 })
  seen.length = 0
  const a = new Uint8Array(await fetchRange('https://example.test/r206', 1000, 5000, 'bitgpu/gguf'))
  check('206: exact bytes', same(a, file.subarray(1000, 6000)), `range header ${seen[0].range}`)
  check('206: Range header sent', seen[0].range === 'bytes=1000-5999')
  seen.length = 0
  const b = new Uint8Array(await fetchRange('https://example.test/r200', 25000, 12000, 'bitgpu/gguf'))
  check('200 (range ignored): exact bytes', same(b, file.subarray(25000, 37000)))
  check('200 (range ignored): stream cancelled early', seen[0].cancelled && seen[0].pulled <= 5, `pulled ${seen[0].pulled} of 30 chunks`)
  const c = new Uint8Array(await fetchRange('https://example.test/r200', 295000, 10000, 'bitgpu/gguf'))
  check('range past the end: the bytes that exist', same(c, file.subarray(295000)), `${c.byteLength} bytes`)
  const d = new Uint8Array(await fetchRange('https://example.test/r206', 295000, 10000, 'bitgpu/gguf'))
  check('206 past the end: the bytes that exist', same(d, file.subarray(295000)), `${d.byteLength} bytes`)
  // a 206 longer than the range (to the end of the file): the bytes asked for, the rest not read
  // (0.30.0 returned the whole answer, read into memory)
  routes.set('https://example.test/r206long', { body: file, ranges: true, overlong: true, chunk: 10000 })
  seen.length = 0
  const f = new Uint8Array(await fetchRange('https://example.test/r206long', 1000, 15000, 'bitgpu/gguf'))
  check('206 longer than asked: exact bytes, stream cancelled early', same(f, file.subarray(1000, 16000)) && seen[0].cancelled && seen[0].pulled <= 3, `${f.byteLength} bytes, pulled ${seen[0].pulled} of 30 chunks`)
  // fromGguf's first request: the first MiB, as a range (the tiny file parses, then is refused as a model)
  const gg = tinyGguf()
  routes.set('https://example.test/m.gguf', { body: gg, ranges: true })
  seen.length = 0
  const e = await errOf(fromGguf('https://example.test/m.gguf'))
  check('fromGguf: first request is bytes=0-1048575', seen[0]?.range === 'bytes=0-1048575', `${seen.map((s) => s.range).join(', ')}; then: ${msg(e).slice(0, 70)}`)
}

// ── 5. bodies let go ──
console.log('bodies let go')
{
  const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
  routes.set('https://example.test/e500', { status: 500, body: bytes(1 << 20), chunk: 16384 })
  seen.length = 0
  const e1 = await errOf(fetchBytes('https://example.test/e500', 'bitgpu'))
  await tick()
  check('HTTP error: its body is cancelled', msg(e1) === 'bitgpu: fetch https://example.test/e500 failed: HTTP 500' && seen[0]?.cancelled === true, `cancelled ${seen[0]?.cancelled}, pulled ${seen[0]?.pulled} of 64 chunks`)
  routes.set('https://example.test/spa2/manifest.json', { body: bytes(1 << 20), type: 'text/html', chunk: 16384 })
  seen.length = 0
  const e2 = await errOf(fetchJson('https://example.test/spa2/manifest.json', 'bitgpu', { rejectHtml: true }))
  await tick()
  check('HTML instead of JSON: its body is cancelled', msg(e2).includes('returned HTML, not JSON') && seen[0]?.cancelled === true, `cancelled ${seen[0]?.cancelled}`)
  routes.set('https://example.test/prog', { body: bytes(1 << 20), chunk: 16384 })
  seen.length = 0
  const e3 = await errOf(fetchBytes('https://example.test/prog', 'bitgpu', { onProgress: () => { throw new Error('progress callback failed') } }))
  await tick()
  check('an onProgress that throws: the error, and the download stops', msg(e3) === 'progress callback failed' && seen[0]?.cancelled === true && seen[0].pulled < 8, `cancelled ${seen[0]?.cancelled}, pulled ${seen[0]?.pulled} of 64 chunks`)
  seen.length = 0
  const z = await fetchRange('https://example.test/r206', 1000, 0, 'bitgpu/gguf')
  check('empty range: no request, no bytes', z.byteLength === 0 && seen.length === 0, `${seen.length} requests (${seen.map((x) => x.range).join(', ')})`)
  const pre = new AbortController()
  pre.abort()
  const e4 = await errOf(fetchRange('https://example.test/r206', 1000, 0, 'bitgpu/gguf', { signal: pre.signal }))
  check('empty range with an aborted signal: AbortError', e4 instanceof DOMException && e4.name === 'AbortError', msg(e4))
  for (const [off, len] of [[-1, 10], [0, -5], [Number.NaN, 4], [1.5, 4], [0, 2.5]])
    check(`range ${off} + ${len} is refused`, (await errOf(fetchRange('https://example.test/r206', off, len, 'bitgpu/gguf'))) instanceof RangeError)
}

if (failures) {
  console.error(`${failures} FAILURE(S)`)
  process.exit(1)
}
console.log('ALL FETCH CHECKS PASSED')
