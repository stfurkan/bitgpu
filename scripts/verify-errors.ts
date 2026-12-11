// Headless checks (no browser, no GPU) that errors are told apart by name, not by class, across
// the package's entries. A CDN that builds each entry on its own gives each a copy of the error
// classes, so an error made by one entry is not `instanceof` another entry's class; only its
// `name` (and `info`) can be relied on. Each part is fed an error with the right name from a
// class of this script's own (or a plain object), never bitgpu's:
//
//  1. bitgpu/worker/host -> bitgpu/worker: serveWorker() and connectWorker() talk through a fake
//     worker in this process. The host's cache opener throws the foreign error during load(); the
//     page gets the class bitgpu exports for DeviceLostError (with its info),
//     WebGPUUnavailableError and GpuOutOfMemoryError, a DOMException for AbortError, and the
//     name and message for anything else (a DeviceLostError without info, a plain object).
//  2. bitgpu/vision: createVision on an engine whose device-loss check throws the foreign error
//     rejects with that same error, before and while it loads.
//  3. bitgpu/cache: with no storage (backend 'none', as in Node) a read that fails with the
//     foreign error rejects with that same error.
// bitgpu/chat's createRecoverableChat is checked the same way in test:chat (P): its lost engines
// throw a class of the test's own named DeviceLostError.
//
// Run: npx tsx scripts/verify-errors.ts
import { DeviceLostError, GpuOutOfMemoryError, WebGPUUnavailableError } from '../src/errors'

// The entries are imported by a specifier this script's typecheck (Node's lib, no DOM) does not
// follow: bitgpu/cache, which the worker host imports too, is typed against the DOM's file system
// handles, which @types/node declares differently. They run as written (tsx).
const entry = (path: string): Promise<any> => import(path)

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}

/** An error class of this script's own, with a given name. */
const foreign = (name: string, message: string, info?: { reason: string; message: string }): Error => {
  class Foreign extends Error {
    override readonly name = name
    readonly info = info
  }
  return new Foreign(message)
}

// ---- 1. worker host -> client, through a fake worker ----
console.log('bitgpu/worker/host -> bitgpu/worker')
{
  type Fn = (e: { data?: unknown }) => void
  const scope = new Map<string, Fn[]>()
  const page = new Map<string, Fn[]>()
  const on = (m: Map<string, Fn[]>, t: string, f: Fn): void => void m.set(t, [...(m.get(t) ?? []), f])
  const emit = (m: Map<string, Fn[]>, t: string, data: unknown): void => { for (const f of m.get(t) ?? []) f({ data: structuredClone(data) }) }
  const g = globalThis as unknown as Record<string, unknown>
  g.postMessage = (m: unknown): void => void setTimeout(() => emit(page, 'message', m))
  g.addEventListener = (t: string, f: Fn): void => on(scope, t, f)
  const worker = {
    postMessage: (m: unknown): void => void setTimeout(() => emit(scope, 'message', m)),
    addEventListener: (t: string, f: Fn): void => on(page, t, f),
    removeEventListener: (): void => {},
    terminate: (): void => {},
  } as unknown as Worker
  let next: unknown = null
  const { serveWorker } = await entry('../src/worker/host')
  const { connectWorker } = await entry('../src/worker/client')
  serveWorker({ cache: async () => { throw next } })
  const client = connectWorker(worker)
  const load = async (e: unknown): Promise<unknown> => {
    next = e
    try {
      await client.load({ engine: { manifestUrl: 'https://example.invalid/manifest.json' }, chat: {}, cache: {} })
      return null
    } catch (got) {
      return got
    }
  }
  const info = { reason: 'unknown', message: 'the device went away' }
  let e = (await load(foreign('DeviceLostError', 'lost', info))) as DeviceLostError
  check('a foreign DeviceLostError arrives as bitgpu\'s DeviceLostError with its info', e instanceof DeviceLostError && e.name === 'DeviceLostError' && JSON.stringify(e.info) === JSON.stringify(info), `${(e as Error)?.name}: ${(e as Error)?.message}`)
  e = (await load({ name: 'DeviceLostError', message: 'lost', info })) as DeviceLostError
  check('a plain object named DeviceLostError (not an Error at all) arrives the same way', e instanceof DeviceLostError && JSON.stringify(e.info) === JSON.stringify(info))
  let x = (await load(foreign('WebGPUUnavailableError', 'no adapter here'))) as Error
  check('a foreign WebGPUUnavailableError arrives as bitgpu\'s, with its message', x instanceof WebGPUUnavailableError && x.message === 'no adapter here')
  x = (await load(foreign('GpuOutOfMemoryError', 'too big'))) as Error
  check('a foreign GpuOutOfMemoryError arrives as bitgpu\'s, with its message', x instanceof GpuOutOfMemoryError && x.message === 'too big')
  x = (await load(foreign('AbortError', 'stopped'))) as Error
  check('a foreign AbortError arrives as a DOMException named AbortError', x instanceof DOMException && x.name === 'AbortError' && x.message === 'stopped')
  x = (await load(foreign('DeviceLostError', 'lost, no info'))) as Error
  check('a DeviceLostError without info keeps its name and message', x instanceof Error && x.name === 'DeviceLostError' && x.message === 'lost, no info' && !(x instanceof DeviceLostError))
  x = (await load(foreign('SomeAppError', 'from the app'))) as Error
  check('any other error keeps its name and message', x instanceof Error && x.name === 'SomeAppError' && x.message === 'from the app')
}

// ---- 2. vision ----
console.log('bitgpu/vision')
{
  const { createVision } = await entry('../src/vision/index')
  const lost = foreign('DeviceLostError', 'lost', { reason: 'unknown', message: '' })
  const engine = (o: { alive?: () => void; guard?: <R>(p: Promise<R>) => Promise<R> }): never =>
    ({ device: {}, visionHost: { hidden: 16, mmprojUrl: 'https://example.invalid/mmproj.gguf', ok: true, ...o } }) as never
  let got = await createVision(engine({ alive: () => { throw lost } })).catch((e: unknown) => e)
  check('createVision on a lost engine rejects with the engine\'s own error object', got === lost)
  got = await createVision(engine({ alive: () => {}, guard: (p) => { p.catch(() => {}); return Promise.reject(lost) } })).catch((e: unknown) => e)
  check('a loss while it loads rejects with that same object', got === lost)
}

// ---- 3. cache ----
console.log('bitgpu/cache')
{
  const { openModelCache } = await entry('../src/cache/index')
  const cache = await openModelCache()
  const err = foreign('AbortError', 'stopped by a fetch of another realm')
  const realFetch = globalThis.fetch
  globalThis.fetch = (() => Promise.reject(err)) as typeof fetch
  try {
    const got = await Promise.all([
      cache.fetchArrayBuffer('https://example.invalid/a.bin').catch((e: unknown) => e),
      cache.fetchStream('https://example.invalid/b.bin').catch((e: unknown) => e),
      cache.fetchJson('https://example.invalid/c.json').catch((e: unknown) => e),
    ])
    check(`with no storage (backend '${cache.backend}') a failed read rejects with that same error`, cache.backend === 'none' && got.every((e) => e === err), got.map((e) => `${(e as Error)?.name}: ${(e as Error)?.message}`).join('; '))
  } finally {
    globalThis.fetch = realFetch
  }
}

console.log(failures === 0 ? '\nERRORS PASS' : `\n${failures} ERROR CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
