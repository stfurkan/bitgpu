// Headless checks (no browser, no GPU) of bitgpu/worker's page side, connectWorker(), against a
// fake worker in this process that answers in the protocol's words (src/worker/protocol.ts):
//
//  - stream(): leaving the loop early (break, or return() before the first next()) posts an
//    abort for the turn at once; the turn ends in the worker and the next call works
//  - a signal passed to send() / stream() / loadVision() / load() loses its 'abort' listener
//    when the call settles (an app may pass one long-lived signal to many calls)
//  - an ImageBitmap the client made from a picture source is closed when the message is not
//    posted (a later picture fails, or postMessage throws); one that is posted is not
//  - ChatResult.contextTokens: passed on when the worker sends it, absent when a 0.30.0 worker
//    does not, refused when it is not a count
//
// The real worker, engine and browser are checked by test:worker.
//
// Run: npx tsx scripts/verify-client.ts
let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
// the client's module is typed against the DOM (Worker, ImageBitmap); this script's typecheck
// has Node's lib, so it is imported by a specifier the typecheck does not follow
const entry = (path: string): Promise<any> => import(path)
const { connectWorker } = await entry('../src/worker/client')
const tick = (ms = 0): Promise<void> => new Promise((r) => setTimeout(r, ms))

// ImageBitmap and createImageBitmap as far as the client uses them
class FakeBitmap {
  width = 8
  height = 8
  closed = false
  close(): void {
    this.closed = true
    this.width = 0
    this.height = 0
  }
}
const g = globalThis as unknown as Record<string, unknown>
g.ImageBitmap = FakeBitmap
const made: FakeBitmap[] = []
g.createImageBitmap = async (): Promise<FakeBitmap> => {
  const b = new FakeBitmap()
  made.push(b)
  return b
}

type Msg = Record<string, any>
const CAPS = { useSubgroups: true, subgroupSize: 32, kvCache: 'q8', activation: 'int8', nativeF16Scales: true, overflow: 'error', maxSeqLen: 4096, adapter: {}, limits: { maxStorageBufferBindingSize: 1, maxComputeWorkgroupStorageSize: 1 }, timestampQuery: false }
const result = (extra: Msg = {}): Msg => ({ text: 'x', thinkText: '', toolCalls: [], tokens: [1], inputTokenIds: [2], finishReason: 'stop', reusedCache: false, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, ...extra })

/** A worker whose host part is written here: load answers at once; a send streams a text event
 *  every 2 ms until 200 or an abort, then answers with `answer()`'s result. */
function fakeWorker(o: { answer?: (aborted: boolean) => Msg; failPost?: (m: Msg) => boolean } = {}) {
  const listeners = new Map<string, ((e: { data: unknown }) => void)[]>()
  const posted: Msg[] = []
  const aborted = new Set<number>()
  const reply = (m: Msg): void => void setTimeout(() => { for (const f of listeners.get('message') ?? []) f({ data: { bitgpuWorker: 1, ...m } }) })
  const worker = {
    postMessage(m: Msg): void {
      if (o.failPost?.(m)) throw new DOMException('could not be cloned', 'DataCloneError')
      posted.push(m)
      if (m.type === 'abort') return void aborted.add(m.id)
      if (m.type === 'load' || m.type === 'loadVision') return reply({ type: 'ok', id: m.id, value: { caps: CAPS } })
      if (m.type === 'send') {
        void (async () => {
          let n = 0
          while (n < 200 && !aborted.has(m.id) && !m.aborted) {
            await tick(2)
            reply({ type: 'text', id: m.id, delta: 'w ' })
            n++
          }
          reply({ type: 'ok', id: m.id, value: { result: (o.answer ?? (() => result()))(aborted.has(m.id) || m.aborted), caps: CAPS } })
        })()
      }
    },
    addEventListener(t: string, f: (e: { data: unknown }) => void): void {
      listeners.set(t, [...(listeners.get(t) ?? []), f])
    },
    terminate(): void {},
  }
  return { worker, posted, aborted }
}

console.log('bitgpu/worker client (fake worker)')
{
  const fw = fakeWorker({ answer: (ab) => result({ finishReason: ab ? 'abort' : 'stop' }) })
  const client = connectWorker(fw.worker)
  const chat = await client.load({ engine: { modelUrl: 'm' }, chat: {} })
  // break after the first delta
  let got = ''
  const t0 = performance.now()
  for await (const d of chat.stream([{ role: 'user', content: 'a' }])) {
    got += d
    break
  }
  await tick(5)
  const sendId = fw.posted.filter((m) => m.type === 'send').at(-1)!.id
  check('stream(): a break posts an abort for the turn at once', got.length > 0 && fw.aborted.has(sendId) && performance.now() - t0 < 200, `${(performance.now() - t0).toFixed(0)} ms`)
  const texts = fw.posted.length
  const next = await chat.send([{ role: 'user', content: 'b' }])
  check('... and the next call works', next.finishReason === 'stop' && fw.posted.length === texts + 1)
  // return() before the first next()
  const it = chat.stream([{ role: 'user', content: 'c' }])
  await it.return(undefined)
  await tick(5)
  const id2 = fw.posted.filter((m) => m.type === 'send').at(-1)!.id
  check('stream(): return() before the first next() aborts the turn too', fw.aborted.has(id2) || fw.posted.find((m) => m.id === id2)?.aborted === true)
  // a full stream is not aborted
  let all = ''
  const g2 = chat.stream([{ role: 'user', content: 'd' }])
  let fin: Msg | undefined
  for (;;) {
    const x = await g2.next()
    if (x.done) {
      fin = x.value
      break
    }
    all += x.value
  }
  const id3 = fw.posted.filter((m) => m.type === 'send').at(-1)!.id
  check('stream() read to its end: no abort, the result as its return value', !fw.aborted.has(id3) && fin?.finishReason === 'stop' && all === 'w '.repeat(200))
}
{
  // one long-lived signal over many calls: its listeners do not pile up
  const fw = fakeWorker()
  const client = connectWorker(fw.worker)
  const ac = new AbortController()
  let live = 0
  const add = ac.signal.addEventListener.bind(ac.signal)
  const remove = ac.signal.removeEventListener.bind(ac.signal)
  ac.signal.addEventListener = ((t: string, f: EventListener, o?: AddEventListenerOptions) => {
    if (t === 'abort') live++
    add(t, f, o)
  }) as typeof ac.signal.addEventListener
  ac.signal.removeEventListener = ((t: string, f: EventListener) => {
    if (t === 'abort') live--
    remove(t, f)
  }) as typeof ac.signal.removeEventListener
  const chat = await client.load({ engine: { modelUrl: 'm' }, chat: {}, signal: ac.signal })
  const afterLoad = live
  for (let i = 0; i < 5; i++) await chat.send([{ role: 'user', content: 'a' }], { signal: ac.signal })
  for (let i = 0; i < 3; i++) for await (const _ of chat.stream([{ role: 'user', content: 'a' }], { signal: ac.signal })) void _
  await chat.loadVision({ signal: ac.signal })
  await tick(5)
  check('a long-lived signal: no abort listener is left once load / send / stream / loadVision settle (0.30.0 kept one per call)', afterLoad === 0 && live === 0, `${live} left`)
}
{
  // pictures: ImageBitmaps made here are closed when the message is not posted
  const fw = fakeWorker({ failPost: (m) => m.type === 'send' && JSON.stringify(m.messages).includes('refuse me') })
  const client = connectWorker(fw.worker)
  const chat = await client.load({ engine: { modelUrl: 'm' }, chat: {} })
  const pic = (image: unknown, text = 'see'): Msg[] => [{ role: 'user', content: [{ type: 'image', image }, { type: 'text', text }] }]
  const closedBitmap = new FakeBitmap()
  closedBitmap.close()
  made.length = 0
  const e1 = await chat.send([{ role: 'user', content: [{ type: 'image', image: { some: 'canvas' } }, { type: 'image', image: closedBitmap }] }]).catch((e: unknown) => e)
  check('a later picture fails: the ImageBitmap made for an earlier one is closed', e1 instanceof TypeError && made.length === 1 && made[0].closed, String(e1))
  made.length = 0
  const e2 = await chat.send(pic({ another: 'canvas' }, 'refuse me')).catch((e: unknown) => e)
  check('postMessage throws: the ImageBitmap made for the message is closed', (e2 as Error)?.name === 'DataCloneError' && made.length === 1 && made[0].closed, String(e2))
  made.length = 0
  const own = new FakeBitmap()
  const r = await chat.send(pic({ third: 'canvas' }))
  const r2 = await chat.send(pic(own))
  check("a posted message: the made ImageBitmap is not closed here, nor the app's own", r.finishReason === 'stop' && r2.finishReason === 'stop' && made.length === 1 && !made[0].closed && !own.closed)
}
{
  // contextTokens across versions
  const on = async (extra: Msg): Promise<unknown> => {
    const fw = fakeWorker({ answer: () => result(extra) })
    const chat = await connectWorker(fw.worker).load({ engine: { modelUrl: 'm' }, chat: {} })
    return chat.send([{ role: 'user', content: 'a' }]).catch((e: unknown) => e)
  }
  const a = (await on({ contextTokens: 42 })) as Msg
  const b = (await on({})) as Msg
  const c = (await on({ contextTokens: -1 })) as Error
  check('contextTokens from the worker reaches the page', a.contextTokens === 42)
  check('a 0.30.0 worker (no contextTokens): the result arrives without it', b.finishReason === 'stop' && !('contextTokens' in b))
  check('a contextTokens that is not a count is refused like any malformed answer', /wrong shape/.test(c?.message ?? ''), c?.message)
}

console.log(failures === 0 ? '\nCLIENT PASS' : `\n${failures} CLIENT CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
