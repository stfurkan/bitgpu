// bitgpu/worker/host: the inside of a worker that runs bitgpu for a page (bitgpu/worker).
//
//   // llm.worker.js
//   import { serveWorker } from 'bitgpu/worker/host'
//   serveWorker()
//
// Pictures and caching are opt-in, so a text-only worker bundles neither:
//
//   import { createVision } from 'bitgpu/vision'
//   import { openModelCache } from 'bitgpu/cache'
//   serveWorker({ vision: createVision, cache: openModelCache })
//
// The engine, the chat layer, the vision encoder and the cache all live here; the page holds a
// client that posts requests (src/worker/protocol.ts) and gets events and results back. This
// file imports `bitgpu` and `bitgpu/chat` as the package's own entries (the build keeps them as
// imports of ./index.js and ./chat.js), so nothing of them is copied into it. See docs/worker.md.
import { checkWebGPU, createEngine } from '../index'
import type { DeviceLostInfo, Engine, EngineOptions, LoadProgress } from '../index'
import { createChat, createRecoverableChat } from '../chat/index'
import type { Chat, ChatOptions, ChatSendOptions, ChatSnapshot, RecoverableParts } from '../chat/index'
import type { createVision, Vision, VisionOptions } from '../vision/index'
import type { ModelCache, ModelCacheOptions } from '../cache/index'
import { fetchJson } from '../fetch'
import type { ImageRef, Reply, Request, WireError } from './protocol'

const PROTOCOL = 1 // src/worker/protocol.ts
const WHO = 'bitgpu/worker'

/** Options for {@link serveWorker}: the optional parts, passed in so that a worker that does not
 *  use them does not bundle them. */
export interface ServeWorkerOptions {
  /** `createVision` from `bitgpu/vision`: enables pictures (`load({ vision })` and
   *  `loadVision()` on the page). */
  vision?: typeof createVision
  /** `openModelCache` from `bitgpu/cache`: enables `load({ cache })`, which keeps the model files
   *  in this origin's storage (opened here, in the worker). */
  cache?: (o?: ModelCacheOptions) => Promise<ModelCache>
}

type Scope = {
  postMessage(m: unknown, transfer?: Transferable[]): void
  addEventListener(type: string, fn: (e: { data?: unknown; reason?: unknown }) => void): void
  close?: () => void
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null
const isInt = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) > 0

/** An error as it crosses to the page (name and message; info for DeviceLostError). */
function wire(e: unknown): WireError {
  if (isObj(e) && typeof e.name === 'string') {
    const out: WireError = { name: e.name, message: String(e.message ?? '') }
    const info = e.info as Record<string, unknown> | undefined
    if (isObj(info) && typeof info.reason === 'string') out.info = { reason: info.reason, message: String(info.message ?? '') }
    return out
  }
  return { name: 'Error', message: String(e) }
}
const fail = (message: string): Error => new Error(`${WHO}: ${message}`)
const abortError = (message = 'aborted'): DOMException => new DOMException(message, 'AbortError')

/** One engine and what runs on it. With `recover`, a device loss replaces it with another. */
interface Incarnation {
  engine: Engine
  vision: Vision | null
  /** set before this host disposes the engine itself, so its `lost` is not reported */
  released: boolean
}

/** What one load() made: the chat the page talks to, and the engine under it now. */
interface Loaded {
  gen: number
  chat: Chat
  inc: Incarnation
  /** whether pictures were asked for (at load or by loadVision): a recovery makes the encoder again */
  visionWanted: boolean
  visionOpts: VisionOptions
  visionLoading: Promise<void> | null
  cache: ModelCache | null
  /** whether a device loss is recovered (createRecoverableChat) */
  recover: boolean
  /** the load's controller: aborting it stops downloads still running for this chat */
  ctl: AbortController
  release: () => void
}

/** Serve bitgpu to the page that started this worker (see bitgpu/worker's `connectWorker`).
 *  Call it once, at the top level of the worker's module. */
export function serveWorker(o: ServeWorkerOptions = {}): void {
  const scope = globalThis as unknown as Scope
  const post = (m: Reply, transfer: Transferable[] = []): void => scope.postMessage({ bitgpuWorker: PROTOCOL, ...m }, transfer)
  const ok = (id: number, value?: unknown, transfer?: Transferable[]): void => post({ type: 'ok', id, value }, transfer)
  const err = (id: number, e: unknown, extra?: Partial<WireError>): void => post({ type: 'error', id, error: { ...wire(e), ...extra } })

  /** the pictures the page has sent, by the number it gave each */
  const images = new Map<number, unknown>()
  /** a controller per request that can be aborted (load, send, loadVision), by request id */
  const controllers = new Map<number, AbortController>()
  /** the controllers of the current chat's requests (send, loadVision) */
  const chatCtls = new Set<AbortController>()
  /** the requests running on the current chat, to stop and wait for before it is replaced */
  const running = new Set<Promise<unknown>>()
  let cur: Loaded | null = null
  /** load / dispose, one after another */
  let lifecycle: Promise<unknown> = Promise.resolve()
  /** the load running now, so a later one can stop it */
  let loading: { ctl: AbortController } | null = null
  let closed = false

  const capsOf = (e: Engine): unknown => {
    const c = e.capabilities
    return { ...c, adapter: { ...c.adapter }, limits: { ...c.limits }, ...(c.sampling ? { sampling: { ...c.sampling } } : {}) }
  }
  /** Keep the pictures a request carries, before anything else looks at it (a request that
   *  fails still delivered them; the page names them by number from now on). */
  const keepImages = (messages: unknown): void => {
    if (!Array.isArray(messages)) return
    for (const m of messages)
      if (isObj(m) && Array.isArray(m.content))
        for (const part of m.content as unknown[])
          if (isObj(part) && part.type === 'image' && isObj(part.image) && isInt(part.image.bitgpuImage) && 'src' in part.image) images.set(part.image.bitgpuImage, part.image.src)
  }
  /** a picture-bearing message list with the page's references replaced by the pictures */
  const unref = (messages: unknown[]): unknown[] =>
    messages.map((m) => {
      if (!isObj(m) || !Array.isArray(m.content)) return m
      return {
        ...m,
        content: m.content.map((part: unknown) => {
          if (!isObj(part) || part.type !== 'image' || !isObj(part.image) || !isInt((part.image as unknown as ImageRef).bitgpuImage)) return part
          const ref = part.image as unknown as ImageRef
          if (!images.has(ref.bitgpuImage)) throw fail(`picture ${ref.bitgpuImage} is no longer held by the worker`)
          return { ...part, image: images.get(ref.bitgpuImage) }
        }),
      }
    })

  // ---- teardown of what a load made ----
  /** Stop the current chat's requests, wait for them, then free its vision encoder and engine
   *  (the device and every buffer on it). */
  async function teardown(): Promise<void> {
    const c = cur
    if (!c) return
    cur = null
    const why = fail('this chat was replaced by a later load()')
    c.ctl.abort(why)
    for (const ctl of chatCtls) ctl.abort(why)
    const stop = Promise.allSettled([...running])
    // a request that does not stop (a recovery pausing between attempts) is not waited for long
    await Promise.race([stop, new Promise((r) => setTimeout(r, 5000))])
    c.release()
  }

  // ---- load ----
  async function load(m: Extract<Request, { type: 'load' }>, ctl: AbortController): Promise<Loaded> {
    if (m.vision && !o.vision) throw fail("this worker serves no pictures: serveWorker({ vision: createVision }) with createVision from 'bitgpu/vision'")
    if (m.cache && !o.cache) throw fail("this worker keeps no cache: serveWorker({ cache }) with the opener from 'bitgpu/cache'")
    const signal = ctl.signal
    const stopped = (): void => {
      if (signal.aborted) throw signal.reason ?? abortError()
    }
    await teardown()
    stopped()
    const cache = m.cache ? await o.cache!({ ...(m.cache as ModelCacheOptions), signal }) : null
    stopped()
    const engineOpts = m.engine as EngineOptions
    const chatOpts = m.chat as ChatOptions
    const L: Loaded = {
      gen: m.gen,
      chat: null as unknown as Chat,
      inc: null as unknown as Incarnation,
      visionWanted: !!m.vision,
      visionOpts: (isObj(m.vision) ? m.vision : {}) as VisionOptions,
      visionLoading: null,
      cache,
      recover: !!m.recover,
      ctl,
      release: () => {},
    }
    let first = true
    const tokenizerFetch = cache ? cache.fetchJson : (url: string): Promise<unknown> => fetchJson(url, 'bitgpu/chat', { signal })
    /** a new engine with its chat and (when wanted) its vision encoder */
    const create = async (): Promise<RecoverableParts & { inc: Incarnation }> => {
      const initial = first
      first = false
      const engine = await createEngine({
        ...engineOpts,
        ...(cache ? { fetchJson: cache.fetchJson, fetchArrayBuffer: cache.fetchArrayBuffer, fetchStream: cache.fetchStream } : {}),
        onProgress: (p: LoadProgress) => {
          stopped() // a throw here ends the load; the engine frees what it made
          if (initial && m.progress) post({ type: 'progress', id: m.id, p: { ...p } })
        },
      })
      const inc: Incarnation = { engine, vision: null, released: false }
      try {
        stopped()
        const visionProxy = {
          encode: (image: never, eo?: { signal?: AbortSignal }) =>
            inc.vision
              ? inc.vision.encode(image, eo)
              : Promise.reject(fail(o.vision ? 'a message holds a picture but no vision encoder is loaded: call loadVision() on the chat first, or pass vision to load()' : "a message holds a picture but this worker serves no pictures: serveWorker({ vision: createVision }) with createVision from 'bitgpu/vision'")),
          // countTokens of a picture not encoded yet (nothing to plan with until loadVision)
          plan: (w: number, h: number) => inc.vision?.plan(w, h),
        }
        const [chat] = await Promise.all([
          createChat(engine, { ...chatOpts, fetchJson: tokenizerFetch, vision: visionProxy }),
          L.visionWanted
            ? o.vision!(engine, {
                ...L.visionOpts,
                ...(cache ? { fetchStream: cache.fetchStream } : {}),
                signal,
                ...(initial && m.visionProgress ? { onProgress: (loaded: number, total: number) => post({ type: 'vprogress', id: m.id, loaded, total }) } : {}),
              }).then((v) => void (inc.vision = v))
            : null,
        ])
        stopped()
        watch(inc)
        return { engine, chat, inc, dispose: () => releaseInc(inc) }
      } catch (e) {
        releaseInc(inc)
        throw e
      }
    }
    const rec = m.recover
    if (rec) {
      L.chat = await createRecoverableChat({
        create: async () => {
          const parts = await create()
          L.inc = parts.inc
          return parts
        },
        ...(rec.retry ? { retry: rec.retry as 'before-output' | 'never' } : {}),
        ...(rec.maxRecoveries !== undefined ? { maxRecoveries: rec.maxRecoveries } : {}),
        waitForVisible: false,
        onRecover: (e) => post({ type: 'recover', gen: m.gen, attempt: e.attempt, info: { reason: e.info.reason, message: e.info.message }, caps: capsOf(L.inc.engine) }),
      })
      const rc = L.chat as Chat & { dispose(): void }
      L.release = () => rc.dispose()
    } else {
      const parts = await create()
      L.chat = parts.chat
      L.inc = parts.inc
      L.release = () => releaseInc(L.inc)
    }
    cur = L
    return L
  }

  function releaseInc(inc: Incarnation): void {
    if (inc.released) return
    inc.released = true
    try {
      inc.vision?.dispose()
    } catch {
      // the device may be gone already
    }
    try {
      inc.engine.dispose()
    } catch {
      // the same
    }
  }

  /** Report a device loss (not a dispose of this host's own) to the page. */
  function watch(inc: Incarnation): void {
    void inc.engine.lost.then((info: DeviceLostInfo) => {
      if (inc.released) return
      try {
        ;(inc.engine as { alive?: () => void }).alive?.()
        return // disposed by someone else, not lost
      } catch {
        // lost
      }
      const L = cur
      const gen = L && L.inc === inc ? L.gen : -1
      if (gen < 0) return
      post({ type: 'lost', gen, info: { reason: String(info.reason), message: String(info.message) }, recovering: L!.recover })
    })
  }

  // ---- requests on the chat ----
  const chatOf = (gen: unknown): Loaded => {
    if (!cur) throw fail('no model is loaded (call load() first)')
    if (gen !== cur.gen) throw fail('this chat was replaced by a later load()')
    return cur
  }
  /** run `fn` as a request of the current chat (stopped and waited for by a later load) */
  const track = <T>(p: Promise<T>): Promise<T> => {
    running.add(p)
    const done = (): void => void running.delete(p)
    p.then(done, done)
    return p
  }

  async function handle(m: Request): Promise<void> {
    switch (m.type) {
      case 'load': {
        if (!isInt(m.gen) || !isObj(m.engine) || !isObj(m.chat)) throw fail('a load request needs gen, engine and chat')
        const ctl = new AbortController()
        controllers.set(m.id, ctl)
        loading?.ctl.abort(fail('this load was replaced by a later load()'))
        const mine = { ctl }
        loading = mine
        const run = lifecycle.then(() => load(m, ctl))
        lifecycle = run.catch(() => {})
        try {
          const L = await run
          ok(m.id, { caps: capsOf(L.inc.engine) })
        } finally {
          controllers.delete(m.id)
          if (loading === mine) loading = null
        }
        return
      }
      case 'send': {
        const L = chatOf(m.gen)
        if (!Array.isArray(m.messages) || !isObj(m.opts)) throw fail('a send request needs messages and opts')
        const ctl = new AbortController()
        controllers.set(m.id, ctl)
        chatCtls.add(ctl)
        if (m.aborted) ctl.abort()
        let overflow: { promptTokenCount: number; maxSeqLen: number } | undefined
        try {
          const opts: ChatSendOptions = {
            ...(m.opts as ChatSendOptions),
            signal: ctl.signal,
            onText: (delta) => post({ type: 'text', id: m.id, delta }),
            onThink: (delta) => post({ type: 'think', id: m.id, delta }),
            onToolCall: (call) => post({ type: 'toolCall', id: m.id, call }),
            onOverflow: (info) => {
              overflow = { promptTokenCount: info.promptTokenCount, maxSeqLen: info.maxSeqLen }
              return null // the page's onOverflow decides (it runs there and sends again)
            },
          }
          const result = await track(L.chat.send(unref(m.messages) as never, opts))
          ok(m.id, { result, caps: capsOf(L.inc.engine) })
        } catch (e) {
          err(m.id, e, overflow ? { overflow } : undefined)
        } finally {
          controllers.delete(m.id)
          chatCtls.delete(ctl)
        }
        return
      }
      case 'prewarm': {
        const L = chatOf(m.gen)
        await track(L.chat.prewarm(unref(m.messages) as never, m.opts as never))
        ok(m.id, { caps: capsOf(L.inc.engine) })
        return
      }
      case 'countTokens': {
        const L = chatOf(m.gen)
        ok(m.id, L.chat.countTokens(unref(m.messages) as never, m.opts as never))
        return
      }
      case 'save': {
        const L = chatOf(m.gen)
        const snap = await track(L.chat.save(m.opts as never))
        ok(m.id, snap, snap ? [snap.engine.data] : [])
        return
      }
      case 'restore': {
        const L = chatOf(m.gen)
        await track(L.chat.restore(m.snapshot as ChatSnapshot))
        ok(m.id, { caps: capsOf(L.inc.engine) })
        return
      }
      case 'reset': {
        const L = chatOf(m.gen)
        L.chat.reset()
        ok(m.id, { caps: capsOf(L.inc.engine) })
        return
      }
      case 'loadVision': {
        const L = chatOf(m.gen)
        if (!o.vision) throw fail("this worker serves no pictures: serveWorker({ vision: createVision }) with createVision from 'bitgpu/vision'")
        const ctl = new AbortController()
        controllers.set(m.id, ctl)
        chatCtls.add(ctl)
        if (m.aborted) ctl.abort()
        try {
          await track(loadVision(L, m, ctl.signal))
          ok(m.id, { caps: capsOf(L.inc.engine) })
        } finally {
          controllers.delete(m.id)
          chatCtls.delete(ctl)
        }
        return
      }
      case 'checkWebGPU':
        ok(m.id, await checkWebGPU(m.opts as never))
        return
      case 'dispose': {
        loading?.ctl.abort(fail('the client was disposed'))
        const run = lifecycle.then(() => teardown())
        lifecycle = run.catch(() => {})
        await run
        images.clear()
        closed = true
        ok(m.id)
        return
      }
    }
  }

  /** The vision encoder of the current engine, made once (concurrent calls share it). */
  async function loadVision(L: Loaded, m: Extract<Request, { type: 'loadVision' }>, signal: AbortSignal): Promise<void> {
    if (L.inc.vision) return
    if (L.visionLoading) return L.visionLoading
    const vo = (isObj(m.opts) ? m.opts : {}) as VisionOptions
    const inc = L.inc
    const run = (async () => {
      const v = await o.vision!(inc.engine, {
        ...vo,
        ...(L.cache ? { fetchStream: L.cache.fetchStream } : {}),
        signal,
        ...(m.progress ? { onProgress: (loaded: number, total: number) => post({ type: 'vprogress', id: m.id, loaded, total }) } : {}),
      })
      if (inc.released || cur !== L) {
        v.dispose() // the engine it was made for is gone; a recovered one made its own
        if (cur !== L) throw fail('this chat was replaced by a later load()')
        return
      }
      inc.vision = v
      L.visionWanted = true
      L.visionOpts = vo
    })()
    L.visionLoading = run
    const clear = (): void => {
      if (L.visionLoading === run) L.visionLoading = null
    }
    run.then(clear, clear)
    return run
  }

  scope.addEventListener('message', (ev) => {
    const m = ev.data
    if (!isObj(m) || !('bitgpuWorker' in m)) return // not ours: the app's own messages
    const id = isInt(m.id) ? m.id : 0
    if (m.bitgpuWorker !== PROTOCOL) {
      if (id) err(id, fail(`the page speaks protocol ${String(m.bitgpuWorker)}, this worker ${PROTOCOL}: bitgpu/worker and bitgpu/worker/host must be the same bitgpu version`))
      return
    }
    if (m.type === 'abort') {
      if (id) controllers.get(id)?.abort()
      return
    }
    if (m.type === 'release') {
      if (Array.isArray(m.images)) for (const k of m.images) images.delete(k as number)
      return
    }
    if (!id) return // a request without an id cannot be answered
    keepImages(m.messages)
    const known = ['load', 'send', 'prewarm', 'countTokens', 'save', 'restore', 'reset', 'loadVision', 'checkWebGPU', 'dispose']
    if (typeof m.type !== 'string' || !known.includes(m.type)) {
      err(id, fail(`unknown request type ${JSON.stringify(m.type)} (protocol ${PROTOCOL})`))
      return
    }
    if (closed && m.type !== 'checkWebGPU') {
      err(id, fail('the client was disposed'))
      return
    }
    handle(m as unknown as Request).catch((e: unknown) => err(id, e))
  })
  // A rejection nothing handled leaves this worker in a state the page cannot know: tell it, and
  // the page fails every pending call instead of waiting for answers that may never come.
  scope.addEventListener('unhandledrejection', (ev) => post({ type: 'fatal', error: { ...wire(ev.reason), message: `unhandled rejection in the worker: ${wire(ev.reason).message}` } }))
  const close = scope.close
  if (typeof close === 'function')
    scope.close = () => {
      post({ type: 'fatal', error: { name: 'Error', message: 'the worker closed itself' } })
      close.call(scope)
    }
  post({ type: 'ready', version: PROTOCOL, vision: !!o.vision, cache: !!o.cache })
}
