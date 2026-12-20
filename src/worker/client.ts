// bitgpu/worker: run bitgpu in a Web Worker and talk to it from the page.
//
//   // the page
//   import { connectWorker } from 'bitgpu/worker'
//   const client = connectWorker(new Worker(new URL('./llm.worker.js', import.meta.url), { type: 'module' }))
//   const chat = await client.load({ engine: { modelUrl }, chat: { modelUrl } })
//   for await (const d of chat.stream(messages)) out.textContent += d
//
//   // llm.worker.js
//   import { serveWorker } from 'bitgpu/worker/host'
//   serveWorker()
//
// The engine, the chat layer, the vision encoder and the cache live in the worker; this side only
// posts requests and turns the answers back into promises, callbacks and async iterators. It
// holds no engine, chat, tokenizer or shader code (`npm run check:bundle`): the one thing it
// shares with `bitgpu` is the error classes, from a small common chunk, so `instanceof
// DeviceLostError` holds for an error that crossed from the worker. See docs/worker.md.
import { DeviceLostError, GpuOutOfMemoryError, WebGPUUnavailableError } from '../errors'
import type { DeviceLostInfo, EngineCapabilities, EngineOptions, LoadProgress, WebGPUSupport } from '../index'
import type { ChatMessage, ChatOptions, ChatResult, ChatSendOptions, ChatSnapshot, ChatTool, ReasoningEffort, ToolCall } from '../chat/index'
import type { VisionOptions } from '../vision/index'
import type { ImageRef, Request, WireError } from './protocol'

/** A request as it is built, before its id is added. */
type Body = Request extends infer R ? (R extends unknown ? Omit<R, 'id'> : never) : never
/** Builds a request: may add transferables, steps to run once it is posted (`after`) and steps
 *  to run if it is not (`undo`: it failed to build or post, or was settled meanwhile). */
type Build = (transfer: Transferable[], after: (() => void)[], undo: (() => void)[]) => Promise<Body> | Body

const PROTOCOL = 1 // src/worker/protocol.ts
const WHO = 'bitgpu/worker'

/** `createEngine`'s options that can cross to the worker: everything but the functions (the
 *  fetch overrides, onProgress and onDeviceLost; use `cache`, `onProgress` and
 *  {@link WorkerClient.lost} of {@link WorkerClient.load} instead). An in-memory `manifest` and
 *  `aux` are copied. */
export type WorkerEngineOptions = Omit<EngineOptions, 'fetchJson' | 'fetchArrayBuffer' | 'fetchStream' | 'onProgress' | 'onDeviceLost'>
/** `createChat`'s options that can cross to the worker: the tokenizer's URLs or the preloaded
 *  tokenizer files (copied). */
export type WorkerChatOptions = Omit<ChatOptions, 'fetchJson' | 'vision'>
/** `createVision`'s options that can cross to the worker. */
export type WorkerVisionOptions = Omit<VisionOptions, 'fetchStream' | 'onProgress' | 'signal'>
/** The options of `chat.countTokens`. */
export interface WorkerCountOptions {
  addGenerationPrompt?: boolean
  think?: boolean
  tools?: ChatTool[]
  reasoningEffort?: ReasoningEffort
  preserveThinking?: boolean
  /** As in Chat.countTokens: the count of a picture not encoded yet whose size the worker cannot
   *  read or plan (a Blob, or no encoder loaded yet). A worker host from 0.30.x ignores it. */
  imageTokens?: number
}

/** Options for {@link WorkerClient.load}. */
export interface WorkerLoadOptions {
  engine: WorkerEngineOptions
  chat: WorkerChatOptions
  /** Load the vision encoder too (`true`: with its defaults). Leave it out and call
   *  {@link RemoteChat.loadVision} when the first picture comes, so the vision file is
   *  downloaded only then. Needs a host given `createVision`. */
  vision?: WorkerVisionOptions | true
  /** Read the model files through `bitgpu/cache`, opened in the worker with these options.
   *  Needs a host given the cache opener. */
  cache?: { namespace?: string; backend?: 'auto' | 'opfs' | 'cache-api'; persist?: boolean }
  /** Replace the engine when its GPU device is lost (`createRecoverableChat` in the worker;
   *  `true` = its defaults): a call that had produced nothing runs again, one that had rejects
   *  with DeviceLostError, later calls work. `onRecover` is called on the page after each
   *  replacement. */
  recover?: boolean | { retry?: 'before-output' | 'never'; maxRecoveries?: number; onRecover?: (e: { attempt: number; info: DeviceLostInfo }) => void }
  /** The engine's load progress (the phases of `createEngine`'s onProgress). */
  onProgress?: (p: LoadProgress) => void
  /** Download progress of the vision file, when `vision` is given. */
  onVisionProgress?: (loaded: number, total: number) => void
  /** Stops the load: the worker frees what it made, and the promise rejects with the reason. */
  signal?: AbortSignal
}

/** A chat running in the worker: {@link https://github.com/stfurkan/bitgpu/blob/main/docs/chat.md | bitgpu/chat}'s
 *  Chat over messages. Calls queue in the worker as on a Chat; countTokens and reset are
 *  asynchronous here. */
export interface RemoteChat {
  /** As Chat.send: onText, onThink and onToolCall are called on the page, in order, before the
   *  promise resolves; `signal` aborts the turn in the worker; onOverflow runs on the page and
   *  its trimmed list is sent again. */
  send(messages: ChatMessage[], options?: ChatSendOptions): Promise<ChatResult>
  /** As Chat.stream: the visible text as an async generator, the result as its return value. */
  stream(messages: ChatMessage[], options?: ChatSendOptions): AsyncGenerator<string, ChatResult>
  prewarm(messages: ChatMessage[], options?: { tools?: ChatTool[] }): Promise<void>
  countTokens(messages: ChatMessage[], options?: WorkerCountOptions): Promise<number>
  /** As Chat.save; the KV buffer is transferred from the worker (no copy). */
  save(options?: { delta?: boolean }): Promise<ChatSnapshot | null>
  /** As Chat.restore. The snapshot's KV buffer is transferred to the worker: the snapshot cannot
   *  be restored a second time (keep a `structuredClone` of it for that). */
  restore(snapshot: ChatSnapshot): Promise<void>
  reset(): Promise<void>
  /** Load the vision encoder now (once; later calls resolve at once): for a chat loaded without
   *  `vision`, call it when the first picture comes. A message with a picture sent before it
   *  rejects. */
  loadVision(options?: WorkerVisionOptions & { onProgress?: (loaded: number, total: number) => void; signal?: AbortSignal }): Promise<void>
  /** The worker engine's capabilities, as of the last answer from the worker. */
  readonly capabilities: EngineCapabilities
}

/** What {@link connectWorker} returns. */
export interface WorkerClient {
  /** Load a model in the worker and return its chat. A second load() replaces the first: the
   *  calls of the first chat reject, then the worker frees its vision encoder and engine (the
   *  GPU device and every buffer on it), and only then loads the new model. */
  load(options: WorkerLoadOptions): Promise<RemoteChat>
  /** `checkWebGPU()` of `bitgpu`, run in the worker: the adapter the worker sees. */
  checkWebGPU(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<WebGPUSupport>
  /** Resolves when the GPU device of the engine loaded now is lost (another promise after each
   *  load() and each recovery). */
  readonly lost: Promise<DeviceLostInfo>
  /** Free the engine and the vision encoder in the worker, then terminate it. Pending calls
   *  reject at once; later calls reject. */
  dispose(): void
}

interface Pending {
  gen: number
  resolve: (v: unknown) => void
  reject: (e: unknown) => void
  /** an event for this request (progress, text, ...) */
  event?: (m: Record<string, unknown>) => void
  /** checks the `ok` value before it is used */
  check: (v: unknown) => boolean
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null
const isStr = (v: unknown): v is string => typeof v === 'string'
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const isInfo = (v: unknown): v is DeviceLostInfo => isObj(v) && isStr(v.reason) && isStr(v.message)
const fail = (message: string): Error => new Error(`${WHO}: ${message}`)
const PHASES = ['manifest', 'weights', 'aux', 'pipelines']
const FINISH = ['stop', 'length', 'abort', 'tool_calls']
// (contextTokens and reusedTokens are checked when present: a 0.30.0 host does not send the first, a 0.31 one the second)
const isResult = (r: unknown): r is ChatResult =>
  isObj(r) && isStr(r.text) && isStr(r.thinkText) && Array.isArray(r.toolCalls) && Array.isArray(r.tokens) && r.tokens.every(Number.isSafeInteger) && Array.isArray(r.inputTokenIds) && FINISH.includes(r.finishReason as string) && typeof r.reusedCache === 'boolean' && typeof r.prefillMs === 'number' && typeof r.decodeMs === 'number' && typeof r.tokensPerSecond === 'number' && (r.contextTokens === undefined || (Number.isSafeInteger(r.contextTokens) && (r.contextTokens as number) >= 0)) && (r.reusedTokens === undefined || (Number.isSafeInteger(r.reusedTokens) && (r.reusedTokens as number) >= 0))
const isCaps = (c: unknown): c is EngineCapabilities => isObj(c) && typeof c.useSubgroups === 'boolean' && isNum(c.maxSeqLen) && isStr(c.kvCache) && isStr(c.activation) && isObj(c.adapter) && isObj(c.limits)
const hasCaps = (v: unknown): boolean => isObj(v) && isCaps(v.caps)
const isSnapshot = (s: unknown): boolean => s === null || (isObj(s) && s.version === 1 && isObj(s.engine) && s.engine.data instanceof ArrayBuffer && Array.isArray(s.committed))
const isCall = (c: unknown): c is ToolCall => isObj(c) && isStr(c.name) && isObj(c.arguments)
const detached = (b: ArrayBuffer): boolean => (b as { detached?: boolean }).detached === true

/** The error a worker sent, as the class `bitgpu` exports where there is one. */
function unwire(e: WireError): Error {
  if (e.name === 'DeviceLostError' && isInfo(e.info)) return new DeviceLostError(e.info)
  if (e.name === 'WebGPUUnavailableError') return new WebGPUUnavailableError(e.message)
  if (e.name === 'GpuOutOfMemoryError') return new GpuOutOfMemoryError(e.message)
  if (e.name === 'AbortError') return new DOMException(e.message, 'AbortError')
  const out = new Error(e.message)
  if (e.name !== 'Error') out.name = e.name
  return out
}
const isWire = (e: unknown): e is WireError => isObj(e) && isStr(e.name) && isStr(e.message)

/** Throws when an options object holds a function (it cannot cross to the worker). */
function plain(o: object | undefined, what: string): void {
  if (!o) return
  for (const [k, v] of Object.entries(o)) if (typeof v === 'function') throw new TypeError(`${WHO}: ${what}.${k} is a function and cannot be sent to the worker`)
}

/** Connect to a worker that calls `serveWorker()` from `bitgpu/worker/host`. */
export function connectWorker(worker: Worker): WorkerClient {
  let seq = 0
  let gen = 0
  const pending = new Map<number, Pending>()
  /** set once the worker is unusable: every call rejects with it */
  let broken: Error | null = null
  let disposed = false
  // requests are posted in call order, after the pictures of each are prepared
  let outbox: Promise<unknown> = Promise.resolve()

  // ---- device loss ----
  let lostNow: { promise: Promise<DeviceLostInfo>; resolve: (i: DeviceLostInfo) => void; done: boolean } = newLost()
  function newLost(): typeof lostNow {
    let resolve!: (i: DeviceLostInfo) => void
    const promise = new Promise<DeviceLostInfo>((r) => (resolve = r))
    return { promise, resolve, done: false }
  }
  let onRecover: ((e: { attempt: number; info: DeviceLostInfo }) => void) | undefined
  let liveChat: { gen: number; caps: EngineCapabilities } | null = null

  // ---- pictures ----
  // Each picture object gets a number the first time a message holds it; its source crosses
  // once, and later messages name it by number, so the worker passes the SAME object to its
  // chat each turn (the chat keeps an object's encoding, so a picture is encoded once).
  const imageIds = new WeakMap<object, number>()
  let imageSeq = 0
  const released: number[] = []
  const registry =
    typeof FinalizationRegistry === 'function'
      ? new FinalizationRegistry<number>((id) => {
          released.push(id)
          if (released.length === 1) setTimeout(flushReleased, 0)
        })
      : null
  function flushReleased(): void {
    if (!released.length || broken || disposed) return
    try {
      worker.postMessage({ bitgpuWorker: PROTOCOL, type: 'release', images: released.splice(0) })
    } catch {
      // the worker is gone; nothing to release
    }
  }
  const isRaw = (s: object): boolean => ArrayBuffer.isView((s as { data?: unknown }).data) && isNum((s as { width?: unknown }).width)
  const isEncoded = (s: object): boolean => (s as { rows?: unknown }).rows instanceof Float32Array && Array.isArray((s as { grid?: unknown }).grid)
  /** The message list as it crosses: each picture replaced by its reference (and its source,
   *  the first time). ImageBitmaps are transferred; Blobs, raw pixels, ImageData and encoded
   *  rows are copied; other sources (an <img>, a canvas, ...) become an ImageBitmap here.
   *  `fresh` collects the pictures numbered by this message; they count as sent (see `sent`)
   *  only once the message is posted. `made` collects the ImageBitmaps made here (closed when
   *  the message is not posted). */
  async function lowerImages(messages: ChatMessage[], transfer: Transferable[], fresh: Map<object, number>, made: ImageBitmap[]): Promise<unknown[]> {
    const out: unknown[] = []
    for (const m of messages) {
      if (!isObj(m) || !Array.isArray(m.content)) {
        out.push(m)
        continue
      }
      const content: unknown[] = []
      for (const part of m.content) {
        if (!isObj(part) || part.type !== 'image' || !isObj(part.image)) {
          content.push(part)
          continue
        }
        const src = part.image as object
        let id = imageIds.get(src) ?? fresh.get(src)
        const ref: ImageRef = { bitgpuImage: id ?? 0 }
        if (id === undefined) {
          id = ++imageSeq
          ref.bitgpuImage = id
          fresh.set(src, id)
          let send: unknown = src
          if (typeof ImageBitmap !== 'undefined' && src instanceof ImageBitmap) {
            if (src.width === 0 && src.height === 0) throw new TypeError(`${WHO}: a picture is an ImageBitmap that was closed or transferred away`)
            if (!transfer.includes(src)) transfer.push(src)
          } else if (!(typeof Blob !== 'undefined' && src instanceof Blob) && !isRaw(src) && !isEncoded(src)) {
            // the options bitgpu/vision decodes with: the file's own values
            const bmp = await createImageBitmap(src as ImageBitmapSource, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
            made.push(bmp)
            transfer.push(bmp)
            send = bmp
          }
          ref.src = send
        }
        content.push({ ...part, image: ref })
      }
      out.push({ ...m, content })
    }
    return out
  }
  /** The pictures of a posted message now live in the worker. */
  const sent = (fresh: Map<object, number>): void => {
    for (const [src, id] of fresh) {
      imageIds.set(src, id)
      registry?.register(src, id)
    }
  }
  /** A request body built from a message list: its pictures lowered, counted as sent once
   *  posted. */
  const withImages =
    (messages: ChatMessage[], make: (ms: unknown[]) => Body): Build =>
    async (transfer, after, undo) => {
      const fresh = new Map<object, number>()
      const made: ImageBitmap[] = []
      undo.push(() => {
        for (const b of made) b.close() // a later picture or the post failed: free what was made for it
      })
      const ms = await lowerImages(messages, transfer, fresh, made)
      after.push(() => sent(fresh))
      return make(ms)
    }

  // ---- the connection ----
  function breakAll(e: Error): void {
    if (broken) return
    broken = e
    for (const p of pending.values()) p.reject(e)
    pending.clear()
    try {
      terminate() // its state is unknown: let the browser free its GPU memory
    } catch {
      // already gone
    }
  }
  const terminate = worker.terminate.bind(worker)
  // a terminate() by the app ends the client too (no event tells the page otherwise)
  worker.terminate = (): void => {
    breakAll(fail('the worker was terminated'))
    terminate()
  }

  worker.addEventListener('error', (ev: Event) => {
    const msg = (ev as ErrorEvent).message
    breakAll(fail(`the worker failed${msg ? `: ${msg}` : ' (an error in its script; see its console)'}`))
  })
  worker.addEventListener('messageerror', () => breakAll(fail('a message from the worker could not be read (messageerror)')))
  worker.addEventListener('message', (ev: MessageEvent) => {
    const m = ev.data
    if (!isObj(m) || !('bitgpuWorker' in m)) return // the app's own messages
    if (m.bitgpuWorker !== PROTOCOL) return breakAll(fail(`the worker speaks protocol ${String(m.bitgpuWorker)}, this page ${PROTOCOL}: bitgpu/worker and bitgpu/worker/host must be the same bitgpu version`))
    switch (m.type) {
      case 'ready':
        return
      case 'fatal':
        return breakAll(fail(isWire(m.error) ? m.error.message : 'the worker reported a fatal error'))
      case 'lost':
        if (isNum(m.gen) && m.gen === gen && isInfo(m.info) && !lostNow.done) {
          lostNow.done = true
          lostNow.resolve({ reason: m.info.reason, message: m.info.message })
        }
        return
      case 'recover':
        if (isNum(m.gen) && m.gen === gen && isNum(m.attempt) && isInfo(m.info)) {
          if (liveChat && liveChat.gen === gen && isCaps(m.caps)) liveChat.caps = m.caps
          lostNow = newLost()
          try {
            onRecover?.({ attempt: m.attempt, info: { reason: m.info.reason, message: m.info.message } })
          } catch {
            // an app callback must not break the connection
          }
        }
        return
    }
    const id = m.id as number
    const p = pending.get(id)
    if (!p) return // a request already settled (a replaced chat, a dispose)
    if (m.type === 'ok') {
      pending.delete(id)
      if (!p.check(m.value)) return p.reject(fail(`the worker sent an answer of the wrong shape`))
      return p.resolve(m.value)
    }
    if (m.type === 'error') {
      pending.delete(id)
      if (!isWire(m.error)) return p.reject(fail('the worker sent an error of the wrong shape'))
      const e = unwire(m.error)
      const ov = m.error.overflow as unknown
      if (isObj(ov) && isNum(ov.promptTokenCount) && isNum(ov.maxSeqLen)) (e as { overflow?: unknown }).overflow = { promptTokenCount: ov.promptTokenCount, maxSeqLen: ov.maxSeqLen }
      return p.reject(e)
    }
    p.event?.(m)
  })

  /** Post a request; resolves with its checked `ok` value. Requests are built and posted in call
   *  order; `build` may add transferables and steps to run once the request is posted. */
  function request<T>(build: Build, o: { gen?: number; check: (v: unknown) => boolean; event?: Pending['event']; onPosted?: (id: number) => void; settled?: () => void }): Promise<T> {
    if (disposed || broken) {
      o.settled?.()
      return Promise.reject(disposed ? fail('the client was disposed') : broken)
    }
    const id = ++seq
    const p = new Promise<T>((resolve, reject) => {
      pending.set(id, { gen: o.gen ?? -1, resolve: resolve as (v: unknown) => void, reject, check: o.check, ...(o.event ? { event: o.event } : {}) })
      const run = outbox.then(async () => {
        if (!pending.has(id)) return // settled meanwhile (a dispose, a failed worker, a replaced chat)
        const transfer: Transferable[] = []
        const after: (() => void)[] = []
        const undo: (() => void)[] = []
        try {
          const body = await build(transfer, after, undo)
          if (!pending.has(id)) {
            for (const f of undo) f()
            return
          }
          worker.postMessage({ bitgpuWorker: PROTOCOL, ...body, id }, transfer)
        } catch (e) {
          for (const f of undo) f()
          throw e
        }
        for (const f of after) f()
        o.onPosted?.(id)
      })
      outbox = run.catch(() => {})
      run.catch((e: unknown) => {
        // the request could not be built or posted (a picture that is closed, data that cannot
        // be cloned): only this call fails
        if (pending.delete(id)) reject(e)
      })
    })
    if (o.settled) p.then(o.settled, o.settled)
    return p
  }
  /** Ask the worker to abort request `id` once it has been posted (else the request carries it).
   *  `done` removes the listener once the request has settled (an app may pass one long-lived
   *  signal to many calls). */
  const abortWhenPosted = (signal: AbortSignal | undefined): { posted: (id: number) => void; done: () => void } => {
    let postedId = 0
    const onAbort = (): void => {
      if (postedId && pending.has(postedId) && !broken) worker.postMessage({ bitgpuWorker: PROTOCOL, type: 'abort', id: postedId })
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    return { posted: (id) => void (postedId = id), done: () => signal?.removeEventListener('abort', onAbort) }
  }

  const lastCaps = new Map<number, EngineCapabilities>()
  function makeChat(myGen: number): RemoteChat {
    const live = (): Error | null => (myGen !== gen ? fail('this chat was replaced by a later load()') : null)
    const call = <T>(build: Build, o: Omit<Parameters<typeof request>[1], 'gen'>): Promise<T> => {
      const e = live()
      if (e) {
        o.settled?.()
        return Promise.reject(e)
      }
      return request<T>(build, { ...o, gen: myGen })
    }
    const takeCaps = (v: unknown): void => {
      if (isObj(v) && isCaps(v.caps) && liveChat?.gen === myGen) liveChat.caps = v.caps
    }

    const sendOnce = (messages: ChatMessage[], so: ChatSendOptions): Promise<ChatResult> => {
      const { onText, onThink, onToolCall, onOverflow, signal, ...rest } = so
      void onOverflow
      plain(rest, 'send options')
      const ab = abortWhenPosted(signal)
      return call<{ result: ChatResult; caps: EngineCapabilities }>(
        withImages(messages, (ms) => ({ type: 'send', gen: myGen, messages: ms, opts: rest, aborted: !!signal?.aborted })),
        {
          check: (v) => isObj(v) && isResult(v.result) && isCaps(v.caps),
          event: (m) => {
            if ((m.type === 'text' || m.type === 'think') && isStr(m.delta)) (m.type === 'text' ? onText : onThink)?.(m.delta)
            else if (m.type === 'toolCall' && isCall(m.call)) onToolCall?.(m.call)
          },
          onPosted: ab.posted,
          settled: ab.done,
        },
      ).then((v) => {
        takeCaps(v)
        return v.result
      })
    }
    const send = async (messages: ChatMessage[], so: ChatSendOptions = {}): Promise<ChatResult> => {
      try {
        return await sendOnce(messages, so)
      } catch (e) {
        // bitgpu/chat's onOverflow, run here: one retry with the trimmed list, a full prefill
        const ov = (e as { overflow?: { promptTokenCount: number; maxSeqLen: number } }).overflow
        if (ov && so.onOverflow) {
          const trimmed = so.onOverflow(ov)
          if (trimmed && trimmed.length > 0) return sendOnce(trimmed, { ...so, onOverflow: undefined, reuseCache: false })
        }
        throw e
      }
    }

    return {
      send,
      stream(messages: ChatMessage[], options: ChatSendOptions = {}): AsyncGenerator<string, ChatResult> {
        // the same pump as Chat.stream (bitgpu/chat's streamOf; this bundle holds no chat code):
        // deltas queue in arrival order until read, and leaving early aborts the turn in the worker
        const queue: string[] = []
        let notify: (() => void) | null = null
        const wake = (): void => {
          notify?.()
          notify = null
        }
        let done = false
        let result: ChatResult | null = null
        let failed = false
        let error: unknown = null
        const left = new AbortController()
        const leave = (): void => {
          if (!done && !left.signal.aborted) left.abort(new DOMException('the stream was left before its end', 'AbortError'))
        }
        const run = send(messages, {
          ...options,
          signal: options.signal ? AbortSignal.any([options.signal, left.signal]) : left.signal,
          onText: (d) => {
            options.onText?.(d)
            queue.push(d)
            wake()
          },
        })
          .then((r) => void (result = r))
          .catch((e: unknown) => {
            failed = true
            error = e
          })
          .finally(() => {
            done = true
            wake()
          })
        async function* gen(): AsyncGenerator<string, ChatResult> {
          try {
            for (;;) {
              if (queue.length > 0) {
                yield queue.shift() as string
                continue
              }
              if (done) break
              await new Promise<void>((r) => (notify = r))
            }
            await run
            if (failed) throw error
            return result as ChatResult
          } finally {
            leave()
          }
        }
        const it = gen()
        const ret = it.return.bind(it)
        const thr = it.throw.bind(it)
        it.return = (v) => {
          leave()
          return ret(v)
        }
        it.throw = (e) => {
          leave()
          return thr(e)
        }
        return it
      },
      prewarm: async (messages, options = {}) => {
        plain(options, 'prewarm options')
        takeCaps(await call(withImages(messages, (ms) => ({ type: 'prewarm', gen: myGen, messages: ms, opts: options })), { check: hasCaps }))
      },
      countTokens: (messages, options = {}) => {
        try {
          plain(options, 'countTokens options')
        } catch (e) {
          return Promise.reject(e)
        }
        return call<number>(withImages(messages, (ms) => ({ type: 'countTokens', gen: myGen, messages: ms, opts: options })), { check: (v) => Number.isSafeInteger(v) && (v as number) >= 0 })
      },
      save: (options = {}) => call<ChatSnapshot | null>(() => ({ type: 'save', gen: myGen, opts: { ...(options.delta ? { delta: true } : {}) } }), { check: isSnapshot }),
      restore: async (snapshot) => {
        const data = isObj(snapshot) && isObj(snapshot.engine) ? snapshot.engine.data : null
        if (data instanceof ArrayBuffer && detached(data)) throw new TypeError(`${WHO}: this snapshot's KV buffer was transferred to the worker by an earlier restore() (restore a structuredClone of a snapshot to use it twice)`)
        takeCaps(
          await call(
            (transfer) => {
              if (data instanceof ArrayBuffer) transfer.push(data)
              return { type: 'restore', gen: myGen, snapshot }
            },
            { check: hasCaps },
          ),
        )
      },
      reset: async () => {
        takeCaps(await call(() => ({ type: 'reset', gen: myGen }), { check: hasCaps }))
      },
      loadVision: async (options = {}) => {
        const { onProgress, signal, ...rest } = options
        plain(rest, 'vision options')
        const ab = abortWhenPosted(signal)
        try {
          takeCaps(
            await call(() => ({ type: 'loadVision', gen: myGen, opts: rest, progress: !!onProgress, aborted: !!signal?.aborted }), {
              check: hasCaps,
              event: (m) => {
                if (m.type === 'vprogress' && isNum(m.loaded) && isNum(m.total)) onProgress?.(m.loaded, m.total)
              },
              onPosted: ab.posted,
              settled: ab.done,
            }),
          )
        } catch (e) {
          if (signal?.aborted && (e as Error)?.name === 'AbortError') throw signal.reason
          throw e
        }
      },
      get capabilities(): EngineCapabilities {
        return (liveChat?.gen === myGen ? liveChat.caps : lastCaps.get(myGen)) as EngineCapabilities
      },
    }
  }

  return {
    async load(o: WorkerLoadOptions): Promise<RemoteChat> {
      if (!isObj(o) || !isObj(o.engine) || !isObj(o.chat)) throw new TypeError(`${WHO}: load() needs { engine, chat }`)
      plain(o.engine, 'engine')
      plain(o.chat, 'chat')
      if (isObj(o.vision)) plain(o.vision, 'vision')
      if (o.cache) plain(o.cache, 'cache')
      const myGen = ++gen
      // the calls of the chat this load replaces end now
      const replaced = fail('this chat was replaced by a later load()')
      for (const [id, p] of pending)
        if (p.gen >= 0 && p.gen < myGen) {
          pending.delete(id)
          p.reject(replaced)
        }
      if (liveChat) lastCaps.set(liveChat.gen, liveChat.caps)
      liveChat = null
      lostNow = newLost()
      const rec = o.recover
      onRecover = isObj(rec) ? rec.onRecover : undefined
      const ab = abortWhenPosted(o.signal)
      try {
        const v = await request<{ caps: EngineCapabilities }>(
          () => ({
            type: 'load',
            gen: myGen,
            engine: o.engine,
            chat: o.chat,
            ...(o.vision ? { vision: o.vision === true ? {} : o.vision } : {}),
            ...(o.cache ? { cache: { ...o.cache } } : {}),
            ...(rec ? { recover: isObj(rec) ? { ...(rec.retry ? { retry: rec.retry } : {}), ...(rec.maxRecoveries !== undefined ? { maxRecoveries: rec.maxRecoveries } : {}) } : {} } : {}),
            progress: !!o.onProgress,
            visionProgress: !!o.onVisionProgress,
          }),
          {
            gen: myGen,
            check: hasCaps,
            event: (m) => {
              if (m.type === 'progress' && isObj(m.p) && PHASES.includes(m.p.phase as string)) {
                const p = m.p as Record<string, unknown>
                o.onProgress?.({ phase: p.phase as LoadProgress['phase'], ...(isNum(p.loaded) ? { loaded: p.loaded } : {}), ...(isNum(p.total) ? { total: p.total } : {}) })
              } else if (m.type === 'vprogress' && isNum(m.loaded) && isNum(m.total)) o.onVisionProgress?.(m.loaded, m.total)
            },
            onPosted: (id) => {
              ab.posted(id)
              if (o.signal?.aborted) worker.postMessage({ bitgpuWorker: PROTOCOL, type: 'abort', id })
            },
            settled: ab.done,
          },
        )
        if (myGen !== gen) throw replaced
        liveChat = { gen: myGen, caps: v.caps }
        return makeChat(myGen)
      } catch (e) {
        if (o.signal?.aborted && (e as Error)?.name === 'AbortError') throw o.signal.reason
        throw e
      }
    },
    checkWebGPU: (options = {}) => {
      if (disposed) return Promise.reject(fail('the client was disposed'))
      return request<WebGPUSupport>(() => ({ type: 'checkWebGPU', opts: { ...(options.powerPreference ? { powerPreference: options.powerPreference } : {}) } }), {
        check: (v) => isObj(v) && typeof v.available === 'boolean' && typeof v.isFallback === 'boolean',
      })
    },
    get lost(): Promise<DeviceLostInfo> {
      return lostNow.promise
    },
    dispose(): void {
      if (disposed) return
      const e = fail('the client was disposed')
      const wasBroken = broken
      for (const p of pending.values()) p.reject(e)
      pending.clear()
      if (wasBroken) {
        disposed = true
        return
      }
      // let the worker free its GPU device, then end it (at most 2 s later)
      const id = ++seq
      let ended = false
      const end = (): void => {
        if (ended) return
        ended = true
        try {
          terminate()
        } catch {
          // already gone
        }
      }
      pending.set(id, { gen: -1, resolve: end, reject: end, check: () => true })
      try {
        worker.postMessage({ bitgpuWorker: PROTOCOL, type: 'dispose', id })
      } catch {
        end()
      }
      setTimeout(end, 2000)
      disposed = true
    },
  }
}
