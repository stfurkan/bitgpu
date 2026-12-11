// createRecoverableChat: a Chat that outlives the GPU device. When the device is lost (a driver
// reset, a GPU process crash, the system reclaiming the GPU) the engine is gone for good (every
// call rejects with DeviceLostError); this wrapper releases it, creates a new engine and chat
// through the app's own `create()`, and carries on. It needs nothing saved: the app passes the
// whole message list on every send, so the first send on the new chat rebuilds the KV cache by
// prefilling it.
//
// What happens to a call when the device goes:
//   - nothing of its reply was handed out yet (no onText / onThink / onToolCall, no stream
//     delta): it runs again on the new chat, and its caller sees one ordinary reply;
//   - some of it was: it rejects with the DeviceLostError once the new chat is ready (never
//     emitting anything twice); the next call works;
//   - with retry: 'never', every call that was running or queued rejects that way.
// A loss while idle is noticed through engine.lost and recovered at once (after the page is
// visible again, unless waitForVisible is false). Recoveries in a row without a call completing
// in between are capped by maxRecoveries; past it the DeviceLostError reaches every call.
//
// No engine code here: errors are recognised by name, so this file adds nothing GPU-related to
// bitgpu/chat.
import type { DeviceLostInfo, Engine } from '../types'
import type { Chat, ChatResult, ChatSendOptions, ChatSnapshot } from './index'
import type { ChatMessage, ReasoningEffort } from './tokenizer'
import type { ChatTool } from './tools'

/** What {@link RecoverableChatOptions.create} returns: the engine and the chat on it, and
 *  optionally what else holds the device (a `bitgpu/vision` encoder) and how to release it all. */
export interface RecoverableParts {
  engine: Engine
  chat: Chat
  /** Released (`dispose()`) together with the engine on a recovery when `dispose` is not given. */
  vision?: { dispose(): void }
  /** Releases everything `create()` made; called instead of `vision.dispose()` + `engine.dispose()`. */
  dispose?: () => void
}

/** Options for {@link createRecoverableChat}. */
export interface RecoverableChatOptions {
  /** Makes an engine and a chat (and optionally a vision encoder): called once at the start and
   *  once per recovery. Load the weights through `bitgpu/cache` to keep a recovery from
   *  downloading them again. */
  create: () => Promise<RecoverableParts>
  /** 'before-output' (default): a call whose reply had not started is run again on the new
   *  chat; one whose reply had started rejects with the DeviceLostError. 'never': every call
   *  caught by the loss rejects with it (the chat is still recovered for the next call). */
  retry?: 'before-output' | 'never'
  /** Recoveries in a row without a call completing in between (default 3). The first starts at
   *  once, later ones wait 250, 500, 1000 ... ms (at most 4 s). Past the cap the DeviceLostError
   *  reaches the call, and every later call. */
  maxRecoveries?: number
  /** Wait until the page is visible again before creating the new engine (default true; there
   *  is no document in a worker, so it does not wait there). */
  waitForVisible?: boolean
  /** Called after each recovery, when the new chat is in place: `attempt` counts the recoveries
   *  in a row (1 for the first), `info` is the loss the browser reported. */
  onRecover?: (e: { attempt: number; info: DeviceLostInfo }) => void
}

/** A {@link Chat} that recovers from a lost GPU device (see {@link createRecoverableChat}). */
export interface RecoverableChat extends Chat {
  /** The engine the chat runs on now (another one after each recovery). */
  readonly engine: Engine
  /** Recoveries since the last call that completed. */
  readonly recoveries: number
  /** Release the current engine, chat and vision encoder (as on a recovery) and stop: later
   *  calls reject. */
  dispose(): void
}

type Lost = Error & { info: DeviceLostInfo }
const isLost = (e: unknown): e is Lost => (e as Error | null)?.name === 'DeviceLostError'
/** The engine's device is lost (not merely disposed). Engines from 0.29 on say so through
 *  alive(); for others a resolved `lost` that this wrapper did not cause counts. */
const deadErr = (engine: Engine): unknown => {
  const alive = (engine as { alive?: () => void }).alive
  if (!alive) return true
  try {
    alive()
    return null
  } catch (e) {
    return e
  }
}

/** Wrap an engine + chat so that a lost GPU device is replaced and the conversation goes on.
 *  Resolves once `create()` has made the first engine and chat (its errors reject this). */
export async function createRecoverableChat(o: RecoverableChatOptions): Promise<RecoverableChat> {
  const max = o.maxRecoveries ?? 3
  const retry = o.retry ?? 'before-output'
  let cur: RecoverableParts = await o.create()
  let gen = 0 // bumped each time `cur` is replaced
  let recovering: Promise<void> | null = null
  let failed: unknown = null // the DeviceLostError past maxRecoveries
  let disposed = false
  let recoveries = 0
  const released = new WeakSet<RecoverableParts>()
  const wakers = new Set<() => void>()
  const disposedError = (): Error => new Error('bitgpu/chat: this recoverable chat was disposed')

  const release = (p: RecoverableParts): void => {
    if (released.has(p)) return
    released.add(p)
    // on a lost device these may throw; a recovery must go on regardless
    if (p.dispose) {
      try {
        p.dispose()
      } catch {
        // ignored: the device is gone either way
      }
      return
    }
    try {
      p.vision?.dispose()
    } catch {
      // ignored
    }
    try {
      p.engine.dispose()
    } catch {
      // ignored
    }
  }
  const waitVisible = (): Promise<void> => {
    if (o.waitForVisible === false || typeof document === 'undefined' || document.visibilityState !== 'hidden') return Promise.resolve()
    return new Promise<void>((resolve) => {
      const done = (): void => {
        document.removeEventListener('visibilitychange', on)
        wakers.delete(done)
        resolve()
      }
      const on = (): void => {
        if (document.visibilityState !== 'hidden') done()
      }
      document.addEventListener('visibilitychange', on)
      wakers.add(done)
    })
  }
  const pause = (ms: number): Promise<void> =>
    ms <= 0
      ? Promise.resolve()
      : new Promise<void>((resolve) => {
          const done = (): void => {
            clearTimeout(t)
            wakers.delete(done)
            resolve()
          }
          const t = setTimeout(done, ms)
          wakers.add(done)
        })

  // Replace `cur` (the parts of generation `g`). One recovery at a time: every call that saw the
  // loss waits for the same one; a call that started before an earlier recovery finished finds
  // `gen` moved on and just runs again.
  const recover = (g: number, info: DeviceLostInfo, cause: unknown): Promise<void> => {
    if (disposed) return Promise.reject(disposedError())
    if (failed) return Promise.reject(failed)
    if (g !== gen) return recovering ?? Promise.resolve()
    if (recovering) return recovering
    const run = (async () => {
      release(cur)
      for (;;) {
        if (recoveries >= max) throw (failed = cause)
        const attempt = ++recoveries
        await waitVisible()
        await pause(attempt === 1 ? 0 : Math.min(4000, 250 * 2 ** (attempt - 2)))
        if (disposed) throw disposedError()
        let next: RecoverableParts
        try {
          next = await o.create()
        } catch (e) {
          if (!isLost(e)) throw e // a load that fails for another reason: the caller hears it
          info = e.info ?? info // lost again while loading: try again
          cause = e
          continue
        }
        if (disposed) {
          release(next)
          throw disposedError()
        }
        cur = next
        gen++
        watch(next, gen)
        try {
          o.onRecover?.({ attempt, info })
        } catch {
          // an app callback must not undo the recovery
        }
        return
      }
    })()
    recovering = run
    const clear = (): void => {
      if (recovering === run) recovering = null
    }
    run.then(clear, clear)
    return run
  }

  // a loss while no call is running: recover now, not at the next call
  const watch = (p: RecoverableParts, g: number): void => {
    void p.engine.lost?.then((info) => {
      if (disposed || released.has(p) || g !== gen) return
      const e = deadErr(p.engine)
      if (e === null) return // disposed by someone else, not lost
      recover(g, info, isLost(e) ? e : Object.assign(new Error(`the GPU device was lost (${info.reason})`), { name: 'DeviceLostError', info })).catch(() => {})
    })
  }
  watch(cur, gen)

  const ready = async (): Promise<void> => {
    for (;;) {
      if (disposed) throw disposedError()
      if (failed) throw failed
      if (!recovering) return
      await recovering
    }
  }
  /** `p`, or the abort reason as soon as `signal` aborts (a call waiting for a recovery, which
   *  may wait for a hidden page indefinitely, gives up when its caller does). */
  const abortable = <T>(p: Promise<T>, signal?: AbortSignal): Promise<T> => {
    if (!signal) return p
    if (signal.aborted) return Promise.reject(signal.reason)
    return new Promise<T>((resolve, reject) => {
      const onAbort = (): void => reject(signal.reason)
      signal.addEventListener('abort', onAbort, { once: true })
      p.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
    })
  }
  /** Run `fn` on the current chat; on a device loss recover, then run it again (when nothing was
   *  emitted and retry allows) or reject with the loss. A recovery whose create() failed for
   *  another reason (also one started by an idle loss) is tried again by the next call: the
   *  released chat's engine is still lost, so the call meets the loss and recovers anew. */
  const call = async <R>(fn: (c: Chat) => Promise<R>, emitted: () => boolean, signal?: AbortSignal): Promise<R> => {
    for (;;) {
      await abortable(ready(), signal)
      const g = gen
      try {
        const r = await fn(cur.chat)
        recoveries = 0
        return r
      } catch (e) {
        if (!isLost(e) || disposed) throw e
        await abortable(recover(g, e.info, e), signal)
        if (retry === 'never' || emitted()) throw e
      }
    }
  }

  const send = (messages: ChatMessage[], so: ChatSendOptions = {}): Promise<ChatResult> => {
    let out = false
    const opts: ChatSendOptions = {
      ...so,
      onText: (d) => {
        out = true
        so.onText?.(d)
      },
      onThink: (d) => {
        out = true
        so.onThink?.(d)
      },
      onToolCall: (c) => {
        out = true
        so.onToolCall?.(c)
      },
    }
    return call((c) => c.send(messages, opts), () => out, so.signal)
  }

  return {
    send,
    stream(messages: ChatMessage[], options: ChatSendOptions = {}): AsyncGenerator<string, ChatResult> {
      // the same pump as Chat.stream, over this wrapper's send (which retries before output)
      const queue: string[] = []
      let notify: (() => void) | null = null
      const wake = (): void => {
        notify?.()
        notify = null
      }
      let done = false
      let result: ChatResult | null = null
      let error: unknown = null
      const run = send(messages, {
        ...options,
        onText: (d) => {
          options.onText?.(d)
          queue.push(d)
          wake()
        },
      })
        .then((r) => {
          result = r
        })
        .catch((e) => {
          error = e
        })
        .finally(() => {
          done = true
          wake()
        })
      async function* gen(): AsyncGenerator<string, ChatResult> {
        for (;;) {
          if (queue.length > 0) {
            yield queue.shift() as string
            continue
          }
          if (done) break
          await new Promise<void>((r) => (notify = r))
        }
        await run
        if (error) throw error
        return result as ChatResult
      }
      return gen()
    },
    prewarm: (messages: ChatMessage[], opts?: { tools?: ChatTool[] }) => call((c) => c.prewarm(messages, opts), () => false),
    countTokens: (messages: ChatMessage[], opts?: { addGenerationPrompt?: boolean; think?: boolean; tools?: ChatTool[]; reasoningEffort?: ReasoningEffort; preserveThinking?: boolean }) => {
      if (disposed) throw disposedError()
      return cur.chat.countTokens(messages, opts)
    },
    reset: (): void => {
      if (disposed) throw disposedError()
      if (failed) throw failed
      if (recovering) return // the new chat starts empty
      try {
        cur.chat.reset()
      } catch (e) {
        if (!isLost(e)) throw e
        recover(gen, e.info, e).catch(() => {}) // the recovered chat starts empty, as a reset leaves it
      }
    },
    save: (opts?: { delta?: boolean }): Promise<ChatSnapshot | null> => call((c) => c.save(opts), () => false),
    restore: (snapshot: ChatSnapshot): Promise<void> => call((c) => c.restore(snapshot), () => false),
    get eosTokenId() {
      return cur.chat.eosTokenId
    },
    get tokenizer() {
      return cur.chat.tokenizer
    },
    get engine() {
      return cur.engine
    },
    get recoveries() {
      return recoveries
    },
    dispose: (): void => {
      if (disposed) return
      disposed = true
      for (const w of [...wakers]) w()
      release(cur)
    },
  }
}
