// Chat.stream over a send function (bitgpu/chat's Chat and createRecoverableChat share it; the
// worker client keeps its own copy, as its bundle holds no chat code).
import type { ChatMessage } from './tokenizer'
import type { ChatResult, ChatSendOptions } from './index'

/** The visible-text deltas of `send(messages, options)` as an async generator (one consumer), the
 *  result as its return value. Generation runs at GPU speed and the deltas queue until read. A
 *  consumer that leaves before the end (break, return or a throw in its loop) aborts the turn:
 *  the send runs with a signal of its own (joined with the caller's), so the engine stops at its
 *  next step and the turn ends as an aborted one (finishReason 'abort', the cache not kept); the
 *  next call queues behind it as usual. */
export function streamOf(
  send: (messages: ChatMessage[], options: ChatSendOptions) => Promise<ChatResult>,
  messages: ChatMessage[],
  options: ChatSendOptions,
): AsyncGenerator<string, ChatResult> {
  const queue: string[] = []
  let notify: (() => void) | null = null
  const wake = (): void => {
    notify?.()
    notify = null
  }
  let done = false
  let result: ChatResult | null = null
  let failed = false // (the error itself may be any value, also a falsy one)
  let error: unknown = null
  const left = new AbortController()
  const leave = (): void => {
    if (!done && !left.signal.aborted) left.abort(new DOMException('the stream was left before its end', 'AbortError'))
  }
  const signal = options.signal ? AbortSignal.any([options.signal, left.signal]) : left.signal
  const run = send(messages, {
    ...options,
    signal,
    onText: (d) => {
      options.onText?.(d)
      queue.push(d)
      wake()
    },
  })
    .then((r) => {
      result = r
    })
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
  // return() / throw() before the first next() never enter the body (its finally would not run)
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
}
