// The messages between bitgpu/worker (the page) and bitgpu/worker/host (inside the worker).
// Types only: both sides build and check them on their own, so this module adds no code to
// either bundle.
//
// Every message is a plain object carrying `bitgpuWorker: PROTOCOL`. Requests from the page carry
// an `id` (a positive integer, unique per client); every request except `abort` and `release` is
// answered by exactly one `ok` or `error` with that id, after any events for it (`progress`,
// `vprogress`, `text`, `think`, `toolCall`). The worker also posts `ready` once when it starts
// serving, and `lost`, `recover` and `fatal` on its own. Messages without the `bitgpuWorker` key
// belong to the app and are left alone by both sides; a request with the key and an unknown
// type or another protocol version is answered with an error.

/** The protocol version both sides speak. Raised whenever a message changes shape. */
export type Protocol = 1

/** A picture in a message, as it crosses: `ref` names it for the life of the client; `src` (the
 *  Blob, ImageBitmap, ImageData, raw pixels or already encoded rows) is sent once, with the
 *  first message that holds it. */
export interface ImageRef {
  bitgpuImage: number
  src?: unknown
}

/** An error as it crosses: name and message; `info` for DeviceLostError; `overflow` when the
 *  prompt outgrew the KV window (bitgpu/chat's onOverflow runs on the page). */
export interface WireError {
  name: string
  message: string
  info?: { reason: string; message: string }
  overflow?: { promptTokenCount: number; maxSeqLen: number }
}

export type Request =
  | { type: 'load'; id: number; gen: number; engine: object; chat: object; vision?: object; cache?: object; recover?: { retry?: string; maxRecoveries?: number }; progress: boolean; visionProgress: boolean }
  | { type: 'send'; id: number; gen: number; messages: unknown[]; opts: object; aborted: boolean }
  | { type: 'prewarm'; id: number; gen: number; messages: unknown[]; opts: object }
  | { type: 'countTokens'; id: number; gen: number; messages: unknown[]; opts: object }
  | { type: 'save'; id: number; gen: number; opts: object }
  | { type: 'restore'; id: number; gen: number; snapshot: object }
  | { type: 'reset'; id: number; gen: number }
  | { type: 'loadVision'; id: number; gen: number; opts: object; progress: boolean; aborted: boolean }
  | { type: 'checkWebGPU'; id: number; opts: object }
  | { type: 'dispose'; id: number }
  | { type: 'abort'; id: number }
  | { type: 'release'; images: number[] }

export type Reply =
  | { type: 'ready'; version: Protocol; vision: boolean; cache: boolean }
  | { type: 'ok'; id: number; value?: unknown }
  | { type: 'error'; id: number; error: WireError }
  | { type: 'progress'; id: number; p: { phase: string; loaded?: number; total?: number } }
  | { type: 'vprogress'; id: number; loaded: number; total: number }
  | { type: 'text' | 'think'; id: number; delta: string }
  | { type: 'toolCall'; id: number; call: unknown }
  | { type: 'lost'; gen: number; info: { reason: string; message: string }; recovering: boolean }
  | { type: 'recover'; gen: number; attempt: number; info: { reason: string; message: string }; caps: unknown }
  | { type: 'fatal'; error: WireError }
