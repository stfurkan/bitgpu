/** Thrown when WebGPU is unavailable: no `navigator.gpu` (unsupported browser, or a
 *  non-secure context) or no adapter could be acquired. Catch this to render a
 *  "your browser doesn't support WebGPU yet" fallback instead of crashing. */
export class WebGPUUnavailableError extends Error {
  override readonly name = 'WebGPUUnavailableError'
  constructor(message: string) {
    super(message)
  }
}

/** Thrown when the GPU reports out-of-memory while the engine allocates weights or grows the
 *  KV cache. Without this check the allocation "succeeds" with invalid buffers and every later
 *  generate() returns garbage. Catch it to fall back (smaller maxSeqLen, or a no-LLM mode). */
export class GpuOutOfMemoryError extends Error {
  override readonly name = 'GpuOutOfMemoryError'
  constructor(message: string) {
    super(message)
  }
}

/** Thrown (or the promise rejects with it) by every engine call after the GPU device was lost
 *  (driver reset, GPU process crash, the OS reclaiming the GPU), and by calls that were running
 *  or queued when it happened. The engine cannot be used again: create a new one. `info` holds
 *  the reason and message the browser gave. An engine released with `dispose()` does not report
 *  a loss. */
export class DeviceLostError extends Error {
  override readonly name = 'DeviceLostError'
  /** The browser's GPUDeviceLostInfo: `reason` ('unknown', or 'destroyed' when something
   *  destroyed the device) and `message`. */
  readonly info: { reason: string; message: string }
  constructor(info: { reason: string; message: string }) {
    super(`the GPU device was lost (${info.reason})${info.message ? `: ${info.message}` : ''}; create a new engine`)
    this.info = { reason: info.reason, message: info.message }
  }
}
