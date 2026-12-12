// bitgpu/vision: image input for the Bonsai models that ship a vision file (GGUF `mmproj`:
// the Ternary-Bonsai-2 family and the 27B models).
//
//   import { createVision } from 'bitgpu/vision'
//   const vision = await createVision(engine)              // downloads the vision file, compiles its kernels
//   const image = await vision.encode(blob)                // rows the language model reads as tokens
//   // by hand: put image.tokens placeholder ids in the prompt and pass
//   //   engine.generate(ids, { embeds: [{ at, ...image }] })
//   // or let bitgpu/chat do it: createChat(engine, { vision }) and send image parts
//
// Nothing of this is in the `bitgpu` entry: an app that never imports it downloads no vision
// weights, compiles no vision kernel and allocates no vision memory. The encoder runs on the
// engine's own GPU device.
//
// The computation follows llama.cpp's for these towers (preprocessing, patch order, position
// handling, GELU form), so a picture gives the same tokens there and here up to float rounding.
import type { Engine } from '../types'
import { aborted, aborts, createEncoder, type EncodeStats } from './encoder'
import { loadMmproj, type VisionCfg } from './mmproj'
import { resizeBicubic, targetSize, toRgb, type ImageSource } from './preprocess'

export type { ImageSource } from './preprocess'

export interface VisionOptions {
  /** URL of the vision file. Default: the one the model's manifest names (`vision.mmproj`),
   *  next to the weights file. */
  mmprojUrl?: string
  /** Stream the vision file from somewhere else (a cache, OPFS). Default: `fetch`. */
  fetchStream?: (url: string) => Promise<ReadableStream<Uint8Array>>
  /** Download progress, in bytes (`total` is 0 when the server sends no length, and with a
   *  `fetchStream` override unless its stream records one, as bitgpu/cache's streams do). */
  onProgress?: (loaded: number, total: number) => void
  /** Fewest image tokens a picture is scaled up to. Default 8. */
  minTokens?: number
  /** Most image tokens a picture is scaled down to. Default 2116 (46 x 46, llama.cpp's
   *  default); the encoder's time and memory grow with it. */
  maxTokens?: number
  /** Aborts the download. */
  signal?: AbortSignal
}

/** One encoded picture: pass it to `generate` as `{ at, ...image }` ({@link PromptEmbeds}). */
export interface ImageEmbeds {
  /** `[tokens, hidden]` */
  rows: Float32Array
  /** `[columns, lines]` of image tokens */
  grid: [number, number]
  /** `columns * lines`: how many placeholder tokens the prompt needs for this picture */
  tokens: number
  /** the size the picture was encoded at, in pixels */
  width: number
  height: number
  /** wall time of the encode, and its GPU submissions */
  ms: number
  stats: EncodeStats
}

export interface Vision {
  /** Encode a picture. Calls queue behind each other. */
  encode(image: ImageSource, options?: { minTokens?: number; maxTokens?: number; signal?: AbortSignal }): Promise<ImageEmbeds>
  /** What `encode` would do with a `width` x `height` picture, without running it. */
  plan(width: number, height: number, options?: { minTokens?: number; maxTokens?: number }): { width: number; height: number; grid: [number, number]; tokens: number }
  /** The tower's shape and how many bytes it holds on the GPU. */
  readonly info: VisionCfg & { gpuBytes: number; url: string }
  /** Free the vision weights. Pictures already encoded stay usable. */
  dispose(): void
}

interface Host {
  device: GPUDevice
  visionHost?: {
    hidden: number
    mmprojUrl: string | null
    ok: boolean
    /** throws the engine's DeviceLostError once its device is lost (engines from 0.29 on) */
    alive?(): void
    /** `p`, or that error when the device is lost while `p` runs; an error `notLoss` accepts is
     *  thrown without the engine's wait for a loss (engines from 0.30.2 on) */
    guard?<R>(p: Promise<R>, notLoss?: (e: unknown) => boolean): Promise<R>
  }
}

export async function createVision(engine: Engine, options: VisionOptions = {}): Promise<Vision> {
  const host = engine as unknown as Host
  if (!host.visionHost || !host.device) throw new Error('bitgpu/vision: this engine build has no vision hook (bitgpu and bitgpu/vision must be the same version)')
  if (!host.visionHost.ok) throw new Error("bitgpu/vision: image input needs a Qwen3.5 (hybrid) model and overflow: 'error'")
  const url = options.mmprojUrl ?? host.visionHost.mmprojUrl
  if (!url) throw new Error('bitgpu/vision: the model manifest names no vision file; pass mmprojUrl')
  // The engine's device-loss rule (DeviceLostError) covers the vision calls too: refused once the
  // device is lost, and rejected with it when the loss happens while they run.
  const vh = host.visionHost
  vh.alive?.()
  const guard = <R>(p: Promise<R>, notLoss?: (e: unknown) => boolean): Promise<R> => (vh.guard ? vh.guard(p, notLoss) : p)
  // The download stops on the caller's signal and also when the guard gives up on it (the device
  // was lost): up to 0.30.0 it went on reading the file into buffers of the lost device.
  const ac = new AbortController()
  const fwd = (): void => ac.abort(options.signal!.reason)
  if (options.signal?.aborted) fwd()
  options.signal?.addEventListener('abort', fwd)
  let W
  try {
    W = await guard(loadMmproj(host.device, url, { fetchStream: options.fetchStream, onProgress: options.onProgress, signal: ac.signal }))
  } catch (e) {
    ac.abort()
    throw e
  } finally {
    options.signal?.removeEventListener('abort', fwd)
  }
  let enc
  try {
    if (W.cfg.proj !== vh.hidden) throw new Error(`bitgpu/vision: the vision file projects to ${W.cfg.proj} values per token but the model reads ${vh.hidden}: it belongs to another model size`)
    enc = await guard(createEncoder(host.device, W))
  } catch (e) {
    W.destroy()
    throw e
  }
  const align = W.cfg.patch * W.cfg.merge
  const plan = (width: number, height: number, o?: { minTokens?: number; maxTokens?: number }): { width: number; height: number; grid: [number, number]; tokens: number } => {
    const minT = o?.minTokens ?? options.minTokens ?? 8
    const maxT = Math.max(minT, o?.maxTokens ?? options.maxTokens ?? 2116)
    // (up to 0.30.0 a NaN limit lifted the cap, a minTokens of Infinity asked for an infinite
    // picture, and a size that is not two positive numbers gave NaN)
    if (Number.isNaN(Number(maxT)) || !(Number(minT) < Infinity)) throw new RangeError(`bitgpu/vision: minTokens ${minT} / maxTokens ${o?.maxTokens ?? options.maxTokens} is not a usable token range`)
    if (!(width > 0 && height > 0 && width < Infinity && height < Infinity)) throw new RangeError(`bitgpu/vision: picture size ${width} x ${height} is not two positive numbers`)
    const [w, h] = targetSize(width, height, align, minT * align * align, maxT * align * align)
    return { width: w, height: h, grid: [w / align, h / align], tokens: (w / align) * (h / align) }
  }
  let chain: Promise<unknown> = Promise.resolve()
  let dead = false
  const encode = (image: ImageSource, o?: { minTokens?: number; maxTokens?: number; signal?: AbortSignal }): Promise<ImageEmbeds> => {
    try {
      vh.alive?.()
    } catch (e) {
      return Promise.reject(e)
    }
    // Until the tower runs, an error is about the call (dispose, abort, the picture, the token
    // range), never a device loss: the engine reports it at once instead of after its wait for
    // a loss (up to 0.30.1 every error waited), as it does the encode's own aborts.
    let gpu = false
    const job = chain.then(async () => {
      if (dead) throw new Error('bitgpu/vision: encode after dispose')
      if (o?.signal?.aborted) throw aborted() // before any work
      const t0 = performance.now()
      const rgb = await toRgb(image)
      const p = plan(rgb.width, rgb.height, o)
      const sized = resizeBicubic(rgb, p.width, p.height)
      const hook = globalThis as { __VIT_KEEP_RGB?: boolean; __VIT_RGB?: unknown } // test hook: the pixels the tower sees
      if (hook.__VIT_KEEP_RGB) hook.__VIT_RGB = sized
      gpu = true
      const r = await enc.run(sized, o?.signal)
      return { rows: r.rows, grid: r.grid, tokens: p.tokens, width: p.width, height: p.height, ms: performance.now() - t0, stats: r.stats }
    })
    chain = job.catch(() => undefined)
    return guard(job, (e) => !gpu || aborts.has(e as object))
  }
  return {
    encode,
    plan,
    info: { ...W.cfg, gpuBytes: W.gpuBytes, url },
    dispose: () => {
      dead = true
      void chain.then(() => enc.destroy())
    },
  }
}
