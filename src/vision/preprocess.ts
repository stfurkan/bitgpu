// Image preprocessing for the vision encoder, on the CPU: decode to 8-bit RGB, pick the size
// the tower runs at, resize, normalize, cut into patches.
//
// Everything here follows what llama.cpp does for a Qwen3-VL tower (tools/mtmd/mtmd-image.cpp
// and models/qwen3vl.cpp), so that the same picture gives the same embeddings there and here:
//   - the size rule works in f32, rounds each side to a multiple of patch * merge (half to
//     even) and then enforces the pixel limits;
//   - the resize is Pillow's antialiased bicubic on 8-bit values in 22-bit fixed point,
//     horizontal pass first (the browser's own scaler differs per browser, so it is not used);
//   - patches are ordered in merge x merge blocks, the order the projector later joins them in.

/** Anything `encode` accepts. The object form is raw pixels, RGBA (4 bytes per pixel) or RGB
 *  (3), rows top to bottom: the form to use in tests and where no decoder is at hand. */
export type ImageSource =
  | Blob
  | ImageBitmap
  | HTMLImageElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | { width: number; height: number; data: Uint8ClampedArray | Uint8Array }

export interface Rgb {
  width: number
  height: number
  /** [height, width, 3] */
  data: Uint8Array
}

const isRaw = (s: ImageSource): s is { width: number; height: number; data: Uint8ClampedArray | Uint8Array } =>
  typeof (s as { data?: unknown }).data === 'object' && ArrayBuffer.isView((s as { data?: unknown }).data) && typeof (s as { width?: unknown }).width === 'number'

/** Decode any accepted source to 8-bit RGB. Alpha is dropped, not blended (as the reference's
 *  decoder does). Works in a worker: it needs `createImageBitmap` and `OffscreenCanvas` only
 *  for sources that are not raw pixels. */
export async function toRgb(src: ImageSource): Promise<Rgb> {
  if (isRaw(src)) {
    const { width, height, data } = src
    const n = width * height
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) throw new Error('bitgpu/vision: image width and height must be positive integers')
    // Elements wider than a byte (a Float32Array, a Uint16Array) hold one value each: read by
    // value, each 0 to 255 (up to 0.30.0 the RGB form was read as their bytes, and values
    // outside 0 to 255 wrapped around in the RGBA form)
    if ((data as { BYTES_PER_ELEMENT?: number }).BYTES_PER_ELEMENT! > 1) {
      const v = Array.from(data as ArrayLike<number>, Number)
      if (!v.every((x) => x >= 0 && x <= 255)) throw new RangeError('bitgpu/vision: raw image values must be 0 to 255')
      return toRgb({ width, height, data: Uint8Array.from(v) })
    }
    if (data.length === n * 3) return { width, height, data: data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset, data.length) }
    if (data.length !== n * 4) throw new Error(`bitgpu/vision: raw image data must hold ${n * 4} (RGBA) or ${n * 3} (RGB) bytes, got ${data.length}`)
    const out = new Uint8Array(n * 3)
    for (let i = 0, j = 0; i < n * 4; i += 4, j += 3) {
      out[j] = data[i]
      out[j + 1] = data[i + 1]
      out[j + 2] = data[i + 2]
    }
    return { width, height, data: out }
  }
  if (typeof createImageBitmap !== 'function') throw new Error('bitgpu/vision: this environment has no createImageBitmap; pass raw pixels ({ width, height, data })')
  // no colour-space conversion and no premultiplication: the file's own values
  const owned = !(typeof ImageBitmap !== 'undefined' && src instanceof ImageBitmap)
  const bmp = owned ? await createImageBitmap(src as ImageBitmapSource, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }) : (src as ImageBitmap)
  try {
    const { width, height } = bmp
    const canvas: OffscreenCanvas | HTMLCanvasElement =
      typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height })
    const ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null
    if (!ctx) throw new Error('bitgpu/vision: no 2D canvas context to read the image with')
    // A canvas past the browser's size limits (Chrome 159: more than 65,535 on a side or 2^28
    // pixels) draws and reads nothing, with no error: up to 0.30.0 such a picture was encoded as
    // black. One pixel set and read back tells, and is cleared again before the picture is drawn.
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, 1, 1)
    if (ctx.getImageData(0, 0, 1, 1).data[3] === 0) throw new Error(`bitgpu/vision: this browser cannot read a ${width} x ${height} picture through a canvas (no pixels, or more than its canvas holds); pass a smaller picture or raw pixels`)
    ctx.clearRect(0, 0, 1, 1)
    ctx.drawImage(bmp, 0, 0)
    return toRgb({ width, height, data: ctx.getImageData(0, 0, width, height).data })
  } finally {
    if (owned) bmp.close()
  }
}

/** The size the tower runs a `width` x `height` picture at: each side a multiple of `align`
 *  (patch * merge), the area inside [minPixels, maxPixels], the aspect ratio kept as far as
 *  the rounding allows. */
export function targetSize(width: number, height: number, align: number, minPixels: number, maxPixels: number): [number, number] {
  const f = Math.fround
  const halfEven = (q: number): number => {
    const r = Math.round(q)
    return Math.abs(q % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r // nearbyint: ties to even
  }
  let w = Math.max(align, halfEven(f(width / align)) * align)
  let h = Math.max(align, halfEven(f(height / align)) * align)
  if (maxPixels > 0 && h * w > maxPixels) {
    const beta = f(Math.sqrt(f(f(height * width) / maxPixels)))
    h = Math.max(align, Math.floor(f(f(height / beta) / align)) * align)
    w = Math.max(align, Math.floor(f(f(width / beta) / align)) * align)
  } else if (minPixels > 0 && h * w < minPixels) {
    const beta = f(Math.sqrt(f(minPixels / f(height * width))))
    h = Math.ceil(f(f(height * beta) / align)) * align
    w = Math.ceil(f(f(width * beta) / align)) * align
  }
  // A side is never under `align`, and the scale-up rounds up, so a long thin picture can still
  // be over maxPixels here (100000 x 10 at the default limit: 4,602 tokens of 2,116; llama.cpp's
  // rule, the one above, gives the same). Only such sizes change: the longer side is cut until
  // the area fits.
  if (maxPixels > 0 && h * w > maxPixels) {
    if (w >= h) w = Math.max(align, Math.floor(maxPixels / h / align) * align)
    else h = Math.max(align, Math.floor(maxPixels / w / align) * align)
  }
  return [w, h]
}

const PRECISION = 22

/** Filter taps of one dimension: for output pixel i, `bounds[2i]` the first input pixel,
 *  `bounds[2i + 1]` how many, `weights[i * ksize ..]` their fixed-point weights. */
function taps(inSize: number, outSize: number): { ksize: number; bounds: Int32Array; weights: Int32Array } {
  const scale = inSize / outSize
  const filterscale = Math.max(scale, 1) // widen the filter when shrinking (antialias)
  const support = 2 * filterscale // bicubic: two pixels each side
  const ksize = Math.ceil(support) * 2 + 1
  const bounds = new Int32Array(outSize * 2)
  const weights = new Int32Array(outSize * ksize)
  const pre = new Float64Array(ksize)
  const a = -0.5
  const cubic = (x: number): number => {
    if (x < 0) x = -x
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a
    return 0
  }
  const ss = 1 / filterscale
  const one = 2 ** PRECISION
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale
    const xmin = Math.max(0, Math.trunc(center - support + 0.5))
    const cnt = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin
    let ww = 0
    for (let x = 0; x < cnt; x++) {
      pre[x] = cubic((x + xmin - center + 0.5) * ss)
      ww += pre[x]
    }
    for (let x = 0; x < cnt; x++) {
      const v = ww !== 0 ? pre[x] / ww : pre[x]
      weights[xx * ksize + x] = Math.trunc(v * one + (v < 0 ? -0.5 : 0.5))
    }
    bounds[xx * 2] = xmin
    bounds[xx * 2 + 1] = cnt
  }
  return { ksize, bounds, weights }
}

const clip8 = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : v)

/** Pillow's `resize(..., BICUBIC)` on 8-bit RGB, value for value. */
export function resizeBicubic(img: Rgb, tw: number, th: number): Rgb {
  let { width: w, height: h, data } = img
  if (tw === w && th === h) return img
  const half = 1 << (PRECISION - 1)
  if (tw !== w) {
    const { ksize, bounds, weights } = taps(w, tw)
    const out = new Uint8Array(tw * h * 3)
    for (let y = 0; y < h; y++) {
      const row = y * w * 3
      for (let xx = 0; xx < tw; xx++) {
        const xmin = bounds[xx * 2], cnt = bounds[xx * 2 + 1], kb = xx * ksize
        let s0 = half, s1 = half, s2 = half
        for (let x = 0, p = row + xmin * 3; x < cnt; x++, p += 3) {
          const k = weights[kb + x]
          s0 += data[p] * k
          s1 += data[p + 1] * k
          s2 += data[p + 2] * k
        }
        const o = (y * tw + xx) * 3
        out[o] = clip8(s0 >> PRECISION)
        out[o + 1] = clip8(s1 >> PRECISION)
        out[o + 2] = clip8(s2 >> PRECISION)
      }
    }
    data = out
    w = tw
  }
  if (th !== h) {
    const { ksize, bounds, weights } = taps(h, th)
    const rowN = w * 3
    const out = new Uint8Array(rowN * th)
    const acc = new Int32Array(rowN)
    for (let yy = 0; yy < th; yy++) {
      const ymin = bounds[yy * 2], cnt = bounds[yy * 2 + 1]
      acc.fill(half)
      for (let y = 0; y < cnt; y++) {
        const k = weights[yy * ksize + y], src = (ymin + y) * rowN
        for (let i = 0; i < rowN; i++) acc[i] += data[src + i] * k
      }
      const o = yy * rowN
      for (let i = 0; i < rowN; i++) out[o + i] = clip8(acc[i] >> PRECISION)
    }
    data = out
    h = th
  }
  return { width: w, height: h, data }
}

/** The patch grid in the tower's order: for each merge x merge block (blocks row by row), its
 *  patches row by row. Entry i is the [x, y] of the i-th patch of the sequence. */
export function patchOrder(gw: number, gh: number, merge: number): Int32Array {
  const out = new Int32Array(gw * gh * 2)
  let n = 0
  for (let ty = 0; ty < gh / merge; ty++)
    for (let tx = 0; tx < gw / merge; tx++)
      for (let dy = 0; dy < merge; dy++)
        for (let dx = 0; dx < merge; dx++) {
          out[n++] = tx * merge + dx
          out[n++] = ty * merge + dy
        }
  return out
}

/** Normalized patch vectors [patches, 3 * patch * patch] in `order`, each laid out as the
 *  patch-embedding kernel is: channel, then line, then column. */
export function patchify(img: Rgb, patch: number, order: Int32Array, mean: number[], std: number[]): Float32Array {
  const n = order.length / 2
  const pp = patch * patch
  const out = new Float32Array(n * 3 * pp)
  // (v / 255 - mean) / std per channel, in f32 as the reference computes it
  const lut = [0, 1, 2].map((c) => Float32Array.from({ length: 256 }, (_, v) => Math.fround(Math.fround(Math.fround(v / 255) - Math.fround(mean[c])) / Math.fround(std[c]))))
  for (let i = 0; i < n; i++) {
    const px = order[i * 2] * patch, py = order[i * 2 + 1] * patch
    const base = i * 3 * pp
    for (let ky = 0; ky < patch; ky++) {
      const src = ((py + ky) * img.width + px) * 3
      for (let kx = 0; kx < patch; kx++)
        for (let c = 0; c < 3; c++) out[base + c * pp + ky * patch + kx] = lut[c][img.data[src + kx * 3 + c]]
    }
  }
  return out
}

/** The learned position table [side * side, C] (x + side * y) resized to gw x gh, bilinear
 *  with aligned corners, as rows [gw * gh, C] in raster order. */
export function resizePositions(table: Float32Array, C: number, side: number, gw: number, gh: number): Float32Array {
  if (gw === side && gh === side) return table
  const f = Math.fround
  const out = new Float32Array(gw * gh * C)
  const sx = gw > 1 && side > 1 ? f((gw - 1) / (side - 1)) : f(gw / side)
  const sy = gh > 1 && side > 1 ? f((gh - 1) / (side - 1)) : f(gh / side)
  const clampI = (v: number): number => Math.max(0, Math.min(v, side - 1))
  for (let y = 0; y < gh; y++) {
    const fy = f(y / sy)
    const y0 = clampI(Math.floor(fy)), y1 = clampI(Math.floor(fy) + 1)
    const dy = Math.max(0, Math.min(f(fy - y0), 1))
    for (let x = 0; x < gw; x++) {
      const fx = f(x / sx)
      const x0 = clampI(Math.floor(fx)), x1 = clampI(Math.floor(fx) + 1)
      const dx = Math.max(0, Math.min(f(fx - x0), 1))
      const a = (x0 + side * y0) * C, b = (x1 + side * y0) * C, c = (x0 + side * y1) * C, d = (x1 + side * y1) * C
      const wa = f(f(1 - dx) * f(1 - dy)), wb = f(dx * f(1 - dy)), wc = f(f(1 - dx) * dy), wd = f(dx * dy)
      const o = (x + gw * y) * C
      for (let k = 0; k < C; k++) out[o + k] = f(f(f(f(table[a + k] * wa) + f(table[b + k] * wb)) + f(table[c + k] * wc)) + f(table[d + k] * wd))
    }
  }
  return out
}
