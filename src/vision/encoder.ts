// Runs the vision tower on the GPU: patches -> transformer blocks -> projector -> one row of
// the language model's width per merged 2 x 2 block of patches.
//
// The work is cut into blocks of rows and into submissions sized by time: a submission that
// runs for about three seconds makes WebKit drop the GPU device, and a long one stalls every
// other user of the GPU anywhere. Each submission is waited for and timed, and the next one is
// sized from the measured rate. Everything that is local to a row (norms, the linear layers)
// runs through small scratch buffers; only the residual stream, the attention output and the
// query, key and value rows are held for the whole picture.
//
// Kernels: the Q8_0 matrices go through the tiled vit_lintq16 (integer codes as f16 in workgroup
// memory; needs shader-f16 on the device) or vit_lintq, the F16 matrices (the 9B / 27B towers'
// `ffn_down`) through vit_lintq's F16 form, the F32 patch embedding through vit_linear; all give
// vit_linear's bits. In Firefox every matrix goes through vit_linear (faster there). The
// attention is the one-pass vit_flash.
import type { Lin, Norm, VisionWeights } from './mmproj'
import { patchOrder, patchify, resizePositions, type Rgb } from './preprocess'
import { VISION_SHADERS } from './shaders.generated'

// (not imported from the engine's runtime module: the two entries share no engine code)
const userAgent = (): string => (typeof navigator !== 'undefined' ? (navigator.userAgent ?? '') : '')
const isWebKit = (): boolean => /AppleWebKit/.test(userAgent()) && !/Chrome|Chromium|Edg\//.test(userAgent())
const isGecko = (): boolean => /\bFirefox\//.test(userAgent())
const S_ = 0x80 /* STORAGE */, CD = 0x8 /* COPY_DST */, CS = 0x4 /* COPY_SRC */
const ROWS = 512 // rows per block of a row-local stage: the scratch buffers hold this many
const QR = 64 // blocks are cut at multiples of this many rows: the tile height of vit_lintq and vit_flash
/** The AbortErrors an encode throws itself on its signal (not a device loss: see createVision). */
export const aborts = new WeakSet<object>()
export const aborted = (): DOMException => {
  const e = new DOMException('aborted', 'AbortError')
  aborts.add(e)
  return e
}

export interface EncodeStats {
  /** GPU submissions and the longest one, in ms */
  submits: number
  slowestMs: number
  gpuMs: number
}

export interface Encoder {
  /** `img` already at its target size (both sides multiples of patch * merge). */
  run(img: Rgb, signal?: AbortSignal): Promise<{ rows: Float32Array; grid: [number, number]; stats: EncodeStats }>
  destroy(): void
}

export async function createEncoder(device: GPUDevice, W: VisionWeights): Promise<Encoder> {
  const { cfg } = W
  const { C, heads: H, ffn: F, patch, merge } = cfg
  const D = C / H
  const all = [W.patch, W.mm0, W.mm2, ...W.layers.flatMap((l) => [l.qkv, l.out, l.up, l.down])]
  const fmts = new Set<number>(all.map((L) => L.fmt))
  const tileable = (L: Lin): boolean => L.fmt === 2 || L.fmt === 1
  const pipes = new Map<string, Promise<GPUComputePipeline>>()
  const pipe = (name: string, constants?: Record<string, number>): Promise<GPUComputePipeline> => {
    const key = name + JSON.stringify(constants ?? {})
    let p = pipes.get(key)
    if (!p) pipes.set(key, (p = device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: VISION_SHADERS[name], label: name }), entryPoint: 'main', constants } })))
    return p
  }
  // The engine asks for shader-f16 wherever the adapter has it; a device made without it gets
  // the f32 form of the tiled kernel (same bits). Firefox keeps vit_linear (same bits): it runs
  // the tiled kernels slower (Firefox 162, M1, 2B tower, 300 tokens: vit_lintq16 4.7 s, vit_lintq
  // 5.4 s, vit_linear 3.0 s; Chrome 159: 1.2, 1.4 and 2.2 s).
  const tiled = isGecko() ? 'vit_linear' : device.features.has('shader-f16' as GPUFeatureName) ? 'vit_lintq16' : 'vit_lintq'
  const D4 = D / 4
  const flashConsts = { D4, NT: Math.max(128, 8 * D4) }
  // (the F16 form always holds f32 values: an f16 copy could differ for values f16 cannot hold
  // exactly once converted, and the bits must be vit_linear's)
  const tiledPipe = (kind: string, fmt: number): Promise<GPUComputePipeline> => (fmt === 1 ? pipe('vit_lintq', { FMT: 1 }) : pipe(kind))
  const [pNorm, pSplit, pFlash, ...pLinList] = await Promise.all([pipe('vit_norm'), pipe('vit_split'), pipe('vit_flash', flashConsts), ...[...fmts].map((f) => pipe('vit_linear', { FMT: f })), ...(tiled === 'vit_linear' ? [] : all.filter(tileable).map((L) => tiledPipe(tiled, L.fmt)))])
  const pLin = new Map([...fmts].map((f, i) => [f, pLinList[i]]))

  // test hooks: __VIT_BUDGET_MS the time budget, __VIT_LOG receives every submission's ms,
  // __VIT_LINEAR = 'vit_linear' | 'vit_lintq' | 'vit_lintq16' runs every Q8_0 matrix through
  // that kernel, and the F16 ones through vit_linear for the first and vit_lintq's F16 form for
  // the other two (the gates check that all give the same bits)
  const hooks = globalThis as { __VIT_BUDGET_MS?: number; __VIT_LOG?: number[]; __VIT_LINEAR?: string }

  async function run(img: Rgb, signal?: AbortSignal): Promise<{ rows: Float32Array; grid: [number, number]; stats: EncodeStats }> {
    if (signal?.aborted) throw aborted() // (during the preprocessing)
    const gw = img.width / patch, gh = img.height / patch
    if (!Number.isInteger(gw / merge) || !Number.isInteger(gh / merge)) throw new Error(`bitgpu/vision: internal - image ${img.width}x${img.height} is not a multiple of ${patch * merge}`)
    const T = gw * gh
    const order = patchOrder(gw, gh, merge)
    const linKind = hooks.__VIT_LINEAR ?? tiled
    if (!['vit_linear', 'vit_lintq', 'vit_lintq16'].includes(linKind)) throw new Error(`bitgpu/vision: unknown __VIT_LINEAR ${linKind}`)
    const pTiled = linKind === 'vit_linear' ? null : new Map<number, GPUComputePipeline>(await Promise.all([...fmts].filter((f) => f === 1 || f === 2).map(async (f) => [f, await tiledPipe(linKind, f)] as const)))
    const temps: GPUBuffer[] = []
    const buf = (floats: number): GPUBuffer => {
      const b = device.createBuffer({ size: floats * 4, usage: S_ | CD | CS })
      temps.push(b)
      return b
    }
    const up = (data: Float32Array | Uint32Array): GPUBuffer => {
      const b = buf(data.length)
      device.queue.writeBuffer(b, 0, data as BufferSource)
      return b
    }
    const unis: GPUBuffer[] = [] // the uniform buffers of the submission being recorded
    // An error scope must not stay open across an await: the engine pushes its own around its
    // prefill segments on this device, and the two would pop each other's. So the scope covers
    // exactly the (synchronous) creation of this picture's buffers, and is read before any work.
    device.pushErrorScope('out-of-memory')
    let scopeOpen = true
    try {
      // ---- CPU-side inputs ----
      const x0 = up(patchify(img, patch, order, cfg.mean, cfg.std))
      // per-row term of the patch embedding: bias + the position table resized to this grid
      const pos = resizePositions(W.positions, C, cfg.side, gw, gh)
      const addRows = new Float32Array(T * C)
      // the 2D RoPE angles: pair i of a head rotates by the line (first half) or column (second)
      const n = D / 2, half = n / 2
      const cosT = new Float32Array(T * n), sinT = new Float32Array(T * n)
      const inv = Float32Array.from({ length: half }, (_, i) => Math.fround(Math.pow(Math.fround(Math.pow(10000, -2 / n)), i)))
      for (let i = 0; i < T; i++) {
        const x = order[i * 2], y = order[i * 2 + 1]
        const src = (x + gw * y) * C
        for (let c = 0; c < C; c++) addRows[i * C + c] = pos[src + c] + W.patchBias[c]
        for (let k = 0; k < n; k++) {
          const a = Math.fround((k < half ? y : x) * inv[k % half])
          cosT[i * n + k] = Math.cos(a)
          sinT[i * n + k] = Math.sin(a)
        }
      }
      const addB = up(addRows), cosB = up(cosT), sinB = up(sinT)
      const h = buf(T * C), h2 = buf(T * C) // the residual stream, and its value between a block's two halves
      const att = buf(T * C), qH = buf(T * C), kH = buf(T * C), vT = buf(T * C)
      const sN = buf(ROWS * C), sF = buf(ROWS * Math.max(F, 4 * C)), sQ = buf(ROWS * 3 * C)
      const out = buf((T / 4) * cfg.proj)
      scopeOpen = false
      if (await device.popErrorScope()) throw new Error(`bitgpu/vision: GPU out of memory for a ${img.width}x${img.height} picture (${T / 4} tokens); lower maxTokens`)

      // ---- dispatch helpers ----
      // `groups` workgroups (of whatever size the kernel declares), spread over x and y
      const dispatch = (pass: GPUComputePassEncoder, p: GPUComputePipeline, fields: Array<number | [number]>, bufs: GPUBuffer[], groups: number): void => {
        const ab = new ArrayBuffer(48), dv = new DataView(ab)
        fields.forEach((v, i) => (Array.isArray(v) ? dv.setFloat32(i * 4, v[0], true) : dv.setUint32(i * 4, v >>> 0, true)))
        const u = device.createBuffer({ size: 48, usage: 0x40 /* UNIFORM */ | CD })
        device.queue.writeBuffer(u, 0, ab)
        unis.push(u)
        pass.setPipeline(p)
        pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [u, ...bufs].map((b, i) => ({ binding: i, resource: { buffer: b } })) }))
        const gx = Math.min(groups, 32768)
        pass.dispatchWorkgroups(gx, Math.ceil(groups / gx), 1)
      }
      const by64 = (threads: number): number => Math.ceil(threads / 64) // kernels of 64 threads
      // y rows [yo + t0 .. ) = x rows [t0, t0 + n) W^T + bias (+ res) (GELU)
      const linear = (pass: GPUComputePassEncoder, L: Lin, x: GPUBuffer, t0: number, nRows: number, y: GPUBuffer, yo: number, o: { add?: GPUBuffer; res?: GPUBuffer; act?: boolean } = {}): void => {
        const add = o.add ?? L.bias
        const fields = [yo, L.nIn, L.nOut, o.add ? 1 : 0, o.res ? 1 : 0, o.act ? 1 : 0, t0, nRows]
        const bufs = [x, L.w, L.sc ?? L.bias, add, o.res ?? add, y]
        // tiled: a workgroup per 64 rows x 32 columns; vit_linear: a thread per 16 rows x 1 column
        if (pTiled && tileable(L)) dispatch(pass, pTiled.get(L.fmt)!, fields, bufs, Math.ceil(L.nOut / 32) * Math.ceil(nRows / 64))
        else dispatch(pass, pLin.get(L.fmt)!, fields, bufs, by64(Math.ceil(nRows / 16) * L.nOut))
      }
      const norm = (pass: GPUComputePassEncoder, N: Norm, x: GPUBuffer, t0: number, nRows: number, y: GPUBuffer, yo: number): void =>
        dispatch(pass, pNorm, [t0, nRows, C, yo, [cfg.eps], 0, 0, 0], [x, N.gain, N.bias, y], by64(nRows))

      // ---- the stages: each runs `rows` rows in blocks of at most `max`, `cost` units a row ----
      interface Stage { rows: number; max: number; cost: number; enc: (pass: GPUComputePassEncoder, t0: number, n: number) => void }
      const stages: Stage[] = []
      // per query row and key: D multiply-adds for the score and D for the weighted value, plus
      // the softmax; counted as 3 C units, vit_flash runs at about the linear stages' rate in
      // units a second (M1, Chrome, 2B tower at 2,040 tokens: 440 G against 350-460)
      const ATT = 3
      stages.push({ rows: T, max: T, cost: W.patch.nIn * C, enc: (ps, t0, m) => linear(ps, W.patch, x0, t0, m, h, 0, { add: addB }) })
      for (const L of W.layers) {
        const hin = h, hmid = h2
        stages.push({
          rows: T, max: ROWS, cost: 3 * C * C,
          enc: (ps, t0, m) => {
            norm(ps, L.ln1, hin, t0, m, sN, -t0)
            linear(ps, L.qkv, sN, 0, m, sQ, 0)
            dispatch(ps, pSplit, [T, C, H, D, t0, m, 0, 0], [sQ, cosB, sinB, qH, kH, vT], by64(m * H * 3))
          },
        })
        stages.push({
          rows: T, max: T, cost: ATT * T * C,
          // a workgroup per (64 query rows, head)
          enc: (ps, t0, m) => dispatch(ps, pFlash, [T, H, D, t0, m, C, [1 / Math.sqrt(D)], 0], [qH, kH, vT, att], Math.ceil(m / 64) * H),
        })
        stages.push({
          rows: T, max: ROWS, cost: C * C + 2 * C * F,
          enc: (ps, t0, m) => {
            linear(ps, L.out, att, t0, m, hmid, 0, { res: hin })
            norm(ps, L.ln2, hmid, t0, m, sN, -t0)
            linear(ps, L.up, sN, 0, m, sF, 0, { act: true })
            linear(ps, L.down, sF, 0, m, hin, t0, { res: hmid })
          },
        })
      }
      const hEnd = h
      // post norm, then the projector on merged rows (four consecutive patches are one row)
      stages.push({
        rows: T / 4, max: ROWS / 4, cost: 16 * C * C + 4 * C * cfg.proj,
        enc: (ps, t0, m) => {
          norm(ps, W.postLn, hEnd, t0 * 4, m * 4, sN, -t0 * 4)
          linear(ps, W.mm0, sN, 0, m, sF, 0, { act: true })
          linear(ps, W.mm2, sF, 0, m, out, t0)
        },
      })

      // ---- run, a time budget per submission ----
      const budgetMs = hooks.__VIT_BUDGET_MS ?? (isWebKit() ? 500 : 600)
      const stats: EncodeStats = { submits: 0, slowestMs: 0, gpuMs: 0 }
      // Rate of the last submission, in work units per ms (a unit is about one multiply-add of
      // a linear layer). Every picture starts from a small probe and grows at most 4x a step: a
      // rate carried over from another picture (or from a submission that failed and so
      // returned at once) could size one submission at many seconds.
      let rate = 0
      let enc = device.createCommandEncoder()
      let pass = enc.beginComputePass()
      let pending = 0
      const flush = async (): Promise<void> => {
        pass.end()
        const t = performance.now()
        device.queue.submit([enc.finish()])
        await device.queue.onSubmittedWorkDone()
        const ms = performance.now() - t
        for (const u of unis.splice(0)) u.destroy()
        if (pending > 0) {
          const r = pending / Math.max(ms, 4) // under 4 ms the wait is mostly overhead: at least this fast
          rate = rate > 0 ? Math.min(r, rate * 4) : r
        }
        stats.submits++
        stats.gpuMs += ms
        stats.slowestMs = Math.max(stats.slowestMs, ms)
        hooks.__VIT_LOG?.push(ms)
        pending = 0
        if (signal?.aborted) throw aborted()
        enc = device.createCommandEncoder()
        pass = enc.beginComputePass()
      }
      const PROBE = 4e8 // units of the first submission, before any rate is known
      for (const st of stages) {
        for (let t0 = 0; t0 < st.rows; ) {
          const limit = rate > 0 ? rate * budgetMs : PROBE
          let room = Math.floor((limit - pending) / st.cost)
          if (room < Math.min(QR, st.rows - t0) && pending > 0) {
            await flush()
            continue
          }
          room = Math.max(QR, Math.floor(room / QR) * QR) // whole tiles
          const m = Math.min(st.rows - t0, st.max, room)
          st.enc(pass, t0, m)
          pending += m * st.cost
          t0 += m
        }
      }
      pass.end()
      // (an abort during the last submission's recording, or with everything in one submission)
      if (signal?.aborted) throw aborted()
      const nOut = (T / 4) * cfg.proj
      const rb = device.createBuffer({ size: nOut * 4, usage: 0x1 /* MAP_READ */ | CD })
      temps.push(rb) // destroyed in `finally` also when the map fails
      enc.copyBufferToBuffer(out, 0, rb, 0, nOut * 4)
      const tLast = performance.now()
      device.queue.submit([enc.finish()])
      await rb.mapAsync(0x1)
      const ms = performance.now() - tLast
      stats.submits++
      stats.gpuMs += ms
      stats.slowestMs = Math.max(stats.slowestMs, ms)
      hooks.__VIT_LOG?.push(ms)
      const rows = new Float32Array(rb.getMappedRange().slice(0))
      rb.unmap()
      // A dispatch the GPU refused leaves zeros or garbage and no exception: do not hand that on.
      let sum = 0
      for (let i = 0; i < rows.length; i += 7) sum += Math.abs(rows[i])
      if (!(sum > 0) || !Number.isFinite(sum)) throw new Error('bitgpu/vision: the encoder produced no valid output (a GPU error during the encode?)')
      for (const u of unis.splice(0)) u.destroy()
      return { rows, grid: [gw / merge, gh / merge], stats }
    } finally {
      if (scopeOpen) void device.popErrorScope().catch(() => null) // a throw while the buffers were being made
      for (const b of temps) b.destroy()
      for (const u of unis) u.destroy()
    }
  }
  return { run, destroy: () => W.destroy() }
}
