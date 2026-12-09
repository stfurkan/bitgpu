// Runs the vision tower on the GPU: patches -> transformer blocks -> projector -> one row of
// the language model's width per merged 2 x 2 block of patches.
//
// The work is cut into blocks of rows and into submissions sized by time: a submission that
// runs for about three seconds makes WebKit drop the GPU device, and a long one stalls every
// other user of the GPU anywhere. Each submission is waited for and timed, and the next one is
// sized from the measured rate. Everything that is local to a row (norms, the linear layers)
// runs through two small scratch buffers; only the residual stream, the attention output and
// the fused qkv rows are held for the whole picture.
import type { Lin, Norm, VisionWeights } from './mmproj'
import { patchOrder, patchify, resizePositions, type Rgb } from './preprocess'
import { VISION_SHADERS } from './shaders.generated'

// (not imported from the engine's runtime module: the two entries share no engine code)
const isWebKit = (): boolean => {
  const ua = typeof navigator !== 'undefined' ? (navigator.userAgent ?? '') : ''
  return /AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg\//.test(ua)
}
const S_ = 0x80 /* STORAGE */, CD = 0x8 /* COPY_DST */, CS = 0x4 /* COPY_SRC */
const ROWS = 512 // rows per block of a row-local stage: the scratch buffers hold this many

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
  const fmts = new Set<number>([W.patch.fmt, W.mm0.fmt, W.mm2.fmt, ...W.layers.flatMap((l) => [l.qkv.fmt, l.out.fmt, l.up.fmt, l.down.fmt])])
  const pipe = async (name: string, constants?: Record<string, number>): Promise<GPUComputePipeline> =>
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: VISION_SHADERS[name], label: name }), entryPoint: 'main', constants } })
  const [pNorm, pSplit, pScores, pSmax, pSexp, pMix, pMixR, ...pLinList] = await Promise.all([pipe('vit_norm'), pipe('vit_split'), pipe('vit_scores'), pipe('vit_smax'), pipe('vit_sexp'), pipe('vit_mix'), pipe('vit_mixr'), ...[...fmts].map((f) => pipe('vit_linear', { FMT: f }))])
  const pLin = new Map([...fmts].map((f, i) => [f, pLinList[i]]))

  // test hooks: __VIT_BUDGET_MS the time budget, __VIT_LOG receives every submission's ms,
  // __VIT_PROF = {} submits every stage on its own and adds up the ms per kind of stage
  const hooks = globalThis as { __VIT_BUDGET_MS?: number; __VIT_LOG?: number[]; __VIT_PROF?: Record<string, number> }

  async function run(img: Rgb, signal?: AbortSignal): Promise<{ rows: Float32Array; grid: [number, number]; stats: EncodeStats }> {
    const gw = img.width / patch, gh = img.height / patch
    if (!Number.isInteger(gw / merge) || !Number.isInteger(gh / merge)) throw new Error(`bitgpu/vision: internal - image ${img.width}x${img.height} is not a multiple of ${patch * merge}`)
    const T = gw * gh
    const order = patchOrder(gw, gh, merge)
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
      // query rows per attention block: the scores scratch [H, T, rows] stays under 32 MB
      const attRows = Math.max(16, Math.min(Math.ceil(T / 16) * 16, Math.floor((32 << 20) / (H * T * 4) / 16) * 16))
      const sS = buf(H * T * attRows)
      // the softmax runs in chunks of KC keys: partial maxima and partial sums per (head, 16 rows, chunk)
      const KC = 64, NC = Math.ceil(T / KC)
      const sPm = buf(H * (attRows / 16) * NC * 16), sPs = buf(H * (attRows / 16) * NC * 16)
      // The value sum also splits the keys when a full block of rows alone is too few threads to
      // fill the GPU (M1, a 48-row block against 8,160 keys: 56 G multiply-adds a second in one
      // chunk, 138 in four); a block of 3,000 threads or more stays one chunk, which is faster
      // there. The count is fixed per picture from the full block size, not per block: the
      // blocks' sizes follow the time budget, and the sums must not depend on timing (a picture
      // encodes to the same bits every time, which chat.restore relies on).
      const NC2 = Math.max(1, Math.min(Math.ceil(T / 64), Math.ceil(3072 / ((D / 4) * (attRows / 16) * H))))
      const KM = Math.ceil(T / NC2)
      const sPp = buf(H * (D / 4) * (attRows / 16) * NC2 * 64)
      const out = buf((T / 4) * cfg.proj)
      scopeOpen = false
      if (await device.popErrorScope()) throw new Error(`bitgpu/vision: GPU out of memory for a ${img.width}x${img.height} picture (${T / 4} tokens); lower maxTokens`)

      // ---- dispatch helpers ----
      const dispatch = (pass: GPUComputePassEncoder, p: GPUComputePipeline, fields: Array<number | [number]>, bufs: GPUBuffer[], threads: number): void => {
        const ab = new ArrayBuffer(48), dv = new DataView(ab)
        fields.forEach((v, i) => (Array.isArray(v) ? dv.setFloat32(i * 4, v[0], true) : dv.setUint32(i * 4, v >>> 0, true)))
        const u = device.createBuffer({ size: 48, usage: 0x40 /* UNIFORM */ | CD })
        device.queue.writeBuffer(u, 0, ab)
        unis.push(u)
        pass.setPipeline(p)
        pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [u, ...bufs].map((b, i) => ({ binding: i, resource: { buffer: b } })) }))
        const wg = Math.ceil(threads / 64)
        const gx = Math.min(wg, 32768)
        pass.dispatchWorkgroups(gx, Math.ceil(wg / gx), 1)
      }
      // y rows [yo + t0 .. ) = x rows [t0, t0 + n) W^T + bias (+ res) (GELU)
      const linear = (pass: GPUComputePassEncoder, L: Lin, x: GPUBuffer, t0: number, nRows: number, y: GPUBuffer, yo: number, o: { add?: GPUBuffer; res?: GPUBuffer; act?: boolean } = {}): void => {
        const add = o.add ?? L.bias
        dispatch(pass, pLin.get(L.fmt)!, [yo, L.nIn, L.nOut, o.add ? 1 : 0, o.res ? 1 : 0, o.act ? 1 : 0, t0, nRows], [x, L.w, L.sc ?? L.bias, add, o.res ?? add, y], Math.ceil(nRows / 16) * L.nOut)
      }
      const norm = (pass: GPUComputePassEncoder, N: Norm, x: GPUBuffer, t0: number, nRows: number, y: GPUBuffer, yo: number): void =>
        dispatch(pass, pNorm, [t0, nRows, C, yo, [cfg.eps], 0, 0, 0], [x, N.gain, N.bias, y], nRows)

      // ---- the stages: each runs `rows` rows in blocks of at most `max`, `cost` units a row ----
      interface Stage { kind: string; rows: number; max: number; cost: number; enc: (pass: GPUComputePassEncoder, t0: number, n: number) => void }
      const stages: Stage[] = []
      // per query row and key: D multiply-adds for the score and D for the value sum, at about
      // half the linear kernel's rate (M1: 100-130 against 200-240 G a second)
      const ATT = 4
      stages.push({ kind: 'patch', rows: T, max: T, cost: W.patch.nIn * C, enc: (ps, t0, m) => linear(ps, W.patch, x0, t0, m, h, 0, { add: addB }) })
      for (const L of W.layers) {
        const hin = h, hmid = h2
        stages.push({
          kind: 'qkv', rows: T, max: ROWS, cost: 3 * C * C,
          enc: (ps, t0, m) => {
            norm(ps, L.ln1, hin, t0, m, sN, -t0)
            linear(ps, L.qkv, sN, 0, m, sQ, 0)
            dispatch(ps, pSplit, [T, C, H, D, t0, m, 0, 0], [sQ, cosB, sinB, qH, kH, vT], m * H * 3)
          },
        })
        stages.push({
          kind: 'attn', rows: T, max: attRows, cost: ATT * T * C,
          enc: (ps, t0, m) => {
            const n16 = Math.ceil(m / 16) * 16
            dispatch(ps, pScores, [T, H, D, t0, m, n16, [1 / Math.sqrt(D)], 0], [qH, kH, sS], (T / 4) * (n16 / 8) * H)
            dispatch(ps, pSmax, [T, H, n16, KC], [sS, sPm], NC * (n16 / 16) * H)
            dispatch(ps, pSexp, [T, H, n16, KC], [sPm, sS, sPs], NC * (n16 / 16) * H)
            dispatch(ps, pMix, [T, H, D, n16, KM, NC2, 0, 0], [sS, vT, sPp], NC2 * (D / 4) * (n16 / 16) * H)
            dispatch(ps, pMixR, [T, H, D, t0, m, n16, C, KC, NC2, 0, 0, 0], [sPp, sPs, att], (D / 4) * (n16 / 16) * H)
          },
        })
        stages.push({
          kind: 'ffn', rows: T, max: ROWS, cost: C * C + 2 * C * F,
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
        kind: 'proj', rows: T / 4, max: ROWS / 4, cost: 16 * C * C + 4 * C * cfg.proj,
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
        if (signal?.aborted) throw new DOMException('aborted', 'AbortError')
        enc = device.createCommandEncoder()
        pass = enc.beginComputePass()
      }
      const PROBE = 4e8 // units of the first submission, before any rate is known
      for (const st of stages) {
        for (let t0 = 0; t0 < st.rows; ) {
          const limit = rate > 0 ? rate * budgetMs : PROBE
          let room = Math.floor((limit - pending) / st.cost)
          if (room < Math.min(16, st.rows - t0) && pending > 0) {
            await flush()
            continue
          }
          room = Math.max(16, Math.floor(room / 16) * 16) // whole thread groups of the linear kernel
          const m = Math.min(st.rows - t0, st.max, room)
          st.enc(pass, t0, m)
          pending += m * st.cost
          t0 += m
        }
        if (hooks.__VIT_PROF) {
          const before = stats.gpuMs
          await flush()
          hooks.__VIT_PROF[st.kind] = (hooks.__VIT_PROF[st.kind] ?? 0) + stats.gpuMs - before
        }
      }
      pass.end()
      const nOut = (T / 4) * cfg.proj
      const rb = device.createBuffer({ size: nOut * 4, usage: 0x1 /* MAP_READ */ | CD })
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
      rb.destroy()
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
