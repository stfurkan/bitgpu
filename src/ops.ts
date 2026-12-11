// Model ops on top of the dispatch runtime: the kernel choice for each matmul / norm / cache
// write by row count and device path. Shared by both layer runners and the engine's lm_head.
import type { GpuWeight } from './loader'
import { ATT_P, ATT_PC, attLanes, popKernel, popRowsKernel, popRowsX, popShape, popStride, quantThreads, type PopCfg } from './pipelines'
import { isWebKit, type Field, type Runtime } from './runtime'
import type { EngineOptions, ManifestArch } from './types'

/** Per-layer K/V cache buffers, indexed by layer; the q8 block scales alongside (empty otherwise).
 *  Owned by the engine, which grows them in place. */
export interface KvCache {
  Kc: GPUBuffer[]
  Vc: GPUBuffer[]
  Ksc: GPUBuffer[]
  Vsc: GPUBuffer[]
}
export interface OpsEnv {
  device: GPUDevice
  A: ManifestArch
  W: Record<string, GpuWeight>
  rt: Runtime
  kv: KvCache
  useSG: boolean
  /** the adapter's uniform subgroup size (meaningful when useSG) */
  attSG: number
  attFl: { nsg: number; ln: number } | null
  /** whether a step's attention runs the fused kernel right now (the engine switches it while it times the two forms) */
  attFlashOn: () => boolean
  /** up to how many cached positions a query takes the two-kernel short form (0: never) */
  attShort: () => number
  kv8: boolean
  roll: boolean
  COPY_KV: string
  ROWS_MR: number
  prefillTiling: EngineOptions['prefillTiling']
  rollCosT: GPUBuffer | null
  rollSinT: GPUBuffer | null
  /** Hadamard sign vectors by input width (Ternary-Bonsai-2), f32 +1/-1 */
  hadamardSigns: Record<number, GPUBuffer>
  /** Integer decode (matmul_pop); null = float decode. */
  pop: PopCfg | null
  /** unused-output sinks (two: writable bindings may not alias) */
  dummy: GPUBuffer
  dummy2: GPUBuffer
}

/** Options of the Hadamard rotation helper (see `rotate` in createOps). */
export interface RotOpts {
  inverse?: boolean
  dst?: GPUBuffer
  norm?: string
  plain?: GPUBuffer
  regroup?: [number, number, number]
  /** multiply by sigmoid(gate): the doubled q projection [rows, heads, 2 * headDim] and headDim */
  gate?: [GPUBuffer, number]
}

// Leftover rows of a tiled prefill pass from which padding one more 64-row tile beats sending
// them to the multi-row kernel (see tileSplit). Measured on an M1 with a 256-token segment
// plus one tile plus the leftover. Ternary (2B): the multi-row kernel wins by 172 / 94 / 29 ms
// at 8 / 16 / 24 leftover rows and loses by 150 ms at 45, so the crossover is near 27. 1-bit
// (1.7B): it still wins at 45 rows (by 52 ms), so those never pad.
const TILE_PAD_T2 = 28
const TILE_PAD_B1 = 64

export function createOps(env: OpsEnv) {
  const { A, W, rt, useSG, kv8, roll, COPY_KV, ROWS_MR } = env
  const { Kc, Vc, Ksc, Vsc } = env.kv
  const { setup, run, runIO, runN, runWG, isFull, actBuf } = rt
  const Dh = A.head_dim
  const NOTILE = env.prefillTiling === 'never' // force the scalar prefill GEMM (A/B)
  const FORCETILE = env.prefillTiling === 'always' // use tiled even for short prompts (validation)
  // The tiled GEMM wins only once it fills its 64-row tiles, and not on WebKit: measured on
  // Safari 27.2 / M1 it costs about 21 ms per token on the 1.7B against 6.5 for the multi-row
  // kernels (Chrome on the same machine: 5.4 tiled, 6.4 multi-row without subgroups), so 'auto'
  // keeps WebKit on the multi-row kernels at every segment size.
  const NOTILE_AUTO = isWebKit()
  const tiledPrefill = (S: number): boolean => FORCETILE || (!NOTILE && !NOTILE_AUTO && S >= 64)
  // The ternary tiled GEMM does win on WebKit once it fills its tiles: one layer's four matmuls
  // of the 2B at 256 rows, Safari 27.2 / M1, 52 ms tiled against 80 multi-row. Under 64 rows
  // the multi-row kernels stay ahead there too. globalThis.__T2_TILE_WEBKIT = false: as before.
  const tiledT2 = (S: number): boolean => FORCETILE || (!NOTILE && S >= 64 && (!NOTILE_AUTO || (globalThis as { __T2_TILE_WEBKIT?: boolean }).__T2_TILE_WEBKIT !== false))
  // Segments too short for the tiled GEMM use the multi-row scalar kernels: rows per thread for
  // an S-row pass, 0 = the one-row scalar kernel. Measured on Apple silicon (1.7B and 4B, with
  // and without subgroups): 8 rows wins from S=8, 4 rows for S=4..7, and below 4 the padded
  // rows cost more than the shared weight decode saves. All three are bit-identical.
  const mrRows = (S: number): number => (tiledPrefill(S) || (globalThis as { __PREFILL_MR?: boolean }).__PREFILL_MR === false ? 0 : S >= 8 ? 8 : S >= 4 ? 4 : 0)
  // A tiled pass of S rows: [rows in full 64-row tiles, leftover rows, rows per thread for the
  // leftover]. With the multi-row kernels off (test hook, or prefillTiling 'always' on a short
  // segment) the tiled kernel takes every row, padding its last tile as it did before 0.20.
  // From `pad` leftover rows on the tiled kernel takes them too, as one more (padded) tile.
  const tileSplit = (S: number, pad = TILE_PAD_B1): [number, number, number] => {
    const rest = S % 64
    if (rest === 0 || S < 64 || (globalThis as { __PREFILL_MR?: boolean }).__PREFILL_MR === false) return [S, 0, 0]
    if (rest >= ((globalThis as { __TILE_PAD?: number }).__TILE_PAD ?? pad)) return [S, 0, 0]
    return [S - rest, rest, rest >= 8 ? 8 : 4]
  }
  // out16: write the normalized activation as f16 (activation:'f16' decode path; feeds the f16
  // matmuls). Requires the subgroup path, which actF16 already guarantees.
  const rms = (pass: GPUComputePassEncoder, x: GPUBuffer, g: string, R: number, Dn: number, out: GPUBuffer, out16 = false): void =>
    out16
      ? runN(pass, 'rmsnorm_sg_af16', [['u', R], ['u', Dn], ['f', A.rms_eps], ['u', 0]], [x, W[g].buf!], out, R)
      : useSG
        ? runN(pass, 'rmsnorm_sg', [['u', R], ['u', Dn], ['f', A.rms_eps], ['u', 0]], [x, W[g].buf!], out, R)
        : runN(pass, 'rmsnorm_wg', [['u', R], ['u', Dn], ['f', A.rms_eps], ['u', 0]], [x, W[g].buf!], out, R)
  // ── Ternary weights (Ternary-Bonsai-2): the matmul_t2 kernel family ──
  // Integer arithmetic: a pass whose input comes from the rotation is fed int8 bit planes
  // (rotate writes them) and runs matmul_pop (one row: a decode step) or matmul_pop_rows
  // (several: prefill, where POP.rows says the batched kernels exist). rt.POP turns it off for
  // good (the float fallback) and rt.FLOAT for a pass - forward() is float whatever its row
  // count, and so is prefill without the batched kernels, so a one-token prompt or a one-row
  // prefill segment is not a special case; the differential check (FORCE_SLOW) and the older
  // rotation kernel are float too.
  const POP = env.pop
  const STR = POP ? popStride(POP) : 0 // vec4 words per 128 activation elements
  const popRow = (S: number): boolean => POP !== null && rt.POP && !rt.FLOAT && (S === 1 || POP.rows === true) && !rt.FORCE_SLOW && (globalThis as { __HADAMARD2?: boolean }).__HADAMARD2 !== true
  const popW = (w: GpuWeight, S: number): boolean => popRow(S) && w.rot === true && w.K! % 128 === 0
  // The 1-bit models (no rotation to quantize in): one activation row to int8 bit planes with
  // quant_planes, `norm` = the gamma tensor of an RMSNorm done in the same dispatch. Their
  // layer runner calls this and popMM itself where popRow says so.
  function quantize(pass: GPUComputePassEncoder, x: GPUBuffer, n: number, norm?: string, rows = 1): GPUBuffer {
    const out = actBuf(rows * (n / 128) * STR * 4)
    setup(pass, 'quant_planes', [['u', n], ['u', norm ? 1 : 0], ['f', A.rms_eps], ['u', rows]], [x, norm ? W[norm].buf! : x], [out])
    if (isFull('quant_planes')) pass.dispatchWorkgroups(Math.ceil(n / 32 / (256 / QTPU)), rows)
    else pass.dispatchWorkgroups(1)
    if (rt.SNR) {
      let xf = x // the unquantized activation, for the float kernels of the check
      if (norm) {
        xf = actBuf(n)
        rms(pass, x, norm, 1, n, xf)
      }
      floatOf.set(out, xf)
    }
    return out
  }
  const QTPU = quantThreads()
  // rt.SNR (the quality check): the float form of each quantized activation, so the float kernel
  // can run beside the integer one on the same input
  const floatOf = new WeakMap<GPUBuffer, GPUBuffer>()
  /** matmul_pop: mode 0 split, 1 residual, 2 SwiGLU (n[0] = features); `head`: the LM head's
   *  shape. S > 1 rows run matmul_pop_rows, which gives every row matmul_pop's values. */
  function popMM(pass: GPUComputePassEncoder, w: GpuWeight, xq: GPUBuffer, mode: number, n: [number, number, number], resid: GPUBuffer | null, outs: GPUBuffer[], head = false, S = 1): void {
    if (S > 1) {
      const xr = rt.SMALLM ? 4 : popRowsX(S) // a pooled verify pass (2..9 rows) keeps one pipeline for every row count
      const items = mode === 2 ? n[0] : n[0] + n[1] + n[2]
      runIO(pass, popRowsKernel(mode, xr), [['u', S], ['u', w.K!], ['u', w.nb!], ['u', n[0]], ['u', n[1]], ['u', n[2]], ['u', 0], ['u', 0]], [xq, w.sign!, w.scales!, resid ?? w.scales!], outs, Math.ceil(items / (mode === 2 ? 1 : 2)) * Math.ceil(S / xr))
      return
    }
    const shape = popShape(POP!, mode, w.K!, head)
    const groups = Math.ceil((mode === 2 ? n[0] : n[0] + n[1] + n[2]) / shape[0])
    const nwg = Math.ceil(groups / (64 / shape[1]))
    const gx = Math.min(nwg, 65535)
    runWG(pass, popKernel(mode, shape), [['u', w.K!], ['u', w.nb!], ['u', n[0]], ['u', n[1]], ['u', n[2]], ['u', gx], ['u', 0], ['u', 0]], [xq, w.sign!, w.scales!, resid ?? w.scales!], outs, gx, Math.ceil(nwg / gx))
  }
  // Rows per thread of the multi-row prefill kernels for an S-row pass (0 = one row per thread).
  const t2Rows = (S: number): number => ((globalThis as { __PREFILL_MR?: boolean }).__PREFILL_MR === false ? 0 : S >= 8 ? 8 : S >= 4 ? 4 : 0)
  function fusedT2(pass: GPUComputePassEncoder, w: GpuWeight, inBuf: GPUBuffer, S: number, outs: GPUBuffer[], float = false, head = false): void {
    const Ntot = w.N0! + w.N1! + w.N2!
    const ins = [inBuf, w.sign!, w.scales!]
    if (!float && popW(w, S)) {
      popMM(pass, w, inBuf, 0, [w.N0!, w.N1!, w.N2!], null, outs, head, S)
      if (rt.SNR) {
        const ref = [actBuf(w.N0!), w.N1 ? actBuf(w.N1) : env.dummy, w.N2 ? actBuf(w.N2) : env.dummy2]
        fusedT2(pass, w, floatOf.get(inBuf)!, S, ref, true)
        ;[w.N0!, w.N1!, w.N2!].forEach((n, i) => n && rt.SNR!.push([`split ${w.K}->${n}`, outs[i], ref[i], n]))
      }
    } else if (S === 1) {
      const gx = Math.min(Ntot, 65535) // decode GEMV: one workgroup per output column
      runWG(pass, useSG ? 'matmul_t2_split_sg' : 'matmul_t2_split_wg', [['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', gx]], ins, outs, gx, Math.ceil(Ntot / gx))
    } else if (tiledT2(S)) {
      // long segments: the tiled GEMM over the full 64-row tiles, the multi-row
      // kernel for the leftover rows - the same split as the 1-bit path (see fusedMM)
      const [full, rest, rows] = tileSplit(S, TILE_PAD_T2)
      if (full) runWG(pass, 'matmul_t2_split_tiled', [['u', full], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!]], ins, outs, Math.ceil(Ntot / 32), Math.ceil(full / 64))
      if (rest) runIO(pass, `matmul_t2_split_mr${rows}`, [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', full], ['u', 0]], ins, outs, Math.ceil(rest / rows) * Ntot)
    } else if (t2Rows(S)) {
      const rows = t2Rows(S) // prefill: several rows per thread, bit-identical to matmul_t2_split
      runIO(pass, `matmul_t2_split_mr${rows}`, [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', 0], ['u', 0]], ins, outs, Math.ceil(S / rows) * Ntot)
    } else {
      runIO(pass, 'matmul_t2_split', [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!]], ins, outs, S * Ntot)
    }
  }
  function residT2(pass: GPUComputePassEncoder, w: GpuWeight, inBuf: GPUBuffer, resid: GPUBuffer, S: number, out: GPUBuffer, float = false): void {
    const ins = [inBuf, w.sign!, w.scales!, resid]
    if (!float && popW(w, S)) {
      popMM(pass, w, inBuf, 1, [w.N!, 0, 0], resid, [out, env.dummy, env.dummy2], false, S)
      if (rt.SNR) {
        // the projection alone on both sides (split kernels), so the ratio is not flattered by the residual
        const a = actBuf(w.N!), b = actBuf(w.N!)
        popMM(pass, w, inBuf, 0, [w.N!, 0, 0], null, [a, env.dummy, env.dummy2])
        fusedT2(pass, { ...w, N0: w.N!, N1: 0, N2: 0 }, floatOf.get(inBuf)!, S, [b, env.dummy, env.dummy2], true)
        rt.SNR.push([`resid ${w.K}->${w.N}`, a, b, w.N!])
      }
    } else if (S === 1 && useSG) {
      const nwg = Math.ceil(w.N! / ROWS_MR) // multi-row GEMV: ROWS_MR output cols per workgroup
      const gx = Math.min(nwg, 65535)
      runWG(pass, 'matmul_t2_resid_mr_sg', [['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', gx], ['u', 0], ['u', 0]], ins, [out], gx, Math.ceil(nwg / gx))
    } else if (S === 1) {
      const gx = Math.min(w.N!, 65535)
      runWG(pass, 'matmul_t2_resid_wg', [['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', gx], ['u', 0], ['u', 0]], ins, [out], gx, Math.ceil(w.N! / gx))
    } else if (tiledT2(S)) {
      const [full, rest, rows] = tileSplit(S, TILE_PAD_T2) // full tiles tiled, leftover rows multi-row
      if (full) runWG(pass, 'matmul_t2_resid_tiled', [['u', full], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 0], ['u', 0]], ins, [out], Math.ceil(w.N! / 32), Math.ceil(full / 64))
      if (rest) runIO(pass, `matmul_t2_resid_mr${rows}`, [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', full], ['u', 0]], ins, [out], Math.ceil(rest / rows) * w.N!)
    } else if (t2Rows(S)) {
      const rows = t2Rows(S)
      runIO(pass, `matmul_t2_resid_mr${rows}`, [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 0], ['u', 0]], ins, [out], Math.ceil(S / rows) * w.N!)
    } else {
      runIO(pass, 'matmul_t2_resid', [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 0], ['u', 0]], ins, [out], S * w.N!)
    }
  }
  // The Hadamard rotation of an activation [rows, width]: forward is H(D .* x), what a rotated
  // matrix is fed; inverse is D .* H(x), an embedding row brought back. Returns the rotated
  // buffer - `dst` if given, else fresh scratch.
  //
  // One dispatch of hadamard_wg (the transform in workgroup memory), which can also do the
  // RMSNorm that produces x (`norm`: the gamma tensor's name; `plain`: where the normed,
  // unrotated vector goes, when something reads it) and read x with the value heads regrouped
  // (`regroup`: [head dim, key heads, repeats]). globalThis.__HADAMARD2 selects the older
  // thread-per-element kernel instead (one pass for blocks up to 64, two beyond; the norm and
  // the regroup as dispatches of their own): the reference, and the A/B baseline.
  const HB = A.hadamard?.block_size ?? 0
  function rotate(pass: GPUComputePassEncoder, x: GPUBuffer, rows: number, width: number, o: RotOpts = {}): GPUBuffer {
    const signs = env.hadamardSigns[width]
    if (!signs) throw new Error(`bitgpu: internal - no Hadamard sign vector for width ${width}`)
    const n = rows * width
    const inverse = o.inverse ?? false
    const scale = 1 / Math.sqrt(HB)
    if ((globalThis as { __HADAMARD2?: boolean }).__HADAMARD2 !== true) {
      // integer arithmetic: the forward rotation writes int8 bit planes for matmul_pop
      const q = popRow(rows) && !inverse && width % 128 === 0
      const out = q ? actBuf(rows * (width / 128) * STR * 4) : (o.dst ?? actBuf(n))
      const flags = (inverse ? 2 : 1) | (o.norm ? 4 : 0) | (o.plain ? 8 : 0) | (o.regroup ? 16 : 0) | (o.gate ? 32 : 0) | (q ? 64 : 0)
      const [hd, nk, rep] = o.regroup ?? [o.gate ? o.gate[1] : 1, 1, 1]
      const fields: Field[] = [['u', rows], ['u', width], ['u', flags], ['f', A.rms_eps], ['f', scale], ['u', hd], ['u', nk], ['u', rep]]
      // unused bindings still need a buffer: the sign vector for gamma (both read-only), sinks
      // for the outputs not written (y2, and y or yq)
      setup(pass, 'hadamard_wg', fields, [x, signs, o.norm ? W[o.norm].buf! : o.gate ? o.gate[0] : signs], q ? [env.dummy, o.plain ?? env.dummy2, out] : [out, o.plain ?? env.dummy, env.dummy2])
      const [gx, gy] = rt.grid2d((rows * width) / HB)
      pass.dispatchWorkgroups(isFull('hadamard_wg') ? gx : 1, isFull('hadamard_wg') ? gy : 1, 1)
      if (q && rt.SNR) {
        const xf = actBuf(n) // the same rotation as f32, for the float kernels of the check
        setup(pass, 'hadamard_wg', [['u', rows], ['u', width], ['u', flags & ~64], ['f', A.rms_eps], ['f', scale], ['u', hd], ['u', nk], ['u', rep]], [x, signs, o.norm ? W[o.norm].buf! : o.gate ? o.gate[0] : signs], [xf, o.plain ?? env.dummy, env.dummy2])
        pass.dispatchWorkgroups(gx, gy, 1)
        floatOf.set(out, xf)
      }
      return out
    }
    let src = x
    if (o.norm) {
      src = o.plain ?? actBuf(n)
      rms(pass, x, o.norm, rows, width, src)
    }
    if (o.regroup) src = regroup(pass, src, rows, ...o.regroup)
    if (o.gate) {
      const [qg, hd] = o.gate
      const gate = actBuf(n)
      const gated = actBuf(n)
      run(pass, 'split_head', [['u', rows], ['u', width / hd], ['u', hd], ['u', hd]], [qg], gate, n)
      run(pass, 'gate_sigmoid', [['u', n], ['u', 0], ['u', 0], ['u', 0]], [src, gate], gated, n)
      src = gated
    }
    const R1 = Math.min(HB, 64)
    const R2 = HB / R1
    const pre = inverse ? 0 : 1 // input signs on the first pass
    const post = inverse ? 2 : 0 // output signs on the last
    if (R2 === 1) {
      const out = o.dst ?? actBuf(n)
      run(pass, 'hadamard', [['u', n], ['u', width], ['u', R1], ['u', 1], ['u', pre | post], ['f', scale], ['u', 0], ['u', 0]], [src, signs], out, n)
      return out
    }
    const mid = actBuf(n)
    run(pass, 'hadamard', [['u', n], ['u', width], ['u', R1], ['u', 1], ['u', pre], ['f', 1], ['u', 0], ['u', 0]], [src, signs], mid, n)
    const out = o.dst ?? actBuf(n)
    run(pass, 'hadamard', [['u', n], ['u', width], ['u', R2], ['u', R1], ['u', post], ['f', scale], ['u', 0], ['u', 0]], [mid, signs], out, n)
    return out
  }
  /** The input a projection reads: rotated when its stored weight is in the Hadamard basis. */
  const rotIn = (pass: GPUComputePassEncoder, w: GpuWeight, x: GPUBuffer, rows: number): GPUBuffer => (w.rot ? rotate(pass, x, rows, w.K!) : x)
  /** RMSNorm of x [rows, width] as the input of projection `w`: rotated in the same dispatch for
   *  a Hadamard-basis weight. `plain` receives the normed vector itself when something else
   *  reads it (and always for a plain-basis weight, where it is also what is returned). */
  function rmsIn(pass: GPUComputePassEncoder, w: GpuWeight, x: GPUBuffer, g: string, rows: number, width: number, plain?: GPUBuffer): GPUBuffer {
    if (w.rot) return rotate(pass, x, rows, width, { norm: g, plain })
    const out = plain ?? actBuf(rows * width)
    rms(pass, x, g, rows, width, out)
    return out
  }
  /** A dense f32 projection y[S, N] = x @ W^T (the Ternary-Bonsai-2 DeltaNet a/b inputs). */
  const denseMM = (pass: GPUComputePassEncoder, w: GpuWeight, inBuf: GPUBuffer, S: number, out: GPUBuffer): void =>
    run(pass, 'matmul_f32', [['u', S], ['u', w.N!], ['u', w.K!], ['u', 0]], [inBuf, w.buf!], out, S * w.N!)
  /** Value heads tiled -> grouped (gdn_v_grouped), on an activation [rows, hd * nk * rep]. */
  function regroup(pass: GPUComputePassEncoder, x: GPUBuffer, rows: number, hd: number, nk: number, rep: number): GPUBuffer {
    const n = rows * hd * nk * rep
    const out = actBuf(n)
    run(pass, 'gdn_regroup', [['u', n], ['u', hd], ['u', nk], ['u', rep]], [x], out, n)
    return out
  }

  // fused q/k/v or gate/up matmul
  function fusedMM(pass: GPUComputePassEncoder, w: GpuWeight, inBuf: GPUBuffer, S: number, outs: GPUBuffer[], af = false): void {
    if (w.ternary) return fusedT2(pass, w, inBuf, S, outs)
    const Ntot = w.N0! + w.N1! + w.N2!
    if (useSG && S === 1) {
      const gx = Math.min(Ntot, 65535)
      // af: the input activation is f16 (decode f16-activation mode); outputs stay f32.
      runWG(pass, af ? 'matmul_split_sg_af16' : 'matmul_split_sg', [['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', gx]], [inBuf, w.sign!, w.scales!], outs, gx, Math.ceil(Ntot / gx))
    } else if (S === 1) {
      const gx = Math.min(Ntot, 65535) // no-subgroup decode: workgroup-reduction GEMV
      runWG(pass, 'matmul_split_wg', [['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', gx]], [inBuf, w.sign!, w.scales!], outs, gx, Math.ceil(Ntot / gx))
    } else if (useSG && S === rt.SMALLM) {
      const gx = Math.min(Ntot, 65535) // small-batch GEMV: weights read once for all S rows
      runWG(pass, 'matmul_split_sm', [['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', gx], ['u', S]], [inBuf, w.sign!, w.scales!], outs, gx, Math.ceil(Ntot / gx))
    } else if (mrRows(S)) {
      const rows = mrRows(S) // short prefill segment: several rows per thread, bit-identical to matmul_split
      runIO(pass, `matmul_split_mr${rows}`, [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', 0], ['u', 0]], [inBuf, w.sign!, w.scales!], outs, Math.ceil(S / rows) * Ntot)
    } else if (tiledPrefill(S)) {
      // long-prompt prefill: tiled GEMM over the full 64-row tiles, then the leftover rows with the
      // multi-row kernel (a partial tile costs the tiled kernel as much as a full one)
      const [full, rest, rows] = tileSplit(S)
      if (full) runWG(pass, 'matmul_split_tiled', [['u', full], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!]], [inBuf, w.sign!, w.scales!], outs, Math.ceil(Ntot / 64), Math.ceil(full / 64))
      if (rest) runIO(pass, `matmul_split_mr${rows}`, [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!], ['u', full], ['u', 0]], [inBuf, w.sign!, w.scales!], outs, Math.ceil(rest / rows) * Ntot)
    } else {
      runIO(pass, 'matmul_split', [['u', S], ['u', w.K!], ['u', w.nb!], ['u', w.N0!], ['u', w.N1!], ['u', w.N2!]], [inBuf, w.sign!, w.scales!], outs, S * Ntot)
    }
  }
  /** rt.SNR (the quality check) on the 1-bit models: the projections of quantized input `xq`,
   *  each alone (`n`: the split form's row counts), through the integer kernel and through the
   *  float kernel from the unquantized input; both results recorded under `roles[i] K->N`. */
  function snrPair(pass: GPUComputePassEncoder, roles: string[], w: GpuWeight, xq: GPUBuffer, n: [number, number, number]): void {
    if (!rt.SNR) return
    const outs = (): GPUBuffer[] => n.map((m, i) => (m ? actBuf(m) : i === 2 ? env.dummy2 : env.dummy))
    const a = outs(),
      b = outs()
    popMM(pass, w, xq, 0, n, null, a)
    fusedMM(pass, { ...w, N0: n[0], N1: n[1], N2: n[2] }, floatOf.get(xq)!, 1, b)
    n.forEach((m, i) => m && rt.SNR!.push([`${roles[i]} ${w.K}->${m}`, a[i], b[i], m]))
  }
  // o_proj / down_proj matmul with fused residual add. in16: the activation inBuf is f16 (the
  // f16 SwiGLU intermediate for down_proj); decode subgroup path only.
  function residMM(pass: GPUComputePassEncoder, w: GpuWeight, inBuf: GPUBuffer, resid: GPUBuffer, S: number, out: GPUBuffer, in16 = false): void {
    if (w.ternary) return residT2(pass, w, inBuf, resid, S, out)
    if (useSG && S === 1) {
      const nwg = Math.ceil(w.N! / ROWS_MR) // multi-row GEMV: ROWS_MR output cols per workgroup
      const gx = Math.min(nwg, 65535)
      runWG(pass, in16 ? 'matmul_resid_mr_sg_af16' : 'matmul_resid_mr_sg', [['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', gx], ['u', 0], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], gx, Math.ceil(nwg / gx))
    } else if (S === 1) {
      const gx = Math.min(w.N!, 65535) // no-subgroup decode: workgroup-reduction GEMV + residual
      runWG(pass, 'matmul_resid_wg', [['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', gx], ['u', 0], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], gx, Math.ceil(w.N! / gx))
    } else if (useSG && S === rt.SMALLM) {
      const gx = Math.min(w.N!, 65535) // small-batch GEMV + residual
      runWG(pass, 'matmul_resid_sm', [['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', gx], ['u', S], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], gx, Math.ceil(w.N! / gx))
    } else if (mrRows(S)) {
      const rows = mrRows(S) // short prefill segment: several rows per thread, bit-identical to matmul_resid
      runIO(pass, `matmul_resid_mr${rows}`, [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 0], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], Math.ceil(S / rows) * w.N!)
    } else if (tiledPrefill(S)) {
      const [full, rest, rows] = tileSplit(S) // full tiles tiled, leftover rows multi-row (see fusedMM)
      if (full) runWG(pass, 'matmul_resid_tiled', [['u', full], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 0], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], Math.ceil(w.N! / 64), Math.ceil(full / 64))
      if (rest) runIO(pass, `matmul_resid_mr${rows}`, [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', full], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], Math.ceil(rest / rows) * w.N!)
    } else {
      runIO(pass, 'matmul_resid', [['u', S], ['u', w.N!], ['u', w.K!], ['u', w.nb!], ['u', 128], ['u', 0]], [inBuf, w.sign!, w.scales!, resid], [out], S * w.N!)
    }
  }

  // Append `rows` rows of Dh f32 values into layer li's K (which=0) or V (which=1) cache at row
  // dstRow0, quantizing under q8 (copy_kv8 is a per-row workgroup kernel with two outputs, so it
  // cannot ride the flat COPY_KV dispatch).
  function appendKV(pass: GPUComputePassEncoder, src: GPUBuffer, which: 0 | 1, li: number, rows: number, dstRow0: number): void {
    const data = which === 0 ? Kc[li] : Vc[li]
    if (kv8) {
      setup(pass, 'copy_kv8', [['u', rows], ['u', Dh], ['u', dstRow0], ['u', 0]], [src], [data, which === 0 ? Ksc[li] : Vsc[li]])
      pass.dispatchWorkgroups(isFull('copy_kv8') ? rows : 1)
    } else {
      run(pass, COPY_KV, [['u', rows * Dh], ['u', dstRow0 * Dh], ['u', 0], ['u', 0]], [src], data, rows * Dh)
    }
  }
  // The attention kernel's cache bindings by KV mode (q8 adds the block-scale buffers).
  const attIns = (qr: GPUBuffer, li: number): GPUBuffer[] => {
    const ins = kv8 ? [qr, Kc[li], Vc[li], Ksc[li], Vsc[li]] : [qr, Kc[li], Vc[li]]
    if (roll) ins.push(env.rollCosT!, env.rollSinT!) // read-time K rotation tables
    return ins
  }
  // Decode-step attention spread over threads instead of walking the cached positions in series
  // (four short dispatches; see shaders/attn1_scores.wgsl):
  //   scores  q . k for every position, each key row read once for the G = H / KV heads that
  //           share it - laid along head_dim in one subgroup where the device has subgroups,
  //           else one thread per key row
  //   soft    exp(score - max) in place and its sum, once per head
  //   mix     weight * value, split over chunks of ATT_P positions, each value row read once
  //   reduce  the chunks' partial sums added in order, divided by the sum of the weights
  // For every cache mode: f32, f16, q8, and the rolling window, whose unroped keys the scores
  // kernel rotates at read. The scratch buffers (scores [S, H, positions], the partial sums and
  // the weight sums) are shared by every layer (their dispatches run in order) and regrown by
  // doubling; the decode pool rebuilds a bind group when a bound buffer changes. A buffer must
  // not be replaced while an encoder that uses it is still open - a destroyed buffer survives
  // submitted work, not a submit to come, and decode steps are encoded several per submit - so
  // a decode step sizes them for the whole cache as it is allocated (which grows only between
  // turns), and a prefill segment for its largest group of rows, on its first layer.
  //
  // S > 1 (integer prefill): the S queries of a segment, query s seeing L + s positions, in
  // groups of rows whose scores AND partial sums each fit ATT_ROWS_BYTES (and the device's
  // binding limit). Each query gets the decode step's values bit for bit, whatever the group
  // size: the serial prefill kernels sum in another order, and int8 rounding turns a last-bit
  // difference into a different token now and then.
  const ATT_ROWS_BYTES = Math.min(32 << 20, env.device.limits.maxStorageBufferBindingSize)
  const ATT_LN = attLanes(Dh)
  const attSG = env.attSG
  let attScores: GPUBuffer | null = null
  let attScoresS: GPUBuffer | null = null
  let attPart: GPUBuffer | null = null
  let attSum: GPUBuffer | null = null
  const grow = (b: GPUBuffer | null, need: number, min: number): GPUBuffer => {
    if (b && b.size >= need) return b
    b?.destroy()
    return env.device.createBuffer({ size: Math.max(min, 1 << (32 - Math.clz32(need - 1))), usage: GPUBufferUsage.STORAGE })
  }
  function attn1(pass: GPUComputePassEncoder, qr: GPUBuffer, li: number, L: number, att: GPUBuffer, S = 1): void {
    const H = A.heads,
      KV = A.kv_heads
    const sfx = kv8 ? '_kv8' : COPY_KV === 'copy_kv16' ? '_kv16' : ''
    const kS = `${attSG ? 'attn1_scores_sg' : 'attn1_scores'}${sfx}`,
      kM = `attn1_mix${sfx}`
    const tabs = roll ? [env.rollCosT!, env.rollSinT!] : [qr, qr] // read only when rolling
    const perRow = (n: number, r0: number, sz = false): [number, number] => {
      const Lm = sz ? Lsz(L + r0 + n - 1) : L + r0 + n - 1
      return [H * Lm * 4, Math.ceil(Lm / ATT_P) * ATT_LN * H * Dh * 4] // scores, partial sums: bytes per query
    }
    // positions to size the scratch for: a decode step, the cache's whole capacity
    const capRows = Math.floor(Vc[li].size / (KV * Dh * (kv8 ? 1 : COPY_KV === 'copy_kv16' ? 2 : 4)))
    const Lsz = (Lm: number): number => (S === 1 ? Math.max(Lm, capRows) : Lm)
    // Queries that see at most attShort() positions take the short form: scores by key row, then
    // softmax and value sum in one kernel (attn1_softmix). Which form a query takes depends only
    // on its own position count, so a prefilled row still gets the decode step's values.
    const nShort = Math.max(0, Math.min(S, env.attShort() - L + 1))
    const go1 = (name: string, wg: number): void => {
      const [x, y] = rt.grid2d(wg)
      const full = isFull(name)
      pass.dispatchWorkgroups(full ? x : 1, full ? y : 1, 1)
    }
    if (nShort > 0) {
      const kR = `attn1_scores${sfx}`,
        kX = `attn1_softmix${sfx}`
      const groupS = (r0: number): number => {
        let n = nShort - r0
        while (n > 1 && n * H * (L + r0 + n - 1) * 4 > ATT_ROWS_BYTES) n = Math.ceil(n / 2)
        return n
      }
      let need = 0
      for (let r0 = 0; r0 < nShort; r0 += groupS(r0)) need = Math.max(need, groupS(r0) * H * Lsz(L + r0 + groupS(r0) - 1) * 4)
      attScoresS = grow(attScoresS, need, H * 1024 * 4) // its own buffer: the staged form may regrow attScores in this same encoder
      const sc = attScoresS
      for (let r0 = 0; r0 < nShort; ) {
        const n = groupS(r0)
        const L0 = L + r0,
          Lm = L0 + n - 1
        setup(pass, kR, [['u', H], ['u', KV], ['u', Dh], ['u', L0], ['f', 1 / Math.sqrt(Dh)], ['u', n], ['u', r0], ['u', 0]], kv8 ? [qr, Kc[li], Ksc[li], ...tabs] : [qr, Kc[li], ...tabs], [sc])
        go1(kR, Math.ceil((n * Lm * KV) / 64))
        setup(pass, kX, [['u', H], ['u', KV], ['u', Dh], ['u', L0], ['u', n], ['u', r0], ['u', 0], ['u', 0]], kv8 ? [sc, Vc[li], Vsc[li]] : [sc, Vc[li]], [att])
        go1(kX, (n * H * Dh) / 4)
        r0 += n
      }
      if (nShort === S) return
    }
    if (env.attFl && env.attFlashOn()) {
      // the fused kernel: one dispatch, and a second where a query sees more than ATT_P positions
      const kF = `attn1_flash${sfx}`
      const W = Dh / 4 + 1
      const bytes = (m: number, r0: number, sz = false): number => m * Math.ceil((sz ? Lsz(L + r0 + m - 1) : L + r0 + m - 1) / ATT_P) * H * W * 16
      const group = (r0: number): number => {
        let n = S - r0
        while (n > 1 && bytes(n, r0) > ATT_ROWS_BYTES) n = Math.ceil(n / 2)
        return n
      }
      let need = 0
      for (let r0 = nShort; r0 < S; r0 += group(r0)) need = Math.max(need, bytes(group(r0), r0, true))
      attPart = grow(attPart, need, 8 * H * W * 16)
      for (let r0 = nShort; r0 < S; ) {
        const n = group(r0)
        const L0 = L + r0,
          Lm = L0 + n - 1,
          chunks = Math.ceil(Lm / ATT_P)
        const pt = attPart
        const f: Field[] = [['u', H], ['u', KV], ['u', Dh], ['u', L0], ['f', 1 / Math.sqrt(Dh)], ['u', n], ['u', r0], ['u', 0]]
        const go = (name: string, wg: number): void => {
          const [x, y] = rt.grid2d(wg)
          const full = isFull(name)
          pass.dispatchWorkgroups(full ? x : 1, full ? y : 1, 1)
        }
        setup(pass, kF, f, kv8 ? [qr, Kc[li], Ksc[li], Vc[li], Vsc[li]] : [qr, Kc[li], Vc[li], ...tabs], [pt, att])
        go(kF, n * chunks * KV)
        if (Lm > ATT_P) {
          setup(pass, 'attn1_flash_reduce', f, [pt], [att])
          go('attn1_flash_reduce', Math.ceil((n * H * Dh) / 4 / 64))
        }
        r0 += n
      }
      return
    }
    // queries in a group: as many as keep both scratch buffers under the cap
    const group = (r0: number): number => {
      let n = S - r0
      while (n > 1 && n * Math.max(...perRow(n, r0)) > ATT_ROWS_BYTES) n = Math.ceil(n / 2)
      return n
    }
    const needs = [0, 0, 0]
    for (let r0 = nShort; r0 < S; r0 += group(r0)) {
      const n = group(r0)
      const [bs, bp] = perRow(n, r0, true)
      needs[0] = Math.max(needs[0], n * bs)
      needs[1] = Math.max(needs[1], n * bp)
      needs[2] = Math.max(needs[2], n * H * 4)
    }
    attScores = grow(attScores, needs[0], H * 1024 * 4)
    attPart = grow(attPart, needs[1], 8 * ATT_LN * H * Dh * 4)
    attSum = grow(attSum, needs[2], 256 * H * 4)
    for (let r0 = nShort; r0 < S; ) {
      const n = group(r0)
      const L0 = L + r0,
        Lm = L0 + n - 1,
        chunks = Math.ceil(Lm / ATT_P)
      const sc = attScores,
        pt = attPart,
        sm = attSum
      const fS: Field[] = [['u', H], ['u', KV], ['u', Dh], ['u', L0], ['f', 1 / Math.sqrt(Dh)], ['u', n], ['u', r0], ['u', 0]]
      const fM: Field[] = [['u', H], ['u', KV], ['u', Dh], ['u', L0], ['u', n], ['u', r0], ['u', 0], ['u', 0]]
      const go = (name: string, wg: number): void => {
        const [x, y] = rt.grid2d(wg)
        const f = isFull(name)
        pass.dispatchWorkgroups(f ? x : 1, f ? y : 1, 1)
      }
      if (attSG) {
        setup(pass, kS, fS, kv8 ? [qr, Kc[li], Ksc[li]] : [qr, Kc[li]], [sc])
        go(kS, n * Math.ceil(Lm / ATT_PC) * KV)
      } else {
        setup(pass, kS, fS, kv8 ? [qr, Kc[li], Ksc[li], ...tabs] : [qr, Kc[li], ...tabs], [sc])
        go(kS, Math.ceil((n * Lm * KV) / 64))
      }
      setup(pass, 'attn1_soft', fM, [], [sc, sm])
      go('attn1_soft', n * H)
      setup(pass, kM, fM, kv8 ? [sc, Vc[li], Vsc[li]] : [sc, Vc[li]], [pt])
      go(kM, n * chunks * KV)
      setup(pass, 'attn1_reduce', fM, [pt, sm], [att])
      go('attn1_reduce', Math.ceil((n * H * Dh) / 4 / 64))
      r0 += n
    }
  }
  function lmHead(pass: GPUComputePassEncoder, fn: GPUBuffer, M: number, out: GPUBuffer, float = false): void {
    const lm = W.lm_head
    if (!float && !lm.ternary && POP !== null && popRow(M) && lm.K! % 128 === 0 && lm.lo === -1 && lm.hi === 1) {
      // 1-bit head, integer decode: the final hidden state quantized, then the popcount GEMV
      popMM(pass, lm, quantize(pass, fn, lm.K!, undefined, M), 0, [lm.N!, 0, 0], null, [out, env.dummy, env.dummy2], true, M)
      if (rt.SNR) {
        const ref = actBuf(lm.N!)
        lmHead(pass, fn, M, ref, true)
        rt.SNR.push([`head ${lm.K}->${lm.N}`, out, ref, lm.N!])
      }
      return
    }
    if (lm.ternary) {
      // A ternary head is a plain projection [vocab, hidden]; a Hadamard-basis head (a folded
      // output.weight, or the tied embedding table) reads the rotated final hidden state.
      return fusedT2(pass, { ...lm, N0: lm.N!, N1: 0, N2: 0 }, rotIn(pass, lm, fn, M), M, [out, env.dummy, env.dummy2], false, true)
    }
    const ins = [fn, lm.sign!, lm.scales!]
    // the three GEMV kernels take [N, K, nb, gridX, lo, hi, M]; `rows` vocab rows per workgroup
    const gemv = (name: string, m: number, rows = 1): void => {
      const nwg = Math.ceil(lm.N! / rows)
      const gx = Math.min(nwg, 65535)
      runWG(pass, name, [['u', lm.N!], ['u', lm.K!], ['u', lm.nb!], ['u', gx], ['f', lm.lo!], ['f', lm.hi!], ['u', m], ['u', 0]], ins, [out], gx, Math.ceil(nwg / gx))
    }
    if (useSG && M === 1) gemv('matmul_b1_sg', 0, ROWS_MR)
    else if (M === 1) gemv('matmul_b1_wg', 0) // no-subgroup decode: workgroup-reduction GEMV
    else if (useSG && M === rt.SMALLM) gemv('matmul_b1_sm', M) // small batch: the weights read once for all M rows
    else run(pass, 'matmul_b1', [['u', M], ['u', lm.N!], ['u', lm.K!], ['u', lm.nb!], ['u', 128], ['f', lm.lo!], ['f', lm.hi!], ['u', 0]], ins, out, M * lm.N!)
  }
  return { rms, fusedMM, residMM, appendKV, attIns, lmHead, rotate, rotIn, rmsIn, denseMM, regroup, popW, popRow, popMM, snrPair, quantize, floatOf, attn1 }
}
export type Ops = ReturnType<typeof createOps>

/** What a layer runner is built from. */
export interface LayerEnv {
  device: GPUDevice
  A: ManifestArch
  W: Record<string, GpuWeight>
  rt: Runtime
  ops: Ops
  kv: KvCache
  useSG: boolean
  kv8: boolean
  roll: boolean
  actF16: boolean
  /** attention kernel for this KV mode + device path */
  ATT: string
  /** fused-path K write into the cache (f32/f16; q8 branches) */
  ROPE_K: string
  ROWS_MR: number
  /** dims actually rotated: head_dim for dense qwen3, the partial rotary_dim for the hybrid */
  ROPE_D: number
  rollOnes: GPUBuffer | null
  rollZeros: GPUBuffer | null
  /** Integer decode (matmul_pop); null = float decode. */
  pop: PopCfg | null
  /** unused-output sinks (two: writable bindings may not alias) */
  dummy: GPUBuffer
  dummy2: GPUBuffer
}
/** One decoder layer: encodes its dispatches into `pass`, returns the new hidden state [S, hidden]. */
export type LayerFn = (pass: GPUComputePassEncoder, li: number, h: GPUBuffer, S: number, posBase: number, cos: GPUBuffer, sin: GPUBuffer) => GPUBuffer
