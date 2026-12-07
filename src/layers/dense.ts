// Layer runner for the dense Qwen3 backbone (Bonsai 1.7B / 4B / 8B): pre-norm attention with
// RoPE and a KV cache, then the SwiGLU MLP. Two paths through the same math: the fused decode
// path (one token, subgroup kernels) and the prefill / no-subgroup path (separate kernels).
import type { Field } from '../runtime'
import type { LayerEnv, LayerFn } from '../ops'

export function createDenseLayer(env: LayerEnv): LayerFn {
  const { A, W, rt, useSG, kv8, roll, actF16, ATT, ROPE_K, ROWS_MR, rollOnes, rollZeros, dummy } = env
  const { Kc, Ksc } = env.kv
  const { actBuf, actBuf16, setup, run, runN, runWG, isFull, cap } = rt
  const { rms, fusedMM, residMM, appendKV, attIns, popRow, popMM, quantize, floatOf, attn1 } = env.ops
  // A decode step's attention: every cached position its own thread (attn1 in ops.ts). The
  // ATT kernels walk the positions in series, right for prefill rows but on one decode row
  // their time grows with the context: at 430 positions, 30 ms of a 48 ms float step on the
  // 1.7B (M1). globalThis.__ATTN1 = false keeps the serial kernel (the A/B baseline).
  const ATTN1 = (): boolean => (globalThis as { __ATTN1?: boolean }).__ATTN1 !== false
  // Integer prefill rows through the decode step's attention kernels (see attn1 in ops.ts);
  // globalThis.__ATT_ROWS = false keeps the serial prefill kernel (the A/B baseline).
  const ATTROWS = (): boolean => (globalThis as { __ATT_ROWS?: boolean }).__ATT_ROWS !== false
  const KV = A.kv_heads,
    Dh = A.head_dim,
    Hd = A.hidden,
    H = A.heads,
    F = A.intermediate
  // Integer arithmetic (activation: 'int8'): every projection reads its input as int8 bit
  // planes (quant_planes: fused with the two RMSNorms, a dispatch of its own after the
  // attention and the SwiGLU) and runs matmul_pop, or matmul_pop_rows for the S > 1 rows of a
  // prefill segment. Everything between the projections - q/k norms, RoPE, the caches,
  // attention - is the float path's for that row count, with or without subgroups.
  function popLayer(pass: GPUComputePassEncoder, li: number, h: GPUBuffer, S: number, posBase: number, cos: GPUBuffer, sin: GPUBuffer): GPUBuffer {
    const Ltot = posBase + S
    // rt.SNR (the quality check): the projection alone on both sides, integer vs float kernel
    const pair = (name: string, w: (typeof W)[string], xq: GPUBuffer, n: [number, number, number]): void => {
      if (!rt.SNR) return
      const outs = (): GPUBuffer[] => n.map((m, i) => (m ? actBuf(m) : i === 2 ? env.dummy2 : dummy))
      const a = outs(),
        b = outs()
      popMM(pass, w, xq, 0, n, null, a)
      fusedMM(pass, { ...w, N0: n[0], N1: n[1], N2: n[2] }, floatOf.get(xq)!, 1, b)
      n.forEach((m, i) => m && rt.SNR!.push([`${name} ${w.K}->${m}`, a[i], b[i], m]))
    }
    const qkv = W[`layers.${li}.attn.qkv`]
    const n1q = quantize(pass, h, Hd, `layers.${li}.input_layernorm`, S)
    const q = actBuf(S * H * Dh),
      k = actBuf(S * KV * Dh),
      v = actBuf(S * KV * Dh)
    popMM(pass, qkv, n1q, 0, [qkv.N0!, qkv.N1!, qkv.N2!], null, [q, k, v], false, S)
    pair('split', qkv, n1q, [qkv.N0!, qkv.N1!, qkv.N2!])
    appendKV(pass, v, 1, li, S * KV, posBase * KV)
    const qr = actBuf(S * H * Dh)
    const kcos = roll ? rollOnes! : cos,
      ksin = roll ? rollZeros! : sin
    if (S > 1) {
      // prefill rows: the float prefill path's norms and RoPE
      const qn = actBuf(S * H * Dh),
        kn = actBuf(S * KV * Dh),
        kr = actBuf(S * KV * Dh)
      rms(pass, q, `layers.${li}.attn.q_norm`, S * H, Dh, qn)
      rms(pass, k, `layers.${li}.attn.k_norm`, S * KV, Dh, kn)
      run(pass, 'rope', [['u', S], ['u', H], ['u', Dh], ['u', 0]], [qn, cos, sin], qr, S * H * Dh)
      if (!roll) run(pass, 'rope', [['u', S], ['u', KV], ['u', Dh], ['u', 0]], [kn, cos, sin], kr, S * KV * Dh)
      appendKV(pass, roll ? kn : kr, 0, li, S * KV, posBase * KV)
    } else if (useSG) {
      runN(pass, 'rmsnorm_rope_sg', [['u', H], ['u', Dh], ['f', A.rms_eps], ['u', 0], ['u', Dh], ['u', 0]], [q, W[`layers.${li}.attn.q_norm`].buf!, cos, sin], qr, H)
      if (kv8) {
        setup(pass, 'rmsnorm_rope_sg_kv8', [['u', KV], ['u', Dh], ['f', A.rms_eps], ['u', posBase * KV], ['u', 0], ['u', 0]], [k, W[`layers.${li}.attn.k_norm`].buf!, kcos, ksin], [Kc[li], Ksc[li]])
        pass.dispatchWorkgroups(isFull('rmsnorm_rope_sg_kv8') ? KV : 1)
      } else {
        runN(pass, ROPE_K, [['u', KV], ['u', Dh], ['f', A.rms_eps], ['u', posBase * KV * Dh], ['u', Dh], ['u', 0]], [k, W[`layers.${li}.attn.k_norm`].buf!, kcos, ksin], Kc[li], KV)
      }
    } else {
      const qn = actBuf(H * Dh),
        kn = actBuf(KV * Dh),
        kr = actBuf(KV * Dh)
      rms(pass, q, `layers.${li}.attn.q_norm`, H, Dh, qn)
      rms(pass, k, `layers.${li}.attn.k_norm`, KV, Dh, kn)
      run(pass, 'rope', [['u', 1], ['u', H], ['u', Dh], ['u', 0]], [qn, cos, sin], qr, H * Dh)
      if (!roll) run(pass, 'rope', [['u', 1], ['u', KV], ['u', Dh], ['u', 0]], [kn, cos, sin], kr, KV * Dh)
      appendKV(pass, roll ? kn : kr, 0, li, KV, posBase * KV)
    }
    cap(li, 'qr', qr)
    const att = actBuf(S * H * Dh)
    if (ATTN1() && (S === 1 || ATTROWS())) attn1(pass, qr, li, posBase + 1, att, S)
    else runN(pass, ATT, [['u', S], ['u', H], ['u', KV], ['u', Dh], ['u', posBase], ['u', Ltot]], attIns(qr, li), att, S * H)
    cap(li, 'att', att)
    const o = W[`layers.${li}.attn.o_proj`],
      h2 = actBuf(S * Hd)
    const attq = quantize(pass, att, H * Dh, undefined, S)
    popMM(pass, o, attq, 1, [o.N!, 0, 0], h, [h2, dummy, env.dummy2], false, S)
    pair('o_proj', o, attq, [o.N!, 0, 0])
    const gu = W[`layers.${li}.mlp.gateup`],
      sw = actBuf(S * F)
    const n2q = quantize(pass, h2, Hd, `layers.${li}.post_attention_layernorm`, S)
    popMM(pass, gu, n2q, 2, [F, 0, 0], null, [sw, dummy, env.dummy2], false, S)
    pair('gateup', gu, n2q, [F, F, 0])
    cap(li, 'sw', sw)
    const d = W[`layers.${li}.mlp.down_proj`],
      hn = actBuf(S * Hd)
    const swq = quantize(pass, sw, F, undefined, S)
    popMM(pass, d, swq, 1, [d.N!, 0, 0], h2, [hn, dummy, env.dummy2], false, S)
    pair('down_proj', d, swq, [d.N!, 0, 0])
    return hn
  }
  function layer(pass: GPUComputePassEncoder, li: number, h: GPUBuffer, S: number, posBase: number, cos: GPUBuffer, sin: GPUBuffer): GPUBuffer {
    const Ltot = posBase + S
    // f16-activation decode (activation:'f16'): active exactly when the fused S===1 subgroup path
    // runs. The normalized activations (n1/n2) and the SwiGLU intermediate (sw) go f16; the
    // residual stream, attention, o_proj and weights stay f32, so nothing downstream changes.
    const af = actF16 && S === 1 && !rt.FORCE_SLOW
    if (env.pop !== null && popRow(S)) return popLayer(pass, li, h, S, posBase, cos, sin)
    const n1 = af ? actBuf16(Hd) : actBuf(S * Hd)
    rms(pass, h, `layers.${li}.input_layernorm`, S, Hd, n1, af)
    const qkv = W[`layers.${li}.attn.qkv`]

    if (useSG && S === 1 && !rt.FORCE_SLOW) {
      // fused decode path: fold copies and elementwise ops into the matmul/norm kernels.
      // Study mode (rt.Q8SIM): each matmul input rounded to int8 per 32 values first, and with
      // rt.SNR the same matmul also run on the unrounded input, both results recorded.
      const sim = (x: GPUBuffer, n: number): GPUBuffer => {
        if (!rt.Q8SIM || af) return x
        const y = actBuf(n)
        run(pass, 'quant32', [['u', n], ['u', 0], ['u', 0], ['u', 0]], [x], y, Math.ceil(n / 32))
        return y
      }
      const pair = (name: string, n: number, xq: GPUBuffer, x: GPUBuffer, mm: (x: GPUBuffer, out: GPUBuffer) => void): void => {
        if (!rt.Q8SIM || !rt.SNR || af) return
        const a = actBuf(n),
          b = actBuf(n)
        mm(xq, a)
        mm(x, b)
        rt.SNR.push([name, a, b, n])
      }
      // a projection alone (no residual), through the split kernel
      const proj = (w: (typeof W)[string]) => (x: GPUBuffer, out: GPUBuffer): void => fusedMM(pass, { ...w, N0: w.N!, N1: 0, N2: 0 }, x, 1, [out, dummy, env.dummy2])
      const n1q = sim(n1, Hd)
      const q = actBuf(H * Dh),
        k = actBuf(KV * Dh),
        v = actBuf(KV * Dh)
      const Ntot = qkv.N0! + qkv.N1! + qkv.N2!,
        gx = Math.min(Ntot, 65535)
      runWG(pass, af ? 'matmul_split_sg_af16' : 'matmul_split_sg', [['u', qkv.K!], ['u', qkv.nb!], ['u', qkv.N0!], ['u', qkv.N1!], ['u', qkv.N2!], ['u', gx]], [n1q, qkv.sign!, qkv.scales!], [q, k, v], gx, Math.ceil(Ntot / gx))
      pair(`split ${qkv.K}->${qkv.N0}`, qkv.N0!, n1q, n1, (x, out) => runWG(pass, 'matmul_split_sg', [['u', qkv.K!], ['u', qkv.nb!], ['u', qkv.N0!], ['u', qkv.N1!], ['u', qkv.N2!], ['u', gx]], [x, qkv.sign!, qkv.scales!], [out, actBuf(KV * Dh), actBuf(KV * Dh)], gx, Math.ceil(Ntot / gx)))
      appendKV(pass, v, 1, li, KV, posBase * KV)
      const qr = actBuf(H * Dh)
      runN(pass, 'rmsnorm_rope_sg', [['u', H], ['u', Dh], ['f', A.rms_eps], ['u', 0], ['u', Dh], ['u', 0]], [q, W[`layers.${li}.attn.q_norm`].buf!, cos, sin], qr, H)
      // Sink mode stores K UNROPED (rotation happens at attention read): bind cos=1/sin=0 so
      // the same write kernels store the plain rmsnorm output.
      const kcos = roll ? rollOnes! : cos,
        ksin = roll ? rollZeros! : sin
      if (kv8) {
        // fused K write, quantizing into the cache (extra scale binding -> its own dispatch)
        setup(pass, 'rmsnorm_rope_sg_kv8', [['u', KV], ['u', Dh], ['f', A.rms_eps], ['u', posBase * KV], ['u', 0], ['u', 0]], [k, W[`layers.${li}.attn.k_norm`].buf!, kcos, ksin], [Kc[li], Ksc[li]])
        pass.dispatchWorkgroups(isFull('rmsnorm_rope_sg_kv8') ? KV : 1)
      } else {
        runN(pass, ROPE_K, [['u', KV], ['u', Dh], ['f', A.rms_eps], ['u', posBase * KV * Dh], ['u', Dh], ['u', 0]], [k, W[`layers.${li}.attn.k_norm`].buf!, kcos, ksin], Kc[li], KV)
      }
      cap(li, 'qr', qr)
      const att = actBuf(H * Dh)
      if (ATTN1()) attn1(pass, qr, li, Ltot, att)
      else runN(pass, ATT, [['u', 1], ['u', H], ['u', KV], ['u', Dh], ['u', posBase], ['u', Ltot]], attIns(qr, li), att, H)
      cap(li, 'att', att)
      const o = W[`layers.${li}.attn.o_proj`],
        h2 = actBuf(Hd)
      const attq = sim(att, H * Dh)
      residMM(pass, o, attq, h, 1, h2) // o_proj: attention output is f32, so this stays f32
      pair(`o_proj ${o.K}->${o.N}`, Hd, attq, att, proj(o))
      const n2 = af ? actBuf16(Hd) : actBuf(Hd)
      rms(pass, h2, `layers.${li}.post_attention_layernorm`, 1, Hd, n2, af)
      const n2q = sim(n2, Hd)
      const gu = W[`layers.${li}.mlp.gateup`],
        sw = af ? actBuf16(F) : actBuf(F),
        nwgF = Math.ceil(F / ROWS_MR),
        gxF = Math.min(nwgF, 65535)
      runWG(pass, af ? 'matmul_swiglu_mr_sg_af16' : 'matmul_swiglu_mr_sg', [['u', gu.K!], ['u', gu.nb!], ['u', F], ['u', gxF], ['u', 0], ['u', 0]], [n2q, gu.sign!, gu.scales!], [sw], gxF, Math.ceil(nwgF / gxF))
      pair(`swiglu ${gu.K}->${F}`, F, n2q, n2, (x, out) => runWG(pass, 'matmul_swiglu_mr_sg', [['u', gu.K!], ['u', gu.nb!], ['u', F], ['u', gxF], ['u', 0], ['u', 0]], [x, gu.sign!, gu.scales!], [out], gxF, Math.ceil(nwgF / gxF)))
      cap(li, 'sw', sw)
      const d = W[`layers.${li}.mlp.down_proj`],
        hn = actBuf(Hd)
      const swq = sim(sw, F)
      residMM(pass, d, swq, h2, 1, hn, af) // down_proj: sw is the f16 SwiGLU intermediate
      pair(`down_proj ${d.K}->${d.N}`, Hd, swq, sw, proj(d))
      return hn
    }

    // prefill / no-subgroup path: separate kernels (kept verbatim; validates correctness end to end)
    const q = actBuf(S * H * Dh),
      k = actBuf(S * KV * Dh),
      v = actBuf(S * KV * Dh)
    fusedMM(pass, qkv, n1, S, [q, k, v])
    const qn = actBuf(S * H * Dh),
      kn = actBuf(S * KV * Dh)
    rms(pass, q, `layers.${li}.attn.q_norm`, S * H, Dh, qn)
    rms(pass, k, `layers.${li}.attn.k_norm`, S * KV, Dh, kn)
    const qr = actBuf(S * H * Dh),
      kr = actBuf(S * KV * Dh)
    run(pass, 'rope', [['u', S], ['u', H], ['u', Dh], ['u', 0]], [qn, cos, sin], qr, S * H * Dh)
    if (!roll) run(pass, 'rope', [['u', S], ['u', KV], ['u', Dh], ['u', 0]], [kn, cos, sin], kr, S * KV * Dh)
    appendKV(pass, roll ? kn : kr, 0, li, S * KV, posBase * KV) // sink mode caches K unroped
    appendKV(pass, v, 1, li, S * KV, posBase * KV)
    cap(li, 'qr', qr)
    const att = actBuf(S * H * Dh)
    const attF: Field[] = [['u', S], ['u', H], ['u', KV], ['u', Dh], ['u', posBase], ['u', Ltot]]
    // one decode row without subgroups takes the same kernels (not the differential check's pass)
    if (S === 1 && !rt.FORCE_SLOW && ATTN1()) attn1(pass, qr, li, Ltot, att)
    else runN(pass, ATT, attF, attIns(qr, li), att, S * H)
    cap(li, 'att', att)
    const o = W[`layers.${li}.attn.o_proj`],
      h2 = actBuf(S * Hd)
    residMM(pass, o, att, h, S, h2)
    const n2 = actBuf(S * Hd)
    rms(pass, h2, `layers.${li}.post_attention_layernorm`, S, Hd, n2)
    const gu = W[`layers.${li}.mlp.gateup`],
      g = actBuf(S * F),
      u = actBuf(S * F)
    fusedMM(pass, gu, n2, S, [g, u, dummy])
    const sw = actBuf(S * F)
    run(pass, 'swiglu', [['u', S * F], ['u', 0], ['u', 0], ['u', 0]], [g, u], sw, S * F)
    cap(li, 'sw', sw)
    const d = W[`layers.${li}.mlp.down_proj`],
      hn = actBuf(S * Hd)
    residMM(pass, d, sw, h2, S, hn)
    return hn
  }
  return layer
}
