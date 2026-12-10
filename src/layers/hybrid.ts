// Layer runner for the Qwen3.5 hybrid backbone (Bonsai 27B): gated-DeltaNet linear-attention
// layers carrying O(1) recurrent + conv state, interleaved with gated full-attention layers
// that keep a KV cache; both followed by the SwiGLU MLP.
import type { LayerEnv, LayerFn } from '../ops'
import type { GpuWeight } from '../loader'
import type { ManifestArch } from '../types'

// The hybrid recurrence scan is sub-chunked so its running state flushes through the f32 state
// buffers every <=RECUR_FLUSH tokens regardless of the prefill segment size. History: 0.17
// attributed the 27B's ">50-token gibberish" to scan precision and shrank the WHOLE hybrid
// segment to 16 tokens; the real-27B segment sweep (2026-07-21) showed the actual culprit was
// transient-scratch VRAM (see HYBRID_SCRATCH_BUDGET) - but the flush cadence is kept: it is
// proven equivalent (verify-hybrid gates sub-chunked == 16-token cadence, logits cos 1.000000)
// and it removes any long-segment scan-precision concern on devices where the memory budget
// allows large segments.
export const RECUR_FLUSH = 16

/** Gated-DeltaNet (linear-attention) dims; all 0 when the model is dense qwen3. */
export function hybridDims(A: ManifestArch) {
  const NK = A.hybrid?.linear_key_heads ?? 0, // key/query heads
    NV = A.hybrid?.linear_value_heads ?? 0, //  value heads (>= NK; q/k repeat-interleaved)
    DKV = A.hybrid?.linear_head_dim ?? 0, //    shared key/value head dim
    CONVK = A.hybrid?.conv_kernel ?? 0,
    KEYDIM = NK * DKV,
    VALDIM = NV * DKV,
    CONVDIM = KEYDIM * 2 + VALDIM // conv operates on the q|k|v stream
  return { NK, NV, DKV, CONVK, KEYDIM, VALDIM, CONVDIM }
}

/** Transient scratch bytes one prefill token holds live (see HYBRID_SCRATCH_BUDGET in the engine). */
export function hybridScratchPerTok(A: ManifestArch, planes1 = false): number {
  const { NV, KEYDIM, VALDIM, CONVDIM } = hybridDims(A)
  const KV = A.kv_heads,
    Dh = A.head_dim,
    Hd = A.hidden,
    H = A.heads,
    F = A.intermediate
    if (!A.hybrid) return 0
    // A Hadamard-basis model (Ternary-Bonsai-2) also holds the rotated copy of every projection
    // input, and the first-pass buffer of a two-pass rotation: 2 buffers per rotated input.
    const rot = A.hadamard ? 2 : 0
    const shared = 3 * Hd + 3 * F + rot * (2 * Hd + F) // n1/n2 norms, gate/up/swiglu MLP, resid out (+ rotated n1, n2, swiglu)
    const linear = 2 * CONVDIM + 2 * KEYDIM + 4 * VALDIM + 4 * NV + Hd + (rot + 1) * VALDIM // mixed/convd, q/k, v/core/z/normed, a/b/gbeta, h2 (+ regrouped, rotated out_proj input)
    const full = 8 * H * Dh + 4 * KV * Dh + Hd + rot * H * Dh // qg+query/gate/qn/qr+att/gated, kk/kn/kr/vv, h2 (+ rotated o_proj input)
    // With the prefill scratch ARENA, live scratch is ~2 layers' worth (the layer being encoded +
    // the not-yet-released previous hidden/pinned buffers), not sum-over-layers; 3x the largest
    // layer leaves margin for the protected buffers (embed batch, layer0, fn) and the KV appends.
    // Integer arithmetic on a 1-bit hybrid also holds each projection input as bit planes: 11
    // vec4 words per 128 values (176 bytes, 0.35 of the f32 copy) for the two normed hiddens,
    // the SwiGLU output and the out_proj / o_proj input.
    const planes = planes1 ? 0.35 * (2 * Hd + F + Math.max(VALDIM, H * Dh)) : 0
    return Math.ceil(3 * (shared + Math.max(linear, full) + planes) * 4)
}

export function createHybridLayer(env: LayerEnv) {
  const { device, A, W, rt, kv8, actF16, ROPE_D, dummy, dummy2 } = env
  const { Kc, Vc, Ksc, Vsc } = env.kv
  const { actBuf, actBuf16, setup, run, runN, grid2d } = rt
  const { rms, fusedMM, residMM, appendKV, rotIn, rmsIn, rotate, denseMM, attn1, popRow, popMM, quantize, floatOf } = env.ops
  // Integer arithmetic on the 1-bit hybrid (Bonsai 27B): as on the dense 1-bit models, every
  // 1-bit projection reads its input as int8 bit planes (quant_planes) and runs matmul_pop.
  // The decay / beta projections of the linear layers stay on the float kernels: two small
  // matrices whose outputs set how much of the recurrent state is kept at every step.
  const pop1 = env.pop !== null && env.pop.wbits === 1
  const hy = A.hybrid!
  const KV = A.kv_heads,
    Dh = A.head_dim,
    Hd = A.hidden,
    H = A.heads,
    F = A.intermediate
  const { NK, NV, DKV, CONVK, KEYDIM, VALDIM, CONVDIM } = hybridDims(A)
  const S_ = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST,
    CS = GPUBufferUsage.COPY_SRC
  // Complement of kvLayers: the gated-DeltaNet layers that carry O(1) recurrent+conv state (hyRS/hyCS
  // below) instead of KV. rsSz/csSz are the per-linear-layer state sizes - also the snapshot's
  // linear-state block sizes. Both empty/0 for dense qwen3.
  const linearLayers: number[] = []
  for (let li = 0; li < A.layers; li++) if (hy.layer_types[li] === 'linear') linearLayers.push(li)
  const rsSz = NV * DKV * DKV * 4
  const csSz = (CONVK - 1) * CONVDIM * 4
  // qwen3_5 hybrid decode state: per-linear-layer recurrent state RS[nv*dk*dv] and conv left-context
  // CS[(convK-1)*conv_dim], PING-PONGED (WebGPU forbids state_in aliasing state_out). The parity flips
  // per stack() call so segmented prefill and token decode both continue the recurrence; a fresh
  // segment (posBase 0 -> loadState 0) re-inits from the zero-filled buffer. Linear layers only.
  const hyRS: GPUBuffer[][] = [], // [li] -> [half0, half1] ping-pong recurrent state (linear layers)
    hyCS: GPUBuffer[][] = [] //     [li] -> [half0, half1] ping-pong conv left-context
  for (const li of linearLayers) {
      // CS (COPY_SRC) so saveCache can snapshot the state; CD so restoreCache can write it back.
      hyRS[li] = [device.createBuffer({ size: rsSz, usage: S_ | CS | CD }), device.createBuffer({ size: rsSz, usage: S_ | CS | CD })]
      hyCS[li] = [device.createBuffer({ size: csSz, usage: S_ | CS | CD }), device.createBuffer({ size: csSz, usage: S_ | CS | CD })]
  }
  /** The recurrent state lives in a small set of buffers per linear layer (two to start with):
   *  RS/CS[li][i]. A stack() call reads set `par` and writes set `wr` (when `wr` is -1: set 1 if
   *  it read set 0, else set 0), then `par` becomes the set it wrote and `prev` the set it read.
   *  A call of up to RECUR_FLUSH tokens (every decode step) leaves the set it read intact, so the
   *  last decode step can be undone by going back to `prev`,
   *  and the decode loop keeps the state of an earlier point alive by steering `wr` around it. */
  const st = { RS: hyRS, CS: hyCS, par: 0, wr: -1, prev: 0 }
  /** Make sure there are `n` state sets (decode checkpoints; see the greedy loop in the engine). */
  const ensureSets = (n: number): void => {
    for (const li of linearLayers) {
      while (hyRS[li].length < n) {
        hyRS[li].push(device.createBuffer({ size: rsSz, usage: S_ | CS | CD }))
        hyCS[li].push(device.createBuffer({ size: csSz, usage: S_ | CS | CD }))
      }
    }
  }
  /** The set the next stack() call writes. */
  const writeSet = (): number => (st.wr >= 0 ? st.wr : st.par === 0 ? 1 : 0)

  // qwen3_5 hybrid layer: a gated-DeltaNet (linear) or gated-attention (full) token mixer, then the
  // SwiGLU MLP. This is the forward()/prefill path - the recurrent scan and causal conv run over the
  // whole S-token segment from zero state (persistent decode state is a later addition). The 1-bit
  // projections reuse the existing GEMV; the plain norms carry their (1+weight) scale baked at load.
  function hybridLayer(pass: GPUComputePassEncoder, li: number, h: GPUBuffer, S: number, posBase: number, cos: GPUBuffer, sin: GPUBuffer): GPUBuffer {
        const w = (r: string): GpuWeight => W[`layers.${li}.${r}`]
    const ls = posBase > 0 ? 1 : 0 // continue the recurrence unless this is a fresh segment
    const par = st.par // the state set this call reads
    const wrS = writeSet() // and the one it writes; stack() advances them once per call
    // f16-activation decode (activation:'f16'): the RMSNorm outputs feeding the 1-bit projection GEMVs
    // go f16 (the matmuls read f16, accumulate + output f32); the conv1d, DeltaNet recurrence and
    // attention stay f32, and the residual stream stays f32. Pays on packed-f16 GPUs (NVIDIA/AMD).
    const af = actF16 && S === 1 && !rt.FORCE_SLOW
    const linear = hy.layer_types[li] === 'linear'
    // Ternary models carry the projections of one input fused (see the weight loader): in_qkv|z,
    // q|k|v and gate|up are one weight and one dispatch each; 1-bit hybrids keep them apart.
    const fusedW = W[`layers.${li}.mlp.gateup`] !== undefined
    const P1 = pop1 && popRow(S)
    /** A 1-bit projection of quantized input `xq` through the integer kernel: plain (`resid`
     *  null) or added to `resid`. With rt.SNR the projection alone is also run on the float
     *  kernel from the unquantized input, and both results recorded. */
    const pmm = (role: string, xq: GPUBuffer, out: GPUBuffer, resid: GPUBuffer | null = null): void => {
      const wt = w(role)
      popMM(pass, wt, xq, resid ? 1 : 0, [wt.N!, 0, 0], resid, [out, dummy, dummy2], false, S)
      if (rt.SNR) {
        const a = actBuf(wt.N!),
          b = actBuf(wt.N!)
        popMM(pass, wt, xq, 0, [wt.N!, 0, 0], null, [a, dummy, dummy2])
        fusedMM(pass, wt, floatOf.get(xq)!, 1, [b, dummy, dummy2])
        rt.SNR.push([`${role} ${wt.K}->${wt.N}`, a, b, wt.N!])
      }
    }
    const wIn = w(fusedW ? (linear ? 'linear.inz' : 'attn.qkv') : linear ? 'linear.in_qkv' : 'attn.q_proj')
    // The normed hidden, and the form the layer's input projections read: the same buffer for
    // plain-basis weights (the 1-bit 27B); for Hadamard-basis weights (Ternary-Bonsai-2) the
    // rotated copy, produced by the same dispatch as the norm. The rotation depends only on the
    // input width, so every projection of the normed hidden shares it. The plain vector is kept
    // only where something reads it (the linear layers' decay / beta projections).
    let n1: GPUBuffer, n1r: GPUBuffer
    if (P1) {
      // linear layers keep the float normed hidden for the decay / beta projections
      if (linear) {
        n1 = actBuf(S * Hd)
        rms(pass, h, `layers.${li}.input_layernorm`, S, Hd, n1)
        n1r = quantize(pass, n1, Hd, undefined, S)
      } else {
        n1 = dummy
        n1r = quantize(pass, h, Hd, `layers.${li}.input_layernorm`, S)
      }
    } else if (wIn.rot) {
      n1 = linear ? actBuf(S * Hd) : dummy
      n1r = rmsIn(pass, wIn, h, `layers.${li}.input_layernorm`, S, Hd, linear ? n1 : undefined)
    } else {
      n1 = af ? actBuf16(S * Hd) : actBuf(S * Hd)
      rms(pass, h, `layers.${li}.input_layernorm`, S, Hd, n1, af)
      n1r = n1
    }
    let h2: GPUBuffer
    if (linear) {
      const mixed = actBuf(S * CONVDIM)
      const z = actBuf(S * VALDIM)
      if (P1) {
        pmm('linear.in_qkv', n1r, mixed)
        pmm('linear.z', n1r, z)
      } else if (fusedW) fusedMM(pass, wIn, n1r, S, [mixed, z, dummy], af) // hidden -> q|k|v and the output gate z
      else {
        fusedMM(pass, wIn, n1r, S, [mixed, dummy, dummy2], af) // hidden -> q|k|v
        fusedMM(pass, w('linear.z'), n1r, S, [z, dummy, dummy2], af)
      }
      const convd = actBuf(S * CONVDIM)
      const cvSt = (CONVK - 1) * CONVDIM
      setup(pass, 'conv1d_causal', [['u', S], ['u', CONVDIM], ['u', CONVK], ['u', ls]], [mixed, w('linear.conv1d').buf!, hyCS[li][par]], [convd, hyCS[li][wrS]])
      {
        const [gx, gy] = grid2d(Math.ceil((S * CONVDIM + cvSt) / 64))
        pass.dispatchWorkgroups(gx, gy, 1)
      }
      // The decode step (one token) has its own forms of the gate and recurrence kernels; the
      // general ones below serve prefill and the FORCE_SLOW differential check.
      const one = S === 1 && !rt.FORCE_SLOW
      const recur1 = one && DKV % 32 === 0 && DKV <= 128 // deltanet_recur1's geometry: 32 columns x 4 threads per workgroup
      const gb = actBuf(2 * S * NV) // [g (S*NV) ; beta (S*NV)]
      // decay / beta inputs: 1-bit projections on the 27B, dense f32 on Ternary-Bonsai-2 (stored
      // F32 or BF16, never rotated: they read the plain normed hidden)
      const abF = af && !P1 // under integer arithmetic n1 is f32
      if (one && w('linear.a').buf && w('linear.b').buf) {
        runN(pass, 'deltanet_ab_gbeta', [['u', NV], ['u', Hd], ['u', 0], ['u', 0]], [n1, w('linear.a').buf!, w('linear.b').buf!, w('linear.A_log').buf!, w('linear.dt_bias').buf!], gb, NV)
      } else {
        const a = actBuf(S * NV),
          b = actBuf(S * NV)
        for (const [role, o] of [['linear.a', a], ['linear.b', b]] as const) {
          if (w(role).buf) denseMM(pass, w(role), n1, S, o)
          else fusedMM(pass, w(role), n1, S, [o, dummy, dummy2], abF)
        }
        run(pass, 'deltanet_gbeta', [['u', S], ['u', NV], ['u', 0], ['u', 0]], [a, b, w('linear.A_log').buf!, w('linear.dt_bias').buf!], gb, S * NV)
      }
      const core = actBuf(S * VALDIM)
      if (recur1) {
        // reads q | k | v in place from the conv output
        setup(pass, 'deltanet_recur1', [['u', NV], ['u', DKV], ['u', DKV], ['u', NK], ['u', ls], ['u', 0], ['u', 0], ['u', 0]], [convd, gb, hyRS[li][par]], [core, hyRS[li][wrS]])
        pass.dispatchWorkgroups(NV * (DKV / 32))
      } else {
        // The scan: deltanet_scan over keys and queries normalized up front (deltanet_qk_norm),
        // both reading the conv output in place. deltanet_recur, the kernel they replace, takes
        // sliced q / k / v and stays as the reference (globalThis.__GDN_RECUR) and for head
        // dims outside the scan kernel's geometry.
        const scan = DKV % 32 === 0 && DKV <= 128 && (globalThis as { __GDN_RECUR?: boolean }).__GDN_RECUR !== true
        let kqn: GPUBuffer | null = null
        let q: GPUBuffer | null = null,
          k: GPUBuffer | null = null,
          v: GPUBuffer | null = null
        if (scan) {
          kqn = actBuf(S * NK * (2 * DKV + 4))
          setup(pass, 'deltanet_qk_norm', [['u', S], ['u', NK], ['u', DKV], ['u', CONVDIM]], [convd], [kqn])
          const [gx, gy] = grid2d(S * NK)
          pass.dispatchWorkgroups(gx, gy, 1)
        } else {
          q = actBuf(S * KEYDIM)
          k = actBuf(S * KEYDIM)
          v = actBuf(S * VALDIM)
          run(pass, 'slice_cols', [['u', S], ['u', KEYDIM], ['u', CONVDIM], ['u', 0]], [convd], q, S * KEYDIM)
          run(pass, 'slice_cols', [['u', S], ['u', KEYDIM], ['u', CONVDIM], ['u', KEYDIM]], [convd], k, S * KEYDIM)
          run(pass, 'slice_cols', [['u', S], ['u', VALDIM], ['u', CONVDIM], ['u', 2 * KEYDIM]], [convd], v, S * VALDIM)
        }
        // The scan is sub-chunked so the running state flushes through the f32 state buffers every
        // <=RECUR_FLUSH tokens (the precision cadence the 27B needs - see RECUR_FLUSH). Chunks chain
        // through the two ping-pong halves; the chunk count is forced ODD (an 8-token first chunk
        // when needed) so the final state always lands in the write set, which the rest of the engine
        // (stack's hyPar flip, snapshots) assumes. S <= RECUR_FLUSH (decode, short prefills) stays
        // the identical single dispatch it always was.
        {
          const sizes: number[] = []
          if (Math.ceil(S / RECUR_FLUSH) % 2 === 0) sizes.push(RECUR_FLUSH / 2, RECUR_FLUSH / 2) // odd count: split the first 16 into 8+8
          for (let r = S - sizes.reduce((a, b) => a + b, 0); r > 0; r -= RECUR_FLUSH) sizes.push(Math.min(r, RECUR_FLUSH))
          let off = 0
          for (let c = 0; c < sizes.length; c++) {
            const cin = hyRS[li][c & 1 ? wrS : par] //   c=0 reads the read set, then alternate
            const cout = hyRS[li][c & 1 ? par : wrS] //  c=0 writes the write set; an odd count ends there
            if (kqn) {
              setup(pass, 'deltanet_scan', [['u', sizes[c]], ['u', NV], ['u', DKV], ['u', DKV], ['u', NK], ['u', S * NV], ['u', c === 0 ? ls : 1], ['u', off], ['u', CONVDIM], ['u', 2 * KEYDIM], ['u', 0], ['u', 0]], [kqn, convd, gb, cin], [core, cout])
              pass.dispatchWorkgroups(NV * (DKV / 32))
            } else {
              setup(pass, 'deltanet_recur', [['u', sizes[c]], ['u', NV], ['u', DKV], ['u', DKV], ['u', NK], ['u', S * NV], ['u', c === 0 ? ls : 1], ['u', off]], [q!, k!, v!, gb, gb, cin], [core, cout])
              pass.dispatchWorkgroups(NV)
            }
            off += sizes[c]
          }
        }
      }
      const normed = actBuf(S * VALDIM)
      runN(pass, 'deltanet_norm_gate', [['u', S * NV], ['u', DKV], ['f', A.rms_eps], ['u', 0]], [core, z, w('linear.norm').buf!], normed, S * NV)
      // out_proj reads the value heads grouped when the file says so (its folded columns could
      // not be reordered at conversion); then the rotation, like every other projection input
      const wo = w('linear.out_proj')
      const grouped = wo.rot && A.hadamard?.gdn_v_grouped && NV !== NK
      h2 = actBuf(S * Hd)
      if (P1) pmm('linear.out_proj', quantize(pass, normed, VALDIM, undefined, S), h2, h)
      else residMM(pass, wo, wo.rot ? rotate(pass, normed, S, VALDIM, grouped ? { regroup: [DKV, NK, NV / NK] } : {}) : normed, h, S, h2)
    } else {
      const qg = actBuf(S * H * Dh * 2)
      const kk = actBuf(S * KV * Dh)
      const vv = actBuf(S * KV * Dh)
      if (P1) {
        pmm('attn.q_proj', n1r, qg)
        pmm('attn.k_proj', n1r, kk)
        pmm('attn.v_proj', n1r, vv)
      } else if (fusedW) fusedMM(pass, wIn, n1r, S, [qg, kk, vv], af) // q (doubled: query | gate), k, v
      else {
        fusedMM(pass, wIn, n1r, S, [qg, dummy, dummy2], af)
        fusedMM(pass, w('attn.k_proj'), n1r, S, [kk, dummy, dummy2], af)
        fusedMM(pass, w('attn.v_proj'), n1r, S, [vv, dummy, dummy2], af)
      }
      // q and k: per-head RMSNorm + partial RoPE in one dispatch each; the query half of the
      // doubled q projection is read in place
      const qr = actBuf(S * H * Dh),
        kr = actBuf(S * KV * Dh)
      const prep = (x: GPUBuffer, norm: string, heads: number, stride: number, out: GPUBuffer): void => {
        setup(pass, 'norm_rope', [['u', S], ['u', heads], ['u', Dh], ['u', ROPE_D], ['u', stride], ['f', A.rms_eps], ['u', 0], ['u', 0]], [x, W[norm].buf!, cos, sin], [out])
        const [gx, gy] = grid2d(S * heads)
        pass.dispatchWorkgroups(gx, gy, 1)
      }
      prep(qg, `layers.${li}.attn.q_norm`, H, 2 * Dh, qr)
      prep(kk, `layers.${li}.attn.k_norm`, KV, Dh, kr)
      appendKV(pass, kr, 0, li, S * KV, posBase * KV) // roped K + V into the KV cache (f32 or q8)
      appendKV(pass, vv, 1, li, S * KV, posBase * KV)
      const att = actBuf(S * H * Dh)
      const aP: Array<['u' | 'f', number]> = [['u', S], ['u', H], ['u', KV], ['u', Dh], ['f', 1 / Math.sqrt(Dh)], ['u', posBase], ['u', 0], ['u', 0]]
      const hook = globalThis as { __ATTN1?: boolean; __ATT_ROWS?: boolean }
      if (!rt.FORCE_SLOW && hook.__ATTN1 !== false && (S === 1 || hook.__ATT_ROWS !== false)) {
        // the staged kernels (attn1_*): every cached position its own thread, so a decode step's
        // time does not grow with the context, and the S rows of a prefill segment in the same
        // dispatches, each computed as the decode step computes it. The online kernel below
        // walks the positions in series, one workgroup reduction per position: at 4,000 tokens
        // it was most of the prefill (globalThis.__ATT_ROWS = false keeps it for S > 1).
        attn1(pass, qr, li, posBase + 1, att, S)
      } else if (kv8) runN(pass, 'attention_online_cache_kv8', aP, [qr, Kc[li], Ksc[li], Vc[li], Vsc[li]], att, S * H)
      else runN(pass, 'attention_online_cache', aP, [qr, Kc[li], Vc[li]], att, S * H)
      // output gate: att * sigmoid(gate), the gate being the second half of the doubled q
      // projection. A Hadamard-basis o_proj takes it inside its input rotation.
      const wo = w('attn.o_proj')
      let oin: GPUBuffer
      if (wo.rot) oin = rotate(pass, att, S, H * Dh, { gate: [qg, Dh] })
      else {
        const gate = actBuf(S * H * Dh)
        run(pass, 'split_head', [['u', S], ['u', H], ['u', Dh], ['u', Dh]], [qg], gate, S * H * Dh)
        oin = actBuf(S * H * Dh)
        run(pass, 'gate_sigmoid', [['u', S * H * Dh], ['u', 0], ['u', 0], ['u', 0]], [att, gate], oin, S * H * Dh)
      }
      h2 = actBuf(S * Hd)
      if (P1) pmm('attn.o_proj', quantize(pass, oin, H * Dh, undefined, S), h2, h)
      else residMM(pass, wo, oin, h, S, h2)
    }
    const wg = w(fusedW ? 'mlp.gateup' : 'mlp.gate_proj')
    let n2r: GPUBuffer
    if (P1) n2r = quantize(pass, h2, Hd, `layers.${li}.post_attention_layernorm`, S)
    else if (wg.rot) n2r = rmsIn(pass, wg, h2, `layers.${li}.post_attention_layernorm`, S, Hd)
    else {
      n2r = af ? actBuf16(S * Hd) : actBuf(S * Hd)
      rms(pass, h2, `layers.${li}.post_attention_layernorm`, S, Hd, n2r, af)
    }
    const sw = actBuf(S * F)
    if (P1) {
      const g = actBuf(S * F),
        u = actBuf(S * F)
      pmm('mlp.gate_proj', n2r, g)
      pmm('mlp.up_proj', n2r, u)
      run(pass, 'swiglu', [['u', S * F], ['u', 0], ['u', 0], ['u', 0]], [g, u], sw, S * F)
    } else if (fusedW && env.ops.popW(wg, S)) {
      env.ops.popMM(pass, wg, n2r, 2, [F, 0, 0], null, [sw, dummy, dummy2], false, S) // integer arithmetic: gate, up and SwiGLU
      if (rt.SNR) {
        const ref = actBuf(F)
        const gx = Math.min(F, 65535)
        rt.runWG(pass, env.useSG ? 'matmul_t2_swiglu_sg' : 'matmul_t2_swiglu_wg', [['u', wg.K!], ['u', wg.nb!], ['u', F], ['u', gx], ['u', 0], ['u', 0]], [env.ops.floatOf.get(n2r)!, wg.sign!, wg.scales!], [ref], gx, Math.ceil(F / gx))
        rt.SNR.push([`swiglu ${wg.K}->${F}`, sw, ref, F])
      }
    } else if (fusedW && S === 1 && !rt.FORCE_SLOW) {
      // decode: gate, up and SwiGLU in one dispatch (one workgroup per intermediate index)
      const gx = Math.min(F, 65535)
      rt.runWG(pass, env.useSG ? 'matmul_t2_swiglu_sg' : 'matmul_t2_swiglu_wg', [['u', wg.K!], ['u', wg.nb!], ['u', F], ['u', gx], ['u', 0], ['u', 0]], [n2r, wg.sign!, wg.scales!], [sw], gx, Math.ceil(F / gx))
    } else {
      const g = actBuf(S * F),
        u = actBuf(S * F)
      if (fusedW) fusedMM(pass, wg, n2r, S, [g, u, dummy], af)
      else {
        fusedMM(pass, wg, n2r, S, [g, dummy, dummy2], af)
        fusedMM(pass, w('mlp.up_proj'), n2r, S, [u, dummy, dummy2], af)
      }
      run(pass, 'swiglu', [['u', S * F], ['u', 0], ['u', 0], ['u', 0]], [g, u], sw, S * F)
    }
    const hn = actBuf(S * Hd)
    if (P1) pmm('mlp.down_proj', quantize(pass, sw, F, undefined, S), hn, h2)
    else residMM(pass, w('mlp.down_proj'), rotIn(pass, w('mlp.down_proj'), sw, S), h2, S, hn)
    return hn
  }
  const layer: LayerFn = hybridLayer
  return { layer, st, linearLayers, rsSz, csSz, ensureSets, writeSet }
}
