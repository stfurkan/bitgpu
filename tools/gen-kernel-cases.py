#!/usr/bin/env python3
"""Generate per-kernel WebGPU test cases from the numpy oracle (tools/qwen35_numpy) for the
Qwen3.5 hybrid kernels. Each case = {shader, params, inputs (binding order), expected, dispatch}
-> <out>/<name>.json, which scripts/verify-kernels.mjs runs against the real shaders/*.wgsl and
compares. Isolates each kernel before the end-to-end gate. Requires numpy.

    python tools/gen-kernel-cases.py [out_dir]     # default <repo>/.kernel-cases
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_numpy as q  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", ".kernel-cases")
os.makedirs(OUT, exist_ok=True)
for old in os.listdir(OUT):  # every run writes the whole set: a case removed here must not linger
    if old.endswith(".json"):
        os.remove(os.path.join(OUT, old))
np.random.seed(0)
WG = 64


def dump(name, shader, params, inputs, expected, out_len, overrides=None, dispatch=None, out_len2=None, outs=None, sg=False, exact=False, quant=None, same_as=None, rows_same=None):
    """inputs: float arrays, or uint32 arrays (packed weights / token ids), bound in order.
    outs: lengths of ALL outputs when there are several to compare; expected is then their
    concatenation. sg: a subgroup kernel (the driver sets SG to the adapter's subgroup size)."""
    if dispatch is None:
        nwg = (out_len + WG - 1) // WG
        gx = min(nwg, 65535)
        dispatch = [gx, (nwg + gx - 1) // gx]
    case = {
        "name": name, "shader": shader, "params": params,
        "inputs": [({"u32": np.asarray(a).ravel().tolist()} if np.asarray(a).dtype == np.uint32 else np.asarray(a, np.float32).ravel().tolist()) for a in inputs],
        "expected": np.asarray(expected, np.float32).ravel().tolist(),
        "outLen": int(out_len), "dispatch": dispatch, "overrides": overrides or {},
    }
    if outs:
        case["outs"] = [int(o) for o in outs]
    if sg:
        case["sg"] = True
    if exact:        # every output value must equal the expected one exactly
        case["exact"] = True
    if same_as:      # the output must equal that case's output bit for bit
        case["sameAs"] = same_as
    if rows_same:    # {"n": N0, "rows": {row: case}}: that row of the first output must equal that case's first N0 values bit for bit
        case["rowsSame"] = rows_same
    if quant:        # the last output is int8 bit planes: {"mb", "width"}; expected = the float values they stand for
        case["quant"] = quant
    if out_len2:
        case["outLen2"] = int(out_len2)
    json.dump(case, open(os.path.join(OUT, f"{name}.json"), "w"))
    print(f"wrote {name}: outLen={out_len} dispatch={dispatch}")


def cfg(dk, dv, nk=1, nv=1):
    return q.Qwen35Cfg(hidden=0, n_layers=0, eps=1e-6, n_heads=0, n_kv_heads=0, head_dim=0,
                       rot_dim=0, rope_theta=1e7, n_k_heads=nk, n_v_heads=nv, k_dim=dk, v_dim=dv, conv_kernel=4)


# conv1d: depthwise causal (K=4) + silu, with left-context state (loadState=0: zero pad == original)
S, C, K = 16, 512, 4
x = np.random.randn(S, C).astype(np.float32)
wc = (np.random.randn(C, 1, K) * 0.5).astype(np.float32)
statein = np.zeros((K - 1) * C, np.float32)
total = S * C + (K - 1) * C
dump("conv1d", "conv1d_causal.wgsl", [["u", S], ["u", C], ["u", K], ["u", 0]],
     [x, wc[:, 0, :], statein], q._conv1d_causal(x, wc, S), S * C,
     dispatch=[(total + 63) // 64, 1], out_len2=(K - 1) * C)

# gated DeltaNet recurrent scan (decode path); HK<H exercises the GQA repeat (value_heads>key_heads).
# GGUF value heads are grouped [rep, n_key] (TILE), so value head h shares key/query head h % HK -
# np.tile, matching the kernel's `hk = h % HK` (see the 52cf908 value-head tile fix), NOT np.repeat.
S2, H2, HK2, DK, DV = 8, 4, 2, 128, 128       # rep = H2/HK2 = 2
qa = np.random.randn(S2, HK2, DK).astype(np.float32)   # q/k have HK heads
ka = np.random.randn(S2, HK2, DK).astype(np.float32)
va = np.random.randn(S2, H2, DV).astype(np.float32)    # v has H (value) heads
ga = (-np.abs(np.random.randn(S2, H2)) * 0.5).astype(np.float32)
ba = (1.0 / (1.0 + np.exp(-np.random.randn(S2, H2)))).astype(np.float32)
rep = H2 // HK2
statein = np.zeros(H2 * DK * DV, np.float32)   # loadState=0: state starts at zero
exp_dn = q._delta_recurrent(np.tile(qa, (1, rep, 1)), np.tile(ka, (1, rep, 1)), va, ga, ba, cfg(DK, DV))
dump("deltanet_recur", "deltanet_recur.wgsl",
     [["u", S2], ["u", H2], ["u", DK], ["u", DV], ["u", HK2], ["u", 0], ["u", 0], ["u", 0]],
     [qa, ka, va, ga, ba, statein], exp_dn, S2 * H2 * DV, overrides={"WGV": DV}, dispatch=[H2, 1],
     out_len2=H2 * DK * DV)

# the scan kernels (prefill): keys/queries normalized up front, then the scan from a non-zero state,
# q | k | v read in place from a [tokens, C] buffer; here a chunk of 5 tokens starting at token 2
Ss, Hs, HKs = 7, 6, 2
Cs = 2 * HKs * DK + Hs * DV
conv = np.random.randn(Ss, Cs).astype(np.float32)
qs_, ks_ = conv[:, :HKs * DK].reshape(Ss, HKs, DK).astype(np.float64), conv[:, HKs * DK:2 * HKs * DK].reshape(Ss, HKs, DK).astype(np.float64)
vs_ = conv[:, 2 * HKs * DK:].reshape(Ss, Hs, DV).astype(np.float64)
kn_ = ks_ / np.sqrt((ks_ * ks_).sum(-1, keepdims=True) + 1e-6)
qn_ = qs_ / np.sqrt((qs_ * qs_).sum(-1, keepdims=True) + 1e-6) / np.sqrt(DK)
kqn_ = np.concatenate([kn_, qn_, (kn_ * qn_).sum(-1, keepdims=True), np.zeros((Ss, HKs, 3))], -1)
dump("deltanet_qk_norm", "deltanet_qk_norm.wgsl", [["u", Ss], ["u", HKs], ["u", DK], ["u", Cs]], [conv], kqn_, Ss * HKs * (2 * DK + 4), dispatch=[Ss * HKs, 1])
gs_ = (-np.abs(np.random.randn(Ss, Hs)) * 0.5).astype(np.float32)
bs_ = (1.0 / (1.0 + np.exp(-np.random.randn(Ss, Hs)))).astype(np.float32)
sts = (np.random.randn(Hs, DK, DV) * 0.3).astype(np.float32)
t0, tn = 2, 5
cores = np.zeros((Ss, Hs, DV))
state = sts.astype(np.float64).copy()
for tt in range(t0, t0 + tn):
    for hh in range(Hs):
        Sm = state[hh] * np.exp(np.float64(gs_[tt, hh]))
        delta = (vs_[tt, hh] - kn_[tt, hh % HKs] @ Sm) * bs_[tt, hh]
        Sm = Sm + np.outer(kn_[tt, hh % HKs], delta)
        cores[tt, hh], state[hh] = qn_[tt, hh % HKs] @ Sm, Sm
dump("deltanet_scan", "deltanet_scan.wgsl",
     [["u", tn], ["u", Hs], ["u", DK], ["u", DV], ["u", HKs], ["u", Ss * Hs], ["u", 1], ["u", t0], ["u", Cs], ["u", 2 * HKs * DK], ["u", 0], ["u", 0]],
     [kqn_, conv, np.concatenate([gs_.ravel(), bs_.ravel()]), sts], np.concatenate([cores.ravel(), state.ravel()]), Ss * Hs * DV,
     dispatch=[Hs * (DV // 32), 1], outs=[Ss * Hs * DV, Hs * DK * DV])

# The scan is built for the model's key head dim (override DK); up to 0.31.0 it read the head dim
# from the uniform (shaders/reference/deltanet_scan_uniform.wgsl). Both must give the same values
# bit for bit: at DK = 128 (every model) on the case above, and at DK = 64 on cases of their own
# (own random stream, so the cases above keep their inputs).
dump("deltanet_scan_uniform", "reference/deltanet_scan_uniform.wgsl",
     [["u", tn], ["u", Hs], ["u", DK], ["u", DV], ["u", HKs], ["u", Ss * Hs], ["u", 1], ["u", t0], ["u", Cs], ["u", 2 * HKs * DK], ["u", 0], ["u", 0]],
     [kqn_, conv, np.concatenate([gs_.ravel(), bs_.ravel()]), sts], np.concatenate([cores.ravel(), state.ravel()]), Ss * Hs * DV,
     dispatch=[Hs * (DV // 32), 1], outs=[Ss * Hs * DV, Hs * DK * DV], same_as="deltanet_scan")
rs = np.random.RandomState(7)
D6, S6, H6, HK6, DV6 = 64, 9, 4, 2, 64
C6 = 2 * HK6 * D6 + H6 * DV6
conv6 = rs.randn(S6, C6).astype(np.float32)
q6 = conv6[:, :HK6 * D6].reshape(S6, HK6, D6).astype(np.float64)
k6 = conv6[:, HK6 * D6:2 * HK6 * D6].reshape(S6, HK6, D6).astype(np.float64)
v6 = conv6[:, 2 * HK6 * D6:].reshape(S6, H6, DV6).astype(np.float64)
kn6 = k6 / np.sqrt((k6 * k6).sum(-1, keepdims=True) + 1e-6)
qn6 = q6 / np.sqrt((q6 * q6).sum(-1, keepdims=True) + 1e-6) / np.sqrt(D6)
kqn6 = np.concatenate([kn6, qn6, (kn6 * qn6).sum(-1, keepdims=True), np.zeros((S6, HK6, 3))], -1)
g6 = (-np.abs(rs.randn(S6, H6)) * 0.5).astype(np.float32)
b6 = (1.0 / (1.0 + np.exp(-rs.randn(S6, H6)))).astype(np.float32)
st6 = (rs.randn(H6, D6, DV6) * 0.3).astype(np.float32)
core6 = np.zeros((S6, H6, DV6))
state6 = st6.astype(np.float64).copy()
for tt in range(S6):
    for hh in range(H6):
        Sm = state6[hh] * np.exp(np.float64(g6[tt, hh]))
        delta = (v6[tt, hh] - kn6[tt, hh % HK6] @ Sm) * b6[tt, hh]
        Sm = Sm + np.outer(kn6[tt, hh % HK6], delta)
        core6[tt, hh], state6[hh] = qn6[tt, hh % HK6] @ Sm, Sm
for nm, sh, ov in (("deltanet_scan_dk64", "deltanet_scan.wgsl", {"DK": D6}), ("deltanet_scan_uniform_dk64", "reference/deltanet_scan_uniform.wgsl", None)):
    dump(nm, sh,
         [["u", S6], ["u", H6], ["u", D6], ["u", DV6], ["u", HK6], ["u", S6 * H6], ["u", 1], ["u", 0], ["u", C6], ["u", 2 * HK6 * D6], ["u", 0], ["u", 0]],
         [kqn6, conv6, np.concatenate([g6.ravel(), b6.ravel()]), st6], np.concatenate([core6.ravel(), state6.ravel()]), S6 * H6 * DV6,
         overrides=ov, dispatch=[H6 * (DV6 // 32), 1], outs=[S6 * H6 * DV6, H6 * D6 * DV6], same_as=None if ov else "deltanet_scan_dk64")

# the same recurrence for ONE token, continuing from a non-zero state, q|k|v read from one buffer
H1, HK1 = 6, 2
q1 = np.random.randn(HK1, DK).astype(np.float32)
k1 = np.random.randn(HK1, DK).astype(np.float32)
v1 = np.random.randn(H1, DV).astype(np.float32)
g1 = (-np.abs(np.random.randn(H1)) * 0.5).astype(np.float32)
b1 = (1.0 / (1.0 + np.exp(-np.random.randn(H1)))).astype(np.float32)
st0 = (np.random.randn(H1, DK, DV) * 0.3).astype(np.float32)
core1 = np.zeros((H1, DV), np.float64)
st1 = np.zeros((H1, DK, DV), np.float64)
for hh in range(H1):
    kk, qq = k1[hh % HK1].astype(np.float64), q1[hh % HK1].astype(np.float64)
    kn = kk / np.sqrt((kk * kk).sum() + 1e-6)
    qn = qq / np.sqrt((qq * qq).sum() + 1e-6) / np.sqrt(DK)
    Sm = st0[hh].astype(np.float64) * np.exp(np.float64(g1[hh]))
    delta = (v1[hh] - kn @ Sm) * b1[hh]
    Sm = Sm + np.outer(kn, delta)
    core1[hh], st1[hh] = qn @ Sm, Sm
for load, tag in ((1, ""), (0, "_fresh")):
    if not load:   # loadState = 0 ignores state_in: same as a zero state
        c0 = np.zeros((H1, DV)); s0 = np.zeros((H1, DK, DV))
        for hh in range(H1):
            kk, qq = k1[hh % HK1].astype(np.float64), q1[hh % HK1].astype(np.float64)
            kn = kk / np.sqrt((kk * kk).sum() + 1e-6); qn = qq / np.sqrt((qq * qq).sum() + 1e-6) / np.sqrt(DK)
            s0[hh] = np.outer(kn, v1[hh] * b1[hh]); c0[hh] = qn @ s0[hh]
        want = np.concatenate([c0.ravel(), s0.ravel()])
    else:
        want = np.concatenate([core1.ravel(), st1.ravel()])
    dump("deltanet_recur1" + tag, "deltanet_recur1.wgsl",
         [["u", H1], ["u", DK], ["u", DV], ["u", HK1], ["u", load], ["u", 0], ["u", 0], ["u", 0]],
         [np.concatenate([q1.ravel(), k1.ravel(), v1.ravel()]), np.concatenate([g1, b1]), st0], want, H1 * DV,
         dispatch=[H1 * (DV // 32), 1], outs=[H1 * DV, H1 * DK * DV])

# dense a/b projections + gates for one token
Hab, Kab = 48, 2560
xab = np.random.randn(Kab).astype(np.float32)
wa_ = (np.random.randn(Hab, Kab) * 0.03).astype(np.float32)
wb_ = (np.random.randn(Hab, Kab) * 0.03).astype(np.float32)
an = (-np.exp(np.random.randn(Hab))).astype(np.float32)
dt = np.random.randn(Hab).astype(np.float32)
aa, bb = wa_.astype(np.float64) @ xab, wb_.astype(np.float64) @ xab
dump("deltanet_ab_gbeta", "deltanet_ab_gbeta.wgsl", [["u", Hab], ["u", Kab], ["u", 0], ["u", 0]],
     [xab, wa_, wb_, an, dt], np.concatenate([an * q._softplus(aa + dt), q._sigmoid(bb)]), 2 * Hab, dispatch=[Hab, 1])

# gated RMSNorm: gamma * rmsnorm(core) * silu(z)
rows, DVn = 32, 128
core = np.random.randn(rows, DVn).astype(np.float32)
zg = np.random.randn(rows, DVn).astype(np.float32)
gam = np.random.randn(DVn).astype(np.float32)
inv = 1.0 / np.sqrt((core * core).mean(-1, keepdims=True) + 1e-6)
dump("norm_gate", "deltanet_norm_gate.wgsl", [["u", rows], ["u", DVn], ["f", 1e-6], ["u", 0]],
     [core, zg, gam], (gam * (core * inv)) * q._silu(zg), rows * DVn, overrides={"WG": 128}, dispatch=[rows, 1])

# g/beta: g = -exp(A_log)*softplus(a+dt), beta = sigmoid(b)
Sg, Hg = 8, 4
ag = np.random.randn(Sg, Hg).astype(np.float32)
bg = np.random.randn(Sg, Hg).astype(np.float32)
alog = (-np.exp(np.random.randn(Hg))).astype(np.float32)   # a_neg = -exp(A_log)
dtb = np.random.randn(Hg).astype(np.float32)
exp4 = np.concatenate([(alog * q._softplus(ag + dtb)).ravel(), q._sigmoid(bg).ravel()])
dump("gbeta", "deltanet_gbeta.wgsl", [["u", Sg], ["u", Hg], ["u", 0], ["u", 0]],
     [ag, bg, alog, dtb], exp4, 2 * Sg * Hg, dispatch=[(Sg * Hg + 63) // 64, 1])

# per-head RMSNorm + partial RoPE (rotate the first ROT of 256 dims) in one dispatch, reading
# the head from a strided row (stride 2D: the query half of the doubled q projection; stride D: k)
Sr, Hr, Dr, ROT = 5, 3, 256, 64
inv = 1.0 / (1e7 ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))
emb = np.concatenate([np.outer(np.arange(Sr), inv)] * 2, -1)
cosr, sinr = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
for tagn, stride in (("q", 2 * Dr), ("k", Dr)):
    xs = np.random.randn(Sr, Hr, stride).astype(np.float32)
    gm = np.random.randn(Dr).astype(np.float32)
    hv = xs[:, :, :Dr].astype(np.float64)
    nv = hv / np.sqrt((hv * hv).mean(-1, keepdims=True) + 1e-6) * gm
    dump(f"norm_rope_{tagn}", "norm_rope.wgsl", [["u", Sr], ["u", Hr], ["u", Dr], ["u", ROT], ["u", stride], ["f", 1e-6], ["u", 0], ["u", 0]],
         [xs, gm, cosr, sinr], q._rope_partial(nv.astype(np.float32), cosr, sinr, ROT), Sr * Hr * Dr, dispatch=[Sr * Hr, 1])

# ───────────────────────── Ternary-Bonsai-2 kernels ─────────────────────────
# Ternary weights as the kernels bind them: per 128 weights of a row 8 words, bit j of word u set
# where weight 32u + j is +1, then 4 words the same for -1; value (+1/0/-1) * scale with one f16
# scale per `group` weights (ggml dequantize_row_q2_0 / pq2_0, regrouped by src/unpack.ts).
def tern_planes(t):
    """t [N, K] in {-1, 0, 1} -> u32 words [N, K/128, 8]"""
    N, K = t.shape
    sh = np.arange(32, dtype=np.uint64)
    pos = ((t == 1).reshape(N, K // 128, 4, 32).astype(np.uint64) << sh).sum(-1)
    neg = ((t == -1).reshape(N, K // 128, 4, 32).astype(np.uint64) << sh).sum(-1)
    return np.concatenate([pos, neg], axis=-1).astype(np.uint32)


def tern(N, K, group):
    t = np.random.randint(-1, 2, (N, K))
    scales = (0.02 + 0.05 * np.random.rand(N, K // group)).astype(np.float16)
    Wt = t.astype(np.float32) * np.repeat(scales.astype(np.float32), group, axis=1)
    words = tern_planes(t)
    sc = scales.ravel()
    if sc.size % 2:
        sc = np.concatenate([sc, np.zeros(1, np.float16)])
    return Wt, words.ravel(), np.frombuffer(sc.tobytes(), np.uint32).copy()


def grid(n):
    gx = min(n, 65535)
    return [gx, (n + gx - 1) // gx]


for group in (128, 64):   # PQ2_0 / PTQ1_0 and Q2_0
    tag = f"g{group}"
    # naive: 3 outputs
    M, K, N0, N1, N2 = 3, 512, 24, 8, 8
    Wt, words, sc = tern(N0 + N1 + N2, K, group)
    x = np.random.randn(M, K).astype(np.float32)
    y = x @ Wt.T
    exp3 = np.concatenate([y[:, :N0].ravel(), y[:, N0:N0 + N1].ravel(), y[:, N0 + N1:].ravel()])
    dump(f"t2_split_{tag}", "matmul_t2_split.wgsl", [["u", M], ["u", K], ["u", K // group], ["u", N0], ["u", N1], ["u", N2]],
         [x, words, sc], exp3, M * (N0 + N1 + N2), overrides={"GROUP": group}, outs=[M * N0, M * N1, M * N2])
    # multi-row: 13 rows from row 3 (8 rows per thread, a partly filled last group); rows < M0 stay 0
    M, M0 = 13, 3
    x = np.random.randn(M, K).astype(np.float32)
    y = x @ Wt.T
    y[:M0] = 0
    exp3 = np.concatenate([y[:, :N0].ravel(), y[:, N0:N0 + N1].ravel(), y[:, N0 + N1:].ravel()])
    dump(f"t2_split_mr8_{tag}", "matmul_t2_split_mr.wgsl", [["u", M], ["u", K], ["u", K // group], ["u", N0], ["u", N1], ["u", N2], ["u", M0], ["u", 0]],
         [x, words, sc], exp3, 2 * (N0 + N1 + N2), overrides={"GROUP": group, "ROWS": 8}, outs=[M * N0, M * N1, M * N2])
    # decode GEMVs (M = 1): subgroup and workgroup-reduction
    x1 = np.random.randn(K).astype(np.float32)
    y1 = Wt @ x1
    exp3 = np.concatenate([y1[:N0], y1[N0:N0 + N1], y1[N0 + N1:]])
    Nt = N0 + N1 + N2
    for nm, shader, ov, sg in (("sg", "matmul_t2_split_sg.wgsl", {"GROUP": group}, True), ("wg", "matmul_t2_split_wg.wgsl", {"GROUP": group, "WG": 64}, False)):
        dump(f"t2_split_{nm}_{tag}", shader, [["u", K], ["u", K // group], ["u", N0], ["u", N1], ["u", N2], ["u", Nt]],
             [x1, words, sc], exp3, Nt, overrides=ov, dispatch=[Nt, 1], outs=[N0, N1, N2], sg=sg)
    # tiled prefill GEMMs (64 x 32 tiles): 2 row tiles (the second partly filled), 5 column tiles, unaligned splits
    Mt, Nt0, Nt1, Nt2 = 100, 70, 37, 30
    Wtt, wordst, sct = tern(Nt0 + Nt1 + Nt2, K, group)
    xt = np.random.randn(Mt, K).astype(np.float32)
    yt = xt @ Wtt.T
    dump(f"t2_split_tiled_{tag}", "matmul_t2_split_tiled.wgsl", [["u", Mt], ["u", K], ["u", K // group], ["u", Nt0], ["u", Nt1], ["u", Nt2]],
         [xt, wordst, sct], np.concatenate([yt[:, :Nt0].ravel(), yt[:, Nt0:Nt0 + Nt1].ravel(), yt[:, Nt0 + Nt1:].ravel()]), Mt * (Nt0 + Nt1 + Nt2),
         overrides={"GROUP": group}, dispatch=[(Nt0 + Nt1 + Nt2 + 31) // 32, (Mt + 63) // 64], outs=[Mt * Nt0, Mt * Nt1, Mt * Nt2])
    Nr = 137
    Wtr, wordsr, scr = tern(Nr, K, group)
    rest = np.random.randn(Mt, Nr).astype(np.float32)
    dump(f"t2_resid_tiled_{tag}", "matmul_t2_resid_tiled.wgsl", [["u", Mt], ["u", Nr], ["u", K], ["u", K // group], ["u", 0], ["u", 0]],
         [xt, wordsr, scr, rest], xt @ Wtr.T + rest, Mt * Nr, overrides={"GROUP": group}, dispatch=[(Nr + 31) // 32, (Mt + 63) // 64])
    # decode gate/up + SwiGLU from the fused [2F, K] weight
    Fm = 20
    Wg, wordsg, scg = tern(2 * Fm, K, group)
    gu = Wg @ x1
    for nm, ov, sg in (("sg", {"GROUP": group}, True), ("wg", {"GROUP": group, "WG": 64}, False)):
        dump(f"t2_swiglu_{nm}_{tag}", f"matmul_t2_swiglu_{nm}.wgsl", [["u", K], ["u", K // group], ["u", Fm], ["u", Fm], ["u", 0], ["u", 0]],
             [x1, wordsg, scg], q._silu(gu[:Fm]) * gu[Fm:], Fm, overrides=ov, dispatch=[Fm, 1], sg=sg)
    # residual-fused
    N, M = 45, 5
    Wt, words, sc = tern(N, K, group)
    x = np.random.randn(M, K).astype(np.float32)
    res = np.random.randn(M, N).astype(np.float32)
    dump(f"t2_resid_{tag}", "matmul_t2_resid.wgsl", [["u", M], ["u", N], ["u", K], ["u", K // group], ["u", 0], ["u", 0]],
         [x, words, sc, res], x @ Wt.T + res, M * N, overrides={"GROUP": group})
    yr = x @ Wt.T + res
    yr[:1] = 0   # M0 = 1: row 0 is not written
    dump(f"t2_resid_mr4_{tag}", "matmul_t2_resid_mr.wgsl", [["u", M], ["u", N], ["u", K], ["u", K // group], ["u", 1], ["u", 0]],
         [x, words, sc, res], yr, 1 * N, overrides={"GROUP": group, "ROWS": 4}, outs=[M * N])   # 4 rows = one thread group per column
    r1 = np.random.randn(N).astype(np.float32)
    nwg = (N + 3) // 4
    dump(f"t2_resid_mr_sg_{tag}", "matmul_t2_resid_mr_sg.wgsl", [["u", N], ["u", K], ["u", K // group], ["u", nwg], ["u", 0], ["u", 0]],
         [x1, words, sc, r1], Wt @ x1 + r1, N, overrides={"GROUP": group, "ROWS": 4}, dispatch=[nwg, 1], sg=True)
    dump(f"t2_resid_wg_{tag}", "matmul_t2_resid_wg.wgsl", [["u", N], ["u", K], ["u", K // group], ["u", N], ["u", 0], ["u", 0]],
         [x1, words, sc, r1], Wt @ x1 + r1, N, overrides={"GROUP": group, "WG": 64}, dispatch=[N, 1])
    # embedding gather: one token, and a batch
    V, Hh = 50, 384
    Et, ewords, esc = tern(V, Hh, group)
    ids = np.array([7, 49, 0, 23, 49], np.uint32)
    dump(f"t2_gather_{tag}", "embed_gather_t2.wgsl", [["u", Hh], ["u", 1], ["u", 0], ["u", 0]], [ids, ewords, esc], Et[49], Hh,
         overrides={"GROUP": group, "WG": 256}, dispatch=[1, 1])
    dump(f"t2_gather_batch_{tag}", "embed_gather_t2_batch.wgsl", [["u", len(ids)], ["u", Hh], ["u", 0], ["u", 0]], [ids, ewords, esc], Et[ids], len(ids) * Hh,
         overrides={"GROUP": group})

# Hadamard rotation: y = H_B(D .* x) per B-element block, H the normalized natural-order
# Sylvester matrix H[r][c] = (-1)^popcount(r & c) / sqrt(B) (llama.cpp load_tensors_hadamard).
# The kernel runs it as one or two passes over the index bits; each pass is checked against its
# own partial transform, and the two partials are asserted here to compose to the full matrix.
def sylv(B):
    r, c = np.indices((B, B))
    par = np.vectorize(lambda v: bin(v).count("1") & 1)(r & c)
    return np.where(par == 1, -1.0, 1.0)


def hadamard_cases(tag, rows, Wd, B, inverse):
    x = np.random.randn(rows, Wd)
    D = np.where(np.random.rand(Wd) < 0.5, -1.0, 1.0)
    R1 = min(B, 64)
    R2 = B // R1
    t = x if inverse else x * D
    full = (t.reshape(rows, Wd // B, B) @ sylv(B).T / np.sqrt(B)).reshape(rows, Wd)
    if inverse:
        full = full * D          # embedding row: h = D .* H(z)
    # pass 1: low bits, stride 1 (unnormalized unless it is the only pass)
    u = (t.reshape(rows, Wd // R1, R1) @ sylv(R1).T).reshape(rows, Wd)
    last1 = R2 == 1
    exp1 = u / np.sqrt(B) * (D if inverse else 1.0) if last1 else u
    fl1 = (0 if inverse else 1) | (2 if (inverse and last1) else 0)
    dump(f"hadamard_{tag}_p1", "hadamard.wgsl", [["u", rows * Wd], ["u", Wd], ["u", R1], ["u", 1], ["u", fl1], ["f", float(1 / np.sqrt(B)) if last1 else 1.0], ["u", 0], ["u", 0]],
         [x, D], exp1, rows * Wd)
    if last1:
        assert np.allclose(exp1, full)
        return
    # pass 2: high bits, stride 64, scale (and the output signs for the inverse)
    v = np.einsum("ab,rgbl->rgal", sylv(R2), u.reshape(rows, Wd // B, R2, R1)).reshape(rows, Wd) / np.sqrt(B)
    if inverse:
        v = v * D
    assert np.allclose(v, full), "two-pass Hadamard does not compose to the Sylvester matrix"
    dump(f"hadamard_{tag}_p2", "hadamard.wgsl", [["u", rows * Wd], ["u", Wd], ["u", R2], ["u", R1], ["u", 2 if inverse else 0], ["f", float(1 / np.sqrt(B))], ["u", 0], ["u", 0]],
         [u, D], v, rows * Wd)


hadamard_cases("b512", 3, 1024, 512, False)       # 2B / 4B block, forward
hadamard_cases("b512inv", 2, 1024, 512, True)     # embedding row (inverse)
hadamard_cases("b4096", 1, 4096, 4096, False)     # 9B block
hadamard_cases("b1024", 2, 2048, 1024, False)     # 27B block
hadamard_cases("b64inv", 2, 256, 64, True)        # single pass, inverse (pre off, post on)
hadamard_cases("b32", 2, 96, 32, False)           # single pass, forward

# the same rotation in one dispatch (workgroup-memory butterflies), with the folded-in steps
def hadamard_wg_case(tag, rows, Wd, B, inverse=False, norm=False, plain=False, regroup=None, gate=0, quant=0, ln=0):
    x = np.random.randn(rows, Wd)
    D = np.where(np.random.rand(Wd) < 0.5, -1.0, 1.0)
    gamma = np.random.randn(Wd) if norm else D
    v = x
    if norm:
        v = v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-6) * gamma
    if regroup:   # grouped[h + hd*(r + rep*k)] = tiled[h + hd*(k + nk*r)]
        hd, nk, rep = regroup
        v = v.reshape(rows, rep, nk, hd).transpose(0, 2, 1, 3).reshape(rows, Wd)
    normed = v
    if gate:      # gated attention output: x * sigmoid(gate), gate = second half of each head of [rows, heads, 2 hd]
        qg = np.random.randn(rows, Wd // gate, 2 * gate)
        gamma = qg
        v = v / (1.0 + np.exp(-qg[:, :, gate:].reshape(rows, Wd)))
    t = v if inverse else v * D
    out = (t.reshape(rows, Wd // B, B) @ sylv(B).T / np.sqrt(B)).reshape(rows, Wd)
    if inverse:
        out = out * D
    flags = (2 if inverse else 1) | (4 if norm else 0) | (8 if plain else 0) | (16 if regroup else 0) | (32 if gate else 0) | (64 if quant else 0)
    hd, nk, rep = regroup or (gate or 1, 1, 1)
    LN = ln or min(256, B)
    y2 = normed if plain else np.zeros((rows, Wd))
    params = [["u", rows], ["u", Wd], ["u", flags], ["f", 1e-6], ["f", float(1 / np.sqrt(B))], ["u", hd], ["u", nk], ["u", rep]]
    if quant:   # int8 bit planes instead of y (flag 64): the driver checks them against the float result
        nq = rows * (Wd // 128) * (quant + 2) * 4
        dump(f"hadamard_wg_{tag}", "hadamard_wg.wgsl", params, [x, D, gamma], np.concatenate([np.zeros(4), y2.ravel(), out.ravel()]), rows * Wd,
             overrides={"LN": LN, "BSZ": B, "MB": quant}, dispatch=[rows * Wd // B, 1], outs=[4, rows * Wd, nq], quant={"mb": quant, "width": Wd})
        # the same quantization with one thread per unit (up to 0.31.0): the same words bit for bit
        dump(f"hadamard_wg_unitq_{tag}", "reference/hadamard_wg_unitq.wgsl", params, [x, D, gamma], np.concatenate([np.zeros(4), y2.ravel(), out.ravel()]), rows * Wd,
             overrides={"LN": LN, "BSZ": B, "MB": quant}, dispatch=[rows * Wd // B, 1], outs=[4, rows * Wd, nq], quant={"mb": quant, "width": Wd}, same_as=f"hadamard_wg_{tag}")
        return
    dump(f"hadamard_wg_{tag}", "hadamard_wg.wgsl", params,
         [x, D, gamma], np.concatenate([out.ravel(), y2.ravel(), np.zeros(4)]), rows * Wd, overrides={"LN": LN, "BSZ": B},
         dispatch=[rows * Wd // B, 1], outs=[rows * Wd, rows * Wd, 4])


hadamard_wg_case("b512", 3, 1024, 512)
hadamard_wg_case("b512inv", 2, 1024, 512, inverse=True)
hadamard_wg_case("b512norm", 2, 2048, 512, norm=True, plain=True)          # layer input norm, plain copy kept
hadamard_wg_case("b512norm_noplain", 2, 2560, 512, norm=True)              # 4B hidden: 5 blocks
hadamard_wg_case("b512regroup", 2, 4096, 512, regroup=(128, 16, 2))        # 4B out_proj input
hadamard_wg_case("b4096norm", 1, 4096, 4096, norm=True, plain=True)        # 9B: 256 threads x 16 elements
hadamard_wg_case("b4096regroup", 1, 8192, 4096, regroup=(128, 16, 4))
hadamard_wg_case("b1024", 2, 5120, 1024, norm=True)                        # 27B block
hadamard_wg_case("b64inv", 2, 256, 64, inverse=True)
hadamard_wg_case("b32", 2, 96, 32)
hadamard_wg_case("b512gate", 2, 2048, 512, gate=256)                         # o_proj input: att * sigmoid(gate)
hadamard_wg_case("b4096gate", 1, 4096, 4096, gate=256)
hadamard_wg_case("b2048", 1, 4096, 2048, ln=128)                           # 128 threads x 16 elements
hadamard_wg_case("b512ln128", 2, 1024, 512, norm=True, ln=128)               # 4 elements per thread
# int8 bit-plane output (integer decode): 7 and 6 magnitude planes, every fused input form
hadamard_wg_case("q512norm", 1, 2048, 512, norm=True, plain=True, quant=7)
hadamard_wg_case("q512norm2rows", 2, 2560, 512, norm=True, quant=7)
hadamard_wg_case("q512regroup", 1, 4096, 512, regroup=(128, 16, 2), quant=7)
hadamard_wg_case("q4096norm", 1, 4096, 4096, norm=True, quant=7)          # 9B: 128 units x 8 words over 256 threads
hadamard_wg_case("q512gate", 1, 2048, 512, gate=256, quant=7)
hadamard_wg_case("q4096", 1, 12288, 4096, quant=7)
hadamard_wg_case("q64", 1, 256, 64, quant=7)
hadamard_wg_case("q512mb6", 1, 6144, 512, quant=6)
# the 27B members of the Ternary-Bonsai-2 family: block 1024 over widths 5120 / 6144 / 17408
hadamard_wg_case("b1024plain", 3, 5120, 1024)
hadamard_wg_case("b1024inv", 2, 5120, 1024, inverse=True)
hadamard_wg_case("b1024norm", 2, 5120, 1024, norm=True, plain=True)
hadamard_wg_case("b1024regroup", 2, 6144, 1024, regroup=(128, 16, 3))
hadamard_wg_case("b1024gate", 1, 6144, 1024, gate=256)
hadamard_wg_case("q1024norm", 1, 5120, 1024, norm=True, quant=7)
hadamard_wg_case("q1024regroup", 1, 6144, 1024, regroup=(128, 16, 3), quant=7)
hadamard_wg_case("q1024gate", 1, 6144, 1024, gate=256, quant=7)
hadamard_wg_case("q1024wide", 1, 17408, 1024, quant=7)

# Integer decode GEMV (matmul_pop): int8 activation bit planes x ternary weight planes.
# "int" cases have every scale 1, so the expected values are exact integers and the kernel must
# reproduce them bit for bit (the popcount arithmetic against integer emulation); the others
# use real scales and check the float tail.
def act_planes(qv, a, MB, magp=0):
    """qv [K] ints in [-(2^MB-1), 2^MB-1], a [K/32] f32 unit scales -> u32 [K/128, MB + 2 + magp, 4]
    (magp: one more plane, each unit's sum of |q|)"""
    K = qv.size
    sh = np.arange(32, dtype=np.uint64)
    units = qv.reshape(K // 32, 32)
    planes = [((units < 0).astype(np.uint64) << sh).sum(-1)]
    for m in range(MB):
        planes.append((((np.abs(units) >> (MB - 1 - m)) & 1).astype(np.uint64) << sh).sum(-1))
    planes.append(np.frombuffer(np.asarray(a, np.float32).tobytes(), np.uint32).astype(np.uint64))
    if magp:
        planes.append(np.abs(units).sum(-1).astype(np.uint64))
    return np.stack(planes, 0).astype(np.uint32).reshape(MB + 2 + magp, K // 128, 4).transpose(1, 0, 2)


def pop_case(tag, mode, group, K, Ns, shapes, MB=7, ints=False, wbits=2, magp=0, M=0):
    """One set of inputs, one case per shape (rows per thread group, threads per group): every
    shape must match the expected values, and all but the first also the first shape's output
    bit for bit (`sameAs`: the kernel's results do not depend on its shape).
    M > 0 adds the batched kernel (matmul_pop_rows) on M activation rows, in both thread shapes
    the engine compiles: against the expected values, and its first and last row bit for bit
    against matmul_pop on that row alone."""
    if M:
        return pop_rows_case(tag, mode, group, K, Ns, shapes[0], MB, ints, wbits, magp, M)
    Ntot = 2 * Ns[0] if mode == 2 else sum(Ns)
    # ternary weights as +1 / -1 planes, or (wbits = 1) one sign bit per weight: set = +1, clear = -1
    t = np.random.randint(-1, 2, (Ntot, K)) if wbits == 2 else np.random.randint(0, 2, (Ntot, K)) * 2 - 1
    wplanes = tern_planes(t) if wbits == 2 else ((t > 0).astype(np.uint64).reshape(Ntot, K // 32, 32) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)
    QM = (1 << MB) - 1
    qv = np.random.randint(-QM, QM + 1, K)
    if ints:
        wsc = np.ones((Ntot, K // group), np.float16)
        a = np.ones(K // 32, np.float32)
    else:
        wsc = (0.02 + 0.05 * np.random.rand(Ntot, K // group)).astype(np.float16)
        a = (0.001 + 0.01 * np.random.rand(K // 32)).astype(np.float32)
    Wt = t.astype(np.float64) * np.repeat(wsc.astype(np.float64), group, axis=1)
    xhat = qv.astype(np.float64) * np.repeat(a.astype(np.float64), 32)
    y = Wt @ xhat
    resid = np.random.randn(Ns[0]).astype(np.float32) if mode == 1 else np.zeros(4, np.float32)
    if ints and mode == 1:
        resid = np.random.randint(-50, 50, Ns[0]).astype(np.float32)
    if mode == 1:
        exp, outs = resid.astype(np.float64) + y, [Ns[0], 4, 4]
        exp = np.concatenate([exp, np.zeros(8)])
    elif mode == 2:
        F = Ns[0]
        g, u = y[:F], y[F:]
        exp, outs = np.concatenate([g / (1 + np.exp(-g)) * u, np.zeros(8)]), [F, 4, 4]
    else:
        exp, outs = np.concatenate([y[:Ns[0]], y[Ns[0]:Ns[0] + Ns[1]] if Ns[1] else np.zeros(4), y[Ns[0] + Ns[1]:] if Ns[2] else np.zeros(4)]), [Ns[0], Ns[1] or 4, Ns[2] or 4]
    sc = wsc.ravel()
    if sc.size % 2:
        sc = np.concatenate([sc, np.zeros(1, np.float16)])
    items = Ns[0] if mode == 2 else Ntot
    first = None
    for rows, ks in shapes:
        nwg = -(-(-(-items // rows)) // (64 // ks))
        name = f"{'t2' if wbits == 2 else 'b1'}_pop_{tag}_r{rows}k{ks}"
        dump(name, "matmul_pop.wgsl", [["u", K], ["u", K // group], ["u", Ns[0]], ["u", Ns[1]], ["u", Ns[2]], ["u", nwg], ["u", 0], ["u", 0]],
             [act_planes(qv, a, MB, magp), wplanes, np.frombuffer(sc.tobytes(), np.uint32).copy(), resid], exp, outs[0],
             overrides={"GROUP": group, "WBITS": wbits, "MB": MB, "MAGP": magp, "MODE": mode, "ROWS": rows, "KS": ks}, dispatch=[nwg, 1], outs=outs, exact=ints and mode != 2, same_as=first)
        first = first or name


def pop_rows_case(tag, mode, group, K, Ns, shape, MB, ints, wbits, magp, M):
    Ntot = 2 * Ns[0] if mode == 2 else sum(Ns)
    t = np.random.randint(-1, 2, (Ntot, K)) if wbits == 2 else np.random.randint(0, 2, (Ntot, K)) * 2 - 1
    wplanes = tern_planes(t) if wbits == 2 else ((t > 0).astype(np.uint64).reshape(Ntot, K // 32, 32) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)
    QM = (1 << MB) - 1
    qv = np.random.randint(-QM, QM + 1, (M, K))
    if ints:
        wsc = np.ones((Ntot, K // group), np.float16)
        a = np.ones((M, K // 32), np.float32)
    else:
        wsc = (0.02 + 0.05 * np.random.rand(Ntot, K // group)).astype(np.float16)
        a = (0.001 + 0.01 * np.random.rand(M, K // 32)).astype(np.float32)
    Wt = t.astype(np.float64) * np.repeat(wsc.astype(np.float64), group, axis=1)
    xhat = qv.astype(np.float64) * np.repeat(a.astype(np.float64), 32, axis=1)
    y = xhat @ Wt.T                                               # [M, Ntot]
    N0 = Ns[0]
    resid = np.random.randn(M, N0).astype(np.float32) if mode == 1 else np.zeros((M, 4), np.float32)
    if ints and mode == 1:
        resid = np.random.randint(-50, 50, (M, N0)).astype(np.float32)
    pad = np.zeros(4)
    if mode == 1:
        full, outs1 = resid.astype(np.float64) + y, lambda m: np.concatenate([resid[m] + y[m], pad, pad])
        exp, outs = np.concatenate([full.ravel(), pad, pad]), [M * N0, 4, 4]
    elif mode == 2:
        sw = y[:, :N0] / (1 + np.exp(-y[:, :N0])) * y[:, N0:]
        outs1 = lambda m: np.concatenate([sw[m], pad, pad])
        exp, outs = np.concatenate([sw.ravel(), pad, pad]), [M * N0, 4, 4]
    else:
        parts = [y[:, :N0], y[:, N0:N0 + Ns[1]], y[:, N0 + Ns[1]:]]
        outs1 = lambda m: np.concatenate([p[m] if p.shape[1] else pad for p in parts])
        exp, outs = np.concatenate([p.ravel() if p.shape[1] else pad for p in parts]), [M * N0, M * Ns[1] or 4, M * Ns[2] or 4]
    sc = wsc.ravel()
    if sc.size % 2:
        sc = np.concatenate([sc, np.zeros(1, np.float16)])
    scu = np.frombuffer(sc.tobytes(), np.uint32).copy()
    items = N0 if mode == 2 else Ntot
    pre = f"{'t2' if wbits == 2 else 'b1'}_poprows_{tag}"
    xq = np.stack([act_planes(qv[m], a[m], MB, magp) for m in range(M)])
    ref = {}
    rows, ks = shape
    for m in sorted({0, M - 1}):                                   # matmul_pop on one row alone
        nwg = -(-(-(-items // rows)) // (64 // ks))
        ref[m] = f"{pre}_row{m}"
        dump(ref[m], "matmul_pop.wgsl", [["u", K], ["u", K // group], ["u", Ns[0]], ["u", Ns[1]], ["u", Ns[2]], ["u", nwg], ["u", 0], ["u", 0]],
             [xq[m], wplanes, scu, resid[m]], outs1(m), N0 if mode else Ns[0],
             overrides={"GROUP": group, "WBITS": wbits, "MB": MB, "MAGP": magp, "MODE": mode, "ROWS": rows, "KS": ks}, dispatch=[nwg, 1],
             outs=[N0, Ns[1] or 4, Ns[2] or 4] if mode == 0 else [N0, 4, 4], exact=ints and mode != 2)
    for xr in (2, 4):
        wr = 1 if mode == 2 else 2
        threads = -(-items // wr) * -(-M // xr)
        dump(f"{pre}_x{xr}", "matmul_pop_rows.wgsl", [["u", M], ["u", K], ["u", K // group], ["u", Ns[0]], ["u", Ns[1]], ["u", Ns[2]], ["u", 0], ["u", 0]],
             [xq, wplanes, scu, resid], exp, outs[0],
             overrides={"GROUP": group, "WBITS": wbits, "MB": MB, "MAGP": magp, "MODE": mode, "ROWS": wr, "XR": xr}, dispatch=[-(-threads // 64), 1],
             outs=outs, exact=ints and mode != 2, rows_same={"n": N0, "rows": {str(m): ref[m] for m in ref}})


for group in (128, 64):
    SH = ((1, 1), (2, 1), (4, 1), (1, 2), (8, 2), (1, 4), (2, 4), (4, 4), (1, 8), (2, 16))
    pop_case(f"g{group}_split_int", 0, group, 2048, (150, 37, 20), SH, ints=True)
    pop_case(f"g{group}_resid_int", 1, group, 768, (203, 0, 0), SH, ints=True)
    pop_case(f"g{group}_split", 0, group, 2048, (300, 100, 57), SH)
    pop_case(f"g{group}_resid", 1, group, 6144, (129, 0, 0), SH)
    pop_case(f"g{group}_swiglu", 2, group, 512, (301, 0, 0), ((1, 1), (2, 1), (1, 2), (4, 2), (2, 4), (4, 4), (1, 8), (4, 16)))
    pop_case(f"g{group}_split_mb6_int", 0, group, 512, (130, 0, 0), ((4, 1),), MB=6, ints=True)
    pop_case(f"g{group}_split_mb5", 0, group, 1024, (64, 64, 0), ((2, 2),), MB=5)
# 27B widths: the down projection reads 17408 inputs (136 blocks of 128), gate|up 5120
pop_case("w17408_resid", 1, 128, 17408, (70, 0, 0), ((1, 4), (1, 1), (2, 16)))
pop_case("w5120_swiglu", 2, 128, 5120, (90, 0, 0), ((1, 4), (2, 4)))
pop_case("w5120_split_int", 0, 128, 5120, (100, 30, 30), ((1, 4), (1, 8)), ints=True)

# the same kernel on 1-bit weights (the Bonsai models' integer decode)
SH1 = ((1, 1), (4, 1), (1, 2), (1, 4), (2, 4), (4, 4), (1, 8), (2, 16))
pop_case("split_int", 0, 128, 2048, (150, 37, 20), SH1, ints=True, wbits=1)
pop_case("resid_int", 1, 128, 768, (203, 0, 0), SH1, ints=True, wbits=1)
pop_case("split", 0, 128, 2560, (300, 100, 57), SH1, wbits=1)
pop_case("resid", 1, 128, 6144, (129, 0, 0), SH1, wbits=1)
pop_case("swiglu", 2, 128, 512, (301, 0, 0), ((1, 1), (2, 1), (1, 2), (2, 4), (4, 4), (1, 8)), wbits=1)
pop_case("split_mb5", 0, 128, 1024, (64, 64, 0), ((2, 2),), MB=5, wbits=1)
pop_case("split_mb8_int", 0, 128, 2048, (150, 37, 20), ((1, 4), (4, 1), (2, 16)), MB=8, ints=True, wbits=1)
pop_case("swiglu_mb8", 2, 128, 2560, (301, 0, 0), ((1, 4), (1, 2)), MB=8, wbits=1)
# with the unit sums of |q| stored (the 1-bit models' layout)
pop_case("magp_split_int", 0, 128, 2048, (150, 37, 20), SH1, MB=8, ints=True, wbits=1, magp=1)
pop_case("magp_resid", 1, 128, 6144, (129, 0, 0), ((1, 4), (4, 1), (2, 16)), MB=8, wbits=1, magp=1)
pop_case("magp_swiglu", 2, 128, 2560, (301, 0, 0), ((1, 4), (1, 2), (2, 4)), MB=8, wbits=1, magp=1)

# the batched kernel (integer prefill): M activation rows, both weight formats, every mode
for group in (128, 64):
    pop_case(f"g{group}_split_int", 0, group, 2048, (150, 37, 20), ((1, 4),), ints=True, M=7)
    pop_case(f"g{group}_split", 0, group, 2048, (301, 100, 57), ((2, 1),), M=13)
    pop_case(f"g{group}_resid", 1, group, 6144, (129, 0, 0), ((1, 4),), M=6)
    pop_case(f"g{group}_swiglu", 2, group, 512, (301, 0, 0), ((1, 4),), M=9)
pop_case("w5120_split", 0, 128, 5120, (100, 30, 30), ((1, 8),), M=5)
pop_case("split_int", 0, 128, 2048, (150, 37, 20), ((1, 4),), MB=8, ints=True, wbits=1, magp=1, M=7)
pop_case("split", 0, 128, 2560, (301, 100, 57), ((2, 4),), MB=8, wbits=1, magp=1, M=13)
pop_case("resid", 1, 128, 6144, (129, 0, 0), ((1, 4),), MB=8, wbits=1, magp=1, M=2)
pop_case("resid_int", 1, 128, 768, (203, 0, 0), ((4, 1),), MB=8, ints=True, wbits=1, magp=1, M=10)
pop_case("swiglu", 2, 128, 2560, (301, 0, 0), ((1, 4),), MB=8, wbits=1, magp=1, M=9)
pop_case("split_nomag", 0, 128, 2048, (150, 37, 20), ((1, 4),), MB=8, wbits=1, M=3)

# quant_planes: an activation row to int8 bit planes, plain or RMS-normalized first; the driver
# decodes the planes and checks them against the float values
def quant_case(tag, n, norm=False, MB=7, tpu=4, magp=0, rows=1):
    x = (np.random.randn(rows, n) * np.exp(np.random.randn(rows, n))).astype(np.float32)   # heavy-tailed, like a SwiGLU output
    x[:, : 32] = 0                                                              # an all-zero unit
    x *= (1 + np.arange(rows, dtype=np.float32))[:, None]                       # rows of different norms
    g = (0.5 + np.random.rand(n)).astype(np.float32) if norm else x
    exp = x.astype(np.float64)
    if norm:
        exp = exp / np.sqrt((exp * exp).mean(-1, keepdims=True) + 1e-6) * g
    nq = rows * (n // 128) * (MB + 2 + magp) * 4
    dump(f"quant_planes_{tag}", "quant_planes.wgsl", [["u", n], ["u", 1 if norm else 0], ["f", 1e-6], ["u", rows]], [x, g], exp, nq,
         overrides={"MB": MB, "TPU": tpu, "MAGP": magp}, dispatch=[-(-(n // 32) // (256 // tpu)), rows], outs=[nq], quant={"mb": MB, "width": n, "magp": magp})


quant_case("2048", 2048)
quant_case("2048norm", 2048, norm=True)
quant_case("4096norm", 4096, norm=True)
quant_case("12288", 12288)
quant_case("2560norm_t1", 2560, norm=True, tpu=1)
quant_case("9728_t8", 9728, tpu=8)
quant_case("6144_mb6", 6144, MB=6, tpu=2)
quant_case("2048norm_mb8", 2048, norm=True, MB=8)
quant_case("12288_mb8", 12288, MB=8)
quant_case("2048norm_mb8_magp", 2048, norm=True, MB=8, magp=1)
quant_case("6144_mb8_magp_r5", 6144, MB=8, magp=1, rows=5)
quant_case("2048norm_mb8_magp_r9", 2048, norm=True, MB=8, magp=1, rows=9)
quant_case("2560norm_r3_t1", 2560, norm=True, tpu=1, rows=3)

# dense f32 matmul (the DeltaNet a/b projections: [value_heads, hidden])
M, N, K = 6, 48, 320
xd = np.random.randn(M, K).astype(np.float32)
wd = (np.random.randn(N, K) * 0.05).astype(np.float32)
dump("matmul_f32", "matmul_f32.wgsl", [["u", M], ["u", N], ["u", K], ["u", 0]], [xd, wd], xd @ wd.T, M * N)

# value-head regroup: grouped[h + hd*(r + rep*k)] = tiled[h + hd*(k + nk*r)]
rows, hd, nk, rep = 3, 32, 4, 3
tiled = np.random.randn(rows, rep, nk, hd).astype(np.float32)            # tiled index = h + hd*(k + nk*r)
grouped = tiled.transpose(0, 2, 1, 3)                                    # [rows, k, r, h] -> index h + hd*(r + rep*k)
dump("gdn_regroup", "gdn_regroup.wgsl", [["u", rows * hd * nk * rep], ["u", hd], ["u", nk], ["u", rep]], [tiled], grouped, rows * hd * nk * rep)
