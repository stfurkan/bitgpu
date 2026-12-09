#!/usr/bin/env python3
"""Generate a TINY synthetic qwen35 model (random weights) to validate the engine's hybrid
forward end-to-end against the numpy oracle on the 8 GB laptop (the real Bonsai-27B is 3.8 GB and
won't fit). Emits bitgpu's native format directly (manifest.json + aux.bin + data.bin, no GGUF
step) plus the golden fixtures (ids/logits/per-layer) the verify page checks. Dims deliberately
use value_heads > key_heads (GQA repeat), partial RoPE, and all layer types.

    python tools/gen-synth-qwen35.py [out_dir]            # 1-bit (the Bonsai-27B layout)
    python tools/gen-synth-qwen35.py --variant <name>     # a Ternary-Bonsai-2 layout:

      pq2    PQ2_0 (128 weights per scale), Hadamard version 1 (untied head), block 128 (two
             rotation passes), F32 a/b, value heads = 3 x key heads -> gdn_v_grouped
      ptq1   PTQ1_0 (dense trits, expanded at load), Hadamard version 2 (head = the rotated
             embedding table), block 256, BF16 a/b, value heads = key heads (no gdn_v_grouped)
      q2     Q2_0 (64 weights per scale), Hadamard version 1, block 64 (one rotation pass), F32 a/b

The ternary oracle does NOT rotate activations. It unrotates the weights instead: the model
stores W_f and feeds it H(D .* x), which equals (W_f H D) x, so the numpy forward runs the plain
qwen35 math on W_eff = W_f H D (and E_eff = E_f H D for the embedding rows, D .* H(row)). The
engine rotates activations; agreeing with this proves the rotation, its sign vectors, the
embedding inverse, the tied head and the value-head regroup against an independent formulation.

Requires numpy + tools/qwen35_numpy.
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_numpy as qn  # noqa: E402

VARIANTS = {
    #        container  group  hadamard version  block  a/b dtype   value heads
    "pq2": dict(container="pq2_0", group=128, version=1, block=128, ab="FLOAT", nv=48),
    "ptq1": dict(container="ptq1_0", group=128, version=2, block=256, ab="BFLOAT16", nv=16),
    "q2": dict(container="q2_0", group=64, version=1, block=64, ab="FLOAT", nv=32),
}
VARIANT = None
argv = sys.argv[1:]
if "--variant" in argv:
    i = argv.index("--variant")
    VARIANT = argv[i + 1]
    del argv[i:i + 2]
    if VARIANT not in VARIANTS:
        sys.exit(f"unknown variant '{VARIANT}' (one of {', '.join(VARIANTS)})")
TV = VARIANTS[VARIANT] if VARIANT else None
NAME = "synth-qwen35" + (f"-{VARIANT}" if VARIANT else "")
OUT = argv[0] if argv else os.path.join(HERE, "..", "examples", f"model-{NAME}")
os.makedirs(OUT, exist_ok=True)
np.random.seed(1 if not VARIANT else 100 + list(VARIANTS).index(VARIANT))

# --- tiny config (mirrors the 27B structure; value_heads=2*key_heads for the GQA-repeat path) ---
HID = 256
LAYERS = 4
INTERVAL = 4                 # full attention at layer 3
INTER = 512
NH, NKV, HDIM = 4, 2, 256    # HDIM=256 like the 27B (exercises the head_dim-256 attention path)
ROT = 64                     # partial rotary (of HDIM=256), like the 27B
NK, NV, SDIM = 16, 48, 128   # 16 key / 48 value heads (rep=3), shared head dim 128 - the 27B's linear dims
if TV:
    NV = TV["nv"]
CONVK = 4
VOCAB = 256
EPS = 1e-6
THETA = 1e6
KEYDIM, VALDIM = SDIM * NK, SDIM * NV
CONVDIM = KEYDIM * 2 + VALDIM

# --- Q1_0 dequant recipe (matches the kernels / tools/reference.py) ---
def gguf_tgt2():
    aux = np.zeros(512, np.uint8)
    for b in range(256):
        for j in range(8):
            aux[b * 2 + (j >> 2)] |= (3 if (b >> j) & 1 else 1) << (2 * (j % 4))
    return aux.reshape(256, 2)
TGT2 = gguf_tgt2()

def unpack(signs):  # [rows, K/8] bytes -> [rows, K] 2-bit codes in {1,3}
    exp = TGT2[signs].reshape(signs.shape[0], -1)
    out = np.empty((exp.shape[0], exp.shape[1] * 4), np.uint8)
    for k in range(4):
        out[:, k::4] = (exp >> (2 * k)) & 3
    return out

data = bytearray()
tensors = {}

def add_q1(name, N, K):
    """Random Q1_0 tensor: append 18-byte blocks to data, return dequantized fp32 [N,K]."""
    nb = K // 128
    signs = np.random.randint(0, 256, (N, nb * 16), np.uint8)
    scales = (np.random.randn(N, nb) * 0.1).astype(np.float16)
    codes = unpack(signs)                                       # [N, K]
    weight = (codes.astype(np.float32) - 2.0) * scales.astype(np.float32)[:, np.arange(K) // 128]
    blocks = np.zeros((N, nb, 18), np.uint8)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(N, nb, 2)
    blocks[:, :, 2:] = signs.reshape(N, nb, 16)
    off = len(data)
    data.extend(blocks.tobytes())
    tensors[name] = {"kind": "binary", "N": N, "K": K, "block": 128, "bits": 2, "lut": "tgt2",
                     "container": "q1_0",
                     "weight": {"dtype": "UINT8", "shape": [N, nb * 18], "src": "data", "off": off, "len": N * nb * 18}}
    return weight

# ---- Ternary-Bonsai-2 layout ----
def sylv(B):
    """Normalized natural-order Sylvester matrix: H[r][c] = (-1)^popcount(r & c) / sqrt(B)."""
    r, c = np.indices((B, B))
    par = np.vectorize(lambda v: bin(v).count("1") & 1)(r & c)
    return np.where(par == 1, -1.0, 1.0) / np.sqrt(B)


SIGNS = {}   # input width -> +1/-1 vector D (one per width, shared by every matrix with that input width)


def unrotate(Wf):
    """W_eff = W_f H D: the plain-basis weight whose product with x equals W_f . H(D .* x)."""
    N, K = Wf.shape
    B = TV["block"]
    if K not in SIGNS:
        SIGNS[K] = np.where(np.random.rand(K) < 0.5, -1.0, 1.0)
    return ((Wf.astype(np.float64).reshape(N, K // B, B) @ sylv(B)).reshape(N, K) * SIGNS[K]).astype(np.float32)


def pack_ternary(trits, scales):
    """trits [N, K] in {0,1,2} (a weight is (t - 1) * scale), scales f16 [N, K/group] -> bytes."""
    N, K = trits.shape
    G = TV["group"]
    nb = K // G
    if TV["container"] in ("q2_0", "pq2_0"):       # [f16 scale][G/4 code bytes], code j in bits (j & 3) * 2 of byte j >> 2
        t = trits.reshape(N, nb, G // 4, 4).astype(np.uint8)
        qs = t[..., 0] | (t[..., 1] << 2) | (t[..., 2] << 4) | (t[..., 3] << 6)
        blocks = np.zeros((N, nb, 2 + G // 4), np.uint8)
        blocks[:, :, :2] = scales.view(np.uint8).reshape(N, nb, 2)
        blocks[:, :, 2:] = qs
        return blocks.tobytes()
    # PTQ1_0 (ggml quantize_row_ptq1_0_ref): qs[24] + qh[2] + f16 scale; a byte packs 5 trits
    # (first most significant) as ceil(v * 256 / 243)
    t = trits.reshape(N, nb, 128).astype(np.int64)
    blocks = np.zeros((N, nb, 28), np.uint8)
    pw = np.array([81, 27, 9, 3, 1])
    for m in range(16):
        v = (t[:, :, m + 16 * np.arange(5)] * pw).sum(-1)
        blocks[:, :, m] = (v * 256 + 242) // 243
    for m in range(8):
        v = (t[:, :, 80 + m + 8 * np.arange(5)] * pw).sum(-1)
        blocks[:, :, 16 + m] = (v * 256 + 242) // 243
    for h in range(2):
        v = (t[:, :, 120 + h + 2 * np.arange(4)] * pw[1:]).sum(-1) * 3
        blocks[:, :, 24 + h] = (v * 256 + 242) // 243
    blocks[:, :, 26:] = scales.view(np.uint8).reshape(N, nb, 2)
    return blocks.tobytes()


def add_tern(name, N, K, rotate=True, regroup=None):
    """Random ternary tensor in the model's packing. Returns the EFFECTIVE fp32 weight [N, K] the
    oracle uses: the stored W_f itself, or W_f H D when the tensor is Hadamard-rotated.
    regroup = (hd, nk, rep): the engine permutes this tensor's input tiled -> grouped first."""
    G = TV["group"]
    trits = np.random.randint(0, 3, (N, K))
    scales = (np.random.randn(N, K // G) * 0.1).astype(np.float16)
    Wf = (trits.astype(np.float32) - 1.0) * np.repeat(scales.astype(np.float32), G, axis=1)
    raw = pack_ternary(trits, scales)
    off = len(data)
    data.extend(raw)
    t = {"kind": "ternary", "N": N, "K": K, "block": G, "container": TV["container"],
         "weight": {"dtype": "UINT8", "shape": [N, len(raw) // N], "src": "data", "off": off, "len": len(raw)}}
    if not rotate:
        tensors[name] = t
        return Wf
    t["hadamard"] = "input"
    tensors[name] = t
    Weff = unrotate(Wf)
    if regroup:
        hd, nk, rep = regroup
        # y = A . P x with (P x)[g] = x[t(g)], g = h + hd*(r + rep*k), t = h + hd*(k + nk*r)
        h, r, k = np.meshgrid(np.arange(hd), np.arange(rep), np.arange(nk), indexing="ij")
        g = (h + hd * (r + rep * k)).ravel()
        tt = (h + hd * (k + nk * r)).ravel()
        out = np.empty_like(Weff)
        out[:, tt] = Weff[:, g]
        Weff = out
    return Weff


def add_dense(name, N, K):
    """A dense projection [N, K] (the DeltaNet a/b inputs): F32, or BF16 (truncated: the oracle
    gets exactly the values the file holds)."""
    w = (np.random.randn(N, K) * 0.05).astype(np.float32)
    off = len(data)
    if TV["ab"] == "BFLOAT16":
        hi = (w.view(np.uint32) >> 16).astype(np.uint16)
        data.extend(hi.tobytes())
        w = (hi.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = {"kind": "f32", "N": N, "K": K, "weight": {"dtype": "BFLOAT16", "shape": [N, K], "src": "data", "off": off, "len": N * K * 2}}
    else:
        data.extend(w.tobytes())
        tensors[name] = {"kind": "f32", "N": N, "K": K, "weight": {"dtype": "FLOAT", "shape": [N, K], "src": "data", "off": off, "len": N * K * 4}}
    return w


def add_f32(name, arr, shape):
    off = len(data)
    b = np.asarray(arr, np.float32).ravel().tobytes()
    data.extend(b)
    tensors[name] = {"kind": "f32", "weight": {"dtype": "FLOAT", "shape": shape, "src": "data", "off": off, "len": len(b)}}
    return np.asarray(arr, np.float32)

def add_norm(name, raw, shape):
    """Plain RMSNorm weight. The 1-bit GGUF ships qwen3.5's (1+w) norms with the +1 ALREADY baked,
    and the engine multiplies by the stored weight directly - so the data file carries (1+raw). The
    numpy golden gets the raw (0-centred) weight, since qwen35_numpy.rmsnorm re-applies (1+w)."""
    add_f32(name, 1.0 + np.asarray(raw, np.float32), shape)
    return np.asarray(raw, np.float32)

# --- build weights (append in a fixed order = data-file layout) ---
GROUPED = bool(TV) and NV != NK   # gdn_v_grouped: only meaningful when value heads != key heads
if TV:
    proj = add_tern                                   # every projection: ternary, Hadamard-rotated
    ab = add_dense                                    # except the dense decay / beta inputs
    out_proj = lambda name, N, K: add_tern(name, N, K, regroup=(SDIM, NK, NV // NK) if GROUPED else None)
else:
    proj = ab = out_proj = add_q1
W = {"layers": []}
W["embed"] = proj("embed_tokens", VOCAB, HID)   # 1-bit: the engine's embed_tokens kind is q4 (same q1_0 recipe); ternary: E_eff = E_f H D
layer_types = []
for li in range(LAYERS):
    full = li % INTERVAL == INTERVAL - 1
    layer_types.append("full" if full else "linear")
    d = {"type": "full_attention" if full else "linear_attention"}
    # plain norms: data file carries (1+w) baked (real-GGUF convention); golden gets raw. See add_norm.
    d["in_ln"] = add_norm(f"layers.{li}.input_layernorm", np.random.randn(HID) * 0.1, [HID])
    d["post_ln"] = add_norm(f"layers.{li}.post_attention_layernorm", np.random.randn(HID) * 0.1, [HID])
    d["gate"] = proj(f"layers.{li}.mlp.gate_proj", INTER, HID)
    d["up"] = proj(f"layers.{li}.mlp.up_proj", INTER, HID)
    d["down"] = proj(f"layers.{li}.mlp.down_proj", HID, INTER)
    if full:
        d["q"] = proj(f"layers.{li}.attn.q_proj", NH * HDIM * 2, HID)
        d["k"] = proj(f"layers.{li}.attn.k_proj", NKV * HDIM, HID)
        d["v"] = proj(f"layers.{li}.attn.v_proj", NKV * HDIM, HID)
        d["o"] = proj(f"layers.{li}.attn.o_proj", HID, NH * HDIM)
        d["qn"] = add_norm(f"layers.{li}.attn.q_norm", np.random.randn(HDIM) * 0.1, [HDIM])
        d["kn"] = add_norm(f"layers.{li}.attn.k_norm", np.random.randn(HDIM) * 0.1, [HDIM])
    else:
        d["qkv"] = proj(f"layers.{li}.linear.in_qkv", KEYDIM * 2 + VALDIM, HID)
        d["z"] = proj(f"layers.{li}.linear.z", VALDIM, HID)
        d["pb"] = ab(f"layers.{li}.linear.b", NV, HID)
        d["pa"] = ab(f"layers.{li}.linear.a", NV, HID)
        conv = np.random.randn(CONVDIM, CONVK).astype(np.float32) * 0.3   # [C, K] row-major = kernel w[c*K+j]
        add_f32(f"layers.{li}.linear.conv1d", conv, [CONVK, CONVDIM])
        d["conv"] = conv[:, None, :]                                       # [C,1,K] for qwen35_numpy
        # ssm_a stores -exp(A_log) (GGUF convention) -> negative values
        d["Alog"] = add_f32(f"layers.{li}.linear.A_log", -np.exp(np.random.randn(NV) * 0.5), [NV])
        d["dt"] = add_f32(f"layers.{li}.linear.dt_bias", np.random.randn(NV) * 0.5, [NV])
        d["gn"] = add_f32(f"layers.{li}.linear.norm", np.random.randn(SDIM) * 0.1, [SDIM])
        d["out"] = out_proj(f"layers.{li}.linear.out_proj", HID, VALDIM)
    W["layers"].append(d)
W["final_norm"] = add_norm(f"layers.{LAYERS}.final_norm_layernorm", np.random.randn(HID) * 0.1, [HID])
TIED = bool(TV) and TV["version"] == 2
if TV:
    tensors["embed_tokens"]["hadamard"] = "inverse"
    if TIED:
        # Hadamard version 2: the head IS the rotated embedding table (same bytes, read as a
        # projection whose input is rotated), so in the plain basis the head equals E_eff
        tensors["lm_head"] = {**tensors["embed_tokens"], "hadamard": "input"}
        W["lm_head"] = W["embed"]
    else:
        W["lm_head"] = add_tern("lm_head", VOCAB, HID)
else:
    W["lm_head"] = add_q1("lm_head", VOCAB, HID)
    tensors["embed_tokens"]["kind"] = "q4"; tensors["embed_tokens"]["bits"] = 4; tensors["embed_tokens"]["lut"] = "tgt4"
    tensors["embed_tokens"]["rows"] = VOCAB; tensors["embed_tokens"]["cols"] = HID
    del tensors["embed_tokens"]["N"], tensors["embed_tokens"]["K"]
    tensors["lm_head"]["kind"] = "q2"

manifest = {
    "version": 2, "data_file": "data.bin", "aux_file": "aux.bin",
    "arch": {"model_type": "qwen3_5", "layers": LAYERS, "hidden": HID, "intermediate": INTER,
             "heads": NH, "kv_heads": NKV, "head_dim": HDIM, "rms_eps": EPS,
             "rope": {"rope_theta": THETA}, "max_positions": 4096, "vocab": VOCAB, "eos": VOCAB - 1,
             "tie_word_embeddings": TIED, "act": "silu",
             "hybrid": {"layer_types": layer_types, "linear_key_heads": NK, "linear_value_heads": NV,
                        "linear_head_dim": SDIM, "conv_kernel": CONVK, "rotary_dim": ROT}},
    "luts": {"tgt2": {"dtype": "UINT8", "shape": [256, 2], "src": "aux", "off": 0, "len": 512},
             "tgt4": {"dtype": "UINT8", "shape": [256, 4], "src": "aux", "off": 512, "len": 1024}},
    "tensors": tensors,
}

# aux = the two LUTs (byte-identical to ggufLuts / the committed aux files)
aux = np.zeros(512 + 1024, np.uint8)
for b in range(256):
    for j in range(8):
        bit = (b >> j) & 1
        aux[b * 2 + (j >> 2)] |= (3 if bit else 1) << (2 * (j % 4))
        aux[512 + b * 4 + (j >> 1)] |= (9 if bit else 7) << (4 * (j % 2))

if TV:
    # Hadamard description: one int8 sign vector per input width, in the aux file after the LUTs
    signs, parts, off = {}, [], aux.size
    for width in sorted(SIGNS):
        signs[str(width)] = {"dtype": "INT8", "shape": [width], "src": "aux", "off": off, "len": width}
        parts.append(SIGNS[width].astype(np.int8).view(np.uint8))
        off += width
    aux = np.concatenate([aux] + parts)
    manifest["arch"]["hadamard"] = {"version": TV["version"], "block_size": TV["block"], "signs": signs}
    if GROUPED:
        manifest["arch"]["hadamard"]["gdn_v_grouped"] = True

open(os.path.join(OUT, "data.bin"), "wb").write(bytes(data))
open(os.path.join(OUT, "aux.bin"), "wb").write(aux.tobytes())
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)

# --- golden via the numpy oracle on the SAME dequantized weights ---
C = qn.Qwen35Cfg(hidden=HID, n_layers=LAYERS, eps=EPS, n_heads=NH, n_kv_heads=NKV, head_dim=HDIM,
                 rot_dim=ROT, rope_theta=THETA, n_k_heads=NK, n_v_heads=NV, k_dim=SDIM, v_dim=SDIM, conv_kernel=CONVK)
ids = np.random.RandomState(1234).randint(0, VOCAB, 300).astype(np.int32)
# repeat="tile": the engine (and the real GGUF) group value heads [rep, n_key_heads], so value head
# h reads key/query head h%n_key ("tile"), not h//rep ("interleave", the HF-weight layout).
ck = qn.forward(W, C, ids, delta="recurrent", repeat="tile")
os.makedirs(os.path.join(OUT, "..", "..", "test-fixtures", f"forward-{NAME}"), exist_ok=True)
fx = os.path.abspath(os.path.join(OUT, "..", "..", "test-fixtures", f"forward-{NAME}"))
os.makedirs(fx, exist_ok=True)
ids.tofile(os.path.join(fx, "ids.i32.bin"))
ck["embed"].astype(np.float32).tofile(os.path.join(fx, "embed.bin"))
ck["layers"][0].astype(np.float32).tofile(os.path.join(fx, "layer0.bin"))
ck["finalnorm"].astype(np.float32).tofile(os.path.join(fx, "finalnorm.bin"))
ck["logits"].astype(np.float32).tofile(os.path.join(fx, "logits.bin"))
json.dump({"S": len(ids), "hidden": HID, "vocab": VOCAB, "ids": ids.tolist(),
           "argmax_last": int(ck["logits"][-1].argmax())},
          open(os.path.join(fx, "params.json"), "w"), indent=1)
print(f"{NAME}: {LAYERS} layers ({layer_types}) hidden={HID} vocab={VOCAB} rep={NV // NK}")
print(f"  data.bin={len(data)}B  manifest tensors={len(tensors)}  ids={ids.tolist()}")
print(f"  golden argmax(last)={int(ck['logits'][-1].argmax())}  logits |mean|={float(np.abs(ck['logits']).mean()):.4f}")
print(f"  wrote {OUT} + fixtures {fx}")
if not VARIANT:
    # the vision gate's fixtures: a synthetic tower in the mmproj format, and this model's logits
    # for a prompt with two pictures (see tools/synth_vision.py)
    import synth_vision
    synth_vision.write(OUT, W, C, qn, HID, VOCAB)
