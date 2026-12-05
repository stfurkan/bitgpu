#!/usr/bin/env python3
"""Generate the bit-exact forward fixture for the REAL Bonsai-27B (hybrid qwen3_5).

The dense 1.7B/4B/8B are held to a bit-exact forward fixture; the real 27B has none yet (the
live gate, npm run test:27b, is behavioural). This produces that fixture - the same layout the
dense gate reads (ids / embed / layer0 / finalnorm / logits) - by dequantizing the 27B manifest and running the clean-room hybrid numpy oracle
(tools/qwen35_numpy.forward), exactly as tools/gen-synth-qwen35.py does for the synthetic twin, but
sourcing real dequantized weights instead of random ones. The dequant reader is copied verbatim
from tools/reference.py (the authoritative producer of the shipped manifests).

CPU / numpy ONLY - no GPU. It needs RAM, not a GPU: the lm_head dequant is a ~5 GB fp32 array
(vocab 248320 x hidden 5120), so run it on a box with >= ~16-24 GB RAM (a laptop with 8 GB will
thrash / OOM - that is the same reason the model itself can't run here). On Modal, a plain CPU
function with `memory=32768` is plenty; no A100 needed (contrast tools/dump-27b-ref-modal.py, which
runs the full-precision transformers cross-check on a GPU).

    python tools/gen-27b-fixture.py --model models/bonsai-27b-gguf \
                                    --dump test-fixtures/forward-27b-gguf [--seq 96] [--ids <file>]

No engine gate consumes the fixture yet: wiring a forward-27b-gguf check into the web harness is
the remaining half. When it lands, record the engine's own greedy continuation in the fixture's
params.json as "known_good" (a regression anchor, like the dense sets) - a Q1_0 argmax will not
match bf16 transformers, so the forward taps are the independent oracle, not the token ids.

Requires: numpy + tools/qwen35_numpy (pure Python; no transformers/torch).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_numpy as qn  # noqa: E402

NP_DT = {"FLOAT": np.float32, "FLOAT16": np.float16, "UINT8": np.uint8, "INT64": np.int64, "INT32": np.int32}


class RowTable:
    """A [vocab, hidden] embedding stand-in that only holds the prompt's rows, so the full ~5 GB
    embedding table is never materialized. qwen35_numpy.forward indexes it once as W["embed"][ids]."""

    def __init__(self, ids, rows):
        self._d = {int(i): rows[j] for j, i in enumerate(np.asarray(ids).ravel())}

    def __getitem__(self, idx):
        return np.stack([self._d[int(i)] for i in np.asarray(idx).ravel()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the 27B manifest dir (models/bonsai-27b-gguf)")
    ap.add_argument("--dump", required=True, help="fixture out dir (test-fixtures/forward-27b-gguf)")
    ap.add_argument("--seq", type=int, default=96, help="prompt length when --ids is not given")
    ap.add_argument("--ids", default=None, help="prompt ids (.i32.bin or .npy); else a seeded in-vocab prompt")
    args = ap.parse_args()

    work = args.model
    M = json.load(open(f"{work}/manifest.json"))
    A = M["arch"]
    Hy = A["hybrid"]
    data = open(f"{work}/{M['data_file']}", "rb")
    aux = open(f"{work}/{M['aux_file']}", "rb").read()
    T = M["tensors"]

    # --- dequant reader: copied verbatim from tools/reference.py (the authoritative producer) ---
    def raw(ref: dict) -> np.ndarray:
        if ref["src"] == "aux":
            b = aux[ref["off"]:ref["off"] + ref["len"]]
        else:
            data.seek(ref["off"])
            b = data.read(ref["len"])
        return np.frombuffer(b, NP_DT[ref["dtype"]])

    tgt = {"tgt2": raw(M["luts"]["tgt2"]).reshape(256, 2), "tgt4": raw(M["luts"]["tgt4"]).reshape(256, 4)}

    def unpack(packed: np.ndarray, lut_name: str, bits: int) -> np.ndarray:
        per = 8 // bits
        exp = tgt[lut_name][packed].reshape(packed.shape[0], -1)
        out = np.empty((exp.shape[0], exp.shape[1] * per), np.uint8)
        for k in range(per):
            out[:, k::per] = (exp >> (bits * k)) & ((1 << bits) - 1)
        return out

    def dequant(name: str, rows: np.ndarray | None = None) -> np.ndarray:
        t = T[name]
        N = t.get("N") or t["rows"]
        K = t.get("K") or t["cols"]
        bits, lut = t["bits"], t["lut"]
        nb = K // 128
        bidx = np.arange(K) // 128
        if t.get("container") == "q1_0":
            r = t["weight"]
            data.seek(r["off"])
            blocks = np.frombuffer(data.read(N * nb * 18), np.uint8).reshape(N * nb, 18)
            wq = blocks[:, 2:].reshape(N, K // 8)
            scales = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(N, nb)
            if rows is not None:
                wq, scales = wq[rows], scales[rows]
            codes = unpack(wq, lut, bits)
            return (codes.astype(np.float32) - ((1 << bits) >> 1)) * scales[:, bidx]
        wq = raw(t["weight"]).reshape(N, K // 8)
        scales = raw(t["scales"]).astype(np.float32).reshape(N, K // 128)
        zpw = raw(t["zp"])
        per = 8 // bits
        zpw = zpw.reshape(N, nb // per)
        if rows is not None:
            wq, scales, zpw = wq[rows], scales[rows], zpw[rows]
        codes = unpack(wq, lut, bits)
        zp = np.empty((wq.shape[0], nb), np.float32)
        for b in range(nb):
            zp[:, b] = (zpw[:, b // per] >> (bits * (b % per))) & ((1 << bits) - 1)
        return (codes.astype(np.float32) - zp[:, bidx]) * scales[:, bidx]

    # Plain RMSNorm weights ship with the +1 baked (GGUF); qwen35_numpy.rmsnorm re-applies (1+w), so
    # the oracle needs the raw 0-centred weight. gn/conv/A_log/dt ship raw (used directly). See
    # tools/gen-synth-qwen35.py add_norm/add_f32 - this mirrors that split exactly.
    def stored(name: str) -> np.ndarray:
        return raw(T[name]["weight"]).astype(np.float32)

    def norm_raw(name: str) -> np.ndarray:
        return stored(name) - 1.0

    # --- prompt ids ---
    if args.ids:
        ids = (np.fromfile(args.ids, np.int32) if args.ids.endswith(".bin") else np.load(args.ids)).astype(np.int64)
    else:
        ids = np.random.RandomState(1234).randint(0, A["vocab"], args.seq).astype(np.int64)
    S = len(ids)
    print(f"27B fixture: S={S} ids[:8]={ids[:8].tolist()} (lm_head dequant ~5 GB; be patient)", flush=True)

    # --- build the weight dict qwen35_numpy.forward expects (mirrors gen-synth-qwen35.py) ---
    L = A["layers"]
    key_dim = Hy["linear_key_heads"] * Hy["linear_head_dim"]
    val_dim = Hy["linear_value_heads"] * Hy["linear_head_dim"]
    convdim = 2 * key_dim + val_dim
    convk = Hy["conv_kernel"]

    W = {"layers": []}
    W["embed"] = RowTable(ids, dequant("embed_tokens", rows=ids))  # only the prompt's rows
    for li, lt in enumerate(Hy["layer_types"]):
        full = lt != "linear"
        d = {"type": "full_attention" if full else "linear_attention"}
        d["in_ln"] = norm_raw(f"layers.{li}.input_layernorm")
        d["post_ln"] = norm_raw(f"layers.{li}.post_attention_layernorm")
        d["gate"] = dequant(f"layers.{li}.mlp.gate_proj")
        d["up"] = dequant(f"layers.{li}.mlp.up_proj")
        d["down"] = dequant(f"layers.{li}.mlp.down_proj")
        if full:
            d["q"] = dequant(f"layers.{li}.attn.q_proj")   # doubled (query|gate)
            d["k"] = dequant(f"layers.{li}.attn.k_proj")
            d["v"] = dequant(f"layers.{li}.attn.v_proj")
            d["o"] = dequant(f"layers.{li}.attn.o_proj")
            d["qn"] = norm_raw(f"layers.{li}.attn.q_norm")
            d["kn"] = norm_raw(f"layers.{li}.attn.k_norm")
        else:
            d["qkv"] = dequant(f"layers.{li}.linear.in_qkv")
            d["z"] = dequant(f"layers.{li}.linear.z")
            d["pb"] = dequant(f"layers.{li}.linear.b")
            d["pa"] = dequant(f"layers.{li}.linear.a")
            conv = stored(f"layers.{li}.linear.conv1d")
            assert conv.size == convdim * convk, f"conv1d size {conv.size} != {convdim}*{convk}"
            d["conv"] = conv.reshape(convdim, convk)[:, None, :]     # [C,1,K]
            d["Alog"] = stored(f"layers.{li}.linear.A_log")         # already -exp(A_log) in the GGUF
            d["dt"] = stored(f"layers.{li}.linear.dt_bias")
            d["gn"] = stored(f"layers.{li}.linear.norm")            # raw (no +1)
            d["out"] = dequant(f"layers.{li}.linear.out_proj")
        W["layers"].append(d)
        print(f"  layer {li:2d}/{L} ({'full' if full else 'linear'}) dequantized", flush=True)
    W["final_norm"] = norm_raw(f"layers.{L}.final_norm_layernorm")
    W["lm_head"] = dequant("lm_head")
    print("  lm_head dequantized; running the numpy forward ...", flush=True)

    # k_dim == v_dim == linear_head_dim for this arch. repeat="tile" = GGUF/bitgpu value-head layout;
    # delta="recurrent" matches the engine decode path (== the synth fixture's recipe).
    C = qn.Qwen35Cfg(
        hidden=A["hidden"], n_layers=L, eps=A["rms_eps"],
        n_heads=A["heads"], n_kv_heads=A["kv_heads"], head_dim=A["head_dim"],
        rot_dim=Hy["rotary_dim"], rope_theta=A["rope"]["rope_theta"],
        n_k_heads=Hy["linear_key_heads"], n_v_heads=Hy["linear_value_heads"],
        k_dim=Hy["linear_head_dim"], v_dim=Hy["linear_head_dim"], conv_kernel=convk,
    )
    ck = qn.forward(W, C, ids, delta="recurrent", repeat="tile")

    # --- dump the fixture (same layout the dense gate reads) ---
    out = args.dump
    os.makedirs(out, exist_ok=True)
    ids.astype(np.int32).tofile(f"{out}/ids.i32.bin")
    ck["embed"].astype(np.float32).tofile(f"{out}/embed.bin")
    ck["layers"][0].astype(np.float32).tofile(f"{out}/layer0.bin")
    ck["finalnorm"].astype(np.float32).tofile(f"{out}/finalnorm.bin")
    ck["logits"].astype(np.float32).tofile(f"{out}/logits.bin")
    params = {"S": int(S), "hidden": A["hidden"], "vocab": A["vocab"], "ids": [int(i) for i in ids]}
    try:  # preserve a previously recorded known_good (don't silently strip the regression anchor)
        params["known_good"] = json.load(open(f"{out}/params.json"))["known_good"]
    except (FileNotFoundError, KeyError):
        print("NOTE: no known_good yet - record the engine's greedy continuation once a gate consumes this fixture")
    json.dump(params, open(f"{out}/params.json", "w"), indent=1)

    last = ck["logits"][-1]
    print(f"wrote {out}  S={S} argmax(last)={int(last.argmax())}  logits[{ck['logits'].shape}]", flush=True)


if __name__ == "__main__":
    main()
