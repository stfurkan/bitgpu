#!/usr/bin/env python3
"""numpy reference forward for a qwen35 (hybrid) bitgpu model, straight from its manifest.

Reads manifest.json + the aux file + the .gguf (memory-mapped), runs the clean-room forward in
tools/qwen35_numpy.py and, with --dump, writes the fixtures the GPU gates compare against
(ids / embed / layer0 / finalnorm / logits + params.json). Works for both families on this
architecture: the 1-bit Bonsai-27B layout and the Ternary-Bonsai-2 layout (Q2_0 / PQ2_0 /
PTQ1_0, Hadamard-rotated, dense F32 or BF16 decay projections).

    python tools/reference-qwen35.py --model <dir> --ids <ids.i32.bin | "1,2,3"> [--dump <fixture dir>]

A Hadamard-basis model is evaluated in the PLAIN basis: the file stores W_f and feeds it
H(D .* x), which equals (W_f H D) x, so every rotated matrix is unrotated to W_eff = W_f H D (and
the embedding rows to E_f H D) and the ordinary qwen35 math runs on those. The engine rotates
activations instead, so agreement checks its rotation, sign vectors, embedding inverse, tied head
and value-head regroup against an independent formulation. (tools/gen-synth-qwen35.py does the
same for the synthetic models.)

Memory: one layer's weights at a time (a 2B layer is ~230 MB as f32), the embedding rows of the
prompt only, and the head in row chunks - the 2B runs in about 2 GB.

Requires numpy.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_numpy as qn  # noqa: E402

PACK = {"q1_0": (128, 18), "q2_0": (64, 18), "pq2_0": (128, 34), "ptq1_0": (128, 28)}  # weights per scale, bytes per group


def sylv(B):
    """Normalized natural-order Sylvester matrix: H[r][c] = (-1)^popcount(r & c) / sqrt(B)."""
    H = np.ones((1, 1), np.float32)
    while H.shape[0] < B:
        H = np.block([[H, H], [H, -H]])
    return H / np.float32(np.sqrt(B))


class Model:
    def __init__(self, model_dir):
        self.m = json.load(open(os.path.join(model_dir, "manifest.json")))
        self.A = self.m["arch"]
        self.T = self.m["tensors"]
        self.data = np.memmap(os.path.join(model_dir, self.m["data_file"]), np.uint8, "r")
        self.aux = np.fromfile(os.path.join(model_dir, self.m["aux_file"]), np.uint8)
        hd = self.A.get("hadamard")
        self.H = sylv(hd["block_size"]) if hd else None
        self.signs = {int(w): self.aux[r["off"]:r["off"] + r["len"]].view(np.int8).astype(np.float32) for w, r in hd["signs"].items()} if hd else {}

    def region(self, t, row0=0, rows=None):
        N = t.get("N", t.get("rows"))
        K = t.get("K", t.get("cols"))
        G, blk = PACK[t["container"]]
        rows = N - row0 if rows is None else rows
        per_row = (K // G) * blk
        off = t["weight"]["off"] + row0 * per_row
        return np.asarray(self.data[off:off + rows * per_row]).reshape(rows, K // G, blk), K, G

    def packed(self, name, row0=0, rows=None, ids=None):
        """Dequantized fp32 rows of a packed tensor, as stored (W_f)."""
        t = self.T[name]
        if ids is not None:
            return np.concatenate([self.packed(name, int(i), 1) for i in ids])
        b, K, G = self.region(t, row0, rows)
        R = b.shape[0]
        c = t["container"]
        if c == "ptq1_0":   # qs[24], qh[2], f16 scale; trit n of a byte = ((byte * 3^n mod 256) * 3) >> 8 (ggml dequantize_row_ptq1_0)
            scales = np.ascontiguousarray(b[:, :, 26:]).view(np.float16).astype(np.float32).reshape(R, K // G)
            pw = np.array([1, 3, 9, 27, 81], np.uint16)
            tr = lambda by, n: (((by[..., None].astype(np.uint16) * pw[:n]) & 0xFF) * 3 >> 8).astype(np.float32)   # [.., bytes, n]
            a = tr(b[:, :, :16], 5).transpose(0, 1, 3, 2).reshape(R, K // G, 80)       # weight n*16 + m
            bq = tr(b[:, :, 16:24], 5).transpose(0, 1, 3, 2).reshape(R, K // G, 40)    # weight 80 + n*8 + m
            cq = tr(b[:, :, 24:26], 4).transpose(0, 1, 3, 2).reshape(R, K // G, 8)     # weight 120 + n*2 + h
            v = np.concatenate([a, bq, cq], -1) - 1.0
            return (v * scales[:, :, None]).reshape(R, K)
        scales = np.ascontiguousarray(b[:, :, :2]).view(np.float16).astype(np.float32).reshape(R, K // G)
        body = b[:, :, 2:]
        if c == "q1_0":     # sign bits, LSB first: 1 -> +scale, 0 -> -scale
            bits = np.unpackbits(body, axis=-1, bitorder="little").astype(np.float32)
            return ((bits * 2.0 - 1.0) * scales[:, :, None]).reshape(R, K)
        # q2_0 / pq2_0: 2-bit codes, weight j in bits (j & 3) * 2 of byte j >> 2, value (code - 1) * scale
        codes = np.stack([(body >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(R, K // G, G).astype(np.float32)
        return ((codes - 1.0) * scales[:, :, None]).reshape(R, K)

    def unrotate(self, Wf, K):
        B = self.H.shape[0]
        # one 2-D product: a stacked (rows, blocks, B) @ H runs as one small product per row
        return (Wf.reshape(-1, B) @ self.H).reshape(Wf.shape[0], K) * self.signs[K]

    def weight(self, name, regroup=None, **kw):
        """The effective plain-basis weight of a projection: dense, packed, or packed + unrotated."""
        t = self.T[name]
        if t["kind"] == "f32":
            return self.dense(name).reshape(t["N"], t["K"])
        W = self.packed(name, **kw)
        if t.get("hadamard") not in ("input", "inverse"):
            return W
        W = self.unrotate(W, t["K"])
        if regroup:   # the engine permutes this input tiled -> grouped first: y = A . P x, (P x)[g] = x[t(g)]
            hd, nk, rep = regroup
            h, r, k = np.meshgrid(np.arange(hd), np.arange(rep), np.arange(nk), indexing="ij")
            out = np.empty_like(W)
            out[:, (h + hd * (k + nk * r)).ravel()] = W[:, (h + hd * (r + rep * k)).ravel()]
            W = out
        return W

    def dense(self, name):
        r = self.T[name]["weight"]
        raw = np.asarray(self.data[r["off"]:r["off"] + r["len"]])
        if r["dtype"] == "BFLOAT16":   # the high half of the f32 with the same value
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return raw.view(np.float32).copy()

    def norm(self, name):
        """Plain RMSNorm weights: the GGUF bakes the +1, qwen35_numpy.rmsnorm re-applies it."""
        return self.dense(name) - 1.0

    def layer(self, li):
        A, hy = self.A, self.A["hybrid"]
        p = f"layers.{li}."
        d = {"in_ln": self.norm(p + "input_layernorm"), "post_ln": self.norm(p + "post_attention_layernorm"),
             "gate": self.weight(p + "mlp.gate_proj"), "up": self.weight(p + "mlp.up_proj"), "down": self.weight(p + "mlp.down_proj")}
        if hy["layer_types"][li] == "full":
            d.update(type="full_attention", q=self.weight(p + "attn.q_proj"), k=self.weight(p + "attn.k_proj"), v=self.weight(p + "attn.v_proj"),
                     o=self.weight(p + "attn.o_proj"), qn=self.norm(p + "attn.q_norm"), kn=self.norm(p + "attn.k_norm"))
        else:
            nk, nv, sd, ck = hy["linear_key_heads"], hy["linear_value_heads"], hy["linear_head_dim"], hy["conv_kernel"]
            cdim = sd * nk * 2 + sd * nv
            grouped = A.get("hadamard", {}).get("gdn_v_grouped") and nv != nk
            d.update(type="linear_attention", qkv=self.weight(p + "linear.in_qkv"), z=self.weight(p + "linear.z"),
                     pa=self.weight(p + "linear.a"), pb=self.weight(p + "linear.b"),
                     conv=self.dense(p + "linear.conv1d").reshape(cdim, ck)[:, None, :],
                     Alog=self.dense(p + "linear.A_log"), dt=self.dense(p + "linear.dt_bias"), gn=self.dense(p + "linear.norm"),
                     out=self.weight(p + "linear.out_proj", regroup=(sd, nk, nv // nk) if grouped else None))
        return d


def forward(M, ids, log=print):
    A, hy = M.A, M.A["hybrid"]
    C = qn.Qwen35Cfg(hidden=A["hidden"], n_layers=A["layers"], eps=A["rms_eps"], n_heads=A["heads"], n_kv_heads=A["kv_heads"], head_dim=A["head_dim"],
                     rot_dim=hy["rotary_dim"], rope_theta=A["rope"]["rope_theta"], n_k_heads=hy["linear_key_heads"], n_v_heads=hy["linear_value_heads"],
                     k_dim=hy["linear_head_dim"], v_dim=hy["linear_head_dim"], conv_kernel=hy["conv_kernel"])
    S = len(ids)
    cos, sin = qn._rope_tables(C, S)
    h = M.weight("embed_tokens", ids=ids).astype(np.float32)   # rows only: E_eff[ids] = (E_f[ids] H) D
    ck = {"embed": h.copy()}
    for li in range(A["layers"]):
        d = M.layer(li)
        x = qn.rmsnorm(h, d["in_ln"], C.eps)
        # value heads are stored tiled ([rep, key heads]): value head h reads key/query head h % key heads
        mix = qn._full_attention(x, d, C, cos, sin) if d["type"] == "full_attention" else qn._linear_attention(x, d, C, "recurrent", "tile")
        h = h + mix
        x = qn.rmsnorm(h, d["post_ln"], C.eps)
        h = h + (qn._silu(x @ d["gate"].T) * (x @ d["up"].T)) @ d["down"].T
        if li == 0:
            ck["layer0"] = h.copy()
        log(f"  layer {li:2d} ({hy['layer_types'][li]:6s}) |h| mean {float(np.abs(h).mean()):.4f}")
        del d
    h = qn.rmsnorm(h, M.norm(f"layers.{A['layers']}.final_norm_layernorm"), C.eps)
    ck["finalnorm"] = h.copy()
    V = A["vocab"]
    logits = np.empty((S, V), np.float32)
    for r0 in range(0, V, 8192):   # the head in row chunks (248k x hidden as f32 does not fit beside a layer)
        n = min(8192, V - r0)
        logits[:, r0:r0 + n] = h @ M.weight("lm_head", row0=r0, rows=n).T
    ck["logits"] = logits
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dir with manifest.json, the aux file and the .gguf")
    ap.add_argument("--ids", required=True, help="an ids.i32.bin file, or comma-separated token ids")
    ap.add_argument("--dump", default=None, help="write fixtures here (ids / embed / layer0 / finalnorm / logits / params.json)")
    ap.add_argument("--logit-rows", type=int, default=0, help="keep only the logits of the last N prompt positions in the fixture (0 = all); "
                    "a 248k vocabulary is 1 MB per position, and finalnorm already covers every position before the head")
    args = ap.parse_args()
    ids = np.fromfile(args.ids, np.int32) if os.path.exists(args.ids) else np.array([int(x) for x in args.ids.split(",")], np.int32)
    M = Model(args.model)
    print(f"{M.m['data_file']}: {M.A['layers']} layers, hidden {M.A['hidden']}, vocab {M.A['vocab']}, container {M.T['embed_tokens']['container']}"
          f"{', Hadamard v%d block %d' % (M.A['hadamard']['version'], M.A['hadamard']['block_size']) if M.A.get('hadamard') else ''}; {len(ids)} tokens")
    ck = forward(M, ids)
    top = np.argsort(-ck["logits"][-1])[:5]
    print("argmax(last) =", int(top[0]), "| top-5:", [(int(i), round(float(ck["logits"][-1][i]), 3)) for i in top])
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        ids.astype(np.int32).tofile(os.path.join(args.dump, "ids.i32.bin"))
        rows = args.logit_rows or len(ids)
        ck["logits"] = ck["logits"][-rows:]
        for k in ("embed", "layer0", "finalnorm", "logits"):
            ck[k].astype(np.float32).tofile(os.path.join(args.dump, f"{k}.bin"))
        pj = os.path.join(args.dump, "params.json")
        prev = json.load(open(pj)) if os.path.exists(pj) else {}
        params = {"S": int(len(ids)), "hidden": M.A["hidden"], "vocab": M.A["vocab"], "ids": [int(i) for i in ids], "argmax_last": int(top[0]), "logit_rows": int(rows)}
        for k in ("known_good", "known_good_source", "prompt"):   # the greedy continuation is recorded separately (llama.cpp)
            if prev.get("ids") == params["ids"] and k in prev:
                params[k] = prev[k]
        json.dump(params, open(pj, "w"), indent=1)
        print("wrote fixtures to", args.dump)


if __name__ == "__main__":
    main()
