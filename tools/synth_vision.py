"""Weight-free vision fixtures for the CI gate (scripts/verify-vision.mjs).

Called by tools/gen-synth-qwen35.py for the base synthetic model. Writes

  examples/model-synth-qwen35/mmproj-synth.gguf   a tiny random Qwen3-VL tower in the real file
      format: Q8_0 matrices, an F16 `ffn_down` whose rows are not a multiple of 32 (the layout of
      the 9B / 27B towers), F32 norms, patch kernels and position table
  test-fixtures/vision-synth/                     raw pictures, what Pillow resizes them to, the
      embeddings tools/vision_numpy.py computes from the file, the size rule on a list of
      picture sizes, and the language model's logits for a prompt with two pictures in it
      (tools/qwen35_numpy.py with the rows injected and multi-axis positions)
"""
import json
import os
import struct

import numpy as np
from PIL import Image

import vision_numpy as vn

# heads of 72 values and a 72-wide ffn: the 9B / 27B layout (vit_flash with 144 threads, an
# `ffn_up` whose width is not a multiple of 32, an F16 `ffn_down` whose rows are not either)
C, HEADS, BLOCKS, FFN, PATCH, SIDE = 288, 4, 2, 72, 16, 6
T_F32, T_F16, T_Q8_0 = 0, 1, 8


def _q8(a):
    blk = a.reshape(-1, 32)
    d = np.abs(blk).max(1) / 127.0
    d16 = d.astype("<f2")
    q = np.where(d16[:, None] > 0, np.rint(blk / np.where(d16 > 0, d16.astype(np.float64), 1)[:, None]), 0).clip(-127, 127).astype(np.int8)
    out = np.zeros(len(blk), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    out["d"], out["q"] = d16, q
    return out.tobytes()


def write_gguf(path, meta, tensors):
    """tensors: [(name, ndarray shaped [dims reversed], type)]"""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(v):
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, list):
            et = 7 if isinstance(v[0], bool) else 6
            return struct.pack("<IIQ", 9, et, len(v)) + b"".join(struct.pack("<?" if et == 7 else "<f", x) for x in v)
        raise TypeError(v)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        head += s(k) + val(v)
    blobs, off = [], 0
    for name, arr, ty in tensors:
        raw = arr.astype("<f4").tobytes() if ty == T_F32 else arr.astype("<f2").tobytes() if ty == T_F16 else _q8(arr.astype(np.float64))
        dims = list(arr.shape[::-1])
        head += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, off)
        pad = (-len(raw)) % 32
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    head += b"\0" * ((-len(head)) % 32)
    open(path, "wb").write(head + b"".join(blobs))


def write(model_dir, W, cfg, qn, hidden, vocab):
    rs = np.random.RandomState(4242)
    fx = os.path.abspath(os.path.join(model_dir, "..", "..", "test-fixtures", "vision-synth"))
    os.makedirs(fx, exist_ok=True)
    meta = {
        "general.architecture": "clip", "general.type": "mmproj", "clip.has_vision_encoder": True,
        "clip.vision.projection_dim": hidden, "clip.vision.image_size": SIDE * PATCH, "clip.vision.patch_size": PATCH,
        "clip.vision.embedding_length": C, "clip.vision.feed_forward_length": FFN, "clip.vision.block_count": BLOCKS,
        "clip.vision.attention.head_count": HEADS, "clip.vision.image_mean": [0.5, 0.5, 0.5], "clip.vision.image_std": [0.5, 0.5, 0.5],
        "clip.projector_type": "qwen3vl_merger", "clip.use_gelu": True, "clip.vision.spatial_merge_size": 2,
        "clip.vision.attention.layer_norm_epsilon": 1e-6, "clip.vision.is_deepstack_layers": [False] * BLOCKS,
    }
    r = lambda *shape, sc=1.0: (rs.randn(*shape) * sc).astype(np.float32)
    k = (64 / C) ** 0.5  # the weight scales were set for a width of 64: keep the activations' size
    ts = []
    for i in range(BLOCKS):
        p = f"v.blk.{i}."
        ts += [(p + "attn_qkv.weight", r(3 * C, C, sc=0.12 * k), T_Q8_0), (p + "attn_qkv.bias", r(3 * C, sc=0.1), T_F32),
               (p + "attn_out.weight", r(C, C, sc=0.12 * k), T_Q8_0), (p + "attn_out.bias", r(C, sc=0.1), T_F32),
               (p + "ffn_up.weight", r(FFN, C, sc=0.12 * k), T_Q8_0), (p + "ffn_up.bias", r(FFN, sc=0.1), T_F32),
               (p + "ffn_down.weight", r(C, FFN, sc=0.12), T_F16), (p + "ffn_down.bias", r(C, sc=0.1), T_F32),
               (p + "ln1.weight", 1 + r(C, sc=0.1), T_F32), (p + "ln1.bias", r(C, sc=0.1), T_F32),
               (p + "ln2.weight", 1 + r(C, sc=0.1), T_F32), (p + "ln2.bias", r(C, sc=0.1), T_F32)]
    ts += [("mm.0.weight", r(4 * C, 4 * C, sc=0.06 * k), T_Q8_0), ("mm.0.bias", r(4 * C, sc=0.1), T_F32),
           ("mm.2.weight", r(hidden, 4 * C, sc=0.06 * k), T_Q8_0), ("mm.2.bias", r(hidden, sc=0.1), T_F32),
           ("v.post_ln.weight", 1 + r(C, sc=0.1), T_F32), ("v.post_ln.bias", r(C, sc=0.1), T_F32),
           ("v.patch_embd.bias", r(C, sc=0.1), T_F32), ("v.patch_embd.weight", r(C, 3, PATCH, PATCH, sc=0.03), T_F32),
           ("v.patch_embd.weight.1", r(C, 3, PATCH, PATCH, sc=0.03), T_F32), ("v.position_embd.weight", r(SIDE * SIDE, C, sc=0.3), T_F32)]
    path = os.path.join(model_dir, "mmproj-synth.gguf")
    write_gguf(path, meta, ts)
    vmeta, VW = vn.read_gguf(path)  # the embeddings come from the file as written (quantized)

    align = PATCH * 2
    images = []
    embs = {}
    # a: a grid other than the stored one (position table resized), no pixel resize;
    # b: an odd size (Pillow resize); c: the stored grid exactly
    for name, (w, h) in {"a": (96, 64), "b": (150, 97), "c": (96, 96)}.items():
        # smooth noise: a small random picture scaled up, so the resize has something to filter
        raw = np.asarray(Image.fromarray(rs.randint(0, 256, (max(2, h // 7), max(2, w // 7), 3)).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.uint8)
        tw, th = vn.target_size(w, h, align, 8 * align * align, 2116 * align * align)
        im = Image.fromarray(raw)
        res = np.asarray(vn.resize_bicubic(im, tw, th), np.uint8)
        emb, (nx, ny) = vn.forward(vmeta, VW, res)
        open(os.path.join(fx, f"{name}.raw"), "wb").write(struct.pack("<II", w, h) + raw.tobytes())
        open(os.path.join(fx, f"{name}.rgb"), "wb").write(struct.pack("<II", tw, th) + res.tobytes())
        open(os.path.join(fx, f"{name}.emb"), "wb").write(struct.pack("<ii", *emb.shape) + emb.astype("<f4").tobytes())
        images.append({"name": name, "w": w, "h": h, "tw": tw, "th": th, "nx": nx, "ny": ny})
        embs[name] = (emb.astype(np.float32), nx, ny)

    # the size rule on its own, including both pixel limits
    sizes = []
    for (w, h, lo, hi) in [(640, 480, 8, 2116), (1024, 768, 8, 2116), (4000, 3000, 8, 2116), (3000, 4000, 8, 256), (17, 9, 8, 2116), (48, 48, 8, 2116),
                           (333, 500, 8, 2116), (1920, 1080, 8, 2116), (1920, 1080, 1024, 4096), (100, 3000, 8, 2116), (1, 1, 8, 2116), (720, 1280, 64, 300)]:
        sizes.append([w, h, lo, hi, *vn.target_size(w, h, align, lo * align * align, hi * align * align)])

    # a prompt with two pictures: text, picture a, text, picture b, text
    pad = 7
    tok = lambda n: rs.randint(8, vocab, n).tolist()
    ids, pos, embeds, p = [], [], [], 0
    for part in [tok(5), "a", tok(3), "b", tok(4)]:
        if isinstance(part, list):
            for t in part:
                ids.append(t)
                pos.append((p, p, p))
                p += 1
            continue
        emb, nx, ny = embs[part]
        embeds.append({"at": len(ids), "image": part})
        for i in range(nx * ny):
            ids.append(pad)
            pos.append((p, p + i // nx, p + i % nx))
        p += max(nx, ny)
    ck = qn.forward(W, cfg, ids, delta="recurrent", repeat="tile", embeds=[(e["at"], embs[e["image"]][0]) for e in embeds], pos3=pos)
    ck["logits"][-1].astype("<f4").tofile(os.path.join(fx, "logits-last.bin"))
    json.dump({"images": images, "sizes": sizes, "align": align, "ids": ids, "embeds": embeds, "positions_after": p,
               "argmax_last": int(ck["logits"][-1].argmax()), "hidden": hidden, "vocab": vocab},
              open(os.path.join(fx, "params.json"), "w"), indent=1)
    print(f"  vision: {path} ({os.path.getsize(path)} B), fixtures {fx}: {[(i['name'], i['nx'], i['ny']) for i in images]}, prompt of {len(ids)} rows over {p} positions")
