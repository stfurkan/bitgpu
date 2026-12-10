"""The vision tower of a Qwen3-VL mmproj GGUF (the Bonsai 2 / 27B vision files) in numpy.

An independent statement of what bitgpu/vision computes: the weights are read straight from the
GGUF (Q8_0, F16 and F32 tensors) and the forward pass is plain float64 matrix algebra, with no
code shared with the WGSL kernels or the TypeScript around them. tools/reference-vision.py
drives it; tools/gen-synth-vision.py writes a small random file in the same format for CI.

The algorithm is llama.cpp's for this projector (tools/mtmd/models/qwen3vl.cpp):
  size rule + Pillow bicubic  ->  patches in 2x2-block order, conv kernels summed  ->
  + bias + position table (bilinear, aligned corners)  ->  pre-LN blocks with a 2D RoPE on q, k,
  tanh-form GELU  ->  post LN  ->  four patches joined  ->  mm.0, GELU, mm.2
"""
import math
import struct

import numpy as np

T_F32, T_F16, T_Q8_0, T_BF16 = 0, 1, 8, 30


def read_gguf(path):
    """-> (meta dict, {name: ndarray float32, shaped [dims reversed]})"""
    f = open(path, "rb")
    data = f.read()
    f.close()
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0]

    def rstr():
        nonlocal pos
        n = rd("Q")
        s = data[pos:pos + n].decode("utf-8")
        pos += n
        return s

    SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [rval(et) for _ in range(n)]
        return rd(SC[t])

    assert data[:4] == b"GGUF"
    pos = 4
    assert rd("I") == 3
    nt, nkv = rd("Q"), rd("Q")
    meta = {}
    for _ in range(nkv):
        k = rstr()
        meta[k] = rval(rd("I"))
    infos = []
    for _ in range(nt):
        name = rstr()
        dims = [rd("Q") for _ in range(rd("I"))]
        infos.append((name, dims, rd("I"), rd("Q")))
    align = meta.get("general.alignment", 32)
    start = (pos + align - 1) // align * align
    out = {}
    for name, dims, ty, off in infos:
        n = int(np.prod(dims))
        o = start + off
        if ty == T_F32:
            a = np.frombuffer(data, "<f4", n, o)
        elif ty == T_F16:
            a = np.frombuffer(data, "<f2", n, o).astype(np.float32)
        elif ty == T_Q8_0:
            blk = np.frombuffer(data, np.dtype([("d", "<f2"), ("q", "i1", 32)]), n // 32, o)
            a = (blk["d"].astype(np.float32)[:, None] * blk["q"].astype(np.float32)).reshape(-1)
        else:
            raise ValueError(f"{name}: GGUF type {ty} not handled")
        out[name] = a.reshape(dims[::-1])  # GGUF lists the fastest dimension first
    return meta, out


def target_size(width, height, align, min_px, max_px):
    f = np.float32

    def half_even(q):
        return int(np.rint(q))

    w = max(align, half_even(f(width) / f(align)) * align)
    h = max(align, half_even(f(height) / f(align)) * align)
    if max_px > 0 and h * w > max_px:
        beta = np.sqrt(f(height) * f(width) / f(max_px), dtype=f)
        h = max(align, int(math.floor(f(height) / beta / f(align))) * align)
        w = max(align, int(math.floor(f(width) / beta / f(align))) * align)
    elif min_px > 0 and h * w < min_px:
        beta = np.sqrt(f(min_px) / (f(height) * f(width)), dtype=f)
        h = int(math.ceil(f(height) * beta / f(align))) * align
        w = int(math.ceil(f(width) * beta / f(align))) * align
    return w, h


def resize_bicubic(im, tw, th):
    """Pillow's antialiased bicubic resize with the horizontal pass first, then the vertical one
    (each on 8-bit values): the order llama.cpp's port of it has, and Pillow itself up to 12.
    Pillow 13 picks the order per picture, so the two passes are asked for one at a time here."""
    from PIL import Image
    if im.width != tw:
        im = im.resize((tw, im.height), Image.BICUBIC)
    if im.height != th:
        im = im.resize((tw, th), Image.BICUBIC)
    return im


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))


def layer_norm(x, g, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def forward(meta, W, rgb, taps=None, rows=None):
    """rgb: uint8 [H, W, 3] already at its target size -> [tokens, proj] float64, (nx, ny)

    The attention takes `rows` query rows at a time (default: as many as keep the float64
    scores [heads, rows, T] under 256 MB), so memory stays bounded at the token ceiling, where
    the whole [heads, T, T] matrix would be 8.5 GB. Each row's softmax and weighted sum are the
    same with any block size."""
    C = meta["clip.vision.embedding_length"]
    H = meta["clip.vision.attention.head_count"]
    L = meta["clip.vision.block_count"]
    P = meta["clip.vision.patch_size"]
    eps = meta["clip.vision.attention.layer_norm_epsilon"]
    mean = np.array(meta["clip.vision.image_mean"], np.float32)
    std = np.array(meta["clip.vision.image_std"], np.float32)
    ih, iw, _ = rgb.shape
    gw, gh = iw // P, ih // P
    D = C // H
    g = lambda k: W[k].astype(np.float64)
    x = ((rgb.astype(np.float32) / np.float32(255) - mean) / std).astype(np.float64)  # [H, W, 3]
    # patch sequence: 2x2 blocks row by row, patches row by row inside a block
    order = [(tx * 2 + dx, ty * 2 + dy) for ty in range(gh // 2) for tx in range(gw // 2) for dy in range(2) for dx in range(2)]
    kern = g("v.patch_embd.weight") + g("v.patch_embd.weight.1")  # [C, 3, P, P]
    pos = g("v.position_embd.weight")  # [side*side, C]
    side = int(round(math.sqrt(pos.shape[0])))
    pos = pos.reshape(side, side, C)  # [y, x, C]
    if (gw, gh) != (side, side):
        sx = (gw - 1) / (side - 1) if gw > 1 else gw / side
        sy = (gh - 1) / (side - 1) if gh > 1 else gh / side
        res = np.zeros((gh, gw, C))
        for yy in range(gh):
            fy = np.float32(yy) / np.float32(sy)
            y0 = int(min(max(math.floor(fy), 0), side - 1)); y1 = int(min(max(math.floor(fy) + 1, 0), side - 1))
            dy = float(min(max(fy - y0, 0), 1))
            for xx in range(gw):
                fx = np.float32(xx) / np.float32(sx)
                x0 = int(min(max(math.floor(fx), 0), side - 1)); x1 = int(min(max(math.floor(fx) + 1, 0), side - 1))
                dx = float(min(max(fx - x0, 0), 1))
                res[yy, xx] = pos[y0, x0] * (1 - dx) * (1 - dy) + pos[y0, x1] * dx * (1 - dy) + pos[y1, x0] * (1 - dx) * dy + pos[y1, x1] * dx * dy
        pos = res
    T = gw * gh
    h = np.zeros((T, C))
    for i, (px, py) in enumerate(order):
        patch = x[py * P:(py + 1) * P, px * P:(px + 1) * P, :].transpose(2, 0, 1)  # [3, P, P]
        h[i] = np.tensordot(kern, patch, 3) + g("v.patch_embd.bias") + pos[py, px]
    if taps is not None:
        taps["embed"] = h.copy()
    # 2D RoPE angles: D/2 pairs (i, i + D/2); first half of the pairs by line, second by column
    n = D // 2
    inv = np.float32(10000.0) ** (-2.0 * np.arange(n // 2, dtype=np.float32) / np.float32(n))
    ang = np.zeros((T, n))
    for i, (px, py) in enumerate(order):
        ang[i, :n // 2] = py * inv
        ang[i, n // 2:] = px * inv
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    if rows is None:
        rows = max(1, (256 << 20) // (H * T * 8))

    def rope(v):  # [T, H, D]
        a, b = v[..., :n], v[..., n:]
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

    for l in range(L):
        p = f"v.blk.{l}."
        y = layer_norm(h, g(p + "ln1.weight"), g(p + "ln1.bias"), eps)
        qkv = y @ g(p + "attn_qkv.weight").T + g(p + "attn_qkv.bias")
        q, k, v = (qkv[:, i * C:(i + 1) * C].reshape(T, H, D) for i in range(3))
        q, k = rope(q), rope(k)
        qh, kh, vh = (a.transpose(1, 0, 2) for a in (q, k, v))  # [H, T, D]
        ov = np.empty((H, T, D))
        for r0 in range(0, T, rows):  # a block of query rows at a time: [H, rows, T] scores
            att = qh[:, r0:r0 + rows] @ kh.transpose(0, 2, 1) / math.sqrt(D)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            ov[:, r0:r0 + rows] = att @ vh
        o = ov.transpose(1, 0, 2).reshape(T, C)
        h = h + o @ g(p + "attn_out.weight").T + g(p + "attn_out.bias")
        y = layer_norm(h, g(p + "ln2.weight"), g(p + "ln2.bias"), eps)
        y = gelu(y @ g(p + "ffn_up.weight").T + g(p + "ffn_up.bias"))
        h = h + y @ g(p + "ffn_down.weight").T + g(p + "ffn_down.bias")
        if taps is not None and l == 0:
            taps["layer0"] = h.copy()
    h = layer_norm(h, g("v.post_ln.weight"), g("v.post_ln.bias"), eps)
    m = h.reshape(T // 4, 4 * C)
    m = gelu(m @ g("mm.0.weight").T + g("mm.0.bias"))
    return m @ g("mm.2.weight").T + g("mm.2.bias"), (gw // 2, gh // 2)
