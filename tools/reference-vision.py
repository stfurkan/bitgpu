"""Reference embeddings for a picture: Pillow for the resize (horizontal pass, then vertical: see
vision_numpy.resize_bicubic), tools/vision_numpy.py for the tower.

  python3 tools/reference-vision.py <mmproj.gguf> <image> <out-prefix> [--min-tokens N] [--max-tokens N]

Writes <out-prefix>.rgb (the resized 8-bit pixels: u32 width, u32 height, then RGB bytes) and
<out-prefix>.emb (i32 tokens, i32 width of a row, then float32 values: the layout llama.cpp's
MTMD_DEBUG_EMBEDDINGS dump has, so the two can be compared with the same reader).
"""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from vision_numpy import forward, read_gguf, resize_bicubic, target_size  # noqa: E402

args = sys.argv[1:]
opt = {"--min-tokens": 8, "--max-tokens": 2116}
for k in list(opt):
    if k in args:
        i = args.index(k)
        opt[k] = int(args[i + 1])
        del args[i:i + 2]
mmproj, image, prefix = args
meta, W = read_gguf(mmproj)
align = meta["clip.vision.patch_size"] * meta.get("clip.vision.spatial_merge_size", 2)
im = Image.open(image).convert("RGB")
tw, th = target_size(im.width, im.height, align, opt["--min-tokens"] * align * align, opt["--max-tokens"] * align * align)
im = resize_bicubic(im, tw, th)
rgb = np.asarray(im, np.uint8)
Path(prefix + ".rgb").write_bytes(struct.pack("<II", tw, th) + rgb.tobytes())
emb, (nx, ny) = forward(meta, W, rgb)
Path(prefix + ".emb").write_bytes(struct.pack("<ii", emb.shape[0], emb.shape[1]) + emb.astype("<f4").tobytes())
print(f"{image}: {im.width}x{im.height} -> {nx}x{ny} = {emb.shape[0]} tokens of {emb.shape[1]}")
