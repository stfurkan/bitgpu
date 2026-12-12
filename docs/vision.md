# Pictures (`bitgpu/vision`)

Picture input for the models that ship a vision file. Back to the [README](../README.md).

The Ternary-Bonsai-2 models (2B, 4B, 9B, 27B, 2.5 27B) and the 27B Bonsai models are
vision-language models: next to the weights, their Hub repos hold an `mmproj` GGUF with a
picture tower and a projector. `bitgpu/vision` reads that file and turns a picture into rows
the language model takes in place of tokens. The dense Bonsai 1.7B / 4B / 8B have no vision
file.

It is opt-in and separate. Nothing of it is in the `bitgpu`, `bitgpu/chat` or `bitgpu/gguf`
entries: an app that never imports `bitgpu/vision` downloads no vision weights, compiles no
vision kernel and allocates no vision memory (a release check reads the built files for this).

## Use

With the chat layer:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'
import { createVision } from 'bitgpu/vision'

const engine = await createEngine({ manifestUrl, auxUrl, dataUrl })
const vision = await createVision(engine)            // downloads the vision file, compiles its kernels
const chat = await createChat(engine, { tokenizerJsonUrl, tokenizerConfigUrl, vision })

const reply = await chat.send([
  { role: 'user', content: [{ type: 'image', image: file }, { type: 'text', text: 'What is in this picture?' }] },
])
```

`createVision(engine)` finds the vision file through the manifest (`vision.mmproj`, a file name
next to the weights file; the manifests under [`models/`](../models/) carry it). Pass
`{ mmprojUrl }` to name it yourself, `fetchStream` to read it from a cache, `onProgress` for a
download bar. Load it when the first picture arrives, not at start: until then a visitor has
paid for nothing.

What the chat layer does with image parts (several per turn, follow-up turns on the cache,
snapshots) is in [the chat guide](chat.md#pictures-in-messages).

Without the chat layer, a picture is rows plus a grid, and the prompt holds one placeholder
token per row:

```ts
const image = await vision.encode(blob)              // { rows, grid: [columns, lines], tokens, ... }
// ids: ... <|vision_start|>, image.tokens x <|image_pad|>, <|vision_end|> ...
const out = await engine.generate(ids, { embeds: [{ at: indexOfFirstPad, rows: image.rows, grid: image.grid }] })
```

`generate`, `prefill` and `forward` take `embeds`. The rows stay with the conversation: a later
`reuseCache` turn, `saveCache()` and `restoreCache()` carry them, and `resetCache()`, an aborted
prefill or a failed call drop them together with the token history.

### What `encode` accepts

`Blob` / `File`, `ImageBitmap`, `HTMLImageElement`, `HTMLCanvasElement`, `OffscreenCanvas`, or raw
pixels `{ width, height, data }` (RGBA or RGB bytes). Everything but raw pixels goes through
`createImageBitmap` and an `OffscreenCanvas`, so the whole path works in a worker. Alpha is
dropped, not blended. EXIF orientation is applied by the browser's decoder. A picture larger
than the browser's canvas can hold (Chrome 159: more than 65,535 pixels on a side or 2^28
pixels) is refused with an error; such a canvas reads as empty, and 0.30.0 encoded it as black.
Raw `data` of a wider element type (a `Float32Array`, a `Uint16Array`) is read by value, each
value 0 to 255.

### Size and tokens

A picture is scaled so that both sides are multiples of 32 pixels (the aspect ratio kept as
far as that allows) and its area is inside the token limits; one token is 32 x 32 pixels.

| picture | runs at | tokens |
| --- | --- | --- |
| 256 x 192 | as is | 48 |
| 500 x 333 | 512 x 320 | 160 |
| 640 x 480 | as is | 300 |
| 768 x 768 | as is | 576 |
| 1920 x 1080 | as is (1920 x 1088) | 2040 |
| 4000 x 3000 (a phone photo) | 1696 x 1248 | 2067 |

`minTokens` (default 8) and `maxTokens` (default 2116, llama.cpp's default) set the limits, on
`createVision` or per `encode` call. The rule is llama.cpp's, which can land over `maxTokens`
for a long thin picture (neither side goes under 32 pixels: 100000 x 10 gave 4,600 tokens) or a
narrow token range; such sizes have their longer side cut until they fit (100000 x 10: 67712 x
32, 2,116 tokens). Every size the rule gives within `maxTokens` is unchanged. A NaN limit, a
`minTokens` of `Infinity` and a size that is not two positive numbers are refused with a
`RangeError`. `vision.plan(width, height)` returns the size and token
count without encoding. Time and memory grow with the token count, the attention part with its
square, so **set `maxTokens` to what the page can wait for**: the demo uses 576. The model
cards note that small or dense text in a picture wants more tokens (`minTokens: 1024`).

## Cost

| | 2B, 4B | 9B, 27B |
| --- | --- | --- |
| vision file (`mmproj-Q8_0`) | 0.36 GB | 0.62 - 0.63 GB |
| on the GPU while loaded | 355 MB | about 600 MB |
| tower | 24 blocks, width 1024 | 27 blocks, width 1152 |

The file streams into GPU buffers tensor by tensor (the page never holds more than 18 MB of it
besides the GPU copy). `vision.dispose()` frees the weights; pictures already encoded stay
usable, so a page short of memory can encode and then drop the encoder.

Time per picture, Ternary-Bonsai-2 2B's tower, MacBook Air M1, Chrome 159, against 0.28's
kernels in the same session (the 9B / 27B tower, wider and three blocks deeper, below it):

| tokens | picture | Chrome 159 | 0.28, Chrome 159 | llama.cpp (Metal), for scale | prefill of the tokens, 2B |
| --- | --- | --- | --- | --- | --- |
| 48 | 256 x 192 | 0.18 s | 0.36 s | | |
| 160 | 512 x 320 | 0.61 s | 1.2 s | | |
| 300 | 640 x 480 | 1.2 s | 2.5 s | 0.83 s | 1.4 s |
| 576 | 768 x 768 | 2.6 s | 5.7 s | 1.7 s | |
| 768 | 1024 x 768 | 4.0 s | 8.8 s | | 3.3 s |
| 2040 | 1920 x 1080 | 17.4 s | 54 s | | 9 s |

The 9B / 27B tower takes 1.9 s at 300 tokens and 4.1 s at 576 (the 9B's file; same machine,
interleaved best of three after a cool-down). Before its 4304-wide `ffn_up` and its `F16`
`ffn_down` went through the tiled kernel as well it took 2.6 s and 5.6 s, with the same bits.

Safari 27.2 on the same Mac takes 1.6 s at 300 tokens, 3.5 s at 576 and 22.9 s at 2,040 (0.28's
kernels in the same session: 2.6 s, 5.8 s and 48 s), with Chrome's rows bit for bit; the 9B / 27B
tower takes 2.4 s at 300 tokens there (the 9B's file; Chrome 1.8 s, the same bits). Firefox 162 on the same Mac takes 2.8 s at 300 tokens
(Chrome 1.2 s in the same session; [Firefox](engine.md#firefox)), with the same rows to within
4.6e-6 of numpy on the 48-token check picture. There every matrix goes through the untiled
kernel (same bits): Firefox runs the tiled ones slower (2B tower, 300 tokens: 4.7 s with them,
3.0 s without; Chrome 1.2 s and 2.2 s).

The linear layers grow with the token count and attention with its square, which is what
makes the top of the range slow: a phone photo at the default ceiling (2,067 tokens) takes
about 18 s to encode on this machine. With `maxTokens: 1024` the same photo runs at 1152 x 864
(972 tokens) in about 6 s, with 576 (540 tokens) in 2.8 s.

The Q8_0 and F16 matrices go through a tiled kernel that holds a block of weights in workgroup
memory for 64 rows at a time (the Q8_0 codes as f16 where the device has `shader-f16`, which the
engine asks for, the F16 values as f32; the bits are the same either way), and the attention
runs in one pass per block of 64 rows, with no matrix of scores in memory.

On an NVIDIA L4 (Chrome 159 on Linux, Vulkan, no `shader-f16`, so `vit_lintq`) the same tower
takes 0.27 s for 300 tokens, 0.44 s for 576, 0.66 s for 768 and 2.5 s for 2040 (3.1 s for the
phone photo), the longest submission 0.63 s; with 0.28's kernels in the same session it took
0.52, 1.15, 1.72 and 9.7 s (11.1 s). The 9B / 27B tower takes 0.35 s and 0.6 s for 300 and 576
tokens there (0.28: 0.7 and 1.5 s).

While it encodes, working memory is about seven times the patch rows (patches x width x 4
bytes each) plus 16 MB of scratch for blocks of rows: about 90 MB for 576 tokens, about 290 MB
at the 2,116-token ceiling (2B tower), freed when the picture is done. The attention keeps no
scores in memory (0.28 held up to 32 MB of them: 124 and 317 MB). Work is submitted to the GPU
in pieces sized by time (about 0.6 s each, 0.5 s in Safari), because one long submission makes
WebKit drop the GPU device (at about three seconds), can make Chrome on macOS lose it too, and
stalls everything else on the machine. The longest submission in the Chrome runs above was
0.62 s, up to the token ceiling (0.28: 0.75 s), and in the Safari runs 0.55 s, up to 2,040
tokens (0.28: 0.53 s). A picture encodes to the same bits every time, however the work was cut.

## How it is computed, and checked

The computation follows llama.cpp's for these towers step by step (its Qwen3-VL path), so that
a picture gives the same tokens there and here:

- the size rule above, in f32, rounding half to even;
- Pillow's antialiased bicubic resize on 8-bit values in fixed point, ported value for value,
  the horizontal pass first (llama.cpp's order, and Pillow's own up to version 12; Pillow 13
  picks the order per picture, which changes some values by 1 or 2). The browser's own scaler
  differs between browsers and is not used;
- patches of 16 x 16 in 2 x 2 blocks, the two patch kernels summed, the learned position table
  resized bilinearly to the patch grid, a two-dimensional RoPE inside the tower's attention,
  GELU in its tanh form, four patches joined per output row, two projector layers;
- in the language model the rows get three positions each (time, line, column: llama.cpp's
  interleaved multi-axis RoPE), and a picture advances the text position by the larger side of
  its grid, not by its token count.

It is checked against two references that share no code with the kernels:

- **numpy** (`tools/vision_numpy.py`, float64, weights read straight from the GGUF) and Pillow.
  The resized pixels are identical; the embeddings differ by 0.6 to 2.6 parts in 100,000
  (relative error) on the 2B's tower, from 48 to 2,040 tokens (0.28's kernels: 2.2 to 2.9 at
  300 to 2,040), and by 0.3 to 0.8 on the 4B, 9B and 27B towers (300 and 160 tokens, and 576 on
  the 9B's).
- **llama.cpp** (build 11960), Ternary-Bonsai-2 2B with the `Q2_0` weights:
  - embeddings against its Metal backend: cosine 0.99974 to 0.99999 on four pictures. llama.cpp
    rounds to f16 in several places; its own CPU and Metal backends agree with each other less
    well (cosine 0.977 to 0.997) than either does with numpy, which is why the tight check is
    the numpy one;
  - greedy text for a picture and a question, 96 tokens in thinking mode: identical on a
    300-token picture (94 tokens of thinking text), identical for the first 92 of 94 on a
    576-token one and the first 79 of 94 on a 2,040-token one (llama.cpp's own two encoder
    backends part ways earlier than that on the first picture). 0.28's encoder gave the same
    tokens on all three;
  - a two-turn conversation (picture, reply, a second question) against `llama-server`: the
    second reply is identical.

All of the above holds in Chrome 159 on the Mac. Safari 27.2 on the same Mac encodes Chrome's
bits (the 2B's tower at 300, 576 and 2,040 tokens, the 9B's at 300), so the numpy numbers hold
there too. On an NVIDIA L4 under Chrome's Vulkan backend the checks pass as well: the rows match numpy
at 2.5 and 1.3 parts in 100,000 (300 and 576 tokens), `vit_linear` and `vit_lintq` give the same
bits, and the greedy text follows llama.cpp for 376 of 376 characters on the 300-token picture
and 336 of 342 on the 576-token one, as with 0.28's kernels.

The larger models were run with pictures on the L4, each through its committed manifest
(`createVision(engine)` with no URL): Ternary-Bonsai-2 9B, Ternary-Bonsai-2 27B and Bonsai 27B.
Their towers (with the `F16` layer) match numpy at 0.2 to 0.9 parts in 100,000 with 0.29's
kernels; the greedy reply to a picture and a question is identical to llama.cpp's (a CPU build,
commit f7c9e79 for 0.27 and 758aae5 since, thinking off, 48 tokens) on all three (on Bonsai 27B
with integer decode too, since 0.28); and the follow-up turn, the restored snapshot, the two-call
prefill, a two-picture turn and a text-only prompt after a picture behave as on the 2B. State is checked on
a synthetic model in CI (`npm run test:vision`) and on the 2B: a picture
prompt prefilled in two calls (`reuseCache`) gives the tokens of the same prompt prefilled in
one; a restored snapshot
continues as the live conversation does; and after pictures, after `resetCache()`, after an
aborted picture prefill and after a stop-token turn, a text-only prompt gives the logits of an
engine that never saw a picture, bit for bit. Text-only use does not touch the new code path.

## Limits

- Qwen3.5 (hybrid) models only, and not under `overflow: 'sinks'`.
- Pictures only: no video.
- The `mmproj-Q8_0` files are read (`Q8_0`, `F16` and `F32` tensors). The `BF16` files are
  refused with a message; PrismML recommends the `Q8_0` file as well.
- End to end against llama.cpp on the 2B (Mac and NVIDIA) and, for one picture and question
  each, on the 9B and the two 27B models (NVIDIA). The 4B has the 2B's tower with another last
  projector layer and is checked against numpy only; Ternary-Bonsai-2.5 27B has not been run
  with pictures.
- A conversation keeps its pictures' rows in memory (tokens x hidden x 4 bytes: 2.4 MB for a
  300-token picture on the 2B), and so does a snapshot.
- Encoding takes about 1.4 to 1.6 times as long as llama.cpp's Metal backend on the same Mac
  (Chrome, 300 and 576 tokens), and the default token ceiling is llama.cpp's: lower `maxTokens`
  for an interactive page.
