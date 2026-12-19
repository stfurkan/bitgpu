# Models: GGUF loading and the converter

How a GGUF becomes something the engine can load, with or without a conversion step. Back to the [README](../README.md).

## Any supported GGUF, zero steps: `bitgpu/gguf`

For GGUF models there is no conversion step at all - `fromGguf` fetches ONLY the header
(HTTP ranges, a few MB, never the weights), builds the manifest in memory, and derives the
lookup tables, so one URL is the whole setup:

```ts
import { createEngine } from 'bitgpu'
import { fromGguf } from 'bitgpu/gguf'

const engine = await createEngine({
  ...(await fromGguf('https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf')),
  kvCache: 'q8',
})
```

The Qwen3.5 hybrid **Bonsai-27B** loads exactly the same way - `fromGguf` on
`prism-ml/Bonsai-27B-gguf/resolve/main/Bonsai-27B-Q1_0.gguf` with `kvCache: 'q8'` and, say,
`maxSeqLen: 4096` - or via its [committed manifest](../models/) like the dense models. Its vision
file is read by the separate [`bitgpu/vision`](vision.md) entry (its tower matches numpy, and on
an NVIDIA L4 the reply to a picture and a question was llama.cpp's, token for token). Text chat AND tool calling
work through `bitgpu/chat` unchanged - the Qwen3.5 template's XML tool protocol is auto-detected and
enforced like the dense models' JSON protocol (verified end-to-end on the real 27B) - but the GGUF
repo ships no tokenizer, so point `createChat` at
[prism-ml/Bonsai-27B-unpacked](https://huggingface.co/prism-ml/Bonsai-27B-unpacked)
for `tokenizer.json` + `tokenizer_config.json`. Sampling: the model card recommends
`temperature: 0.5, topP: 0.85, topK: 20` for direct answers; the GGUF header (and so the
manifest's `sampling`) records the thinking-mode `temperature: 1, topP: 0.95, topK: 20`. Both are
exported from `bitgpu/chat` as `BONSAI_27B_SAMPLING` ([details](chat.md#ternary-bonsai-2-and-bonsai-27b-thinking-sampling-reasoning-effort)). It is a ~3.8 GB download and comfortably wants a 16 GB
(or larger) GPU budget - on an 8 GB laptop it runs but the weights spill to swap, so decode is slow.
A hybrid upside: its 48 gated-DeltaNet layers cost O(1) per token, so decode throughput stays nearly
flat as context grows (only the 16 full-attention layers scale with length) - a long-context
durability edge over a same-size pure-attention model.

**Ternary-Bonsai-2** (2B, 4B, 9B) loads the same way from any of its three packings, e.g.
`prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PQ2_0.gguf`. All three hold
the same weights and produce the same logits:

| packing | bits / weight | 2B file | load (2B, M1, from disk) | notes |
|---|---|---|---|---|
| `PQ2_0` | 2.125 | 517 MB | 1.7 s | plain 2-bit codes: fastest load; the [committed manifests](../models/) |
| `Q2_0` | 2.25 | 547 MB | not measured | the type upstream llama.cpp reads |
| `PTQ1_0` | 1.75 | 429 MB | 2.6 s | 17% fewer bytes to download; expanded to 2 bits per weight while it streams |

So `PTQ1_0` wins a first visit on any ordinary connection (at 100 Mbit/s the 2B is ready in
35 s instead of 42 s, the 4B in 75 s instead of 90 s) and costs about a second per later load
(1.8 s on the 4B); the [demo](https://stfurkan.github.io/bitgpu/examples/chat.html) uses it, and lists
the 2B, 4B and 9B a second time as `PQ2_0` ("PQ2_0, faster load").
The GGUF repos ship no tokenizer: point `createChat` at
[prism-ml/Ternary-Bonsai-2-4B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit)
for `tokenizer.json` + `tokenizer_config.json` (one tokenizer for the 2B, 4B and 9B). The
language model is in `bitgpu`, the picture tower in the separate [`bitgpu/vision`](vision.md)
entry. The 27B members of the family (Ternary-Bonsai-2-27B, 2.5-27B) use the same
code paths and have manifests under `models/`. Both were run on an NVIDIA T4 and an L4 (Chrome 158,
Vulkan): greedy decode, integer and float, reproduces llama.cpp's 48 reference tokens, at 15
tok/s integer and 5 float on the T4, 20-22 and 14 on the L4. Integer decode passed the
20k-token quality run on the L4 ([numbers](engine.md#integer-decode-activation-int8-the-default)). They have not been run on Apple silicon or in Safari. They need
about 6.7 GiB of GPU memory for the weights (7.1 GiB in use on the T4) and their own tokenizer files
(`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`, `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit`).
Activation `'f16'` currently falls back to f32 on ternary models.

The parse is gated: it must reproduce the committed manifests byte for byte AND an
engine built from it must reproduce the known-good greedy ids bit-exactly on GPU. Prefer the
committed [`models/`](../models/) manifests when one exists (a `manifest.json` is smaller than a
GGUF header and caches better); `fromGguf` is for models nobody has converted yet.

## Presets: `bitgpu/models`

Every model above as data, with the URLs of all its files, so an app names a model instead of
five URLs:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'
import { preset, engineOptions, chatOptions, visionOptions, MODELS } from 'bitgpu/models'

const p = preset('ternary-bonsai-2-2b')               // PTQ1_0; preset(id, { packing: 'PQ2_0' }) for the other
const engine = await createEngine({ ...engineOptions(p), kvCache: 'q8' })
const chat = await createChat(engine, { ...chatOptions(p) })
// pictures: createVision(engine, visionOptions(p)) from bitgpu/vision (the manifest names the file too)
```

`MODELS` holds the nine models in their default packing; `preset(id, { packing })` returns the
other packing of the Ternary-Bonsai-2 2B, 4B and 9B, and throws for a packing a model is not
published in. Each preset has:

- `id`, `name`, `family` (`'dense'` or `'hybrid'`), `weights` (`'1-bit'` or `'ternary'`),
  `packing` (`'Q1_0'`, `'PTQ1_0'` or `'PQ2_0'`), `vision` (has a vision file);
- `downloadBytes` (the weights file) and `visionBytes` (the vision file, fetched only by
  `createVision`);
- `gpuBytes` (the weight buffers on the GPU), `kvBytesPerToken` (the KV cache per position at the
  default f32 cache; `'f16'` halves it, `'q8'` takes 0.28 of it) and `largestBufferBytes` (the
  largest buffer the engine binds at its defaults, maxSeqLen 2048 and an f32 cache: the adapter's
  `maxStorageBufferBindingSize` and `maxBufferSize` must reach it). The KV cache, activations
  and, on the hybrids, the recurrent state come on top of `gpuBytes`;
- `buffers` (`{ fixedBytes, kvValuesPerToken, kvLayers }`, the arithmetic behind
  `largestBufferBytes` and `kvBytesPerToken`, for `checkModelFit`'s sizing) and `maxPositions`
  (the longest `maxSeqLen` `createEngine` accepts: 32,768 for the 1.7B and 4B, 65,536 for the
  8B, 262,144 for the hybrids), both since 0.31.0;
- `memoryGuide`, a rough device memory guide (`'8 GB+'` for the models measured on an 8 GB M1,
  the demo's `'16 GB+'` and `'24 GB+'` for the others);
- `sampling`: `default` is what the GGUF header records (the manifest's `sampling`);
  `thinking` / `nonThinking` are the model card's sets where the card gives them
  (`BONSAI2_SAMPLING` and `BONSAI_27B_SAMPLING` from `bitgpu/chat`, and the 27B ternary models'
  own cards);
- `urls`: `manifest` and `aux` on jsDelivr at this package version's release tag
  (`cdn.jsdelivr.net/gh/stfurkan/bitgpu@v<version>/models/...`), `data`, `tokenizerJson`,
  `tokenizerConfig` and `mmproj` on the Hugging Face Hub at a fixed commit
  (`huggingface.co/<repo>/resolve/<commit>/<file>`), never a branch, so a preset always names the
  same bytes.

Before loading, `checkModelFit(await checkWebGPU(), p)` from `bitgpu` says whether the preset's
largest buffer fits the adapter's limits (`'no'` is the engine's own refusal, without fetching
anything) and, where the browser reports the device's memory, whether its weights do
([details](engine.md#before-loading-checkwebgpu-and-checkmodelfit)). The preset's figures are
at the engine's defaults (2048 positions, f32 cache); `checkModelFit(support, p, { maxSeqLen,
kvCache })` sizes another window and cache precision from the preset's `buffers` (0.31.0):
`fixedBytes`, the largest buffer that does not depend on the window, `kvValuesPerToken`, the
values one position adds to each layer's K (and V) buffer, and `kvLayers`, the layers that keep a
KV cache; a `maxSeqLen` past `maxPositions` is `'no'`, as `createEngine` refuses it.

`engineOptions(p)`, `chatOptions(p)` and `visionOptions(p)` return `{ manifestUrl, auxUrl,
dataUrl }`, `{ tokenizerJsonUrl, tokenizerConfigUrl }` and `{ mmprojUrl }` (the last throws for a
model without a vision file). They combine with `bitgpu/cache`: `{ ...engineOptions(p),
...cache }` ([cache](cache.md)). The entry is data only: no engine code (about 20 KB, 2.7 KB
gzipped).

The table is generated, not written by hand: `scripts/gen-presets.ts` reads the committed
manifests and aux files, `scripts/presets/source.json` (names, repos, memory guides, sampling
sets) and `scripts/presets/hub.json` (the pinned commits and file sizes, refreshed from the
Hugging Face API), and computes the GPU figures with the engine's own sizing code (`memoryPlan`
in `src/loader.ts`). `npm run test:models:browser` loads every staged model and checks the
figures against the buffers the load creates. The table below is written by the same script:

<!-- presets table: generated by scripts/gen-presets.ts, do not edit -->
| id | packing | weights file | vision file | GPU, weights | KV per token (f32) | largest buffer | memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bonsai-1.7b` | Q1_0 | 248 MB | - | 232 MiB | 224 KiB | 37 MiB | 8 GB+ |
| `bonsai-4b` | Q1_0 | 572 MB | - | 542 MiB | 288 KiB | 46 MiB | 8 GB+ |
| `bonsai-8b` | Q1_0 | 1.16 GB | - | 1.08 GiB | 288 KiB | 74 MiB | 8 GB+ |
| `bonsai-27b` | Q1_0 | 3.80 GB | 629 MB | 3.54 GiB | 128 KiB | 152 MiB | 16 GB+ |
| `ternary-bonsai-2-2b` | PTQ1_0 (default) | 429 MB | 365 MB | 483 MiB | 24 KiB | 121 MiB | 8 GB+ |
|  | PQ2_0 | 517 MB | 365 MB | 483 MiB | 24 KiB | 121 MiB | 8 GB+ |
| `ternary-bonsai-2-4b` | PTQ1_0 (default) | 950 MB | 367 MB | 1.06 GiB | 64 KiB | 152 MiB | 8 GB+ |
|  | PQ2_0 | 1.15 GB | 367 MB | 1.06 GiB | 64 KiB | 152 MiB | 8 GB+ |
| `ternary-bonsai-2-9b` | PTQ1_0 (default) | 2.00 GB | 624 MB | 2.24 GiB | 64 KiB | 243 MiB | 16 GB+ |
|  | PQ2_0 | 2.42 GB | 624 MB | 2.24 GiB | 64 KiB | 243 MiB | 16 GB+ |
| `ternary-bonsai-2-27b` | PTQ1_0 | 5.95 GB | 629 MB | 6.74 GiB | 128 KiB | 303 MiB | 24 GB+ |
| `ternary-bonsai-2.5-27b` | PTQ1_0 | 5.99 GB | 629 MB | 6.74 GiB | 128 KiB | 303 MiB | 24 GB+ |
<!-- end of presets table -->

## Offline converter

bitgpu loads its own small format instead of re-parsing the GGUF at every load: a
`manifest.json` (the architecture contract + every tensor mapped to a byte range) and a tiny
aux file, both produced ONCE from the GGUF - while the `.gguf` itself is used byte-for-byte
unchanged, so it can keep streaming from wherever it already lives (e.g. the Hugging Face Hub):

```sh
npm run convert:gguf -- --gguf <a 1-bit Q1_0 .gguf, or its URL>   # the .gguf itself stays the data file
```

`--mmproj <file>` records the name of the model's vision file in the manifest (`vision.mmproj`,
relative to the weights file), which is where `createVision(engine)` looks; `fromGguf(url,
{ mmproj })` does the same in the browser.

Host the two small files anywhere (they're static), point `createEngine` at them, done:

```ts
createEngine({
  manifestUrl: 'https://your-site.example/model/manifest.json',
  auxUrl: 'https://your-site.example/model/<model>.aux.bin',
  dataUrl: 'https://huggingface.co/<repo>/resolve/main/<model>.gguf',
})
```

Compatibility envelope: Qwen3-family models quantized with the 1-bit recipe (silu/SwiGLU,
head_dim <= 128, 128-wide scale blocks, tied or untied lm_head), as GGUFs with PrismML's Q1_0
tensor type - the engine validates the manifest loudly at load. The Qwen3.5 **hybrid** backbone
(Bonsai-27B: a 3:1 mix of gated-DeltaNet linear attention and gated full attention, head_dim 256,
partial RoPE) is also supported under the same 1-bit recipe. GGUF is the only weight container:
ONNX-derived manifests (`version: 1`) were removed in 0.20.0 and are refused at load.
Reference models: [prism-ml/Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) /
[4B](https://huggingface.co/prism-ml/Bonsai-4B-gguf) /
[8B](https://huggingface.co/prism-ml/Bonsai-8B-gguf) /
[27B](https://huggingface.co/prism-ml/Bonsai-27B-gguf) (`Bonsai-*-Q1_0.gguf`; the 27B is the Qwen3.5 hybrid). Format spec:
[docs/FORMAT.md](FORMAT.md); the full pipeline including regenerating the verification
fixtures for a new model: [tools/README.md](../tools/README.md).
