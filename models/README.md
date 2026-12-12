# Ready-made bitgpu models (zero conversion)

Each directory holds the two SMALL files bitgpu needs - `manifest.json` (the architecture
contract + tensor byte ranges) and the aux file (two lookup tables) - produced with
[`npm run convert:gguf`](../tools/README.md) from the public GGUFs. The big weights file is **not** here: it streams straight from the
Hugging Face Hub, byte-for-byte unchanged, so nothing needs re-hosting and there is nothing to
convert.

| model | hidden / layers | weights | data file (streams from the Hub) |
| --- | --- | --- | --- |
| `bonsai-1.7b-gguf` | 2048 / 28 | ~250 MB | [prism-ml/Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) (`Bonsai-1.7B-Q1_0.gguf`) |
| `bonsai-4b-gguf` | 2560 / 36 | ~580 MB | [prism-ml/Bonsai-4B-gguf](https://huggingface.co/prism-ml/Bonsai-4B-gguf) (`Bonsai-4B-Q1_0.gguf`) |
| `bonsai-8b-gguf` | 4096 / 36 | ~1.16 GB | [prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf) (`Bonsai-8B-Q1_0.gguf`) |
| `bonsai-27b-gguf` | 5120 / 64 | ~3.8 GB | [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf) (`Bonsai-27B-Q1_0.gguf`; **Qwen3.5 hybrid**, GGUF-only) |
| `ternary-bonsai-2-2b-gguf` | 2048 / 24 | 517 MB | [prism-ml/Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) (`Ternary-Bonsai-2-2B-PQ2_0.gguf`; ternary, Hadamard basis, Qwen3.5 hybrid) |
| `ternary-bonsai-2-4b-gguf` | 2560 / 32 | 1.15 GB | [prism-ml/Ternary-Bonsai-2-4B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) (`Ternary-Bonsai-2-4B-PQ2_0.gguf`) |
| `ternary-bonsai-2-9b-gguf` | 4096 / 32 | 2.42 GB | [prism-ml/Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) (`Ternary-Bonsai-2-9B-PQ2_0.gguf`) |
| `ternary-bonsai-2-27b-ptq1_0-gguf` | 5120 / 64 | 5.95 GB | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) (`Ternary-Bonsai-2-27B-PTQ1_0.gguf`; about 6.7 GB of GPU memory; matches llama.cpp on NVIDIA T4 and L4, not yet run on Apple silicon) |
| `ternary-bonsai-2.5-27b-ptq1_0-gguf` | 5120 / 64 | 5.99 GB | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`; same architecture as the 2 27B, checked the same way) |
| `ternary-bonsai-2-{2b,4b,9b}-ptq1_0-gguf` | same | 429 MB / 950 MB / 2.0 GB | the same repos' `...-PTQ1_0.gguf`: the same weights in 17% fewer bytes, about 1-2 s more load time (see [packings](../docs/models.md#any-supported-gguf-zero-steps-bitgpugguf) in docs/models.md) |

The manifests of the Ternary-Bonsai-2 models and the 27B models also name the model's vision
file (`vision.mmproj`: `...-mmproj-Q8_0.gguf` in the same Hub repo, 0.36 GB for the 2B and 4B,
0.62-0.63 GB for the 9B and 27B). Nothing fetches it unless an app calls `createVision(engine)` from
[`bitgpu/vision`](../docs/vision.md).

GGUF is the only weight container (format: [docs/FORMAT.md](../docs/FORMAT.md)). The
ONNX-derived directories (`bonsai-1.7b`, `bonsai-4b`, `bonsai-8b`) were removed in 0.20.0; the
`-gguf` directories carry the same weights.

The Ternary-Bonsai-2 tokenizer files are in
[prism-ml/Ternary-Bonsai-2-4B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit)
(one tokenizer for the 2B, 4B and 9B). The two 27B models have their own, in
[prism-ml/Ternary-Bonsai-2-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit) and
[prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit).

Use them from any static host or a CDN over this repo (pin a tag for immutable caching):

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'

const REPO = 'https://cdn.jsdelivr.net/gh/stfurkan/bitgpu@v0.30.1/models/bonsai-1.7b-gguf'
const TOK = 'https://huggingface.co/onnx-community/Bonsai-1.7B-ONNX/resolve/main'

const engine = await createEngine({
  manifestUrl: `${REPO}/manifest.json`,
  auxUrl: `${REPO}/Bonsai-1.7B-Q1_0.aux.bin`,
  dataUrl: 'https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf',
})
const chat = await createChat(engine, {
  tokenizerJsonUrl: `${TOK}/tokenizer.json`, // the GGUF repos host no tokenizer files
  tokenizerConfigUrl: `${TOK}/tokenizer_config.json`,
})
```

Or copy a directory into your app's static assets and own the files (they are just static
files - your repo becomes their source control). Two variants:

- copy **manifest + aux only** and keep `dataUrl` pointed at the Hub: two small first-party
  files, weights still stream from HF;
- also download the data file (and tokenizer files) into the same directory for a **fully
  first-party, offline-capable** setup with no third-party requests - then the single-URL form
  works, since the manifest names its data/aux files and the engine resolves them relative to
  the directory: `createEngine({ modelUrl: '/models/bonsai-1.7b-gguf' })`.

These files are a convenience, not a requirement: `bitgpu/gguf`'s
`fromGguf(ggufUrl)` builds the same manifest in the browser from the GGUF header alone
(gated deep-equal to these committed ones). The committed manifests remain the recommended
path when they exist - smaller transfer, better caching.

These files are intentionally **not** shipped in the npm package: bitgpu stays a lean,
model-neutral engine - hotlink the pinned CDN URLs above, or copy the files and own them.
They are static and versioned with the engine; regenerating them from the GGUFs reproduces
them byte-for-byte (`npm run convert:gguf -- --gguf <file or URL>`, full pipeline in
[tools/README.md](../tools/README.md)).
