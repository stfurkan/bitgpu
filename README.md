# bitgpu

A WebGPU runtime for 1-bit and ternary language models. It runs in the browser, on the
visitor's GPU, with no server and no runtime dependencies.

**[Try the demo](https://stfurkan.github.io/bitgpu/examples/chat.html)** ([source](examples/chat.html)):
pick a model, let the weights download once, and chat.

## Models

bitgpu runs PrismML's Bonsai models from their published GGUF files.

| Model | Weights | Download | Notes |
| --- | --- | --- | --- |
| Bonsai 1.7B, 4B, 8B | 1-bit | 0.24 / 0.57 / 1.2 GB | Qwen3 architecture |
| Bonsai 27B | 1-bit | 3.8 GB | Qwen3.5 hybrid (DeltaNet + attention); wants 16 GB of memory |
| Ternary-Bonsai-2 2B, 4B, 9B | ternary | 0.43 / 0.95 / 2.0 GB | Qwen3.5 hybrid, Hadamard-rotated weights; the 9B wants 16 GB |
| Ternary-Bonsai-2 27B, 2.5 27B | ternary | 5.9 / 6.0 GB | same architecture at 27B; checked against llama.cpp on NVIDIA T4 and L4 (15 and 20 tok/s), not yet run on Apple silicon; plan for 24 GB of memory |

The forward pass of every dense model is checked bit for bit against a reference
implementation, and the hybrid models against reference tokens (transformers for the 1-bit
27B, llama.cpp for the Ternary-Bonsai-2 family). The checks run on real GPUs before each release; see
[development](docs/development.md).

## Install

```sh
npm install bitgpu
```

ESM only.

## Quickstart

The repo has a manifest for every supported model under [`models/`](models/). The weights
stream from the Hugging Face Hub, so there is nothing to convert or host:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'

const REPO = 'https://cdn.jsdelivr.net/gh/stfurkan/bitgpu@v0.28.0/models/bonsai-1.7b-gguf'
const TOK = 'https://huggingface.co/onnx-community/Bonsai-1.7B-ONNX/resolve/main'
const engine = await createEngine({
  manifestUrl: `${REPO}/manifest.json`,
  auxUrl: `${REPO}/Bonsai-1.7B-Q1_0.aux.bin`,
  dataUrl: 'https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf',
})
const chat = await createChat(engine, {
  tokenizerJsonUrl: `${TOK}/tokenizer.json`, // the GGUF repo hosts no tokenizer files
  tokenizerConfigUrl: `${TOK}/tokenizer_config.json`,
})
await chat.send([{ role: 'user', content: 'Hi!' }], { onText: (t) => process.stdout.write(t) })
```

`bitgpu/gguf` can also build the manifest from a GGUF header at load time, so a model that is
not in `models/` needs no extra files. See [models](docs/models.md).

## Speed

Against transformers.js on the same Bonsai 1.7B weights, same GPU and prompt, in one page
(`npm run bench`, on a MacBook Air M1 with 8 GB of RAM):

| | transformers.js 4.3.2 (`dtype: 'q1'`) | bitgpu 0.24 |
| --- | --- | --- |
| decode | 19.1 tok/s | 115 tok/s |
| prefill, 156 tokens | 4.6 s | 0.49 s |

Decode speed per model, in tokens per second:

| MacBook Air M1, 8 GB RAM | Chrome, greedy | Chrome, sampled chat | Safari 27.2, greedy |
| --- | --- | --- | --- |
| Bonsai 1.7B | 118 | 116 | 75 |
| Bonsai 4B | 61 | 60 | 44 |
| Bonsai 8B | 36 | 36 | 28 |
| Ternary-Bonsai-2 2B | 77 | 75 | 53 |
| Ternary-Bonsai-2 4B | 36 | 36 | 26 |

These are measurements on one machine (a MacBook Air M1 with 8 GB of RAM, Chrome 158,
December 2026), not a leaderboard. The 27B models and the 9B need more memory than that
machine has, so they are not in the table. Deep
into a conversation decode is slower but stays usable: 1500 tokens in, the 1.7B still runs at
67 tok/s, and at 95 with `kvCache: 'q8'` ([by depth](docs/engine.md#deep-context)).

On NVIDIA (headless Chrome 158 on Linux / Vulkan, greedy, tok/s; integer decode is the default):

| | T4 | L4 |
| --- | --- | --- |
| Bonsai 1.7B / 4B / 8B | 230 / 113 / 70 | 257 / 142 / 108 |
| Ternary-Bonsai-2 2B / 4B / 9B | 171 / 79 / 45 | 210 / 116 / 61 |
| Ternary-Bonsai-2 27B / 2.5 27B | 15.4 / 15.2 | 20.0 / 21.7 |
| Bonsai 27B (Chrome 159) | not run | 23.7 |

## Things to know

Decode and prefill use integer arithmetic by default on every model. It is about twice as
fast as float decode and is measured against it per model
([numbers](docs/engine.md#integer-decode-activation-int8-the-default)), but it has three consequences:

- Output can differ from float decode at near ties. `activation: 'f32'` selects float decode.
- A turn that reuses the KV cache gives the same tokens as prefilling the whole conversation
  again on the dense 1-bit models. On the Ternary-Bonsai-2 models and Bonsai 27B that is not
  guaranteed.
  With float decode it always is.
- The first load on a device takes one to two seconds longer outside Safari, because the
  kernel is timed and self-checked once (Safari only runs the check). The result is stored in
  IndexedDB.

## Using the engine

The engine takes token ids and returns token ids.

```ts
import { createEngine } from 'bitgpu'

const engine = await createEngine({ modelUrl: 'https://cdn.example.com/bonsai' }) // manifest.json + data files

// greedy by default
const result = await engine.generate(promptTokenIds, {
  maxTokens: 256,
  stopTokens: [151645],
  onToken: (id) => console.log(id),
})

// sampling
await engine.generate(promptTokenIds, { temperature: 0.5, topK: 20, topP: 0.85, repetitionPenalty: 1.1 })

engine.dispose()
```

The options that matter most:

| Option | Values | What it does |
| --- | --- | --- |
| `activation` | `'int8'` (default), `'f32'`, `'f16'` | arithmetic of the decode matmuls |
| `kvCache` | `'f32'` (default), `'f16'`, `'q8'` | KV cache storage; `'f32'` is exact, `'q8'` (opt-in) holds a 3.5x longer window in the same memory and decodes faster deep into a conversation, with logits that differ slightly from `'f32'` |
| `maxSeqLen` | tokens | size of the KV window |
| `overflow` | `'error'` (default), `'sinks'` | `'sinks'` keeps the first tokens and a rolling window, for chats of any length |

[The engine guide](docs/engine.md) covers the rest: the samplers (min-p, DRY, top-n-sigma,
penalties), KV cache modes, integer decode and its quality numbers, and speculative decoding.

## Chat

`bitgpu/chat` adds the text layer: the model's chat template, tokenization and streaming.

```ts
import { createChat } from 'bitgpu/chat'

const chat = await createChat(engine, { modelUrl }) // tokenizer files next to the manifest
const reply = await chat.send(
  [{ role: 'user', content: 'Explain WebGPU in one sentence.' }],
  { onText: (delta) => ui.append(delta) },
)
```

It also does:

- JSON output that cannot violate a schema you pass (`format`)
- tool calling, with the call held to the tool's declared name and parameter schema (`tools`)
- per-token log probabilities (`logprobs`)
- saving a conversation with its KV cache and restoring it later without a prefill (`save` / `restore`)
- thinking mode with a token budget (`think`, `thinkBudget`)
- pictures in messages, on the models that have a vision file ([below](#pictures))

Details and examples are in [the chat guide](docs/chat.md).

## Pictures

The Ternary-Bonsai-2 models and the 27B models ship a vision file next to their weights.
`bitgpu/vision` runs it, as an opt-in entry: nothing of it is in `bitgpu` or `bitgpu/chat`, and an
app that never imports it downloads no vision weights, compiles no vision kernel and allocates
no vision memory.

```ts
import { createVision } from 'bitgpu/vision'

const vision = await createVision(engine)                  // the manifest names the vision file
const chat = await createChat(engine, { modelUrl, vision })
await chat.send([{ role: 'user', content: [{ type: 'image', image: fileOrBlob }, { type: 'text', text: 'What is in this picture?' }] }])
```

Sizes, timings, the engine-level API and how the output is checked against llama.cpp are in
[the pictures guide](docs/vision.md).

## API

- `createEngine(options: EngineOptions | string): Promise<Engine>` - load a model. A bare string is
  treated as `modelUrl`.
- `engine.generate(promptTokenIds, options?)` - generate tokens. Greedy by default; sampling, streaming
  (`onToken`), EOS (`stopTokens`), cancellation (`signal`) and cross-turn cache reuse (`reuseCache`) are
  all supported. `maxTokens` is clamped to the KV window. See the published `EngineOptions` /
  `GenerateOptions` types for the full option shapes.
- `engine.prefill(promptTokenIds)` - prefill a prompt prefix into the KV cache without decoding, so a
  later `generate(delta, { reuseCache: true })` starts from a warm cache (e.g. a static system prompt).
- `engine.forward(tokenIds)` - single forward pass (hidden states + logits) for correctness checks.
- `generate`, `prefill` and `forward` take `embeds`: rows that stand in for placeholder tokens of
  the prompt, with a two-dimensional position grid (picture input; see [pictures](docs/vision.md)).
- `engine.resetCache()` - clear the cross-turn KV cache (start a fresh conversation).
- `engine.saveCache()` / `engine.restoreCache(snapshot)` - snapshot the conversation (KV cache
  contents + token history) as one structured-cloneable object and bring it back later,
  bit-identically - into this engine or a fresh one on the same model and `kvCache` mode. See
  [`chat.save()` / `chat.restore()`](docs/chat.md#conversation-snapshots-save--restore) for the version that also keeps the messages.
- `engine.capabilities` - detected GPU path (`useSubgroups`, `subgroupSize`, adapter info, limits).
- `engine.lost` - promise that resolves if the GPU device is lost (also via `onDeviceLost` option);
  after a loss every engine call throws `DeviceLostError`; create a new engine to recover
  ([device loss](docs/engine.md#when-the-gpu-device-is-lost)).
- `engine.dispose()` - release GPU resources.

Errors: `WebGPUUnavailableError` (no WebGPU / no adapter), `GpuOutOfMemoryError` (weight upload or
KV growth failed) and `DeviceLostError` (the GPU device was lost; calls running at the time and
every call after it fail with it) are exported so you can branch on them.

## Browser support

WebGPU with compute is required (a clear `WebGPUUnavailableError` is thrown otherwise).

| Browser | Path | Notes |
| --- | --- | --- |
| Chrome / Edge (desktop) | subgroups when uniform 32/64, else workgroup fallback | fastest path |
| Safari 26+ (macOS/iOS) | workgroup fallback (Safari has no subgroups before 27.3), kernels compiled with their loops written out | about two thirds to three quarters of Chrome's decode speed on the same Mac ([why](docs/engine.md#webkit)) |
| Firefox 162 (macOS) | workgroup fallback (Firefox has no subgroups) | works without flags on the hardware GPU (tested on an M1); the same tokens as Chrome on the checks run there; decode at a third to a half of Chrome's speed, prefill at a quarter, pictures at under half ([numbers](docs/engine.md#firefox)). Other platforms not measured |
| Android Chrome | device-dependent | works where WebGPU is exposed; VRAM limits apply |

The engine has no DOM dependencies and WebGPU is available in workers, so the whole stack runs
off the main thread: [examples/worker.html](examples/worker.html) is a complete copy-paste
pattern (module worker + a four-message protocol) whose page stays at full frame rate through
load, prefill, and decode.

## CDN

```html
<script type="module">
  import { createEngine } from 'https://esm.sh/bitgpu'
  // or: https://cdn.jsdelivr.net/npm/bitgpu/+esm
</script>
```

## More

- [The engine](docs/engine.md): generation options, KV cache modes, integer decode, rolling window
- [The chat layer](docs/chat.md): JSON, tools, logprobs, snapshots, thinking, pictures in messages
- [Pictures](docs/vision.md): `bitgpu/vision`, sizes and timings, how it is checked
- [Models](docs/models.md): loading any supported GGUF, the offline converter
- [Weight format](docs/FORMAT.md)
- [Development](docs/development.md): tests, GPU gates, releasing

## License

MIT
