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

`bitgpu/models` knows where the files of every supported model are, and `bitgpu/cache` keeps
them in the browser's storage, so a model downloads once:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'
import { preset, engineOptions, chatOptions } from 'bitgpu/models'
import { openModelCache } from 'bitgpu/cache'

const p = preset('bonsai-1.7b'), cache = await openModelCache()
const engine = await createEngine({ ...engineOptions(p), ...cache.fetchers })
const chat = await createChat(engine, { ...chatOptions(p), ...cache.fetchers })
await chat.send([{ role: 'user', content: 'Hi!' }], { onText: (t) => out.append(t) })
```

A preset names the manifest and aux file in [`models/`](models/) at the package's release tag
and the weights and tokenizer files on the Hugging Face Hub at fixed commits, and carries the
model's download size, GPU memory, largest buffer and sampling settings
([models](docs/models.md)). The cache stores files in OPFS, or in Cache Storage where OPFS cannot
be written, and reads from the network where neither works ([cache](docs/cache.md)).

### In a worker

The same in a Web Worker, so loading, prefill and decode never block the page
([worker](docs/worker.md), [examples/worker.html](examples/worker.html)):

```ts
// llm.worker.js
import { serveWorker } from 'bitgpu/worker/host'
import { openModelCache } from 'bitgpu/cache'
serveWorker({ cache: openModelCache })
```

```ts
// the page
import { connectWorker } from 'bitgpu/worker'
import { preset, engineOptions, chatOptions } from 'bitgpu/models'

const p = preset('bonsai-1.7b')
const client = connectWorker(new Worker(new URL('./llm.worker.js', import.meta.url), { type: 'module' }))
const chat = await client.load({ engine: engineOptions(p), chat: chatOptions(p), cache: {} })
for await (const t of chat.stream([{ role: 'user', content: 'Hi!' }])) out.append(t)
```

### Checking support and surviving device loss

`checkWebGPU()` says before any download whether the browser has WebGPU and what its adapter
allows, and `checkModelFit(support, preset)` whether a model's buffers fit that adapter
([engine](docs/engine.md#before-loading-checkwebgpu-and-checkmodelfit)). The browser can take
the GPU device away at any time; `createRecoverableChat` in `bitgpu/chat` (or `recover` in a
worker's `load()`) then loads the model again and the conversation goes on
([chat](docs/chat.md#surviving-a-lost-gpu-device-createrecoverablechat)). Tell the errors apart
by name: `err.name === 'DeviceLostError'` holds whichever entry or worker the error came from;
`instanceof` also holds when every entry comes from one copy of the package (a bundler, or a
CDN that keeps the package's shared files shared).

### Without the presets

The repo has a manifest for every supported model under [`models/`](models/). The weights
stream from the Hugging Face Hub, so there is nothing to convert or host:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'

const REPO = 'https://cdn.jsdelivr.net/gh/stfurkan/bitgpu@v0.32.0/models/bonsai-1.7b-gguf'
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
(`npm run bench`, on a MacBook Air M1 with 8 GB of RAM, Chrome 159; the mean of two runs):

| | transformers.js 4.3.2 (`dtype: 'q1'`) | bitgpu 0.30.1 |
| --- | --- | --- |
| decode | 18.9 tok/s | 115 tok/s |
| prefill, 156 tokens | 4.6 s | 0.43 s |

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
- tool calling, with the call held to the tool's declared name and parameter schema (`tools`);
  `maxToolCalls` with `stopAtMaxToolCalls` ends the reply right after the last call allowed
- warming the system prompt and tools before the first turn, on every template (`prewarm`); a
  turn that edits or drops earlier turns, a thinking turn and the first turn after `reset()`
  reprefill only what the KV cache does not already hold (`reusedTokens`)
- counting a prompt's tokens, pictures included before they are encoded (`countTokens`)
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

- `checkWebGPU(options?): Promise<WebGPUSupport>` - before any download: whether the browser has
  WebGPU (`available`, else a `reason`) and what its adapter allows (buffer limits, `f16`,
  `subgroups`). Asks for an adapter as `createEngine` does, makes no device, never throws, and
  works in a worker.
- `checkModelFit(support, need, sizing?)` - whether a model's buffers fit that adapter: `{ fits:
  'yes' | 'no' | 'unknown', reason? }`, for a `bitgpu/models` preset or any `{ largestBufferBytes,
  gpuBytes? }`. With `sizing` (`{ maxSeqLen?, kvCache? }`, a preset) it sizes that load (the
  largest buffer at that window and cache precision, the weights plus a full KV cache for memory)
  and returns those figures as `sized` ([engine](docs/engine.md#before-loading-checkwebgpu-and-checkmodelfit)).
- `createEngine(options: EngineOptions | string): Promise<Engine>` - load a model. A bare string is
  treated as `modelUrl`.
- `engine.generate(promptTokenIds, options?)` - generate tokens. Greedy by default; sampling, streaming
  (`onToken`), EOS (`stopTokens`), cancellation (`signal`) and cross-turn cache reuse (`reuseCache`) are
  all supported. `maxTokens` is clamped to the KV window. With `reusePrefix` the ids are the whole
  prompt and the engine keeps what its cache still holds of it, exactly (on hybrid models from a
  recurrent-state checkpoint, `stateCheckpoints`), and prefills the rest; `reusedTokens` in the
  result says how much it kept ([engine](docs/engine.md#reuse-prefix)). See the published
  `EngineOptions` / `GenerateOptions` types for the full option shapes.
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
every call after it fail with it) are exported. Branch on `err.name` (and `err.info` of a
`DeviceLostError`): the name holds for an error from any entry and from a worker, `instanceof`
only where they share one copy of the classes.

## Browser support

WebGPU with compute is required (a clear `WebGPUUnavailableError` is thrown otherwise).

| Browser | Path | Notes |
| --- | --- | --- |
| Chrome / Edge (desktop) | subgroups when uniform 32/64, else workgroup fallback | fastest path |
| Safari 26+ (macOS/iOS) | workgroup fallback (Safari has no subgroups before 27.3), kernels compiled with their loops written out | about two thirds to three quarters of Chrome's decode speed on the same Mac ([why](docs/engine.md#webkit)) |
| Firefox 162 (macOS) | workgroup fallback (Firefox has no subgroups) | works without flags on the hardware GPU (tested on an M1); the same tokens as Chrome on the checks run there; decode at a third to a half of Chrome's speed, prefill at a quarter, pictures at under half ([numbers](docs/engine.md#firefox)). Other platforms not measured |
| Android Chrome | device-dependent | works where WebGPU is exposed; VRAM limits apply |

The engine has no DOM dependencies and WebGPU is available in workers, so the whole stack runs
off the main thread: `bitgpu/worker` does it ([above](#in-a-worker)), and
[examples/worker.html](examples/worker.html) with its worker file
[examples/worker.js](examples/worker.js) is a complete example whose page stays at full frame
rate through load, prefill, and decode.

## CDN

```html
<script type="module">
  import { createEngine } from 'https://esm.sh/bitgpu'
  // or: https://cdn.jsdelivr.net/npm/bitgpu/+esm
</script>
```

## Content-Security-Policy and cross-origin isolation

bitgpu runs no `eval`, `new Function` or WebAssembly (chat templates are interpreted, not
compiled to code), so a page needs neither `'unsafe-eval'` nor `'wasm-unsafe-eval'`. A policy has
to allow where the files come from; with the `bitgpu/models` presets and bitgpu from esm.sh:

```
default-src 'none';
script-src 'self' https://esm.sh;
connect-src 'self' https://huggingface.co https://*.hf.co https://cdn.jsdelivr.net;
worker-src 'self' https://esm.sh
```

- `connect-src`: `huggingface.co` serves weights, tokenizer files and vision files; for weights
  and vision files it answers with a redirect to a host under `hf.co` (`us.aws.cdn.hf.co` when
  this was checked; it can differ by region), which `fetch` follows under the same directive,
  hence `https://*.hf.co`. `cdn.jsdelivr.net` serves the presets' manifests and aux files. Load
  your own files from elsewhere and list that host instead. Nothing else is fetched.
- `script-src`: where bitgpu itself comes from (`'self'` when you bundle it).
- `worker-src`: the worker file of `bitgpu/worker`, which must be on your origin (a module worker
  from another origin is refused: Chrome 159 throws a `SecurityError`, Firefox 162 fires `error`).
  When it imports bitgpu from esm.sh, list esm.sh here too: Firefox 162 checks a module worker's
  imports against `worker-src` (Chrome 159 against `script-src`). Send the worker file the same
  policy as the page; it is the worker's own.

bitgpu does not need cross-origin isolation (it uses no `SharedArrayBuffer`) and works under it.
With `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`:

- Every fetch is CORS mode without credentials. The Hub (its redirect target included), jsDelivr
  and esm.sh send `Access-Control-Allow-Origin`, which is what `require-corp` asks of a CORS
  request; a host of your own must send it too.
- The worker file must itself be served with `Cross-Origin-Embedder-Policy: require-corp`, or the
  worker does not start (an `error` event in Chrome 159 and Firefox 162). Its imports from esm.sh
  are CORS requests and need nothing more.
- `credentialless` works in Chrome and Firefox; Safari 27.2 does not isolate a page under it
  ([cache](docs/cache.md#cross-origin-isolation-coop--coep)).

Checked in Chrome 159 and Firefox 162 on an M1 with this policy plus COOP / COEP `require-corp`:
the page is `crossOriginIsolated`, fetches the 1.7B preset's tokenizer files, manifest and a
range of its weights (redirected to `us.aws.cdn.hf.co`), imports `bitgpu/models` from esm.sh,
renders and encodes a chat template with `bitgpu/chat`, and runs a module worker that imports
from esm.sh and fetches from the Hub; none of these raised a policy violation. Safari was not checked.
`npm run test:demo` runs both example pages, engine and worker included, under the policy above
(with the pages' own inline script and style by hash) in Chrome, and `npm run test:worker` and
`npm run test:cache` run under COEP `require-corp`.

## More

- [The engine](docs/engine.md): generation options, KV cache modes, integer decode, rolling window
- [The chat layer](docs/chat.md): JSON, tools, logprobs, snapshots, thinking, pictures in messages
- [Pictures](docs/vision.md): `bitgpu/vision`, sizes and timings, how it is checked
- [Models](docs/models.md): `bitgpu/models` presets, loading any supported GGUF, the offline converter
- [Model cache](docs/cache.md): `bitgpu/cache`, what is stored where and when
- [Worker](docs/worker.md): `bitgpu/worker` and `bitgpu/worker/host`
- [Weight format](docs/FORMAT.md)
- [Development](docs/development.md): tests, GPU gates, releasing

## License

MIT
