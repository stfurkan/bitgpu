# The engine

`createEngine`, `generate` and the options that change how a model decodes: KV cache storage, integer decode, the rolling window, speculation. Back to the [README](../README.md).

## Usage

```ts
import { createEngine } from 'bitgpu'

let engine
try {
  engine = await createEngine({
    modelUrl: 'https://cdn.example.com/bonsai', // dir with manifest.json + data/aux files
    onProgress: (p) => console.log(p.phase),
  })
} catch (err) {
  if (err?.name === 'WebGPUUnavailableError') {
    // render a "WebGPU not supported" fallback
  } else throw err
}

// Greedy by default; stream tokens, stop on EOS, cancel with a signal.
const result = await engine.generate(promptTokenIds, {
  maxTokens: 256,
  stopTokens: [151645],
  onToken: (id) => process.stdout.write(String(id) + ' '),
})
console.log(result.tokens, result.tokensPerSecond)

// Sampling (matches transformers.js v4.2.0 exactly): set a temperature above 0. (Up to 0.20 a
// temperature of exactly 1 meant greedy; it now samples the unscaled distribution.)
await engine.generate(promptTokenIds, { temperature: 0.5, topK: 20, repetitionPenalty: 1.15 })

// Extra warpers, all off by default (the draw is bit-identical to the plain sampler when unset):
// topP (nucleus over the top-K), minP (>= minP * top prob - robust for low-precision models),
// presencePenalty (flat subtraction on seen tokens - the Qwen3.5 family's anti-repetition knob).
await engine.generate(promptTokenIds, { temperature: 0.5, topP: 0.85, topK: 20, minP: 0.05, presencePenalty: 1.5 })
// penaltyLastN limits repetitionPenalty / presencePenalty to the last N tokens (default: the
// whole history; llama.cpp's default window is 64).

// DRY ("don't repeat yourself"): penalizes only tokens that would EXTEND a repeated sequence
// (exponentially in the repeat length), so verbatim loops break while ordinary word reuse is
// untouched. Off by default; sequence-breaker token ids exempt structural tokens (bitgpu/chat
// fills them from the tokenizer automatically). Not combinable with promptLookup.
await engine.generate(promptTokenIds, { temperature: 0.5, dryMultiplier: 0.8, dryAllowedLength: 2 })

// Top-n-sigma (arXiv 2411.07641): keep candidates within n standard deviations of the max logit,
// with sigma computed ON THE GPU over the full penalized logit vector (not a top-K estimate) -
// the cutoff adapts to how peaked the distribution actually is, which suits low-precision models.
// Off by default (bit-identical draw when unset). Typical n: 1.0-1.5.
await engine.generate(promptTokenIds, { temperature: 0.5, topNSigma: 1.0 })

// Penalties apply under greedy decoding too (penalized argmax, deterministic, no RNG),
// exactly like transformers.js greedy search:
await engine.generate(promptTokenIds, { repetitionPenalty: 1.15, noRepeatNgramSize: 3 })

engine.dispose()
```

### One call at a time, and inputs

The engine has one KV cache, so its calls run one at a time in the order they are made:
`generate`, `prefill`, `forward`, `saveCache` and `restoreCache` wait for the call before them.
`resetCache()` returns at once and takes its place in that order too: with no call running or
waiting it clears the conversation immediately, as before; otherwise the clear happens after the
calls made before it (and before the ones made after it), and `bitgpu/chat`'s `contextTokens`
reads 0 meanwhile. Up to 0.30.0 it cleared at once even under a running call, which could land
in the middle of it (a reuse turn on a hybrid model fed token 0 at position -1, a snapshot came
back without its tokens). So `engine.restoreCache(snap); engine.resetCache()` without an `await`
between them now ends with an empty conversation, and `engine.resetCache(); engine.prefill(ids)`
ends with the prefilled one, as it always did.

Calls check their inputs before they change anything, and refuse what 0.30.0 crashed on or
turned into garbage, with a `RangeError` or `TypeError` that names the input: token ids that
are not numbers in `[0, vocab)` (an id past the vocabulary, a negative one, NaN or null read a
wrong embedding row), a `maxTokens` that is NaN (or `Infinity` under `overflow: 'sinks'`), a
`topK` that is NaN or not a whole number when it is used (sampling, penalties, a
`candidateFilter`, `logprobs`), a `repetitionPenalty` that is not above 0, `seed: Infinity`,
and in `restoreCache` a snapshot whose ids, `data` or `roll.cacheLen` are not what `saveCache`
writes, or a delta snapshot under `overflow: 'sinks'`. `createEngine` refuses a `syncSteps` that
is not a whole number and a `maxSeqLen` that is NaN before it loads anything. What 0.30.0 ran
still runs, with the same tokens: typed arrays of ids, an id that is not a whole number (read as
its whole part), a `maxTokens` below 1 (prefill only) or `Infinity` (until the window is full), a
`topK` past the vocabulary or one that greedy decoding does not use, seeds that are NaN or
negative (seeded as 0). A fractional `maxTokens` of 1 or more is rounded up (0.30.0 gave that many
tokens with `promptLookup` and threw elsewhere), a fractional `maxSeqLen` is its whole part, and
the sizes in `promptLookup: { ngramSize, maxDraft }` are taken as whole numbers.

### Before loading: `checkWebGPU()` and `checkModelFit()`

`checkWebGPU()` asks for an adapter the way `createEngine` does, without creating a device, and
returns plain data (it can be posted from a worker, where it works too). It never throws: without
WebGPU it returns `available: false` and a `reason`.

```ts
import { checkWebGPU, checkModelFit } from 'bitgpu'
import { preset } from 'bitgpu/models'

const gpu = await checkWebGPU()
// { available, reason?, vendor?, architecture?, device?, description?, isFallback, f16,
//   subgroups, webkit, maxBufferSize, maxStorageBufferBindingSize, deviceMemoryGB? }
if (!gpu.available) showFallback(gpu.reason) // 'no-webgpu' | 'insecure-context' | 'no-adapter'

const fit = checkModelFit(gpu, preset('ternary-bonsai-2-4b')) // { fits: 'yes' | 'no' | 'unknown', reason? }
```

- `reason`: `'no-webgpu'` (no `navigator.gpu`), `'insecure-context'` (WebGPU exists only on https
  and localhost) or `'no-adapter'` (the browser has WebGPU but gave no adapter, or the request
  failed).
- `isFallback` is the browser's mark for a software adapter; `webkit` is Safari and every browser
  on iOS; `deviceMemoryGB` is `navigator.deviceMemory` where the browser has it (Chrome: rounded
  down to a power of two and capped at 8; Firefox and Safari do not report it).

`checkModelFit(support, need, sizing?)` takes what a `bitgpu/models` preset carries (pass the
preset, or any `{ largestBufferBytes, gpuBytes? }`):

| `fits` | when |
| --- | --- |
| `'no'` | WebGPU is unavailable; or `largestBufferBytes` is over the adapter's `maxStorageBufferBindingSize` or `maxBufferSize` (above WebGPU's guaranteed 128 MiB / 256 MiB) - the same rule and the same message with which `createEngine` refuses the load (`GpuOutOfMemoryError`) before any weight is fetched; or `deviceMemoryGB` is below 8 (not capped) and `gpuBytes` is over twice it |
| `'yes'` | the limits pass and `gpuBytes` is at most a quarter of `deviceMemoryGB` |
| `'unknown'` | the limits pass and memory decides: WebGPU reports no GPU memory figure, so only a load can tell (always the case in Firefox and Safari, and for weights over 2 GiB in Chrome) |

A preset's `largestBufferBytes` is at the engine's defaults (2048 positions, f32 cache); a larger
`maxSeqLen` makes the KV buffers larger. To check the load you will actually make, pass its
`maxSeqLen` and `kvCache` as a third argument (0.31.0):

```ts
const fit = checkModelFit(gpu, preset('bonsai-8b'), { maxSeqLen: 32768, kvCache: 'q8' })
// { fits, reason?, sized: { maxSeqLen: 32768, kvCache: 'q8', largestBufferBytes, kvBytes } }
```

The check then sizes the load by the engine's own arithmetic: the largest buffer is a layer's K
or V cache at the full `maxSeqLen` in that precision, or the largest buffer that does not depend
on the window (a weight buffer, a prefill activation, the logits scratch), whichever is larger;
the limit rule and its message are the engine's for that size. For memory it counts the weights
plus a full window of KV cache (`sized.kvBytes`: K and V on every layer that keeps a cache, with
q8's block scales), since the cache grows to that as the conversation does. `maxSeqLen` and
`kvCache` are read as `createEngine` reads them (unset: 2048 and `'f32'`; a fraction is floored;
`NaN` throws a `RangeError`), and `'f16'` is sized as `'f32'` where the engine stores f32 (the
hybrid models, or an adapter without `shader-f16`): `sized.kvCache` says which. Without the third
argument nothing changes: the preset's figures and the weights alone, as up to 0.30.4. A
`maxSeqLen` past the preset's `maxPositions` is `'no'`, with the reason `createEngine` refuses it
with (`maxSeqLen 65536 exceeds the model's max_positions (32768)`; the engine finds that only
after its device request and the weight buffers). Sizing
needs the preset's `buffers` (presets from `bitgpu/models` 0.31 on); a hand-made `need` without
them throws when a third argument is given.

For example, Bonsai-8B at 32,768 positions: an f32 cache is 9.0 GiB on top of its 1.08 GiB of
weights, a q8 cache 2.5 GiB. `npm run test:webgpu:browser` checks in Chrome and Firefox that the
engine refuses exactly the presets `checkModelFit` calls `'no'`, on the real adapter and on one
stubbed to the minimum limits (where the 27B ternary models, the 9B and the ternary 4B do not
fit), at the defaults and at six `maxSeqLen` / `kvCache` settings up to 262,144 positions, and
that the engine asks for exactly the binding `checkModelFit` sizes; `npm run test:models:browser`
loads the staged models at six settings and compares the binding asked for, the largest buffer
and the K/V buffers created with `sized`.

### Load progress (`onProgress`)

`onProgress` receives `{ phase, loaded?, total? }`. The phases overlap, so treat the latest
event as the current status:

| Phase | When | `loaded` / `total` |
| --- | --- | --- |
| `'manifest'` | the manifest is being read | - |
| `'weights'` | first without byte counts when the weights request goes out, then with them while the weights file streams into GPU memory | bytes of the weights file |
| `'aux'` | the small aux file (lookup tables and sign vectors, 1.5 to 30 KB for the published models) downloads; only when it is fetched with a known length, not with an in-memory `aux` (`bitgpu/gguf`) or a `fetchArrayBuffer` override | bytes of the aux file |
| `'pipelines'` | the kernels compile (while the weights stream), and again if the weights finish first | - |

A progress bar for the download should follow `'weights'` events with byte counts. Up to
0.28 the aux file's byte counts came as `'weights'` events, so such a bar briefly showed the aux
file filling before the weights started; since 0.29 they are `'aux'` events. A handler that
switches over `phase` with no default branch now also sees `'aux'`.

### When the GPU device is lost

A browser can take the GPU device away from a page: a driver reset, a crash of the browser's GPU
process, the system reclaiming the GPU, and on some platforms a tab moved to the background.
Safari also loses it when one submission runs for about 3 seconds (the engine sizes its work to
stay well under that, see [WebKit](#webkit)), time spent waiting for memory the system swapped out
included (see [the buffer wake](#an-idle-engine-under-memory-pressure-the-buffer-wake)); such a
loss of Safari's GPU process can be reported with reason `'destroyed'`, which the engine reports
as a `DeviceLostError` like any loss it did not cause by `dispose()`. It has also lost it on very
heavy pages: the full
verify page (`examples/verify.html`) loses the device in its q8 section on Safari 27.2 on an M1,
since 0.24.1 at least.

After a loss:

- `engine.lost` resolves with `{ reason, message }` from the browser and `onDeviceLost` is called
  with the same object.
- Every engine call made afterwards fails with `DeviceLostError`: `generate`, `prefill`,
  `forward`, `saveCache` and `restoreCache` reject with it, `resetCache` throws it. The same holds
  for `bitgpu/chat` (`send`, `stream`, `prewarm`, `save`, `restore`, `reset`) and `bitgpu/vision`
  (`createVision`, `encode`) on that engine. `countTokens` and the tokenizer do not use the GPU
  and keep working.
- A call that was running or waiting in the queue when the device went away rejects with
  `DeviceLostError` as well, instead of waiting for GPU work that will never finish (in Chrome on
  an M1, within 1-7 ms of the loss in `npm run test:lost`; Firefox 162 reports a loss about 95 ms
  after it happens, and a call that fails in between waits up to 250 ms for that report before it
  gives its own error). Errors that cannot come from a loss skip that wait since 0.30.2: a call's
  refusal of its inputs (the [input checks](#one-call-at-a-time-and-inputs), a prompt past `maxSeqLen`, a
  snapshot that does not fit), what the call's `onToken` or `candidateFilter` throws, and in
  `bitgpu/vision` an encode refused before the tower runs (aborted, disposed, a picture or token
  range it cannot use) or aborted on its signal while it runs. They reject at once (0.30.1:
  251-253 ms later in Chrome on an M1, for every one of them).
- A loss while `createEngine` runs rejects it with `DeviceLostError` at once, wherever the load
  is waiting (up to 0.30.2 a loss after the weights were in could leave it waiting for good where
  the lost device never settles its GPU promises, as Safari can).
- `err.info` holds the browser's `reason` and `message`. Test `err.name === 'DeviceLostError'`:
  the name holds for an error from any entry, from `bitgpu/worker` and from a copy of the
  classes a CDN gave another entry, where `instanceof` would not.

The engine does not recover by itself. Dispose of it and create a new one; the weights download
again unless a `fetchStream` / `fetchArrayBuffer` override serves them from a cache (such as
`bitgpu/cache`). A conversation saved with `saveCache` (or `chat.save()`) before the loss
restores into the new engine. `createRecoverableChat` in `bitgpu/chat` does the replacing for a
chat ([details](chat.md#surviving-a-lost-gpu-device-createrecoverablechat)); by hand:

```ts
import { createEngine } from 'bitgpu'

try {
  await chat.send(messages)
} catch (err) {
  if (err?.name !== 'DeviceLostError') throw err
  engine.dispose()
  engine = await createEngine(engineOptions)
  chat = await createChat(engine, chatOptions)
}
```

`dispose()` is not a loss: it resolves `engine.lost` with reason `'destroyed'` without calling
`onDeviceLost`. Since 0.30.1 the calls running or queued when it is called, and every call made
after it, reject at once with a plain `Error` ("bitgpu: this engine was disposed"), not
`DeviceLostError`; `resetCache()` after it does nothing and does not throw. (Up to 0.30.0 those
calls ran on the destroyed device: a `generate` failed with a `mapAsync` AbortError, while a
`prefill` or `restoreCache` resolved as if it had done its work.)

### Rows in place of tokens (`embeds`)

`generate`, `prefill` and `forward` take `embeds: [{ at, rows, grid }]`: `rows`
(`[columns * lines, hidden]` floats) are fed in place of the embeddings of the placeholder
tokens at `[at, at + columns * lines)` of the prompt, with two-dimensional positions. This is
how a picture enters a Qwen3.5 (hybrid) model: `bitgpu/vision` produces the rows, and
`bitgpu/chat` places them ([pictures](vision.md)). A row of the block gets the positions (p0,
p0 + line, p0 + column) on the three RoPE axes, and the block advances the text position by
max(columns, lines), so after a picture a token's position is no longer its cache row; the
engine keeps that map with the conversation (through `reuseCache`, snapshots, resets and
aborted calls). A prompt without `embeds` runs exactly the code it ran before: the logits of
text-only prompts are bit-identical to 0.26.

<a id="reuse-prefix"></a>
### Reusing a prefix of the cache (`reusePrefix`, `stateCheckpoints`)

`generate(ids, { reuseCache: true })` appends: `ids` is the part after the cached conversation.
`generate(ids, { reusePrefix: true })` (0.32) takes the WHOLE prompt, keeps what the KV cache
already holds of it and prefills the rest: an earlier turn edited or dropped, a conversation
compacted to its system prompt and a summary, a new conversation after `resetCache()` that starts
with the same system prompt and tools. The result is the same as a fresh prefill of the whole
prompt: the same tokens and logits, the same cache bytes (`saveCache()` reads back what a cold
prefill leaves). `GenerateResult.reusedTokens` says how many prompt positions came from the
cache (with `reuseCache`, the cached conversation the call extended; with neither, 0).

What the engine keeps for this is a list of the leading cache rows known to hold exactly what a
cold prefill of their tokens writes, with their embedding blocks:

- rows a prefill wrote on top of such rows (a cold prompt, a `reuseCache` turn on an exact
  conversation, the part a `reusePrefix` call prefilled, `prefill()`);
- on the dense models, rows a decode step wrote too, where the load-time self-check found the
  integer prefill's rows and the decode steps equal bit for bit (it compares the logits of a
  five-token prompt both ways; the outcome is stored with the tuning record, and a record from
  before 0.32 is checked again once);
- only with the integer prefill kernels, whose rows do not depend on how the prompt is cut into
  segments. The float prefill GEMMs round differently in their tiled and multi-row forms, so
  with `activation: 'f32'` or `'f16'`, after integer decode turned itself off, and on the 1-bit
  hybrid (Bonsai 27B: its decay and beta projections run the float kernels) nothing is kept and
  `reusePrefix` prefills the whole prompt.

The list survives `resetCache()` (the rows are untouched) and is cut wherever the rows are
written again: by a call that starts writing below its end, an aborted prefill (its completed
segments stay), `forward()` and the debug calls (everything), `restoreCache()` (a snapshot's rows
may come from decode steps or from another engine, so none of them is kept; a delta snapshot
keeps the prefix below its base), a rolling window's eviction (`overflow: 'sinks'`: reuse works
until the window first rolls) and integer decode turning itself off. A prompt keeps the longest
common prefix with the list, minus at least its last token (which is fed again for its logits);
an embedding block before the cut must be the same block in both (position, grid and rows), and
a block that crosses the cut moves it to the block's start.

The hybrid (Qwen3.5) models also need the recurrent state at the position reuse starts from, and
it cannot be rewound. So they keep copies of it, checkpoints, taken at the end of a prefill that
started on exact rows, and a `reusePrefix` prompt starts from the latest checkpoint within its
common prefix (the attention layers' K/V is simply cut there), else from position 0.
`stateCheckpoints` (an `EngineOptions` member) sets how many:

| `stateCheckpoints` | checkpoints kept |
| --- | --- |
| `1` (default) | the one at the end of `prefill()` (what `bitgpu/chat`'s `prewarm()` warms), replaced by the next `prefill()` |
| `N > 1` | that one, plus up to N - 1 taken at the end of other prompts prefilled from exact rows (cold prompts, `reusePrefix` prompts); over N - 1, the one closest to its predecessor is dropped, so those left stay spread over the conversation, and the prefill one is never dropped |
| `0` | none: `reusePrefix` prefills hybrid prompts whole |

A checkpoint is one GPU buffer, allocated only when the checkpoint is taken (a dense model, or a
hybrid that never takes one, allocates nothing), destroyed when the rows before it are written
again, when it is dropped, and by `dispose()` (and with the device on a loss). Its size is every
linear layer's recurrent and conv state; copying it in or out takes a few milliseconds:

| model | per checkpoint | copy, M1 |
| --- | --- | --- |
| Ternary-Bonsai-2 2B | 19.3 MiB | 1.3 ms |
| Ternary-Bonsai-2 4B, 9B | 50.3 MiB | 2.2 ms |
| Bonsai 27B, Ternary-Bonsai-2.5 27B | 149.6 MiB | 5.9 ms |

Decode-written rows of the hybrid models never count (a decode step's DeltaNet kernels differ
from a segment's), and a `reuseCache` turn appends after the previous reply, so a conversation
built by appending turns keeps exact rows and checkpoints only up to the end of its first prompt
(and its prewarmed prefix). `prefill()` itself also keeps what the rows hold of its prefix: a
`prewarm()` of the same system prompt again after a reset prefills nothing.

### KV cache modes (`kvCache`)

The KV cache is what grows with conversation length (~224 KB per position at f32 on
Bonsai-1.7B; `maxSeqLen` caps it). `kvCache` selects its **storage** precision - attention
arithmetic always stays f32, values are compressed once at cache-write:

| Mode | Bytes/value | Per token, Bonsai-1.7B | Requires |
| --- | --- | --- | --- |
| `'f32'` (default) | 4 | 224 KB | - |
| `'f16'` | 2 | 112 KB | `shader-f16` (silently falls back to f32 without it) |
| `'q8'` | 1.125 | 63 KB | nothing - works on every WebGPU adapter |

```ts
const engine = await createEngine({ modelUrl, kvCache: 'q8', maxSeqLen: 4096 })
```

`'q8'` stores 8-bit values with one f32 scale per 32-element block (llama.cpp q8_0-style, the
tier the wider ecosystem treats as near-lossless). Within any mode decoding stays exact and
deterministic (same seed -> same tokens; with float decode also cache reuse == full prefill -
see [integer decode](#integer-decode) for its note on reuse turns), but f16/q8 outputs are
**not guaranteed bit-identical to f32** - they are measured instead: the GPU gate compares
greedy continuations against f32 on every Bonsai size and both kernel paths, and q8 currently
agrees on the 32 gated tokens (67 to 96 of 96 over three short runs, by decode mode), 24/24 after a 400-token prompt and 48/48 after a
1500-token prompt (logits cosine >= 0.99997). Deep into a conversation `'q8'` and `'f16'`
decode faster than `'f32'`, because attention reads fewer bytes ([numbers](#deep-context)).
`'f32'` is the default because it is the exact one; `'q8'` is the opt-in for long
conversations and for memory. It holds a 3.5x longer window in the same VRAM, and its cost
and gain on the 1.7B (integer decode, Chrome 159, MacBook Air M1, 0.29) are:

| | `'f32'` | `'q8'` |
| --- | --- | --- |
| decode, 32-token prompt | 128 tok/s | 126 tok/s |
| decode after a 4000-token prompt | 39 tok/s | 65 tok/s |
| prefill, 4000 tokens | 19.5 s | 20.0 s |
| logits against `'f32'`, 150-token prompt | - | differ by up to 0.6 (cosine 0.99995) |

`engine.capabilities.kvCache` reports what is actually active.

<a id="integer-decode"></a>
### Integer decode (`activation: 'int8'`, the default)

Every model decodes with integer arithmetic by default, and
prefills with it too ([integer prefill](#integer-prefill)). Two things to know
before the details: a `reuseCache` turn is guaranteed token-identical to a cold prefill of the
same conversation only on the dense 1-bit models with integer prefill, and the first load on a
device takes one to two seconds longer (later loads do not). `activation: 'f32'` gives float
arithmetic, which keeps reuse == cold prefill everywhere and loads without the extra step.

Ternary-Bonsai-2 models decode with **integer arithmetic**. The input of every decode projection
is rounded to int8 (one scale per 32 values) by the pass that produces it - the Hadamard rotation
these models run anyway - and stored as bit planes; the matmul is then AND + popcount against
the ternary weights' own bit planes, with one float multiply per 32 weights. On an M1 that is
about twice the speed of the float kernels (which do one float multiply per weight):

| M1, tok/s | float decode | integer decode |
| --- | --- | --- |
| Ternary-Bonsai-2 2B, Chrome, greedy | 36.0 | **74** |
| Ternary-Bonsai-2 2B, Chrome, sampled chat (card settings) | 33.6 | **61** |
| Ternary-Bonsai-2 4B, Chrome, greedy | 17.2 | **37** |
| Ternary-Bonsai-2 4B, Chrome, sampled chat | 16.4 | **32** |
| Ternary-Bonsai-2 2B, Safari 27.2, greedy | 22.5 | **53** |
| Ternary-Bonsai-2 2B, Safari 27.2, sampled chat | 18.2 | **52** |

The 2B keeps that speed deep into a conversation: 74 tok/s for 128 tokens after a 429-token
prompt (sampled chat 59). A decode step's attention used to walk the cached positions one by
one, which cost a third of the step at that depth; it now gives every position its own thread.

(Float decode as it was before the integer path existed. The float kernels that remain as its
fallback, and behind `activation: 'f32'`, are slower than that - 29 tok/s on the 2B in Chrome,
16 in Safari - because the weights are now stored for the integer kernel.)

It needs no adapter feature (no subgroups, no `shader-f16`): the same kernel runs everywhere, and
on first load the engine times a few thread layouts of it on the model's own matrices and
keeps the fastest for this GPU and browser in IndexedDB (`tune: false` skips that). Every
layout computes the same values bit for bit, so tuning never changes a token. That first load
on a device takes about a second longer (2.7 s instead of 1.7 s for the 2B from disk: the
timing, the self-check below, and compiling the candidate layouts); later loads do not. Records
written before 0.29 are not read (the 1-bit hybrid's fused projections are other matrices, so
the key changed), so the first load after an upgrade times once more.

The integer sums are exact. What differs from float decode is the int8 rounding of the
activations, and it is measured, per model, against the float kernels on the same weights
(`node scripts/quality-int8.mjs <tag>`: 20,440 teacher-forced positions of WikiText-2, then task
checks, all greedy):

| integer vs float decode | gate | 2B | 4B |
| --- | --- | --- | --- |
| signal-to-noise of every projection (worst) | >= 38 dB | 42.7 dB | 41.9 dB |
| mean KL(float \|\| integer) | <= 0.002 | 0.00012 | 0.00013 |
| same top-1 token | >= 98.5 % | 99.26 % | 99.34 % |
| \|ln perplexity ratio\| | <= 0.005 | 0.00017 | 0.00011 |
| multiple-choice answers that flip (200) | <= 1.5 % | 0 | 0 |
| forced tool calls valid, and identical to float (20) | no worse than float | 20, 20 | 20, 20 |
| JSON-schema replies valid, float vs integer (10) | no worse than float | 10 vs 10 | 10 vs 10 |
| fact recalled from a long prompt (5) | no worse than float | 5 | 5 |

The larger models do not fit this 8 GB machine, so their runs are from an NVIDIA L4 (Chrome 158,
Linux / Vulkan), same script and gates:

| integer vs float decode, NVIDIA L4 | gate | 9B | 27B | 2.5 27B |
| --- | --- | --- | --- | --- |
| signal-to-noise of every projection (worst) | >= 38 dB | 41.5 dB | 39.0 dB | 39.2 dB |
| mean KL(float \|\| integer) | <= 0.002 | 0.00015 | 0.00008 | 0.00014 |
| same top-1 token | >= 98.5 % | 99.36 % | 99.56 % | 99.49 % |
| \|ln perplexity ratio\| | <= 0.005 | 0.00003 | 0.00024 | 0.00013 |
| multiple-choice answers that flip (200) | <= 1.5 % | 0 | 0 | 1 |
| forced tool calls valid, and identical to float (20) | no worse than float | 20, 20 | 20, 20 | 20, 20 |
| JSON-schema replies valid, float vs integer (10) | no worse than float | 10 vs 10 | 10 vs 10 | 10 vs 10 |
| fact recalled from a long prompt (5) | no worse than float | 5 | 5 | not run |

(The 2.5 27B run was stopped before its last check.)

In Chrome on Apple silicon, greedy decode reproduces llama.cpp's tokens on the gated prompt for
the 2B, 4B and 9B (48 of 48, on the M1 and on the hosted gate's GPU). That is not a guarantee,
and it depends on the GPU: in Safari, and in Chrome on NVIDIA (T4 and L4), the same 2B prompt
takes a different token at position 22, where the reference's top two candidates are 0.02 nats
apart. The 4B, 9B and both 27B models match all 48 on NVIDIA too, and float decode matches
everywhere.

Two checks guard the path at run time, and either one drops the engine to the float kernels
for good (`engine.capabilities.activation` then reads `'f32'`): at load, two decode steps must
give the float kernels' logits up to the rounding; and every decoded token's logit is read back
with the token and must be a finite, plausible number - if not, that step is redone in float
and nothing of it is kept.

The outcome of the load-time check is stored with the tuning record, so it runs once per
device, browser version and model. Up to 0.30.0 an engine with `maxSeqLen` under 5 ran that
check past its cache, failed it and stored the failure, which kept every later load of the
model in that browser on the float kernels; 0.30.1 stopped storing it. Since 0.30.2 records
carry a format number (`v: 2`), and a failed check in a record without it is checked once
more, with the stored layouts (no timing again), and stored again with the outcome: a device
whose check really fails is stored as failed, as before, and keeps the float kernels. That
recheck costs one load once, only where such a record exists: in Chrome on an M1, 1.7B loads
from disk in 0.72-0.75 s instead of 0.46-0.49 s, the 2B in 2.08-2.12 s instead of 1.69-1.78 s
(a load with no record at all: 0.84-0.87 s and 2.21-2.25 s). Records that passed are read as
before.

What to know:

- Within the mode decoding is exact and deterministic (same seed, same tokens). A token that
  was *decoded* does not leave bit for bit the state of the same token *prefilled* on these
  hybrid models (their recurrence kernels differ between the two), and int8 rounding can turn
  a last-bit difference into a different token - so a `reuseCache` turn is not guaranteed
  token-identical to a cold prefill of the same conversation (float decode keeps that
  guarantee; in practice the two agree). On the dense 1-bit models with
  [integer prefill](#integer-prefill) the guarantee holds.
- `activation: 'f32'` turns it off.

#### On the 1-bit models

The dense 1-bit Bonsai models (1.7B, 4B, 8B) run the same kernel, also by default since 0.22
(up to 0.21 they decoded in float). A 1-bit
weight is one sign bit, so the matmul is one AND + popcount per bit plane. These models have no
rotation to quantize in: a small kernel (`quant_planes`) does it, fused with the two RMSNorms
of a layer. Their activations fill a unit of 32 less evenly than rotated ones, so they are
rounded to sign + 8 magnitude bits (-255..255) instead of 7; a plane costs no measurable time.
The first load on a device is where the kernel is timed and self-checked, once per device and
browser version (`tune: false` skips the timing). WebKit is not timed: it takes one shape
([WebKit](#webkit)), so a first load there costs the same second as any other.

| M1, tok/s | float decode | integer decode |
| --- | --- | --- |
| Bonsai 1.7B, Chrome, greedy | 55 | **118** |
| Bonsai 1.7B, Chrome, sampled chat | 42.5 | **85-90** |
| Bonsai 1.7B, Chrome, greedy after a 429-token prompt | 50 | **94-98** |
| Bonsai 4B, Chrome, greedy | 25.8 | **57** |
| Bonsai 4B, Chrome, sampled chat | 23.1 | **47** |
| Bonsai 4B, Chrome, greedy after a 429-token prompt | 21 | **47** |
| Bonsai 8B, Chrome, greedy | 15.0 | **37** |
| Bonsai 8B, Chrome, sampled chat | 13.8 | **31.5** |
| Bonsai 1.7B, Safari 27.2, greedy | 25.3 | **75** |
| Bonsai 1.7B, Safari 27.2, sampled chat | 23.3 | **75** |

(Up to 0.21 a dense decode step's attention walked the cached positions in series, so decode
slowed down deep into a conversation: 20 tok/s on the 1.7B and 13 on the 4B after that
429-token prompt, 5.6 on the 1.7B at 1500 tokens of depth. Since 0.22 every decode step, float
or integer, in every KV mode, gives each cached position its own thread - the kernels the
hybrid models use - and the float 1.7B holds 27 tok/s at that depth, the integer one 52.)

<a id="deep-context"></a>
#### Deep into a conversation

A decode step's attention is the only part of it that grows with the context. Since 0.24 it
reads every cached key and value row once for all the query heads that share it (the models
use grouped-query attention: 2 to 4 query heads per stored head), along `head_dim` so that
neighbouring threads read neighbouring bytes, computes the softmax once per head, and sums
the values in chunks of 128 positions. With `'q8'` a block of 32 key values takes one multiply
by its scale. Integer decode, M1, Chrome 158, tokens per second (0.23 -> 0.24):

| tokens of context | 1.7B, `kvCache: 'f16'` | 1.7B, `'q8'` | Ternary-Bonsai-2 2B, `'q8'` |
| --- | --- | --- | --- |
| 40 | 115 -> 116 | 112 -> 116 | 74 -> 72 |
| 1000 | 78 -> 96 | 58 -> 99 | 61 -> 71 |
| 2000 | 57 -> 77 | 38 -> 84 | 53 -> 73 |
| 4000 | 37 -> 57 | 22 -> 62 | 42 -> 64 |

With the default `'f32'` cache the 1.7B runs at 67 tok/s 1500 tokens in (82 with `'f16'`, 95
with `'q8'`). `'q8'` used to be the slowest of the three at depth and is now the fastest: it
reads the fewest bytes. Prefill gains with it, since prefill rows go through the same kernels:
a 4000-token prompt on the 1.7B takes 23 s instead of 46 s with `'f16'` and 20 s instead of
80 s with `'q8'`.

Safari gained less from this change, because its decode step was bound by the matmuls rather
than by attention (0.24, 1.7B, Safari 27.2: 27 to 29 tok/s at 2000 tokens and 21 to 24 at 4000
with `'f16'`). Since 0.25 its matmuls are twice as fast ([WebKit](#webkit)): the 1.7B decodes
at 29 tok/s after a 4000-token prompt with the default f32 cache.

#### Sampled decode

Up to 0.23 a sampled step cost 2.5 to 3.5 ms more than a greedy one in Chrome, whatever the
options: the candidates were read back, the draw was made on the CPU and the token written
back before the next step could start. Since 0.24 the draw is a kernel (temperature, top-k,
top-p, min-p; repetition and presence penalties from a set of the conversation that stays on
the GPU), so sampled steps are chained and pipelined like greedy ones and run at greedy speed:
116 tok/s against 118 on the 1.7B (85-90 before), 75 against 77 on the Ternary-Bonsai-2 2B
(55-61 before). In Safari 27.2 a sampled step cost about 2 ms more than a greedy one and is
now level with it too (1.7B: 37 against 37.5 tok/s; 2B: 30 against 30).

The random numbers still come from the seeded generator, one per token, so a seed, the same
options and the same conversation give the same tokens. The draw is f32 where the CPU's is
f64: on the 1.7B it picked the CPU draw's tokens in 48 of 48 seeded runs over twelve option
sets, but a number that lands exactly between two candidates can pick the neighbour. Turns
that use `noRepeatNgramSize`, `penaltyLastN`, DRY, `topNSigma`, `logprobs` or a
`candidateFilter` (JSON, tools, thinking budgets in `bitgpu/chat`), or a `topK` outside
1..256, keep the per-step CPU draw.

#### On NVIDIA, and the three forms of decode attention

Measured on a Tesla T4, an L4 and an A100 (headless Chrome 158 on Linux / Vulkan, driver 580,
shared cloud VMs). The kernel tests and the model gates pass on all three, including
prefilled rows against decode steps bit for bit on the dense 1-bit models and every GPU-draw
check. None of the cards has `shader-f16`, so `'f16'` runs as `'f32'`.

Integer prefill against float prefill (0.23), milliseconds:

| prompt tokens | 1.7B, T4 | 8B, T4 | Ternary-Bonsai-2 2B, T4 | 1.7B, A100 | 8B, A100 | 2B, A100 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 159 -> 68 | 948 -> 412 | 347 -> 105 | 67 -> 36 | 194 -> 97 | 102 -> 56 |
| 156 | 576 -> 148 | 2804 -> 1062 | 672 -> 231 | 204 -> 54 | 747 -> 176 | 221 -> 98 |
| 512 | 2003 -> 523 | | 1971 -> 778 | 558 -> 160 | | 555 -> 296 |

0.24.0 made greedy decode slower on these cards on a short context (L4, Bonsai 1.7B: 300
tok/s on 0.23, 250 on 0.24.0; 10 to 20% on the A100) while it made it faster deep into a
conversation. The four attention stages of 0.24 are the fastest form on Apple silicon at
every context length, but on NVIDIA a short context is served best by the two light kernels
0.23 used, and a long one by a fused kernel. Since 0.24.1 the engine has all three, each
giving a prefilled row exactly the decode step's values, and picks by the adapter's vendor:

| form | kernels per layer | used |
| --- | --- | --- |
| four stages (`attn1_scores`, `_soft`, `_mix`, `_reduce`) | 4 | everywhere but NVIDIA |
| short form (`attn1_scores`, `attn1_softmix`) | 2 | NVIDIA, queries that see up to 1024 positions |
| fused (`attn1_flash`, then `attn1_flash_reduce` past 128 positions) | 1 or 2 | NVIDIA, beyond 1024 positions |

Which form a query takes depends only on how many positions it sees, so a prefill segment
that straddles 1024 positions still leaves what the decode steps would. Greedy decode on the
L4 by context depth, tokens per second (best of four runs per cell, two interleaved rounds):

| tokens of context | 1.7B: 0.23 | 0.24.0 | 0.24.1 | 8B: 0.23 | 0.24.0 | 0.24.1 |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | 270 | 230 | 275 | 117 | 103 | 116 |
| 1000 | 210 | 205 | 218 | 98 | 95 | 97 |
| 2000 | 154 | 175 | 186 | 77 | 85 | 89 |
| 4000 | 94 | 128 | 136 | 51 | 67 | 72 |

With `kvCache: 'q8'` the 1.7B runs at 195 tok/s at 4000 tokens (0.23: 116, 0.24.0: 176) and
the 8B at 88 (43, 82). The Ternary-Bonsai-2 2B, with few attention layers, is back at its
0.23 speed on a short context (about 220 tok/s; 0.24.0: 205) and unchanged deep (195 at 4000).
Sampled chat (temperature, top-k, top-p, repetition penalty) on the L4: 290 tok/s on the 1.7B
(0.23: 168), 115 on the 8B (82), 223 on the 2B (141), each level with greedy. The GPU draw
picked the CPU draw's tokens in 48 of 48 seeded runs on the 1.7B and on the 2B (T4, A100).

On the M1 the fused kernel is 5 to 10% slower than the four stages (1.7B, 4000 tokens: 50
against 54 tok/s) and the short form no faster at 40 positions and slower from there, which
is why Apple silicon keeps the four stages. Timing the forms at load, as the integer kernel
shapes are, was tried and dropped: the differences are 5 to 10% of a decode step, and within
a second or two they did not come out reliably on a shared cloud GPU. NVIDIA under D3D12
(Windows) and other vendors have not been measured; other vendors keep the four stages.

The same quality gate, on the real integer kernels (20,440 teacher-forced positions, then tasks):

| integer vs float decode | gate | 1.7B | 4B | 8B |
| --- | --- | --- | --- | --- |
| signal-to-noise of every projection (worst) | >= 38 dB | 44.6 dB | 44.7 dB | 44.5 dB |
| mean KL(float \|\| integer) | <= 0.002 | 0.00005 | 0.00004 | 0.00008 |
| same top-1 token | >= 98.5 % | 99.63 % | 99.68 % | 99.59 % |
| \|ln perplexity ratio\| | <= 0.005 | 0.00017 | 0.00021 | 0.00004 |
| multiple-choice answers that flip (200) | <= 1.5 % | 0 | 0 | 0 |
| forced tool calls valid, and identical to float (20) | no worse than float | 20, 20 | 20, 20 | 20, 20 |
| JSON-schema replies valid, float vs integer (10) | no worse than float | 10 vs 10 | 10 vs 10 | 10 vs 10 |
| fact recalled from a long prompt (5) | no worse than float | 5 | 5 | 5 |

Greedy decode reproduces the float kernels' known-good tokens on the gate prompt (32 of 32) on
all three models, in Chrome with and without subgroups, in Safari 27.2 (1.7B) and on the hosted
gate's GPU. As with the ternary models that is a measurement, not a guarantee.

The same two run-time checks guard it. With [integer prefill](#integer-prefill) a `reuseCache`
turn equals a cold prefill on these models (in Safari too since 0.25).

The 1-bit hybrid Bonsai-27B (since 0.28) runs its 1-bit projections through the same integer
kernels with no rotation, in decode and in prefill. The two small projections that set the
DeltaNet decay and beta stay on the float kernels, because their outputs steer the recurrence
state. A `reuseCache` turn is not guaranteed to equal a cold prefill on it. Since 0.29 the
projections of one input are one weight, as on the other models: gate|up with the SwiGLU in one
integer dispatch, q|k|v and in_qkv|z one dispatch each. That gives the same bits as running them
one at a time (0.28) and 1014 dispatches per decode token instead of 1222 (M1, Chrome 159; the
speed there, about 11 tok/s, is set by swapping the weights, not by the dispatches). On an
NVIDIA L4, three runs of each build in one session: integer decode 20.4 to 24.1 tok/s (median
21.0) with 0.28 and 22.8 to 25.1 (median 23.2) with 0.29, a 512-token prefill 3.70 to 3.79 s
and 3.58 to 3.62 s, the same tokens; float decode 12.9 and 13.0 tok/s. Its quality
run is from an NVIDIA L4 (Chrome 159, Linux / Vulkan), same script and gates:

| integer vs float decode, NVIDIA L4 | gate | Bonsai 27B |
| --- | --- | --- |
| signal-to-noise of every projection (worst) | >= 38 dB | 43.8 dB |
| mean KL(float \|\| integer) | <= 0.002 | 0.00004 |
| same top-1 token | >= 98.5 % | 99.64 % |
| \|ln perplexity ratio\| | <= 0.005 | 0.00010 |
| multiple-choice answers that flip (200) | <= 1.5 % | 1 |
| forced tool calls valid, and identical to float (20) | no worse than float | 20, 20 |
| JSON-schema replies valid, float vs integer (10) | no worse than float | 10 vs 10 |
| fact recalled from a long prompt (5) | no worse than float | 5 |

On that card integer decode runs at 23.7 tok/s against 13.0 with f32 activations, and a
512-token prompt prefills in 3.7 s against 9.0 s. Greedy replies to four text questions and to
a picture with a question are identical to llama.cpp's (a CPU build of commit 758aae5,
thinking off) with integer and with float arithmetic.

<a id="integer-prefill"></a>
#### Integer prefill

The prompt rows run the same arithmetic as the decode steps: a batched form of
the kernel (`matmul_pop_rows`: a thread takes four activation rows and two outputs and reads
each weight word once for all four), fed by the same quantizers. On the 1-bit models the
quantizer also stores each unit's sum of magnitudes, which the 1-bit product needs once per
block instead of recounting it per row.

Prefill time in milliseconds, MacBook Air M1, Chrome 158, float prefill -> integer prefill:

| prompt tokens | Bonsai 1.7B | Bonsai 8B | Ternary-Bonsai-2 2B |
| --- | --- | --- | --- |
| 16 | 90 -> **62** | 429 -> **276** | 161 -> **82** |
| 64 | 306 -> **210** | 2166 -> **1049** | 579 -> **280** |
| 156 | 851 -> **496** | 4327 -> **2692** | 925 -> **660** |
| 512 | 3053 -> **1891** | | 2752 -> **2425** |

The ternary gain shrinks from 64 rows on because the float path switches to its tiled kernel
there, which is nearly as fast.

On the dense 1-bit models every row of a prefilled segment gets the values the decode step
at that position computes, bit for bit: a row of `matmul_pop_rows` sums in `matmul_pop`'s
order, and the rows go through the decode step's attention kernels instead of the serial
prefill ones (those sum in another order, and int8 rounding turns a last-bit difference into a
different token now and then; this adds about 12 % to the prefill of a 156-token prompt and
nothing measurable to a segment 1200 tokens into a conversation). Two things follow:
a `reuseCache` turn equals a cold prefill of the same conversation, as with float decode, and
`promptLookup` works under integer decode. The gate checks the logits of prefilled rows
against the decode steps', and because they are equal, the quality table above covers
prefilled prompt tokens too. On the hybrid Ternary-Bonsai-2 models the rows are not bit for
bit the decode steps' (the DeltaNet layers use different kernels for a segment and for a
step), so there the reuse guarantee does not hold.

On the hybrid models the DeltaNet recurrence of a prefill segment runs `deltanet_scan`: one
workgroup per 32 value columns of a head, tokens in series inside it, each thread holding 32
rows of the state. Up to 0.31 its row loops were bounded by the key head dim read from a
uniform, and the state lived in memory instead of registers: 22 us per token per layer on an M1,
about a tenth of a Ternary-Bonsai-2 prefill. Since 0.32 the pipeline is built for the model's
head dim (an override constant), the state stays in registers and the scan takes 6 us, with
the same results bit for bit (the kernel test runs it against the 0.31 form,
`shaders/reference/deltanet_scan_uniform.wgsl`, at head dims 128 and 64). Prefill, Chrome on
an M1 Air: the 2B at 2,048 tokens 8.78 -> 8.18 s, the 4B at 512 tokens 5.67 -> 5.29 s. On WebKit
the state-row loops are also written out (see the unrolled kernels below): the 2B at 256 tokens
1.24 -> 1.14 s in Safari 27.2. Decode runs `deltanet_recur1` and is unchanged.

The Hadamard rotation that feeds every ternary projection also quantizes its output for the
integer kernels (`hadamard_wg`, flag 64). Up to 0.31 one thread per 32-element unit found the
unit's largest magnitude and then built its eight words (signs and seven magnitude planes) in a
chain of about 290 steps, with most of the workgroup's 256 threads idle; since 0.32 one thread
per word does it, each quantizing the unit's 32 values itself (the same arithmetic, so the same
bits; the kernel test compares the two forms). Chrome, M1 Air: the 2B's 512-token prefill
1.96 -> 1.93 s, the 4B's 5.21 -> 5.16 s and its decode 38.4 -> 38.9 tok/s; Safari unchanged.

At load, next to the decode self-check, a five-token prefill must give the decode steps'
logits; failing that, prefill stays on the float kernels (`globalThis.__POP_PREFILL = false`
forces the same).

Up to 0.24 WebKit kept the float prefill kernels, because the batched integer kernel was
slower there (Safari 27.2, M1: 0.58x on the 1.7B). Compiled with its inner loops written out
it is 2.5 times faster than they are, so since 0.25 WebKit prefills in integer too, with
every segment still sized to about one second (WebKit ends a GPU job at three).

<a id="long-prompts"></a>
#### Long prompts

A prefill segment runs its rows through the decode step's attention kernels, S queries per
dispatch. Up to 0.25 the query was the outermost index of those dispatches, so every query of
a segment walked the whole K and V cache again and a long prefill was bound by memory traffic,
not arithmetic: with the `'f32'` cache a 4000-token prompt on the 1.7B spent three quarters of
its time in attention. Since 0.26 the query is the innermost index: the threads that read one
key or value row sit next to each other and the row comes from memory once for all of them.
Each thread's arithmetic is the same, so the values are bit for bit what they were (the kernel
gate compares them), and the scratch buffers are sized as before (at most 32 MB each).

The hybrid Ternary-Bonsai-2 models used a serial kernel for the attention of a segment (one
workgroup per query, walking the positions with a workgroup reduction each). Their segments
now take the same staged kernels as their decode steps, so the six attention layers of the 2B
no longer dominate a long prefill.

Prefill time in seconds, MacBook Air M1, default `activation`, 0.25 -> 0.26 (random token
ids; the greedy tokens after the prompt are the same on both versions in every cell):

| Chrome 159 | 1000 tokens | 4000 tokens | 8000 tokens |
| --- | --- | --- | --- |
| Bonsai 1.7B, `'f32'` | | 38.2 -> **19.6** | |
| Bonsai 1.7B, `'f16'` | 3.1 -> 3.1 | 21.4 -> **19.2** | 86.7 -> **57.3** |
| Bonsai 1.7B, `'q8'` | 3.1 -> 3.1 | 20.6 -> 20.0 | 71.8 -> **60.6** |
| Ternary-Bonsai-2 2B, `'f16'` | 5.4 -> **4.3** | 38.4 -> **18.5** | 125.7 -> **41.2** |
| Ternary-Bonsai-2 2B, `'q8'` | 5.5 -> **4.2** | 42.4 -> **18.8** | 133.4 -> **40.6** |

| Safari 27.2 | 1000 tokens | 4000 tokens | 8000 tokens |
| --- | --- | --- | --- |
| Bonsai 1.7B, `'f16'` | 3.4 -> 3.5 | 27.9 -> **20.4** | 106.2 -> **62.4** |
| Bonsai 1.7B, `'q8'` | 3.5 -> 3.5 | 28.6 -> **22.7** | 101 -> **73** |
| Ternary-Bonsai-2 2B, `'f16'` | 5.6 -> **4.5** | 38.4 -> **19.4** | 125.9 -> **42.6** |
| Ternary-Bonsai-2 2B, `'q8'` | 5.9 -> **4.5** | 44.7 -> **19.6** | 152.1 -> **44.1** |

The `'f32'` and `'f16'` caches gain the most because they are the largest; `'q8'` on the 1.7B
still fitted the GPU's caches at 4000 tokens and gains from 8000 on. What is left on the 1.7B
is the arithmetic itself, which grows with the square of the prompt. In Safari no waited
segment took longer than 1.2 s in any of these runs (WebKit ends a GPU job at three). The
fused form NVIDIA adapters run (`attn1_flash`) keeps its order: it has not been measured.
Sink mode (`overflow: 'sinks'`) took the new order in 0.29, when its scores kernels became the
default cache's ([unbounded conversations](#unbounded-conversations)).

The thread-per-row scores kernel (`attn1_scores`: WebKit's form of the stage at every depth,
and the short form elsewhere) also adds four key words per loop step, as (a + b) + (c + d),
before they join the running sum. The chain of dependent adds is a quarter as long, and
WebKit runs the stage 2 to 2.5 times faster (per layer, any cache mode). A decode step deep
into a conversation in Safari, 1.7B: 34 -> 38-40 tok/s at 4000 tokens, 24 -> 27-30 at 8000.
The sums differ from 0.25's in the last bit; prefill and decode use the same kernel, so a
prefilled row still equals the decode step's.

<a id="prefill-submissions"></a>
#### Prefill submissions and abort

A prompt is prefilled in segments of up to 256 tokens (fewer on the 27B, whose segment is
bounded by scratch memory); the engine waits for each segment before it encodes the next and
frees its scratch, and an `AbortSignal` is checked there. On WebKit a segment is one submission,
sized by time (WebKit ends a GPU job at three seconds). Everywhere else, since 0.32, a segment
is submitted a layer at a time, with at most two submissions queued on the GPU while the next
layer is encoded, and the signal is also checked between two submissions. The dispatches and
their order are the same, so the K/V and the recurrent state are equal bit for bit (the engine
gate compares them with `__PREFILL_SPLIT = false`, one submission per segment). An abort no
longer waits for the end of a segment: on an M1 Air a 256-token segment of the Ternary-Bonsai-2
4B is 2.9 s of GPU work, and a 2,048-token prefill aborted at a random point settled 1.2 to
1.9 s after `abort()` in 0.31 and 0.23 to 0.25 s now (the 2B: 0.5 s and 0.1 s; Firefox 162 on
the 2B: 2.3 to 3.8 s and 0.5 to 0.7 s). The CPU encodes while the GPU runs, so the prefill
also got 0 to 2 % faster. An aborted prefill drops the conversation as before (its K/V and
recurrent state are half written; the call settles with no tokens), so the next call, reusing
or not, prefills from the start; this now also happens to a prompt of one segment, whose abort
used to wait for the end of the prefill and land in the decode loop.

Measured before deciding, on the same M1 (2,048-token prefills of the 4B and 2B in Chrome 159
and Firefox 162, with a native Metal program submitting a small compute job and a 2560x1600
render pass every 16 ms beside them): no other process's GPU work waited longer than 20 ms in
any setting, the 0.31 segments of 2.9 s included, so macOS shares the GPU between processes
during a long prefill and pacing it buys no responsiveness there; time budgets per submission
as WebKit uses them cost the 4B 8 % at 500 ms and 66 % at 100 ms (segments that small run the
matmuls inefficiently), and they would also have made decode wait for each step.

<a id="webkit"></a>
#### WebKit

Up to 0.24 the same integer kernels ran three times slower in Safari than in Chrome without
subgroups on the same M1 (1.7B: 26.0 ms per token against 10.3). Safari has timestamp
queries, so the time could be placed: it was GPU time inside the kernels (22.1 ms against
8.0), not dispatches or command buffers - a decode step with every dispatch removed costs
1.6 ms in Safari and 1.3 in Chrome, and `syncSteps` from 1 to 16 changes nothing. Three
things in how WebKit compiles WGSL accounted for it:

- **Loops stay loops.** A loop iteration costs about 90 ns of latency there (30 in Chrome),
  and a local array indexed by a loop counter stays in memory: 4.7 times slower than in
  Chrome, while the same array indexed by literals is as fast as scalars. The integer matmuls
  keep their per-row values in such arrays.
- **Workgroup memory is zeroed a byte at a time**, about six times slower than Chrome does
  it: 21 us of a 45 us `quant_planes` dispatch, which held 11 KB.
- `unpack2x16float` is 1.5 times slower (Safari has `shader-f16`, so the scales are read as
  f16 and it is not used).

So on WebKit the engine compiles a listed set of kernels from a specialized source
(`src/unroll.ts`): the override constants a pipeline is built with become literals, and the
`for` loops whose trip count is then known are written out. The kernels' own sources are
unchanged and Chrome runs them as they are. The outputs are equal bit for bit, which the
kernel test checks for every listed kernel; two loops whose values changed in the last bit
when written out stay loops. And `quant_planes` packs each thread's partial plane words (4 KB
instead of 11), in every browser. Per dispatch, Safari 27.2 on an M1, microseconds:

| kernel (1.7B shapes) | Chrome | Safari, source | Safari, unrolled |
| --- | --- | --- | --- |
| `matmul_pop`, q/k/v | 22 | 74 | 30 |
| `matmul_pop`, gate and up | 53 | 164 | 75 |
| `matmul_pop`, down | 29 | 88 | 35 |
| `matmul_pop`, LM head | 743 | 2164 | 952 |
| `quant_planes` | 8 | 45 | 11 |
| `matmul_pop_rows`, gate and up, 32 rows | 1303 | 5548 | 1117 |

Unrolling is done per kernel and not everywhere: with its lane loop or its activation-row loop
written out as well, the batched kernel holds more values than a thread has registers and
runs two to five times slower, in Chrome as in Safari, and Chrome's compiler already unrolls
what pays (unrolled, its batched kernel was two to four times slower).

Safari 27.2 on a MacBook Air M1, default settings, 0.24 -> 0.25:

| | decode, tok/s | sampled chat, tok/s | prefill of 256 tokens, s | load, s |
| --- | --- | --- | --- | --- |
| Bonsai 1.7B | 37.5 -> **76** | 36.8 -> **75** | 1.86 -> **0.72** | 1.3 -> 1.0 |
| Bonsai 4B | 21.6 -> **44** | 21.3 -> **43** | 5.1 -> **1.9** | 2.9 -> 2.0 |
| Bonsai 8B | 13.7 -> **28** | 13.8 -> **29** | 13.3 -> **4.3** | 4.9 -> 3.9 |
| Ternary-Bonsai-2 2B | 30.5 -> **53** | 29.8 -> **52** | 2.18 -> **1.27** | 3.1 -> 2.5 |
| Ternary-Bonsai-2 4B | 16.9 -> **26** | 16.8 -> **27** | 7.7 -> **3.8-4.5** | 6.6 -> 7.6 |

A 1024-token prompt on the 1.7B prefills in 3.7 s instead of 25.6 s. Chrome on the same
machine is unchanged (1.7B: 97-105 tok/s on both versions in the same interleaved runs, a
256-token prefill 0.68 s). What is left of the gap is still in the integer matmuls (1.7B:
7.4 ms per token against 5.9).

WebKit also takes one kernel shape, a thread group of eight per output, instead of timing
candidates at the first load: with the loops written out the best shape moved, and the timing
was too noisy there to find it (its picks decoded 3-10% slower). The load-time self-check
still runs once and is stored. A record stored by 0.24 is not read (the key changed), so an
upgrade runs that check once more.

##### An idle engine under memory pressure: the buffer wake

When the system runs short of memory, macOS compresses or swaps out the memory of GPU buffers
that have not been used for a while: the weights and caches of an engine that sits idle (a chat
waiting for its user, a page in the background while other tabs or apps load). The next
submission that uses one of those buffers waits until all of it is back, however little of it
the kernels read: reading one word of a buffer pages in the whole buffer. In Safari that wait
counts toward the 3 second limit, so the first prefill segment after a pause can lose the
device although its own GPU work takes milliseconds. On a MacBook Air M1 with 8 GB, Safari 27.2,
with eight Bonsai-8B engines loaded and used one after another while a 1.7B engine sat idle for
about 45 s (swap at 12.7-13.2 GB), that first segment took 1.4 to 5.9 s and lost the device in
5 of 12 runs of 0.30.2. Weights just uploaded behave the same way: an 8B's first prefill there
took 1.0 to 7.2 s.

Since 0.30.3 the engine first reads one word of each of its buffers (weights, KV cache,
recurrent state), in small submissions it waits for one at a time, before the first call, before
the load-time check, and before any call that follows a pause of 2 s or more. In Safari only:
other browsers do not have the limit. The submissions are sized by time: the first takes at most
4 MB of buffers, each next one as many bytes as the one before managed in 0.5 s, at most twice
as many and never more than 16 MB (a buffer larger than that goes alone). Under the pressure
above, 16 MB took up to 0.7 s and 64 MB took 2.9 to 6.6 s (one of those lost the device), hence
the cap. The calls and their results are unchanged: the wake reads, it writes nothing, and
`npm run test:engine` forces it on every call in Chrome and Firefox and compares tokens, logits
and snapshot bytes with it off.

Measured on the same machine (swap 10.7-14.4 GB when the timed call started):

| idle engine, while other engines load and run | 0.30.2 | 0.30.3 |
| --- | --- | --- |
| Bonsai 1.7B, eight Bonsai-8B engines | first submission 2.1-3.3 s; device lost in 1 of 6 runs | wake: 23 submissions (351 MB), 1.5-3.7 s in all, the longest 0.19-2.1 s; first submission of the call 54-71 ms; no device lost in 6 runs (in one, Safari ended the page during the wake) |
| Bonsai 8B, ten Bonsai-4B engines | first submission 3.1-3.2 s; device lost in 3 of 3 runs | wake: 86-88 submissions (1250 MB), 8.7-11.9 s in all, the longest 0.55-0.73 s; first submission of the call 0.37, 0.39 and 2.9 s; no device lost in 3 runs |

Decode and prefill speed do not change (1.7B: 78.0 and 76.9 tok/s, a 512-token prefill 1.47 and
1.49 s; ternary 2B: 53.8 and 55.5 tok/s, 2.31 and 2.30 s; three interleaved rounds).

What it does not prevent:

- **One very large buffer.** A buffer is the smallest unit that pages in, so a submission that
  reads one is as long as that buffer's page-in (binding only a range of it does not help: one
  word at each 16 MB of the 8B's 74 MB buffer took 477, 1, 1, 0 and 1 ms). Under the pressure
  above the 1.7B's 37 MB embedding took up to 2.1 s alone, and an 8B's 74 MB embedding or head,
  just loaded, 4.2-7.3 s, which lost every device of the page. The largest buffers are the
  embedding and LM head matrices (37 MB on the 1.7B, 74 MB each on the 8B, 121-152 MB on the ternary 2B and 4B,
  242 MB each on the ternary 9B, 152-303 MB on the 27B models), and on the 27B models some fused
  weight matrices of 17-43 MB. Splitting them into smaller buffers at load would bound this; it
  is not done.
- **Memory swapped out again during the wake.** On the 8B the wake took 9-12 s under that
  pressure, and in one run the call's first submission still took 2.9 s: what was read first
  had been swapped out again by the time the call ran.
- **Safari ending the page itself.** Under the same pressure Safari has also ended the page's
  web process (the automation session reports "invalid session id"; no device loss is
  reported). Nothing in the page can prevent that.
- **The cost.** A call after a pause pays for the wake even when nothing was paged out
  (Safari 27.2, M1, a call of 8 tokens after a 3 s pause: 1.7B 217 -> 293 ms, ternary 2B
  298 -> 468 ms, three interleaved rounds each); a call within 2 s of the previous one does not wake.

#### On NVIDIA

Greedy decode in tokens per second, headless Chrome 158 on Linux / Vulkan, driver 580 (Colab
VMs; one run per card, December 2026). Before 0.22.2 integer decode failed its self-check on
these cards and the engine ran the float kernels.

| tok/s | T4: float | T4: integer | L4: float | L4: integer |
| --- | --- | --- | --- | --- |
| Bonsai 1.7B | 97 | **230** | 129 | **257** |
| Bonsai 4B | 48 | **113** | 74 | **142** |
| Bonsai 8B | 25.5 | **70** | 48 | **108** |
| Ternary-Bonsai-2 2B | 56 | **171** | 154 | **210** |
| Ternary-Bonsai-2 4B | 26.5 | **79** | 75 | **116** |
| Ternary-Bonsai-2 9B | 14.4 | **45** | 42 | **61** |
| Ternary-Bonsai-2 27B | 4.9 | **15.4** | 13.8 | **20.0** |
| Ternary-Bonsai-2.5 27B | 4.8 | **15.2** | 14.0 | **21.7** |

The kernel tests pass on both cards and on an A100 (the models were not run on the A100).

<a id="firefox"></a>
#### Firefox

Firefox 162 runs the engine on the hardware GPU without flags or settings, measured on a
MacBook Air M1 (macOS) with `npm run test:firefox`, December 2026; other platforms have not been
measured. It has no subgroups, so the engine takes the workgroup fallback kernels, and it gives
the same results as Chrome on what was checked: the 1.7B's fast package gate (48 checks: layer
outputs against the reference, the known-good greedy ids, sampler, cache reuse, prompt lookup,
chat), the 2B's 48 greedy tokens equal to llama.cpp's, a picture's rows within 4.6e-6 of numpy
(relative), and `DeviceLostError` for a device destroyed during a decode.

It is slower. Same machine, default settings, each run after a five-minute cool-down:

| MacBook Air M1 | Firefox 162 | Chrome 159 |
| --- | --- | --- |
| Bonsai 1.7B, greedy decode | 38-40 tok/s | 117-124 tok/s |
| Bonsai 1.7B, sampled decode | 10 tok/s | 89 tok/s |
| Bonsai 1.7B, first token of a 12-token prompt | 0.55 s | 0.06 s |
| Ternary-Bonsai-2 2B, greedy decode | 35 tok/s | 77 tok/s |
| Ternary-Bonsai-2 2B, prefill of 512 tokens | 8.9 s (57 tok/s) | 2.1 s (246 tok/s) |
| Ternary-Bonsai-2 2B, load from disk | 10.5-18 s | 2.3 s |
| a 300-token picture, 2B tower | 2.8 s ([untiled kernel](vision.md#cost)) | 1.2 s |

Two measurements say where the time goes. A page learns that a small GPU job has finished
100 ms after submitting it (99-101 ms, every time, with nothing else running; Chrome: 0.2 ms),
and a destroyed device is reported 92-96 ms after `destroy()` (Chrome: under 1 ms): Firefox
looks for finished GPU work on a timer, which costs most when the page waits on the GPU often,
as sampled decode does. And the GPU work itself takes longer: the engine's GPU timestamps put a
1.7B decode step's dispatches, each cut to one workgroup, at 12.3 ms in Firefox against 3.3 ms in
Chrome (which runs the subgroup kernels there).

Its limits differ from Chrome's on the same Mac: buffers and storage bindings up to 2 GiB (4 GiB
in Chrome) and 9 storage buffers per shader stage (10). The 2 GiB limit keeps no model in
`models/` from loading: the largest buffer any of the 12 manifests asks for is 304 MiB (the two
ternary 27B models), which the smoke test checks by stopping each load at its device request.
Whether the 27B models run in Firefox, given the memory, was not measured.

### f16 activation-compute (`activation: 'f16'`)

`activation: 'f16'` runs the decode matmuls with **f16 activations** (the 1-bit weights stay packed,
the accumulator and residual stream stay f32). It needs `shader-f16` + the subgroup path and silently
falls back to f32 without them, so it is always safe to request. On GPUs with **packed-f16 throughput
(NVIDIA / AMD)** it is a real decode win; on Apple it is ~neutral (the 1-bit GEMV is unpack- not
dot-bound), which is why it is opt-in rather than the default. It is measured **greedy-exact** against
f32 on every model - dense **and** the qwen3.5 hybrid. Asking for it replaces integer decode
(the default, and about twice as fast as either float mode on Apple silicon), so it is
for comparing against float arithmetic:

```ts
const engine = await createEngine({ modelUrl /* Bonsai-27B */, activation: 'f16', kvCache: 'q8', maxSeqLen: 4096 })
```

`engine.capabilities.activation` reports whether it engaged.

<a id="unbounded-conversations"></a>
### Unbounded conversations (`overflow: 'sinks'`)

By default a conversation that outgrows `maxSeqLen` throws. `overflow: 'sinks'` switches to a
StreamingLLM-style rolling window instead: the first `sinkTokens` positions (default 4, the
"attention sinks" that anchor the model's attention) plus the most recent window are kept, the
middle is evicted in batches, and generation or multi-turn chat continues indefinitely in fixed
memory - `maxTokens` is no longer clamped to the window:

```ts
const engine = await createEngine({ modelUrl, kvCache: 'q8', overflow: 'sinks', maxSeqLen: 4096 })
```

Implementation detail that matters: keys are cached **unroped** and rotated at read time by
their cache-relative position (the StreamingLLM reference scheme), so eviction is a plain
byte-exact compaction - nothing is ever re-rotated or, under q8, requantized. This is the
combination llama.cpp cannot offer (its context shift rewrites roped K in place and is
disabled for quantized K caches); here `q8 + sinks` is the flagship pairing: unbounded chat in
28% of the memory. The guarantees follow the mode philosophy: within-mode decoding is
exact and deterministic (same seed -> same tokens, across evictions; gated on real hardware),
and **before the first eviction f32+sinks is bit-identical to default f32**: the logits of a
150-token prompt and of the decode steps after it, gated bit for bit in Chrome and Safari. A
`'q8'` window quantizes unroped keys where plain `'q8'` quantizes roped ones, so its bits are
its own; it is held to the q8 bar (above). After an eviction the model genuinely forgets the
evicted middle - that is the trade, by design: prefer it over hard failure for open-ended chat; prefer `'error'` plus
prompt-side trimming when every token of context must count. Prompts longer than the window
still throw (`bitgpu/chat`'s `onOverflow` handles that side). Snapshots keep working - sink
mode saves version-2 snapshots (restore requires sink mode with the same `sinkTokens`).

What it costs, measured on the 1.7B before any eviction (integer decode, MacBook Air M1, the
same session; 0.28 -> 0.29):

| Chrome 159, tok/s | decode, 32-token prompt | decode after 4000 tokens | prefill, 4000 tokens |
| --- | --- | --- | --- |
| `'f32'`, no sinks | 128 | 39.5 | 19.5 s |
| `'f32'` + sinks | 88 -> **126** | 31 -> **38** | 32.6 -> **21.3 s** |
| `'q8'`, no sinks | 126 | 65 | 20.0 s |
| `'q8'` + sinks | 86 -> **126** | 41 -> **60** | 28.0 -> **22.7 s** |

| Safari 27.2, tok/s | decode, 32-token prompt | decode after 4000 tokens | prefill, 4000 tokens |
| --- | --- | --- | --- |
| `'f32'`, no sinks | 78 | 30.5 | 20.7 s |
| `'f32'` + sinks | 75 -> 76 | 29.5 -> **28.6** | 32.5 -> **23.8 s** |
| `'q8'`, no sinks | 71-73 | 44.5 | 22.7 s |
| `'q8'` + sinks | 72 -> 73-74 | 35.5 -> **42-43** | 31.4 -> **24.8 s** |

| NVIDIA L4, Chrome 159, tok/s (two runs) | decode, short prompt | decode after 4000 tokens | prefill, 4000 tokens |
| --- | --- | --- | --- |
| `'f32'`, no sinks | 283-307 | 129-130 | 3.6 s |
| `'f32'` + sinks | 171-180 -> **273-296** | 98-104 -> **128-135** | 4.1 -> 4.1 s |
| `'q8'`, no sinks | 283-308 | 181-190 | 4.0 s |
| `'q8'` + sinks | 170-181 -> **284-306** | 108-112 -> **159-167** | 4.8 -> **4.3 s** |

On NVIDIA a `'q8'` window has no fused scores-and-softmax form (the default cache's
`attn1_flash`); it runs the four stages, which is the 12 % it keeps below plain `'q8'` at 4000
tokens.

Up to 0.28 sink mode decoded one batch at a time (about 3 ms a token in Chrome at a short
context) and scored the keys with one thread per key row where the default cache uses
subgroups, summing each row in a long serial chain. In 0.29 a second batch stays in flight (a
batch that has to evict first waits for the one before it) and the scores kernels rotate each
key at read in the default's forms. Safari decodes one batch at a time with or without sinks
(its time budget), so there only the kernels changed. What is left is the rotation itself:
the cosine and sine tables are read with every key, which costs the most with `'q8'`, whose
keys are the smallest. With an f32 cache in Safari, deep into a conversation, the window now
decodes 3% slower than 0.28's, whose bits were not the default's: the exact form reads each
key word twice (as itself and as its partner's partner), and a form that read each once, with
the sums in the same order, did not give the default's bits on the M1.

### Speculative decoding: why only `promptLookup`

The engine speculates out of the box where it pays: `promptLookup` drafts from n-gram matches
in the prompt and verifies them in one batched pass, with auto-probation that measures the
break-even and bails when speculation does not help (output is bit-identical either way).
A draft is verified in a batch of prefill rows, so it needs prefill and decode to be the same
arithmetic: float decode, or integer decode with [integer prefill](#integer-prefill) (the
dense 1-bit models: 109 -> 155 tok/s on a repetitive prompt, 1.7B, Chrome on an M1, same
tokens). With integer decode over a float prefill (the fallback when the load-time prefill
check fails) `promptLookup` is ignored and every token comes from the integer kernels. It is not available on the hybrid models.

There is deliberately no draft-model / two-model mode, and the reason is measured, not
guessed: speculative decoding pays only when verifying k tokens in one batched pass costs
about one token's time - true for f16 models, whose decode is weight-bandwidth-bound, but not
for 1-bit models. The weight stream here is so small that batch-1 decode already saturates GPU
compute, so a k-row verify costs ~k single steps (measured: S=9 verify ~= 9.8x one step, and
even a perfect zero-cost drafter decoded slower than plain on the subgroup path). A full
in-engine two-model orchestration was built, gate-proven bit-exact, measured slower, and
removed - fast single-stream 1-bit decode and profitable speculation are the same budget,
already spent on the former. Where batching still wins (dispatch-latency-bound setups like the
no-subgroup fallback path) is exactly where `promptLookup`'s probation keeps it on.
