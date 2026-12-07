# bitgpu

A fast, dependency-free WebGPU runtime for **low-bit LLMs** in the browser.

Today it runs **1-bit (binary-weight)** and **ternary** models.
Reference targets are Bonsai **1.7B, 4B and 8B** (Qwen3 architecture, sign-packed binary linear
weights + 2/4-bit embeddings, tied or untied lm_head) - every size is gated bit-exact against the
reference forward on real hardware (the forward pass and prefill; decode defaults to integer
arithmetic, measured against the float kernels, and `activation: 'f32'` keeps float decode) - plus **Bonsai-27B** (Qwen3.5 *hybrid* backbone: a 3:1 mix of
gated-DeltaNet linear attention and gated full attention), validated to matching greedy tokens and
logits tolerance against transformers (its linear-attention recurrence keeps no fp64 path, so the
bar is greedy-exact rather than bit-exact). **Ternary-Bonsai-2 2B, 4B and 9B** (the same hybrid
backbone with ternary weights stored in a Hadamard-rotated basis) run from their published GGUF
files in any of the three packings (`Q2_0`, `PQ2_0`, `PTQ1_0`); each is gated against a numpy
reference and reproduces llama.cpp's greedy tokens. GPU-resident decode (greedy or sampled), streaming, EOS stop,
`AbortSignal`, cross-turn KV-cache reuse, optional f16/q8 KV-cache compression for long
contexts in less VRAM, conversation snapshots (save/restore across page reloads), and an
optional rolling window with attention sinks for unbounded chats in fixed memory. Runs the
fast subgroup path on Apple / NVIDIA /
recent AMD and falls back to a workgroup-reduction path everywhere else WebGPU is available.
Device limits are negotiated from the manifest: the dense models (1.7B, 4B, 8B) all run at WebGPU's
guaranteed minimums, and the 27B's ~152 MiB lm_head binding is requested only for that model.

**[DEMO](https://stfurkan.github.io/bitgpu/examples/chat.html)**: pick a model, let the weights
stream once from the Hugging Face Hub, and chat with it on your own GPU.

## Install

```sh
npm install bitgpu
```

ESM-only, zero runtime dependencies.

## Benchmark

Against the mainstream WebGPU path for the same model - transformers.js with `dtype: 'q1'` - on the
**identical** 1-bit Bonsai-1.7B weights, same GPU, same prompt, both in one page:

| | transformers.js 4.3.2 (`dtype: 'q1'`) | bitgpu 0.22 |
| --- | --- | --- |
| decode (64 tokens after the prompt) | 18.8 tok/s | **106 tok/s** (5.7x) |
| prefill (156-token prompt) | 4.9 s | **0.84 s** (5.8x) |

bitgpu's decode here is its default, integer decode (see [below](#integer-decode)); its float
decode (`activation: 'f32'`) measures 54 tok/s on the same run, 2.8x.

Point-in-time, one machine (Apple M1, Chrome 158 / WebGPU, 2026-12) - so treat it as a
ballpark, not a leaderboard. Reproduce it, or run your own model / GPU, with `npm run bench`
([examples/benchmark.html](examples/benchmark.html) loads both engines side by side and prints the
numbers). Weights are bit-identical across the two containers (the GGUF sign-bit stream equals the
onnx-community q1 export), so this measures the runtime, not the model.

## Quickstart - no conversion, no hosting

Ready-made manifests for all three Bonsai sizes are committed under [`models/`](models/); the
weights stream straight from the Hugging Face Hub. This runs as-is:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'

const REPO = 'https://cdn.jsdelivr.net/gh/stfurkan/bitgpu@v0.22.0/models/bonsai-1.7b-gguf'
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

The [demo](https://stfurkan.github.io/bitgpu/examples/chat.html) ([source](examples/chat.html))
is this quickstart as a single HTML file: model picker, streaming chat, JSON mode with a schema
editor, tool calling, cached downloads, and sessions that survive reloads (the KV cache is
snapshot into IndexedDB and restored - the conversation continues with no re-prefill).

## Usage

```ts
import { createEngine, WebGPUUnavailableError } from 'bitgpu'

let engine
try {
  engine = await createEngine({
    modelUrl: 'https://cdn.example.com/bonsai', // dir with manifest.json + data/aux files
    onProgress: (p) => console.log(p.phase),
  })
} catch (err) {
  if (err instanceof WebGPUUnavailableError) {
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

### KV cache modes (`kvCache`)

The KV cache is what grows with conversation length (~224 KB per position at f32 on
Bonsai-1.7B; `maxSeqLen` caps it). `kvCache` selects its **storage** precision - attention
arithmetic always stays f32, values are compressed once at cache-write:

| Mode | Bytes/value | KV memory | Requires |
| --- | --- | --- | --- |
| `'f32'` (default) | 4 | 1x | - |
| `'f16'` | 2 | 1/2 | `shader-f16` (silently falls back to f32 without it) |
| `'q8'` | ~1.125 | ~1/4 | nothing - works on every WebGPU adapter |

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
1500-token prompt (logits cosine >= 0.99997). Decode speed is close to f32 at any depth
(1.7B, float decode, 1500 tokens deep: 25 against 27 tok/s on an M1).
Reach for `'q8'` to run a 4x longer window in the same VRAM (or the same window on smaller
GPUs); keep the default `'f32'` when bit-exact reproducibility is the point.
`engine.capabilities.kvCache` reports what is actually active.

<a id="integer-decode"></a>
### Integer decode (`activation: 'int8'`, the default)

Every model except the 1-bit hybrid Bonsai-27B decodes with integer arithmetic by default. Two
things to know before the details: a `reuseCache` turn is no longer guaranteed token-identical
to a cold prefill of the same conversation, and the first load on a device takes one to two
seconds longer (later loads do not). `activation: 'f32'` gives float decode, which keeps
reuse == cold prefill and loads without the extra step.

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
| Ternary-Bonsai-2 2B, Safari 27.2, greedy | 22.5 | **31** |
| Ternary-Bonsai-2 2B, Safari 27.2, sampled chat | 18.2 | **28** |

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
timing, the self-check below, and compiling the candidate layouts); later loads do not.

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

The 9B has not had the 20k-token run (it does not fit this 8 GB machine without swapping); its
gate measures the worst projection at 40.8 dB. In Chrome, greedy decode still reproduces
llama.cpp's tokens on the gated prompt for all three models (48 of 48, on the M1 and on the
hosted gate's GPU). That is not a guarantee: in Safari the same 2B prompt takes a different
token at position 22 and then continues with the reference's next tokens.

Two checks guard the path at run time, and either one drops the engine to the float kernels
for good (`engine.capabilities.activation` then reads `'f32'`): at load, two decode steps must
give the float kernels' logits up to the rounding; and every decoded token's logit is read back
with the token and must be a finite, plausible number - if not, that step is redone in float
and nothing of it is kept.

What to know:

- Prefill is float, as before: only the decode steps are integer. Within the mode decoding is
  exact and deterministic (same seed, same tokens), but a token that was *decoded* leaves a
  state that differs from the same token *prefilled* by the int8 rounding - so a `reuseCache`
  turn is no longer guaranteed token-identical to a cold prefill of the same conversation
  (float decode keeps that guarantee; in practice the two agree, as the table says).
- `activation: 'f32'` turns it off.

#### On the 1-bit models

The dense 1-bit Bonsai models (1.7B, 4B, 8B) run the same kernel, also by default since 0.22
(up to 0.21 they decoded in float). A 1-bit
weight is one sign bit, so the matmul is one AND + popcount per bit plane. These models have no
rotation to quantize in: a small kernel (`quant_planes`) does it, fused with the two RMSNorms
of a layer. Their activations fill a unit of 32 less evenly than rotated ones, so they are
rounded to sign + 8 magnitude bits (-255..255) instead of 7; a plane costs no measurable time.
The first load on a device is where the kernel is timed and self-checked: 2.3 s instead of
0.6 s for the 1.7B in Safari, once per device and browser version (`tune: false` skips the
timing).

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
| Bonsai 1.7B, Safari 27.2, greedy | 25.3 | **39.5** |
| Bonsai 1.7B, Safari 27.2, sampled chat | 23.3 | **36.5** |

(Up to 0.21 a dense decode step's attention walked the cached positions in series, so decode
slowed down deep into a conversation: 20 tok/s on the 1.7B and 13 on the 4B after that
429-token prompt, 5.6 on the 1.7B at 1500 tokens of depth. Since 0.22 every decode step, float
or integer, in every KV mode, gives each cached position its own thread - the kernels the
hybrid models use - and the float 1.7B holds 27 tok/s at that depth, the integer one 52.)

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

The same two run-time checks guard it, and the same `reuseCache` note applies. The 1-bit hybrid
Bonsai-27B stays on the float kernels.

### f16 activation-compute (`activation: 'f16'`)

`activation: 'f16'` runs the decode matmuls with **f16 activations** (the 1-bit weights stay packed,
the accumulator and residual stream stay f32). It needs `shader-f16` + the subgroup path and silently
falls back to f32 without them, so it is always safe to request. On GPUs with **packed-f16 throughput
(NVIDIA / AMD)** it is a real decode win; on Apple it is ~neutral (the 1-bit GEMV is unpack- not
dot-bound), which is why it is opt-in rather than the default. It is measured **greedy-exact** against
f32 on every model - dense **and** the qwen3.5 hybrid. Asking for it replaces integer decode
(the default on the dense models, and about twice as fast as either float mode on Apple
silicon), so today it is for the hybrid Bonsai-27B, which has no integer kernels:

```ts
const engine = await createEngine({ modelUrl /* Bonsai-27B */, activation: 'f16', kvCache: 'q8', maxSeqLen: 4096 })
```

`engine.capabilities.activation` reports whether it engaged.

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
a quarter of the memory. The guarantees follow the mode philosophy: within-mode decoding is
exact and deterministic (same seed -> same tokens, across evictions; gated on real hardware),
and **before the first eviction f32+sinks is bit-identical to default f32** (gated against the
known-good ids). After an eviction the model genuinely forgets the evicted middle - that is
the trade, by design: prefer it over hard failure for open-ended chat; prefer `'error'` plus
prompt-side trimming when every token of context must count. Prompts longer than the window
still throw (`bitgpu/chat`'s `onOverflow` handles that side). Snapshots keep working - sink
mode saves version-2 snapshots (restore requires sink mode with the same `sinkTokens`).

### Speculative decoding: why only `promptLookup`

The engine speculates out of the box where it pays: `promptLookup` drafts from n-gram matches
in the prompt and verifies them in one batched pass, with auto-probation that measures the
break-even and bails when speculation does not help (output is bit-identical either way).
It belongs to float decode: a draft is verified in a float batch, so while integer decode is
active (the default on most models) `promptLookup` is ignored and every token comes from the
integer kernels - which are faster than a float speculation batch at its measured ceiling.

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

## Chat (`bitgpu/chat`)

The engine is deliberately ids-in/ids-out; `bitgpu/chat` is the batteries-included text layer on
top of it - messages in, streamed text out, still entirely on-device:

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'

const engine = await createEngine({ modelUrl })
const chat = await createChat(engine, { modelUrl }) // tokenizer files live next to the manifest

// Callback streaming:
const r = await chat.send(
  [{ role: 'user', content: 'Explain WebGPU in one sentence.' }],
  { onText: (delta) => ui.append(delta) },
)

// ...or async-generator streaming (the final result is the generator's return value):
const it = chat.stream(messages, { temperature: 0.5, topK: 20 })
for (let n = await it.next(); !n.done; n = await it.next()) ui.append(n.value)
```

It owns the whole pipeline the engine leaves to the caller: the model's own Jinja chat template,
tokenization, UTF-8-safe incremental decode streaming, `<think>` block routing (`think: true`
streams reasoning to `onThink`, never into the reply), EOS handling, and cross-turn KV-cache
reuse with exact token bookkeeping (a clean follow-up turn prefills only the delta;
`chat.prewarm(messages)` warms a static system prompt at load). `chat.reset()` forgets the
conversation.

`thinkBudget: N` caps the reasoning phase: after N generated think tokens only `</think>` may be
emitted, so the model wraps up and answers - "budget forcing", the practical way to run thinking
mode on-device where every token is slow. `thinkBudget: 0` keeps the thinking template but
suppresses reasoning entirely. `thinkEarlyStop: true` adds an ADAPTIVE cut that composes with the
hard cap: when the model has been decisively confident (top-1 vs top-2 logit gap) for a sustained
run of think tokens - the signature of rote continuation rather than active reasoning - the close
is forced early. Defaults were calibrated against the real Bonsai-27B on an A100 reference
(tools/eval-thinkstop-modal.py): unbounded thinking scored WORST there (67% accuracy, ~900 think
tokens, a third of the problems rambling forever), the adaptive stop reached 75% at ~244 tokens -
and a plain `thinkBudget: 128` scored best of all (83%). So: reach for the hard cap first; use
`thinkEarlyStop` (alone or composed with a generous cap) for mixed-difficulty workloads where a
single cap cannot fit every question. Pass `{ gap, window, minTokens }` to tune.

### Guaranteed-valid JSON (`format: 'json'`)

```ts
const r = await chat.send(
  [{ role: 'user', content: 'Describe France as JSON: capital (string), population_millions (number).' }],
  { format: 'json' },
)
JSON.parse(r.text) // never throws when finishReason === 'stop'
```

Constrained decoding: every candidate token is validated against an incremental byte-level JSON
machine before it can be sampled, so the reply is structurally guaranteed to be one complete,
valid JSON value (object or array root) - small 1-bit models free-form JSON unreliably, and this
removes that failure class entirely. Generation ends when the root value closes
(`finishReason: 'length'` means `maxTokens` cut it short - raise it).

Pass a **schema** and the shape is enforced token-by-token too - the model cannot open an object
where an array is required, stop at 1 item when 5 are demanded, invent keys, drift a type, or
answer outside an enum:

```ts
await chat.send(messages, { format: { json: { schema: {
  type: 'array', minItems: 5, maxItems: 5,
  items: { type: 'object', required: ['name', 'population'], additionalProperties: false,
           properties: { name: { type: 'string' }, population: { type: 'number' } } },
} } } })
// or guaranteed classification:  { properties: { mood: { enum: ['positive', 'negative', 'neutral'] } } }
```

Enforceable subset: `type` (incl. `integer`), `properties` / `required` /
`additionalProperties: false`, `items`, `minItems` / `maxItems`, string `enum`,
`minLength` / `maxLength` (code points), integer `minimum` / `maximum` (with prefix
feasibility, so the model can never be trapped mid-number), and `oneOf` as a **discriminated
union** - object branches sharing one required property whose single-value `enum` differs per
branch, e.g. a slide that is either `{type: 'bullets', ...}` or `{type: 'quote', ...}`; the
machine tracks the live branches until the discriminator commits. All nested to any depth.
Annotation-only keywords - `description`, `title`, `default`, `examples`, `$schema`, `$id`,
`deprecated`, `readOnly`, `writeOnly`, `$comment` - are **accepted and ignored** (they carry no
constraint), so a real MCP / OpenAI tool schema passes through unmodified and a property's
`description` still reaches the model via the chat template. Genuinely-constraining keywords the
enforcer does not implement (`pattern`, `format`, float ranges, general `oneOf`, `$ref`, ...)
**throw up front** - never silently ignored, because those would *look* enforced. The guarantee
is structural, not semantic: a schema makes the output parse into the right shape, not be true.
Built on the engine's generic `candidateFilter` hook (see `GenerateOptions`), which is open for
custom grammars.

### Confidence (`logprobs`)

Pass `logprobs: N` (engine or chat options) and every emitted token comes back with its TRUE
logprob plus the top-N alternatives - log-softmax over the full vocabulary, computed exactly via
a GPU log-sum-exp (one extra f32 readback per step, not a top-K approximation):

```ts
const r = await chat.send(messages, { logprobs: 5 })
const confidence = Math.exp(r.logprobs[0].logprob) // p of the first token; low = the model is guessing
```

Use it to flag low-confidence answers, build "are you sure?" UX, or detect when a
schema/tool filter had to force a token the model ranked poorly. Greedy output is bit-identical
with or without it; `promptLookup` is disabled for the turn.

### Tool calling (`tools`)

The model's own protocol, with the same enforcement guarantee as schema mode: a bitgpu tool call
**cannot be malformed** - once the model opens a call, the name is forced to one of your
declared tools and the arguments are forced through that tool's `parameters` schema,
token-by-token. Both Qwen wire formats are supported and auto-detected from the chat template:
the Qwen3 JSON shape (`<tool_call>{"name": …, "arguments": …}</tool_call>` - the dense Bonsai
models) and the Qwen3.5 XML shape (`<tool_call><function=…><parameter=…>` - the hybrid
Bonsai-27B), so the same `tools` array works across all of them. In the XML format each
parameter's VALUE is constrained by its own schema: a `number`/`integer`/`boolean`/`array`/
`object` parameter is forced to be exactly that (JSON grammar, including integer bounds and
array item schemas), a string `enum` is forced onto one of its literals, and a plain string is
free text held to its `minLength` / `maxLength` - the model cannot hand your tool `abc` where a
number belongs.

```ts
const tools = [{
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Get the current weather for a city.',
    parameters: { type: 'object', required: ['city'], additionalProperties: false,
                  properties: { city: { type: 'string' }, unit: { enum: ['celsius', 'fahrenheit'] } } },
  },
}]

const r = await chat.send(messages, { tools })
if (r.finishReason === 'tool_calls') {
  const call = r.toolCalls[0]                       // { name, arguments } - always valid
  const result = await runMyTool(call)              // executing is YOUR code, on YOUR terms
  const r2 = await chat.send([
    ...messages,
    { role: 'assistant', content: r.text, tool_calls: r.toolCalls },
    { role: 'tool', content: JSON.stringify(result) },
  ], { tools })                                     // extends the KV cache - no re-prefill
}
```

`toolChoice: { name: 'get_weather' }` **forces** a call to that tool as the entire reply - fully
enforced end to end, and the reliable way to use tools with small models. `'auto'` (the default)
lets the model decide, which is where model judgment comes in: a 1-bit model can call when it
should answer, or answer when it should call. Enforcement guarantees the call's *shape*, never
its *judgment* - keep tool sets small (2-3 tools), prefer forced calls when the UI knows one is
needed, and validate argument *values* in your executor. The engine never executes anything,
never loops, never retries: it returns a validated call and the app stays in charge (there is
deliberately no agent framework in here).

### Conversation snapshots (`save` / `restore`)

`chat.save()` captures the whole conversation - the engine's KV cache plus the chat's exact
token bookkeeping - as one structured-cloneable object; `chat.restore(snapshot)` brings it back,
so the next turn extends the cache as if the session never ended (no re-prefill of the history):

```ts
const snapshot = await chat.save()   // structured-cloneable: IndexedDB / OPFS / postMessage
                                     // (NOT JSON.stringify - the KV buffer would be lost)
// ...page reload: new engine + chat on the same model and kvCache mode...
await chat.restore(snapshot)
await chat.send([...savedMessages, { role: 'user', content: 'as I was saying...' }]) // cache reuse
```

Use it for instant conversation switching (save several, restore the active one) and for
resuming after a reload without re-prefilling a long history. Restore validates the model
architecture and `kvCache` mode and throws on mismatch; restoring is bit-identical to having
kept the conversation alive (gated on real hardware). Snapshot size scales with the KV mode
(~224 / 112 / 63 KB per cached token on Bonsai-1.7B at f32 / f16 / q8), which makes
`kvCache: 'q8'` the natural companion. The engine-level `engine.saveCache()` /
`engine.restoreCache()` are the same thing for ids-in/ids-out callers.

The two text libraries (`@huggingface/tokenizers`, `@huggingface/jinja` - pure JS, Apache-2.0,
see THIRD_PARTY_LICENSES.md) are inlined into `dist/chat.js` at build time, the same way the
engine inlines its WGSL: the package keeps **zero runtime dependencies**, and importing plain
`bitgpu` never loads any chat code. Rendering and encoding (including tool declarations, calls,
and responses) are verified byte-exact against transformers.js (`npm run test:chat`), and the
GPU gate proves the reuse paths bit-exact on real hardware. Prefer your own tokenizer? Skip
`bitgpu/chat` entirely - the engine API is unchanged.

### Ternary-Bonsai-2: thinking, sampling, reasoning effort

The Ternary-Bonsai-2 models reason by default in other runtimes; here `think` is off unless you
ask for it, like every other model. Their cards recommend different sampling per mode, which
`bitgpu/chat` exports as `BONSAI2_SAMPLING` (penalties over the last 64 tokens, as the cards say):

```ts
import { createChat, BONSAI2_SAMPLING } from 'bitgpu/chat'

// answer directly: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5
await chat.send(messages, { ...BONSAI2_SAMPLING.nonThinking })
// reason first: temperature 1, top-p 0.95, top-k 20, presence penalty 1
await chat.send(messages, { think: true, thinkBudget: 1500, maxTokens: 3072, ...BONSAI2_SAMPLING.thinking })
```

The cards advise against greedy decoding with thinking on (it can get stuck reasoning) and
note that reasoning can run to thousands of tokens: either leave room (`maxTokens`, `maxSeqLen`)
or cap it with `thinkBudget`. What the GGUF header itself records (`general.sampling.*`, the
thinking-mode temperature / top-k / top-p) is in the manifest as `sampling` and on
`engine.capabilities.sampling`; the engine never applies it on its own.

Two more template switches pass through for the templates that have them (the Ternary-Bonsai-2
27B and 2.5 27B templates; other templates ignore them):

- `reasoningEffort: 'xhigh' | 'medium' | 'low'` - in thinking mode the template adds an
  instruction to the system block (`'xhigh'` is its default, `'medium'` adds none).
- `preserveThinking: false` - drop past turns' reasoning from the rendered history (the
  template keeps it by default). The reasoning of a past turn is the message's
  `reasoning_content`; fill it from `ChatResult.thinkText`.

## Bring your own model

### Any supported GGUF, zero steps: `bitgpu/gguf`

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
`maxSeqLen: 4096` - or via its [committed manifest](models/) like the dense models. bitgpu runs its
**text trunk** (the model is multimodal; the vision path is out of scope). Text chat AND tool calling
work through `bitgpu/chat` unchanged - the Qwen3.5 template's XML tool protocol is auto-detected and
enforced like the dense models' JSON protocol (verified end-to-end on the real 27B) - but the GGUF
repo ships no tokenizer, so point `createChat` at
[prism-ml/Bonsai-27B-unpacked](https://huggingface.co/prism-ml/Bonsai-27B-unpacked)
for `tokenizer.json` + `tokenizer_config.json`. Recommended sampling (per the model card):
`temperature: 0.5, topP: 0.85, topK: 20`. It is a ~3.8 GB download and comfortably wants a 16 GB
(or larger) GPU budget - on an 8 GB laptop it runs but the weights spill to swap, so decode is slow.
A hybrid upside: its 48 gated-DeltaNet layers cost O(1) per token, so decode throughput stays nearly
flat as context grows (only the 16 full-attention layers scale with length) - a long-context
durability edge over a same-size pure-attention model.

**Ternary-Bonsai-2** (2B, 4B, 9B) loads the same way from any of its three packings, e.g.
`prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PQ2_0.gguf`. All three hold
the same weights and produce the same logits:

| packing | bits / weight | 2B file | load (2B, M1, from disk) | notes |
|---|---|---|---|---|
| `PQ2_0` | 2.125 | 517 MB | 1.7 s | plain 2-bit codes: fastest load; the [committed manifests](models/) |
| `Q2_0` | 2.25 | 547 MB | not measured | the type upstream llama.cpp reads |
| `PTQ1_0` | 1.75 | 429 MB | 2.6 s | 17% fewer bytes to download; expanded to 2 bits per weight while it streams |

So `PTQ1_0` wins a first visit on any ordinary connection (at 100 Mbit/s the 2B is ready in
35 s instead of 42 s, the 4B in 75 s instead of 90 s) and costs about a second per later load
(1.8 s on the 4B); the [demo](https://stfurkan.github.io/bitgpu/examples/chat.html) uses it.
The GGUF repos ship no tokenizer: point `createChat` at
[prism-ml/Ternary-Bonsai-2-4B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit)
for `tokenizer.json` + `tokenizer_config.json` (one tokenizer for the 2B, 4B and 9B). bitgpu
runs the text trunk. The 27B members of the family (Ternary-Bonsai-2-27B, 2.5-27B) use the same
code paths and are covered by synthetic tests only: they have not been run on a real GPU yet.
Activation `'f16'` currently falls back to f32 on ternary models.

The parse is gated: it must reproduce the committed manifests byte for byte AND an
engine built from it must reproduce the known-good greedy ids bit-exactly on GPU. Prefer the
committed [`models/`](models/) manifests when one exists (a `manifest.json` is smaller than a
GGUF header and caches better); `fromGguf` is for models nobody has converted yet.

### Offline converter

bitgpu loads its own small format instead of re-parsing the GGUF at every load: a
`manifest.json` (the architecture contract + every tensor mapped to a byte range) and a tiny
aux file, both produced ONCE from the GGUF - while the `.gguf` itself is used byte-for-byte
unchanged, so it can keep streaming from wherever it already lives (e.g. the Hugging Face Hub):

```sh
npm run convert:gguf -- --gguf <a 1-bit Q1_0 .gguf, or its URL>   # the .gguf itself stays the data file
```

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
[docs/FORMAT.md](docs/FORMAT.md); the full pipeline including regenerating the verification
fixtures for a new model: [tools/README.md](tools/README.md).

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
- `engine.resetCache()` - clear the cross-turn KV cache (start a fresh conversation).
- `engine.saveCache()` / `engine.restoreCache(snapshot)` - snapshot the conversation (KV cache
  contents + token history) as one structured-cloneable object and bring it back later,
  bit-identically - into this engine or a fresh one on the same model and `kvCache` mode. See
  the chat-layer `save()`/`restore()` below for the batteries-included version.
- `engine.capabilities` - detected GPU path (`useSubgroups`, `subgroupSize`, adapter info, limits).
- `engine.lost` - promise that resolves if the GPU device is lost (also via `onDeviceLost` option);
  create a new engine to recover.
- `engine.dispose()` - release GPU resources.

Errors: `WebGPUUnavailableError` (no WebGPU / no adapter) and `GpuOutOfMemoryError` (weight upload or
KV growth failed) are exported so you can branch on them.

## Browser support

WebGPU with compute is required (a clear `WebGPUUnavailableError` is thrown otherwise).

| Browser | Path | Notes |
| --- | --- | --- |
| Chrome / Edge (desktop) | subgroups when uniform 32/64, else workgroup fallback | fastest path |
| Safari 26+ (macOS/iOS) | subgroups on Apple GPUs | Metal; low dispatch overhead |
| Firefox | workgroup fallback | WebGPU shipped, but per-dispatch overhead is high; expect low throughput |
| Android Chrome | device-dependent | works where WebGPU is exposed; VRAM limits apply |

The engine has no DOM dependencies and WebGPU is available in workers, so the whole stack runs
off the main thread: [examples/worker.html](examples/worker.html) is a complete copy-paste
pattern (module worker + a four-message protocol) whose page stays at full frame rate through
load, prefill, and decode.

## CDN usage

```html
<script type="module">
  import { createEngine } from 'https://esm.sh/bitgpu'
  // or: https://cdn.jsdelivr.net/npm/bitgpu/+esm
</script>
```

## Development

```sh
npm run gen:shaders   # inline shaders/*.wgsl (+ generated f16 variants) -> src/shaders.generated.ts
npm run build         # tsdown -> dist (ESM + .d.ts)
npm run typecheck
npm run test:sampler  # sampler parity vs transformers.js v4.2.0
npm run test:pld      # prompt-lookup drafter unit checks
npm run test:chat     # bitgpu/chat: stream logic, orchestration, template/encode parity vs transformers.js
npm run check:publish # publint + are-the-types-wrong
```

### GPU verification gate

`examples/verify.html` re-runs the full bit-exactness + throughput suite (forward cosines vs the
committed reference fixtures in `test-fixtures/forward-<tag>/`, known-good greedy ids, sampler kernel
parity, determinism, KV reuse/growth, prompt-lookup identity, KV snapshot save/restore round
trips - including into a fresh engine - the f16/q8 KV-mode sections: within-mode exactness
plus greedy agreement vs f32 out to a 1500-token prompt, the rolling-window section:
pre-eviction bit-exactness, 600 tokens through a 192-token window, determinism across
evictions) against the **built package** and prints `PACKAGE OK` or `REGRESSION`.

It needs model weights, which are not committed. Stage the baseline model (Bonsai-1.7B,
~240 MB) into `examples/model-1.7b-gguf`:

```sh
npm run stage:model -- 1.7b-gguf             # downloads the pinned GGUF + tokenizer (or symlink your own dir there)
npm run build
npm run verify:headless                      # serves the repo itself + drives system Chrome headlessly
FAST=1 npm run verify:headless               # dev iteration: baseline model, core sections only (~3 min; NOT a release gate)
npm run test:27b                             # LIVE Bonsai-27B gate: streams the real 3.8 GB weights (nothing persisted),
                                             #   proves long-prompt segment parity + typed tool calling at real scale -
                                             #   the classes the tiny synth hybrid cannot catch (silent scratch-VRAM OOM
                                             #   only exists at ~31.5 MB/token). Run before releases touching the hybrid.
npm run stage:model -- t2-2b-gguf && npm run test:t2
                                             # Ternary-Bonsai-2 gate (also t2-4b-gguf, t2-9b-gguf as an argument): layer
                                             #   outputs and logits vs a numpy reference, greedy tokens vs llama.cpp, the
                                             #   chat layer end to end, the PTQ1_0 packing bit-identical to PQ2_0,
                                             #   integer decode engaged and within 38 dB of the float kernels
node scripts/quality-int8.mjs t2-2b-gguf     # integer decode's quality gate on a real model (about 40 min on an M1 for
                                             #   the 2B): per-projection SNR, then KL / top-1 / perplexity over 20k
                                             #   teacher-forced tokens against the float kernels, then task checks.
                                             #   Needs evaluation text (QUALITY_TEXT, see the script). Run it for a new
                                             #   ternary model, or after changing the quantizer or the integer kernel.
npm run test:safari                          # the real Safari via safaridriver: a long prompt on the real Bonsai-1.7B with
                                             #   default settings (WebKit kills GPU jobs that run 3 s - Chrome gates cannot
                                             #   see that). Needs Safari 26+ and "Allow remote automation". Local only (Safari
                                             #   on hosted CI Macs has no WebGPU adapter): run before every release.
```

**Which gate a change needs** is mechanical, not a judgement call: `npm run gate:level` compares
the working tree with the last release tag and prints `FAST` or `FULL`. It is an allowlist - `FAST`
(`FAST=1 npm run verify:headless`, local) only when every changed file is docs, a demo page, the
CPU-side chat layer, a workflow or an offline tool; anything touching the engine, the loaders, a
shader, a manifest, a fixture, the gate itself or the build is `FULL`.

**The full gate without a local GPU:** the on-demand `Model gate` workflow runs it on GitHub's
hosted Apple silicon runners, one job per model in parallel, with the weights fetched from the
Hub (pinned to a commit, SHA-256 checked, cached) by `scripts/stage-model.mjs`:

```sh
gh workflow run model-gate.yml                     # every model, on main (--ref <branch> for a branch)
gh workflow run model-gate.yml -f models=4b-gguf   # one model
gh run watch
npm run stage:model -- 4b-gguf                     # the same staging on a dev machine
MODELS=4b-gguf npm run verify:headless             # one staged model locally
```

The Safari gate and the 27B gate are not in that workflow (no WebGPU in hosted Safari; the 27B
does not fit a hosted runner) and stay local.

Or serve the repo root (`python3 -m http.server 8000`) and open
`http://localhost:8000/examples/verify.html` in a WebGPU browser and click Run. The release
workflow runs this gate on every model before publishing (see Releasing). CI on every push covers
the CPU-checkable parts (types, sampler math, drafter, chat, packaging) plus a real-GPU smoke job
on the hosted Mac runners that runs the two weight-free gates (test:kernels and test:hybrid). The headless driver also runs the baseline model once with
`?nosg=1` (the no-subgroup workgroup-reduction fallback used on Firefox and older adapters), so
that path is release-gated too - it is bit-identical to the subgroup path on the committed
known-good ids.

The gate is model-parametric: `verify.html?model=<tag>` loads `examples/model-<tag>` against
`test-fixtures/forward-<tag>`, and the headless driver automatically runs every staged variant.
Committed fixture sets: `forward-1.7b-gguf` (hidden 2048), `forward-4b-gguf` (hidden 2560) and
`forward-8b-gguf` (hidden 4096, untied lm_head) - so engine changes are checked against three
geometries, tied and untied; stage the extra weights with `npm run stage:model -- 4b-gguf 8b-gguf`. The chat-layer checks need
`tokenizer.json` + `tokenizer_config.json` in the staged model dir and skip loudly when absent.
To add fixtures for another model, run
`tools/reference.py --dump test-fixtures/forward-<tag>` on the converted work dir and record the
engine's greedy continuation as `known_good` in that set's `params.json`.

### Releasing

Publishing runs through GitHub Actions with npm trusted publishing (OIDC + provenance, no token).
After `npm run test:safari` passes locally (and `npm run test:27b` when the hybrid path changed): bump `version` in package.json, commit, then

```sh
git tag v0.1.1 && git push origin main v0.1.1
```

The release workflow then runs four jobs, each holding only the permission it needs:

1. `gpu-smoke` - the two weight-free real-GPU gates (`test:kernels`, `test:hybrid`) on a hosted
   Mac runner, on the tagged commit.
2. `model-gate` - the full model gate on every model (the `Model gate` workflow above), on the
   tagged commit. If one job flakes, "Re-run failed jobs" repeats only that one.
3. `publish` - re-runs the CPU checks, verifies the tag matches the package version, and
   publishes. It waits for `gpu-smoke`, `model-gate` and a reviewer's approval on the
   `npm-release` environment (Actions tab -> the run -> Review deployments).
4. `github-release` - creates the matching GitHub Release.

To rehearse without publishing, run the workflow manually (Actions tab -> Release -> Run
workflow): it does everything except the publish and the GitHub Release. Actions are pinned to
commit SHAs (Dependabot opens the update PRs) and dependencies install with `--ignore-scripts`.
The npm Trusted Publisher entry is tied to this repo, the file name `release.yml` and the
`npm-release` environment - renaming any of them breaks publishing.

The WGSL kernels live in `shaders/` and are inlined into the bundle at build time (no runtime
`fetch`). `scripts/gen-shaders.ts` does the inlining. It also generates the two families that
differ from a base kernel only in a storage type - the f16 K/V cache (`_kv16`) and f16 decode
activations (`_af16`) - by re-pointing the base's `alias kv_t = f32;` / `alias act_t = f32;`
line; the generated WGSL is written to `shaders/.generated/` for reading, and
`npm run test:kernels` runs every generated kernel against its base.

## License

MIT
