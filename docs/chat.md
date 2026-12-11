# The chat layer (`bitgpu/chat`)

Messages in, streamed text out: templates, JSON output, tool calling, logprobs, snapshots, thinking. Back to the [README](../README.md).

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

## Guaranteed-valid JSON (`format: 'json'`)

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

## Confidence (`logprobs`)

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

## Tool calling (`tools`)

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

## Conversation snapshots (`save` / `restore`)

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

## Pictures in messages

With a model that has a vision file and an encoder from [`bitgpu/vision`](vision.md), a
message's `content` can be a list of text and image parts instead of a string:

```ts
import { createVision } from 'bitgpu/vision'

const vision = await createVision(engine)          // fetched and compiled here, not before
const chat = await createChat(engine, { modelUrl, vision })
const photo = await (await fetch('/cat.jpg')).blob()
const first = { role: 'user', content: [{ type: 'image', image: photo }, { type: 'text', text: 'What is this?' }] }
const r = await chat.send([first])
await chat.send([first, { role: 'assistant', content: r.text }, { role: 'user', content: 'What colour is it?' }]) // extends the cache
```

- An image part takes anything the encoder does (a `Blob` or `File`, an `ImageBitmap`, an
  `<img>`, a canvas, raw pixels) or an already encoded picture (`await vision.encode(x)`).
- A source is encoded once and remembered by object identity: pass the same object on later
  turns and the follow-up extends the KV cache. A different object with the same pixels is
  encoded again and still extends the cache (the rows are compared by value).
- Several pictures per message and per conversation work; they are rendered where they stand in
  the list. System messages cannot hold pictures (the template refuses).
- `chat.save()` keeps the encoded pictures in the snapshot, and `chat.restore()` brings them
  back: a restored conversation continues without the encoder being loaded at all.
- `chat.countTokens()` counts a picture's image tokens once it has been encoded.
- The message text must not contain the placeholder token `<|image_pad|>` itself.

Without `vision`, only already encoded pictures are accepted. `bitgpu/chat` contains no vision
code: the encoder is a separate entry that an app imports only if it wants pictures.

## Ternary-Bonsai-2 and Bonsai-27B: thinking, sampling, reasoning effort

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

**Bonsai-27B** (the 1-bit hybrid) has two sets as well, exported as `BONSAI_27B_SAMPLING`. Its
GGUF header records temperature 1, top-p 0.95, top-k 20, the thinking-mode values, and that is
what its manifest's `sampling` carries (taken from the header unchanged). The model card
recommends temperature 0.5, top-p 0.85, top-k 20 for direct answers; the demo uses those, since
it offers no thinking switch for this model:

```ts
import { createChat, BONSAI_27B_SAMPLING } from 'bitgpu/chat'

await chat.send(messages, { ...BONSAI_27B_SAMPLING.nonThinking })               // temperature 0.5, top-p 0.85, top-k 20
await chat.send(messages, { think: true, ...BONSAI_27B_SAMPLING.thinking })    // temperature 1, top-p 0.95, top-k 20
```

Two more template switches pass through for the templates that have them (the Ternary-Bonsai-2
27B and 2.5 27B templates; other templates ignore them):

- `reasoningEffort: 'xhigh' | 'medium' | 'low'` - in thinking mode the template adds an
  instruction to the system block (`'xhigh'` is its default, `'medium'` adds none).
- `preserveThinking: false` - drop past turns' reasoning from the rendered history (the
  template keeps it by default). The reasoning of a past turn is the message's
  `reasoning_content`; fill it from `ChatResult.thinkText`.
