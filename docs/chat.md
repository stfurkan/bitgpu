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

Leaving a `stream()` loop early (`break`, `return`, a throw in the loop) aborts the turn as its
`signal` would: the engine stops at its next step, the turn is not kept in the KV cache, and the
next call runs at once (up to 0.30.0 the turn ran on to `maxTokens` and the next call waited).

**How full is the context?** `result.contextTokens` is the conversation's length in tokens when
the turn's generation ended: everything the engine's KV window held then (earlier turns kept in
the cache, a prewarm or a restored snapshot, this turn's input and its reply). Compare it with
`engine.capabilities.maxSeqLen` for a meter or to decide when to compact the history; it costs no
tokenization. It is that length also after a turn the chat does not keep in the cache (thinking,
a stop string, an abort, an empty reply, a tool call cut short; the next turn prefills the
conversation afresh, which can be shorter, e.g. without the reasoning), and after an `onOverflow`
retry it is the retried turn's. Under `overflow: 'sinks'` it counts what the rolling window
holds, at most `maxSeqLen`. An abort during the prompt's prefill leaves 0. `onOverflow` receives
the whole prompt's count as `promptTokenCount`: the tokens in the cache plus this turn's input
(before 0.30.1 a turn that extended the cache gave only its delta).

It owns the whole pipeline the engine leaves to the caller: the model's own Jinja chat template,
tokenization, UTF-8-safe incremental decode streaming, `<think>` block routing (`think: true`
streams reasoning to `onThink`, never into the reply), EOS handling, and cross-turn KV-cache
reuse with exact token bookkeeping (a clean follow-up turn prefills only the delta;
`chat.prewarm(messages)` warms a static system prompt at load). `chat.reset()` forgets the
conversation.

A turn extends the cache when its messages are the kept conversation plus a new user turn (or
the tool results of the last turn's calls), compared message by message: role, content, tool
calls, `reasoning_content` (absent and `''` alike) and pictures (grid and rows). The chat keeps
its own copy of each message, so editing a message object in place after its turn makes it a
different conversation (a full prefill), never a silently reused one. A turn whose
`preserveThinking` or `reasoningEffort` renders the kept history differently from the turn that
built the cache prefills afresh too.

**A turn that does not extend the cache** (an earlier turn edited or dropped, a compaction, a
thinking turn, other tools, the first turn after `reset()`, `reuseCache: false`) renders the
whole conversation and, since 0.32.0, sends it with the engine's `reusePrefix`: the engine keeps
what its KV cache still holds of that prompt exactly as a fresh prefill writes it and prefills
the rest, so the reply is the one a full prefill gives, with less work. On the dense models it
keeps everything up to the first token that differs; on the hybrid (Qwen3.5) models it keeps
up to the latest state checkpoint within it, by default the prewarmed system prompt and tools
(`stateCheckpoints`, see [the engine guide](engine.md#reuse-prefix)). So `reset()` after a
`prewarm()` costs the next turn no system prompt, and a thinking conversation no longer prefills
from token 0 every turn: it keeps what comes before the last assistant turn (whose reasoning
the template drops when it renders the history). Only exact reuse is done: a template that
renders an earlier turn differently from what the cache holds (the Qwen3 and Qwen3.5 templates
drop the empty `<think>` block of assistant turns before the last user query, which a reply
generated without thinking has in the cache) stops the reuse there. `result.reusedTokens` says
how many prompt positions came from the cache, on this path and on a turn that extended it (the
cached conversation before it, minus its last token, which is fed again); `reusedCache` still
tells the two apart. An engine without `reusePrefix` (a hand-made one, or bitgpu before 0.32.0)
prefills such a prompt whole, as before, and gives no `reusedTokens`.

**Warming the system prompt.** `chat.prewarm([system], { tools })` prefills the system block (and
the tools the template writes into it) before the first message arrives, so the first turn
prefills only its own tokens. Pass the same `tools` the turns will use. This works on every
template since 0.31.0: the Qwen3.5 templates (Ternary-Bonsai-2, Bonsai-27B) render nothing
without a user turn and 0.30.4 threw "No user query found in messages"; the chat now renders the
prefix with a stand-in user turn, twice with different text, and keeps the part before that turn
(when both renders agree and it ends at the turn terminator; otherwise the template's error is
thrown as before). The prewarmed tokens plus the first turn's delta equal a cold render of that
turn token for token, with and without tools, on the dense and the Qwen3.5 templates (checked
with the real tokenizers in `npm run test:chat`). A first turn with `think: true` renders afresh,
as every thinking turn does (since 0.32.0 the engine still keeps the prewarmed prefix); `reasoningEffort` and `preserveThinking` on a turn without thinking
do not change the system block, so it still extends the prewarm. On the dense templates the
prewarmed tokens are those of 0.30.4.

The Qwen3.5 templates trim the text of a user turn; since 0.31.0 the turn a cache extension adds
is trimmed the same way (up to 0.30.4 a message with leading or trailing whitespace was added as
written, a few tokens away from what a cold render of the conversation holds).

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
`additionalProperties: false`, `items`, `minItems` / `maxItems`, string `enum` and `const`,
`minLength` / `maxLength` (code points), integer `minimum` / `maximum` (with prefix
feasibility, so the model can never be trapped mid-number), and `oneOf` / `anyOf` as a
**discriminated union** - object branches sharing one required property whose single-value
`enum` (or `const`) differs per branch, e.g. a slide that is either `{type: 'bullets', ...}` or
`{type: 'quote', ...}`; the machine tracks the live branches until the discriminator commits. All
nested to any depth. Also read, as generated schemas write them (Pydantic, zod-to-json-schema,
OpenAI strict mode):

- **`$ref`** to `#/$defs/<name>` or `#/definitions/<name>` of the root schema: the definition is
  inlined where it is referenced (one shared copy, however often it is used), and `$defs` /
  `definitions` are dropped. A definition that is never referenced is not checked. A `$ref` may
  carry annotations beside it but no constraining keyword.
- **nullable values**: `type: [T, 'null']`, an `anyOf` / `oneOf` of a schema and
  `{ type: 'null' }` (the `Optional[...]` shape), or an `enum` that lists `null` (when the type
  allows null): the value is either what the schema describes or the literal `null`. An
  `anyOf` of two or more object branches and `{ type: 'null' }` is a nullable discriminated
  union. The root of a `format` schema cannot be nullable.
- **`const`**: a string is a one-value `enum`; `const: null` allows only `null`.

```ts
const schema = {
  type: 'object', additionalProperties: false, required: ['name', 'home', 'note'],
  properties: {
    name: { type: 'string' },
    home: { anyOf: [{ $ref: '#/$defs/City' }, { type: 'null' }] },   // a City or null
    note: { type: ['string', 'null'], maxLength: 80 },              // a string or null
  },
  $defs: { City: { type: 'object', additionalProperties: false, required: ['city', 'kind'],
                   properties: { city: { type: 'string' }, kind: { const: 'city' } } } },
}
```

Annotation-only keywords - `description`, `title`, `default`, `examples`, `$schema`, `$id`,
`deprecated`, `readOnly`, `writeOnly`, `$comment` - are **accepted and ignored** (they carry no
constraint), so a real MCP / OpenAI tool schema passes through unmodified and a property's
`description` still reaches the model via the chat template. Constraining keywords the enforcer
does not implement **throw up front** - never silently ignored, because those would *look*
enforced. Still unsupported (each throws, naming the place):

- `pattern`, `format`, `multipleOf`, `exclusiveMinimum` / `exclusiveMaximum`, and
  `minimum` / `maximum` on `type: 'number'` (float ranges are not incrementally enforceable);
- `allOf`, `not`, `if` / `then` / `else`, `dependentRequired` / `dependentSchemas`;
- `uniqueItems`, `contains`, `prefixItems` and tuple `items`, `minProperties` /
  `maxProperties`, `patternProperties`, `propertyNames`;
- a `oneOf` / `anyOf` that is neither discriminated nor "a schema or null", and a type list of two
  non-null types (`type: ['string', 'number']`);
- `enum` / `const` values other than strings and `null`, and string literals that need JSON
  escaping;
- `$ref` that is recursive (a definition that contains itself, directly or through others),
  external (another document or URL), points anywhere but `#/$defs/<name>` /
  `#/definitions/<name>`, names a missing definition, or stands beside a constraining keyword;
- the OpenAPI `nullable: true` and `discriminator` keywords (use `type: [T, 'null']` and a
  discriminator property with `const` / one-value `enum` in each branch).

One gap from earlier releases remains: `additionalProperties` given as a schema (or as `true`)
is accepted and read as "extra keys allowed": the extra keys and their values are not checked.
Use `additionalProperties: false` with every key in `properties` when the keys matter.

The guarantee is structural, not semantic: a schema makes the output parse into the right shape,
not be true. Built on the engine's generic `candidateFilter` hook (see `GenerateOptions`), which
is open for custom grammars.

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
number belongs. A parameter schema without `type` is JSON when it has object or array keywords
(`properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`) and free
text otherwise. A `>` cannot stand in a tool or parameter name in this format (it ends the name):
such a tools list throws when the turn starts. A call is surfaced only once its `</function>` is
written; the text `<tool_call>` opens a call only as the marker token, never spelled from
ordinary tokens (such a spelling is refused like any token the grammar does not allow, in both
formats).

A free-text value ends at `</parameter>`, so `</parameter` in it must be that closer: once a
value holds `</parameter`, only `>` may follow (since 0.31.0). Up to 0.30.4 a model could write
`</parameter` without its `>` and go on, and the rest of the call, the next parameters and a
whole file's contents with them, ran into the value (into a `path`, in the case that showed it).
Code, HTML and markdown keep working, `<`, `</`, `</p>`, `</param` and `</paramete` included;
only `</parameter` followed by something other than `>` cannot be written in a free-text value
(`</parameters>`, `</parameter-list>`, `</parameter >`), just as `</parameter>` itself never could.
`parseToolCallXml` refuses a text value that holds `</parameter` (the call has name `''`). In a
JSON-valued parameter a string cannot spell `</parameter>` (it can write `\u003c/parameter>`; the
parse ended the value there, so such a call never parsed). The masks for everything else are those
of 0.30.4, compared over the whole Ternary-Bonsai-2 vocabulary.

Give path-like string parameters (file paths, URLs, ids) a `maxLength`: the grammar then also
bounds how much a confused model can put into them, and a value that runs on is cut off at the
limit instead of swallowing the rest of the reply.

```ts
parameters: { type: 'object', required: ['path', 'content'], properties: {
  path: { type: 'string', maxLength: 256 },   // a path: bounded
  content: { type: 'string' },                // a file: free text
} }
```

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
enforced end to end, and the reliable way to use tools with small models. `toolChoice:
'required'` makes the reply open with a call to one of the tools, the model choosing which;
after that call it may make more calls, write text or end, as in `'auto'`. Both imply
`think: false`, and both need `tools`: without any the turn throws (up to 0.30.0 it ran as a
plain turn and returned prose). `'auto'` (the default) lets the model decide, which is where model judgment
comes in: a 1-bit model can call when it should answer, or answer when it should call. Enforcement guarantees the call's *shape*, never
its *judgment* - keep tool sets small (2-3 tools), prefer forced calls when the UI knows one is
needed, and validate argument *values* in your executor. The engine never executes anything,
never loops, never retries: it returns a validated call and the app stays in charge (there is
deliberately no agent framework in here).

### Several calls in one reply

A reply may hold several calls, with text between them; `r.toolCalls` lists them in order and
`onToolCall` fires for each as it closes. Give back one `tool` message per call, in the order of
the calls, after the assistant message that carries them (`tool_calls: r.toolCalls`); the turn
then extends the KV cache as with one call. A different number of `tool` messages after an
assistant turn with calls throws (`messages[1] (assistant) made 3 tool call(s) but 2 tool
message(s) follow it`). An assistant turn with calls followed directly by a user turn (the calls
were not run) is accepted as before. A call cut short by `maxTokens` has name `''` and its text
in `raw`; the calls before it are complete, and the turn is not kept in the cache.

`maxToolCalls: n` caps the calls of one reply: once `n` calls have opened, `<tool_call>` is
removed from the candidates, so the model continues with text or ends. `0` keeps the tools in
the prompt but allows no call; with a forced tool or `'required'` it must be at least 1.

Once no further call may open, models often keep writing: stray closing tags such as
`</function> </tool_call>` until they stop. `stopAtMaxToolCalls: true` (0.31.0) ends the reply
right after the `n`-th call has closed instead: only the end-of-turn token is allowed there, so
`text` holds what came before and between the calls and nothing after them:

```ts
const r = await chat.send(messages, { tools, maxToolCalls: 1, stopAtMaxToolCalls: true })
// r.finishReason === 'tool_calls', r.toolCalls.length === 1, nothing written after the call
```

The turn ends as any reply with calls does (`finishReason: 'tool_calls'`; `'length'` if
`maxTokens` cut it first) and stays in the KV cache, so the next turn with the tool results
extends it. With fewer calls than `n` the reply goes on as usual; without `maxToolCalls`, or with
`0`, the option does nothing. The default is `false`: replies continue as in 0.30.4.
`createRecoverableChat` and `bitgpu/worker` pass it through; a worker host from 0.30.x ignores it
(its chat does not know the option), so the reply then continues as before.

### Nullable and `$ref` parameters

Tool `parameters` take the same schema forms as `format` (`$ref` with `$defs`, nullable values,
`const`, discriminated `anyOf`); the declaration reaches the model through the template exactly
as given (`$defs` included), while the enforcer works on the resolved schema. In the JSON call
format (the dense models) a nullable argument is the JSON `null`. In the XML format (Qwen3.5:
Bonsai-27B, Ternary-Bonsai-2) every value is written as text, so for a **nullable** parameter
the text `null` is read as `null` - for nullable strings too: such a parameter cannot carry the
string "null". A non-nullable string parameter still reads `null` as the four-letter string. A
nullable string parameter takes `null` even when its `minLength` / `maxLength` would not allow
four characters, and a nullable `enum` cannot also list the string `'null'` (that throws). When
such a call is given back in the history, its `null` arguments are rendered as the text `null`
(the Qwen3.5 templates write every argument with Jinja's `string` filter, which
`@huggingface/jinja` refuses for null), which is also what the model wrote, so the conversation
still extends the KV cache token for token.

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
architecture and `kvCache` mode and throws on mismatch; the snapshot's transcript and pictures are
checked and copied before the engine is touched, so a snapshot refused for those leaves the current
conversation as it was; restoring is bit-identical to having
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

## Surviving a lost GPU device (`createRecoverableChat`)

A browser can take the GPU device away (see [the engine's notes](engine.md#when-the-gpu-device-is-lost));
the engine then fails every call with `DeviceLostError` for good. `createRecoverableChat` wraps
your own engine + chat setup and replaces it when that happens:

```ts
import { createEngine } from 'bitgpu'
import { createChat, createRecoverableChat } from 'bitgpu/chat'
import { openModelCache } from 'bitgpu/cache'
import { preset, engineOptions, chatOptions } from 'bitgpu/models'

const p = preset('bonsai-1.7b')
const cache = await openModelCache()
const chat = await createRecoverableChat({
  create: async () => {
    const engine = await createEngine({ ...engineOptions(p), ...cache }) // cache: no second download
    return { engine, chat: await createChat(engine, { ...chatOptions(p), ...cache }) }
  },
  onRecover: ({ attempt, info }) => status(`GPU reset (${info.reason}), reloaded the model`),
})
await chat.send(messages, { onText })  // a Chat: send, stream, prewarm, save, restore, reset ...
```

`create()` may also return `vision` (a `bitgpu/vision` encoder) and/or `dispose`; on a recovery
the old parts are released with `dispose()` when given, else `vision.dispose()` and
`engine.dispose()` (an error from these on the lost device is ignored). Options: `retry`
(`'before-output'`, the default, or `'never'`), `maxRecoveries` (default 3), `waitForVisible`
(default true), `onRecover`.

What it guarantees:

- **Nothing is replayed but the call the loss interrupted.** The app passes the whole message
  list on every send, so the first send on the new engine prefills it (a full prefill, not a
  cache extension) and the conversation goes on; no snapshot is needed.
- **A call whose reply had not started** (no `onText`, `onThink` or `onToolCall` yet, no stream
  delta) runs again on the new chat; its caller sees one ordinary result. Calls queued behind it
  are run again the same way.
- **A call whose reply had started** rejects with the `DeviceLostError` once the new chat is
  ready, so nothing is emitted twice; the text it emitted stays with the app. The next call
  works. A `stream()` ends the same way: retried before its first delta, ended with the error
  after it. With `retry: 'never'` every call caught by the loss rejects (the chat is still
  replaced for the next one).
- **A loss while idle** is noticed through `engine.lost` and recovered at once, or, with
  `waitForVisible` (the default) on a hidden page, when the page is visible again (there is no
  document in a worker, so it does not wait there).
- **Recoveries in a row** without a call completing between them are capped by
  `maxRecoveries`; the first starts at once, later ones wait 250, 500, 1000 ... ms (at most 4 s).
  A `create()` that fails with a `DeviceLostError` (lost again while loading) or a
  `WebGPUUnavailableError` (no adapter yet: Safari's `requestAdapter()` can give none for a
  while after its GPU process restarts; up to 0.30.2 that error reached the call at once) is
  tried again after the next wait. Past the cap the `DeviceLostError` reaches the call and every
  later one. In Safari 27.2 (M1) a loss caused by WebKit's 3 s limit left the page with no
  adapter at all: `requestAdapter()` gave none for the 120 s it was asked, and gave one 1 s after
  the page was reloaded. There no recovery inside the page can succeed; when the error reaches
  your calls, offer a reload.
- **Snapshots**: a `ChatSnapshot` saved before the loss is plain data and `restore()`s into the
  new engine. `save()` right after a recovery returns `null` (the new engine holds no
  conversation until a turn runs); a prewarm is not replayed, so call `prewarm()` again if you
  rely on it (for `save({ delta: true })`). The new engine starts with an empty cache and no
  state checkpoints, so the first turn after a recovery prefills its whole prompt (the reply is
  the same). `reset()` during a recovery does nothing (the new
  chat starts empty).
- `create()` failing for another reason (the network) rejects the waiting call with that error,
  and the next call tries `create()` again (also after an idle loss, whose failed recovery has
  no call to report to: the next call meets the lost engine and recovers anew). Each attempt
  counts toward `maxRecoveries`; past it the `DeviceLostError` is what calls get.
- A send whose `signal` aborts while it waits for a recovery (on a hidden page that can be a
  long wait) rejects at once with the signal's reason; the recovery goes on for later calls.
- After `dispose()` every method, `countTokens` included, throws. `countTokens` (with its
  `imageTokens`) and `stopAtMaxToolCalls` pass through to the current chat.

The result is a `Chat` with three more members: `engine` (the current one), `recoveries`
(recoveries since the last completed call) and `dispose()` (release the current parts and
stop; later calls reject). `npm run test:lost` checks all of this with the device destroyed
under real engines in Chrome and Firefox 162, and that a chat that never loses its device gives
a plain chat's tokens.

A loss is recognised by the error's name, `'DeviceLostError'`, not by its class: an engine whose
`bitgpu` is another copy than the one `bitgpu/chat` imports (a CDN that builds each entry on its
own) is recovered the same way. Test errors the same way in app code (`err.name ===
'DeviceLostError'`, then `err.info`); `instanceof` holds only where the entries share one copy
of the classes.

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
- `chat.countTokens()` counts a picture's image tokens: exactly once it has been encoded, and
  before that (since 0.31.0; 0.30.4 threw) what the encoder plans for the picture's size, which
  is what the turn then uses. The size is read from the source without decoding it: an `<img>`'s
  `naturalWidth` / `naturalHeight`, the `width` / `height` of an ImageBitmap, a canvas, ImageData
  or raw pixels. A Blob or File (no size until decoded), an `<img>` that has not loaded, or a chat
  whose encoder has no `plan` (none given, or in a worker before `loadVision()`) counts
  `imageTokens` if you pass it, and throws otherwise:

  ```ts
  chat.countTokens(messages)                          // planned for pictures of known size
  chat.countTokens(messages, { imageTokens: 2116 })   // a Blob counts 2116 (the default maxTokens: an upper bound)
  ```

  `imageTokens` is an estimate you choose; it does not change the count of an encoded picture or
  of one whose size is known. To count a File exactly, decode it first
  (`await createImageBitmap(file)`) and send the bitmap.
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
