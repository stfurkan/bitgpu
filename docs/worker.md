# Running bitgpu in a worker (`bitgpu/worker`)

Runs the engine, the chat layer, the vision encoder and the model cache in a dedicated Web Worker
and gives the page a chat object over messages, so loading, prefill and decode never block the
page's main thread. Back to the [README](../README.md).

Two entries, one for each side:

- `bitgpu/worker` (the page): `connectWorker(worker)`. It holds no engine, kernel, chat,
  tokenizer, vision or cache code (`npm run check:bundle` reads the built file for this); it
  shares only the error classes with `bitgpu`, from a small common chunk.
- `bitgpu/worker/host` (inside the worker): `serveWorker()`. It imports `bitgpu` and
  `bitgpu/chat`; pictures and caching are passed in, so a text-only worker bundles neither.

Nothing of either is in the other entries.

## Use

The worker file:

```ts
// llm.worker.js
import { serveWorker } from 'bitgpu/worker/host'
serveWorker()
```

With pictures and the cache:

```ts
import { serveWorker } from 'bitgpu/worker/host'
import { createVision } from 'bitgpu/vision'
import { openModelCache } from 'bitgpu/cache'
serveWorker({ vision: createVision, cache: openModelCache })
```

The page:

```ts
import { connectWorker } from 'bitgpu/worker'

const client = connectWorker(new Worker(new URL('./llm.worker.js', import.meta.url), { type: 'module' }))
const chat = await client.load({
  engine: { manifestUrl, auxUrl, dataUrl },          // createEngine's options, without functions
  chat: { tokenizerJsonUrl, tokenizerConfigUrl },    // createChat's options, without functions
  cache: { namespace: 'my-app' },                    // optional: bitgpu/cache, opened in the worker
  onProgress: (p) => console.log(p.phase, p.loaded, p.total),
})
for await (const delta of chat.stream([{ role: 'user', content: 'Hello' }])) out.textContent += delta
```

`new URL('./llm.worker.js', import.meta.url)` is the form Vite, esbuild and webpack bundle as a
worker. Without a bundler, the worker file is a same-origin module that imports the package from
a CDN (`import { serveWorker } from 'https://esm.sh/bitgpu@<version>/worker/host'`); a worker
script itself must come from the page's origin.

With `bitgpu/models`, the preset helpers give the URLs:
`client.load({ engine: engineOptions(p), chat: chatOptions(p) })`.

## The client

`connectWorker(worker)` returns:

| member | |
| --- | --- |
| `load(options)` | loads a model in the worker; resolves with a `RemoteChat` |
| `checkWebGPU(o?)` | `checkWebGPU()` of `bitgpu`, run in the worker: the adapter the worker sees |
| `lost` | resolves when the GPU device of the engine loaded now is lost (a new promise after each `load()` and each recovery) |
| `dispose()` | frees the engine and the vision encoder in the worker, then terminates it |

`load()` takes:

| option | |
| --- | --- |
| `engine` | `createEngine`'s options without the functions (`fetchJson`, `fetchArrayBuffer`, `fetchStream`, `onProgress`, `onDeviceLost`); an in-memory `manifest` and `aux` are copied |
| `chat` | `createChat`'s options without `fetchJson` and `vision`; a preloaded `tokenizer` is copied |
| `vision` | `true` or `createVision`'s options without the functions: load the vision encoder with the model. Needs a host given `vision` |
| `cache` | `{ namespace?, backend?, persist? }`: read the model files through `bitgpu/cache`, opened in the worker (OPFS is available there; see [cache.md](cache.md)). Needs a host given `cache` |
| `recover` | `true` or `{ retry?, maxRecoveries?, onRecover? }`: `createRecoverableChat` in the worker (below) |
| `onProgress` | the engine's load progress, the phases of `createEngine`'s `onProgress` |
| `onVisionProgress` | `(loaded, total)` of the vision file, when `vision` is given |
| `signal` | stops the load; the promise rejects with the signal's reason once the worker has freed what it made |

A function in any of these objects is refused on the page with a `TypeError` naming it (it cannot
be sent to a worker).

## The remote chat

`RemoteChat` is `bitgpu/chat`'s `Chat` over messages, with the same arguments and results:

| member | |
| --- | --- |
| `send(messages, o?)` | as `Chat.send` |
| `stream(messages, o?)` | as `Chat.stream` |
| `prewarm(messages, o?)` | as `Chat.prewarm` |
| `countTokens(messages, o?)` | as `Chat.countTokens`, but asynchronous; a picture not encoded yet is planned in the worker once its encoder is loaded (a canvas or `<img>` crosses as an ImageBitmap, so its size is known; a Blob needs `imageTokens`) |
| `save(o?)` | as `Chat.save`; the KV buffer is transferred from the worker |
| `restore(snapshot)` | as `Chat.restore`; the KV buffer is transferred to the worker |
| `reset()` | as `Chat.reset`, but asynchronous |
| `loadVision(o?)` | loads the vision encoder now (see Pictures) |
| `capabilities` | the worker engine's `EngineCapabilities`, as of the last answer from the worker |

`tokenizer` and `eosTokenId` of a `Chat` are not there (the tokenizer lives in the worker).

**Calls queue in the worker** as they do on a `Chat`, in the order they were made on the page.

**Callbacks** (`onText`, `onThink`, `onToolCall`) are called on the page, in the order the
worker produced them; every callback of a call comes before its promise resolves. Nothing waits
for the page: generation runs at GPU speed and the deltas queue in the page's message queue (and,
for `stream()`, in the iterator) until they are handled. Leaving a `stream()` loop early
(`break`, `return`, a throw) aborts the turn in the worker, as with `Chat.stream` (up to 0.30.0
the turn ran on to its end, and the next call waited for it).

**`signal`** of `send` / `stream` aborts the turn in the worker: the reply ends with
`finishReason: 'abort'`, as on the main thread. An already aborted signal gives what the main
thread gives for it. The client removes its listener from the signal when the call settles, so
one long-lived signal can serve many calls.

**`contextTokens`** of a result is the worker chat's `ChatResult.contextTokens`. A page on this
version talking to a 0.30.0 worker gets results without it (the worker did not count); a 0.30.0
page talking to a newer worker gets it in the result object, untyped. The protocol is the same
version (1) either way.

The options added in 0.31.0 cross the same way: `stopAtMaxToolCalls` (send) and `imageTokens`
(countTokens) reach the worker's chat as they are. A worker host from 0.30.x passes them to its
own chat, which does not know them: the reply then goes on past the last call as before, and a
picture not encoded yet makes `countTokens` reject as before.

In 0.32.0 a result carries `reusedTokens` (the prompt positions the worker's engine took from
its KV cache), which crosses back the same way; a 0.31 or older worker host sends results
without it. `stateCheckpoints` is an engine option and crosses with the others in `load()`: a
0.31 or older host passes it to an engine that does not know it and keeps no checkpoints. The
turns the worker's chat sends with `reusePrefix` give the replies of a full prefill, so a page
sees the same tokens from an older host, only with more prefill work.

**`onOverflow`** runs on the page: when the prompt outgrows the KV window, the worker's error
carries `{ promptTokenCount, maxSeqLen }`, the page calls `onOverflow` with it, and a trimmed list
it returns is sent once more with `reuseCache: false` (a full prefill), as `Chat` does.

**`tools`, `toolChoice`, `maxToolCalls`, `format`** cross as data. JSON Schemas are resolved
(`$ref`, nullable forms, `const`) in the worker: the resolved form marks nullable values with a
symbol that a structured clone drops, so a schema is sent as written and resolved where it is
enforced.

**Snapshots.** `save()` transfers the snapshot's KV buffer to the page. `restore(snapshot)`
transfers it to the worker, after which the snapshot's buffer is detached: a second `restore()`
of the same object is refused with a `TypeError`. Restore a `structuredClone(snapshot)` to keep
the original usable. The pictures' rows in a snapshot are copied both ways.

## Pictures

A host given `vision` encodes pictures. Either load the encoder with the model
(`load({ vision: true })` or with options), or leave it out and call
`chat.loadVision({ mmprojUrl?, onProgress?, signal? })` when the first picture comes: the vision
file is downloaded only then. A message with a picture sent before the encoder is loaded rejects
with an error that says to call `loadVision()`; a host without `vision` refuses `load({ vision })`,
`loadVision()` and pictures with an error that says how to serve them. `loadVision()` loads once;
later calls resolve at once.

How a picture crosses:

| source | |
| --- | --- |
| `ImageBitmap` | transferred: the page's bitmap is closed after the send (width and height 0) |
| `Blob` | cloned (the browser shares the bytes; nothing is copied by the page) |
| `ImageData`, raw pixels `{ width, height, data }` | copied |
| an encoded picture (`{ rows, grid }`) | copied |
| `<img>`, `<canvas>`, `OffscreenCanvas`, ... | made into an `ImageBitmap` on the page (with the options `bitgpu/vision` decodes with, so the pixels are the same) and that one transferred; the source is untouched |

Each picture object crosses once. The client numbers it the first time a message holds it, and
later messages name it by its number, so the worker hands the same object to its chat every turn
and the chat's encoding of it is reused (the whole conversation is sent on every turn, as with
`Chat`). That is also why a transferred `ImageBitmap` can stay in the conversation. When the page
lets go of a picture object, the worker is told to let go of its copy (`FinalizationRegistry`).

## A second `load()`

A `load()` while a model is loaded replaces it, in this order:

1. on the page, the calls of the old chat that have not answered reject with
   `this chat was replaced by a later load()`, and later calls on it reject at once;
2. in the worker, the old chat's running calls (and a load still running) are aborted, and the
   worker waits for them to stop (at most 5 s);
3. the old vision encoder and engine are disposed: the engine's GPU device is destroyed, which
   frees every buffer on it, the vision weights included;
4. only then the new engine is created.

Freeing first keeps one model's memory in use at a time: two models at once can exceed what a
phone or an 8 GB laptop gives the GPU. `npm run test:worker` records every device the worker
requests and checks that the old one is destroyed before the new one is requested, and that one
device lives afterwards. An aborted load also leaves no device.

## When the worker goes away

An `error` event on the worker (an exception at the top level of its script, or one nothing
caught), a `messageerror`, an unhandled promise rejection in the worker (the host reports it), the
worker closing itself, and `worker.terminate()` (the client wraps the worker's `terminate`) all
end the client: every pending call rejects at once with an error that says which, an open
`stream()` ends with it, and every later call rejects with it at once. The client then
terminates the worker, since its state is unknown. `client.dispose()` does the same with
`the client was disposed`, after letting the worker free its device (it is terminated when the
worker answers, or 2 s later).

A worker that dies without any event (the browser killing it for memory) is not noticed; nothing
in the platform tells the page.

## Device loss

A device lost in the worker reaches the page as the error classes `bitgpu` exports:
`DeviceLostError` (with `info.reason` and `info.message`), and also `WebGPUUnavailableError` and
`GpuOutOfMemoryError`. Test them by `name` (`e.name === 'DeviceLostError'`, then `e.info`): the
name holds however the package was delivered. `instanceof` against the classes imported from
`bitgpu` holds too when both entries come from one copy of the package: the build puts the
classes in one chunk that both import, and a bundler keeps it shared, but a CDN that builds each
entry on its own gives each its own copy of the classes. The worker host and `bitgpu/chat`'s
recovery look only at the name. An `AbortError` arrives as a `DOMException`; any other error as
an `Error` with the worker's name and message.

Without `recover`, the engine is dead after a loss: the call that was running and every later one
rejects with `DeviceLostError`, and `client.lost` resolves. Call `load()` again for a new engine.

With `recover`, the worker wraps its chat in `createRecoverableChat` (see [chat.md](chat.md)): a
call that had produced nothing runs again on a new engine and resolves normally; a call whose
reply had started rejects with `DeviceLostError` and the next call works; `onRecover({ attempt,
info })` is called on the page after each replacement. The new engine also gets the vision
encoder when one was loaded. Recovery runs in the worker because the engine, the chat and the
encoder are all there; `createRecoverableChat` on the page does not apply to a `RemoteChat`.
Since 0.30.3 a new engine that finds no adapter yet is tried again within `maxRecoveries`, as a
lost one is ([chat.md](chat.md#surviving-a-lost-gpu-device-createrecoverablechat)); after Safari's
3 s limit ended its GPU process, a page got no adapter until it was reloaded (Safari 27.2, measured
on the page itself, not in a worker).

## The protocol

Every message carries `bitgpuWorker: 1` (the protocol version). Requests from the page have
an id and are answered by exactly one `ok` or `error` with that id, after their events
(`progress`, `vprogress`, `text`, `think`, `toolCall`); the worker also sends `ready`, `lost`,
`recover` and `fatal` on its own. The worker answers a request of an unknown type, or of another
protocol version (a page and a worker from different bitgpu versions), with an error. The page
checks the shape of every answer before using it and rejects the call when it is wrong (a result's
`contextTokens`, when there, must be a non-negative integer). An ImageBitmap the page made from a
picture source (an `<img>`, a canvas) is closed when its message cannot be posted. Messages
without the `bitgpuWorker` key are the app's own and are left alone by both sides, so a worker can
carry other messages too. The message types are in `src/worker/protocol.ts`.

## Cross-origin isolation

Under `Cross-Origin-Embedder-Policy: require-corp` a dedicated worker's script must itself be
served with that header (and every file it imports, like every subresource of the page): without
it the browser refuses to start the worker. `npm run test:worker` runs everything once without
isolation and once under COOP `same-origin` + COEP `require-corp` with `crossOriginIsolated`
true. No `SharedArrayBuffer` is used. The worker file must be on the page's origin, and under a
Content-Security-Policy that imports bitgpu from a CDN, `worker-src` names that CDN too (Firefox
checks a module worker's imports against it): see
[Content-Security-Policy and cross-origin isolation](../README.md#content-security-policy-and-cross-origin-isolation).

## Tested

`npm run test:worker` (Chrome; `BROWSER=firefox` and `BROWSER=safari` too) compares the worker
with `bitgpu/chat` on the main thread on the synthetic hybrid model and on Bonsai-1.7B when it is
staged: the same tokens greedy and with seeded sampling, on a cache-reusing second turn, through
`stream()`, with a forced tool call, with a schema holding a `$ref` and a nullable member, after a
`restore()`, and the same `countTokens` and snapshot bytes. It also checks pictures in every form
above with eager and lazy vision, a second `load()` and an aborted one, abort mid-stream, device
losses with and without `recover` (also with a vision encoder loaded by `loadVision()`, which the
recovery loads again for the new engine), the pending calls when the worker is terminated, throws
at its top level, leaves a rejection unhandled, gets a `messageerror` or the client is disposed,
malformed and unknown messages, and the cache in the worker (the second load makes no request).
The `messageerror` is dispatched on the `Worker` object by the test: no way was found to make a
browser fire a real one from a same-origin dedicated worker (what it posts is either cloned or
refused in the worker with a `DataCloneError`), so that case checks the client's handler only.
