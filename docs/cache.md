# Model cache (`bitgpu/cache`)

Keeps model files in the browser's storage, so a model downloads once. Back to the [README](../README.md).

It is opt-in and separate: pure browser I/O, no engine code, no GPU use. Nothing of it is in the
`bitgpu`, `bitgpu/chat`, `bitgpu/gguf` or `bitgpu/vision` entries (`npm run check:bundle` reads
the built files for this), and it works on the main thread and in a dedicated worker.

## Use

```ts
import { createEngine } from 'bitgpu'
import { createChat } from 'bitgpu/chat'
import { openModelCache } from 'bitgpu/cache'

const cache = await openModelCache()                 // { namespace?, backend?, persist?, onProgress?, signal? }
const engine = await createEngine({ manifestUrl, auxUrl, dataUrl, ...cache })
const chat = await createChat(engine, { tokenizerJsonUrl, tokenizerConfigUrl, ...cache })
```

The cache has the four read functions the other entries take as fetch overrides, with their
signatures, bound to the cache:

| function | used by |
| --- | --- |
| `fetchJson(url)` | `createEngine` (manifest), `createChat` (tokenizer files) |
| `fetchArrayBuffer(url)` | `createEngine` (aux file) |
| `fetchStream(url)` | `createEngine` (weights), `createVision` (vision file) |
| `fetchRange(url, off, len)` | `fromGguf` (header) |

Spreading the cache object adds exactly `backend` and those four to an options object (the
other members are on its prototype); the options of `createEngine`, `createChat`, `createVision`
and `fromGguf` ignore keys they do not know. `cache.fetchers` is the four on their own. Each
function can also be passed alone: `createVision(engine, { fetchStream: cache.fetchStream })`.

The rest of the cache:

```ts
cache.backend                     // 'opfs' | 'cache-api' | 'none'
await cache.has(url)              // stored, whole
await cache.list()                // [{ url, bytes, storedAt }]
await cache.delete(url)           // true when it was stored
await cache.clear()               // this namespace only
await cache.estimate()            // { usage, quota, persisted, cached }
```

`estimate()` gives the origin's `usage` and `quota` from `navigator.storage.estimate()` (0 where it
is missing), whether the origin's storage is persistent, and `cached`, the bytes this namespace
holds.

## What is stored where

`backend: 'auto'` (the default) takes the first that works here:

1. **OPFS** (the origin-private file system). The directory `bitgpu-cache/<namespace>/` in the
   origin's OPFS root holds, per URL, a data file `<key>-<random>.bin` and a meta record
   `<key>.json` (the URL, its byte length, when it was stored, the data file's name). `<key>` is
   the SHA-256 of the URL in hex. Files are written with `createWritable()` (the browser writes to
   a swap file and puts it in place on `close()`; `abort()` drops it); where only a dedicated
   worker's sync access handle exists, with that. When opening, the cache writes and removes a
   one-byte file to find out whether OPFS can be written at all.
2. **Cache Storage**, when OPFS is missing or refuses (a `SecurityError`, no way to write a file).
   The cache named `bitgpu-cache/<namespace>` holds, per URL, a data response and a meta response
   under keys on the host `bitgpu-cache.invalid` (never fetched; only the cache sees it).
3. **None**: neither works (some private windows). Every read goes to the network and nothing is
   stored; it is never an error.

`backend: 'opfs'` or `'cache-api'` uses that one and makes `openModelCache` reject with the
reason when it cannot be used here.

**Namespaces.** `namespace` (default `'default'`; 1 to 64 of `A-Z a-z 0-9 . _ -`, starting with
a letter or digit) keeps the files of one app or one purpose apart from the others of the same
origin. `clear()` removes the namespace's directory (or its Cache Storage cache) and nothing
else: not the other namespaces, not files the app keeps in the OPFS root itself, not other
caches.

## When a file is stored, and when it is served

A read of a file that is not stored is a plain CORS-mode `fetch`. Its body goes to the caller
chunk by chunk, and each chunk is written to storage before it is handed on; the next chunk is
read from the network only when the caller asks for it, so the file never sits whole in memory
and a slow consumer (the GPU upload) or a slow disk holds the download back. When the server
announced a length (its `Content-Length`), the entry is committed - the meta record written - and
the write lock released as soon as the last announced byte is written, before the chunk that
holds it is handed to the caller: a caller that has every byte finds the entry there, whatever
it does next (reads on to the end, cancels with or without waiting for the cancel, or drops the
stream). Without a length from the server the body is stored when it ends normally.

Nothing is stored, and nothing partial is left, when the download fails (a reset connection, an
HTTP error), when the cache's `signal` aborts it, when the caller cancels the stream before the
end (an aborted engine load, a closed tab), or when a write fails. A read never sees a file
another read is still writing: the meta record is written last and an entry is served only from
it.

An entry is served only when its data is there and has exactly the byte length its meta records;
anything else found for a URL (a data file without a meta record, a meta record without data or
with another length, a meta record that does not parse, records a byte count that is not a
whole number, or names any data file but the URL's own `<key>-<12 hex digits>.bin`) is deleted
and the URL is fetched again; another URL's entry is never touched.
If a stored file turns out shorter or longer while it is read (changed behind the cache's back),
that read fails, the entry is removed, and the next read fetches it again.

**No content hashing.** The check is the byte length only. The files are hundreds of MB to 6 GB,
`crypto.subtle.digest` takes the whole input in memory, and a hash over every load would cost a
full read of the file. A file the server changes under the same URL is not noticed: use URLs
that name a fixed version (`bitgpu/models` pins Hugging Face files to a commit and the manifests
to a release tag).

**Compressed responses.** When the browser decodes a compressed body and the response shows its
`Content-Encoding`, the announced length is the compressed one and is not compared. A
cross-origin server that compresses without exposing `Content-Encoding` makes the lengths differ,
and such a file is read from the network every time (never stored wrong). jsDelivr exposes it
(`access-control-expose-headers: *`); the Hugging Face Hub sends the weights, tokenizer and
vision files uncompressed.

**Range reads.** `fetchRange` of a stored file reads the bytes from storage. Of a file that is
not stored, it is an HTTP Range request (or, from a server that ignores ranges, the start of the
file up to the bytes needed) and stores nothing, so `fromGguf` on a fresh visit downloads only
the header. Once the weights are stored (by the engine's load), the same `fromGguf` call makes no
request.

**Two readers at once** (two tabs loading the same model, or two reads in one page). The first
takes the URL's write lock (Web Locks, `navigator.locks`, shared by every tab and worker of the
origin; a per-context set where Web Locks are missing) and stores the file; the others read from
the network without storing and never wait for the first. One entry results.

**Cancel what you stop reading.** The write lock of a first read is released when its stream
has delivered its last announced byte, ends, fails or is cancelled. A consumer that drops a
`fetchStream` stream half-read without
`reader.cancel()` (or `stream.cancel()`) keeps the lock until the page closes, and until then no
tab stores that file (reads still work, from the network). The engine, `bitgpu/vision` and
`bitgpu/gguf` cancel on every error path (`npm run test:cache` fails a load mid-stream and checks
that the next load stores the file); code of your own that reads the streams must do the same,
in a `try` / `finally` or a `catch`.

**Announced lengths are hints.** `fetchJson` and `fetchArrayBuffer` allocate at most 16 MiB up
front and grow as bytes arrive, so a wrong or hostile `Content-Length` costs nothing; a body
shorter than announced is not stored.

## Progress

`onProgress({ url, loaded, total, cached })` is called for every chunk read, from the network
(`cached: false`) or from storage (`cached: true`); `total` is 0 when the server sent no length.
The engine's own `onProgress` keeps working with the cache in its options: its `'weights'` events
count against the bytes the manifest's tensors need, so they carry totals on a first visit and
from storage alike. The streams the cache returns also carry their length
(`Symbol.for('bitgpu.streamLength')`, a non-enumerable property), which `bitgpu/vision` reads, so
`createVision`'s progress has a total behind the cache too. The aux file goes through
`fetchArrayBuffer`, so the engine reports no `'aux'` byte counts for it; the cache's
`onProgress` does.

## Quota

When a write fails with `QuotaExceededError` (or any other storage error), the partial entry is
removed and the read goes on from the network: the load completes, the file is simply not stored.
The cache prints one `console.warn` for that file and raises no error; `has(url)` stays false and
the next visit tries to store it again. Check `estimate()` before loading a large model and ask
for `persist: true` (main thread only; `navigator.storage.persist()`), so the browser does not
evict the files under storage pressure. A model's download size is in its preset
(`bitgpu/models`, `downloadBytes`).

## Private windows

Private windows differ by browser in what they offer (an in-memory OPFS, no Cache Storage, a
small quota). Whatever the browser refuses moves `'auto'` to the next backend, and with nothing
left the cache is `'none'`: plain network reads. The test stubs both stores away to check that
path; private windows themselves were not run.

## Cross-origin isolation (COOP / COEP)

Every network read is a CORS-mode `fetch` without credentials, as without the cache, so the file
host must send `Access-Control-Allow-Origin` (the Hugging Face Hub and jsDelivr do). That also
satisfies `Cross-Origin-Embedder-Policy: require-corp`, and `credentialless` too; the cache uses
no `SharedArrayBuffer`. Safari 27.2 does not make a page served with COEP `credentialless`
cross-origin isolated (`crossOriginIsolated` stays false; `require-corp` works); the cache
behaves the same there. test:cache first loads a control page without bitgpu code under COEP
`credentialless`: Chrome and Firefox must isolate it, and in a browser that does not (Safari
27.2) the test prints one SKIP line for the "isolated" expectation of that mode, checks
`crossOriginIsolated` against the control page's value instead, and runs every storage check.
A host without CORS headers fails the read (`TypeError: Failed to fetch`)
and nothing is stored. Under `require-corp` a dedicated worker's script must itself be served
with the COEP header, or the worker does not start.

## Clearing

`cache.delete(url)` and `cache.clear()` remove files of this namespace. The browser's "clear site
data" (and DevTools' Application > Storage) removes both stores of the origin.

## Measured

Bonsai-1.7B's weights file (248,302,272 bytes), served from localhost on the M1 MacBook Air
(8 GB), Chrome 159 headless and Firefox 162, `node scripts/verify-cache.mjs --measure` (one run
each, I/O bound, not cooled; times in ms):

| | Chrome OPFS | Chrome Cache Storage | Firefox OPFS | Firefox Cache Storage |
| --- | --- | --- | --- | --- |
| read the file, no cache | 472 | 474 | 535 | 548 |
| read it on a first visit (written to storage while read) | 693 | 684 | 545 | 1,303 |
| read it from storage | 145 | 59 | 193 | 736 |
| `createEngine`, no cache | 1,046 | 999 | 2,046 | 2,039 |
| `createEngine`, first visit with the cache | 1,384 | 1,242 | 2,311 | 3,001 |
| `createEngine`, from the cache | 704 | 687 | 1,900 | 2,099 |

From localhost the network is as fast as the disk, so these are the cache's own costs; on a real
connection the first visit is bound by the download and a later one takes the "from the cache"
time. `'auto'` picks OPFS in both browsers. Firefox reads Cache Storage bodies slowly
(0.7 s for this file).

Memory (Chrome, JS heap measured right after a forced collection every 16 chunks, the largest
value over the read): no cache 0-0.2 MB, a first visit 2.2 MB (OPFS) / 6.8 MB (Cache Storage),
from storage 0.1 / 0.8 MB, against 237 MiB read. The file is not held in memory. What a load
allocates and drops (one chunk after another) is garbage the collector reclaims later: during
`createEngine` the renderer's resident memory peaked 112-210 MB above its start without the
cache, 47-53 MB on a first visit with it and 215-228 MB from storage, which hands chunks over
fastest.

Safari 27.2 (same Mac, `BROWSER=safari node scripts/verify-cache.mjs --storage-only
--engine-only --measure`, one run, not cooled; ms):

| | Safari OPFS | Safari Cache Storage |
| --- | --- | --- |
| read the file, no cache | 524 | 456 |
| read it on a first visit (written to storage while read) | 916 | 1,815 |
| read it from storage | 70 | 3,192 |
| `createEngine`, no cache | 1,034 | 2,028 |
| `createEngine`, first visit with the cache | 1,458 | 3,248 |
| `createEngine`, from the cache | 782 | 3,853 |

Safari offers what OPFS needs on the main thread and in a worker, isolated or not
(`node scripts/probe-opfs.mjs`): `createWritable` (its writes appear only on `close()`,
`abort()` drops them), sync access handles in a dedicated worker, Cache Storage and Web Locks;
`navigator.storage.persist` exists on the main thread only. `'auto'` picks OPFS. Reading a
stored file back from Cache Storage is slow in Safari (3.2 s for the 1.7B's 248 MB, slower than
the network from localhost), as it is in Firefox to a lesser degree.

## Testing

`npm run test:cache` (`scripts/verify-cache.mjs`; `BROWSER=firefox` or `safari` for the other
two) checks the built file in a page and in a dedicated module worker, without isolation and
under COOP + COEP `require-corp` and `credentialless`, for each backend forced and for `'auto'`:
first and second reads with the server counting requests, range reads, interrupted downloads,
entries changed behind the cache's back, concurrent readers, namespaces, other origins with and
without CORS, a stubbed quota error and the no-storage fallback; then createEngine, createVision,
fromGguf and createChat with the cache on the synthetic model and the staged Bonsai-1.7B. See
the header of the script for the full list.
