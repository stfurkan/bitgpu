# Development

Building, the test suites, the GPU gates and the release process. Back to the [README](../README.md).

```sh
npm run gen:shaders   # inline shaders/*.wgsl (+ generated f16 variants) -> src/shaders.generated.ts
                      # and shaders/vision/*.wgsl (+ vit_lintq16, generated from vit_lintq) ->
                      # src/vision/shaders.generated.ts (bitgpu/vision only)
npm run build         # tsdown -> dist (ESM + .d.ts)
npm run typecheck
npm run test:sampler  # sampler parity vs transformers.js v4.2.0
npm run test:pld      # prompt-lookup drafter unit checks
npm run test:chat     # bitgpu/chat: stream logic, orchestration, template/encode parity vs transformers.js;
                      # turns that do not extend the cache (edits, prunes, thinking, other tools, reset after
                      # prewarm) send the whole cold render with reusePrefix, reusedTokens passed through
npm run test:gguf     # bitgpu/gguf: the header parser and the manifests it builds against the committed ones, and the
                      # engine's manifest check and weight plan on them (the manifest left unchanged, sizes from 2 GiB)
npm run test:unpack   # the stream transforms that unpack GGUF weight blocks (Q1_0, Q2_0, PQ2_0, PTQ1_0, BF16)
npm run test:fetch    # the network reads (src/fetch.ts) against a mocked fetch: load progress phases,
                      # HTTP errors, abort, Range reads, response bodies let go on errors
npm run test:models   # bitgpu/models: the preset table, preset() and the helpers, pinned URLs, the GPU figures against
                      # the engine's sizing code, and that the generated file is what its inputs give
npm run test:webgpu   # checkWebGPU / checkModelFit: the limit rule against the engine's device request, the memory rule,
                      # every preset as `need`, sizing a load ({ maxSeqLen, kvCache }), checkWebGPU with a stubbed
                      # navigator (no WebGPU, no adapter, low limits)
npm run test:errors   # errors are told apart by name across entries: the worker host and client, bitgpu/vision and
                      # bitgpu/cache fed same-named errors of a class of their own (bitgpu/chat's in test:chat)
npm run test:client   # bitgpu/worker's page side against a fake worker: leaving a stream early aborts the turn,
                      # signals lose their listeners when a call settles, ImageBitmaps made for a message that is
                      # not posted are closed, contextTokens from a 0.30.0 and a newer worker
npm run test:tune     # the integer-decode tuner's records and timing buffers against a mocked IndexedDB and GPUDevice:
                      # which stored records are taken (bad ones read as none and are replaced), which failed
                      # checks are trusted (v) and which are checked again once (none before 0.30.2), connections
                      # closed after a blocked open or an aborted transaction, q|k|v timed with all its rows
npm run test:vision:cpu # bitgpu/vision's CPU side against a mocked GPUDevice and a vision file built in the test: the
                      # size rule against 0.30.0's (llama.cpp's) on a grid of sizes, raw pixels of wider element types,
                      # the vision file reader's refusals, abort before an encode, a lost device stopping the download
npm run gen:presets   # regenerate bitgpu/models' table (below); -- --offline / --check / --verify-remote
npm run check:publish # publint + are-the-types-wrong
npm run check:bundle  # what each built entry may contain and import (no engine code in bitgpu/cache, no
                      # cache or preset code in bitgpu, ...): scripts/check-bundle.mjs, a table per dist file
npm run test:demo     # drives examples/chat.html and examples/worker.html in Chrome against the local build, under the
                      # Content-Security-Policy they are meant to run under (no 'unsafe-eval'), the chat page's model
                      # list (every preset, and the ternary 2B, 4B and 9B a second time as PQ2_0, the 2B's loaded
                      # when its file is on disk), and checks the chat page's calculator against the old eval-based
                      # one (needs two models' weights on disk)
npm run test:firefox  # the installed Firefox (below); exits 77 (skipped) when there is none
npm run test:webgpu:browser  # checkWebGPU / checkModelFit on the real adapter, in a page and a worker, and the engine's
                      # verdict on every committed manifest against checkModelFit's (no weights read), at the defaults
                      # and at six maxSeqLen / kvCache settings; BROWSER=firefox|safari
```

## GPU verification gate

`examples/verify.html` re-runs the full bit-exactness + throughput suite (forward cosines vs the
committed reference fixtures in `test-fixtures/forward-<tag>/`, known-good greedy ids, sampler kernel
parity, determinism, KV reuse/growth, prompt-lookup identity, KV snapshot save/restore round
trips - including into a fresh engine - the f16/q8 KV-mode sections: within-mode exactness
plus greedy agreement vs f32 out to a 1500-token prompt, the rolling-window section:
pre-eviction bit-exactness of the f32 window's logits against the default cache's, 600 tokens
through a 192-token window, determinism across evictions, pipelined decode against one batch
at a time) against the **built package** and prints `PACKAGE OK` or `REGRESSION`.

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
npm run test:vision                          # picture input, no weights needed (also in CI): a synthetic vision file in
                                             #   the real format against numpy and Pillow (resize, embeddings, a prompt with
                                             #   two pictures), the same bits from vit_linear, vit_lintq and vit_lintq16 and
                                             #   under another time budget, the conversation state checks (reuse,
                                             #   snapshots, reset, abort), refusals rejecting at once, and that the engine
                                             #   bundle holds no vision code
npm run test:vision:live                     # picture input on the real Ternary-Bonsai-2 2B against numpy and llama.cpp
                                             #   (embeddings, greedy text, a two-turn conversation); needs the Q2_0 weights
                                             #   and the mmproj-Q8_0 file beside the staged model, python3 with numpy and
                                             #   pillow, and llama.cpp on PATH. --write-fixture refreshes the small fixture
                                             #   test:t2 checks on hosted CI. BROWSER=safari runs it in Safari
npm run test:hybrid                          # the Qwen3.5 hybrid on four tiny synthetic models (1-bit and three ternary
                                             #   packings), no weights needed (also in CI): stages and logits against numpy,
                                             #   decode against prefill, segments, snapshots, integer decode, turn endings,
                                             #   and the 1-bit model's fused projections against 0.28's bits (below)
npm run test:cache                           # bitgpu/cache (also in CI): the storage checks need no GPU (a page and a module
                                             #   worker, not isolated and under COOP + COEP require-corp / credentialless,
                                             #   OPFS, Cache Storage and 'auto': stored and second reads counted on the
                                             #   server, ranges, interrupted downloads, tampered entries, concurrent readers,
                                             #   namespaces, CORS and no-CORS origins, quota, no storage); then the engine,
                                             #   vision, gguf and chat entries loading through it (synthetic model, and the
                                             #   1.7B when staged). --storage-only / --engine-only; --measure times the 1.7B's
                                             #   weights with and without it. BROWSER=firefox / safari as below
npm run test:models:browser                  # bitgpu/models in Chrome (BROWSER=firefox / safari too): the 1.7B loaded purely from its preset (the page's fetch
                                             #   sends the jsDelivr and Hub URLs to models/ and the staged files), and every
                                             #   staged model's gpuBytes / kvBytesPerToken / largestBufferBytes against the
                                             #   buffers a real load creates, and checkModelFit's sizing against loads at six
                                             #   maxSeqLen / kvCache settings
node scripts/probe-opfs.mjs                  # what a browser offers for storing files (OPFS, createWritable, sync access
                                             #   handles, Cache Storage, Web Locks), page and worker, isolated or not
npm run test:lost                            # device loss, no weights needed (also in CI): the device destroyed at rest and
                                             #   while generate / prefill / saveCache, chat and vision calls run; every call
                                             #   must fail with DeviceLostError within 5 s, dispose() must not count as a
                                             #   loss, and a fresh engine must give the same tokens (the 1.7B too when staged);
                                             #   the device lost during a load once the weights are in, with its waits never
                                             #   settling as WebKit can leave them (createEngine must reject at once);
                                             #   then createRecoverableChat: losses while idle, before and after output,
                                             #   repeated up to maxRecoveries, with a vision encoder, on a hidden page.
                                             #   BROWSER=firefox runs it in Firefox. The greedy and sampled in-flight cases
                                             #   wait 5 s plus twice the 300-token prefill they run before their kill point,
                                             #   timed in that browser (5.2 s on the 1.7B in Firefox 162); the call must still
                                             #   reject within a second of the loss. LOST_DENSE=0 leaves out the 1.7B
npm run test:engine                          # engine calls at their edges (also in CI): dispose() during and before calls (the
                                             #   disposed error, not a device loss), resetCache() taking its place in the call
                                             #   queue, the inputs 0.30.0 crashed on or turned into garbage (refused, the
                                             #   conversation untouched, the call rejecting at once, as a throwing onToken or
                                             #   candidateFilter does, while a GPU-side error still waits for a device loss)
                                             #   and those it ran (the same tokens), every refusal's error type and message
                                             #   against 0.30.2's, character for character, bad stored tuning
                                             #   records replaced, a failed check stored before 0.30.2 checked again once (and
                                             #   stored as failed again where it fails), a tiny maxSeqLen storing no failed
                                             #   check, pooled buffers
                                             #   released, WebKit's buffer wake forced on every call (__WAKE_MS=0: the
                                             #   same tokens, logits and snapshot bytes as without it, no buffer left
                                             #   behind; the 1.7B too when staged), reusePrefix (0.32: on the ternary synthetic
                                             #   hybrid and the 1.7B, the result and cache bytes of a cold prefill for edits at
                                             #   0, past a segment, inside a reply, a strict prefix, sampled, promptLookup, after
                                             #   resetCache, with pictures; nothing kept after forward() / restoreCache(), after
                                             #   the window rolled, on float prefill or the 1-bit hybrid; q8 cache; checkpoint
                                             #   buffers allocated when taken and destroyed on dispose, stateCheckpoints 0 and
                                             #   3), a prefill aborted between two of its
                                             #   submissions (in its first and its second segment: it settles with no tokens,
                                             #   the conversation is dropped, the next call and a reuseCache call give a fresh
                                             #   engine's tokens) and per-layer submissions leaving the K/V and recurrent state
                                             #   of one submission per segment bit for bit (__PREFILL_SPLIT=false; the 1.7B
                                             #   too when staged); with the 1.7B staged also prompt lookup and first-token stops under a
                                             #   rolling window and integer decode's check inside prompt lookup. ENGINE_DENSE=0
                                             #   leaves out the 1.7B; DIST=<dir> runs it against another build's dist/;
                                             #   BROWSER=firefox / safari
npm run test:worker                          # bitgpu/worker + bitgpu/worker/host (also in CI), not isolated and under COOP +
                                             #   COEP require-corp: the worker's tokens against bitgpu/chat on the main thread
                                             #   (synthetic model, and the 1.7B when staged; greedy, seeded, stream, tools,
                                             #   format, save / restore, countTokens, contextTokens and reusedTokens), pictures with eager and lazy vision,
                                             #   a second load() frees the old device first, abort, device loss with and
                                             #   without recover, terminate / top-level throw / unhandled rejection / dispose
                                             #   reject every pending call, the cache in the worker. BROWSER=firefox / safari;
                                             #   --measure: the 1.7B's decode rate in the worker and on the main thread
node scripts/verify-vision-tower.mjs <mmproj.gguf> [picture ...] [--kernels]
                                             # one vision file against numpy, without its language model (the 9B / 27B towers);
                                             #   --kernels also asks the three linear kernels for the same bits
npm run test:safari                          # the real Safari via safaridriver: a long prompt on the real Bonsai-1.7B with
                                             #   default settings (WebKit kills GPU jobs that run 3 s - Chrome gates cannot
                                             #   see that), the rolling window's bits against the default cache's, and
                                             #   DeviceLostError for a device destroyed mid-decode. Needs
                                             #   Safari 26+ and "Allow remote automation". Local only (Safari on hosted CI
                                             #   Macs has no WebGPU adapter): run before every release.
```

**Browsers and switches.** Every script that starts a browser does it through
`scripts/lib/harness.mjs` (the static server, Chrome, Safari and the Firefox page runner), so
the same environment variables apply to all of them:

| Variable | Effect |
| --- | --- |
| `CHROME_BIN` | the Chrome executable (default `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`) |
| `CHROME_ARGS` | extra Chrome switches, split on whitespace, after the defaults (`--enable-unsafe-webgpu`, and on macOS `--enable-gpu --use-angle=metal`); a switch named here replaces a default of the same name |
| `BROWSER_HEADLESS=0` | shows the Chrome window |
| `BROWSER=safari` / `firefox` | runs the vision gates (`test:vision`, `test:vision:live`, `verify-vision-tower.mjs`), `test:cache`, `test:lost`, `test:worker` and `probe-opfs.mjs` in that browser; the scripts that drive Chrome's page directly refuse it |
| `FIREFOX` | the Firefox binary or `.app` the Firefox runner opens pages with |

On Linux with an NVIDIA GPU (a Colab VM, for example) Chrome needs the Vulkan switches and a
Vulkan ICD file for the driver:

```sh
CHROME_BIN=/usr/bin/google-chrome \
CHROME_ARGS='--use-angle=vulkan --enable-features=Vulkan --disable-vulkan-surface' \
npm run test:kernels
```

**Firefox.** `npm run test:firefox` runs a smoke test in the installed Firefox, which has no
WebDriver setup to drive: the script opens one page in it (`open -a Firefox` on macOS, the
`firefox` binary elsewhere, or `FIREFOX=<binary or .app>`), the page fetches its job from the
script's server, runs it and posts its log lines and result back. It checks for a hardware
adapter (not a software fallback), runs the fast package gate on the 1.7B (`verify.html?fast=1`
in a frame), the 1.7B's greedy tokens against the known-good ids, a device destroyed
mid-decode, the 2B's greedy tokens against llama.cpp's, one picture through `bitgpu/vision`
against numpy, and which manifests in `models/` would ask for a buffer over the adapter's
limit; each part runs when its files are staged, and it prints decode, prefill and picture
times. It exits 0 on a pass, 1 on a failure and 77 (skipped) when no Firefox is found. It is
not in the hosted CI (the runners have no Firefox with a hardware adapter). Firefox is never
quit; the tab is left showing "done". `BROWSER=chrome node scripts/verify-firefox.mjs` runs the
same job in Chrome, for comparison.

**The 1-bit hybrid against 0.28.** Since 0.29 the 1-bit hybrid (Bonsai-27B) loads the
projections of one input as one weight, as the other models do (gate|up, run with the SwiGLU in
one integer dispatch; q|k|v; in_qkv|z); 0.28 ran each projection on its own. `test:hybrid`
checks that the synthetic 1-bit model still computes 0.28's bits: decode steps and prefill
passes of 1 to 300 rows in f32, f16 and integer arithmetic, with and without subgroups, compared
as SHA-256 of the logits with `test-fixtures/forward-synth-qwen35/unfused-0.28.json`. Bits can
differ between GPUs, systems and browser versions, so that file records the adapter and browser
it was written on and the check is skipped anywhere else (and on CI). To compare on another
machine, or after a browser update, write it there from a build of 0.28.0:

```sh
git worktree add ../bitgpu-0.28 v0.28.0
ln -s "$PWD/node_modules" ../bitgpu-0.28/node_modules && (cd ../bitgpu-0.28 && npm run build)
python3 tools/gen-synth-qwen35.py
node scripts/verify-hybrid.mjs --write-unfused-ref ../bitgpu-0.28/dist
git worktree remove --force ../bitgpu-0.28
```

A change meant to alter the 1-bit hybrid's arithmetic ends this comparison: remove the file and
its section in `scripts/verify-hybrid.mjs` with it.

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
on the hosted Mac runners that runs the seven weight-free gates (test:kernels, test:hybrid, test:vision, test:lost, test:cache, test:webgpu:browser and test:worker). The headless driver also runs the baseline model once with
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

## Presets (`bitgpu/models`)

`src/models/presets.generated.ts` and the presets table in `docs/models.md` are written by
`scripts/gen-presets.ts` from the committed manifests and aux files, `scripts/presets/source.json`
(names, repos, memory guides, sampling sets; edit this to add a model) and
`scripts/presets/hub.json` (the Hub commit each preset pins and the file sizes there):

```sh
npm run gen:presets                     # refresh: the Hugging Face API's current commit and sizes for every repo
                                        #   (public GETs, no token), then hub.json, the table and the docs table;
                                        #   fails without writing anything when the API cannot be reached
npm run gen:presets -- --offline        # rewrite the table and the docs table from the committed hub.json (no network)
npm run gen:presets -- --check          # offline: the committed files are what the inputs give (CI, release)
npm run gen:presets -- --verify-remote  # every pinned URL answers with its recorded size (1-byte Range requests), every
                                        #   pinned weights file's GGUF header builds the committed manifest and aux
                                        #   file (a few MB of Range requests each), and whether main has moved
```

A refresh moves the pins to the repos' current commits: run `--verify-remote` after it, and
`npm run test:models:browser` when a manifest changed.

## Releasing

Publishing runs through GitHub Actions with npm trusted publishing (OIDC + provenance, no token).
After `npm run test:safari` passes locally (and `npm run test:27b` when the hybrid path changed): bump `version` in package.json
and the version pinned in the URLs of `README.md`, `models/README.md`, `examples/chat.html`,
`examples/worker.html` and `examples/worker.js`, run `npm run gen:presets -- --offline` (the presets name the manifests at
the new tag; the release workflow refuses to publish if any of these files, or
`src/models/presets.generated.ts`, names another version, or if `gen:presets -- --check` fails),
commit, then

```sh
git tag v0.1.1 && git push origin main v0.1.1
```

The release workflow then runs four jobs, each holding only the permission it needs:

1. `gpu-smoke` - the seven weight-free real-GPU gates (`test:kernels`, `test:hybrid`, `test:vision`, `test:lost`,
   `test:cache`, `test:webgpu:browser`, `test:worker`) on a hosted Mac runner, on the tagged commit.
2. `model-gate` - the full model gate on every model (the `Model gate` workflow above), on the
   tagged commit. If one job flakes, "Re-run failed jobs" repeats only that one.
3. `publish` - re-runs the CPU checks and the bundle check, verifies the tag matches the package
   version, the pinned URLs name it and the presets match their inputs, and publishes. It waits for `gpu-smoke`, `model-gate` and a reviewer's approval on the
   `npm-release` environment (Actions tab -> the run -> Review deployments).
4. `github-release` - creates the matching GitHub Release.

To rehearse without publishing, run the workflow manually (Actions tab -> Release -> Run
workflow): it does everything except the publish and the GitHub Release. Actions are pinned to
commit SHAs (Dependabot opens the update PRs) and dependencies install with `--ignore-scripts`.
The npm Trusted Publisher entry is tied to this repo, the file name `release.yml` and the
`npm-release` environment - renaming any of them breaks publishing.

The WGSL kernels live in `shaders/` and are inlined into the bundle at build time (no runtime
`fetch`). `scripts/gen-shaders.ts` does the inlining, with comments, trailing spaces and blank
lines removed from the bundled strings (the comments stay in `shaders/`). It also generates the two families that
differ from a base kernel only in a storage type - the f16 K/V cache (`_kv16`) and f16 decode
activations (`_af16`) - by re-pointing the base's `alias kv_t = f32;` / `alias act_t = f32;`
line; the generated WGSL is written to `shaders/.generated/` for reading, and
`npm run test:kernels` runs every generated kernel against its base.
