# Model tooling

Offline Python tools that produce the reference data the verification page checks against,
and the converter that turns a 1-bit Q1_0 or ternary (Q2_0 / PQ2_0 / PTQ1_0) GGUF into a bitgpu model (`npm run convert:gguf`,
[`scripts/convert-gguf.ts`](../scripts/convert-gguf.ts) - the same `src/gguf.ts` code the
browser runs). Nothing here ships to the browser.

```sh
pip install numpy tokenizers
```

## From a 1-bit GGUF (PrismML Q1_0)

For plain consumption the offline step is optional: `bitgpu/gguf`'s `fromGguf(url)` builds the
manifest in the browser from the GGUF header alone, and the converter is that same code run
offline (`npm run test:gguf` requires it to reproduce the committed manifests byte for byte). Run the converter when you want committed/CDN-hosted manifest
files, or fixtures for the GPU gate:

One file in, two small files out - the GGUF itself stays the data file, streamed
byte-for-byte from wherever it is hosted:

```sh
# 1. manifest.json (q1_0 regions) + aux (just the two LUTs, ~1.5 KB)
#    (a URL works too: only the header is read, never the weights)
npm run convert:gguf -- --gguf <dir>/Bonsai-8B-Q1_0.gguf [--out <dir>]

# 2. numpy forward pass straight from the manifest; --dump writes the fixtures
#    examples/verify.html reads (--ids supplies the prompt, e.g. an existing fixture set's,
#    so checkpoints stay comparable across models)
python tools/reference.py --model <dir> --ids test-fixtures/forward-8b-gguf/ids.i32.bin \
                          --dump test-fixtures/forward-<tag>
```

GGUF repos usually carry no `tokenizer.json`; take it from the model's source repo on the Hub
(the chat layer needs `tokenizer.json` + `tokenizer_config.json` next to the manifest, or
explicit URLs).

## Hybrid Qwen3.5 (`qwen3_5`) models

The Bonsai-27B family is the hybrid `qwen3_5` arch (3:1 gated-DeltaNet linear attention +
gated full attention). The oracle here is HF transformers itself. `tools/qwen35_numpy.py` is a clean-room numpy forward of the whole
backbone (the reference the WGSL kernels must match); `tools/golden-qwen35.py` runs the HF model
deterministically (fp32, CPU, pure-PyTorch DeltaNet fallback - do NOT install
flash-linear-attention/causal-conv1d) and validates the numpy math layer-by-layer against it.

```sh
pip install "transformers>=5.14" torch safetensors      # heavy, dev-only oracle

# validate the clean-room math against HF on the small architectural twin (both delta paths)
python tools/golden-qwen35.py --delta chunk        # chunk-parallel scan == HF prefill
python tools/golden-qwen35.py --delta recurrent    # sequential scan == bitgpu decode
```

`Qwen/Qwen3.5-0.8B` is the small twin of the 1-bit Bonsai-27B (same arch, 24 layers) - it
runs on a laptop and is the fast dev/validation target. The 1-bit fixtures for the actual 27B
are produced from its manifest with the same numpy math (dequantized weights in, golden out):

```sh
# dequant the 27B manifest -> qwen35_numpy.forward -> the forward-27b-gguf fixture (same layout
# as the dense forward-* sets; no gate consumes it yet). CPU/numpy only, NO GPU - but ~16-24 GB
# RAM (the lm_head dequant is a ~5 GB fp32 array), so run it off the 8 GB laptop.
python tools/gen-27b-fixture.py --model models/bonsai-27b-gguf --dump test-fixtures/forward-27b-gguf
```

The generator is validated by pointing it at the synthetic twin: on `examples/model-synth-qwen35`
(same manifest layout, laptop-sized) it reproduces the committed `forward-synth-qwen35` fixture
bit-for-bit, so the only difference for the real 27B is scale. `tools/dump-27b-ref-modal.py` is the
independent full-precision cross-check (HF transformers on a GPU), for localizing any drift.

The hybrid-specific WGSL kernels (conv1d, gated-DeltaNet scan, gated RMSNorm, g/beta, partial
RoPE, head_dim-256 attention) are validated in isolation against the numpy oracle before the
end-to-end gate: `npm run test:kernels` (needs numpy + system Chrome/WebGPU, a local GPU gate).
`tools/gen-kernel-cases.py` emits the cases; `scripts/verify-kernels.mjs` runs the real shaders.

## Ternary-Bonsai-2 (ternary weights, Hadamard basis)

`tools/reference-qwen35.py` is a manifest-driven numpy forward for these models. It evaluates
a rotated model in the plain basis by unrotating the weights (`W_eff = W_f . H . D`), which is
independent of how the engine rotates activations, and reads all three packings. llama.cpp
(a build that knows the Hadamard metadata) supplies the second reference: its greedy tokens
for the same prompt are recorded in the fixture as `known_good`.

```sh
npm run convert:gguf -- --gguf <dir>/Ternary-Bonsai-2-2B-PQ2_0.gguf
# layer outputs + the last two positions' logits (the full logits would be ~23 MB a set)
python tools/reference-qwen35.py --model <dir> --ids <comma-separated prompt ids> \
                                 --dump test-fixtures/forward-t2-2b-gguf --logit-rows 2
npm run test:t2                                  # or: node scripts/verify-t2.mjs t2-4b-gguf
```

`tools/gen-synth-qwen35.py --variant pq2|ptq1|q2` builds laptop-sized ternary models (one per
packing, covering tied and untied heads, the value-head regroup and BF16 decay projections)
for `npm run test:hybrid`.

## Vision files (`mmproj`)

`tools/vision_numpy.py` is the numpy statement of what `bitgpu/vision` computes: it reads a
Qwen3-VL `mmproj` GGUF directly (Q8_0, F16 and F32 tensors) and runs the tower in float64.
`tools/reference-vision.py <mmproj.gguf> <picture> <out-prefix>` adds Pillow for the resize and
writes the resized pixels and the embeddings (`pip install pillow`); the live gate
(`npm run test:vision:live`) and `scripts/verify-vision-tower.mjs` call it.
`tools/synth_vision.py` (run by `gen-synth-qwen35.py`) writes a tiny random tower in the same
file format, with an F16 `ffn_down` like the 9B / 27B towers, and the fixtures of
`npm run test:vision`. `tools/gen-vision-images.py` draws the test pictures in
`test-fixtures/vision/`.

## Gating a converted model

After the dump, point `examples/model-<tag>` at the work dir (the reference Bonsai-1.7B is tag
`1.7b-gguf`) and run `npm run verify:headless` (it serves the repo itself): the engine must
reproduce the reference forward (cosine) and, for the committed Bonsai fixtures, the exact
known-good token ids (record the engine's greedy continuation as `known_good` in the new set's
`params.json` on first run).

The shipped Bonsai manifests + aux files were reproduced byte-for-byte from the public GGUFs
with these tools, so they are the authoritative producers of the format.
