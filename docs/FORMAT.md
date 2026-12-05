# The bitgpu model format

A bitgpu model is three files. Two are tiny and produced by a converter
(`npm run convert:gguf`, for 1-bit Q1_0 GGUFs) and the third is the `.gguf` itself, used
byte-for-byte unchanged, so it can stay wherever it is already hosted, e.g. the Hugging Face Hub:

| file | size | what |
|---|---|---|
| `manifest.json` | ~80-130 KB | architecture contract + every tensor mapped to a byte range |
| `<name>.aux.bin` | ~1.5 KB | the two lookup tables |
| the data file | large | the `.gguf`, referenced by offset, never modified |

GGUF is the only weight container. (Versions before 0.20.0 also read ONNX-derived "version 1"
manifests; those are refused at load with a message pointing here.)

`createEngine` takes either a `modelUrl` (a directory holding all three) or explicit
`manifestUrl` / `auxUrl` / `dataUrl`, which lets the two small files live on your origin while
the big one streams from the model's original hosting. It also accepts an in-memory
`manifest` + `aux` directly - which is what `bitgpu/gguf` produces: `fromGguf(url)` reads the
GGUF header in the browser (ranged fetch of the header only, LUTs derived rather than stored),
so for GGUF models the two small files are optional entirely. The converter is that same code
run offline (`scripts/convert-gguf.ts` calls `fromGguf` and writes the result), so there is one
definition of how a GGUF maps to a manifest. It is gated: `npm run test:gguf` requires the
parse to reproduce the committed manifests byte for byte, and the GPU gate boots an engine from
the parsed manifest and requires bit-exact known-good ids.

## manifest.json

```jsonc
{
  "version": 2,                        // the only version this engine reads
  "data_file": "Bonsai-1.7B-Q1_0.gguf",      // filename of the weights file (relative to modelUrl)
  "aux_file": "Bonsai-1.7B-Q1_0.aux.bin",    // filename of the aux file
  "arch": { /* architecture contract, below */ },
  "luts": { "tgt2": <ref>, "tgt4": <ref> },
  "tensors": { "<logical name>": <tensor>, ... }
}
```

### Refs

Every blob of bytes is a **ref**: `{ "dtype": "FLOAT"|"UINT8"|..., "shape": [...], "src":
"data"|"aux", "off": <byte offset>, "len": <byte length> }`. `src: "data"` points into the big
weights file; `src: "aux"` points into the aux file. The engine streams the data file through
these ranges in one pass at load (tied tensors may share the exact same range; partial overlaps
are invalid). `luts.tgt2` must live in the aux file: the loader needs it before the weights
stream begins.

### Tensor kinds

Every 1-bit tensor carries `"container": "q1_0"`: its `weight` ref covers the tensor's
**interleaved GGUF Q1_0 region** - `N * K/128` blocks of 18 bytes, each block a little-endian
f16 scale followed by 16 sign bytes (LSB-first within a byte, bit 1 = +1). There are no separate
scale or zero-point refs. The loader splits the region while it streams: sign bytes go to the
weight buffer, the f16 scales go to the scales buffer unchanged (the kernels read them as f16,
so they cost 2 bytes per block on the GPU), and the zero-points are the 1-bit recipe's constant
midpoints (2 for 2-bit codes, 8 for the 4-bit embedding).

- `binary` - a 1-bit linear layer. `{ kind, N, K, block: 128, bits: 2, lut: "tgt2", container:
  "q1_0", weight: <ref [N, K/128 * 18] u8> }`. Each weight is a sign ({-1,+1}); an output is
  `sum over blocks of (sum(x[k] * sign[k]) * scale[block])`.
- `q2` - the lm_head (`lm_head`), described as 2-bit codes: each byte expands through `tgt2`
  to four 2-bit codes, dequantized `(code - 2) * scale`. In a 1-bit model only two codes ever
  occur (one per weight bit), so the engine keeps the weights at 1 bit each on the GPU and
  computes the same values. When the head is tied to the embedding (same region) it reads the
  embedding's GPU buffers and takes no memory of its own.
- `q4` - the input embedding (`embed_tokens`), described as 4-bit codes. `{ rows, cols, block:
  128, bits: 4, lut: "tgt4", container: "q1_0", weight }`; rows are gathered and dequantized
  `(code - 8) * scale` per prompt token.
- `f32` - plain float tensors (`{ kind, weight: <ref> }`): RMSNorm gammas and, for the hybrid
  backbone, the conv and decay parameters.

### RoPE

GGUF files bake no rope tables, so the manifest carries the parameters - `arch.rope`
(`rope_theta`, and for YaRN `rope_type: "yarn"`, `factor`, `original_max_position_embeddings`)
plus `arch.max_positions` (the model's context length, which caps `maxSeqLen`) - and the engine
synthesizes the f32 tables for exactly `maxSeqLen` positions at load. `tools/reference.py`
implements the identical recipe, so generated fixtures check the math the engine actually runs.

### Logical names (the engine looks these up literally)

```
layers.<i>.attn.{q_proj,k_proj,v_proj,o_proj}      binary
layers.<i>.mlp.{gate_proj,up_proj,down_proj}       binary
layers.<i>.{input_layernorm,post_attention_layernorm}  f32
layers.<i>.attn.{q_norm,k_norm}                    f32
layers.<layers>.final_norm_layernorm               f32 (the final norm)
embed_tokens                                       q4
lm_head                                            q2
```

At load the engine fuses q/k/v and gate/up into single GPU buffers (streaming each part into
its slice), so the manifest keeps them separate.

### The arch contract

`arch` carries `layers, hidden, intermediate, heads, kv_heads, head_dim, rms_eps, vocab, eos,
act, rope, max_positions, tie_word_embeddings` (and `hybrid` for the Qwen3.5 backbone). The
engine validates what its kernels assume and fails loudly otherwise: `version` must be 2, `act`
must be `silu` (SwiGLU), `head_dim` <= 128 (256 for the hybrid), every 1-bit tensor must be a
`q1_0` region with `block` 128, and `luts.tgt2` must be a 1-bit table (exactly one 2-bit code
per weight-bit value). In practice that means **Qwen3-family models quantized with PrismML's
1-bit (Q1_0) recipe**. A different attention/MLP topology needs kernel work, not just a manifest.

## The aux file

Raw concatenated bytes, no header; the manifest's `luts` refs carry all structure. `tgt2`
(256x2 u8) expands a weight byte to 2-bit codes; `tgt4` (256x4 u8) to 4-bit codes. The file
holds only these two tables (~1.5 KB, generated from their defining property; `fromGguf`
computes them instead of fetching them). Everything else stays in the GGUF.

## Source of truth

The loader in [`src/loader.ts`](../src/loader.ts) (search for "streaming weight loader") is the
executable spec; [`src/gguf.ts`](../src/gguf.ts) (`bitgpu/gguf` in the browser, `npm run
convert:gguf` offline) is the reference producer. The shipped Bonsai manifests are reproduced
byte for byte from the public GGUFs with it.
