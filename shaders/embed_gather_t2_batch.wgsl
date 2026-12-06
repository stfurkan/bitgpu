// Batched GPU embedding gather for a ternary table, for PROMPT tokens: one invocation per output
// element writes out[s*H + k] for tokenIds[s]. Same dequant as embed_gather_t2. The ternary
// counterpart of embed_gather_batch.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
override GROUP: u32 = 128u;
struct Params { S: u32, H: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> tokenIds: array<u32>;   // [S]
@group(0) @binding(2) var<storage, read> embCodes: array<u32>;   // [vocab, H/16]
@group(0) @binding(3) var<storage, read> embScales: array<u32>;  // [vocab, H/GROUP] packed f16
@group(0) @binding(4) var<storage, read_write> out: array<f32>;  // [S * H]

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(embScales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let gi = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (gi >= p.S * p.H) { return; }
  let k = gi % p.H;
  let id = tokenIds[gi / p.H];
  let i = id * (p.H / 16u) + (k >> 7u) * 8u + ((k >> 5u) & 3u);
  let w = i32((embCodes[i] >> (k & 31u)) & 1u) - i32((embCodes[i + 4u] >> (k & 31u)) & 1u);
  out[gi] = f32(w) * scale_at(id * (p.H / GROUP) + k / GROUP);
}
