// GPU embedding gather for a ternary table: reads a token id from a GPU buffer and writes that
// token's row (H f32) into a GPU buffer, so the decode loop never round-trips the id to the
// CPU. out[k] = weight * scale. A Hadamard-basis table yields the row in the rotated basis;
// the engine rotates it back (hadamard.wgsl). The ternary counterpart of embed_gather.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
override WG: u32 = 256u;
override GROUP: u32 = 128u;
struct Params { H: u32, srcIdx: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> tokenId: array<u32>;    // tokenId[p.srcIdx] = the token to embed
@group(0) @binding(2) var<storage, read> embCodes: array<u32>;   // [vocab, H/16]
@group(0) @binding(3) var<storage, read> embScales: array<u32>;  // [vocab, H/GROUP] packed f16
@group(0) @binding(4) var<storage, read_write> out: array<f32>;  // [H]

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(embScales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let id = tokenId[p.srcIdx];
  let wRow = id * (p.H / 16u);
  let sRow = id * (p.H / GROUP);
  for (var k = lid.x; k < p.H; k = k + WG) {
    let i = wRow + (k >> 7u) * 8u + ((k >> 5u) & 3u);
    let w = i32((embCodes[i] >> (k & 31u)) & 1u) - i32((embCodes[i + 4u] >> (k & 31u)) & 1u);
    out[k] = f32(w) * scale_at(sRow + k / GROUP);
  }
}
