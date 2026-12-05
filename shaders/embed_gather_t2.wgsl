// GPU embedding gather for a ternary table: reads a token id from a GPU buffer and writes that
// token's row (H f32) into a GPU buffer, so the decode loop never round-trips the id to the
// CPU. out[k] = (code - 1) * scale. A Hadamard-basis table yields the row in the rotated basis;
// the engine rotates it back (hadamard.wgsl). The ternary counterpart of embed_gather.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds 2 bits per weight, lowest bits
// first (weight j of a row in bits (j % 16) * 2 of word j / 16), and a weight is
// (code - 1) * scale, with one f16 scale per GROUP weights. GROUP is 128 for PQ2_0 and PTQ1_0
// (expanded to 2-bit codes at load) and 64 for Q2_0.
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
    let code = (embCodes[wRow + (k >> 4u)] >> ((k & 15u) * 2u)) & 3u;
    out[k] = (f32(code) - 1.0) * scale_at(sRow + k / GROUP);
  }
}
