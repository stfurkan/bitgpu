// Subgroup split-K GEMV for the 1-bit lm_head (M=1 decode). One subgroup per workgroup computes
// ROWS output columns: lanes split K (vec4) and each row reduces with its own subgroupAdd, so a
// row's arithmetic does not depend on ROWS. 2D dispatch since N (vocab) / ROWS can pass 65535.
//
// Weights are 1 bit each, 8 per byte, LSB first - the same packed layout as the embedding
// table, so a tied head binds the embedding's buffers and owns no memory. A weight is
// w = lo for a 0 bit and hi for a 1 bit (the 1-bit recipe: -1 and +1), times its per-128 block scale.
// The value is the one the former 2-bit-code kernel computed as (code - zp), and the loop
// stride and accumulation expression are unchanged, so the logits are bit-identical to it.
enable subgroups;
override SG: u32 = 32u;
override ROWS: u32 = 4u;
struct Params { N: u32, K: u32, nb: u32, gridX: u32, lo: f32, hi: f32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [K/4]
@group(0) @binding(2) var<storage, read> bits: array<u32>;      // [N, K/8] bytes packed as u32
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [N]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

// Per-block scale. The only place that knows how scales are stored.

// The 4 weights of vec4 column gi in the row starting at byte bbase: one nibble.
fn w4(bbase: u32, gi: u32) -> vec4<f32> {
  let byteIdx = bbase + (gi >> 1u);
  let nib = bits[byteIdx >> 2u] >> (8u * (byteIdx & 3u) + 4u * (gi & 1u));
  return select(vec4<f32>(p.lo), vec4<f32>(p.hi), (vec4<u32>(nib) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u));
}

@compute @workgroup_size(SG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let rowBase = (wg.y * p.gridX + wg.x) * ROWS;
  let rowBytes = p.K / 8u;        // bytes per row in the bit stream
  let Kvec = p.K / 4u;

  var acc: array<f32, 8>;                         // ROWS <= 8
  for (var r = 0u; r < ROWS; r = r + 1u) { acc[r] = 0.0; }
  for (var gi = lane; gi < Kvec; gi = gi + SG) {
    let xv = x[gi];
    let blk = gi >> 5u;                           // block = (gi*4)/128 = gi/32
    for (var r = 0u; r < ROWS; r = r + 1u) {
      let n = rowBase + r;
      if (n < p.N) {
        acc[r] = acc[r] + dot(xv, w4(n * rowBytes, gi)) * scale_at(n * p.nb + blk);
      }
    }
  }
  for (var r = 0u; r < ROWS; r = r + 1u) {
    let n = rowBase + r;
    let total = subgroupAdd(acc[r]);              // collective: called for every r by all lanes
    if (lane == 0u && n < p.N) { y[n] = total; }
  }
}
