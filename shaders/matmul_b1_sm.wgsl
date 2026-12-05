// Small-batch (M = 2..9) subgroup split-K GEMV for the 1-bit lm_head: the speculative-decode
// verify pass needs logits for every drafted row. Each weight word is loaded once per
// (column, k-chunk) and dotted with all M rows. Per row the loop stride and accumulation
// expression match matmul_b1_sg, so each row is bit-identical to the M=1 decode path.
// Weight layout and dequantization: see matmul_b1_sg.
enable subgroups;
override SG: u32 = 32u;
struct Params { N: u32, K: u32, nb: u32, gridX: u32, lo: f32, hi: f32, M: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [M, K/4] row-major
@group(0) @binding(2) var<storage, read> bits: array<u32>;      // [N, K/8] bytes packed as u32
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [M, N]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }


fn w4(bbase: u32, gi: u32) -> vec4<f32> {
  let byteIdx = bbase + (gi >> 1u);
  let nib = bits[byteIdx >> 2u] >> (8u * (byteIdx & 3u) + 4u * (gi & 1u));
  return select(vec4<f32>(p.lo), vec4<f32>(p.hi), (vec4<u32>(nib) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u));
}

@compute @workgroup_size(SG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let n = wg.y * p.gridX + wg.x;
  if (n >= p.N) { return; }
  let bbase = n * (p.K / 8u);
  let sbase = n * p.nb;
  let Kvec = p.K / 4u;

  var acc: array<f32, 9>; // M <= 9
  for (var m = 0u; m < p.M; m = m + 1u) { acc[m] = 0.0; }
  for (var gi = lane; gi < Kvec; gi = gi + SG) {
    let cv = w4(bbase, gi);
    let s = scale_at(sbase + (gi >> 5u)); // block = (gi*4)/128 = gi/32
    for (var m = 0u; m < p.M; m = m + 1u) {
      acc[m] = acc[m] + dot(x[m * Kvec + gi], cv) * s;
    }
  }
  for (var m = 0u; m < p.M; m = m + 1u) {
    let total = subgroupAdd(acc[m]);
    if (lane == 0u) { y[m * p.N + n] = total; }
  }
}
