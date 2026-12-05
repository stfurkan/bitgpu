// Ternary multi-row subgroup GEMV for decode (M=1) with fused residual: each workgroup computes
// ROWS output columns at once, so per K-step it issues ROWS independent weight loads before the
// dots. One subgroup per workgroup; lanes split K; ROWS accumulators reduced with subgroupAdd.
// The ternary counterpart of matmul_resid_mr_sg.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds 2 bits per weight, lowest bits
// first (weight j of a row in bits (j % 16) * 2 of word j / 16), and a weight is
// (code - 1) * scale, with one f16 scale per GROUP weights. GROUP is 128 for PQ2_0 and PTQ1_0
// (expanded to 2-bit codes at load) and 64 for Q2_0.
enable subgroups;
override SG: u32 = 32u;
override ROWS: u32 = 4u;
override GROUP: u32 = 128u;
struct Params { N: u32, K: u32, nb: u32, gridX: u32, _p0: u32, _p1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [K/4]
@group(0) @binding(2) var<storage, read> codes: array<u32>;     // [N, K/16]
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N, nb] packed f16
@group(0) @binding(4) var<storage, read> resid: array<f32>;     // [N]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;   // [N]

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }
// Four consecutive weights of the row starting at word `wRow` (k a multiple of 4), as code - 1.
fn w4(wRow: u32, k: u32) -> vec4<f32> {
  let c = codes[wRow + (k >> 4u)] >> ((k & 15u) * 2u);
  return vec4<f32>(vec4<u32>(c, c >> 2u, c >> 4u, c >> 6u) & vec4<u32>(3u)) - 1.0;
}

@compute @workgroup_size(SG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let rowBase = (wg.y * p.gridX + wg.x) * ROWS;
  let Kvec = p.K / 4u;
  let wStride = p.K / 16u;

  var acc: array<f32, 8>;                         // ROWS <= 8
  for (var r = 0u; r < ROWS; r = r + 1u) { acc[r] = 0.0; }
  for (var gi = lane; gi < Kvec; gi = gi + SG) {
    let k = gi * 4u;
    let xv = x[gi];
    let sc = k / GROUP;
    for (var r = 0u; r < ROWS; r = r + 1u) {
      let n = rowBase + r;
      if (n < p.N) { acc[r] = acc[r] + dot(xv, w4(n * wStride, k)) * scale_at(n * p.nb + sc); }
    }
  }
  for (var r = 0u; r < ROWS; r = r + 1u) {
    let n = rowBase + r;
    let total = subgroupAdd(acc[r]);             // collective: called for every r by all lanes
    if (lane == 0u && n < p.N) { y[n] = total + resid[n]; }
  }
}
