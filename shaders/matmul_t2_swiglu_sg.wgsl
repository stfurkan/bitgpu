// Ternary fused gate/up GEMV + SwiGLU for decode (M=1): workgroup n computes row n of gate_proj
// and row n of up_proj (rows n and F + n of the fused [2F, K] weight) over the same input and
// writes silu(gate) * up. Each row is summed exactly as matmul_t2_split_sg sums it, so the result
// is that kernel's two outputs put through swiglu.wgsl, in one dispatch instead of three.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds 2 bits per weight, lowest bits
// first (weight j of a row in bits (j % 16) * 2 of word j / 16), and a weight is
// (code - 1) * scale, with one f16 scale per GROUP weights. GROUP is 128 for PQ2_0 and PTQ1_0
// (expanded to 2-bit codes at load) and 64 for Q2_0.
enable subgroups;
override SG: u32 = 32u;
override GROUP: u32 = 128u;
struct Params { K: u32, nb: u32, F: u32, gridX: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [K/4]
@group(0) @binding(2) var<storage, read> codes: array<u32>;     // [2F, K/16]: gate rows, then up rows
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [2F, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [F]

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
  let n = wg.y * p.gridX + wg.x;
  if (n >= p.F) { return; }
  let wStride = p.K / 16u;
  let gRow = n * wStride;
  let uRow = (p.F + n) * wStride;
  let gs = n * p.nb;
  let us = (p.F + n) * p.nb;
  let Kvec = p.K / 4u;
  var g = 0.0;
  var u = 0.0;
  for (var gi = lane; gi < Kvec; gi = gi + SG) {
    let k = gi * 4u;
    let xv = x[gi];
    let sc = k / GROUP;
    g = g + dot(xv, w4(gRow, k)) * scale_at(gs + sc);
    u = u + dot(xv, w4(uRow, k)) * scale_at(us + sc);
  }
  let gt = subgroupAdd(g);
  let ut = subgroupAdd(u);
  if (lane == 0u) { y[n] = (gt / (1.0 + exp(-gt))) * ut; }
}
