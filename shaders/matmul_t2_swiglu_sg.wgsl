// Ternary fused gate/up GEMV + SwiGLU for decode (M=1): workgroup n computes row n of gate_proj
// and row n of up_proj (rows n and F + n of the fused [2F, K] weight) over the same input and
// writes silu(gate) * up. Each row is summed exactly as matmul_t2_split_sg sums it, so the result
// is that kernel's two outputs put through swiglu.wgsl, in one dispatch instead of three.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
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
// The dot product of x[32u .. 32u + 32) with unit u (32 weights, each -1, 0 or +1) of the row
// starting at word `wRow`: its two plane words are read once for the eight vec4 steps.
fn unit_dot(wRow: u32, u: u32) -> f32 {
  let i = wRow + (u >> 2u) * 8u + (u & 3u);
  let ps = vec4<u32>(codes[i]);
  let ng = vec4<u32>(codes[i + 4u]);
  var a = 0.0;
  for (var j = 0u; j < 8u; j = j + 1u) {
    let sh = vec4<u32>(4u * j) + vec4<u32>(0u, 1u, 2u, 3u);
    let w = vec4<i32>((ps >> sh) & vec4<u32>(1u)) - vec4<i32>((ng >> sh) & vec4<u32>(1u));
    a = a + dot(x[u * 8u + j], vec4<f32>(w));
  }
  return a;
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
  var g = 0.0;
  var u = 0.0;
  for (var t = lane; t < p.K / 32u; t = t + SG) {
    let sc = (t * 32u) / GROUP;
    g = g + unit_dot(gRow, t) * scale_at(gs + sc);
    u = u + unit_dot(uRow, t) * scale_at(us + sc);
  }
  let gt = subgroupAdd(g);
  let ut = subgroupAdd(u);
  if (lane == 0u) { y[n] = (gt / (1.0 + exp(-gt))) * ut; }
}
