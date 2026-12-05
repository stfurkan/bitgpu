// Ternary no-subgroup fallback: split-K GEMV for decode (M=1) with fused residual, workgroup
// shared-memory reduction. One workgroup per output column. The ternary counterpart of
// matmul_resid_wg.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds 2 bits per weight, lowest bits
// first (weight j of a row in bits (j % 16) * 2 of word j / 16), and a weight is
// (code - 1) * scale, with one f16 scale per GROUP weights. GROUP is 128 for PQ2_0 and PTQ1_0
// (expanded to 2-bit codes at load) and 64 for Q2_0.
override WG: u32 = 64u;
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
var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.y * p.gridX + wg.x;
  if (n >= p.N) { return; }
  let tid = lid.x;
  let wRow = n * (p.K / 16u);
  let sbase = n * p.nb;
  let Kvec = p.K / 4u;
  var acc = 0.0;
  for (var gi = tid; gi < Kvec; gi = gi + WG) {
    let k = gi * 4u;
    acc = acc + dot(x[gi], w4(wRow, k)) * scale_at(sbase + (k / GROUP));
  }
  sdata[tid] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (tid < s) { sdata[tid] = sdata[tid] + sdata[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) { y[n] = sdata[0] + resid[n]; }
}
