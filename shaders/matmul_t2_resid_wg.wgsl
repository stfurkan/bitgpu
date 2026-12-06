// Ternary no-subgroup fallback: split-K GEMV for decode (M=1) with fused residual, workgroup
// shared-memory reduction. One workgroup per output column. The ternary counterpart of
// matmul_resid_wg.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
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
var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.y * p.gridX + wg.x;
  if (n >= p.N) { return; }
  let tid = lid.x;
  let wRow = n * (p.K / 16u);
  let sbase = n * p.nb;
  var acc = 0.0;
  for (var u = tid; u < p.K / 32u; u = u + WG) {
    acc = acc + unit_dot(wRow, u) * scale_at(sbase + (u * 32u) / GROUP);
  }
  sdata[tid] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (tid < s) { sdata[tid] = sdata[tid] + sdata[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) { y[n] = sdata[0] + resid[n]; }
}
