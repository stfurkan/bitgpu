// Per-head RMSNorm followed by partial RoPE, in one dispatch: the q and k preparation of a
// Qwen3.5 gated-attention layer (rmsnorm over the head dim, then RoPE on the first ROT dims,
// rotate_half within [0, ROT), the rest passed through: tools/qwen35_numpy._rope_partial). The input is read with a row stride, so the query half of the doubled
// q projection [S, H, 2D] (query | gate per head) is taken in place: stride 2D for q, D for k.
// One workgroup per (token, head); its 64 threads tree-reduce the sum of squares.
struct Params { S: u32, H: u32, D: u32, ROT: u32, stride: u32, eps: f32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;        // [S*H, stride], the head in the first D
@group(0) @binding(2) var<storage, read> gamma: array<f32>;    // [D]
@group(0) @binding(3) var<storage, read> cosb: array<f32>;     // [S, ROT]
@group(0) @binding(4) var<storage, read> sinb: array<f32>;     // [S, ROT]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;  // [S, H, D]
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let widx = wid.y * nwg.x + wid.x;
  let live = widx < p.S * p.H;            // a padded 2-D grid can overshoot: compute, write nothing
  let row = min(widx, p.S * p.H - 1u);
  let t = lid.x;
  let xb = row * p.stride;
  var s = 0.0;
  for (var i = t; i < p.D; i = i + 64u) { let v = x[xb + i]; s = s + v * v; }
  red[t] = s;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / f32(p.D) + p.eps);
  let tok = row / p.H;
  let half = p.ROT / 2u;
  if (live) {
    for (var d = t; d < p.D; d = d + 64u) {
      let v = x[xb + d] * inv * gamma[d];
      if (d >= p.ROT) { y[row * p.D + d] = v; continue; }   // passthrough tail
      var rot: f32;
      if (d < half) { rot = -(x[xb + d + half] * inv * gamma[d + half]); } else { rot = x[xb + d - half] * inv * gamma[d - half]; }
      y[row * p.D + d] = v * cosb[tok * p.ROT + d] + rot * sinb[tok * p.ROT + d];
    }
  }
}
