// Vision encoder: LayerNorm over the C values of a row, y = (x - mean) / sqrt(var + eps) * g + b
// (var is the mean of the squared deviations). One thread per row: rows [T0, T0 + N) of x, row r
// written to row r + YO of y (YO wraps, as in vit_linear).
struct P { T0: u32, N: u32, C: u32, YO: u32, eps: f32, _1: u32, _2: u32, _3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [T, C/4]
@group(0) @binding(2) var<storage, read> gain: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (i >= p.N) { return; }
  let C4 = p.C / 4u;
  let b = (p.T0 + i) * C4;
  var s = vec4<f32>(0.0);
  for (var c = 0u; c < C4; c = c + 1u) { s = s + x[b + c]; }
  let mean = (s.x + s.y + s.z + s.w) / f32(p.C);
  var q = vec4<f32>(0.0);
  for (var c = 0u; c < C4; c = c + 1u) { let d = x[b + c] - mean; q = q + d * d; }
  let inv = 1.0 / sqrt((q.x + q.y + q.z + q.w) / f32(p.C) + p.eps);
  let yb = (p.T0 + i + p.YO) * C4;
  for (var c = 0u; c < C4; c = c + 1u) { y[yb + c] = (x[b + c] - mean) * inv * gain[c] + bias[c]; }
}
