// Vision encoder, attention stage 2 of 4: the scaled scores q . k of a block of N query rows
// (patches T0 .. T0 + N) against all T keys, per head.
//
// A thread is (sixteen query rows, one key, one head): it reads the key once and uses it
// sixteen times, the shape vit_linear measured fastest. Scores go to s [H, T, N16], N16 = N
// rounded up to 16: the sixteen scores a thread writes are four consecutive words, and the
// sixteen weights vit_mix reads per key are too (vit_smax and vit_sexp turn the scores into
// weights in between). The block size bounds this scratch (the
// caller keeps it under 32 MB): a full T x T matrix per head would be 286 MB at the
// 2,116-token ceiling.
struct P { T: u32, H: u32, D: u32, T0: u32, N: u32, N16: u32, scale: f32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(3) var<storage, read_write> s: array<vec4<f32>>;    // [H, T, N16/4]

var<private> xr: array<u32, 16>;

fn step(d: u32, kv: vec4<f32>) -> mat4x4<f32> {
  return mat4x4<f32>(
    vec4<f32>(dot(q[xr[0] + d], kv), dot(q[xr[1] + d], kv), dot(q[xr[2] + d], kv), dot(q[xr[3] + d], kv)),
    vec4<f32>(dot(q[xr[4] + d], kv), dot(q[xr[5] + d], kv), dot(q[xr[6] + d], kv), dot(q[xr[7] + d], kv)),
    vec4<f32>(dot(q[xr[8] + d], kv), dot(q[xr[9] + d], kv), dot(q[xr[10] + d], kv), dot(q[xr[11] + d], kv)),
    vec4<f32>(dot(q[xr[12] + d], kv), dot(q[xr[13] + d], kv), dot(q[xr[14] + d], kv), dot(q[xr[15] + d], kv)));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let NG = p.N16 / 16u;
  if (t >= p.T * NG * p.H) { return; }
  let j = t % p.T;
  let g = (t / p.T) % NG;
  let h = t / (p.T * NG);
  let D4 = p.D / 4u;
  for (var i = 0u; i < 16u; i = i + 1u) { xr[i] = (h * p.T + p.T0 + min(g * 16u + i, p.N - 1u)) * D4; }
  let kb = (h * p.T + j) * D4;
  var acc = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  for (var d = 0u; d < D4; d = d + 1u) { acc = acc + step(d, k[kb + d]); }
  let o = (h * p.T + j) * (p.N16 / 4u) + g * 4u;
  s[o] = acc[0] * p.scale;
  s[o + 1u] = acc[1] * p.scale;
  s[o + 2u] = acc[2] * p.scale;
  s[o + 3u] = acc[3] * p.scale;
}
