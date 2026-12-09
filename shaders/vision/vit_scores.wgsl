// Vision encoder, attention stage 2 of 4: the scaled scores q . k of a block of N query rows
// (patches T0 .. T0 + N) against all T keys, per head.
//
// A thread is (eight query rows, four keys, one head): 32 dot products of D values from twelve
// rows read once. On an M1 that shape runs at 155 G multiply-adds a second; sixteen rows by one
// key (the linear kernel's shape) at 92, sixteen by two at 130, eight by eight at 75.
// Scores go to s [H, T, N16], N16 = N rounded up to 16: the scores of one key for sixteen
// consecutive rows are four consecutive words, which is how vit_sexp and vit_mix read them
// (vit_smax and vit_sexp turn the scores into weights in between). The block size bounds this
// scratch (the caller keeps it under 32 MB): a full T x T matrix per head would be 286 MB at
// the 2,116-token ceiling. T is a multiple of 4 (the patch grid has even sides).
struct P { T: u32, H: u32, D: u32, T0: u32, N: u32, N16: u32, scale: f32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(3) var<storage, read_write> s: array<vec4<f32>>;    // [H, T, N16/4]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let NG = p.N16 / 8u;
  let TK = p.T / 4u;
  if (t >= TK * NG * p.H) { return; }
  let jg = t % TK;
  let g = (t / TK) % NG;
  let h = t / (TK * NG);
  let D4 = p.D / 4u;
  let last = p.N - 1u;
  let r = g * 8u;
  let qb = (h * p.T + p.T0) * D4;
  let x0 = qb + min(r, last) * D4;
  let x1 = qb + min(r + 1u, last) * D4;
  let x2 = qb + min(r + 2u, last) * D4;
  let x3 = qb + min(r + 3u, last) * D4;
  let x4 = qb + min(r + 4u, last) * D4;
  let x5 = qb + min(r + 5u, last) * D4;
  let x6 = qb + min(r + 6u, last) * D4;
  let x7 = qb + min(r + 7u, last) * D4;
  let kb = (h * p.T + jg * 4u) * D4;
  var a0 = vec4<f32>(0.0);
  var b0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  var b1 = vec4<f32>(0.0);
  var a2 = vec4<f32>(0.0);
  var b2 = vec4<f32>(0.0);
  var a3 = vec4<f32>(0.0);
  var b3 = vec4<f32>(0.0);
  for (var d = 0u; d < D4; d = d + 1u) {
    let v0 = q[x0 + d];
    let v1 = q[x1 + d];
    let v2 = q[x2 + d];
    let v3 = q[x3 + d];
    let v4 = q[x4 + d];
    let v5 = q[x5 + d];
    let v6 = q[x6 + d];
    let v7 = q[x7 + d];
    let w0 = k[kb + d];
    a0 = a0 + vec4<f32>(dot(v0, w0), dot(v1, w0), dot(v2, w0), dot(v3, w0));
    b0 = b0 + vec4<f32>(dot(v4, w0), dot(v5, w0), dot(v6, w0), dot(v7, w0));
    let w1 = k[kb + D4 + d];
    a1 = a1 + vec4<f32>(dot(v0, w1), dot(v1, w1), dot(v2, w1), dot(v3, w1));
    b1 = b1 + vec4<f32>(dot(v4, w1), dot(v5, w1), dot(v6, w1), dot(v7, w1));
    let w2 = k[kb + 2u * D4 + d];
    a2 = a2 + vec4<f32>(dot(v0, w2), dot(v1, w2), dot(v2, w2), dot(v3, w2));
    b2 = b2 + vec4<f32>(dot(v4, w2), dot(v5, w2), dot(v6, w2), dot(v7, w2));
    let w3 = k[kb + 3u * D4 + d];
    a3 = a3 + vec4<f32>(dot(v0, w3), dot(v1, w3), dot(v2, w3), dot(v3, w3));
    b3 = b3 + vec4<f32>(dot(v4, w3), dot(v5, w3), dot(v6, w3), dot(v7, w3));
  }
  let S4 = p.N16 / 4u;
  let o = (h * p.T + jg * 4u) * S4 + g * 2u;
  s[o] = a0 * p.scale;
  s[o + 1u] = b0 * p.scale;
  s[o + S4] = a1 * p.scale;
  s[o + S4 + 1u] = b1 * p.scale;
  s[o + 2u * S4] = a2 * p.scale;
  s[o + 2u * S4 + 1u] = b2 * p.scale;
  s[o + 3u * S4] = a3 * p.scale;
  s[o + 3u * S4 + 1u] = b3 * p.scale;
}
