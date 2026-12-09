// Vision encoder, attention stage 4b: the attention output o [T, C], rows T0 .. T0 + N. A
// thread is (sixteen query rows, one head, four of the head's D values): it adds the NC2
// partial sums of vit_mix, pp [H, NG, D/4, NC2, 16], and divides each row's by its sum of
// weights (the NC partial sums of vit_sexp, ps [H, NG, NC, 16]).
struct P { T: u32, H: u32, D: u32, T0: u32, N: u32, N16: u32, C: u32, KC: u32, NC2: u32, _0: u32, _1: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let D4 = p.D / 4u;
  let NG = p.N16 / 16u;
  if (t >= D4 * NG * p.H) { return; }
  let dv = t % D4;
  let g = (t / D4) % NG;
  let h = t / (D4 * NG);
  let NC = (p.T + p.KC - 1u) / p.KC;
  let row = (h * NG + g) * NC * 4u;
  let Z = vec4<f32>(0.0);
  var l = mat4x4<f32>(Z, Z, Z, Z); // the sixteen rows' sums of weights
  for (var k = 0u; k < NC; k = k + 1u) { l = l + mat4x4<f32>(ps[row + k * 4u], ps[row + k * 4u + 1u], ps[row + k * 4u + 2u], ps[row + k * 4u + 3u]); }
  let pb = ((h * NG + g) * D4 + dv) * p.NC2 * 16u;
  let C4 = p.C / 4u;
  for (var i = 0u; i < 16u; i = i + 1u) {
    let r = g * 16u + i;
    if (r >= p.N) { break; }
    var val = vec4<f32>(0.0);
    for (var c = 0u; c < p.NC2; c = c + 1u) { val = val + pp[pb + c * 16u + i]; }
    o[(p.T0 + r) * C4 + h * D4 + dv] = val / l[i / 4u][i % 4u];
  }
}
