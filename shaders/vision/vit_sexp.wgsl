// Vision encoder, attention stage 3b: s becomes exp(s - row maximum), in place, and the sum of
// those over each chunk of KC keys goes to ps [H, NG, NC, 16]. Same threads as vit_smax: each
// first joins the row's partial maxima pm (NC of them) into the maximum. vit_mix divides by the
// sum of the partial sums, so there is no third pass over the scores.
struct P { T: u32, H: u32, N16: u32, KC: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> s: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ps: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let NG = p.N16 / 16u;
  let NC = (p.T + p.KC - 1u) / p.KC;
  if (t >= NC * NG * p.H) { return; }
  let c = t % NC;
  let g = (t / NC) % NG;
  let h = t / (NC * NG);
  let row = (h * NG + g) * NC * 4u;
  var m0 = pm[row];
  var m1 = pm[row + 1u];
  var m2 = pm[row + 2u];
  var m3 = pm[row + 3u];
  for (var k = 1u; k < NC; k = k + 1u) {
    m0 = max(m0, pm[row + k * 4u]);
    m1 = max(m1, pm[row + k * 4u + 1u]);
    m2 = max(m2, pm[row + k * 4u + 2u]);
    m3 = max(m3, pm[row + k * 4u + 3u]);
  }
  let S4 = p.N16 / 4u;
  let b = h * p.T * S4 + g * 4u;
  let j1 = min(p.T, (c + 1u) * p.KC);
  var l0 = vec4<f32>(0.0);
  var l1 = vec4<f32>(0.0);
  var l2 = vec4<f32>(0.0);
  var l3 = vec4<f32>(0.0);
  for (var j = c * p.KC; j < j1; j = j + 1u) {
    let o = b + j * S4;
    let e0 = exp(s[o] - m0);
    let e1 = exp(s[o + 1u] - m1);
    let e2 = exp(s[o + 2u] - m2);
    let e3 = exp(s[o + 3u] - m3);
    s[o] = e0;
    s[o + 1u] = e1;
    s[o + 2u] = e2;
    s[o + 3u] = e3;
    l0 = l0 + e0;
    l1 = l1 + e1;
    l2 = l2 + e2;
    l3 = l3 + e3;
  }
  ps[row + c * 4u] = l0;
  ps[row + c * 4u + 1u] = l1;
  ps[row + c * 4u + 2u] = l2;
  ps[row + c * 4u + 3u] = l3;
}
