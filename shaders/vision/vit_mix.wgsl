// Vision encoder, attention stage 4 of 4: the weighted sum of the values, o [T, C] rows
// T0 .. T0 + N, from the unnormalized weights s [H, T, N16] (vit_sexp), their partial sums ps
// [H, NG, NC, 16] and the transposed values vt [H, D/4, T]. The division by a row's sum of
// weights happens here, once per output word.
//
// A thread is (sixteen query rows, one head, four of the head's D values): per key it reads
// one value word and the sixteen rows' weights (four consecutive words) and makes sixteen
// multiply-adds. Both streams are contiguous over the keys.
struct P { T: u32, H: u32, D: u32, T0: u32, N: u32, N16: u32, C: u32, KC: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4<f32>>;

fn spread(v: vec4<f32>, w: vec4<f32>) -> mat4x4<f32> { return mat4x4<f32>(v * w.x, v * w.y, v * w.z, v * w.w); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let D4 = p.D / 4u;
  let NG = p.N16 / 16u;
  if (t >= D4 * NG * p.H) { return; }
  let dv = t % D4;
  let g = (t / D4) % NG;
  let h = t / (D4 * NG);
  let S4 = p.N16 / 4u;
  let sb = h * p.T * S4 + g * 4u;
  let vb = (h * D4 + dv) * p.T;
  let Z = vec4<f32>(0.0);
  var a0 = mat4x4<f32>(Z, Z, Z, Z);
  var a1 = mat4x4<f32>(Z, Z, Z, Z);
  var a2 = mat4x4<f32>(Z, Z, Z, Z);
  var a3 = mat4x4<f32>(Z, Z, Z, Z);
  for (var j = 0u; j < p.T; j = j + 1u) {
    let v = vt[vb + j];
    let w = sb + j * S4;
    a0 = a0 + spread(v, s[w]);
    a1 = a1 + spread(v, s[w + 1u]);
    a2 = a2 + spread(v, s[w + 2u]);
    a3 = a3 + spread(v, s[w + 3u]);
  }
  let NC = (p.T + p.KC - 1u) / p.KC;
  let row = (h * NG + g) * NC * 4u;
  var l = mat4x4<f32>(Z, Z, Z, Z); // the sixteen rows' sums of weights
  for (var k = 0u; k < NC; k = k + 1u) { l = l + mat4x4<f32>(ps[row + k * 4u], ps[row + k * 4u + 1u], ps[row + k * 4u + 2u], ps[row + k * 4u + 3u]); }
  let C4 = p.C / 4u;
  for (var i = 0u; i < 16u; i = i + 1u) {
    let r = g * 16u + i;
    if (r >= p.N) { break; }
    var val = a0[i % 4u];
    if (i >= 12u) { val = a3[i % 4u]; } else if (i >= 8u) { val = a2[i % 4u]; } else if (i >= 4u) { val = a1[i % 4u]; }
    o[(p.T0 + r) * C4 + h * D4 + dv] = val / l[i / 4u][i % 4u];
  }
}
