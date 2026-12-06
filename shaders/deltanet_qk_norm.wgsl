// Prepares the gated-DeltaNet scan: for every (token, key head) the normalized key and query
//   Kn = k / |k|,   Qn = q / (|q| sqrt(DK)),   and their dot product Kn . Qn
// read in place from the conv output (q | k | v per token, row stride C). deltanet_scan reads
// these instead of normalizing inside its token loop. One workgroup per (token, key head).
// Output row: [Kn (DK) | Qn (DK) | Kn.Qn, 0, 0, 0], stride 2 DK + 4.
struct Params { S: u32, HK: u32, DK: u32, C: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;        // [S, C]: q (HK*DK) | k (HK*DK) | v
@group(0) @binding(2) var<storage, read_write> kqn: array<f32>;  // [S*HK, 2 DK + 4]
var<workgroup> red: array<vec3<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let widx = wid.y * nwg.x + wid.x;
  let live = widx < p.S * p.HK;           // a padded 2-D grid can overshoot: compute, write nothing
  let row = min(widx, p.S * p.HK - 1u);
  let t = lid.x;
  let qb = (row / p.HK) * p.C + (row % p.HK) * p.DK;
  let kb = qb + p.HK * p.DK;
  var acc = vec3<f32>(0.0);
  for (var i = t; i < p.DK; i = i + 64u) {
    let kx = qkv[kb + i];
    let qx = qkv[qb + i];
    acc = acc + vec3<f32>(kx * kx, qx * qx, kx * qx);
  }
  red[t] = acc;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
  }
  let n = red[0];
  let ik = inverseSqrt(n.x + 1e-6);
  let iq = inverseSqrt(n.y + 1e-6) * inverseSqrt(f32(p.DK));
  if (live) {
    let ob = row * (2u * p.DK + 4u);
    for (var i = t; i < p.DK; i = i + 64u) {
      kqn[ob + i] = qkv[kb + i] * ik;
      kqn[ob + p.DK + i] = qkv[qb + i] * iq;
    }
    if (t == 0u) { kqn[ob + 2u * p.DK] = n.z * ik * iq; }
  }
}
