// Vision encoder, attention stage 3a: the maximum score of each (head, query row) over a chunk
// of KC keys. s is [H, T, N16] (vit_scores); a thread is (head, sixteen query rows, chunk) and
// writes sixteen partial maxima, pm [H, NG, NC, 16] (NG = N16 / 16 row groups, NC chunks).
//
// The softmax over T keys is cut into chunks so that its work spreads over many threads: one
// thread per row walking all T keys leaves the row's scores N16 values apart (a cache miss per
// key), and one thread per sixteen rows walking all T keys is too few threads to fill the GPU.
struct P { T: u32, H: u32, N16: u32, KC: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pm: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let NG = p.N16 / 16u;
  let NC = (p.T + p.KC - 1u) / p.KC;
  if (t >= NC * NG * p.H) { return; }
  let c = t % NC;
  let g = (t / NC) % NG;
  let h = t / (NC * NG);
  let S4 = p.N16 / 4u;
  let b = h * p.T * S4 + g * 4u;
  let j0 = c * p.KC;
  let j1 = min(p.T, j0 + p.KC);
  var m0 = s[b + j0 * S4];
  var m1 = s[b + j0 * S4 + 1u];
  var m2 = s[b + j0 * S4 + 2u];
  var m3 = s[b + j0 * S4 + 3u];
  for (var j = j0 + 1u; j < j1; j = j + 1u) {
    let o = b + j * S4;
    m0 = max(m0, s[o]);
    m1 = max(m1, s[o + 1u]);
    m2 = max(m2, s[o + 2u]);
    m3 = max(m3, s[o + 3u]);
  }
  let w = ((h * NG + g) * NC + c) * 4u;
  pm[w] = m0;
  pm[w + 1u] = m1;
  pm[w + 2u] = m2;
  pm[w + 3u] = m3;
}
