// The gated-DeltaNet decay and beta gates of ONE token, from the dense f32 projections the
// Ternary-Bonsai-2 family keeps for them: per value head h
//   a = Wa[h] . x,  b = Wb[h] . x          (x = the plain normed hidden, never rotated)
//   g = a_neg[h] * softplus(a + dt_bias[h]),  beta = sigmoid(b)
// i.e. matmul_f32 (twice) and deltanet_gbeta in one dispatch. One workgroup per head; its 64
// threads each sum a strided slice of the two dot products and a tree adds the slices, where
// matmul_f32 runs one thread over the whole row.
struct Params { H: u32, K: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;    // [K/4]
@group(0) @binding(2) var<storage, read> wa: array<vec4<f32>>;   // [H, K/4]
@group(0) @binding(3) var<storage, read> wb: array<vec4<f32>>;   // [H, K/4]
@group(0) @binding(4) var<storage, read> a_neg: array<f32>;      // [H] = -exp(A_log)
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>;    // [H]
@group(0) @binding(6) var<storage, read_write> out: array<f32>;  // [g (H) ; beta (H)]
var<workgroup> part: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wg.x;
  let t = lid.x;
  let Kv = p.K / 4u;
  let row = h * Kv;
  var acc = vec2<f32>(0.0);
  for (var k = t; k < Kv; k = k + 64u) {
    let xv = x[k];
    acc = acc + vec2<f32>(dot(xv, wa[row + k]), dot(xv, wb[row + k]));
  }
  part[t] = acc;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st = st >> 1u) {
    if (t < st) { part[t] = part[t] + part[t + st]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let ab = part[0];
    let xa = ab.x + dt_bias[h];
    let sp = max(xa, 0.0) + log(1.0 + exp(-abs(xa)));   // softplus (stable)
    out[h] = a_neg[h] * sp;
    out[p.H + h] = 1.0 / (1.0 + exp(-ab.y));
  }
}
