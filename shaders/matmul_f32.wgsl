// Dense f32 matmul: y[M, N] = x[M, K] @ W[N, K]^T, one thread per output. For the small
// projections a model keeps in full precision: the gated-DeltaNet decay / beta inputs of the
// Ternary-Bonsai-2 family (N = value heads, 16 - 48; stored F32 or BF16, widened at load).
struct Params { M: u32, N: u32, K: u32, _0: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [M, K/4]
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;   // [N, K/4]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [M, N]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (idx >= p.M * p.N) { return; }
  let Kv = p.K / 4u;
  let xRow = (idx / p.N) * Kv;
  let wRow = (idx % p.N) * Kv;
  var acc = 0.0;
  for (var k = 0u; k < Kv; k = k + 1u) { acc = acc + dot(x[xRow + k], w[wRow + k]); }
  y[idx] = acc;
}
