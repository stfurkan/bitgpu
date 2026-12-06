// Study kernel (not used by any shipped path): an activation rounded to what integer decode
// would see - per 32 values, q = round(v * QM / max|v|) with QM = 2^MB - 1 - but written back
// as f32 (q * max|v| / QM). Feeding it to the float matmuls reproduces integer decode's
// arithmetic up to float rounding, which lets scripts/quality-int8.mjs measure the int8
// rounding on a model that has no integer kernels (the 1-bit family, whose activations are
// not Hadamard-rotated).
override MB: u32 = 7u;
struct Params { n: u32, _0: u32, _1: u32, _2: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let u = wid.x * 64u + lid.x;
  let lo = u * 32u;
  if (lo >= p.n) { return; }
  let hi = min(p.n, lo + 32u);
  var mx = 0.0;
  for (var i = lo; i < hi; i = i + 1u) { mx = max(mx, abs(x[i])); }
  let QM = f32((1u << MB) - 1u);
  let inv = select(0.0, QM / mx, mx > 0.0);
  for (var i = lo; i < hi; i = i + 1u) { y[i] = round(x[i] * inv) * (mx / QM); }
}
