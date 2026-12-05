// No-subgroup fallback: 1-bit lm_head GEMV for decode (M=1), workgroup-shared-memory reduction.
// One workgroup per output column; WG threads split K and tree-reduce. 2D dispatch since N
// (vocab) > 65535. Weight layout and dequantization: see matmul_b1_sg.
override WG: u32 = 64u;
struct Params { N: u32, K: u32, nb: u32, gridX: u32, lo: f32, hi: f32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [K/4]
@group(0) @binding(2) var<storage, read> bits: array<u32>;      // [N, K/8] bytes packed as u32
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [N]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }
var<workgroup> sdata: array<f32, 256>;


fn w4(bbase: u32, gi: u32) -> vec4<f32> {
  let byteIdx = bbase + (gi >> 1u);
  let nib = bits[byteIdx >> 2u] >> (8u * (byteIdx & 3u) + 4u * (gi & 1u));
  return select(vec4<f32>(p.lo), vec4<f32>(p.hi), (vec4<u32>(nib) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u));
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.y * p.gridX + wg.x;
  if (n >= p.N) { return; }
  let tid = lid.x;
  let bbase = n * (p.K / 8u);
  let sbase = n * p.nb;
  let Kvec = p.K / 4u;
  var acc = 0.0;
  for (var gi = tid; gi < Kvec; gi = gi + WG) {
    acc = acc + dot(x[gi], w4(bbase, gi)) * scale_at(sbase + (gi >> 5u));
  }
  sdata[tid] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (tid < s) { sdata[tid] = sdata[tid] + sdata[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) { y[n] = sdata[0]; }
}
