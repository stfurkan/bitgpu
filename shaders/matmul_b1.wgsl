// 1-bit dequant matmul (lm_head, M rows): y[M,N] = x[M,K] @ W[N,K]^T,
// W[n,k] = (bit ? hi : lo) * scale[n, k/block]. Correctness-first (one thread per output,
// fp32). Weight layout and dequantization: see matmul_b1_sg.
struct Params { M: u32, N: u32, K: u32, nb: u32, block: u32, lo: f32, hi: f32, _0: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;       // [M, K]
@group(0) @binding(2) var<storage, read> bits: array<u32>;    // [N, K/8] bytes packed as u32
@group(0) @binding(3) var<storage, read> scales: array<u32>;  // [N, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>; // [M, N]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }


@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (idx >= p.M * p.N) { return; }
  let m = idx / p.N;
  let n = idx % p.N;
  let xbase = m * p.K;
  let bbase = n * (p.K / 8u);   // byte offset of row n in the bit stream
  let sbase = n * p.nb;

  var acc = 0.0;
  for (var b = 0u; b < p.nb; b = b + 1u) {
    var bsum = 0.0;
    let k0 = b * p.block;
    for (var j = 0u; j < p.block; j = j + 1u) {
      let k = k0 + j;
      let byteIdx = bbase + (k >> 3u);
      let bit = (bits[byteIdx >> 2u] >> (8u * (byteIdx & 3u) + (k & 7u))) & 1u;
      bsum = bsum + select(p.lo, p.hi, bit != 0u) * x[xbase + k];
    }
    acc = acc + bsum * scale_at(sbase + b);
  }
  y[idx] = acc;
}
