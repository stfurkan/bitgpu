// Binary matmul, vectorized: y[M,N] = x[M,K] @ W[N,K]^T, W = (+/-1) * per-block scale.
// One thread per output; the K loop processes a 32-bit sign word at a time and the
// activations as vec4 via dot() (4 weights per FMA instead of 1 scalar op). M-agnostic
// (works for prefill M=S and decode M=1). x is bound as vec4 (K must be a multiple of 4).
struct Params { M: u32, N: u32, K: u32, nb: u32, block: u32, _pad: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [M, K/4]
@group(0) @binding(2) var<storage, read> signbits: array<u32>;  // [N, K/32]
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [M, N]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (idx >= p.M * p.N) { return; }
  let m = idx / p.N;
  let n = idx % p.N;
  let xRow = m * (p.K / 4u);
  let wRow = n * (p.K / 32u);
  let sbase = n * p.nb;
  let wordsPerBlock = p.block / 32u;   // 4 for block=128

  var acc = 0.0;
  for (var b = 0u; b < p.nb; b = b + 1u) {
    var bsum = 0.0;
    for (var w = 0u; w < wordsPerBlock; w = w + 1u) {
      let word = signbits[wRow + b * wordsPerBlock + w];
      let xb = xRow + b * (p.block / 4u) + w * 8u;   // vec4 base for this word (32 weights = 8 vec4)
      for (var g = 0u; g < 8u; g = g + 1u) {
        let bits4 = (word >> (g * 4u)) & 0xfu;
        let sv = vec4<f32>(
          select(-1.0, 1.0, (bits4 & 1u) != 0u),
          select(-1.0, 1.0, (bits4 & 2u) != 0u),
          select(-1.0, 1.0, (bits4 & 4u) != 0u),
          select(-1.0, 1.0, (bits4 & 8u) != 0u),
        );
        bsum = bsum + dot(x[xb + g], sv);
      }
    }
    acc = acc + bsum * scale_at(sbase + b);
  }
  y[idx] = acc;
}
