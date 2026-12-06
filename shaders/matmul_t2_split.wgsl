// Ternary matmul writing to up to 3 output buffers: y[M, N] = x[M, K] @ W[N, K]^T, rows of W
// concatenated along N (N0 | N1 | N2). One thread per output; per scale group the sum, then the
// scale, groups in order. The ternary counterpart of matmul_split.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
override GROUP: u32 = 128u;
struct Params { M: u32, K: u32, nb: u32, N0: u32, N1: u32, N2: u32 }; // nb = K / GROUP

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [M, K/4]
@group(0) @binding(2) var<storage, read> codes: array<u32>;     // [N0+N1+N2, K/16]
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N0+N1+N2, nb] packed f16
@group(0) @binding(4) var<storage, read_write> out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> out1: array<f32>;
@group(0) @binding(6) var<storage, read_write> out2: array<f32>;

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }
// Four consecutive weights of the row starting at word `wRow` (k a multiple of 4), each -1, 0 or +1.
fn w4(wRow: u32, k: u32) -> vec4<f32> {
  let i = wRow + (k >> 7u) * 8u + ((k >> 5u) & 3u);
  let ps = codes[i] >> (k & 31u);
  let ng = codes[i + 4u] >> (k & 31u);
  return vec4<f32>(vec4<i32>(vec4<u32>(ps, ps >> 1u, ps >> 2u, ps >> 3u) & vec4<u32>(1u)) - vec4<i32>(vec4<u32>(ng, ng >> 1u, ng >> 2u, ng >> 3u) & vec4<u32>(1u)));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let Ntot = p.N0 + p.N1 + p.N2;
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (idx >= p.M * Ntot) { return; }
  let row = idx / Ntot;
  let n = idx % Ntot;
  let xRow = row * (p.K / 4u);
  let wRow = n * (p.K / 16u);
  let sbase = n * p.nb;
  let gv = GROUP / 4u;                    // vec4 steps per scale group

  var acc = 0.0;
  for (var b = 0u; b < p.nb; b = b + 1u) {
    var bsum = 0.0;
    for (var g = 0u; g < gv; g = g + 1u) {
      let kv = b * gv + g;
      bsum = bsum + dot(x[xRow + kv], w4(wRow, kv * 4u));
    }
    acc = acc + bsum * scale_at(sbase + b);
  }

  if (n < p.N0) { out0[row * p.N0 + n] = acc; }
  else if (n < p.N0 + p.N1) { out1[row * p.N1 + (n - p.N0)] = acc; }
  else { out2[row * p.N2 + (n - p.N0 - p.N1)] = acc; }
}
