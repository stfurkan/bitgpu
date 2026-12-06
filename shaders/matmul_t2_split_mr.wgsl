// Multi-row ternary matmul to 3 outputs, for prefill: one thread computes ROWS (4 or 8) rows of
// one output column, rows [M0, M), so each weight word is read and decoded once for those rows.
// Per row the arithmetic is exactly matmul_t2_split's, so the results are bit-identical to it.
// No subgroup ops and no shared memory: every device. The ternary counterpart of matmul_split_mr.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
override GROUP: u32 = 128u;
override ROWS: u32 = 8u; // 4 or 8
struct Params { M: u32, K: u32, nb: u32, N0: u32, N1: u32, N2: u32, M0: u32, _0: u32 }; // rows [M0, M)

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
  let groups = (p.M - p.M0 + ROWS - 1u) / ROWS;
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (idx >= groups * Ntot) { return; }
  let row0 = p.M0 + (idx / Ntot) * ROWS;
  let rows = min(ROWS, p.M - row0);
  let n = idx % Ntot;
  let Kv = p.K / 4u;
  let wRow = n * (p.K / 16u);
  let sbase = n * p.nb;
  let gv = GROUP / 4u;

  // Rows past M repeat the last real row (computed, never written), so the loop has no branches.
  let last = p.M - 1u;
  let x0 = min(row0, last) * Kv; let x1 = min(row0 + 1u, last) * Kv; let x2 = min(row0 + 2u, last) * Kv; let x3 = min(row0 + 3u, last) * Kv;
  let x4 = min(row0 + 4u, last) * Kv; let x5 = min(row0 + 5u, last) * Kv; let x6 = min(row0 + 6u, last) * Kv; let x7 = min(row0 + 7u, last) * Kv;
  var acc0 = vec4<f32>(0.0); // rows 0..3
  var acc1 = vec4<f32>(0.0); // rows 4..7 (ROWS == 8 only; ROWS is a pipeline constant, so the test folds away)
  for (var b = 0u; b < p.nb; b = b + 1u) {
    var bs0 = vec4<f32>(0.0);
    var bs1 = vec4<f32>(0.0);
    for (var g = 0u; g < gv; g = g + 1u) {
      let o = b * gv + g;
      let sv = w4(wRow, o * 4u);
      bs0 = bs0 + vec4<f32>(dot(x[x0 + o], sv), dot(x[x1 + o], sv), dot(x[x2 + o], sv), dot(x[x3 + o], sv));
      if (ROWS > 4u) { bs1 = bs1 + vec4<f32>(dot(x[x4 + o], sv), dot(x[x5 + o], sv), dot(x[x6 + o], sv), dot(x[x7 + o], sv)); }
    }
    let s = scale_at(sbase + b);
    acc0 = acc0 + bs0 * s;
    acc1 = acc1 + bs1 * s;
  }
  let acc = array<f32, 8>(acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w);
  for (var r = 0u; r < rows; r = r + 1u) {
    let row = row0 + r;
    if (n < p.N0) { out0[row * p.N0 + n] = acc[r]; }
    else if (n < p.N0 + p.N1) { out1[row * p.N1 + (n - p.N0)] = acc[r]; }
    else { out2[row * p.N2 + (n - p.N0 - p.N1)] = acc[r]; }
  }
}
