// Multi-row scalar binary matmul to 3 outputs (qkv or gate/up).
//
// For the prefill rows the tiled GEMM does not cover: segments under its 64-row tile, and the
// rows left over after the last full tile (rows [M0, M)). One thread computes ROWS (4 or 8) rows
// of one output column, so each weight word is read and decoded once for those rows instead of
// once per output as in matmul_split. The row
// accumulators are vec4 lanes (register-resident; a per-row array is several times slower).
// Per row the arithmetic is exactly matmul_split's - per-block sum, then scale, blocks in order -
// so the results are bit-identical to it. No subgroup ops and no shared memory: every device.
override ROWS: u32 = 8u; // 4 or 8
struct Params { M: u32, K: u32, nb: u32, N0: u32, N1: u32, N2: u32, M0: u32, _0: u32 }; // rows [M0, M)

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [M, K/4]
@group(0) @binding(2) var<storage, read> signbits: array<u32>;  // [N0+N1+N2, K/32]
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [N0+N1+N2, nb] packed f16
@group(0) @binding(4) var<storage, read_write> out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> out1: array<f32>;
@group(0) @binding(6) var<storage, read_write> out2: array<f32>;

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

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
  let wRow = n * (p.K / 32u);
  let sbase = n * p.nb;

  // Rows past M repeat the last real row (computed, never written), so the loop has no branches.
  let last = p.M - 1u;
  let x0 = min(row0, last) * Kv; let x1 = min(row0 + 1u, last) * Kv; let x2 = min(row0 + 2u, last) * Kv; let x3 = min(row0 + 3u, last) * Kv;
  let x4 = min(row0 + 4u, last) * Kv; let x5 = min(row0 + 5u, last) * Kv; let x6 = min(row0 + 6u, last) * Kv; let x7 = min(row0 + 7u, last) * Kv;
  var acc0 = vec4<f32>(0.0); // rows 0..3
  var acc1 = vec4<f32>(0.0); // rows 4..7 (ROWS == 8 only; ROWS is a pipeline constant, so the test folds away)
  for (var b = 0u; b < p.nb; b = b + 1u) {
    var bs0 = vec4<f32>(0.0);
    var bs1 = vec4<f32>(0.0);
    for (var w = 0u; w < 4u; w = w + 1u) {
      let word = signbits[wRow + b * 4u + w];
      let xo = b * 32u + w * 8u;
      for (var g = 0u; g < 8u; g = g + 1u) {
        let bits4 = (word >> (g * 4u)) & 0xfu;
        let sv = vec4<f32>(select(-1.0, 1.0, (bits4 & 1u) != 0u), select(-1.0, 1.0, (bits4 & 2u) != 0u),
                           select(-1.0, 1.0, (bits4 & 4u) != 0u), select(-1.0, 1.0, (bits4 & 8u) != 0u));
        let o = xo + g;
        bs0 = bs0 + vec4<f32>(dot(x[x0 + o], sv), dot(x[x1 + o], sv), dot(x[x2 + o], sv), dot(x[x3 + o], sv));
        if (ROWS > 4u) { bs1 = bs1 + vec4<f32>(dot(x[x4 + o], sv), dot(x[x5 + o], sv), dot(x[x6 + o], sv), dot(x[x7 + o], sv)); }
      }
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
