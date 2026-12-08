// Integer GEMM for prefill: y[M, N] = x[M, K] @ W[N, K]^T with x as the int8 bit planes
// matmul_pop reads (see matmul_pop.wgsl for the layout and the popcount arithmetic), M rows at
// a time.
//
// A thread owns XR activation rows and ROWS outputs: per 128-element block it reads the weight
// words and scales once for all its activation rows. No workgroup memory and no subgroup
// operations.
//
// A row's result is matmul_pop's, bit for bit: the integer sums are exact, and the float tail
// is summed in the same order (block b's contribution in lane b % 16, a lane's blocks in
// ascending order, the 16 lanes added in order). So a token prefilled and the same token
// decoded leave the same values.
//
// MODE 0: rows [N0 | N1 | N2] routed to out0 / out1 / out2, each [M, N*]
//      1: out0[m, n] = resid[m, n] + (W x_m)[n]
//      2: W = [gate rows | up rows], N0 = F: out0[m, f] = silu(gate[f]) * up[f]; an output is
//         a feature, two weight rows
override GROUP: u32 = 128u;   // weights per f16 weight scale: 128, or 64 (Q2_0)
override MB: u32 = 7u;        // magnitude bit planes of the activation
override MODE: u32 = 0u;
override WBITS: u32 = 2u;     // 2: ternary +1 / -1 planes; 1: one sign bit per weight
override MAGP: u32 = 0u;      // 1 (WBITS = 1): the unit sums of |q| are stored after the unit scales
override ROWS: u32 = 2u;      // outputs per thread
override XR: u32 = 4u;        // activation rows per thread; XR * NR <= 16
override NR: u32 = ROWS * (1u + MODE / 2u);   // weight rows per thread, at most 8 (derived: do not set)
const LANES: u32 = 16u;
struct Params { M: u32, K: u32, nb: u32, N0: u32, N1: u32, N2: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> xq: array<vec4<u32>>;     // [M, K/128, MB + 2 + MAGP] activation planes
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;  // [rows, K/128, WBITS] weight planes
@group(0) @binding(3) var<storage, read> scales: array<u32>;       // [rows, nb] packed f16
@group(0) @binding(4) var<storage, read> resid: array<f32>;        // [M, N0] (mode 1)
@group(0) @binding(5) var<storage, read_write> out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> out1: array<f32>;
@group(0) @binding(7) var<storage, read_write> out2: array<f32>;

fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let Ntot = p.N0 + p.N1 + p.N2;
  let items = select(Ntot, p.N0, MODE == 2u);
  let last = select(Ntot, 2u * p.N0, MODE == 2u) - 1u;
  let wgroups = (items + ROWS - 1u) / ROWS;
  let xgroups = (p.M + XR - 1u) / XR;
  if (idx >= wgroups * xgroups) { return; }
  let wg = idx % wgroups;
  let xg = idx / wgroups;
  // the weight rows and activation rows of this thread (clamped: an unused slot computes, writes nothing)
  var row: array<u32, 8>;
  var xrow: array<u32, 8>;
  for (var r = 0u; r < NR; r = r + 1u) { row[r] = min(wg * ROWS + (r % ROWS) + (r / ROWS) * p.N0, last); }
  for (var x = 0u; x < XR; x = x + 1u) { xrow[x] = min(xg * XR + x, p.M - 1u); }
  let nblk = p.K / 128u;
  let STR = MB + 2u + MAGP;
  let wStride = nblk * WBITS;
  var tot: array<f32, 16>;      // [activation row][weight row], lanes added as they finish
  var wa: array<vec4<u32>, 8>;
  var wb: array<vec4<u32>, 8>;
  var sc: array<f32, 8>;
  var P: array<vec4<u32>, 8>;
  var Q: array<vec4<u32>, 8>;
  var s: array<vec4<i32>, 8>;
  for (var j = 0u; j < LANES; j = j + 1u) {
    // zeroed by hand: see `la` in matmul_pop.wgsl
    var la: array<f32, 16>;
    for (var i = 0u; i < XR * NR; i = i + 1u) { la[i] = 0.0; }
    for (var b = j; b < nblk; b = b + LANES) {
      for (var r = 0u; r < NR; r = r + 1u) {
        if (WBITS == 2u) { let wi = row[r] * wStride + 2u * b; wa[r] = codes[wi]; wb[r] = codes[wi + 1u]; }
        else { wa[r] = codes[row[r] * wStride + b]; }
        if (GROUP == 128u) { sc[r] = scale_at(row[r] * p.nb + b); }
      }
      for (var x = 0u; x < XR; x = x + 1u) {
        let o = (xrow[x] * nblk + b) * STR;
        let sg = xq[o];
        if (WBITS == 2u) {
          for (var r = 0u; r < NR; r = r + 1u) {
            let d = (wa[r] ^ wb[r]) & sg;     // weights whose sign flips against a negative q
            P[r] = wa[r] ^ d;
            Q[r] = wb[r] ^ d;
            s[r] = vec4<i32>(0);
          }
          for (var m = 1u; m <= MB; m = m + 1u) {
            let pl = xq[o + m];
            for (var r = 0u; r < NR; r = r + 1u) {
              s[r] = s[r] * 2 + vec4<i32>(countOneBits(P[r] & pl)) - vec4<i32>(countOneBits(Q[r] & pl));
            }
          }
        } else {
          for (var r = 0u; r < NR; r = r + 1u) { P[r] = wa[r] ^ sg; s[r] = vec4<i32>(0); }
          var mag = vec4<i32>(0);             // sum |q| per unit
          for (var m = 1u; m <= MB; m = m + 1u) {
            let pl = xq[o + m];
            if (MAGP == 0u) { mag = mag * 2 + vec4<i32>(countOneBits(pl)); }
            for (var r = 0u; r < NR; r = r + 1u) { s[r] = s[r] * 2 + vec4<i32>(countOneBits(P[r] & pl)); }
          }
          if (MAGP == 1u) { mag = vec4<i32>(xq[o + MB + 2u]); }
          for (var r = 0u; r < NR; r = r + 1u) { s[r] = s[r] * 2 - mag; }
        }
        let xs = bitcast<vec4<f32>>(xq[o + MB + 1u]);
        // (its own loop variable: WebKit's unrolled form keeps this loop a loop when GROUP = 64)
        for (var ra = 0u; ra < NR; ra = ra + 1u) {
          let v = vec4<f32>(s[ra]) * xs;
          let i = x * NR + ra;
          if (GROUP == 128u) { la[i] = la[i] + (v.x + v.y + v.z + v.w) * sc[ra]; }
          // the two half-block scales are read here, as matmul_pop reads them: hoisted into a
          // variable the compiler fused this multiply-add differently and the rows differed
          // (so does this loop written out: see WEBKIT_UNROLL in src/pipelines.ts)
          else { la[i] = la[i] + ((v.x + v.y) * scale_at(row[ra] * p.nb + 2u * b) + (v.z + v.w) * scale_at(row[ra] * p.nb + 2u * b + 1u)); }
        }
      }
    }
    for (var i = 0u; i < XR * NR; i = i + 1u) { tot[i] = tot[i] + la[i]; }
  }
  for (var x = 0u; x < XR; x = x + 1u) {
    let m = xg * XR + x;
    if (m >= p.M) { continue; }
    for (var r = 0u; r < ROWS; r = r + 1u) {
      let n = wg * ROWS + r;
      if (n >= items) { continue; }
      let t = tot[x * NR + r];
      if (MODE == 2u) { out0[m * p.N0 + n] = (t / (1.0 + exp(-t))) * tot[x * NR + r + ROWS]; }
      else if (MODE == 1u) { out0[m * p.N0 + n] = resid[m * p.N0 + n] + t; }
      else if (n < p.N0) { out0[m * p.N0 + n] = t; }
      else if (n < p.N0 + p.N1) { out1[m * p.N1 + n - p.N0] = t; }
      else { out2[m * p.N2 + n - p.N0 - p.N1] = t; }
    }
  }
}
