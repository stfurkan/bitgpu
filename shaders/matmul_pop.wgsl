// Integer decode GEMV for ternary or 1-bit weights: y = W x for one activation row, with x as
// int8 and every product done by AND + popcount instead of float multiplies.
//
// x arrives quantized by the pass that produced it (hadamard_wg with flag 64 for the rotated
// ternary models, quant_planes for the 1-bit ones): per 32-element unit
// u, x[j] ~ q[j] * a[u] with q an integer in [-(2^MB - 1), 2^MB - 1] and a[u] = max|x| / (2^MB - 1)
// over the unit. It is stored as bit planes, per 128 elements MB + 2 vec4<u32> (one word per
// unit, bit j = element j of the unit): the sign plane, then the magnitude planes from the most
// significant bit down, then the four unit scales as f32 bits.
//
// The weights are the ternary bit planes every ternary kernel binds (see matmul_t2_split.wgsl):
// per 128 weights a vec4 of +1 masks and a vec4 of -1 masks. So for a row and a 128-block
//   P = weights whose product with the sign of q is positive, N = negative (two XORs, one AND)
//   sum over the unit of w[j] q[j] = sum over planes b of 2^b (popcount(P & m_b) - popcount(N & m_b))
// as four exact integers at a time (Horner over the planes), then one float multiply per unit by
// a[u] and by the row's weight scale. The integer sums are exact; only the quantization of x
// differs from the float kernels.
//
// 1-bit weights (WBITS = 1): one bit per weight, set = +1, clear = -1 - the layout every 1-bit
// kernel binds, read here as a vec4 of words per 128 weights. With P = weight bit XOR sign of q
// (the products that are positive) and |q| the magnitude,
//   sum over the unit of w[j] q[j] = 2 * sum over planes b of 2^b popcount(P & m_b) - sum |q|
// and the unit's sum |q| comes from the same planes, once per block for all rows - or, with
// MAGP = 1, is read from one more vec4 per block that the quantizer wrote after the scales.
//
// Shape. A workgroup is 64 threads in groups of KS: a group owns ROWS outputs, and its threads
// split the 128-element blocks of the input between them (thread ks takes blocks ks, ks + KS,
// ...), each reading a block's activation planes once for all of the group's rows. GPU threads
// are slow in series, so the fastest shape depends on the device and on the matrix (wide
// inputs, many rows); the engine picks one per use. No subgroup operations: the same kernel on
// every device.
//
// Every shape gives the same result, bit for bit. The integer sums are exact, and the float
// tail is summed in an order no shape changes: block b's contribution goes to lane b % 16, a
// lane adds its blocks in ascending order, and an output is its 16 lanes added in order. A
// thread holds the 16 / KS lanes its blocks fall in; the lanes meet in workgroup memory after
// one barrier (none when KS = 1).
//
// MODE 0: rows [N0 | N1 | N2] routed to out0 / out1 / out2 (matmul_t2_split_sg)
//      1: out0[n] = resid[n] + (W x)[n]                      (matmul_t2_resid_mr_sg)
//      2: W = [gate rows | up rows], N0 = F: out0[f] = silu(gate[f]) * up[f]   (matmul_t2_swiglu_sg);
//         an output is a feature, two weight rows
override GROUP: u32 = 128u;   // weights per f16 weight scale: 128, or 64 (Q2_0)
override MB: u32 = 7u;        // magnitude bit planes of the activation
override MODE: u32 = 0u;
override WBITS: u32 = 2u;     // 2: ternary +1 / -1 planes; 1: one sign bit per weight
override ROWS: u32 = 2u;      // outputs per thread group: at most 8, at most 4 in MODE 2
override MAGP: u32 = 0u;      // 1 (WBITS = 1): the unit sums of |q| are stored, a vec4 after the unit scales
override KS: u32 = 1u;        // threads per group (input slices): 1, 2, 4, 8 or 16, and NR <= 4 * KS
const WG: u32 = 64u;
override NR: u32 = ROWS * (1u + MODE / 2u);   // weight rows per thread (derived: do not set)
const LANES: u32 = 16u;
override LPT: u32 = LANES / KS;               // lanes per thread (derived: do not set)
struct Params { K: u32, nb: u32, N0: u32, N1: u32, N2: u32, gridX: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> xq: array<vec4<u32>>;     // [K/128, MB + 2 + MAGP] activation planes
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;  // [rows, K/128, WBITS] weight planes (WBITS = 1: sign bits)
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [rows, nb] packed f16
@group(0) @binding(4) var<storage, read> resid: array<f32>;        // [N0] (mode 1)
@group(0) @binding(5) var<storage, read_write> out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> out1: array<f32>;
@group(0) @binding(7) var<storage, read_write> out2: array<f32>;

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

override PART: u32 = (WG / KS) * NR * LANES;  // (derived: do not set) at most 4096 f32 = 16 KB
var<workgroup> part: array<f32, PART>;  // [thread group][weight row][lane] (KS > 1). Sized exactly: workgroup memory is zeroed on entry

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let slot = (wid.y * p.gridX + wid.x) * (WG / KS) + lid.x / KS;   // thread group
  let ks = lid.x % KS;
  let Ntot = p.N0 + p.N1 + p.N2;
  let items = select(Ntot, p.N0, MODE == 2u);
  let last = select(Ntot, 2u * p.N0, MODE == 2u) - 1u;
  // the weight row of each of this thread's slots (clamped: an unused slot computes, writes nothing)
  var row: array<u32, 8>;
  for (var r = 0u; r < NR; r = r + 1u) { row[r] = min(slot * ROWS + (r % ROWS) + (r / ROWS) * p.N0, last); }
  let wStride = (p.K / 128u) * WBITS;   // vec4 words per weight row
  let STR = MB + 2u + MAGP;
  let nblk = p.K / 128u;
  var P: array<vec4<u32>, 8>;
  var Q: array<vec4<u32>, 8>;
  var s: array<vec4<i32>, 8>;
  var tot: array<f32, 8>;       // KS = 1: the outputs, lanes added as they finish (ascending)
  let g0 = (lid.x / KS) * NR * LANES;
  // lane by lane (this thread's j-th lane is lane j * KS + ks), so that every index into the
  // per-row arrays is a loop constant and they stay in registers
  for (var j = 0u; j < LPT; j = j + 1u) {
    // this lane's sum per weight row. Zeroed by hand: WGSL zero-initializes a variable each time
    // its declaration is reached, but Chrome on NVIDIA / Vulkan keeps the previous iteration's
    // value for a declaration without an initializer inside a loop (measured on a Tesla T4,
    // Chrome 158), which made every lane a running total.
    var la: array<f32, 8>;
    for (var r = 0u; r < NR; r = r + 1u) { la[r] = 0.0; }
    for (var b = j * KS + ks; b < nblk; b = b + LANES) {
      let o = b * STR;
      let sg = xq[o];
      if (WBITS == 2u) {
        for (var r = 0u; r < NR; r = r + 1u) {
          let wi = row[r] * wStride + 2u * b;
          let pos = codes[wi];
          let neg = codes[wi + 1u];
          let d = (pos ^ neg) & sg;     // weights whose sign flips against a negative q
          P[r] = pos ^ d;
          Q[r] = neg ^ d;
          s[r] = vec4<i32>(0);
        }
        for (var m = 1u; m <= MB; m = m + 1u) {
          let pl = xq[o + m];
          for (var r = 0u; r < NR; r = r + 1u) {
            s[r] = s[r] * 2 + vec4<i32>(countOneBits(P[r] & pl)) - vec4<i32>(countOneBits(Q[r] & pl));
          }
        }
      } else {
        for (var r = 0u; r < NR; r = r + 1u) {
          P[r] = codes[row[r] * wStride + b] ^ sg;   // set where w * q is positive
          s[r] = vec4<i32>(0);
        }
        var mag = vec4<i32>(0);                       // sum |q| per unit
        for (var m = 1u; m <= MB; m = m + 1u) {
          let pl = xq[o + m];
          if (MAGP == 0u) { mag = mag * 2 + vec4<i32>(countOneBits(pl)); }
          for (var r = 0u; r < NR; r = r + 1u) { s[r] = s[r] * 2 + vec4<i32>(countOneBits(P[r] & pl)); }
        }
        if (MAGP == 1u) { mag = vec4<i32>(xq[o + MB + 2u]); }
        for (var r = 0u; r < NR; r = r + 1u) { s[r] = s[r] * 2 - mag; }
      }
      let xs = bitcast<vec4<f32>>(xq[o + MB + 1u]);
      for (var r = 0u; r < NR; r = r + 1u) {
        let sb = row[r] * p.nb;
        let v = vec4<f32>(s[r]) * xs;
        if (GROUP == 128u) { la[r] = la[r] + (v.x + v.y + v.z + v.w) * scale_at(sb + b); }
        else { la[r] = la[r] + ((v.x + v.y) * scale_at(sb + 2u * b) + (v.z + v.w) * scale_at(sb + 2u * b + 1u)); }
      }
    }
    for (var r = 0u; r < NR; r = r + 1u) {
      if (KS > 1u) { part[g0 + r * LANES + j * KS + ks] = la[r]; }
      else { tot[r] = tot[r] + la[r]; }
    }
  }
  // an output = its 16 lanes added in order
  if (KS > 1u) {
    workgroupBarrier();
    if (ks != 0u) { return; }
    for (var r = 0u; r < NR; r = r + 1u) {
      var t = 0.0;
      for (var l = 0u; l < LANES; l = l + 1u) { t = t + part[g0 + r * LANES + l]; }
      tot[r] = t;
    }
  }
  for (var r = 0u; r < ROWS; r = r + 1u) {
    let n = slot * ROWS + r;
    if (n >= items) { continue; }
    if (MODE == 2u) { let g = tot[r]; out0[n] = (g / (1.0 + exp(-g))) * tot[r + ROWS]; }
    else if (MODE == 1u) { out0[n] = resid[n] + tot[r]; }
    else if (n < p.N0) { out0[n] = tot[r]; }
    else if (n < p.N0 + p.N1) { out1[n - p.N0] = tot[r]; }
    else { out2[n - p.N0 - p.N1] = tot[r]; }
  }
}
