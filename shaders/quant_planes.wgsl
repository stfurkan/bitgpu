// Integer decode, the quantizer of the 1-bit models: activation rows x [rows, n] rounded to int8
// per 32-element unit and written as the bit planes matmul_pop reads (the layout hadamard_wg
// writes for the rotated ternary models): per 128 elements MB + 2 vec4<u32>, one word per unit
// with bit j = element j of the unit - the sign plane, the magnitude planes from the most
// significant bit down, then the unit scales max|v| / (2^MB - 1) as f32 bits. With MAGP = 1 one
// more vec4 follows: each unit's sum of |q|, which the 1-bit matmul needs once per block.
// A row is workgroup_id.y; every row is computed the same way, whatever the row count.
//
// flags & 1: x is RMS-normalized first (v = x * rsqrt(mean(x^2) + eps) * gamma), the fused form
// of rmsnorm + quantize for the two norms of a layer and the final norm. Every workgroup then
// sums the whole row itself (its threads split it, a tree in workgroup memory), so the kernel
// needs no subgroup operations and no second dispatch.
//
// A workgroup owns WG / TPU units: a unit's 32 elements are split between TPU threads (a GPU
// thread is slow in series), which agree on the unit's maximum and OR their partial words
// together in workgroup memory. A thread's part of a plane is EPT bits, so it packs its
// fields (the sign plane, then the magnitude planes) EPT bits each, and its sum of |q| in one
// more word: workgroup memory is zeroed on entry, and WebKit does that a byte at a time (Safari
// 27.2, M1: 21 us of a 45 us dispatch with a word per plane and thread, 11 KB; 4 KB packed).
override MB: u32 = 7u;
override WG: u32 = 256u;
override TPU: u32 = 4u;                 // threads per unit: 1, 2, 4 or 8
override EPT: u32 = 32u / TPU;          // elements per thread (derived: do not set)
override UPW: u32 = WG / TPU;           // units per workgroup (derived: do not set)
override MAGP: u32 = 0u;                // 1: also write the unit sums of |q|
override FW: u32 = ((MB + 1u) * EPT + 31u) / 32u;   // words of a thread's packed fields (derived: do not set)
override TW: u32 = FW + 1u;             // and its sum of |q| (derived: do not set)
override FMASK: u32 = 4294967295u >> (32u - EPT);  // (derived: do not set)
override WORDS: u32 = WG * TW;          // (derived: do not set)
struct Params { n: u32, flags: u32, eps: f32, rows: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;       // [rows, n]
@group(0) @binding(2) var<storage, read> gamma: array<f32>;   // [n] (flags & 1)
@group(0) @binding(3) var<storage, read_write> yq: array<u32>; // [rows, n/128, MB + 2 + MAGP, 4]

var<workgroup> red: array<f32, WG>;       // reductions: the row's sum of squares, then unit maxima
var<workgroup> part: array<u32, WORDS>;   // [thread][TW]: field f (sign, planes) at bit f * EPT, then the sum of |q|

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let norm = (p.flags & 1u) != 0u;
  let rb = wid.y * p.n;                   // this row's first element
  var inv = 1.0;
  if (norm) {
    var ss = 0.0;
    for (var i = t; i < p.n; i = i + WG) { let v = x[rb + i]; ss = ss + v * v; }
    red[t] = ss;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st = st >> 1u) {
      if (t < st) { red[t] = red[t] + red[t + st]; }
      workgroupBarrier();
    }
    inv = inverseSqrt(red[0] / f32(p.n) + p.eps);
    workgroupBarrier();                   // everyone has the total before `red` is reused
  }
  let u = wid.x * UPW + t / TPU;          // unit
  let sub = t % TPU;
  let e0 = u * 32u + sub * EPT;
  let live = u * 32u < p.n;
  var val: array<f32, 32>;
  var mx = 0.0;
  for (var e = 0u; e < EPT; e = e + 1u) {
    var v = 0.0;
    if (live) {
      v = x[rb + e0 + e];
      if (norm) { v = v * inv * gamma[e0 + e]; }
    }
    val[e] = v;
    mx = max(mx, abs(v));
  }
  red[t] = mx;
  workgroupBarrier();
  let t0 = t - sub;
  for (var k = 0u; k < TPU; k = k + 1u) { mx = max(mx, red[t0 + k]); }
  let QM = (1u << MB) - 1u;
  let qs = select(0.0, f32(QM) / mx, mx > 0.0);
  var sg = 0u;
  var qsum = 0u;
  var pl: array<u32, 8>;
  for (var e = 0u; e < EPT; e = e + 1u) {
    let v = val[e];
    let q = min(u32(round(abs(v) * qs)), QM);
    qsum = qsum + q;
    sg = sg | (select(0u, 1u, v < 0.0) << e);
    for (var m = 0u; m < MB; m = m + 1u) { pl[m] = pl[m] | (((q >> (MB - 1u - m)) & 1u) << e); }
  }
  var pk: array<u32, 10>;
  pk[0] = sg;
  for (var m = 1u; m <= MB; m = m + 1u) { pk[(m * EPT) / 32u] = pk[(m * EPT) / 32u] | (pl[m - 1u] << ((m * EPT) % 32u)); }
  pk[FW] = qsum;
  for (var i = 0u; i < TW; i = i + 1u) { part[t * TW + i] = pk[i]; }
  workgroupBarrier();
  if (sub != 0u || !live) { return; }
  let STR = MB + 2u + MAGP;
  let o = (wid.y * (p.n / 128u) + u / 4u) * STR * 4u + (u % 4u);
  for (var m = 0u; m <= MB; m = m + 1u) {
    var w = 0u;
    for (var k = 0u; k < TPU; k = k + 1u) { w = w | (((part[(t + k) * TW + (m * EPT) / 32u] >> ((m * EPT) % 32u)) & FMASK) << (k * EPT)); }
    yq[o + m * 4u] = w;
  }
  yq[o + (MB + 1u) * 4u] = bitcast<u32>(mx / f32(QM));
  if (MAGP == 1u) {
    var w = 0u;
    for (var k = 0u; k < TPU; k = k + 1u) { w = w + part[(t + k) * TW + FW]; }
    yq[o + (MB + 2u) * 4u] = w;
  }
}
