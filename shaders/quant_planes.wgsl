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
// together in workgroup memory.
override MB: u32 = 7u;
override WG: u32 = 256u;
override TPU: u32 = 4u;                 // threads per unit: 1, 2, 4 or 8
override EPT: u32 = 32u / TPU;          // elements per thread (derived: do not set)
override UPW: u32 = WG / TPU;           // units per workgroup (derived: do not set)
override MAGP: u32 = 0u;                // 1: also write the unit sums of |q|
override WORDS: u32 = WG * (MB + 2u);   // (derived: do not set)
struct Params { n: u32, flags: u32, eps: f32, rows: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;       // [rows, n]
@group(0) @binding(2) var<storage, read> gamma: array<f32>;   // [n] (flags & 1)
@group(0) @binding(3) var<storage, read_write> yq: array<u32>; // [rows, n/128, MB + 2 + MAGP, 4]

var<workgroup> red: array<f32, WG>;       // reductions: the row's sum of squares, then unit maxima
var<workgroup> part: array<u32, WORDS>;   // [thread][sign, planes, sum |q|] partial words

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
    let bit = sub * EPT + e;
    sg = sg | (select(0u, 1u, v < 0.0) << bit);
    for (var m = 0u; m < MB; m = m + 1u) { pl[m] = pl[m] | (((q >> (MB - 1u - m)) & 1u) << bit); }
  }
  let w0 = t * (MB + 2u);
  part[w0] = sg;
  for (var m = 0u; m < MB; m = m + 1u) { part[w0 + 1u + m] = pl[m]; }
  part[w0 + MB + 1u] = qsum;
  workgroupBarrier();
  if (sub != 0u || !live) { return; }
  let STR = MB + 2u + MAGP;
  let o = (wid.y * (p.n / 128u) + u / 4u) * STR * 4u + (u % 4u);
  for (var m = 0u; m <= MB; m = m + 1u) {
    var w = 0u;
    for (var k = 0u; k < TPU; k = k + 1u) { w = w | part[(t + k) * (MB + 2u) + m]; }
    yq[o + m * 4u] = w;
  }
  yq[o + (MB + 1u) * 4u] = bitcast<u32>(mx / f32(QM));
  if (MAGP == 1u) {
    var w = 0u;
    for (var k = 0u; k < TPU; k = k + 1u) { w = w + part[(t + k) * (MB + 2u) + MB + 1u]; }
    yq[o + (MB + 2u) * 4u] = w;
  }
}
