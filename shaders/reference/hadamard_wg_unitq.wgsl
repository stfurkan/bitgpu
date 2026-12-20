// hadamard_wg.wgsl as it ran up to 0.31.0, when one thread per 32-element unit quantized the
// rotated block (flag 64): its largest magnitude, then all of its bit-plane words. The engine no
// longer runs it; scripts/verify-kernels.mjs runs both on the quantized cases and requires
// hadamard_wg to reproduce it bit for bit.
// The blockwise Walsh-Hadamard rotation of an activation [rows, W] in ONE dispatch, with the
// steps that usually sit around it folded in: optionally the RMSNorm that produces the input,
// a second output holding the normed (unrotated) vector, and the value-head regroup of a
// gated-DeltaNet output. See hadamard.wgsl for what the rotation is and why (Ternary-Bonsai-2
// weights are stored in a rotated basis); that kernel remains the fallback and the reference.
//
// One workgroup per (row, block of BSZ). Thread t owns the block's elements t, t + LN, ...
// (BSZ / LN of them, at most 16). The transform is the usual butterfly network over the bits of
// the index: the high bits (spans LN and up) pair elements of the same thread and run in
// registers; the low bits (spans 1 .. LN/2) run in workgroup memory, one barrier per two bits.
// With the norm, every block's workgroup first sums the squares of the whole row (W / LN
// values per thread, a tree across threads): redundant across the row's blocks, and cheap.
//
// flags: 1 = multiply the input by the sign vector (forward rotation, H(D .* x))
//        2 = multiply the output by it (inverse, D .* H(x): an embedding row)
//        4 = RMSNorm first: v = x * rsqrt(mean(x^2) + eps) * gamma
//        8 = also write the normed vector to y2
//       16 = read the input regrouped: element g takes x[h + hd * (g/hd/rep + nk * (g/hd % rep))]
//            with h = g % hd (value heads tiled -> grouped, see gdn_regroup.wgsl)
//       32 = gated attention output: multiply the input by sigmoid(gate), the gate read in place
//            from the doubled q projection bound as `gamma`: [rows, W / hd heads, 2 hd], gate in
//            the second half of each head (gate_sigmoid.wgsl after split_head.wgsl)
//       64 = write the result quantized for the integer decode kernels instead of as f32: to
//            yq, nothing to y. Per 32-element unit, q = round(v * QM / max|v|) with
//            QM = 2^MB - 1, stored as bit planes - per 128 elements MB + 2 vec4<u32>, one word
//            per unit: signs, magnitude bits from the most significant down, then the unit
//            scales max|v| / QM as f32 bits (the layout matmul_pop.wgsl reads)
// Workgroup memory is 4 * BSZ bytes: exactly WebGPU's guaranteed 16 KB at BSZ = 4096.
override LN: u32 = 128u;                  // threads per workgroup, a power of two, BSZ/16 <= LN <= BSZ
override BSZ: u32 = 512u;                 // Hadamard block size, a multiple of 32
override MB: u32 = 7u;                    // magnitude bit planes of the quantized output
struct Params { rows: u32, W: u32, flags: u32, eps: f32, scale: f32, hd: u32, nk: u32, rep: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [rows, W]
@group(0) @binding(2) var<storage, read> signs: array<f32>;     // [W] +1 / -1
@group(0) @binding(3) var<storage, read> gamma: array<f32>;     // [W] norm weight (flag 4), or the gate source (flag 32)
@group(0) @binding(4) var<storage, read_write> y: array<f32>;   // [rows, W]
@group(0) @binding(5) var<storage, read_write> y2: array<f32>;  // [rows, W] (flag 8)
@group(0) @binding(6) var<storage, read_write> yq: array<u32>;  // [rows, W/128, MB + 2, 4] (flag 64)
var<workgroup> a: array<f32, BSZ>;

@compute @workgroup_size(LN)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let nb = p.W / BSZ;
  let widx = wid.y * nwg.x + wid.x;
  let live = widx < p.rows * nb;          // a padded 2-D grid can overshoot: compute, write nothing
  let rbase = min(widx / nb, p.rows - 1u) * p.W;
  let blk = widx % nb;
  let t = lid.x;
  let C = BSZ / LN;
  let norm = (p.flags & 4u) != 0u;
  var inv = 1.0;
  if (norm) {
    var s = 0.0;
    for (var i = t; i < p.W; i = i + LN) { let v = x[rbase + i]; s = s + v * v; }
    a[t] = s;
    workgroupBarrier();
    for (var st = LN / 2u; st > 0u; st = st >> 1u) {
      if (t < st) { a[t] = a[t] + a[t + st]; }
      workgroupBarrier();
    }
    inv = inverseSqrt(a[0] / f32(p.W) + p.eps);
    workgroupBarrier();                   // everyone has the total before `a` is reused
  }
  var loc: array<f32, 16>;
  for (var j = 0u; j < C; j = j + 1u) {
    let g = blk * BSZ + t + LN * j;
    var src = g;
    if ((p.flags & 16u) != 0u) {
      let q = g / p.hd;
      src = g % p.hd + p.hd * (q / p.rep + p.nk * (q % p.rep));
    }
    var v = x[rbase + src];
    if (norm) { v = v * inv * gamma[src]; }
    if ((p.flags & 32u) != 0u) { v = v / (1.0 + exp(-gamma[2u * rbase + (g / p.hd) * 2u * p.hd + p.hd + g % p.hd])); }
    if ((p.flags & 8u) != 0u && live) { y2[rbase + g] = v; }
    if ((p.flags & 1u) != 0u) { v = v * signs[g]; }
    loc[j] = v;
  }
  for (var s = 1u; s < C; s = s << 1u) {  // spans LN * s: both ends belong to this thread
    for (var j = 0u; j < C; j = j + 1u) {
      if ((j & s) == 0u) { let u = loc[j]; let w = loc[j + s]; loc[j] = u + w; loc[j + s] = u - w; }
    }
  }
  for (var j = 0u; j < C; j = j + 1u) { a[t + LN * j] = loc[j]; }
  workgroupBarrier();
  // spans below LN, two bits per barrier: thread t with both bits clear does the 4-point
  // butterfly of threads t, t + s, t + 2s, t + 3s; a last single bit when log2(LN) is odd
  var s = 1u;
  for (; s * 2u < LN; s = s << 2u) {
    if ((t & (3u * s)) == 0u) {
      for (var j = 0u; j < C; j = j + 1u) {
        let i = t + LN * j;
        let v0 = a[i];
        let v1 = a[i + s];
        let v2 = a[i + 2u * s];
        let v3 = a[i + 3u * s];
        let p0 = v0 + v1;
        let p1 = v0 - v1;
        let p2 = v2 + v3;
        let p3 = v2 - v3;
        a[i] = p0 + p2;
        a[i + s] = p1 + p3;
        a[i + 2u * s] = p0 - p2;
        a[i + 3u * s] = p1 - p3;
      }
    }
    workgroupBarrier();
  }
  if (s < LN) {
    if ((t & s) == 0u) {
      for (var j = 0u; j < C; j = j + 1u) {
        let i = t + LN * j;
        let u = a[i];
        let w = a[i + s];
        a[i] = u + w;
        a[i + s] = u - w;
      }
    }
    workgroupBarrier();
  }
  if ((p.flags & 64u) != 0u) {
    // one thread per 32-element unit of the block: its largest magnitude, then its bit planes
    let QM = (1u << MB) - 1u;
    let STR = MB + 2u;
    for (var u = t; u < BSZ / 32u; u = u + LN) {
      var mx = 0.0;
      for (var e = 0u; e < 32u; e = e + 1u) { mx = max(mx, abs(a[u * 32u + e])); }
      let inv = select(0.0, f32(QM) / mx, mx > 0.0);
      var sg = 0u;
      var pl: array<u32, 8>;
      for (var m = 0u; m < MB; m = m + 1u) { pl[m] = 0u; }   // by hand: see `la` in matmul_pop.wgsl
      for (var e = 0u; e < 32u; e = e + 1u) {
        let v = a[u * 32u + e];
        let q = min(u32(round(abs(v) * inv)), QM);
        sg = sg | (select(0u, 1u, v < 0.0) << e);
        for (var m = 0u; m < MB; m = m + 1u) { pl[m] = pl[m] | (((q >> (MB - 1u - m)) & 1u) << e); }
      }
      let gu = (rbase + blk * BSZ) / 32u + u;       // unit index over all rows
      let o = (gu / 4u) * STR * 4u + (gu % 4u);
      if (live) {
        yq[o] = sg;
        for (var m = 0u; m < MB; m = m + 1u) { yq[o + (m + 1u) * 4u] = pl[m]; }
        yq[o + (MB + 1u) * 4u] = bitcast<u32>(mx * p.scale / f32(QM));
      }
    }
    return;
  }
  for (var j = 0u; j < C; j = j + 1u) {
    let g = blk * BSZ + t + LN * j;
    var v = a[t + LN * j] * p.scale;
    if ((p.flags & 2u) != 0u) { v = v * signs[g]; }
    if (live) { y[rbase + g] = v; }
  }
}
