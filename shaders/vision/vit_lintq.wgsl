// Vision encoder (bitgpu/vision): y = x W^T + b for a block of rows, Q8_0 (FMT 2) or F16 (FMT 1)
// weights, tiled through workgroup memory. Same inputs, outputs and bits as vit_linear with the
// same FMT; the encoder uses it for every Q8_0 and F16 matrix and keeps vit_linear for the F32
// patch embedding.
//
// A workgroup of 128 threads computes a tile of 64 rows x 32 output columns. It walks the input
// in steps of 32 values, one Q8_0 block: the 64 rows' 32 values (xs) and the 32 columns' 32
// integer codes (ws) are copied into workgroup memory once, then every thread computes 4 rows x
// 4 columns from there (rows ty, ty + 16, ty + 32, ty + 48 and columns tx, tx + 8, tx + 16,
// tx + 24): 16 dot products of eight vec4 per block, then each sum times its column's block
// scale. A row's sums are added in exactly vit_linear's order (eight dot products from zero,
// times the scale, onto the total), so the result does not depend on the kernel: vit_linear
// reads every weight word once per sixteen rows straight from the storage buffer, this kernel
// once per 64 rows from workgroup memory, and decodes it once per 64 rows instead of sixteen.
// Rows past the block's end repeat its last row and are not written; columns past OUT (the
// 4304-wide `ffn_up` of the 9B / 27B towers is not a multiple of 32) repeat the last column and
// are not written either.
//
// F16 (FMT 1; the 9B / 27B towers' `ffn_down`, rows 4304 long): the weights are unpacked to f32
// as they are copied in (the values vit_linear unpacks), and each row's dot products are added
// onto its total one vec4 at a time in input order, vit_linear's order; the last block of a row
// whose length is not a multiple of 32 stops at the row's end. The values are held as code_t,
// which is exact only as f32: the encoder runs F16 matrices through this f32 form on every
// device.
//
// The codes are held as code_t: f32 here, f16 in vit_lintq16, which scripts/gen-shaders.ts
// writes from this file (shader-f16; an integer of -127..127 is exact in f16, so the bits are
// the same, and half the workgroup memory leaves room for more workgroups on a GPU core).
// Workgroup memory: 13,952 bytes here, 11,648 in vit_lintq16 (under the 16 KiB every browser
// allows). Measured on an M1 (Chrome 159, the 2B tower's layers): vit_linear about 200 G
// multiply-adds a second, this kernel 1.8 times that, vit_lintq16 2.3 times.
//
// Requires IN % 32 == 0 for Q8_0 (rows are whole blocks), IN % 4 == 0 for F16. The uniforms and
// the bindings are vit_linear's (YO, ADD_T, RES, ACT as there; `sc` is not read for F16).
override FMT: u32 = 2u;
alias code_t = f32; // the stored integer codes; vit_lintq16 (scripts/gen-shaders.ts) holds them as f16
struct P { YO: u32, IN: u32, OUT: u32, ADD_T: u32, RES: u32, ACT: u32, T0: u32, N: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [rows, IN/4]
@group(0) @binding(2) var<storage, read> w: array<u32>;         // [OUT, IN/4]: four int8 per word (FMT 1: [OUT, IN/2], two f16)
@group(0) @binding(3) var<storage, read> sc: array<f32>;        // FMT 2: [OUT, IN/32]
@group(0) @binding(4) var<storage, read> add: array<f32>;
@group(0) @binding(5) var<storage, read> res: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;   // [rows, OUT]

var<workgroup> xs: array<vec4<f32>, 576>;   // [64 rows][9]: a block's 8 vec4 of each row, one of padding
var<workgroup> ws: array<vec4<code_t>, 288>; // [32 columns][9]: the block's codes (F16: values) of each column
var<workgroup> ss: array<f32, 32>;          // the block's scale of each column

// (as in vit_linear: tanh of a large argument is NaN on Metal, and past 10 it is 1 in f32 anyway)
fn gelu(v: f32) -> f32 { return 0.5 * v * (1.0 + tanh(clamp(0.7978845608028654 * v * (1.0 + 0.044715 * v * v), -10.0, 10.0))); }

fn codes(word: u32) -> vec4<f32> { return vec4<f32>((vec4<i32>(i32(word)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u)); }

// vec4 c of the weight row that starts at word `base`: its four int8 codes (FMT 2) or its four
// f16 values (FMT 1)
fn wvec(base: u32, c: u32) -> vec4<f32> {
  if (FMT == 2u) { return codes(w[base + c]); }
  let k = base + 2u * c;
  return vec4<f32>(unpack2x16float(w[k]), unpack2x16float(w[k + 1u]));
}

// vit_linear's epilogue: bias (or the per-row term), the residual, GELU
fn put(r: u32, o: u32, a: f32) {
  if (o >= p.OUT) { return; }
  let ry = r + p.YO;
  var v = a + add[ry * p.ADD_T * p.OUT + o];
  if (p.RES == 1u) { v = v + res[ry * p.OUT + o]; }
  if (p.ACT == 1u) { v = gelu(v); }
  y[ry * p.OUT + o] = v;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let NTL = (p.OUT + 31u) / 32u;
  let col0 = (wg % NTL) * 32u;
  let row0 = p.T0 + (wg / NTL) * 64u;
  let last = p.T0 + p.N - 1u;
  if (row0 > last) { return; }
  let IN4 = p.IN / 4u;
  let NB = (IN4 + 7u) / 8u; // FMT 2: IN / 32
  let lastCol = p.OUT - 1u;
  let tx = lid % 8u;
  let ty = lid / 8u;
  // the copies: thread lid moves xs entries lid + 128 i (row m = e / 8, vec4 e % 8) and ws entries
  // lid + 128 i (column n = e / 8)
  let m0 = lid / 8u;
  let k4 = lid % 8u;
  let xr0 = min(row0 + m0, last) * IN4;
  let xr1 = min(row0 + m0 + 16u, last) * IN4;
  let xr2 = min(row0 + m0 + 32u, last) * IN4;
  let xr3 = min(row0 + m0 + 48u, last) * IN4;
  let wrow = select(p.IN / 2u, IN4, FMT == 2u); // words per weight row
  let wb0 = min(col0 + m0, lastCol) * wrow;
  let wb1 = min(col0 + m0 + 16u, lastCol) * wrow;
  // the thread's 4 x 4 totals: a<row><column>
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var b = 0u; b < NB; b = b + 1u) {
    let c0 = b * 8u;
    // past a row's end (F16 only) the copy repeats its last vec4, which is not read
    let ck = select(min(c0 + k4, IN4 - 1u), c0 + k4, FMT == 2u);
    xs[m0 * 9u + k4] = x[xr0 + ck];
    xs[(m0 + 16u) * 9u + k4] = x[xr1 + ck];
    xs[(m0 + 32u) * 9u + k4] = x[xr2 + ck];
    xs[(m0 + 48u) * 9u + k4] = x[xr3 + ck];
    ws[m0 * 9u + k4] = vec4<code_t>(wvec(wb0, ck));
    ws[(m0 + 16u) * 9u + k4] = vec4<code_t>(wvec(wb1, ck));
    if (FMT == 2u && lid < 32u) { ss[lid] = sc[min(col0 + lid, lastCol) * NB + b]; }
    workgroupBarrier();
    if (FMT == 1u) {
      // F16: each dot product straight onto the total, in input order
      let ni = min(8u, IN4 - c0);
      for (var i = 0u; i < ni; i = i + 1u) {
        let r0 = xs[ty * 9u + i];
        let r1 = xs[(ty + 16u) * 9u + i];
        let r2 = xs[(ty + 32u) * 9u + i];
        let r3 = xs[(ty + 48u) * 9u + i];
        let w0 = vec4<f32>(ws[tx * 9u + i]);
        let w1 = vec4<f32>(ws[(tx + 8u) * 9u + i]);
        let w2 = vec4<f32>(ws[(tx + 16u) * 9u + i]);
        let w3 = vec4<f32>(ws[(tx + 24u) * 9u + i]);
        a00 = a00 + dot(r0, w0); a01 = a01 + dot(r0, w1); a02 = a02 + dot(r0, w2); a03 = a03 + dot(r0, w3);
        a10 = a10 + dot(r1, w0); a11 = a11 + dot(r1, w1); a12 = a12 + dot(r1, w2); a13 = a13 + dot(r1, w3);
        a20 = a20 + dot(r2, w0); a21 = a21 + dot(r2, w1); a22 = a22 + dot(r2, w2); a23 = a23 + dot(r2, w3);
        a30 = a30 + dot(r3, w0); a31 = a31 + dot(r3, w1); a32 = a32 + dot(r3, w2); a33 = a33 + dot(r3, w3);
      }
      workgroupBarrier();
      continue;
    }
    // this block's sums, k<row><column>
    var k00 = 0.0; var k01 = 0.0; var k02 = 0.0; var k03 = 0.0;
    var k10 = 0.0; var k11 = 0.0; var k12 = 0.0; var k13 = 0.0;
    var k20 = 0.0; var k21 = 0.0; var k22 = 0.0; var k23 = 0.0;
    var k30 = 0.0; var k31 = 0.0; var k32 = 0.0; var k33 = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
      let r0 = xs[ty * 9u + i];
      let r1 = xs[(ty + 16u) * 9u + i];
      let r2 = xs[(ty + 32u) * 9u + i];
      let r3 = xs[(ty + 48u) * 9u + i];
      let w0 = vec4<f32>(ws[tx * 9u + i]);
      let w1 = vec4<f32>(ws[(tx + 8u) * 9u + i]);
      let w2 = vec4<f32>(ws[(tx + 16u) * 9u + i]);
      let w3 = vec4<f32>(ws[(tx + 24u) * 9u + i]);
      k00 = k00 + dot(r0, w0); k01 = k01 + dot(r0, w1); k02 = k02 + dot(r0, w2); k03 = k03 + dot(r0, w3);
      k10 = k10 + dot(r1, w0); k11 = k11 + dot(r1, w1); k12 = k12 + dot(r1, w2); k13 = k13 + dot(r1, w3);
      k20 = k20 + dot(r2, w0); k21 = k21 + dot(r2, w1); k22 = k22 + dot(r2, w2); k23 = k23 + dot(r2, w3);
      k30 = k30 + dot(r3, w0); k31 = k31 + dot(r3, w1); k32 = k32 + dot(r3, w2); k33 = k33 + dot(r3, w3);
    }
    let s0 = ss[tx];
    let s1 = ss[tx + 8u];
    let s2 = ss[tx + 16u];
    let s3 = ss[tx + 24u];
    a00 = a00 + k00 * s0; a01 = a01 + k01 * s1; a02 = a02 + k02 * s2; a03 = a03 + k03 * s3;
    a10 = a10 + k10 * s0; a11 = a11 + k11 * s1; a12 = a12 + k12 * s2; a13 = a13 + k13 * s3;
    a20 = a20 + k20 * s0; a21 = a21 + k21 * s1; a22 = a22 + k22 * s2; a23 = a23 + k23 * s3;
    a30 = a30 + k30 * s0; a31 = a31 + k31 * s1; a32 = a32 + k32 * s2; a33 = a33 + k33 * s3;
    workgroupBarrier();
  }
  let r = row0 + ty;
  let o = col0 + tx;
  if (r <= last) { put(r, o, a00); put(r, o + 8u, a01); put(r, o + 16u, a02); put(r, o + 24u, a03); }
  if (r + 16u <= last) { put(r + 16u, o, a10); put(r + 16u, o + 8u, a11); put(r + 16u, o + 16u, a12); put(r + 16u, o + 24u, a13); }
  if (r + 32u <= last) { put(r + 32u, o, a20); put(r + 32u, o + 8u, a21); put(r + 32u, o + 16u, a22); put(r + 32u, o + 24u, a23); }
  if (r + 48u <= last) { put(r + 48u, o, a30); put(r + 48u, o + 8u, a31); put(r + 48u, o + 16u, a32); put(r + 48u, o + 24u, a33); }
}
