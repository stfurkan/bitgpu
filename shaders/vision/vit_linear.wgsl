// Vision encoder (bitgpu/vision): y = x W^T + b for a block of rows, the weight in the format
// the mmproj file stores it in.
//
//   FMT 2  Q8_0: int8 values with one f16 scale per 32 along a weight row (split at load into
//          `w`, four int8 per word, and `sc`, the scales as f32)
//   FMT 1  F16: two values per word, read with unpack2x16float (core WGSL, no shader-f16).
//          The 9B / 27B towers keep `ffn_down` this way (its rows are 4304 long: not a
//          multiple of 32)
//
// The encoder runs the Q8_0 and F16 matrices through the tiled vit_lintq (same bits) and this
// kernel for the F32 patch embedding; the gates run every matrix through it as the reference.
//   FMT 0  F32 bits (the patch embedding)
//
// A thread computes one output column for sixteen consecutive rows: it decodes each weight word
// once and uses it sixteen times. Decoding int8 is most of the work: on an M1, 4 rows per
// thread ran at 83 G multiply-adds a second, 8 at 153, 16 at 244, 32 at 187; more than one
// column per thread was slower at every row count. Threads of a workgroup are consecutive
// columns of the same rows, so those rows stay in the GPU's cache.
//
// The rows are [T0, T0 + N) of x; row r goes to row r + YO of y (YO wraps: the caller passes a
// negative offset as its two's complement), so a block can be read from or written to a small
// scratch buffer. add is the bias [OUT], or a per-row term [rows, OUT] when ADD_T = 1 (patch
// embedding: bias + position embedding). RES = 1 adds res [rows, OUT] (the residual stream;
// never the buffer y is). add and res are indexed like y. ACT = 1 applies GELU in its tanh form, the one the
// reference (llama.cpp) uses for this tower and its projector.
override FMT: u32 = 2u;
struct P { YO: u32, IN: u32, OUT: u32, ADD_T: u32, RES: u32, ACT: u32, T0: u32, N: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;   // [rows, IN/4]
@group(0) @binding(2) var<storage, read> w: array<u32>;         // [OUT, IN] in FMT's packing
@group(0) @binding(3) var<storage, read> sc: array<f32>;        // FMT 2: [OUT, IN/32]
@group(0) @binding(4) var<storage, read> add: array<f32>;
@group(0) @binding(5) var<storage, read> res: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;   // [rows, OUT]

// (the argument is clamped: tanh of a large value is NaN on Metal, and past 10 it is 1 in f32 anyway)
fn gelu(v: f32) -> f32 { return 0.5 * v * (1.0 + tanh(clamp(0.7978845608028654 * v * (1.0 + 0.044715 * v * v), -10.0, 10.0))); }

var<private> xr: array<u32, 16>; // where each of the thread's rows starts in x

// the sixteen rows' dot products with one weight word, four rows to a column
fn step(c: u32, wv: vec4<f32>) -> mat4x4<f32> {
  return mat4x4<f32>(
    vec4<f32>(dot(x[xr[0] + c], wv), dot(x[xr[1] + c], wv), dot(x[xr[2] + c], wv), dot(x[xr[3] + c], wv)),
    vec4<f32>(dot(x[xr[4] + c], wv), dot(x[xr[5] + c], wv), dot(x[xr[6] + c], wv), dot(x[xr[7] + c], wv)),
    vec4<f32>(dot(x[xr[8] + c], wv), dot(x[xr[9] + c], wv), dot(x[xr[10] + c], wv), dot(x[xr[11] + c], wv)),
    vec4<f32>(dot(x[xr[12] + c], wv), dot(x[xr[13] + c], wv), dot(x[xr[14] + c], wv), dot(x[xr[15] + c], wv)));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let o = t % p.OUT;
  let g = t / p.OUT;
  if (g * 16u >= p.N) { return; }
  let r0 = p.T0 + g * 16u;
  let last = p.T0 + p.N - 1u;
  let IN4 = p.IN / 4u;
  for (var k = 0u; k < 16u; k = k + 1u) { xr[k] = min(r0 + k, last) * IN4; }
  var acc = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  if (FMT == 2u) {
    let NB = p.IN / 32u;
    let wb = o * IN4;
    for (var b = 0u; b < NB; b = b + 1u) {
      var blk = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
      for (var i = 0u; i < 8u; i = i + 1u) {
        let c = b * 8u + i;
        blk = blk + step(c, vec4<f32>((vec4<i32>(i32(w[wb + c])) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u)));
      }
      acc = acc + blk * sc[o * NB + b];
    }
  } else if (FMT == 1u) {
    let wb = o * (p.IN / 2u);
    for (var c = 0u; c < IN4; c = c + 1u) {
      acc = acc + step(c, vec4<f32>(unpack2x16float(w[wb + 2u * c]), unpack2x16float(w[wb + 2u * c + 1u])));
    }
  } else {
    let wb = o * p.IN;
    for (var c = 0u; c < IN4; c = c + 1u) {
      acc = acc + step(c, bitcast<vec4<f32>>(vec4<u32>(w[wb + 4u * c], w[wb + 4u * c + 1u], w[wb + 4u * c + 2u], w[wb + 4u * c + 3u])));
    }
  }
  for (var k = 0u; k < 16u; k = k + 1u) {
    let r = r0 + k;
    if (r > last) { break; }
    let ry = r + p.YO;
    var v = acc[k / 4u][k % 4u] + add[ry * p.ADD_T * p.OUT + o];
    if (p.RES == 1u) { v = v + res[ry * p.OUT + o]; }
    if (p.ACT == 1u) { v = gelu(v); }
    y[ry * p.OUT + o] = v;
  }
}
