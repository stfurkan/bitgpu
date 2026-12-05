// One pass of the blockwise Walsh-Hadamard rotation of an activation [rows, W].
//
// Ternary-Bonsai-2 stores its weights in a rotated basis (W_f = W * D * H), so every such matrix
// is fed H_B(D .* x): the input times a +/-1 sign vector D (one per input width W), then a
// normalized Sylvester (natural-order) Hadamard transform over consecutive B-element blocks.
// The embedding row is rotated the other way round, D .* H_B(row).
//
// H_B factors over the bits of the index (H_B = H_{B/R} (x) H_R), so the transform runs as one
// or two passes of this kernel, each over R <= 64 index values `stride` apart:
//
//   out[i] = scale * post(i) * sum_{d' < R} (-1)^popcount(d & d') * pre(j') * in[j']
//   with d = (i / stride) % R and j' = i + (d' - d) * stride
//
// pass 1: R = min(B, 64), stride 1; pass 2 (B > 64): R = B / 64, stride 64. The input signs go
// on the first pass (flags bit 0), the output signs and the 1/sqrt(B) scale on the last (bit 1).
// One thread per output element; no shared memory, no subgroup ops: every device.
struct Params { n: u32, W: u32, R: u32, stride: u32, flags: u32, scale: f32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [rows, W]
@group(0) @binding(2) var<storage, read> signs: array<f32>;     // [W] +1 / -1
@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [rows, W]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (i >= p.n) { return; }
  let d = (i / p.stride) % p.R;
  let base = i - d * p.stride;            // the element with digit 0 in this pass
  let pre = (p.flags & 1u) != 0u;
  var acc = 0.0;
  for (var e = 0u; e < p.R; e = e + 1u) {
    let j = base + e * p.stride;
    var v = x[j];
    if (pre) { v = v * signs[j % p.W]; }
    // (-1)^popcount(d & e): the Sylvester matrix entry
    acc = acc + select(v, -v, (countOneBits(d & e) & 1u) != 0u);
  }
  acc = acc * p.scale;
  if ((p.flags & 2u) != 0u) { acc = acc * signs[i % p.W]; }
  y[i] = acc;
}
