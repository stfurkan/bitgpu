// Vision encoder, attention stage 1 of 2: a block of fused qkv rows [N, 3C] (a scratch buffer,
// row i is patch T0 + i) split into the three layouts vit_flash reads with unit stride:
//
//   q, k  [H, T, D]      head-major, after the tower's two-dimensional RoPE: a head of D
//                        values is D/2 pairs (i, i + D/2); the first half of the pairs rotates
//                        by the patch's line, the second by its column (cos / sin tables
//                        [T, D/2], built on the CPU from the patch grid)
//   vt    [H, D/4, T]    the values transposed, four per word: the values of a tile of 16
//                        consecutive patches are then 16 consecutive vec4 per column
//
// One thread per (row, head, part), part 0 = query, 1 = key, 2 = value.
struct P { T: u32, C: u32, H: u32, D: u32, T0: u32, N: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> cosT: array<f32>;
@group(0) @binding(3) var<storage, read> sinT: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> k: array<f32>;
@group(0) @binding(6) var<storage, read_write> vt: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (t >= p.N * p.H * 3u) { return; }
  let part = t % 3u;
  let h = (t / 3u) % p.H;
  let i = t / (3u * p.H);
  let r = p.T0 + i;
  let src = i * 3u * p.C + part * p.C + h * p.D;
  if (part == 2u) {
    let D4 = p.D / 4u;
    for (var d = 0u; d < p.D; d = d + 1u) { vt[((h * D4 + d / 4u) * p.T + r) * 4u + d % 4u] = qkv[src + d]; }
    return;
  }
  let n = p.D / 2u;
  let dst = (h * p.T + r) * p.D;
  for (var j = 0u; j < n; j = j + 1u) {
    let c = cosT[r * n + j];
    let s = sinT[r * n + j];
    let a0 = qkv[src + j];
    let a1 = qkv[src + j + n];
    if (part == 0u) {
      q[dst + j] = a0 * c - a1 * s;
      q[dst + j + n] = a0 * s + a1 * c;
    } else {
      k[dst + j] = a0 * c - a1 * s;
      k[dst + j + n] = a0 * s + a1 * c;
    }
  }
}
