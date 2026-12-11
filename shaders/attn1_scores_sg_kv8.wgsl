// Decode-step attention, stage 1 of 4, subgroup form: the scores of attn1_scores.wgsl with the
// threads laid along head_dim instead of along the positions (q8 KV cache: 4 x snorm8 per u32, one f32 scale per 32-element block).
//
// A workgroup is NSG subgroups (SG threads each) and one (query, kv head, chunk of PC
// positions). A thread owns one vec4 column of the key rows (NSG * SG = D / 4) and
// keeps its part of the G query heads in registers; per position the threads' partial dot
// products meet in a subgroupAdd. So a key row is read once, by neighbouring threads
// (contiguous bytes), for all the heads that share it. Measured on an M1 at 4000 positions
// this is about half the time of the thread-per-row form (1.7B: 6.8 -> 3.9 ms per token f16,
// 6.7 -> 3.2 q8).
//
// With NSG > 1 (a head wider than one subgroup's columns: the hybrids, head_dim 256 at
// subgroup size 32) each subgroup's sums go to workgroup memory and are added, subgroup 0
// first, after one barrier. This assumes threads [i * SG, (i + 1) * SG) are one subgroup; the
// engine checks that at load (attn1_sg_probe) before it uses NSG > 1. (An earlier form kept
// one subgroup and gave a thread two columns; with a q8 cache that killed the GPU process on
// GitHub's hosted Mac runners, a virtualized Apple GPU. This form runs there.)
//
// ROLL = 1 (overflow: 'sinks' on the dense models): the cache holds UNROPED keys and a thread
// rotates its dequantized column of row j at read by the row's cache position, own * cos +
// partner * sin with the partner column D / 8 vec4 away (negated in the first half; its own
// block scale), as attn1_scores_kv8.wgsl does. cosT / sinT are the RoPE tables [positions,
// D/2]; with ROLL = 0 they are bound to any buffer and not read.
//
// Requires SG = the adapter's uniform subgroup size, G <= 8, NSG <= 4 and
// PC * G <= 64. Queries (S, R0) as in attn1_scores.wgsl.
enable subgroups;
override SG: u32 = 32u;
override ROLL: u32 = 0u;
override G: u32 = 1u;         // query heads per kv head (H / KV), at most 8
override PC: u32 = 8u;        // positions per workgroup
override NSG: u32 = 1u;       // subgroups per workgroup: D / 4 / SG
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [rows, H, D/4]
@group(0) @binding(2) var<storage, read> kcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> kcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read> cosT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(5) var<storage, read> sinT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(6) var<storage, read_write> scores: array<f32>; // [S, H, L + S - 1]

var<workgroup> ws: array<f32, 256>;   // [NSG, 64]: a subgroup's sums per (position, head) (NSG > 1)

@compute @workgroup_size(SG * NSG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;
  let chunks = (Lm + PC - 1u) / PC;
  // no early return: the subgroup reduction below needs every thread (a padded grid computes
  // on clamped indices and writes nothing)
  let live = wg < S * chunks * p.KV;
  // the query innermost: the workgroups that read one chunk of key rows run next to each other
  // (see "Order" in attn1_scores.wgsl)
  let s = wg % S;
  let k = (wg / S) % p.KV;
  let ch = wg / (S * p.KV);
  let Ls = p.L + s;                       // positions this query sees
  let D4 = p.D / 4u;
  let c0 = lid.x;
  let qb = ((p.R0 + s) * p.H + k * G) * D4 + c0;
  var qv: array<vec4<f32>, 8>;
  for (var g = 0u; g < G; g = g + 1u) { qv[g] = q[qb + g * D4]; }
  for (var n = 0u; n < PC; n = n + 1u) {
    let j = ch * PC + n;
    let jc = min(j, Ls - 1u);
    let row = jc * p.KV + k;
    var kk = unpack4x8snorm(kcQ[row * D4 + c0]) * kcS[row * (p.D / 32u) + (c0 >> 3u)];
    if (ROLL == 1u) {
      let H4 = D4 / 2u;
      let lo = c0 < H4;
      let pc = select(c0 - H4, c0 + H4, lo);
      let b = unpack4x8snorm(kcQ[row * D4 + pc]) * kcS[row * (p.D / 32u) + (pc >> 3u)];
      let t = jc * H4 + c0 % H4;
      kk = kk * cosT[t] + select(b, -b, lo) * sinT[t];
    }
    var d: array<f32, 8>;
    for (var g = 0u; g < G; g = g + 1u) { d[g] = dot(qv[g], kk); }
    for (var g = 0u; g < G; g = g + 1u) {
      let sum = subgroupAdd(d[g]);
      if (NSG > 1u) { if (lid.x % SG == 0u) { ws[(lid.x / SG) * 64u + n * G + g] = sum; } }
      else if (lid.x == 0u && live && j < Ls) { scores[(s * p.H + k * G + g) * Lm + j] = sum * p.scale; }
    }
  }
  if (NSG > 1u) {
    workgroupBarrier();
    for (var t = lid.x; t < PC * G; t = t + SG * NSG) {
      let j = ch * PC + t / G;
      var sum = ws[t];
      for (var i = 1u; i < NSG; i = i + 1u) { sum = sum + ws[i * 64u + t]; }
      if (live && j < Ls) { scores[(s * p.H + k * G + t % G) * Lm + j] = sum * p.scale; }
    }
  }
}
