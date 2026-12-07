// Decode-step attention, stage 1 of 4, subgroup form: the scores of attn1_scores.wgsl with the
// threads laid along head_dim instead of along the positions (q8 KV cache: 4 x snorm8 per u32, one f32 scale per 32-element block).
//
// A workgroup is ONE subgroup (SG threads) and one (query, kv head, chunk of PC positions). A
// thread owns CPT = D / 4 / SG vec4 columns of the key rows and keeps its part of the G query
// heads in registers; per position the threads' partial dot products meet in a subgroupAdd. So
// a key row is read once, by neighbouring threads (contiguous bytes), for all the heads that
// share it. Measured on an M1 at 4000 positions this is about half the time of the
// thread-per-row form (1.7B: 6.8 -> 3.9 ms per token f16, 6.7 -> 3.2 q8).
//
// Requires workgroup_size == subgroup size (the engine sets SG to the adapter's uniform
// subgroup size), D / 4 a multiple of SG, and G * CPT <= 16. No ROLL form: the rolling window
// uses attn1_scores.wgsl. Queries (S, R0) as in attn1_scores.wgsl.
enable subgroups;
override SG: u32 = 32u;
override G: u32 = 1u;         // query heads per kv head (H / KV), at most 8
override PC: u32 = 8u;        // positions per workgroup
override CPT: u32 = 1u;       // vec4 columns per thread: D / 4 / SG
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [rows, H, D/4]
@group(0) @binding(2) var<storage, read> kcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> kcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read_write> scores: array<f32>; // [S, H, L + S - 1]

@compute @workgroup_size(SG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;
  let chunks = (Lm + PC - 1u) / PC;
  // no early return: the subgroup reduction below needs every thread (a padded grid computes
  // on clamped indices and writes nothing)
  let live = wg < S * chunks * p.KV;
  let k = wg % p.KV;
  let ch = (wg / p.KV) % chunks;
  let s = min(wg / (p.KV * chunks), S - 1u);
  let Ls = p.L + s;                       // positions this query sees
  let D4 = p.D / 4u;
  let c0 = lid.x * CPT;
  let qb = ((p.R0 + s) * p.H + k * G) * D4 + c0;
  var qv: array<vec4<f32>, 16>;
  for (var g = 0u; g < G; g = g + 1u) {
    for (var e = 0u; e < CPT; e = e + 1u) { qv[g * CPT + e] = q[qb + g * D4 + e]; }
  }
  for (var n = 0u; n < PC; n = n + 1u) {
    let j = ch * PC + n;
    let row = min(j, Ls - 1u) * p.KV + k;
    var d: array<f32, 8>;
    for (var g = 0u; g < G; g = g + 1u) { d[g] = 0.0; }   // by hand: see `la` in matmul_pop.wgsl
    for (var e = 0u; e < CPT; e = e + 1u) {
      let kk = unpack4x8snorm(kcQ[row * D4 + c0 + e]) * kcS[row * (p.D / 32u) + ((c0 + e) >> 3u)];
      for (var g = 0u; g < G; g = g + 1u) { d[g] = d[g] + dot(qv[g * CPT + e], kk); }
    }
    for (var g = 0u; g < G; g = g + 1u) {
      let sum = subgroupAdd(d[g]);
      if (lid.x == 0u && live && j < Ls) { scores[(s * p.H + k * G + g) * Lm + j] = sum * p.scale; }
    }
  }
}
