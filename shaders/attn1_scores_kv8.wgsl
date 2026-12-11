// Decode-step attention, stage 1 of 4: the scaled scores q_h . k_j of every cached position.
//
// The kernel these replaced (shaders/reference/attention_online_cache.wgsl, now their test
// reference) walks the positions one after another with a workgroup reduction per position,
// which makes a decode step's cost grow with the context. Here the positions are spread over
// threads, so the step does not wait on a serial walk (attn1_soft, attn1_mix and attn1_reduce
// finish: softmax, the weighted sum of V).
//
// A thread is one key row (position, kv head): it reads the row once and computes the score of
// every query head that shares it (G = H / KV heads, grouped-query attention). Threads follow
// the cache's own order, so their reads are contiguous. Keys are cached already RoPE'd.
// This is the q8 KV variant of attn1_scores.wgsl: the cache is 4 x snorm8 per u32 with one f32
// scale per 32-element block (written by copy_kv8); a block's dot products are summed before
// the one multiply by its scale.
//
// Queries: S of them in one dispatch (S > 1: the rows of a prefill segment), query s being row
// R0 + s of q and seeing the first L + s cached positions; scores is [S, H, L + S - 1]. A
// query's values do not depend on S, so a prefilled row is computed exactly as the decode step
// computes it.
//
// ROLL = 1 (overflow: 'sinks' on the dense models): the cache holds UNROPED keys and row j is
// rotated at read by its cache position, k * cos + rot * sin with rot = (-second half, first
// half) - the arithmetic of attention_sg_roll.wgsl. cosT / sinT are the RoPE tables
// [positions, D/2]; with ROLL = 0 they are bound to any buffer and not read.
//
// The subgroup form of this stage is attn1_scores_sg.wgsl (faster where subgroups exist).
//
// Order: the S queries are the innermost index, so the threads that read one key row (S > 1) sit
// next to each other and the row comes from memory once for all of them. With the query
// outermost every query walked the whole cache again, and a long prefill was bound by memory
// traffic: 4,096 cached positions x 256 queries on an M1, f32 cache, 78 -> 31 ms per layer for
// the scores and 82 -> 13 ms for the value sum. A thread's own arithmetic is unchanged.
// ROLL = 1 keeps the query outermost: with the rotation at read the new order measured slower in
// Chrome on an M1 (4,000-token prefill 28 -> 33 s), the old one the same as before.
//
// Sum order: four key words per loop step, added as (a + b) + (c + d) before joining the running
// sum, so the chain of dependent adds is a quarter as long. WebKit runs this stage 2-2.5x
// faster that way (one thread per key row is its form of the stage at every depth).
override ROLL: u32 = 0u;
override G: u32 = 1u;         // query heads per kv head (H / KV), at most 8
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [rows, H, D/4]
@group(0) @binding(2) var<storage, read> kcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> kcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read> cosT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(5) var<storage, read> sinT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(6) var<storage, read_write> scores: array<f32>; // [S, H, L + S - 1]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;                  // positions the last query sees: the row length of scores
  if (t >= S * Lm * p.KV) { return; }
  // the query innermost, except under ROLL: see "Order" above
  let s = select(t % S, t / (Lm * p.KV), ROLL == 1u);
  let r = select(t / S, t % (Lm * p.KV), ROLL == 1u); // key row = position * KV + kv head
  let j = r / p.KV;
  let k = r % p.KV;
  if (j >= p.L + s) { return; }           // causal: not visible to this query
  let D4 = p.D / 4u;
  let kb = r * D4;
  let qb = ((p.R0 + s) * p.H + k * G) * D4;
  var acc: array<f32, 8>;
  if (ROLL == 0u) {
    let ks = r * (p.D / 32u);
    for (var b = 0u; b < p.D / 32u; b = b + 1u) {
      var blk: array<f32, 8>;
      for (var g = 0u; g < G; g = g + 1u) { blk[g] = 0.0; }   // by hand: see `la` in matmul_pop.wgsl
      for (var i = b * 8u; i < b * 8u + 8u; i = i + 4u) {
        let k0 = unpack4x8snorm(kcQ[kb + i]);
        let k1 = unpack4x8snorm(kcQ[kb + i + 1u]);
        let k2 = unpack4x8snorm(kcQ[kb + i + 2u]);
        let k3 = unpack4x8snorm(kcQ[kb + i + 3u]);
        for (var g = 0u; g < G; g = g + 1u) {
          let o = qb + g * D4 + i;
          blk[g] = blk[g] + ((dot(q[o], k0) + dot(q[o + 1u], k1)) + (dot(q[o + 2u], k2) + dot(q[o + 3u], k3)));
        }
      }
      let sc = kcS[ks + b];
      for (var g = 0u; g < G; g = g + 1u) { acc[g] = acc[g] + blk[g] * sc; }
    }
  } else {
    let H4 = D4 / 2u;
    for (var i = 0u; i < H4; i = i + 1u) {
      let a = unpack4x8snorm(kcQ[kb + i]) * kcS[r * (p.D / 32u) + (i >> 3u)];
      let b = unpack4x8snorm(kcQ[kb + i + H4]) * kcS[r * (p.D / 32u) + ((i + H4) >> 3u)];
      let c = cosT[j * H4 + i];
      let sn = sinT[j * H4 + i];
      let ra = a * c + (-b) * sn;
      let rb = b * c + a * sn;
      for (var g = 0u; g < G; g = g + 1u) { acc[g] = acc[g] + dot(q[qb + g * D4 + i], ra) + dot(q[qb + g * D4 + i + H4], rb); }
    }
  }
  for (var g = 0u; g < G; g = g + 1u) { scores[(s * p.H + k * G + g) * Lm + j] = acc[g] * p.scale; }
}
