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
// ROLL = 1 (overflow: 'sinks' on the dense models): the cache holds UNROPED keys and each key
// word of row j is rotated at read by the row's cache position, k * cos + rot * sin with rot =
// (-second half, first half), on the dequantized values (a word and its partner lie in
// different blocks, so the block's scale is applied before the rotation). cosT / sinT are the
// RoPE tables [positions, D/2]; with ROLL = 0 they are bound to any buffer and not read.
//
// The subgroup form of this stage is attn1_scores_sg.wgsl (faster where subgroups exist).
//
// Order: the S queries are the innermost index, so the threads that read one key row (S > 1) sit
// next to each other and the row comes from memory once for all of them. With the query
// outermost every query walked the whole cache again, and a long prefill was bound by memory
// traffic: 4,096 cached positions x 256 queries on an M1, f32 cache, 78 -> 31 ms per layer for
// the scores and 82 -> 13 ms for the value sum. A thread's own arithmetic is unchanged.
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
  let s = t % S;                          // the query innermost: see "Order" above
  let r = t / S;                          // key row = position * KV + kv head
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
    // a word and its partner lie in different blocks, so the scale applies per word; each
    // step reads four words of the first half and their partners once, and adds the four
    // rotated words of each half as (a + b) + (c + d)
    let H4 = D4 / 2u;
    let ks = r * (p.D / 32u);
    for (var i = 0u; i < H4; i = i + 4u) {
      let sa = kcS[ks + (i >> 3u)];
      let sb = kcS[ks + ((H4 + i) >> 3u)];
      let a0 = unpack4x8snorm(kcQ[kb + i]) * sa;
      let a1 = unpack4x8snorm(kcQ[kb + i + 1u]) * sa;
      let a2 = unpack4x8snorm(kcQ[kb + i + 2u]) * sa;
      let a3 = unpack4x8snorm(kcQ[kb + i + 3u]) * sa;
      let b0 = unpack4x8snorm(kcQ[kb + H4 + i]) * sb;
      let b1 = unpack4x8snorm(kcQ[kb + H4 + i + 1u]) * sb;
      let b2 = unpack4x8snorm(kcQ[kb + H4 + i + 2u]) * sb;
      let b3 = unpack4x8snorm(kcQ[kb + H4 + i + 3u]) * sb;
      let t = j * H4 + i;
      let c0 = cosT[t]; let c1 = cosT[t + 1u]; let c2 = cosT[t + 2u]; let c3 = cosT[t + 3u];
      let s0 = sinT[t]; let s1 = sinT[t + 1u]; let s2 = sinT[t + 2u]; let s3 = sinT[t + 3u];
      let l0 = a0 * c0 - b0 * s0;
      let l1 = a1 * c1 - b1 * s1;
      let l2 = a2 * c2 - b2 * s2;
      let l3 = a3 * c3 - b3 * s3;
      let u0 = b0 * c0 + a0 * s0;
      let u1 = b1 * c1 + a1 * s1;
      let u2 = b2 * c2 + a2 * s2;
      let u3 = b3 * c3 + a3 * s3;
      for (var g = 0u; g < G; g = g + 1u) {
        let o = qb + g * D4 + i;
        let h = o + H4;
        acc[g] = acc[g] + (((dot(q[o], l0) + dot(q[o + 1u], l1)) + (dot(q[o + 2u], l2) + dot(q[o + 3u], l3)))
          + ((dot(q[h], u0) + dot(q[h + 1u], u1)) + (dot(q[h + 2u], u2) + dot(q[h + 3u], u3))));
      }
    }
  }
  for (var g = 0u; g < G; g = g + 1u) { scores[(s * p.H + k * G + g) * Lm + j] = acc[g] * p.scale; }
}
