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

// Key word i (vec4, dequantized) of key row r at kb, cache position j, rotated (ROLL)
fn rkey(kb: u32, r: u32, i: u32, j: u32) -> vec4<f32> {
  let H4 = p.D / 8u;
  let lo = i < H4;
  let pi = select(i - H4, i + H4, lo);
  let a = unpack4x8snorm(kcQ[kb + i]) * kcS[r * (p.D / 32u) + (i >> 3u)];
  let b = unpack4x8snorm(kcQ[kb + pi]) * kcS[r * (p.D / 32u) + (pi >> 3u)];
  let t = j * H4 + i % H4;
  return a * cosT[t] + select(b, -b, lo) * sinT[t];
}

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
    // a word and its partner lie in different blocks: the scale applies per word, then the sum
    // order of the f32 cache's kernel, four words per step
    for (var i = 0u; i < D4; i = i + 4u) {
      let k0 = rkey(kb, r, i, j);
      let k1 = rkey(kb, r, i + 1u, j);
      let k2 = rkey(kb, r, i + 2u, j);
      let k3 = rkey(kb, r, i + 3u, j);
      for (var g = 0u; g < G; g = g + 1u) {
        let o = qb + g * D4 + i;
        acc[g] = acc[g] + ((dot(q[o], k0) + dot(q[o + 1u], k1)) + (dot(q[o + 2u], k2) + dot(q[o + 3u], k3)));
      }
    }
  }
  for (var g = 0u; g < G; g = g + 1u) { scores[(s * p.H + k * G + g) * Lm + j] = acc[g] * p.scale; }
}
