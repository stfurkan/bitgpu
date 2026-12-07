// Decode-step attention for the Qwen3.5 full-attention layers, stage 1 of 2: the scaled score
// q_h . k_j of every (head, cached position), one thread each, into a scratch buffer.
//
// attention_online_cache.wgsl walks the positions one after another with a workgroup reduction
// per position, which is right for a prefill segment (many queries, each its own workgroup) but
// makes a decode step's cost grow with the context: 0.9 ms per layer at 430 positions on an M1,
// a third of the whole step. Here every position is its own thread, so the step no longer
// depends on the context length (attn1_mix.wgsl finishes: softmax and the weighted sum of V).
// Keys are cached already RoPE'd. This is the q8 KV variant of attn1_scores.wgsl: the cache is
// 4 x snorm8 per u32 with one f32 scale per 32-element block (written by copy_kv8).
// ROLL = 1 (overflow: 'sinks' on the dense models): the cache holds UNROPED keys and row j is
// rotated at read by its cache position, k * cos + rot * sin with rot = (-second half, first
// half) - the arithmetic of attention_sg_roll.wgsl. cosT / sinT are the RoPE tables
// [positions, D/2]; with ROLL = 0 they are bound to any buffer and not read.
//
// Rows (integer prefill): S > 1 queries in one dispatch, query s being row R0 + s of q and
// seeing the first L + s cached positions. scores is then [S, H, L + S - 1]. A query's values
// do not depend on S: a prefilled row is computed exactly as the decode step computes it.
override ROLL: u32 = 0u;
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [H, D/4]
@group(0) @binding(2) var<storage, read> kcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> kcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read> cosT: array<vec4<f32>>;  // [positions, D/8] (ROLL)
@group(0) @binding(5) var<storage, read> sinT: array<vec4<f32>>;  // [positions, D/8] (ROLL)
@group(0) @binding(6) var<storage, read_write> scores: array<f32>; // [H, L]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;                  // positions the last query sees: the row length of scores
  if (t >= S * p.H * Lm) { return; }
  let s = t / (p.H * Lm);
  let h = (t / Lm) % p.H;
  let j = t % Lm;
  if (j >= p.L + s) { return; }           // causal: not visible to this query
  let D4 = p.D / 4u;
  let qb = ((p.R0 + s) * p.H + h) * D4;
  let row = j * p.KV + h / (p.H / p.KV);
  let kb = row * D4;
  let ks = row * (p.D / 32u);
  var acc = 0.0;
  if (ROLL == 0u) {
    for (var i = 0u; i < D4; i = i + 1u) { acc = acc + dot(q[qb + i], unpack4x8snorm(kcQ[kb + i])) * kcS[ks + (i >> 3u)]; }
  } else {
    let H4 = D4 / 2u;
    for (var i = 0u; i < H4; i = i + 1u) {
      let a = unpack4x8snorm(kcQ[kb + i]) * kcS[ks + (i >> 3u)];
      let b = unpack4x8snorm(kcQ[kb + i + H4]) * kcS[ks + ((i + H4) >> 3u)];
      let c = cosT[j * H4 + i];
      let s = sinT[j * H4 + i];
      acc = acc + dot(q[qb + i], a * c + (-b) * s) + dot(q[qb + i + H4], b * c + a * s);
    }
  }
  scores[t] = acc * p.scale;
}
