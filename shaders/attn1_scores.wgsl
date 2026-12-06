// Decode-step attention for the Qwen3.5 full-attention layers, stage 1 of 2: the scaled score
// q_h . k_j of every (head, cached position), one thread each, into a scratch buffer.
//
// attention_online_cache.wgsl walks the positions one after another with a workgroup reduction
// per position, which is right for a prefill segment (many queries, each its own workgroup) but
// makes a decode step's cost grow with the context: 0.9 ms per layer at 430 positions on an M1,
// a third of the whole step. Here every position is its own thread, so the step no longer
// depends on the context length (attn1_mix.wgsl finishes: softmax and the weighted sum of V).
// Keys are cached already RoPE'd. kv_k / kv_row read the f32 cache; the _kv8 file reads the q8 one.
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, _0: u32, _1: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [H, D/4]
@group(0) @binding(2) var<storage, read> kc: array<vec4<f32>>;   // cache [cap*KV, D/4]
@group(0) @binding(3) var<storage, read_write> scores: array<f32>; // [H, L]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (t >= p.H * p.L) { return; }
  let h = t / p.L;
  let j = t % p.L;
  let D4 = p.D / 4u;
  let qb = h * D4;
  let kb = (j * p.KV + h / (p.H / p.KV)) * D4;
  var acc = 0.0;
  for (var i = 0u; i < D4; i = i + 1u) { acc = acc + dot(q[qb + i], kc[kb + i]); }
  scores[t] = acc * p.scale;
}
