// Decode-step attention on a short context, stage 2 of 2: softmax over the scores of
// attn1_scores.wgsl and the weighted sum of the cached values, in one dispatch (q8 KV cache:
// values read as 4 x snorm8 times a block scale).
//
// One workgroup per (query, head, four output dims); its 64 threads split the positions between
// them (thread t takes positions t, t + 64, ...), find the largest score, then sum
// exp(score - max) and exp(score - max) * v, each through a workgroup reduction. The softmax is
// redone by every workgroup of a head, so the work grows faster with the context than in the
// staged kernels (attn1_soft / attn1_mix / attn1_reduce) or the fused one (attn1_flash) - but
// it is two light dispatches a layer, and on a short context that is the fastest form on some
// GPUs (NVIDIA under Vulkan: 273 against 240 tok/s on an L4, Bonsai 1.7B, 40 positions). The
// engine measures where the others overtake it and switches there, query by query (attn1 in
// ops.ts).
struct Params { H: u32, KV: u32, D: u32, L: u32, S: u32, R0: u32, _2: u32, _3: u32 };   // S, R0: see attn1_scores.wgsl
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> scores: array<f32>;      // [H, L]
@group(0) @binding(2) var<storage, read> vcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> vcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read_write> outp: array<vec4<f32>>; // [H, D/4]
var<workgroup> rmax: array<f32, 64>;
var<workgroup> racc: array<vec4<f32>, 64>;
var<workgroup> rsum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let w = wid.y * nwg.x + wid.x;          // (head, chunk of four dims)
  let D4 = p.D / 4u;
  let S = max(p.S, 1u);
  let live = w < S * p.H * D4;            // a padded grid can overshoot: compute, write nothing
  let s = min(w / (p.H * D4), S - 1u);    // query
  let h = (w / D4) % p.H;
  let c = w % D4;
  let t = lid.x;
  let L = p.L + s;                        // positions this query sees
  let sb = (s * p.H + h) * (p.L + S - 1u);
  let hkv = h / (p.H / p.KV);
  var m = -3.0e38;
  for (var j = t; j < L; j = j + 64u) { m = max(m, scores[sb + j]); }
  rmax[t] = m;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (t < s) { rmax[t] = max(rmax[t], rmax[t + s]); }
    workgroupBarrier();
  }
  let top = rmax[0];
  var acc = vec4<f32>(0.0);
  var l = 0.0;
  for (var j = t; j < L; j = j + 64u) {
    let e = exp(scores[sb + j] - top);
    l = l + e;
    let row = j * p.KV + hkv;
    acc = acc + (e * vcS[row * (p.D / 32u) + (c >> 3u)]) * unpack4x8snorm(vcQ[row * D4 + c]);
  }
  racc[t] = acc;
  rsum[t] = l;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (t < s) { racc[t] = racc[t] + racc[t + s]; rsum[t] = rsum[t] + rsum[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u && live) { outp[((p.R0 + s) * p.H + h) * D4 + c] = racc[0] / rsum[0]; }
}
