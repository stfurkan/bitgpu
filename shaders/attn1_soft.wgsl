// Decode-step attention, stage 2 of 4: the softmax weights, once per (query, head). The scores
// of stage 1 are replaced in place by exp(score - max), and their sum goes to lsum; stage 3
// (attn1_mix) weights the cached values with them and stage 4 (attn1_reduce) divides by the sum.
//
// One workgroup per (query, head): its 64 threads split the positions between them (thread t
// takes positions t, t + 64, ...), agree on the largest score, then write the weights and
// reduce their sum. Queries (S) as in attn1_scores.wgsl: query s has L + s positions.
struct Params { H: u32, KV: u32, D: u32, L: u32, S: u32, R0: u32, _2: u32, _3: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>; // [S, H, L + S - 1]
@group(0) @binding(2) var<storage, read_write> lsum: array<f32>;   // [S, H]
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let w = wid.y * nwg.x + wid.x;          // (query, head)
  let S = max(p.S, 1u);
  let live = w < S * p.H;                 // a padded grid can overshoot: compute, write nothing
  let s = min(w / p.H, S - 1u);
  let h = w % p.H;
  let t = lid.x;
  let L = p.L + s;
  let sb = (s * p.H + h) * (p.L + S - 1u);
  var m = -3.0e38;
  for (var j = t; j < L; j = j + 64u) { m = max(m, scores[sb + j]); }
  red[t] = m;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = max(red[t], red[t + st]); }
    workgroupBarrier();
  }
  let top = red[0];
  workgroupBarrier();                     // everyone has the maximum before `red` is reused
  var l = 0.0;
  if (live) {
    for (var j = t; j < L; j = j + 64u) {
      let e = exp(scores[sb + j] - top);
      scores[sb + j] = e;
      l = l + e;
    }
  }
  red[t] = l;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
  }
  if (t == 0u && live) { lsum[s * p.H + h] = red[0]; }
}
