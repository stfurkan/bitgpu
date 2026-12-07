// The draw of sampled decode on the GPU: temperature, min-p, top-p and the pick from the top-K
// candidates (descending, as topk_merge writes them), so the chosen token never leaves the GPU
// and sampled steps can be chained and pipelined like greedy ones.
//
// One thread. The randomness is the CPU's seeded stream: rnd[outIdx] is one uniform number in
// [0, 1) per decode position, uploaded before the run, so a seed gives the same tokens every
// time and a step that is replayed draws the same number.
//
// The arithmetic is src/sampler.ts sampleFromCandidates in f32: probabilities relative to the
// largest candidate, exp((v - v0) / T); min-p keeps the candidates at or above minP times the
// largest; top-p keeps the shortest leading run whose share reaches topP (the candidate that
// crosses it included); the pick walks the kept candidates subtracting their weights from
// rnd * (their sum). Slots holding the sentinel (fewer than K finite logits) are never drawn.
//
// flags & 1: no draw - the first candidate (greedy decode with penalties).
// flags & 2: set the chosen token's bit in `seen` (the set the next step's repetition and
//            presence penalties read: sampler_penalty_set.wgsl).
// maxv[outIdx] receives the largest candidate logit, the step's sanity check value.
const SENTINEL: f32 = -3.4e38;
struct Params { K: u32, outIdx: u32, invT: f32, topP: f32, minP: f32, flags: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> candIds: array<u32>;      // [K]
@group(0) @binding(2) var<storage, read> candVals: array<f32>;     // [K]
@group(0) @binding(3) var<storage, read> rnd: array<f32>;          // [positions]
@group(0) @binding(4) var<storage, read_write> tok: array<u32>;    // [positions]
@group(0) @binding(5) var<storage, read_write> maxv: array<f32>;   // [positions]
@group(0) @binding(6) var<storage, read_write> seen: array<u32>;   // [vocab / 32] bit set

@compute @workgroup_size(1)
fn main() {
  let v0 = candVals[0];
  var pick = 0u;
  if ((p.flags & 1u) == 0u) {
    var k = 0u;                              // finite candidates
    var total = 0.0;
    for (var i = 0u; i < p.K; i = i + 1u) {
      if (candVals[i] <= SENTINEL) { break; }
      total = total + exp((candVals[i] - v0) * p.invT);
      k = i + 1u;
    }
    var m = max(k, 1u);
    if (p.minP > 0.0) {
      var c = 1u;
      while (c < k && exp((candVals[c] - v0) * p.invT) >= p.minP) { c = c + 1u; }
      m = min(m, c);
    }
    if (p.topP < 1.0) {
      var cum = 0.0;
      var c = 0u;
      while (c < k) {
        cum = cum + exp((candVals[c] - v0) * p.invT) / total;
        c = c + 1u;
        if (cum >= p.topP) { break; }
      }
      m = min(m, max(c, 1u));
    }
    var sum = 0.0;
    for (var i = 0u; i < m; i = i + 1u) { sum = sum + exp((candVals[i] - v0) * p.invT); }
    var x = rnd[p.outIdx] * sum;
    pick = m - 1u;                           // the floating-point guard: the last kept candidate
    for (var i = 0u; i < m; i = i + 1u) {
      x = x - exp((candVals[i] - v0) * p.invT);
      if (x < 0.0) { pick = i; break; }
    }
  }
  let id = candIds[pick];
  tok[p.outIdx] = id;
  maxv[p.outIdx] = v0;
  if ((p.flags & 2u) != 0u) { seen[id >> 5u] = seen[id >> 5u] | (1u << (id & 31u)); }
}
