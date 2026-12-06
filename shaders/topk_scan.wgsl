// Top-K of the logits without K scans of the vocabulary. Four dispatches, exact (descending
// value, lowest id first among equals - what K rounds of argmax_masked give):
//
//   1. topk_scan mode 0   the maximum of every chunk of C logits (one thread per chunk)
//   2. topk_merge mode 2  the K largest chunk maxima; the K-th is the threshold T
//   3. topk_scan mode 1   every logit >= T is appended to a candidate list
//   4. topk_merge mode 1  the K best candidates, in order
//
// K different chunks hold a logit >= T, so at least K logits are >= T and the top-K is inside
// the candidate list; for real logits the list is a few dozen entries. Its order depends on
// thread timing, which step 4 removes (it orders by value, then id). When more than CAP logits
// are >= T (many equal logits) the list overflows: step 4 sees the count and takes its K
// winners from the full vocabulary instead, so the result is exact either way. Banned logits
// (-inf) are never candidates; with fewer than K chunks holding a finite logit, T is the
// sentinel and every finite logit is a candidate.
const WG: u32 = 64u;
const SENTINEL: f32 = -3.4e38;
struct Params { N: u32, K: u32, C: u32, mode: u32, cap: u32, _0: u32, _1: u32, _2: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> top: array<f32>;                  // [K] the largest chunk maxima, descending (mode 1)
@group(0) @binding(3) var<storage, read_write> chunkMax: array<f32>;       // [chunks] (mode 0)
@group(0) @binding(4) var<storage, read_write> count: array<atomic<u32>>;  // [1] logits >= T, may exceed cap
@group(0) @binding(5) var<storage, read_write> listIds: array<u32>;        // [cap]
@group(0) @binding(6) var<storage, read_write> listVals: array<f32>;       // [cap]

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x * WG + lid.x;
  let lo = t * p.C;
  if (p.mode == 0u) {
    if (t == 0u) { atomicStore(&count[0], 0u); }
    if (lo >= p.N) { return; }
    var m = SENTINEL;
    for (var i = lo; i < min(p.N, lo + p.C); i = i + 1u) { m = max(m, logits[i]); }
    chunkMax[t] = m;
    return;
  }
  if (lo >= p.N) { return; }
  let T = top[p.K - 1u];
  for (var i = lo; i < min(p.N, lo + p.C); i = i + 1u) {
    let v = logits[i];
    if (v >= T && v > SENTINEL) {
      let slot = atomicAdd(&count[0], 1u);
      if (slot < p.cap) { listIds[slot] = i; listVals[slot] = v; }
    }
  }
}
