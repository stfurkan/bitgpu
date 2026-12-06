// The K best of a set of (id, value) candidates, written in descending order (lowest id first
// among equal values) - the order K rounds of argmax_masked produce. One workgroup, K rounds:
// round r takes the best candidate that comes strictly after round r-1's winner in that order,
// so no list of earlier winners is searched. Candidate ids must be unique. With fewer than K
// finite candidates the remaining slots get (id 0, sentinel), as argmax_masked does.
//
// The candidates (see topk_scan.wgsl for the whole top-K):
//   mode 2  full[0 .. N), id = index                                (the chunk maxima)
//   mode 1  the list (ids, vals) of count[0] entries, or - when the list overflowed its
//           capacity M - full[0 .. N) again                         (the logits)
const WG: u32 = 256u;
const SENTINEL: f32 = -3.4e38;
struct Params { M: u32, K: u32, N: u32, mode: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ids: array<u32>;             // [M]
@group(0) @binding(2) var<storage, read> vals: array<f32>;            // [M]
@group(0) @binding(3) var<storage, read> full: array<f32>;            // [N]
@group(0) @binding(4) var<storage, read> count: array<u32>;           // [1]
@group(0) @binding(5) var<storage, read_write> candIds: array<u32>;   // [K]
@group(0) @binding(6) var<storage, read_write> candVals: array<f32>;  // [K]

var<workgroup> sval: array<f32, 256>;
var<workgroup> sidx: array<u32, 256>;
var<workgroup> prevVal: f32;
var<workgroup> prevId: u32;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let listed = count[0];
  let direct = p.mode == 2u || listed > p.M;
  let limit = select(listed, p.N, direct);
  for (var r = 0u; r < p.K; r = r + 1u) {
    let pv = prevVal;
    let pi = prevId;
    var bv = SENTINEL;
    var bi = 0u;
    for (var i = tid; i < limit; i = i + WG) {
      var v = 0.0;
      var id = i;
      if (direct) { v = full[i]; } else { v = vals[i]; id = ids[i]; }
      let after = r == 0u || v < pv || (v == pv && id > pi);
      if (after && v > SENTINEL && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    }
    sval[tid] = bv; sidx[tid] = bi;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s >> 1u) {
      if (tid < s) {
        let ov = sval[tid + s]; let oi = sidx[tid + s];
        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) { sval[tid] = ov; sidx[tid] = oi; }
      }
      workgroupBarrier();
    }
    if (tid == 0u) { candIds[r] = sidx[0]; candVals[r] = sval[0]; prevVal = sval[0]; prevId = sidx[0]; }
    workgroupBarrier();
  }
}
