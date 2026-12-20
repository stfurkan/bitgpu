// Gated DeltaNet scan over a run of tokens (prefill): the recurrence of deltanet_recur.wgsl,
//   S *= exp(g);  kv = Kn.S;  delta = (v - kv) beta;  S += Kn (x) delta;  out = Qn.S
// with the per-token work spread like deltanet_recur1.wgsl spreads the decode step: a workgroup
// covers 32 value columns of one head with 4 threads per column, each thread keeping a quarter
// of the column's DK state rows in registers across the token loop. Per token a thread adds up
// its rows' share of Kn.S and Qn.S, the four shares meet in workgroup memory, and the state is
// updated; out is taken from the state before the update, out = exp(g) (Qn.S) + delta (Qn.Kn).
// Kn, Qn and Qn.Kn come normalized from deltanet_qk_norm.wgsl; v, g and beta are read in place.
// deltanet_recur (one thread per column, three passes over it per token) is the reference this
// replaces: same recurrence, sums grouped differently, so results agree to rounding.
// Requires DK == 128 or smaller multiples of 4, DV % 32 == 0. Value head h shares key head h % HK.
// The key head dim is a pipeline constant (the engine builds the pipeline for the model's), not
// the uniform p.DK (which stays in Params, unread): with the row loops bounded by a constant the
// state values stay in registers. Bounded by the uniform (up to 0.31.0, kept as
// shaders/reference/deltanet_scan_uniform.wgsl) they lived in memory and the scan took 22 us per
// token per layer on an M1, 6 now, with results equal bit for bit (only the bounds changed).
const CG: u32 = 32u;                      // value columns per workgroup
const LN: u32 = 4u;                       // threads per column
override DK: u32 = 128u;                  // key head dim
override RW: u32 = DK / LN;               // state rows per thread (<= 32)
struct Params { S: u32, H: u32, DK: u32, DV: u32, HK: u32, betaOff: u32, loadState: u32, tOff: u32, C: u32, vOff: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> kqn: array<f32>;        // [tokens*HK, 2 DK + 4]: Kn | Qn | Kn.Qn
@group(0) @binding(2) var<storage, read> qkv: array<f32>;        // [tokens, C], v at vOff
@group(0) @binding(3) var<storage, read> gb: array<f32>;         // [g (tokens*H) ; beta at betaOff]
@group(0) @binding(4) var<storage, read> state_in: array<f32>;   // [H, DK, DV]
@group(0) @binding(5) var<storage, read_write> core: array<f32>; // [tokens, H, DV]
@group(0) @binding(6) var<storage, read_write> state_out: array<f32>; // [H, DK, DV]
var<workgroup> ksh: array<f32, 128>;      // Kn of the current token
var<workgroup> qsh: array<f32, 128>;      // Qn
var<workgroup> red: array<vec2<f32>, 128>; // per-thread shares of (Kn.S, Qn.S)

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let groups = p.DV / CG;                 // workgroups per head
  let h = wg.x / groups;
  let hk = h % p.HK;
  let t = lid.x;
  let c = t % CG;
  let dv = (wg.x % groups) * CG + c;
  let lane = t / CG;
  let d0 = lane * RW;                     // the first of this thread's state rows
  let sbase = h * DK * p.DV + dv;         // state column, stride DV
  let stride = 2u * DK + 4u;
  var s: array<f32, 32>;
  for (var j = 0u; j < RW; j = j + 1u) { s[j] = select(0.0, state_in[sbase + (d0 + j) * p.DV], p.loadState != 0u); }

  for (var tk = 0u; tk < p.S; tk = tk + 1u) {
    let tok = tk + p.tOff;                // tOff: this chunk's first token when a segment's scan is sub-chunked
    let nb = (tok * p.HK + hk) * stride;
    if (t < DK) { ksh[t] = kqn[nb + t]; qsh[t] = kqn[nb + DK + t]; }
    workgroupBarrier();
    var part = vec2<f32>(0.0);
    for (var j = 0u; j < RW; j = j + 1u) { part = part + s[j] * vec2<f32>(ksh[d0 + j], qsh[d0 + j]); }
    red[t] = part;
    workgroupBarrier();
    let sum = (red[c] + red[c + CG]) + (red[c + 2u * CG] + red[c + 3u * CG]);
    let base = tok * p.H + h;
    let gt = exp(gb[base]);
    let delta = (qkv[tok * p.C + p.vOff + h * p.DV + dv] - sum.x * gt) * gb[p.betaOff + base];
    for (var j = 0u; j < RW; j = j + 1u) { s[j] = s[j] * gt + ksh[d0 + j] * delta; }
    if (lane == 0u) { core[base * p.DV + dv] = sum.y * gt + delta * kqn[nb + 2u * DK]; }
    workgroupBarrier();                   // everyone is done with ksh / qsh / red before the next token
  }
  for (var j = 0u; j < RW; j = j + 1u) { state_out[sbase + (d0 + j) * p.DV] = s[j]; }
}
