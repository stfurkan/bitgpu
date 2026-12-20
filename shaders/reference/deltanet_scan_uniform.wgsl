// The gated DeltaNet prefill scan as it ran up to 0.31.0: deltanet_scan.wgsl with the key head dim
// read from the uniform (p.DK) instead of fixed when the pipeline is built. The engine no longer
// runs it; scripts/verify-kernels.mjs runs both on the same inputs and requires deltanet_scan to
// reproduce it bit for bit (the arithmetic and its order are the same; only the loop bounds became
// pipeline constants, which keeps the per-thread state in registers).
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
const CG: u32 = 32u;                      // value columns per workgroup
const LN: u32 = 4u;                       // threads per column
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
  let DK = p.DK;
  let rows = DK / LN;                     // state rows this thread keeps (<= 32)
  let d0 = lane * rows;
  let sbase = h * DK * p.DV + dv;         // state column, stride DV
  let stride = 2u * DK + 4u;
  var s: array<f32, 32>;
  for (var j = 0u; j < rows; j = j + 1u) { s[j] = select(0.0, state_in[sbase + (d0 + j) * p.DV], p.loadState != 0u); }

  for (var tk = 0u; tk < p.S; tk = tk + 1u) {
    let tok = tk + p.tOff;                // tOff: this chunk's first token when a segment's scan is sub-chunked
    let nb = (tok * p.HK + hk) * stride;
    if (t < DK) { ksh[t] = kqn[nb + t]; qsh[t] = kqn[nb + DK + t]; }
    workgroupBarrier();
    var part = vec2<f32>(0.0);
    for (var j = 0u; j < rows; j = j + 1u) { part = part + s[j] * vec2<f32>(ksh[d0 + j], qsh[d0 + j]); }
    red[t] = part;
    workgroupBarrier();
    let sum = (red[c] + red[c + CG]) + (red[c + 2u * CG] + red[c + 3u * CG]);
    let base = tok * p.H + h;
    let gt = exp(gb[base]);
    let delta = (qkv[tok * p.C + p.vOff + h * p.DV + dv] - sum.x * gt) * gb[p.betaOff + base];
    for (var j = 0u; j < rows; j = j + 1u) { s[j] = s[j] * gt + ksh[d0 + j] * delta; }
    if (lane == 0u) { core[base * p.DV + dv] = sum.y * gt + delta * kqn[nb + 2u * DK]; }
    workgroupBarrier();                   // everyone is done with ksh / qsh / red before the next token
  }
  for (var j = 0u; j < rows; j = j + 1u) { state_out[sbase + (d0 + j) * p.DV] = s[j]; }
}
