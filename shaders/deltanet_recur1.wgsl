// Gated DeltaNet recurrence for ONE token (the decode step). The recurrence is deltanet_recur's:
//   S *= exp(g);  kv = Kn.S;  delta = (v - kv) beta;  S += Kn (x) delta;  out = Qn.S
// arranged so that no thread runs a long loop (deltanet_recur gives each thread a whole state
// column and three passes over it, which is what a decode step spent its time on):
//   - a workgroup covers 32 value columns of one head with 4 threads per column, each thread
//     owning a quarter of the column's DK rows;
//   - out is taken from the state BEFORE the update, out = exp(g) (Qn.S) + delta (Qn.Kn), so the
//     state is read once for both dot products and then rewritten without a running sum;
//   - the q / k norms are one tree reduction per workgroup;
//   - q, k and v are read in place from the conv output (q | k | v per token).
// Sums are grouped differently from deltanet_recur (4 partial sums per column), so results agree
// to rounding, not bit for bit. Requires DK % 4 == 0, DV % 32 == 0, DK <= 128.
// Value head h shares key/query head h % HK (see deltanet_recur.wgsl for the head layout).
const CG: u32 = 32u;                      // value columns per workgroup
const LN: u32 = 4u;                       // threads per column
struct Params { H: u32, DK: u32, DV: u32, HK: u32, loadState: u32, _0: u32, _1: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;        // [HK*DK | HK*DK | H*DV]
@group(0) @binding(2) var<storage, read> gb: array<f32>;         // [g (H) ; beta (H)]
@group(0) @binding(3) var<storage, read> state_in: array<f32>;   // [H, DK, DV]
@group(0) @binding(4) var<storage, read_write> core: array<f32>; // [H, DV]
@group(0) @binding(5) var<storage, read_write> state_out: array<f32>; // [H, DK, DV]
var<workgroup> ksh: array<f32, 128>;      // raw k of this head
var<workgroup> qsh: array<f32, 128>;      // raw q
var<workgroup> red: array<vec3<f32>, 128>; // norm tree: (k.k, q.q, k.q); then per-thread (Kn.S, Qn.S) partials

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let groups = p.DV / CG;                 // workgroups per head
  let h = wg.x / groups;
  let hk = h % p.HK;
  let t = lid.x;
  let dv = (wg.x % groups) * CG + (t % CG);
  let lane = t / CG;
  let DK = p.DK;
  let KD = p.HK * DK;                     // q at 0, k at KD, v at 2 KD
  var kq = vec3<f32>(0.0);
  if (t < DK) {
    let kx = qkv[KD + hk * DK + t];
    let qx = qkv[hk * DK + t];
    ksh[t] = kx;
    qsh[t] = qx;
    kq = vec3<f32>(kx * kx, qx * qx, kx * qx);
  }
  red[t] = kq;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
  }
  let n = red[0];
  workgroupBarrier();                     // every thread has read the totals before red is reused
  let ik = inverseSqrt(n.x + 1e-6);                               // 1 / |k|
  let iq = inverseSqrt(n.y + 1e-6) * inverseSqrt(f32(DK));        // 1 / (|q| sqrt(DK))
  let gt = exp(gb[h]);
  let bt = gb[p.H + h];
  let load = p.loadState != 0u;
  let sbase = h * DK * p.DV + dv;         // state column, stride DV
  let d0 = lane * (DK / LN);
  let d1 = d0 + DK / LN;
  var part = vec2<f32>(0.0);              // (k.S, q.S) over this thread's rows, raw k and q
  for (var dk = d0; dk < d1; dk = dk + 1u) {
    let s = select(0.0, state_in[sbase + dk * p.DV], load);
    part = part + s * vec2<f32>(ksh[dk], qsh[dk]);
  }
  red[t] = vec3<f32>(part, 0.0);
  workgroupBarrier();
  let c = t % CG;
  let sum = (red[c].xy + red[c + CG].xy) + (red[c + 2u * CG].xy + red[c + 3u * CG].xy);
  let kv = sum.x * gt * ik;                                        // Kn . (S exp(g))
  let delta = (qkv[2u * KD + h * p.DV + dv] - kv) * bt;
  for (var dk = d0; dk < d1; dk = dk + 1u) {
    let i = sbase + dk * p.DV;
    state_out[i] = select(0.0, state_in[i], load) * gt + ksh[dk] * ik * delta;
  }
  if (lane == 0u) { core[h * p.DV + dv] = sum.y * gt * iq + delta * (n.z * ik * iq); }
}
