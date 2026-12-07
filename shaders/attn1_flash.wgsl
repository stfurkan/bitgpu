// Decode-step attention in one pass (subgroup form): scores, softmax and the weighted sum of
// the cached values, chunk by chunk, with the softmax kept as a running (max, sum) per head -
// so a short context is ONE dispatch and a long one two (attn1_flash_reduce joins the chunks).
// It replaces the four stages attn1_scores / _soft / _mix / _reduce where subgroups exist:
// their three extra dispatches per layer cost more on some GPUs (NVIDIA under Vulkan) than
// the split saved.
//
// A workgroup is one (query, kv head, chunk of P positions). Its threads form LN position
// lanes of D / 4 threads: a thread owns one vec4 column of the key AND value rows of every
// LN-th position of the chunk and keeps its part of the G = H / KV query heads in registers.
// So a cached row is read once, by neighbouring threads, for all the heads that share it, and
// the walk over the chunk is LN times shorter than one lane's would be (on a short context the
// time of a dispatch is the length of that walk). Three steps, with workgroup memory between:
//   1. scores: per position the threads' partial dot products meet in a subgroupAdd, and each
//      subgroup's first thread stores the sum (ws);
//   2. softmax of the chunk: all threads split the (position, head) entries between them, agree
//      on each head's largest score m, replace the scores by exp(score - m) and add them up (l);
//   3. values: every thread adds weight * value over its lane for its column (wacc), and lane
//      0 adds the lanes in order.
// (A running softmax inside one loop needs no workgroup memory, but every thread then computes
// every exponential: measured on an M1 it took twice the time of the four stages.)
// A lane is NSG subgroups of SG threads (NSG > 1: a head wider than one subgroup, the hybrids
// at head_dim 256 and subgroup size 32); their sums are added in step 2, subgroup 0 first.
// This assumes threads [i * SG, (i + 1) * SG) of the workgroup are one subgroup; the engine
// checks it at load (attn1_sg_probe).
//
// The chunks are cut at fixed positions (chunk c = positions c * P ...). A query that sees at
// most P positions writes its result straight to outp; a longer one writes each chunk's
// (acc, m, l) to part. Which of the two depends only on the query's own position count, and so
// does every value: a prefilled row is computed exactly as the decode step computes it.
//
// Queries: S in one dispatch (S > 1: the rows of a prefill segment), query s being row R0 + s
// of q and seeing the first L + s cached positions.
//
// ROLL = 1 (overflow: 'sinks' on the dense models): the cache holds UNROPED keys and row j is
// rotated at read by its cache position, k * cos + rot * sin with rot = (-second half, first
// half). cosT / sinT are the RoPE tables [positions, D/2]; with ROLL = 0 they are not read.
//
// Requires SG = the adapter's uniform subgroup size, G a power of two <= 8, a workgroup of
// at most 256 threads and 16 KiB of workgroup memory (4 * NSG * P * G + 16 * WGS * G + 4 * WGS).
enable subgroups;
override SG: u32 = 32u;
override NSG: u32 = 1u;       // subgroups per workgroup: D / 4 / SG
override G: u32 = 1u;         // query heads per kv head (H / KV), at most 8
override P: u32 = 128u;       // positions per chunk
override LN: u32 = 1u;        // position lanes
override ROLL: u32 = 0u;
alias kv_t = f32; // K/V cache storage type; the _kv16 variant (scripts/gen-shaders.ts) stores f16
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;    // [rows, H, D/4]
@group(0) @binding(2) var<storage, read> kc: array<vec4<kv_t>>;  // cache [cap*KV, D/4]
@group(0) @binding(3) var<storage, read> vc: array<vec4<kv_t>>;  // cache [cap*KV, D/4]
@group(0) @binding(4) var<storage, read> cosT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(5) var<storage, read> sinT: array<vec4<f32>>; // [positions, D/8] (ROLL)
@group(0) @binding(6) var<storage, read_write> part: array<vec4<f32>>; // [S, chunks, H, D/4 + 1]: acc, then (m, l, 0, 0)
@group(0) @binding(7) var<storage, read_write> outp: array<vec4<f32>>; // [rows, H, D/4]

override WSN: u32 = NSG * P * G;   // (derived: do not set)
override WGS: u32 = SG * NSG * LN; // (derived: do not set)
override WAN: u32 = WGS * G;      // (derived: do not set)
var<workgroup> ws: array<f32, WSN>;    // [NSG, P * G]: each subgroup's sums, then (subgroup 0) the weights
var<workgroup> red: array<f32, WGS>;   // a thread's largest score, then its sum of weights
var<workgroup> wacc: array<vec4<f32>, WAN>; // [thread, G]: a lane's weighted values

fn key_at(row: u32, j: u32, c: u32, D4: u32) -> vec4<f32> {
  if (ROLL == 0u) { return vec4<f32>(kc[row * D4 + c]); }
  let H4 = D4 / 2u;
  let i = c % H4;
  let a = vec4<f32>(kc[row * D4 + i]);
  let b = vec4<f32>(kc[row * D4 + i + H4]);
  let cs = cosT[j * H4 + i];
  let sn = sinT[j * H4 + i];
  if (c < H4) { return a * cs + (-b) * sn; }
  return b * cs + a * sn;
}
fn val_at(row: u32, c: u32, D4: u32) -> vec4<f32> { return vec4<f32>(vc[row * D4 + c]); }

@compute @workgroup_size(WGS)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;
  let chunks = (Lm + P - 1u) / P;
  let live = wg < S * chunks * p.KV;      // a padded grid can overshoot: no positions, no writes
  let k = wg % p.KV;
  let ch = (wg / p.KV) % chunks;
  let s = min(wg / (p.KV * chunks), S - 1u);
  let Ls = p.L + s;                       // positions this query sees
  let lo = ch * P;
  let hi = select(lo, max(lo, min(Ls, lo + P)), live);   // the same for every thread of the workgroup; lo: nothing to do
  let D4 = p.D / 4u;
  let c = lid.x % D4;
  let lane = lid.x / D4;
  let sub = c / SG;                       // this thread's subgroup within its lane
  let qb = ((p.R0 + s) * p.H + k * G) * D4 + c;
  var qv: array<vec4<f32>, 8>;
  for (var g = 0u; g < G; g = g + 1u) { qv[g] = q[qb + g * D4]; }
  // 1. scores (every lane walks the same number of steps, so the subgroup sums stay in step)
  let steps = (hi - lo + LN - 1u) / LN;
  for (var it = 0u; it < steps; it = it + 1u) {
    let jj = it * LN + lane;              // position within the chunk
    let ok = lo + jj < hi;
    let j = min(lo + jj, hi - 1u);
    let kk = key_at(j * p.KV + k, j, c, D4);
    for (var g = 0u; g < G; g = g + 1u) {
      let sum = subgroupAdd(dot(qv[g], kk));
      if (ok && lid.x % SG == 0u) { ws[sub * P * G + jj * G + g] = sum; }
    }
  }
  workgroupBarrier();
  // 2. softmax: thread t takes entries t, t + WGS, ... (entry = position * G + head, so all of
  // a thread's entries belong to head t % G)
  let n = (hi - lo) * G;
  var mx = -3.0e38;
  for (var i = lid.x; i < n; i = i + WGS) {
    var sc = ws[i];
    for (var u = 1u; u < NSG; u = u + 1u) { sc = sc + ws[u * P * G + i]; }
    sc = sc * p.scale;
    ws[i] = sc;
    mx = max(mx, sc);
  }
  red[lid.x] = mx;
  workgroupBarrier();
  var m: array<f32, 8>;
  for (var g = 0u; g < G; g = g + 1u) {
    var t = -3.0e38;
    for (var i = g; i < WGS; i = i + G) { t = max(t, red[i]); }
    m[g] = t;
  }
  workgroupBarrier();                     // everyone has the maxima before `red` is reused
  var ls = 0.0;
  for (var i = lid.x; i < n; i = i + WGS) {
    let e = exp(ws[i] - m[lid.x % G]);
    ws[i] = e;
    ls = ls + e;
  }
  red[lid.x] = ls;
  workgroupBarrier();
  // 3. values
  var l: array<f32, 8>;
  var acc: array<vec4<f32>, 8>;
  for (var g = 0u; g < G; g = g + 1u) {
    var t = 0.0;
    for (var i = g; i < WGS; i = i + G) { t = t + red[i]; }
    l[g] = t;
    acc[g] = vec4<f32>(0.0);
  }
  for (var j = lo + lane; j < hi; j = j + LN) {
    let v = val_at(j * p.KV + k, c, D4);
    for (var g = 0u; g < G; g = g + 1u) { acc[g] = acc[g] + ws[(j - lo) * G + g] * v; }
  }
  if (LN > 1u) {
    for (var g = 0u; g < G; g = g + 1u) { wacc[lid.x * G + g] = acc[g]; }
    workgroupBarrier();
    if (lane > 0u) { return; }
    for (var g = 0u; g < G; g = g + 1u) {
      var t = wacc[c * G + g];
      for (var i = 1u; i < LN; i = i + 1u) { t = t + wacc[(i * D4 + c) * G + g]; }
      acc[g] = t;
    }
  }
  if (hi <= lo) { return; }
  for (var g = 0u; g < G; g = g + 1u) {
    let h = k * G + g;
    if (Ls <= P) { outp[((p.R0 + s) * p.H + h) * D4 + c] = acc[g] / l[g]; }
    else {
      let pb = ((s * chunks + ch) * p.H + h) * (D4 + 1u);
      part[pb + c] = acc[g];
      if (c == 0u) { part[pb + D4] = vec4<f32>(m[g], l[g], 0.0, 0.0); }
    }
  }
}
