// Decode-step attention, stage 3 of 4: the weighted sum of the cached values, split over chunks
// of P positions (q8 KV cache: values read as 4 x snorm8 times a block scale).
//
// A workgroup is one (query, chunk, kv head). Its threads lie along head_dim - a thread owns
// one vec4 column of the value rows, in LN position lanes (LN = 64 / (D / 4), at least 1) - so
// a value row is read once, by neighbouring threads, for all G = H / KV heads that share it.
// Each thread adds weight * value over its positions of the chunk and writes its partial sum;
// attn1_reduce adds the partials of a (query, head, column) in order and normalizes.
//
// The chunks are cut at fixed positions (chunk c = positions c * P ...), so a query's partial
// sums - and with them its result, bit for bit - depend only on its own position count, not on
// how many queries share the dispatch. Queries (S) as in attn1_scores.wgsl.
override G: u32 = 1u;         // query heads per kv head (H / KV), at most 8
override P: u32 = 128u;       // positions per chunk
override D4: u32 = 32u;       // head_dim / 4
override LN: u32 = 2u;        // position lanes: max(1, 64 / D4)
override WGS: u32 = D4 * LN;  // (derived: do not set)
struct Params { H: u32, KV: u32, D: u32, L: u32, S: u32, R0: u32, _2: u32, _3: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<f32>;           // [S, H, L + S - 1] softmax weights (attn1_soft)
@group(0) @binding(2) var<storage, read> vcQ: array<u32>;         // cache [cap*KV, D/4] packed snorm8
@group(0) @binding(3) var<storage, read> vcS: array<f32>;         // cache [cap*KV, D/32] block scales
@group(0) @binding(4) var<storage, read_write> part: array<vec4<f32>>; // [S, chunks * LN, H, D/4]

@compute @workgroup_size(WGS)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let S = max(p.S, 1u);
  let Lm = p.L + S - 1u;
  let chunks = (Lm + P - 1u) / P;
  if (wg >= S * chunks * p.KV) { return; }
  // the query innermost: the workgroups that read one chunk of value rows run next to each
  // other (see "Order" in attn1_scores.wgsl)
  let s = wg % S;
  let k = (wg / S) % p.KV;
  let ch = wg / (S * p.KV);
  let Ls = p.L + s;                       // positions this query sees
  if (ch * P >= Ls) { return; }           // a chunk past this query's positions: nothing to add, never read
  let c = lid.x % D4;
  let lane = lid.x / D4;
  let wb = (s * p.H + k * G) * Lm;
  var acc: array<vec4<f32>, 8>;
  let hi = min(Ls, (ch + 1u) * P);
  for (var j = ch * P + lane; j < hi; j = j + LN) {
    let row = j * p.KV + k;
    let v = unpack4x8snorm(vcQ[row * D4 + c]) * vcS[row * (p.D / 32u) + (c >> 3u)];
    for (var g = 0u; g < G; g = g + 1u) { acc[g] = acc[g] + w[wb + g * Lm + j] * v; }
  }
  let pb = ((s * chunks + ch) * LN + lane) * p.H + k * G;
  for (var g = 0u; g < G; g = g + 1u) { part[(pb + g) * D4 + c] = acc[g]; }
}
