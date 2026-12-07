// Decode-step attention, stage 4 of 4: a thread per (query, head, vec4 column) adds that
// column's partial sums (attn1_mix: one per chunk and lane, in order) and divides by the sum of
// the softmax weights (attn1_soft). Query s has ceil((L + s) / P) chunks; the later ones were
// not written and are not read.
override P: u32 = 128u;       // positions per chunk (attn1_mix)
override LN: u32 = 2u;        // position lanes (attn1_mix)
struct Params { H: u32, KV: u32, D: u32, L: u32, S: u32, R0: u32, _2: u32, _3: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> part: array<vec4<f32>>;  // [S, chunks * LN, H, D/4]
@group(0) @binding(2) var<storage, read> lsum: array<f32>;        // [S, H]
@group(0) @binding(3) var<storage, read_write> outp: array<vec4<f32>>; // [rows, H, D/4]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let S = max(p.S, 1u);
  let D4 = p.D / 4u;
  let HD = p.H * D4;
  if (t >= S * HD) { return; }
  let s = t / HD;
  let hc = t % HD;                        // head * D4 + column
  let chunks = (p.L + S - 1u + P - 1u) / P;
  let n = ((p.L + s + P - 1u) / P) * LN;  // this query's partial sums
  let pb = s * chunks * LN;
  var a = vec4<f32>(0.0);
  for (var i = 0u; i < n; i = i + 1u) { a = a + part[(pb + i) * HD + hc]; }
  outp[(p.R0 + s) * HD + hc] = a / lsum[s * p.H + hc / D4];
}
