// Decode-step attention, second pass of attn1_flash (only when some query sees more than P
// positions): a thread per (query, head, vec4 column) joins that column's chunks. Chunk c left
// its weighted values acc_c, its largest score m_c and its weight sum l_c relative to m_c; with
// M the largest m_c, the result is sum(acc_c * exp(m_c - M)) / sum(l_c * exp(m_c - M)), chunks
// in order. A query with at most P positions was written by attn1_flash and is left alone.
override P: u32 = 128u;       // positions per chunk (attn1_flash)
struct Params { H: u32, KV: u32, D: u32, L: u32, scale: f32, S: u32, R0: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> part: array<vec4<f32>>;  // [S, chunks, H, D/4 + 1]
@group(0) @binding(2) var<storage, read_write> outp: array<vec4<f32>>; // [rows, H, D/4]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let S = max(p.S, 1u);
  let D4 = p.D / 4u;
  let HD = p.H * D4;
  if (t >= S * HD) { return; }
  let s = t / HD;
  let hc = t % HD;
  let h = hc / D4;
  let c = hc % D4;
  let Ls = p.L + s;
  if (Ls <= P) { return; }
  let chunks = (p.L + S - 1u + P - 1u) / P;
  let n = (Ls + P - 1u) / P;              // this query's chunks
  let W = D4 + 1u;
  let pb = (s * chunks * p.H + h) * W;
  let step = p.H * W;
  var M = -3.0e38;
  for (var i = 0u; i < n; i = i + 1u) { M = max(M, part[pb + i * step + D4].x); }
  var a = vec4<f32>(0.0);
  var l = 0.0;
  for (var i = 0u; i < n; i = i + 1u) {
    let st = part[pb + i * step + D4];
    let e = exp(st.x - M);
    a = a + part[pb + i * step + c] * e;
    l = l + st.y * e;
  }
  outp[(p.R0 + s) * HD + hc] = a / l;
}
