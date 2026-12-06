// Tiled register-blocked ternary GEMM with the residual add (o_proj, out_proj, down_proj), for
// prefill. The ternary counterpart of matmul_resid_tiled; see matmul_t2_split_tiled.wgsl.
// Ternary weights (the Ternary-Bonsai-2 family): `codes` holds two bit planes per 128 weights
// of a row, 8 words: words 0..3 have bit j of word u set where weight 32u + j is +1, words
// 4..7 the same for -1 (built at load, see ternaryPlanes in src/unpack.ts). A weight is
// ((+1 bit) - (-1 bit)) * scale, with one f16 scale per GROUP weights: 128 for PQ2_0 and
// PTQ1_0, 64 for Q2_0.
override GROUP: u32 = 128u;
const BM: u32 = 64u;
const BN: u32 = 32u;
const BKV: u32 = 4u;          // BK / 4  (BK = 16)
struct Params { M: u32, N: u32, K: u32, nb: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;  // [M, K/4]
@group(0) @binding(2) var<storage, read> codes: array<u32>;    // [N, K/16]
@group(0) @binding(3) var<storage, read> scales: array<u32>;   // [N, nb] packed f16
@group(0) @binding(4) var<storage, read> resid: array<f32>;    // [M, N]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;  // [M, N]

// Scales are the model's own f16 values (GGUF stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

var<workgroup> xs: array<vec4<f32>, 256>;   // BM*BKV
var<workgroup> ws: array<vec4<f32>, 128>;   // BN*BKV

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let tileM = wg.y * BM;
  let tileN = wg.x * BN;
  let tr = (tid / 8u) * 4u;
  let tc = (tid % 8u) * 4u;
  let Kv = p.K / 4u;
  // acc[tm][tn]: output (row tr + tm, column tc + tn) of this thread's 4 x 4 block
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  var a2 = vec4<f32>(0.0);
  var a3 = vec4<f32>(0.0);

  let Ksteps = Kv / BKV;
  for (var ks = 0u; ks < Ksteps; ks = ks + 1u) {
    let k0v = ks * BKV;
    for (var e = tid; e < BM * BKV; e = e + 128u) {           // stage activation tile (vec4)
      let m = e / BKV; let kv = e % BKV; let gm = tileM + m;
      xs[e] = select(vec4<f32>(0.0), x[gm * Kv + (k0v + kv)], gm < p.M);
    }
    for (var e = tid; e < BN * BKV; e = e + 128u) {           // stage decoded+scaled weight tile (vec4)
      let n = e / BKV; let kv = e % BKV; let gn = tileN + n; let k = (k0v + kv) * 4u;
      var wv = vec4<f32>(0.0);
      if (gn < p.N) {
        let i = gn * (p.K / 16u) + (k >> 7u) * 8u + ((k >> 5u) & 3u);
        let ps = codes[i] >> (k & 31u);
        let ng = codes[i + 4u] >> (k & 31u);
        wv = vec4<f32>(vec4<i32>(vec4<u32>(ps, ps >> 1u, ps >> 2u, ps >> 3u) & vec4<u32>(1u)) - vec4<i32>(vec4<u32>(ng, ng >> 1u, ng >> 2u, ng >> 3u) & vec4<u32>(1u))) * scale_at(gn * p.nb + (k / GROUP));
      }
      ws[e] = wv;
    }
    workgroupBarrier();
    for (var kv = 0u; kv < BKV; kv = kv + 1u) {
      // x * W with W's columns the four weight vectors: component tn is dot(x, w[tn])
      let wm = mat4x4<f32>(ws[tc * BKV + kv], ws[(tc + 1u) * BKV + kv], ws[(tc + 2u) * BKV + kv], ws[(tc + 3u) * BKV + kv]);
      a0 = a0 + xs[tr * BKV + kv] * wm;
      a1 = a1 + xs[(tr + 1u) * BKV + kv] * wm;
      a2 = a2 + xs[(tr + 2u) * BKV + kv] * wm;
      a3 = a3 + xs[(tr + 3u) * BKV + kv] * wm;
    }
    workgroupBarrier();
  }

  let acc = array<vec4<f32>, 4>(a0, a1, a2, a3);
  for (var tm = 0u; tm < 4u; tm = tm + 1u) {
    let gm = tileM + tr + tm;
    if (gm < p.M) {
      for (var tn = 0u; tn < 4u; tn = tn + 1u) {
        let gn = tileN + tc + tn;
        if (gn < p.N) { let idx = gm * p.N + gn; y[idx] = acc[tm][tn] + resid[idx]; }
      }
    }
  }
}
