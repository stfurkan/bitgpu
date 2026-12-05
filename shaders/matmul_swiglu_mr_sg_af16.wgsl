// f16-activation variant of matmul_swiglu_mr_sg (fused gate/up GEMV + SwiGLU, M=1). Reads the
// f16 activation x, dots in f16, accumulates each of gate/up in f32, applies SwiGLU in f32, and
// writes the intermediate as f16 (the input side of the f16 down_proj). Weights unchanged.
enable subgroups;
enable f16;
override SG: u32 = 32u;
override ROWS: u32 = 4u;
struct Params { K: u32, nb: u32, F: u32, gridX: u32, _p0: u32, _p1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;   // [K/4] f16 activations
@group(0) @binding(2) var<storage, read> signbits: array<u32>;  // [2F, K/32]
@group(0) @binding(3) var<storage, read> scales: array<u32>;    // [2F, nb] packed f16
@group(0) @binding(4) var<storage, read_write> y: array<f16>;   // [F] f16 intermediate

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(SG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let nBase = (wg.y * p.gridX + wg.x) * ROWS;
  let Kvec = p.K / 4u;
  let wStride = p.K / 32u;

  var g: array<f32, 8>;                            // ROWS <= 8
  var u: array<f32, 8>;
  for (var r = 0u; r < ROWS; r = r + 1u) { g[r] = 0.0; u[r] = 0.0; }
  for (var gi = lane; gi < Kvec; gi = gi + SG) {
    let k = gi * 4u;
    let xv = x[gi];
    let widx = k >> 5u;
    let sh = k & 31u;
    let sc = k / 128u;
    for (var r = 0u; r < ROWS; r = r + 1u) {
      let n = nBase + r;
      if (n < p.F) {
        let gw = (signbits[n * wStride + widx] >> sh) & 0xfu;
        let gv = vec4<f16>(select(-1.0h, 1.0h, (gw & 1u) != 0u), select(-1.0h, 1.0h, (gw & 2u) != 0u),
                           select(-1.0h, 1.0h, (gw & 4u) != 0u), select(-1.0h, 1.0h, (gw & 8u) != 0u));
        g[r] = g[r] + f32(dot(xv, gv)) * scale_at(n * p.nb + sc);
        let uw = (signbits[(p.F + n) * wStride + widx] >> sh) & 0xfu;
        let uv = vec4<f16>(select(-1.0h, 1.0h, (uw & 1u) != 0u), select(-1.0h, 1.0h, (uw & 2u) != 0u),
                           select(-1.0h, 1.0h, (uw & 4u) != 0u), select(-1.0h, 1.0h, (uw & 8u) != 0u));
        u[r] = u[r] + f32(dot(xv, uv)) * scale_at((p.F + n) * p.nb + sc);
      }
    }
  }
  for (var r = 0u; r < ROWS; r = r + 1u) {
    let n = nBase + r;
    let gt = subgroupAdd(g[r]);
    let ut = subgroupAdd(u[r]);
    if (lane == 0u && n < p.F) { y[n] = f16((gt / (1.0 + exp(-gt))) * ut); }
  }
}
