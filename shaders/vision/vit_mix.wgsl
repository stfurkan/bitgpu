// Vision encoder, attention stage 4a: partial weighted sums of the values. From the
// unnormalized weights s [H, T, N16] (vit_sexp) and the transposed values vt [H, D/4, T].
//
// A thread is (sixteen query rows, one head, four of the head's D values, one chunk of KM
// keys): per key it reads one value word and the sixteen rows' weights (four consecutive
// words) and makes sixteen multiply-adds; both streams are contiguous over the keys. Its
// sixteen partial sums go to pp [H, NG, D/4, NC2, 16]; vit_mixr adds the chunks.
// The keys are cut into NC2 chunks only when a block of rows is small: at the 2,116-token
// ceiling a block is 48 rows, and one thread per (rows, head, values) walking all 8,000 keys
// would be 768 threads (measured 2.5 times slower than four chunks). A large block is one chunk.
// NC2 is the same for every block of a picture, so the sums do not depend on how the caller
// cut the rows into blocks.
struct P { T: u32, H: u32, D: u32, N16: u32, KM: u32, NC2: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pp: array<vec4<f32>>;

fn spread(v: vec4<f32>, w: vec4<f32>) -> mat4x4<f32> { return mat4x4<f32>(v * w.x, v * w.y, v * w.z, v * w.w); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let t = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  let D4 = p.D / 4u;
  let NG = p.N16 / 16u;
  if (t >= p.NC2 * D4 * NG * p.H) { return; }
  let c = t % p.NC2;
  let dv = (t / p.NC2) % D4;
  let g = (t / (p.NC2 * D4)) % NG;
  let h = t / (p.NC2 * D4 * NG);
  let S4 = p.N16 / 4u;
  let sb = h * p.T * S4 + g * 4u;
  let vb = (h * D4 + dv) * p.T;
  let Z = vec4<f32>(0.0);
  var a0 = mat4x4<f32>(Z, Z, Z, Z);
  var a1 = mat4x4<f32>(Z, Z, Z, Z);
  var a2 = mat4x4<f32>(Z, Z, Z, Z);
  var a3 = mat4x4<f32>(Z, Z, Z, Z);
  let j1 = min(p.T, (c + 1u) * p.KM);
  for (var j = c * p.KM; j < j1; j = j + 1u) {
    let v = vt[vb + j];
    let w = sb + j * S4;
    a0 = a0 + spread(v, s[w]);
    a1 = a1 + spread(v, s[w + 1u]);
    a2 = a2 + spread(v, s[w + 2u]);
    a3 = a3 + spread(v, s[w + 3u]);
  }
  let o = ((((h * NG + g) * D4 + dv) * p.NC2) + c) * 16u;
  for (var i = 0u; i < 4u; i = i + 1u) {
    pp[o + i] = a0[i];
    pp[o + 4u + i] = a1[i];
    pp[o + 8u + i] = a2[i];
    pp[o + 12u + i] = a3[i];
  }
}
