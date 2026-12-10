// Vision encoder, attention stage 2 of 2: the attention of a block of N query rows (patches
// T0 .. T0 + N) over all T keys, every head, in one pass with no score scratch:
// o = softmax(q k^T * scale) v.
// Inputs as vit_split leaves them: q, k [H, T, D] after the 2D RoPE, vt [H, D/4, T] (the values
// transposed, four per word); output o [T, C], C = H * D.
//
// A workgroup is (64 query rows, one head). It walks the keys in tiles of 16 and keeps, per
// row, a running maximum m and a running sum l of the weights (online softmax), so each row's
// output needs one pass over K and V and nothing goes back to memory between the steps:
//   1. the tile's 16 keys go to workgroup memory (kv); 128 threads compute the 64 x 16 scaled
//      scores, a thread 4 rows x 2 keys (rows ty + 16 a, keys tx and tx + 8), each a dot
//      product of D values with q read from the storage buffer -> ps;
//   2. the tile's 16 values replace the keys in kv while 64 threads, one per row, take the
//      tile's maximum, rescale factor f = exp(m_old - m_new), weights exp(score - m_new) (in
//      place in ps) and the new sum l = l f + (sum of the tile's weights) -> rf holds f;
//   3. a thread owns 4 rows x 2 vec4 of the head's D values (rows oy + 16 a, columns ox and
//      ox + D/8): it adds weight x value over the tile's 16 keys into a sum of its own, then
//      sets o = o f + (the tile's sum).
// At the end each o is divided by its row's l. Keys past T (the last tile) get a score of
// -3e38 and so a weight of 0; rows past N repeat the block's last row and are not written.
//
// Every row is computed on its own, over the same tiles in the same order, so the result does
// not depend on how the caller cuts the rows into blocks (the time budget does: the bits must
// not follow the timing). It is not the order of the five-kernel form this replaced (scores to
// a scratch buffer, softmax over the whole row, then the weighted sum), so the bits differ.
// The per-tile sum in step 3 is for accuracy: adding each key's weighted value straight onto
// o (8,160 additions in a row at the token ceiling) left the 2B tower 5.8e-5 from the float64
// numpy reference at 2,040 image tokens; with the tile sums it is 2.3e-5 to 2.6e-5 at 300, 576
// and 2,040 tokens (the five-kernel form: 2.2e-5 to 2.9e-5), for about 3 to 8 % more time.
// Measured on an M1 (Chrome 159, the 2B tower's 24 layers, 2 D multiply-adds per row and key):
// 10.7 s of a 17.5 s encode at 2,040 image tokens (T = 8,160), 300 G multiply-adds a second
// (timed with the GPU drained after each stage).
//
// D4 = D / 4 is even (D a multiple of 8, as the vision file reader requires) and NT = the
// larger of 128 and 8 * D4 threads: 128 for the 64-wide heads of the 2B / 4B towers, 144 for the
// 72-wide heads of the 9B / 27B ones (the score step uses the first 128). Workgroup memory:
// 256 * (D4 + 1) + 5,376 bytes (9,728 at D = 64, 10,240 at D = 72).
override D4: u32 = 16u;          // a head's D values / 4
override NT: u32 = 128u;         // threads per workgroup: max(128, 8 * D4)
override KP: u32 = D4 + 1u;      // (derived: do not set) row stride of kv in vec4, one of padding
override KVN: u32 = 16u * KP;    // (derived: do not set)
override OX: u32 = D4 / 2u;      // (derived: do not set) threads along D in step 3
struct P { T: u32, H: u32, D: u32, T0: u32, N: u32, C: u32, scale: f32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;          // [H, T, D/4]
@group(0) @binding(3) var<storage, read> vt: array<vec4<f32>>;         // [H, D/4, T]
@group(0) @binding(4) var<storage, read_write> o: array<vec4<f32>>;    // [T, C/4]

var<workgroup> kv: array<vec4<f32>, KVN>; // [16 keys][KP]: the tile's keys, then its values
var<workgroup> ps: array<f32, 1280>;      // [64 rows][20]: the tile's scores, then its weights
var<workgroup> rf: array<f32, 64>;        // per row: the tile's rescale factor; at the end 1 / l

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) nwg: vec3<u32>) {
  let wg = wid.y * nwg.x + wid.x;
  let NG = (p.N + 63u) / 64u;
  let h = wg / NG;
  if (h >= p.H) { return; }
  let r0 = p.T0 + (wg % NG) * 64u;
  let last = p.T0 + p.N - 1u;
  let kb = h * p.T * D4;   // head h in q and k
  let vb = h * D4 * p.T;   // head h in vt
  let NKV = 16u * D4;      // vec4 in a tile of keys or values
  // step 1: rows ty + 16 a, keys tx, tx + 8 (threads 0 .. 127)
  let tx = lid % 8u;
  let ty = lid / 8u;
  let q0 = kb + min(r0 + ty, last) * D4;
  let q1 = kb + min(r0 + ty + 16u, last) * D4;
  let q2 = kb + min(r0 + ty + 32u, last) * D4;
  let q3 = kb + min(r0 + ty + 48u, last) * D4;
  // step 3: rows oy + 16 a, vec4 columns ox, ox + OX (threads 0 .. 8 * D4 - 1)
  let ox = lid % OX;
  let oy = lid / OX;
  // the tile copies: thread lid moves entries lid and lid + NT (NT >= NKV / 2)
  let ia = lid;
  let ib = lid + NT;
  var o00 = vec4<f32>(0.0); var o01 = vec4<f32>(0.0);
  var o10 = vec4<f32>(0.0); var o11 = vec4<f32>(0.0);
  var o20 = vec4<f32>(0.0); var o21 = vec4<f32>(0.0);
  var o30 = vec4<f32>(0.0); var o31 = vec4<f32>(0.0);
  var m = -3.0e38; // (threads 0 .. 63: row lid's running maximum and sum)
  var l = 0.0;
  for (var j0 = 0u; j0 < p.T; j0 = j0 + 16u) {
    // 1. keys [j0, j0 + 16) -> kv[key][vec4]; scores -> ps
    if (ia < NKV) { kv[(ia / D4) * KP + ia % D4] = k[kb + min(j0 + ia / D4, p.T - 1u) * D4 + ia % D4]; }
    if (ib < NKV) { kv[(ib / D4) * KP + ib % D4] = k[kb + min(j0 + ib / D4, p.T - 1u) * D4 + ib % D4]; }
    workgroupBarrier();
    if (lid < 128u) {
      var s00 = 0.0; var s01 = 0.0;
      var s10 = 0.0; var s11 = 0.0;
      var s20 = 0.0; var s21 = 0.0;
      var s30 = 0.0; var s31 = 0.0;
      for (var d = 0u; d < D4; d = d + 1u) {
        let x0 = q[q0 + d];
        let x1 = q[q1 + d];
        let x2 = q[q2 + d];
        let x3 = q[q3 + d];
        let y0 = kv[tx * KP + d];
        let y1 = kv[(tx + 8u) * KP + d];
        s00 = s00 + dot(x0, y0); s01 = s01 + dot(x0, y1);
        s10 = s10 + dot(x1, y0); s11 = s11 + dot(x1, y1);
        s20 = s20 + dot(x2, y0); s21 = s21 + dot(x2, y1);
        s30 = s30 + dot(x3, y0); s31 = s31 + dot(x3, y1);
      }
      let in0 = j0 + tx < p.T;
      let in1 = j0 + tx + 8u < p.T;
      ps[ty * 20u + tx] = select(-3.0e38, s00 * p.scale, in0);
      ps[ty * 20u + tx + 8u] = select(-3.0e38, s01 * p.scale, in1);
      ps[(ty + 16u) * 20u + tx] = select(-3.0e38, s10 * p.scale, in0);
      ps[(ty + 16u) * 20u + tx + 8u] = select(-3.0e38, s11 * p.scale, in1);
      ps[(ty + 32u) * 20u + tx] = select(-3.0e38, s20 * p.scale, in0);
      ps[(ty + 32u) * 20u + tx + 8u] = select(-3.0e38, s21 * p.scale, in1);
      ps[(ty + 48u) * 20u + tx] = select(-3.0e38, s30 * p.scale, in0);
      ps[(ty + 48u) * 20u + tx + 8u] = select(-3.0e38, s31 * p.scale, in1);
    }
    workgroupBarrier();
    // 2. values [j0, j0 + 16) -> kv[key][vec4] (from the transposed layout); the row softmax
    if (ia < NKV) { kv[(ia % 16u) * KP + ia / 16u] = vt[vb + (ia / 16u) * p.T + min(j0 + ia % 16u, p.T - 1u)]; }
    if (ib < NKV) { kv[(ib % 16u) * KP + ib / 16u] = vt[vb + (ib / 16u) * p.T + min(j0 + ib % 16u, p.T - 1u)]; }
    if (lid < 64u) {
      let pb = lid * 20u;
      var mt = vec4<f32>(ps[pb], ps[pb + 1u], ps[pb + 2u], ps[pb + 3u]);
      mt = max(mt, vec4<f32>(ps[pb + 4u], ps[pb + 5u], ps[pb + 6u], ps[pb + 7u]));
      mt = max(mt, vec4<f32>(ps[pb + 8u], ps[pb + 9u], ps[pb + 10u], ps[pb + 11u]));
      mt = max(mt, vec4<f32>(ps[pb + 12u], ps[pb + 13u], ps[pb + 14u], ps[pb + 15u]));
      let mn = max(m, max(max(mt.x, mt.y), max(mt.z, mt.w)));
      let f = exp(m - mn);
      m = mn;
      // (written out, not a loop: WebKit runs every loop iteration at a cost and unrolls none)
      let e0 = exp(vec4<f32>(ps[pb], ps[pb + 1u], ps[pb + 2u], ps[pb + 3u]) - mn);
      let e1 = exp(vec4<f32>(ps[pb + 4u], ps[pb + 5u], ps[pb + 6u], ps[pb + 7u]) - mn);
      let e2 = exp(vec4<f32>(ps[pb + 8u], ps[pb + 9u], ps[pb + 10u], ps[pb + 11u]) - mn);
      let e3 = exp(vec4<f32>(ps[pb + 12u], ps[pb + 13u], ps[pb + 14u], ps[pb + 15u]) - mn);
      ps[pb] = e0.x; ps[pb + 1u] = e0.y; ps[pb + 2u] = e0.z; ps[pb + 3u] = e0.w;
      ps[pb + 4u] = e1.x; ps[pb + 5u] = e1.y; ps[pb + 6u] = e1.z; ps[pb + 7u] = e1.w;
      ps[pb + 8u] = e2.x; ps[pb + 9u] = e2.y; ps[pb + 10u] = e2.z; ps[pb + 11u] = e2.w;
      ps[pb + 12u] = e3.x; ps[pb + 13u] = e3.y; ps[pb + 14u] = e3.z; ps[pb + 15u] = e3.w;
      let ls = ((e0 + e1) + e2) + e3;
      l = l * f + (ls.x + ls.y + ls.z + ls.w);
      rf[lid] = f;
    }
    workgroupBarrier();
    // 3. the weighted values
    if (lid < 8u * D4) {
      var t00 = vec4<f32>(0.0); var t01 = vec4<f32>(0.0);
      var t10 = vec4<f32>(0.0); var t11 = vec4<f32>(0.0);
      var t20 = vec4<f32>(0.0); var t21 = vec4<f32>(0.0);
      var t30 = vec4<f32>(0.0); var t31 = vec4<f32>(0.0);
      for (var j4 = 0u; j4 < 4u; j4 = j4 + 1u) {
        let pw = j4 * 4u;
        let w0 = vec4<f32>(ps[oy * 20u + pw], ps[oy * 20u + pw + 1u], ps[oy * 20u + pw + 2u], ps[oy * 20u + pw + 3u]);
        let w1 = vec4<f32>(ps[(oy + 16u) * 20u + pw], ps[(oy + 16u) * 20u + pw + 1u], ps[(oy + 16u) * 20u + pw + 2u], ps[(oy + 16u) * 20u + pw + 3u]);
        let w2 = vec4<f32>(ps[(oy + 32u) * 20u + pw], ps[(oy + 32u) * 20u + pw + 1u], ps[(oy + 32u) * 20u + pw + 2u], ps[(oy + 32u) * 20u + pw + 3u]);
        let w3 = vec4<f32>(ps[(oy + 48u) * 20u + pw], ps[(oy + 48u) * 20u + pw + 1u], ps[(oy + 48u) * 20u + pw + 2u], ps[(oy + 48u) * 20u + pw + 3u]);
        let va0 = kv[pw * KP + ox];
        let vb0 = kv[pw * KP + ox + OX];
        t00 = t00 + w0.x * va0; t01 = t01 + w0.x * vb0;
        t10 = t10 + w1.x * va0; t11 = t11 + w1.x * vb0;
        t20 = t20 + w2.x * va0; t21 = t21 + w2.x * vb0;
        t30 = t30 + w3.x * va0; t31 = t31 + w3.x * vb0;
        let va1 = kv[(pw + 1u) * KP + ox];
        let vb1 = kv[(pw + 1u) * KP + ox + OX];
        t00 = t00 + w0.y * va1; t01 = t01 + w0.y * vb1;
        t10 = t10 + w1.y * va1; t11 = t11 + w1.y * vb1;
        t20 = t20 + w2.y * va1; t21 = t21 + w2.y * vb1;
        t30 = t30 + w3.y * va1; t31 = t31 + w3.y * vb1;
        let va2 = kv[(pw + 2u) * KP + ox];
        let vb2 = kv[(pw + 2u) * KP + ox + OX];
        t00 = t00 + w0.z * va2; t01 = t01 + w0.z * vb2;
        t10 = t10 + w1.z * va2; t11 = t11 + w1.z * vb2;
        t20 = t20 + w2.z * va2; t21 = t21 + w2.z * vb2;
        t30 = t30 + w3.z * va2; t31 = t31 + w3.z * vb2;
        let va3 = kv[(pw + 3u) * KP + ox];
        let vb3 = kv[(pw + 3u) * KP + ox + OX];
        t00 = t00 + w0.w * va3; t01 = t01 + w0.w * vb3;
        t10 = t10 + w1.w * va3; t11 = t11 + w1.w * vb3;
        t20 = t20 + w2.w * va3; t21 = t21 + w2.w * vb3;
        t30 = t30 + w3.w * va3; t31 = t31 + w3.w * vb3;
      }
      { let f = rf[oy]; o00 = o00 * f + t00; o01 = o01 * f + t01; }
      { let f = rf[oy + 16u]; o10 = o10 * f + t10; o11 = o11 * f + t11; }
      { let f = rf[oy + 32u]; o20 = o20 * f + t20; o21 = o21 * f + t21; }
      { let f = rf[oy + 48u]; o30 = o30 * f + t30; o31 = o31 * f + t31; }
    }
    workgroupBarrier();
  }
  if (lid < 64u) { rf[lid] = 1.0 / l; }
  workgroupBarrier();
  if (lid < 8u * D4) {
    let C4 = p.C / 4u;
    let c = h * D4 + ox;
    { let r = r0 + oy; if (r <= last) { let il = rf[oy]; o[r * C4 + c] = o00 * il; o[r * C4 + c + OX] = o01 * il; } }
    { let r = r0 + oy + 16u; if (r <= last) { let il = rf[oy + 16u]; o[r * C4 + c] = o10 * il; o[r * C4 + c + OX] = o11 * il; } }
    { let r = r0 + oy + 32u; if (r <= last) { let il = rf[oy + 32u]; o[r * C4 + c] = o20 * il; o[r * C4 + c + OX] = o21 * il; } }
    { let r = r0 + oy + 48u; if (r <= last) { let il = rf[oy + 48u]; o[r * C4 + c] = o30 * il; o[r * C4 + c + OX] = o31 * il; } }
  }
}
