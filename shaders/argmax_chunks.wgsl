// GPU argmax over the logits, stage 1 of 2: the maximum of every chunk of C logits, one thread
// per chunk (short loops across the whole GPU instead of one workgroup scanning the vocabulary;
// a GPU thread is slow in series). argmax_pick.wgsl finishes. Chunks with no finite logit hold
// the sentinel.
const WG: u32 = 64u;
const SENTINEL: f32 = -3.4e38;
struct Params { N: u32, C: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> chunkMax: array<f32>;   // [ceil(N / C)]

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x * WG + lid.x;
  let lo = t * p.C;
  if (lo >= p.N) { return; }
  var m = SENTINEL;
  for (var i = lo; i < min(p.N, lo + p.C); i = i + 1u) {
    let v = logits[i];
    if (v > m) { m = v; }
  }
  chunkMax[t] = m;
}
