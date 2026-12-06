// GPU argmax over the logits, stage 2 of 2: one workgroup finds the first chunk holding the
// largest chunk maximum (argmax_chunks.wgsl), then the first logit of that chunk equal to it.
// Writes the token id into a GPU buffer, so the token never leaves the GPU (the deferred-sync
// decode loop), and the winning logit beside it: the decode loop reads it back with the token
// as its sanity check on the step. Tie-break = LOWEST index, and token 0 when no logit is
// finite: the answers of round 0 of argmax_masked.wgsl (one workgroup scanning the vocabulary),
// which this pair is tested against.
override WG: u32 = 256u;
const SENTINEL: f32 = -3.4e38;
struct Params { N: u32, chunks: u32, C: u32, outIdx: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> chunkMax: array<f32>;
@group(0) @binding(3) var<storage, read_write> outTok: array<u32>;   // outTok[p.outIdx] = argmax
@group(0) @binding(4) var<storage, read_write> outMax: array<f32>;   // outMax[p.outIdx] = its logit

var<workgroup> sval: array<f32, 256>;
var<workgroup> sidx: array<u32, 256>;
var<workgroup> pick: atomic<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  if (tid == 0u) { atomicStore(&pick, 0xffffffffu); }
  var bv = SENTINEL;
  var bi = 0u;
  for (var i = tid; i < p.chunks; i = i + WG) {
    let v = chunkMax[i];
    if (v > bv) { bv = v; bi = i; }      // strict > keeps the lowest chunk within this thread's stride
  }
  sval[tid] = bv; sidx[tid] = bi;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      let ov = sval[tid + s]; let oi = sidx[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) { sval[tid] = ov; sidx[tid] = oi; }
    }
    workgroupBarrier();
  }
  let m = sval[0];
  let lo = sidx[0] * p.C;
  for (var i = lo + tid; i < min(p.N, lo + p.C); i = i + WG) {
    if (logits[i] == m) { atomicMin(&pick, i); }
  }
  workgroupBarrier();
  if (tid == 0u) {
    let w = atomicLoad(&pick);
    outTok[p.outIdx] = select(w, 0u, w == 0xffffffffu);
    outMax[p.outIdx] = m;
  }
}
