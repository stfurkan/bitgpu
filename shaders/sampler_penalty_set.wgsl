// repetition_penalty + presence_penalty in place on the logits, for the tokens in a bit set
// (bit id of seen = the token is in the conversation). The arithmetic of sampler_penalty.wgsl
// (logit < 0 ? * penalty : / penalty, then - presence); what differs is where the set lives:
// there the CPU uploads a deduped id list every step, here the set stays on the GPU and
// sampler_draw adds each chosen token to it, so steps can be chained without a round trip.
// A thread per vocabulary entry.
struct Params { N: u32, _0: u32, penalty: f32, presence: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> seen: array<u32>;          // [N / 32] bit set
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;  // [N], modified in place

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (i >= p.N) { return; }
  if (((seen[i >> 5u] >> (i & 31u)) & 1u) == 0u) { return; }
  let v = logits[i];
  let rp = select(v / p.penalty, v * p.penalty, v < 0.0);   // repetition_penalty (multiplicative)
  logits[i] = rp - p.presence;                              // presence_penalty (subtractive; 0 = no-op)
}
