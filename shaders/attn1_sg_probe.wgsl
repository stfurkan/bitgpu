// Load-time probe for attn1_scores_sg with more than one subgroup per workgroup: are threads
// [i * SG, (i + 1) * SG) of a workgroup one subgroup? out[lid] = 1 where the thread's subgroup
// is exactly that range.
enable subgroups;
override SG: u32 = 32u;
override NSG: u32 = 2u;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(SG * NSG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lo = subgroupMin(lid.x);
  let hi = subgroupMax(lid.x);
  let n = subgroupAdd(1u);
  let base = (lid.x / SG) * SG;
  out[lid.x] = select(0u, 1u, lo == base && hi == base + SG - 1u && n == SG);
}
