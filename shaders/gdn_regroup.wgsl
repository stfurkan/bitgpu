// Reorder the gated-DeltaNet value heads of an activation [rows, hd * nk * rep] from tiled to
// grouped order: grouped[h + hd*(r + rep*k)] = tiled[h + hd*(k + nk*r)].
//
// The converter stores the value heads tiled ([rep, key heads]) everywhere, but it cannot
// reorder the columns of a Hadamard-folded ssm_out (a permutation does not commute with the
// transform), so files with value heads != key heads set prism.hadamard.gdn_v_grouped and the
// runtime regroups that one input before rotating it.
struct Params { n: u32, hd: u32, nk: u32, rep: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;         // [rows, hd*nk*rep] tiled
@group(0) @binding(2) var<storage, read_write> y: array<f32>;   // [rows, hd*nk*rep] grouped

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (i >= p.n) { return; }
  let width = p.hd * p.nk * p.rep;
  let col = i % width;
  let h = col % p.hd;
  let g = col / p.hd;                     // grouped head index = r + rep*k
  let r = g % p.rep;
  let k = g / p.rep;
  y[i] = x[i - col + h + p.hd * (k + p.nk * r)];
}
