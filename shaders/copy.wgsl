// Copy src[0..n) into dst[dstOff..dstOff+n). Used to append K/V into the persistent cache.
alias kv_t = f32; // destination type; the _kv16 variant (scripts/gen-shaders.ts) appends into an f16 cache
struct Params { n: u32, dstOff: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<kv_t>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (i >= p.n) { return; }
  dst[p.dstOff + i] = kv_t(src[i]);
}
