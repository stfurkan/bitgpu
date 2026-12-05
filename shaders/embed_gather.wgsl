// GPU embedding gather + 4-bit dequant: reads a token id from a GPU buffer and writes that token's
// embedding (H f32) directly into a GPU buffer, so the decode loop never round-trips the token id to
// the CPU. Faithful port of the CPU embedDequant (4-bit codes via the tgt4 LUT, per-128 zero-point,
// per-block scale). uint8 source arrays are read as u32 and byte-extracted (little-endian).
override WG: u32 = 256u;
struct Params { H: u32, srcIdx: u32, _0: u32, _1: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> tokenId: array<u32>;   // tokenId[p.srcIdx] = the token to embed
@group(0) @binding(2) var<storage, read> embWq: array<u32>;     // uint8 [vocab * H/8] packed
@group(0) @binding(3) var<storage, read> tgt4: array<u32>;      // uint8 [256*4] packed (1 src byte -> 4)
@group(0) @binding(4) var<storage, read> embScales: array<u32>;// [vocab * H/128] packed f16
@group(0) @binding(5) var<storage, read> embZp: array<u32>;    // uint8 [vocab * ceil(H/256)] packed
@group(0) @binding(6) var<storage, read_write> out: array<f32>;// [H]

// Scales are the model's own f16 values (GGUF Q1_0 stores them as f16), two per u32. This is the
// core-WGSL reader; with shader-f16 the engine rewrites the binding to a native f16 array.
fn scale_at(i: u32) -> f32 { let v = unpack2x16float(embScales[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let id = tokenId[p.srcIdx];
  // Per-row strides derived from H: rowBytes source bytes, scaleRow scales,
  // zpRow packed zero-point bytes (H=2048 -> 256/16/8, H=2560 -> 320/20/10).
  let rowBytes = p.H >> 3u;
  let scaleRow = p.H >> 7u;
  let zpRow = (scaleRow + 1u) >> 1u;
  for (var k = lid.x; k < p.H; k = k + WG) {
    let i = k >> 3u;
    let qd = (k >> 1u) & 3u;
    let c = k & 1u;
    let wqIdx = id * rowBytes + i;
    let e = (embWq[wqIdx >> 2u] >> (8u * (wqIdx & 3u))) & 0xffu;   // source byte 0..255
    let tIdx = 4u * e + qd;
    let t = (tgt4[tIdx >> 2u] >> (8u * (tIdx & 3u))) & 0xffu;       // expanded byte (2 codes)
    let code = (t >> (4u * c)) & 0xfu;
    let blk = k >> 7u;
    let zpIdx = id * zpRow + (blk >> 1u);
    let zpByte = (embZp[zpIdx >> 2u] >> (8u * (zpIdx & 3u))) & 0xffu;
    let zp = (zpByte >> (4u * (blk & 1u))) & 0xfu;
    out[k] = (f32(code) - f32(zp)) * scale_at(id * scaleRow + blk);
  }
}
