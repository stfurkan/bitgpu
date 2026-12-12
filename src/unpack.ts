// Stream transforms that turn packed GGUF weight bytes into what the kernels bind. Pure
// functions over byte chunks (no GPU), so every packing is unit-tested without a device
// (scripts/verify-unpack.ts). Each returns a `push` that accepts the tensor's bytes in order,
// cut into chunks of any size: a block may straddle any number of chunks.
//
// What the kernels read, for every packed tensor:
//   codes   1 bit per weight (Q1_0); ternary: 2 bits per weight, first as codes (lowest bits
//           first, what the splitters below emit), then regrouped into +1 / -1 bit planes
//           (ternaryPlanes), which is what reaches the GPU
//   scales  one f16 per scale group, in tensor order
//
// These loops see every weight byte of the model, so they are the CPU cost of a load from disk
// or cache: whole blocks are handled without a per-byte branch.

export type Push = (bytes: Uint8Array) => void

/** Blocks of [f16 scale][`dataBytes` code bytes]: GGUF Q1_0 (16), Q2_0 (16) and PQ2_0 (32).
 *  The scale bytes go to `scalePush` unchanged, the code bytes to `codePush`. */
export function splitScaleFirst(dataBytes: number, codePush: Push, scalePush: Push): Push {
  const BS = dataBytes + 2
  let phase = 0 // byte position inside the current block
  return (b: Uint8Array): void => {
    const n = b.length
    const codes = new Uint8Array(n)
    const scales = new Uint8Array(((n / BS) | 0) * 2 + 4)
    let sn = 0
    let cn = 0
    let i = 0
    // finish the block a previous chunk left open, byte by byte
    for (; i < n && phase !== 0; i++) {
      if (phase < 2) scales[cn++] = b[i]
      else codes[sn++] = b[i]
      phase = phase === BS - 1 ? 0 : phase + 1
    }
    // whole blocks (3x faster than a byte-wise state machine: 0.23 s vs 0.72 s for the 1-bit
    // 1.7B on an M1)
    for (; i + BS <= n; i += BS) {
      scales[cn] = b[i]
      scales[cn + 1] = b[i + 1]
      cn += 2
      for (let k = 2; k < BS; k++) codes[sn++] = b[i + k]
    }
    // start the block this chunk leaves open: fewer than BS bytes, so the phase cannot wrap
    for (; i < n; i++) {
      if (phase < 2) scales[cn++] = b[i]
      else codes[sn++] = b[i]
      phase++
    }
    if (sn) codePush(codes.subarray(0, sn))
    if (cn) scalePush(scales.subarray(0, cn))
  }
}

// PTQ1_0 trit bytes. A byte packs 5 trits t0..t4 (t0 most significant) as
// ceil((t0*81 + t1*27 + t2*9 + t3*3 + t4) * 256 / 243), so trit n comes back out as
// ((byte * 3^n mod 256) * 3) >> 8 (ggml dequantize_row_ptq1_0). TRITS[byte] holds the five
// trits as 2-bit fields, trit n at bits 2n - which is already the kernels' ternary code.
const TRITS = /* @__PURE__ */ (() => {
  const t = new Uint16Array(256)
  const pow3 = [1, 3, 9, 27, 81]
  for (let b = 0; b < 256; b++) for (let n = 0; n < 5; n++) t[b] |= ((((b * pow3[n]) & 0xff) * 3) >> 8) << (2 * n)
  return t
})()

/** One PTQ1_0 block (28 bytes at `src[so]`: qs[24], qh[2], f16 scale) -> 32 code bytes for its
 *  128 weights at `out[oo]` (which must be zero). Weight order, from the reference decoder:
 *  qs[0..15] hold weights n*16 + m, qs[16..23] hold 80 + n*8 + m (trit n of byte m), and
 *  qh[0..1] hold 120 + n*2 + h (4 trits per byte). */
function ptq10Block(src: Uint8Array, so: number, out: Uint8Array, oo: number): void {
  for (let m = 0; m < 16; m++) {
    const v = TRITS[src[so + m]]
    const sh = (m & 3) * 2
    const o = oo + (m >> 2)
    out[o] |= (v & 3) << sh
    out[o + 4] |= ((v >> 2) & 3) << sh
    out[o + 8] |= ((v >> 4) & 3) << sh
    out[o + 12] |= ((v >> 6) & 3) << sh
    out[o + 16] |= ((v >> 8) & 3) << sh
  }
  for (let m = 0; m < 8; m++) {
    const v = TRITS[src[so + 16 + m]]
    const sh = (m & 3) * 2
    const o = oo + 20 + (m >> 2)
    out[o] |= (v & 3) << sh
    out[o + 2] |= ((v >> 2) & 3) << sh
    out[o + 4] |= ((v >> 4) & 3) << sh
    out[o + 6] |= ((v >> 6) & 3) << sh
    out[o + 8] |= ((v >> 8) & 3) << sh
  }
  for (let h = 0; h < 2; h++) {
    const v = TRITS[src[so + 24 + h]]
    // weight 120 + n*2 + h: byte 30 + (n >> 1), 2-bit slot (n & 1) * 2 + h
    out[oo + 30] |= ((v & 3) << (h * 2)) | (((v >> 2) & 3) << (4 + h * 2))
    out[oo + 31] |= (((v >> 4) & 3) << (h * 2)) | (((v >> 6) & 3) << (4 + h * 2))
  }
}

/** GGUF PTQ1_0 (ggml type 143: 28 bytes per 128 weights, dense trits, f16 scale last) expanded
 *  to the 2-bit codes and scales the ternary kernels read - the same buffers PQ2_0 loads into.
 *  It is a download format only: 17% fewer bytes on the wire, identical VRAM and kernels. */
export function splitPtq10(codePush: Push, scalePush: Push): Push {
  const BS = 28
  const stage = new Uint8Array(BS) // a block cut by a chunk boundary
  let have = 0
  return (b: Uint8Array): void => {
    const n = b.length
    const blocks = ((have + n) / BS) | 0
    const codes = new Uint8Array(blocks * 32)
    const scales = new Uint8Array(blocks * 2)
    let i = 0
    let k = 0
    if (have) {
      const take = Math.min(BS - have, n)
      stage.set(b.subarray(0, take), have)
      have += take
      i = take
      if (have < BS) return
      ptq10Block(stage, 0, codes, 0)
      scales[0] = stage[26]
      scales[1] = stage[27]
      k = 1
      have = 0
    }
    for (; i + BS <= n; i += BS, k++) {
      ptq10Block(b, i, codes, k * 32)
      scales[k * 2] = b[i + 26]
      scales[k * 2 + 1] = b[i + 27]
    }
    if (i < n) {
      stage.set(b.subarray(i))
      have = n - i
    }
    if (k) {
      codePush(codes)
      scalePush(scales)
    }
  }
}

/** BF16 values widened to f32 (little-endian): a bfloat16 is the high half of the f32 with the
 *  same value, so each 2 bytes become [0, 0, lo, hi]. Exact. */
export function widenBf16(push: Push): Push {
  let carry = -1 // the low byte of a value cut by a chunk boundary
  return (b: Uint8Array): void => {
    const n = b.length
    const out = new Uint8Array(Math.floor(((carry >= 0 ? 1 : 0) + n) / 2) * 4) // (not `>> 1`: 32-bit)
    let o = 0
    let i = 0
    if (carry >= 0 && n > 0) {
      out[2] = carry
      out[3] = b[0]
      o = 4
      i = 1
      carry = -1
    }
    for (; i + 2 <= n; i += 2, o += 4) {
      out[o + 2] = b[i]
      out[o + 3] = b[i + 1]
    }
    if (i < n) carry = b[i]
    if (o) push(out)
  }
}

// Two bytes of 2-bit ternary codes (eight weights, as a little-endian u16) -> one byte marking
// which of them are +1 (code 2), one marking which are -1 (code 0), and whether any holds the
// code 3, which no ternary file uses. Indexed by the u16: one lookup per plane byte.
const PLANES16 = /* @__PURE__ */ (() => {
  const pos = new Uint8Array(65536)
  const neg = new Uint8Array(65536)
  const bad = new Uint8Array(65536)
  for (let v = 0; v < 65536; v++)
    for (let j = 0; j < 8; j++) {
      const c = (v >> (2 * j)) & 3
      if (c === 2) pos[v] |= 1 << j
      else if (c === 0) neg[v] |= 1 << j
      else if (c === 3) bad[v] = 1
    }
  return { pos, neg, bad }
})()

/** 2-bit ternary codes (four per byte, lowest bits first, weight = code - 1) regrouped into the
 *  bit planes every ternary kernel binds. Per 128 weights (32 code bytes in, 32 bytes out):
 *  four little-endian u32 with bit j of word u set where weight 32u + j is +1, then four with
 *  the -1 weights. A float kernel reads a weight as (+1 bit) - (-1 bit); the integer decode
 *  kernels AND whole words against activation bit planes. Same size as the codes. */
export function ternaryPlanes(push: Push): Push {
  const stage = new Uint8Array(32) // a 128-weight block cut by a chunk boundary
  let have = 0
  let bad = 0
  const { pos: POS, neg: NEG, bad: BAD } = PLANES16
  const block = (src: Uint8Array, so: number, out: Uint8Array, oo: number): void => {
    for (let m = 0; m < 16; m++) {
      const v = src[so + 2 * m] | (src[so + 2 * m + 1] << 8)
      out[oo + m] = POS[v]
      out[oo + 16 + m] = NEG[v]
      bad |= BAD[v]
    }
  }
  return (b: Uint8Array): void => {
    const n = b.length
    const out = new Uint8Array((((have + n) / 32) | 0) * 32)
    let i = 0
    let o = 0
    if (have) {
      const take = Math.min(32 - have, n)
      stage.set(b.subarray(0, take), have)
      have += take
      i = take
      if (have < 32) return
      block(stage, 0, out, 0)
      o = 32
      have = 0
    }
    for (; i + 32 <= n; i += 32, o += 32) block(b, i, out, o)
    if (i < n) {
      stage.set(b.subarray(i))
      have = n - i
    }
    if (bad) throw new Error('bitgpu: a ternary tensor holds the 2-bit code 3 (a weight of +2 scales); this engine runs ternary weights only (-1, 0, +1)')
    if (o) push(out)
  }
}
