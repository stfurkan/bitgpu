// Unit tests for src/unpack.ts: the stream transforms that turn packed GGUF weight bytes into
// the code and scale buffers the kernels bind (no browser, no GPU).
//
// Each transform is checked against an independent reference on random data, with the input
// re-cut into chunks of awkward sizes: a wrong carry at any chunk boundary shifts every later
// weight of the model, which loads fine and generates garbage.
//
//   1. [f16 scale][codes] blocks: Q1_0 / Q2_0 (16 code bytes) and PQ2_0 (32)
//   2. PTQ1_0: blocks are ENCODED here by a port of ggml's quantize_row_ptq1_0_ref trit packing
//      (PrismML llama.cpp, ggml-quants.c), so the decoder is tested against the reference
//      encoder's format, not against itself
//   3. BF16 -> f32 widening
//
// Run: npx tsx scripts/verify-unpack.ts
import { splitPtq10, splitScaleFirst, ternaryPlanes, widenBf16, type Push } from '../src/unpack'

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
let seed = 12345
const rnd = (): number => {
  seed = (seed + 0x6d2b79f5) >>> 0
  let t = seed
  t = Math.imul(t ^ (t >>> 15), t | 1)
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const randBytes = (n: number): Uint8Array => Uint8Array.from({ length: n }, () => (rnd() * 256) | 0)
const eq = (a: Uint8Array, b: Uint8Array): boolean => a.length === b.length && a.every((v, i) => v === b[i])
const cat = (parts: Uint8Array[]): Uint8Array => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
  let o = 0
  for (const p of parts) {
    out.set(p, o)
    o += p.length
  }
  return out
}
/** The chunkings every transform must survive: one piece, single bytes, sizes around the block
 *  size, and random cuts. */
const cuts = (len: number, bs: number): Array<[string, number[]]> => {
  const fixed = (sz: number): number[] => Array.from({ length: Math.ceil(len / sz) }, () => sz)
  const random: number[] = []
  for (let left = len; left > 0; ) {
    const c = Math.min(left, 1 + ((rnd() * 3 * bs) | 0))
    random.push(c)
    left -= c
  }
  return [['whole', [len]], ['1-byte', fixed(1)], [`${bs - 1}`, fixed(bs - 1)], [`${bs}`, fixed(bs)], [`${bs + 1}`, fixed(bs + 1)], ['7', fixed(7)], ['random', random]]
}
/** Run a two-output transform over `input` cut as `sizes`; returns [codes, scales]. */
const run2 = (make: (c: Push, s: Push) => Push, input: Uint8Array, sizes: number[]): [Uint8Array, Uint8Array] => {
  const c: Uint8Array[] = []
  const s: Uint8Array[] = []
  const push = make((b) => c.push(b.slice()), (b) => s.push(b.slice()))
  let off = 0
  for (const sz of sizes) {
    push(input.subarray(off, Math.min(off + sz, input.length)))
    off += sz
  }
  return [cat(c), cat(s)]
}

console.log('[f16 scale][codes] blocks (Q1_0 / Q2_0 / PQ2_0)...')
for (const [name, data] of [['Q1_0 / Q2_0', 16], ['PQ2_0', 32]] as const) {
  const BS = data + 2
  const blocks = 301
  const input = randBytes(blocks * BS)
  const wantCodes = new Uint8Array(blocks * data)
  const wantScales = new Uint8Array(blocks * 2)
  for (let b = 0; b < blocks; b++) {
    wantScales.set(input.subarray(b * BS, b * BS + 2), b * 2)
    wantCodes.set(input.subarray(b * BS + 2, (b + 1) * BS), b * data)
  }
  const bad = cuts(input.length, BS).filter(([, sizes]) => {
    const [c, s] = run2((cp, sp) => splitScaleFirst(data, cp, sp), input, sizes)
    return !eq(c, wantCodes) || !eq(s, wantScales)
  })
  check(`${name}: ${blocks} blocks split identically under every chunking`, bad.length === 0, bad.map(([n]) => n).join(', '))
}

console.log('PTQ1_0 (dense trits, encoded by the reference packing)...')
{
  // ggml quantize_row_ptq1_0_ref, the packing only: trits t in {0,1,2} for 128 weights + f16 scale
  const encode = (trit: Uint8Array, scaleLo: number, scaleHi: number): Uint8Array => {
    const blk = new Uint8Array(28)
    let x = 0 // read position in trit[]
    let j = 0
    for (const c of [32, 16, 8]) {
      for (; j + c <= 24; j += c) {
        for (let m = 0; m < c; m++) {
          let q = 0
          for (let n = 0; n < 5; n++) q = q * 3 + trit[x + m + n * c]
          blk[j + m] = Math.floor((q * 256 + 242) / 243) // ceiling division by 3^5
        }
        x += 5 * c
      }
    }
    for (let h = 0; h < 2; h++) {
      let q = 0
      for (let m = 0; m < 4; m++) q = q * 3 + trit[x + h + m * 2]
      q *= 3 // shift the first value to the most significant trit
      blk[24 + h] = Math.floor((q * 256 + 242) / 243)
    }
    blk[26] = scaleLo
    blk[27] = scaleHi
    return blk
  }
  const blocks = 257
  const trits = Uint8Array.from({ length: blocks * 128 }, () => (rnd() * 3) | 0)
  const scales = randBytes(blocks * 2)
  const input = cat(Array.from({ length: blocks }, (_, b) => encode(trits.subarray(b * 128, (b + 1) * 128), scales[b * 2], scales[b * 2 + 1])))
  // expected: the ternary kernels' 2-bit codes (code = trit), weight j in bits (j & 3) * 2 of byte j >> 2
  const wantCodes = new Uint8Array(blocks * 32)
  for (let j = 0; j < trits.length; j++) wantCodes[j >> 2] |= trits[j] << ((j & 3) * 2)
  check('encoded size is 28 bytes per 128 weights (1.75 bits per weight)', input.length === blocks * 28)
  const bad = cuts(input.length, 28).filter(([, sizes]) => {
    const [c, s] = run2(splitPtq10, input, sizes)
    return !eq(c, wantCodes) || !eq(s, scales)
  })
  check(`${blocks} blocks decode to the 2-bit codes and scales under every chunking`, bad.length === 0, bad.map(([n]) => n).join(', '))
  // every weight position of a block is reachable and distinct: one +1 among zeros, at each of the 128 slots
  let slots = 0
  for (let w = 0; w < 128; w++) {
    const t = new Uint8Array(128).fill(1)
    t[w] = 2
    const [c] = run2(splitPtq10, encode(t, 0, 0x3c), [28])
    const want = new Uint8Array(32).fill(0x55)
    want[w >> 2] = (want[w >> 2] & ~(3 << ((w & 3) * 2))) | (2 << ((w & 3) * 2))
    if (eq(c, want)) slots++
  }
  check('each of the 128 weight slots decodes to its own position', slots === 128, `${slots}/128`)
  // all-(-1) and all-(+1) blocks: the extreme byte values 0 and 243 (0xf3)
  const [lo] = run2(splitPtq10, encode(new Uint8Array(128), 0, 0), [28])
  const [hi] = run2(splitPtq10, encode(new Uint8Array(128).fill(2), 0, 0), [28])
  check('all -1 and all +1 blocks', lo.every((v) => v === 0) && hi.every((v) => v === 0xaa))
}

console.log('BF16 -> f32...')
{
  const n = 1000
  const input = randBytes(n * 2)
  const want = new Uint8Array(n * 4)
  for (let i = 0; i < n; i++) {
    want[i * 4 + 2] = input[i * 2]
    want[i * 4 + 3] = input[i * 2 + 1]
  }
  const bad = cuts(input.length, 2).filter(([, sizes]) => {
    const out: Uint8Array[] = []
    const push = widenBf16((b) => out.push(b.slice()))
    let off = 0
    for (const sz of sizes) {
      push(input.subarray(off, Math.min(off + sz, input.length)))
      off += sz
    }
    return !eq(cat(out), want)
  })
  check(`${n} values widened identically under every chunking`, bad.length === 0, bad.map(([nm]) => nm).join(', '))
  // numerically: a bf16 is the f32 with the same top 16 bits
  const vals = [1, -1, 0.5, 3.140625, -1024, 1e-3, 65280]
  const src = new Uint8Array(vals.length * 2)
  const dv = new DataView(new ArrayBuffer(4))
  vals.forEach((v, i) => {
    dv.setFloat32(0, v)
    src[i * 2] = dv.getUint8(1) // low byte of the high half (little-endian bf16)
    src[i * 2 + 1] = dv.getUint8(0)
  })
  const out: Uint8Array[] = []
  widenBf16((b) => out.push(b.slice()))(src)
  const got = new Float32Array(cat(out).buffer)
  const exp = vals.map((v) => { dv.setFloat32(0, v); dv.setUint16(2, 0); return dv.getFloat32(0) })
  check('values equal the f32 with the low 16 bits cleared', exp.every((v, i) => Object.is(v, got[i])), `${[...got].join(', ')}`)
}

console.log('ternary codes -> +1 / -1 bit planes...')
{
  const blocks = 211
  const w = Int8Array.from({ length: blocks * 128 }, () => ((rnd() * 3) | 0) - 1) // weights -1, 0, +1
  const codes = new Uint8Array(blocks * 32)
  for (let j = 0; j < w.length; j++) codes[j >> 2] |= (w[j] + 1) << ((j & 3) * 2)
  // expected: per 128 weights 8 little-endian u32: bit j of word u for weight 32u + j, +1 words then -1 words
  const want = new Uint8Array(blocks * 32)
  for (let j = 0; j < w.length; j++) {
    if (w[j] === 0) continue
    const bit = (j >> 7) * 256 + (w[j] < 0 ? 128 : 0) + (j & 127)
    want[bit >> 3] |= 1 << (bit & 7)
  }
  const bad = cuts(codes.length, 32).filter(([, sizes]) => {
    const out: Uint8Array[] = []
    const push = ternaryPlanes((b) => out.push(b.slice()))
    let off = 0
    for (const sz of sizes) {
      push(codes.subarray(off, Math.min(off + sz, codes.length)))
      off += sz
    }
    return !eq(cat(out), want)
  })
  check(`${blocks} blocks regroup identically under every chunking`, bad.length === 0, bad.map(([n]) => n).join(', '))
  let threw = false
  try { ternaryPlanes(() => {})(new Uint8Array(32).fill(0x55).fill(0xd5, 7, 8)) } catch { threw = true }
  check('the 2-bit code 3 is refused', threw)
}

console.log(failures === 0 ? 'ALL UNPACK CHECKS PASSED' : `${failures} UNPACK CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
