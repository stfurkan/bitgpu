// The GGUF v3 header reader: metadata and the tensor directory. Shared by bitgpu/gguf (which
// builds an engine manifest from it) and bitgpu/vision (which reads an mmproj file with it).

/** Smallest encoding of one array element, by GGUF value type (a string: its length; an array:
 *  its element type and length). */
const MIN_BYTES: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 8, 9: 12, 10: 8, 11: 8, 12: 8 }

/** Sentinel: the parse ran past the fetched prefix - fetch a bigger one and retry. */
export class OutOfData extends Error {}

export interface GTensor {
  dims: number[]
  type: number
  off: number
}
export interface Header {
  meta: Record<string, unknown>
  tensors: Record<string, GTensor>
  dataStart: number
}

/** A count or length whose smallest encoding needs more than this many bytes is not a real
 *  header: rejected before anything is allocated for it. */
const MAX_HEADER_BYTES = 2 ** 31
/** Largest general.alignment accepted (llama.cpp writes 32; no writer uses more than a few KiB). */
const MAX_ALIGNMENT = 1 << 20
/** Deepest array-of-arrays nesting read (real files use 1). */
const MAX_DEPTH = 4

/** general.alignment of a parsed header: 32 when absent, else a positive integer up to 1 MiB
 *  (anything else throws: a zero, negative, fractional or huge alignment would misplace every
 *  tensor). */
export function ggufAlignment(meta: Record<string, unknown>): number {
  const a = meta['general.alignment']
  if (a === undefined) return 32
  if (typeof a !== 'number' || !Number.isInteger(a) || a < 1 || a > MAX_ALIGNMENT)
    throw new Error(`bitgpu/gguf: general.alignment ${JSON.stringify(a)} is not a positive integer up to ${MAX_ALIGNMENT}`)
  return a
}

function u64ToNumber(v: bigint, what: string): number {
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`bitgpu/gguf: ${what} ${v} exceeds safe integer range`)
  return Number(v)
}

/** Parse a GGUF v3 header from a fetched prefix; throws OutOfData if the prefix is too short.
 *  Counts read from the file (keys, tensors, array elements, dimensions) are checked against the
 *  bytes their smallest encoding needs before anything is allocated: more than the prefix holds
 *  asks for more bytes (OutOfData), more than any header can hold (2 GiB) is an error. `meta` and
 *  `tensors` have no prototype, so a key such as "__proto__" is an ordinary key. */
export function parseHeader(buf: ArrayBuffer): Header {
  const dv = new DataView(buf)
  const u8 = new Uint8Array(buf)
  const td = new TextDecoder()
  let pos = 0
  const need = (n: number) => {
    if (pos + n > buf.byteLength) throw new OutOfData()
  }
  const u32 = () => {
    need(4)
    const v = dv.getUint32(pos, true)
    pos += 4
    return v
  }
  const u64 = (what: string) => {
    need(8)
    const v = dv.getBigUint64(pos, true)
    pos += 8
    return u64ToNumber(v, what)
  }
  /** `n` items of at least `min` bytes each must fit what is left */
  const room = (n: number, min: number, what: string) => {
    if (n * min > MAX_HEADER_BYTES) throw new Error(`bitgpu/gguf: ${what} ${n} cannot fit in a GGUF header (corrupt or hostile file)`)
    need(n * min)
  }
  const gstr = () => {
    const n = u64('string length')
    room(n, 1, 'string length')
    const s = td.decode(u8.subarray(pos, pos + n))
    pos += n
    return s
  }
  // an array of arrays recurses once per level (12 bytes a level), so a hostile prefix could
  // nest deep enough to overflow the stack: real files nest one level at most (arrays of
  // scalars or strings), 4 levels are allowed
  let depth = 0
  const value = (t: number): unknown => {
    switch (t) {
      case 0: need(1); return u8[pos++]
      case 1: need(1); return dv.getInt8(pos++)
      case 2: need(2); { const v = dv.getUint16(pos, true); pos += 2; return v }
      case 3: need(2); { const v = dv.getInt16(pos, true); pos += 2; return v }
      case 4: return u32()
      case 5: need(4); { const v = dv.getInt32(pos, true); pos += 4; return v }
      case 6: need(4); { const v = dv.getFloat32(pos, true); pos += 4; return v }
      case 7: need(1); return u8[pos++] !== 0
      case 8: return gstr()
      case 9: {
        const et = u32()
        const n = u64('array length')
        room(n, MIN_BYTES[et] ?? 1, 'array length')
        if (++depth > MAX_DEPTH) throw new Error(`bitgpu/gguf: arrays nested more than ${MAX_DEPTH} deep (corrupt or hostile file)`)
        const out = new Array(n)
        for (let i = 0; i < n; i++) out[i] = value(et)
        depth--
        return out
      }
      case 10: return u64('u64 value')
      case 11: need(8); { const v = dv.getBigInt64(pos, true); pos += 8; if (v > BigInt(Number.MAX_SAFE_INTEGER) || v < -BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`bitgpu/gguf: i64 value ${v} exceeds safe integer range`); return Number(v) }
      case 12: need(8); { const v = dv.getFloat64(pos, true); pos += 8; return v }
      default: throw new Error(`bitgpu/gguf: unknown GGUF value type ${t}`)
    }
  }

  need(4)
  if (td.decode(u8.subarray(0, 4)) !== 'GGUF') throw new Error('bitgpu/gguf: not a GGUF file (bad magic)')
  pos = 4
  const version = u32()
  if (version !== 3) throw new Error(`bitgpu/gguf: unsupported GGUF version ${version} (this parser implements v3)`)
  const nTensors = u64('tensor count')
  const nKv = u64('kv count')
  room(nKv, 13, 'kv count') // key length 8 + type 4 + a value of at least 1
  const meta: Record<string, unknown> = Object.create(null)
  for (let i = 0; i < nKv; i++) {
    const k = gstr()
    const t = u32()
    meta[k] = value(t)
  }
  room(nTensors, 24, 'tensor count') // name length 8 + dims count 4 + type 4 + offset 8
  const tensors: Record<string, GTensor> = Object.create(null)
  for (let i = 0; i < nTensors; i++) {
    const name = gstr()
    const nd = u32()
    room(nd, 8, 'tensor dimension count')
    const dims: number[] = []
    for (let d = 0; d < nd; d++) dims.push(u64('tensor dim'))
    const type = u32()
    const off = u64('tensor offset')
    tensors[name] = { dims, type, off }
  }
  const align = ggufAlignment(meta)
  const dataStart = Math.ceil(pos / align) * align
  return { meta, tensors, dataStart }
}
