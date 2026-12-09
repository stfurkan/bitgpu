// The GGUF v3 header reader: metadata and the tensor directory. Shared by bitgpu/gguf (which
// builds an engine manifest from it) and bitgpu/vision (which reads an mmproj file with it).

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

function u64ToNumber(v: bigint, what: string): number {
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`bitgpu/gguf: ${what} ${v} exceeds safe integer range`)
  return Number(v)
}

/** Parse a GGUF v3 header from a fetched prefix; throws OutOfData if the prefix is too short. */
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
  const gstr = () => {
    const n = u64('string length')
    need(n)
    const s = td.decode(u8.subarray(pos, pos + n))
    pos += n
    return s
  }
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
        const out = new Array(n)
        for (let i = 0; i < n; i++) out[i] = value(et)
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
  const meta: Record<string, unknown> = {}
  for (let i = 0; i < nKv; i++) {
    const k = gstr()
    const t = u32()
    meta[k] = value(t)
  }
  const tensors: Record<string, GTensor> = {}
  for (let i = 0; i < nTensors; i++) {
    const name = gstr()
    const nd = u32()
    const dims: number[] = []
    for (let d = 0; d < nd; d++) dims.push(u64('tensor dim'))
    const type = u32()
    const off = u64('tensor offset')
    tensors[name] = { dims, type, off }
  }
  const align = Number(meta['general.alignment'] ?? 32)
  const dataStart = Math.ceil(pos / align) * align
  return { meta, tensors, dataStart }
}
