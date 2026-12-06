// bitgpu/gguf - point the engine at any 1-bit Q1_0 GGUF URL with NO offline step.
//
// `fromGguf(url)` fetches ONLY the GGUF header (HTTP ranges, a few MB - never the weights),
// parses it, and returns `{ manifest, aux, dataUrl }` ready to spread into createEngine:
//
//   import { createEngine } from 'bitgpu'
//   import { fromGguf } from 'bitgpu/gguf'
//   const engine = await createEngine({ ...(await fromGguf(GGUF_URL)), kvCache: 'q8' })
//
// This module is the one definition of how a GGUF maps to a manifest: the header walk, the
// tensor mapping and the validations. The offline converter (scripts/convert-gguf.ts,
// `npm run convert:gguf`) calls it and writes the result, and scripts/verify-gguf.ts requires it
// to reproduce the committed models/ manifests byte for byte. The aux LUTs are derived, not
// stored (generated from their defining property), so a GGUF model needs zero side files.
//
// Compatibility envelope: architecture `qwen3` (dense) or `qwen35`
// (the Bonsai-27B hybrid: 3:1 gated-DeltaNet linear + gated full attention), every projection +
// embedding + lm_head in Q1_0 (ggml tensor type 41), F32 norms/conv/decay params, plain or YaRN
// rope - the PrismML Bonsai 1-bit releases. Anything else fails loudly here, not as garbage output.
import type { HadamardArch, Manifest, ManifestRef, ManifestSampling, ManifestTensor } from './types'

export interface GgufModel {
  manifest: Manifest
  aux: Uint8Array
  /** The GGUF URL itself - the weights stream from it byte-for-byte unchanged. */
  dataUrl: string
}

export interface FromGgufOptions {
  /** Fetch `len` bytes at `off`. Override for caching or non-HTTP sources. Default: `fetch`
   *  with a `Range` header (and a stream-and-cancel fallback for servers that ignore ranges). */
  fetchRange?: (url: string, off: number, len: number) => Promise<ArrayBuffer>
  /** Parse abort cap: headers larger than this fail loudly. Default 64 MiB. */
  maxHeaderBytes?: number
}

const F32 = 0
const BF16 = 30
const Q1_0 = 41 // ggml tensor types
const BLK = 18 // Q1_0: 2-byte f16 scale + 16 sign bytes per 128 weights
/** The ternary packings by ggml tensor type: scale-group size in weights and bytes per group.
 *  42 is upstream llama.cpp's Q2_0; 142 and 143 are PrismML's (not in upstream ggml). */
const TERNARY: Record<number, { container: string; group: number; bytes: number }> = {
  42: { container: 'q2_0', group: 64, bytes: 18 }, //    [f16 scale][16 code bytes]
  142: { container: 'pq2_0', group: 128, bytes: 34 }, // [f16 scale][32 code bytes]
  143: { container: 'ptq1_0', group: 128, bytes: 28 }, // [24 + 2 trit bytes][f16 scale]
}
const LUT_BYTES = 512 + 1024 // tgt2 + tgt4 at the head of every aux file
const FIRST_FETCH = 1 << 20 // 1 MiB - covers small headers in one round trip

const LINEAR: Record<string, string> = {
  attn_q: 'attn.q_proj',
  attn_k: 'attn.k_proj',
  attn_v: 'attn.v_proj',
  attn_output: 'attn.o_proj',
  ffn_gate: 'mlp.gate_proj',
  ffn_up: 'mlp.up_proj',
  ffn_down: 'mlp.down_proj',
}
const NORM: Record<string, string> = {
  attn_norm: 'input_layernorm',
  ffn_norm: 'post_attention_layernorm',
  attn_q_norm: 'attn.q_norm',
  attn_k_norm: 'attn.k_norm',
}

/** Sentinel: the parse ran past the fetched prefix - fetch a bigger one and retry. */
class OutOfData extends Error {}

interface GTensor {
  dims: number[]
  type: number
  off: number
}
interface Header {
  meta: Record<string, unknown>
  tensors: Record<string, GTensor>
  dataStart: number
}

function u64ToNumber(v: bigint, what: string): number {
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`bitgpu/gguf: ${what} ${v} exceeds safe integer range`)
  return Number(v)
}

/** Parse a GGUF v3 header from a fetched prefix; throws OutOfData if the prefix is too short. */
function parseHeader(buf: ArrayBuffer): Header {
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

/** Default ranged fetch. Servers that ignore `Range` (HTTP 200) are handled by reading the
 *  stream only up to the needed length and cancelling - the weights are never downloaded. */
async function fetchRangeHttp(url: string, off: number, len: number): Promise<ArrayBuffer> {
  const res = await fetch(url, { headers: { Range: `bytes=${off}-${off + len - 1}` } })
  if (!res.ok) throw new Error(`bitgpu/gguf: fetch ${url} failed: HTTP ${res.status}`)
  if (res.status === 206) return res.arrayBuffer()
  // Range ignored: take the first off+len bytes off the stream, then cancel the rest.
  if (!res.body) throw new Error(`bitgpu/gguf: ${url} has no readable body`)
  const reader = res.body.getReader()
  const out = new Uint8Array(len)
  let seen = 0 // bytes of the FILE consumed so far
  let filled = 0 // bytes of `out` filled so far
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    const start = Math.max(off - seen, 0)
    if (value.byteLength > start) {
      const take = Math.min(value.byteLength - start, len - filled)
      out.set(value.subarray(start, start + take), filled)
      filled += take
    }
    seen += value.byteLength
    if (filled >= len) {
      reader.cancel().catch(() => {})
      break
    }
  }
  return out.buffer.slice(0, filled) as ArrayBuffer
}

/** The two expansion tables the kernels use, generated from their defining property:
 *  LSB-first sign bits -> per-weight codes around the recipe midpoints (2-bit: {1,3},
 *  4-bit: {7,9}). */
export function ggufLuts(): Uint8Array {
  const aux = new Uint8Array(512 + 1024) // tgt2 [256,2] then tgt4 [256,4]
  for (let b = 0; b < 256; b++) {
    for (let j = 0; j < 8; j++) {
      const bit = (b >> j) & 1
      aux[b * 2 + (j >> 2)] |= (bit ? 3 : 1) << (2 * (j % 4))
      aux[512 + b * 4 + (j >> 1)] |= (bit ? 9 : 7) << (4 * (j % 2))
    }
  }
  return aux
}

function basename(url: string): string {
  const path = url.split(/[?#]/)[0]
  return decodeURIComponent(path.slice(path.lastIndexOf('/') + 1)) || 'model.gguf'
}

/** The publisher's recommended sampling (`general.sampling.*`), or undefined when the header
 *  has none. GGUF stores f32; values are rounded to 6 significant digits (0.95, not 0.94999999). */
function ggufSampling(meta: Header['meta']): ManifestSampling | undefined {
  const out: ManifestSampling = {}
  const num = (k: string): number | undefined => {
    const v = meta[`general.sampling.${k}`]
    return typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(6)) : undefined
  }
  const set = (field: keyof ManifestSampling, v: number | undefined): void => {
    if (v !== undefined) out[field] = v
  }
  set('temperature', num('temp'))
  set('topK', num('top_k'))
  set('topP', num('top_p'))
  set('minP', num('min_p'))
  set('repetitionPenalty', num('penalty_repeat'))
  return Object.keys(out).length ? out : undefined
}

/** Build the manifest and its aux bytes from a parsed header. */
function buildManifest(h: Header, dataFile: string): { manifest: Manifest; aux: Uint8Array } {
  const archName = h.meta['general.architecture'] as string
  const built = archName === 'qwen35' ? buildQwen35Manifest(h, dataFile) : { manifest: buildQwen3Manifest(h, dataFile), aux: ggufLuts() }
  const sampling = ggufSampling(h.meta)
  if (sampling) {
    // keep the small header fields first in manifest.json (tensors is the long tail)
    const { version, data_file, aux_file, ...rest } = built.manifest
    built.manifest = { version, data_file, aux_file, sampling, ...rest }
  }
  return built
}

/** The dense `qwen3` backbone (Bonsai 1.7B / 4B / 8B): every projection Q1_0. */
function buildQwen3Manifest(h: Header, dataFile: string): Manifest {
  const { meta, tensors: gg, dataStart } = h
  const archName = meta['general.architecture'] as string
  if (archName !== 'qwen3')
    throw new Error(`bitgpu/gguf: unsupported architecture '${archName}' (bitgpu implements qwen3 and the qwen35 hybrid)`)
  const P = (k: string): unknown => {
    const v = meta[`${archName}.${k}`]
    if (v === undefined) throw new Error(`bitgpu/gguf: header is missing ${archName}.${k}`)
    return v
  }

  const headDim = Number(P('attention.key_length'))
  if (headDim !== Number(P('attention.value_length')))
    throw new Error('bitgpu/gguf: key_length != value_length (kernels assume one head_dim)')
  const layers = Number(P('block_count'))
  const embd = gg['token_embd.weight']
  if (!embd) throw new Error('bitgpu/gguf: header has no token_embd.weight tensor')
  const vocab = embd.dims[1]
  const tied = !('output.weight' in gg)
  const scalingType = meta[`${archName}.rope.scaling.type`]
  const rope: NonNullable<Manifest['arch']['rope']> = { rope_theta: Number(P('rope.freq_base')) }
  if (scalingType === 'yarn') {
    rope.rope_type = 'yarn'
    rope.factor = Number(P('rope.scaling.factor'))
    rope.original_max_position_embeddings = Number(P('rope.scaling.original_context_length'))
  } else if (scalingType !== undefined && scalingType !== 'none') {
    throw new Error(`bitgpu/gguf: unsupported rope scaling '${scalingType}'`)
  }

  /** The interleaved Q1_0 byte range of a tensor inside the GGUF (used unchanged). */
  const region = (gname: string, N: number, K: number): ManifestRef => {
    const t = gg[gname]
    if (!t) throw new Error(`bitgpu/gguf: header has no ${gname} tensor`)
    if (t.type !== Q1_0) throw new Error(`bitgpu/gguf: ${gname}: expected ggml type 41 (Q1_0), got ${t.type}`)
    if (K % 128 !== 0) throw new Error(`bitgpu/gguf: ${gname}: K=${K} not a multiple of the 128-wide blocks`)
    const [gk, gn] = t.dims.length === 2 ? [t.dims[0], t.dims[1]] : [t.dims[0], 1]
    if (gk !== K || gn !== N) throw new Error(`bitgpu/gguf: ${gname}: dims [${t.dims}] do not match expected [${K}, ${N}]`)
    return { dtype: 'UINT8', shape: [N, (K / 128) * BLK], src: 'data', off: dataStart + t.off, len: N * (K / 128) * BLK }
  }
  const normRef = (gname: string, n: number): ManifestRef => {
    const t = gg[gname]
    if (!t) throw new Error(`bitgpu/gguf: header has no ${gname} tensor`)
    if (t.type !== F32) throw new Error(`bitgpu/gguf: ${gname}: expected F32 norm, got ggml type ${t.type}`)
    if (t.dims.length !== 1 || t.dims[0] !== n) throw new Error(`bitgpu/gguf: ${gname}: dims [${t.dims}] != [${n}]`)
    return { dtype: 'FLOAT', shape: [n], src: 'data', off: dataStart + t.off, len: n * 4 }
  }

  const hidden = Number(P('embedding_length'))
  const inter = Number(P('feed_forward_length'))
  const heads = Number(P('attention.head_count'))
  const kvHeads = Number(P('attention.head_count_kv'))
  const SHAPES: Record<string, [number, number]> = {
    attn_q: [heads * headDim, hidden],
    attn_k: [kvHeads * headDim, hidden],
    attn_v: [kvHeads * headDim, hidden],
    attn_output: [hidden, heads * headDim],
    ffn_gate: [inter, hidden],
    ffn_up: [inter, hidden],
    ffn_down: [hidden, inter],
  }
  const tensors: Record<string, ManifestTensor> = {}
  for (let li = 0; li < layers; li++) {
    for (const [gk, lk] of Object.entries(LINEAR)) {
      const [N, K] = SHAPES[gk]
      tensors[`layers.${li}.${lk}`] = {
        kind: 'binary', N, K, block: 128, bits: 2, lut: 'tgt2',
        container: 'q1_0', weight: region(`blk.${li}.${gk}.weight`, N, K),
      }
    }
    for (const [gk, lk] of Object.entries(NORM)) {
      const n = gk.includes('q_norm') || gk.includes('k_norm') ? headDim : hidden
      tensors[`layers.${li}.${lk}`] = { kind: 'f32', weight: normRef(`blk.${li}.${gk}.weight`, n) }
    }
  }
  tensors[`layers.${layers}.final_norm_layernorm`] = { kind: 'f32', weight: normRef('output_norm.weight', hidden) }
  tensors['embed_tokens'] = {
    kind: 'q4', rows: vocab, cols: hidden, block: 128, bits: 4, lut: 'tgt4',
    container: 'q1_0', weight: region('token_embd.weight', vocab, hidden),
  }
  tensors['lm_head'] = {
    kind: 'q2', N: vocab, K: hidden, block: 128, bits: 2, lut: 'tgt2',
    container: 'q1_0', weight: region(tied ? 'token_embd.weight' : 'output.weight', vocab, hidden),
  }

  const eos = meta['tokenizer.ggml.eos_token_id']
  if (eos === undefined) throw new Error('bitgpu/gguf: header is missing tokenizer.ggml.eos_token_id')
  const stem = dataFile.replace(/\.gguf$/i, '')
  return {
    version: 2,
    data_file: dataFile,
    aux_file: `${stem}.aux.bin`,
    arch: {
      model_type: archName, layers, hidden, intermediate: inter,
      heads, kv_heads: kvHeads, head_dim: headDim,
      rms_eps: Number(P('attention.layer_norm_rms_epsilon')),
      rope, max_positions: Number(P('context_length')),
      vocab, eos: Number(eos),
      tie_word_embeddings: tied, act: 'silu',
    },
    luts: {
      tgt2: { dtype: 'UINT8', shape: [256, 2], src: 'aux', off: 0, len: 512 },
      tgt4: { dtype: 'UINT8', shape: [256, 4], src: 'aux', off: 512, len: 1024 },
    },
    tensors,
  }
}

/** Build a hybrid `qwen35` manifest: a 3:1 stack of gated-DeltaNet linear-attention layers and
 *  gated full-attention layers. Full layers reuse the qwen3 tensor roles (with a doubled q_proj
 *  carrying the output gate); linear layers get their own `layers.<i>.linear.*` roles.
 *
 *  Two families share this architecture:
 *  - Bonsai-27B (1-bit): every projection Q1_0, including the DeltaNet a/b projections.
 *  - Ternary-Bonsai-2 (2B / 4B / 9B / 27B, and 2.5-27B): projections in one of the three ternary
 *    packings, stored in a Hadamard-rotated basis (`prism.hadamard.*`), the a/b projections as
 *    dense F32 or BF16, an optional extra multi-token-prediction block that plain inference
 *    skips (`nextn_predict_layers`).
 *  Returns the manifest and its aux bytes (the LUTs, then the Hadamard sign vectors). */
function buildQwen35Manifest(h: Header, dataFile: string): { manifest: Manifest; aux: Uint8Array } {
  const { meta, tensors: gg, dataStart } = h
  const P = (k: string): unknown => {
    const v = meta[`qwen35.${k}`]
    if (v === undefined) throw new Error(`bitgpu/gguf: header is missing qwen35.${k}`)
    return v
  }
  const hidden = Number(P('embedding_length'))
  // A multi-token-prediction file carries its draft head as extra trailing blocks: the model
  // proper is blocks 0 .. block_count - nextn_predict_layers - 1, and nothing else reads them.
  const nextn = Number(meta['qwen35.nextn_predict_layers'] ?? 0)
  const layers = Number(P('block_count')) - nextn
  if (!(layers > 0)) throw new Error(`bitgpu/gguf: block_count ${P('block_count')} leaves no layers after ${nextn} nextn_predict_layers`)
  const inter = Number(P('feed_forward_length'))
  const heads = Number(P('attention.head_count'))
  const kvHeads = Number(P('attention.head_count_kv'))
  const headDim = Number(P('attention.key_length'))
  if (headDim !== Number(P('attention.value_length')))
    throw new Error('bitgpu/gguf: key_length != value_length (kernels assume one full-attn head_dim)')
  const interval = Number(P('full_attention_interval'))
  // Gated-DeltaNet (linear) dims. GGUF reuses ggml's Mamba/SSM metadata slots: group_count = key
  // heads, time_step_rank = value heads, state_size = the shared k/v head dim, inner_size = value_dim.
  const nkHeads = Number(P('ssm.group_count'))
  const nvHeads = Number(P('ssm.time_step_rank'))
  const stateDim = Number(P('ssm.state_size'))
  const convK = Number(P('ssm.conv_kernel'))
  const keyDim = stateDim * nkHeads
  const valueDim = stateDim * nvHeads
  if (valueDim !== Number(P('ssm.inner_size')))
    throw new Error(`bitgpu/gguf: ssm.inner_size ${P('ssm.inner_size')} != value_heads*state_size ${valueDim}`)
  const rotaryDim = Number(P('rope.dimension_count'))
  const embd = gg['token_embd.weight']
  if (!embd) throw new Error('bitgpu/gguf: header has no token_embd.weight tensor')
  const vocab = embd.dims[1]
  const tied = !('output.weight' in gg)

  // ---- Hadamard basis (prism.hadamard.*) ----
  // A rotated model read without its transform generates fluent garbage with no error, so every
  // key is checked against what the kernels implement and anything else is refused here.
  const HK = 'prism.hadamard.'
  const hasHadamard = Object.keys(meta).some((k) => k.startsWith(HK))
  const rotated = new Set<string>()
  let hadamard: HadamardArch | undefined
  let signBytes = new Uint8Array(0)
  if (hasHadamard) {
    const H = (k: string): unknown => {
      const v = meta[HK + k]
      if (v === undefined) throw new Error(`bitgpu/gguf: header is missing ${HK}${k}`)
      return v
    }
    const version = Number(H('version'))
    if (version !== 1 && version !== 2) throw new Error(`bitgpu/gguf: unsupported ${HK}version ${version} (this parser implements 1 and 2)`)
    if (H('transform') !== 'normalized-sylvester-walsh-hadamard') throw new Error(`bitgpu/gguf: unsupported ${HK}transform '${H('transform')}'`)
    if (H('axis') !== 'input-last-dimension') throw new Error(`bitgpu/gguf: unsupported ${HK}axis '${H('axis')}'`)
    const signMode = H('sign_mode')
    if (signMode !== 'explicit' && signMode !== 'identity') throw new Error(`bitgpu/gguf: unsupported ${HK}sign_mode '${signMode}'`)
    const blockSize = Number(H('block_size'))
    if (!(blockSize >= 2) || (blockSize & (blockSize - 1)) !== 0) throw new Error(`bitgpu/gguf: ${HK}block_size ${blockSize} is not a power of two`)
    // The version only says where the LM head lives: 2 = the head IS the rotated embedding
    // table (no output.weight tensor), 1 = a separate output.weight.
    const tiedOutput = meta[HK + 'tied_output'] === true
    if ((version === 2) !== tiedOutput) throw new Error(`bitgpu/gguf: ${HK}version ${version} with tied_output=${tiedOutput} (version 2 requires a tied output, version 1 forbids it)`)
    if (tiedOutput !== tied) throw new Error(`bitgpu/gguf: ${HK}tied_output=${tiedOutput} but the file ${tied ? 'has no' : 'has an'} output.weight tensor`)
    const inverse = H('inverse_weight_names') as unknown[]
    if (!Array.isArray(inverse) || inverse.length !== 1 || inverse[0] !== 'token_embd.weight')
      throw new Error(`bitgpu/gguf: ${HK}inverse_weight_names must be exactly ["token_embd.weight"]`)
    const widths = (H('sign_widths') as unknown[]).map(Number)
    const values = signMode === 'identity' ? null : (H('sign_values') as unknown[])
    const total = widths.reduce((a, b) => a + b, 0)
    if (values && values.length !== total) throw new Error(`bitgpu/gguf: ${HK}sign_values has ${values.length} entries, sign_widths sum to ${total}`)
    if (new Set(widths).size !== widths.length) throw new Error(`bitgpu/gguf: ${HK}sign_widths repeats a width`)
    // One sign vector per input width, consecutive slices of sign_values in sign_widths order.
    // Stored in the aux file after the LUTs as int8.
    signBytes = new Uint8Array(total)
    const signs: Record<string, ManifestRef> = {}
    let off = 0
    for (const w of widths) {
      if (!(w > 0) || w % blockSize !== 0) throw new Error(`bitgpu/gguf: ${HK}sign width ${w} is not a multiple of block_size ${blockSize}`)
      for (let i = 0; i < w; i++) {
        const v = values ? Number(values[off + i]) : 1
        if (v !== 1 && v !== -1) throw new Error(`bitgpu/gguf: ${HK}sign_values[${off + i}] is ${v} (must be +1 or -1)`)
        signBytes[off + i] = v & 0xff
      }
      signs[String(w)] = { dtype: 'INT8', shape: [w], src: 'aux', off: LUT_BYTES + off, len: w }
      off += w
    }
    for (const n of H('weight_names') as unknown[]) rotated.add(String(n))
    hadamard = { version, block_size: blockSize, signs }
    if (meta[HK + 'gdn_v_grouped'] === true) hadamard.gdn_v_grouped = true
  }
  /** The Hadamard field of a tensor whose input the runtime must rotate, checked against the
   *  sign vectors the file provides. */
  const rot = (gname: string, K: number): { hadamard?: 'input' } => {
    if (!rotated.delete(gname)) return {}
    if (!hadamard!.signs[String(K)]) throw new Error(`bitgpu/gguf: ${gname} is Hadamard-rotated but ${HK}sign_widths has no vector for its input width ${K}`)
    return { hadamard: 'input' }
  }

  /** The byte range of a packed (1-bit or ternary) tensor inside the GGUF (used unchanged), and
   *  its container. `K` must be a whole number of scale groups. */
  const packed = (gname: string, N: number, K: number): { container: string; block: number; ternary: boolean; weight: ManifestRef } => {
    const t = gg[gname]
    if (!t) throw new Error(`bitgpu/gguf: header has no ${gname} tensor`)
    const pk = t.type === Q1_0 ? { container: 'q1_0', group: 128, bytes: BLK } : TERNARY[t.type]
    if (!pk) throw new Error(`bitgpu/gguf: ${gname}: expected a 1-bit (ggml type 41) or ternary (42, 142, 143) tensor, got type ${t.type}`)
    if (K % 128 !== 0) throw new Error(`bitgpu/gguf: ${gname}: K=${K} not a multiple of 128`)
    const [gk, gn] = t.dims.length === 2 ? [t.dims[0], t.dims[1]] : [t.dims[0], 1]
    if (gk !== K || gn !== N) throw new Error(`bitgpu/gguf: ${gname}: dims [${t.dims}] do not match expected [${K}, ${N}]`)
    const len = N * (K / pk.group) * pk.bytes
    return { container: pk.container, block: pk.group, ternary: t.type !== Q1_0, weight: { dtype: 'UINT8', shape: [N, (K / pk.group) * pk.bytes], src: 'data', off: dataStart + t.off, len } }
  }
  const f32Ref = (gname: string, dims: number[]): ManifestRef => {
    const t = gg[gname]
    if (!t) throw new Error(`bitgpu/gguf: header has no ${gname} tensor`)
    if (t.type !== F32) throw new Error(`bitgpu/gguf: ${gname}: expected F32, got ggml type ${t.type}`)
    if (t.dims.length !== dims.length || t.dims.some((d, i) => d !== dims[i]))
      throw new Error(`bitgpu/gguf: ${gname}: dims [${t.dims}] != [${dims}]`)
    const n = dims.reduce((a, b) => a * b, 1)
    return { dtype: 'FLOAT', shape: dims, src: 'data', off: dataStart + t.off, len: n * 4 }
  }
  /** A projection y = x @ W^T with W [N, K]: 1-bit or ternary. */
  const bin = (gname: string, N: number, K: number): ManifestTensor => {
    const p = packed(gname, N, K)
    return p.ternary
      ? { kind: 'ternary', N, K, block: p.block, container: p.container, ...rot(gname, K), weight: p.weight }
      : { kind: 'binary', N, K, block: 128, bits: 2, lut: 'tgt2', container: 'q1_0', weight: p.weight }
  }
  /** A projection that may also be stored dense: the Ternary-Bonsai-2 models keep the DeltaNet
   *  decay/beta inputs (a tiny [value_heads, hidden] matrix) in F32, or BF16 on the 2-27B. Dense
   *  entries carry shape [N, K]; the loader widens BF16 to f32. They are never rotated. */
  const binOrDense = (gname: string, N: number, K: number): ManifestTensor => {
    const t = gg[gname]
    if (!t) throw new Error(`bitgpu/gguf: header has no ${gname} tensor`)
    if (t.type !== F32 && t.type !== BF16) return bin(gname, N, K)
    if (t.dims.length !== 2 || t.dims[0] !== K || t.dims[1] !== N) throw new Error(`bitgpu/gguf: ${gname}: dims [${t.dims}] do not match expected [${K}, ${N}]`)
    return t.type === F32
      ? { kind: 'f32', N, K, weight: { dtype: 'FLOAT', shape: [N, K], src: 'data', off: dataStart + t.off, len: N * K * 4 } }
      : { kind: 'f32', N, K, weight: { dtype: 'BFLOAT16', shape: [N, K], src: 'data', off: dataStart + t.off, len: N * K * 2 } }
  }
  const f32 = (gname: string, dims: number[]): ManifestTensor => ({ kind: 'f32', weight: f32Ref(gname, dims) })

  const layer_types: ('linear' | 'full')[] = []
  const tensors: Record<string, ManifestTensor> = {}
  for (let li = 0; li < layers; li++) {
    const full = li % interval === interval - 1 // 3:1 pattern -> full attention at 3,7,11,...
    layer_types.push(full ? 'full' : 'linear')
    tensors[`layers.${li}.input_layernorm`] = f32(`blk.${li}.attn_norm.weight`, [hidden])
    tensors[`layers.${li}.post_attention_layernorm`] = f32(`blk.${li}.post_attention_norm.weight`, [hidden])
    tensors[`layers.${li}.mlp.gate_proj`] = bin(`blk.${li}.ffn_gate.weight`, inter, hidden)
    tensors[`layers.${li}.mlp.up_proj`] = bin(`blk.${li}.ffn_up.weight`, inter, hidden)
    tensors[`layers.${li}.mlp.down_proj`] = bin(`blk.${li}.ffn_down.weight`, hidden, inter)
    if (full) {
      // gated attention: q_proj is doubled (query + output gate); partial RoPE + QK-norm.
      tensors[`layers.${li}.attn.q_proj`] = bin(`blk.${li}.attn_q.weight`, heads * headDim * 2, hidden)
      tensors[`layers.${li}.attn.k_proj`] = bin(`blk.${li}.attn_k.weight`, kvHeads * headDim, hidden)
      tensors[`layers.${li}.attn.v_proj`] = bin(`blk.${li}.attn_v.weight`, kvHeads * headDim, hidden)
      tensors[`layers.${li}.attn.o_proj`] = bin(`blk.${li}.attn_output.weight`, hidden, heads * headDim)
      tensors[`layers.${li}.attn.q_norm`] = f32(`blk.${li}.attn_q_norm.weight`, [headDim])
      tensors[`layers.${li}.attn.k_norm`] = f32(`blk.${li}.attn_k_norm.weight`, [headDim])
    } else {
      // gated DeltaNet: in_proj_qkv (q,k,v concatenated) + z gate + a/b decay/beta inputs +
      // depthwise conv1d + per-head A_log/dt_bias + gated RMSNorm + out_proj.
      tensors[`layers.${li}.linear.in_qkv`] = bin(`blk.${li}.attn_qkv.weight`, keyDim * 2 + valueDim, hidden)
      tensors[`layers.${li}.linear.z`] = bin(`blk.${li}.attn_gate.weight`, valueDim, hidden)
      tensors[`layers.${li}.linear.a`] = binOrDense(`blk.${li}.ssm_alpha.weight`, nvHeads, hidden)
      tensors[`layers.${li}.linear.b`] = binOrDense(`blk.${li}.ssm_beta.weight`, nvHeads, hidden)
      tensors[`layers.${li}.linear.conv1d`] = f32(`blk.${li}.ssm_conv1d.weight`, [convK, keyDim * 2 + valueDim])
      tensors[`layers.${li}.linear.A_log`] = f32(`blk.${li}.ssm_a`, [nvHeads])
      tensors[`layers.${li}.linear.dt_bias`] = f32(`blk.${li}.ssm_dt.bias`, [nvHeads])
      tensors[`layers.${li}.linear.norm`] = f32(`blk.${li}.ssm_norm.weight`, [stateDim])
      tensors[`layers.${li}.linear.out_proj`] = bin(`blk.${li}.ssm_out.weight`, hidden, valueDim)
    }
  }
  tensors[`layers.${layers}.final_norm_layernorm`] = f32('output_norm.weight', [hidden])
  const emb = packed('token_embd.weight', vocab, hidden)
  if (emb.ternary) {
    // Rotated models store the table in the rotated basis: a looked-up row is rotated back.
    tensors['embed_tokens'] = { kind: 'ternary', N: vocab, K: hidden, block: emb.block, container: emb.container, ...(hadamard ? { hadamard: 'inverse' as const } : {}), weight: emb.weight }
    // A tied head reads the same bytes as a projection whose input is rotated (Hadamard version 2).
    tensors['lm_head'] = tied
      ? { kind: 'ternary', N: vocab, K: hidden, block: emb.block, container: emb.container, ...(hadamard ? { hadamard: 'input' as const } : {}), weight: emb.weight }
      : bin('output.weight', vocab, hidden)
    if (hadamard && tied && !hadamard.signs[String(hidden)]) throw new Error(`bitgpu/gguf: the tied output needs a sign vector for width ${hidden}`)
  } else {
    tensors['embed_tokens'] = { kind: 'q4', rows: vocab, cols: hidden, block: 128, bits: 4, lut: 'tgt4', container: 'q1_0', weight: emb.weight }
    tensors['lm_head'] = { kind: 'q2', N: vocab, K: hidden, block: 128, bits: 2, lut: 'tgt2', container: 'q1_0', weight: packed(tied ? 'token_embd.weight' : 'output.weight', vocab, hidden).weight }
  }
  // Every rotated weight must have been mapped: a name left over is a matrix this parser does
  // not know how to feed. The extra blocks of a multi-token-prediction file are the one
  // exception (they are not loaded), as is token_embd, which a tied output lists in neither set.
  for (const n of rotated) {
    const m = /^blk\.(\d+)\./.exec(n)
    if (m && Number(m[1]) >= layers) continue
    throw new Error(`bitgpu/gguf: ${HK}weight_names lists '${n}', which this parser does not map to a projection`)
  }
  // One packing per model: the kernels are compiled for one scale-group size.
  const containers = new Set(Object.values(tensors).filter((t) => t.container).map((t) => t.container))
  if (containers.size !== 1) throw new Error(`bitgpu/gguf: mixed weight packings in one file (${[...containers].join(', ')})`)
  if (hadamard && containers.has('q1_0')) throw new Error('bitgpu/gguf: Hadamard-rotated 1-bit weights are not supported')

  const eos = meta['tokenizer.ggml.eos_token_id']
  if (eos === undefined) throw new Error('bitgpu/gguf: header is missing tokenizer.ggml.eos_token_id')
  const stem = dataFile.replace(/\.gguf$/i, '')
  const luts = ggufLuts()
  const aux = new Uint8Array(luts.length + signBytes.length)
  aux.set(luts)
  aux.set(signBytes, luts.length)
  const manifest: Manifest = {
    version: 2,
    data_file: dataFile,
    aux_file: `${stem}.aux.bin`,
    arch: {
      model_type: 'qwen3_5', layers, hidden, intermediate: inter,
      heads, kv_heads: kvHeads, head_dim: headDim,
      rms_eps: Number(P('attention.layer_norm_rms_epsilon')),
      rope: { rope_theta: Number(P('rope.freq_base')) }, max_positions: Number(P('context_length')),
      vocab, eos: Number(eos), tie_word_embeddings: tied, act: 'silu',
      hybrid: {
        layer_types, linear_key_heads: nkHeads, linear_value_heads: nvHeads,
        linear_head_dim: stateDim, conv_kernel: convK, rotary_dim: rotaryDim,
      },
      ...(hadamard ? { hadamard } : {}),
    },
    luts: {
      tgt2: { dtype: 'UINT8', shape: [256, 2], src: 'aux', off: 0, len: 512 },
      tgt4: { dtype: 'UINT8', shape: [256, 4], src: 'aux', off: 512, len: 1024 },
    },
    tensors,
  }
  return { manifest, aux }
}

/** Parse a GGUF header already in memory (e.g. from a File). Grows nothing - the buffer must
 *  contain the full header (weights past it are not needed). */
export function fromGgufBytes(buf: ArrayBuffer, dataFile: string): { manifest: Manifest; aux: Uint8Array } {
  try {
    return buildManifest(parseHeader(buf), dataFile)
  } catch (e) {
    if (e instanceof OutOfData) throw new Error('bitgpu/gguf: buffer ends inside the GGUF header (pass more bytes)')
    throw e
  }
}

/** Fetch and parse a GGUF header; returns `{ manifest, aux, dataUrl }` for createEngine.
 *  Only the header is transferred, progressively: 1 MiB first, then EXTENSION ranges (2x
 *  growth) appended to the kept prefix - total transfer stays under 2x the header size. */
export async function fromGguf(url: string, options: FromGgufOptions = {}): Promise<GgufModel> {
  const fetchRange = options.fetchRange ?? fetchRangeHttp
  const cap = options.maxHeaderBytes ?? 64 << 20
  let size = FIRST_FETCH
  let have = new Uint8Array(await fetchRange(url, 0, size))
  for (;;) {
    try {
      // `have` always owns its exactly-sized buffer (fresh Uint8Array per round)
      return { ...buildManifest(parseHeader(have.buffer as ArrayBuffer), basename(url)), dataUrl: url }
    } catch (e) {
      if (!(e instanceof OutOfData)) throw e
      if (have.byteLength < size) throw new Error(`bitgpu/gguf: ${url} ends inside its own header (truncated file?)`)
      if (size >= cap) throw new Error(`bitgpu/gguf: header exceeds maxHeaderBytes (${cap}); raise the cap if this is a real model`)
      const next = Math.min(size * 2, cap)
      const ext = new Uint8Array(await fetchRange(url, have.byteLength, next - have.byteLength))
      const grown = new Uint8Array(have.byteLength + ext.byteLength)
      grown.set(have, 0)
      grown.set(ext, have.byteLength)
      have = grown
      size = next
    }
  }
}
