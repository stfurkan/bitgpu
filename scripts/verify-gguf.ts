// Headless verification of bitgpu/gguf (the GGUF header parser + manifest builder, the one
// source of manifests: fromGguf() in the browser, scripts/convert-gguf.ts offline) against the
// committed models/ manifests (no browser, no GPU needed).
//
// Tiers:
//  1. LUT parity - ggufLuts() must be byte-identical to every committed models/*.aux.bin
//     (always runs).
//  1b. Serializer - scripts/manifest-json.ts must reproduce every committed manifest.json
//     byte for byte from its parsed value (always runs: this is what keeps a regenerated
//     manifest diff-free), plus the Python-repr float formatting it depends on.
//  2. Manifest parity - fromGguf() over each locally staged GGUF must deep-equal the
//     committed models/<dir>/manifest.json AND serialize to the same bytes. Runs per model
//     when the local .gguf exists (examples/model-<tag>-gguf symlinks), auto-skips otherwise
//     (CI has no weights).
//  3. Behavior - progressive header growth (tiny first fetch forces OutOfData retries),
//     the Range-ignoring-server fallback, and loud rejects on non-GGUF bytes.
//  4-5. The hybrid branch on synthetic headers; hostile headers.
//  6. Hadamard sign widths without bounds, and the engine's manifest check and weight plan
//     (src/loader.ts) on the committed manifests: the manifest object left unchanged and a
//     second load from it planned the same, counts and byte ranges that are not whole numbers
//     refused, sizes from 2 GiB, dense tensors in the aux file, YaRN with equal ramp bounds.
//
// Run: npx tsx scripts/verify-gguf.ts
import { existsSync, readFileSync, readdirSync, openSync, readSync, closeSync, fstatSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fromGguf, fromGgufBytes, ggufLuts } from '../src/gguf'
import { manifestJson, pyFloat } from './manifest-json'
import type { Manifest } from '../src/types'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}

/** fetchRange over a local file, counting calls (to assert the growth path). */
const fileRange = (path: string) => {
  const calls: number[] = []
  const fetchRange = async (_url: string, off: number, len: number): Promise<ArrayBuffer> => {
    calls.push(len)
    const fd = openSync(path, 'r')
    try {
      const size = fstatSync(fd).size
      const take = Math.min(len, Math.max(size - off, 0))
      const buf = Buffer.alloc(take)
      readSync(fd, buf, 0, take, off)
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + take)
    } finally {
      closeSync(fd)
    }
  }
  return { fetchRange, calls }
}

const errOf = async (f: () => unknown): Promise<unknown> => {
  try {
    await f()
    return null
  } catch (e) {
    return e
  }
}
/** A GPUDevice that records the size of every buffer made and the bytes of every write. */
const mockDevice = (sizes: number[], writes: number[][] = []): GPUDevice => {
  ;(globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage ??= { STORAGE: 0x80, COPY_DST: 0x8 }
  return {
    createBuffer: (d: { size: number }) => (sizes.push(d.size), { size: d.size }),
    queue: { writeBuffer: (_b: unknown, _o: number, data: Uint8Array, off = 0, size?: number) => void writes.push([...data.subarray(off, size === undefined ? undefined : off + size)]) },
  } as unknown as GPUDevice
}

/** Deep equality with exact number semantics (the manifests are plain JSON values). */
const deepEq = (a: unknown, b: unknown, path = ''): string | null => {
  if (a === b) return null
  if (typeof a !== typeof b) return `${path}: type ${typeof a} != ${typeof b}`
  if (typeof a === 'number' && typeof b === 'number') return Object.is(a, b) ? null : `${path}: ${a} != ${b}`
  if (a === null || b === null || typeof a !== 'object') return `${path}: ${a} != ${b}`
  const ka = Object.keys(a as object).sort()
  const kb = Object.keys(b as object).sort()
  if (ka.join() !== kb.join()) return `${path}: keys [${ka}] != [${kb}]`
  for (const k of ka) {
    const d = deepEq((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`)
    if (d) return d
  }
  return null
}

// ── 1. LUT parity against every committed aux file ──
console.log('LUT parity (ggufLuts() vs committed models/*.aux.bin)...')
const luts = ggufLuts()
let auxCount = 0
for (const dir of readdirSync(join(root, 'models'), { withFileTypes: true })) {
  if (!dir.isDirectory() || !dir.name.endsWith('-gguf')) continue
  const auxName = readdirSync(join(root, 'models', dir.name)).find((f) => f.endsWith('.aux.bin'))
  if (!auxName) continue
  const committed = readFileSync(join(root, 'models', dir.name, auxName))
  // a rotated (Ternary-Bonsai-2) model's aux file carries its sign vectors after the LUTs
  const arch = JSON.parse(readFileSync(join(root, 'models', dir.name, 'manifest.json'), 'utf8')).arch
  const signLen = Object.values((arch.hadamard?.signs ?? {}) as Record<string, { len: number }>).reduce((n, r) => n + r.len, 0)
  check(`${dir.name}/${auxName}`, committed.length === luts.length + signLen && committed.subarray(0, luts.length).equals(Buffer.from(luts)) && committed.subarray(luts.length).every((v) => v === 1 || v === 0xff))
  auxCount++
}
check('found committed gguf aux files', auxCount >= 3, `(${auxCount})`)

// ── 1b. The manifest serializer reproduces the committed files ──
console.log('manifest serializer (manifestJson vs committed manifest.json bytes)...')
for (const dir of readdirSync(join(root, 'models'), { withFileTypes: true })) {
  if (!dir.isDirectory() || !dir.name.endsWith('-gguf')) continue
  const text = readFileSync(join(root, 'models', dir.name, 'manifest.json'), 'utf8')
  check(`${dir.name}/manifest.json round-trips byte for byte`, manifestJson(JSON.parse(text)) === text)
}
{
  const cases: Array<[number, string]> = [
    [1e6, '1000000.0'], [4, '4.0'], [9.999999974752427e-7, '9.999999974752427e-07'], [1e-6, '1e-06'], [0.0001, '0.0001'],
    [1e16, '1e+16'], [1e15, '1000000000000000.0'], [0.5, '0.5'], [-2.5, '-2.5'], [123456.789, '123456.789'], [1.5e-5, '1.5e-05'], [0, '0.0'],
  ]
  const bad = cases.filter(([x, want]) => pyFloat(x) !== want).map(([x, want]) => `${x} -> ${pyFloat(x)} (want ${want})`)
  check('floats are written as Python repr', bad.length === 0, bad.join(', '))
}

// ── 2. Manifest parity against the committed manifests ──
console.log('manifest parity (fromGguf vs committed manifest.json, per locally staged GGUF)...')
let staged = 0
for (const dir of readdirSync(join(root, 'models'), { withFileTypes: true })) {
  if (!dir.isDirectory() || !dir.name.endsWith('-gguf')) continue
  const committed = JSON.parse(readFileSync(join(root, 'models', dir.name, 'manifest.json'), 'utf8'))
  const gguf = join(root, 'examples', `model-${dir.name.replace(/^bonsai-/, '')}`, committed.data_file)
  if (!existsSync(gguf)) {
    console.log(`  [skip] ${dir.name}: ${committed.data_file} not staged locally`)
    continue
  }
  staged++
  const { fetchRange, calls } = fileRange(gguf)
  const { manifest, aux, dataUrl } = await fromGguf(`https://example.test/${committed.data_file}`, { fetchRange, mmproj: committed.vision?.mmproj })
  const diff = deepEq(manifest, committed)
  check(`${dir.name} manifest deep-equal`, diff === null, diff ?? `(${Object.keys(manifest.tensors).length} tensors, ${calls.length} fetch${calls.length > 1 ? 'es' : ''})`)
  check(`${dir.name} manifest.json byte-identical`, manifestJson(manifest) === readFileSync(join(root, 'models', dir.name, 'manifest.json'), 'utf8'))
  check(`${dir.name} aux == committed`, Buffer.from(aux).equals(readFileSync(join(root, 'models', dir.name, committed.aux_file))))
  check(`${dir.name} dataUrl passthrough`, dataUrl === `https://example.test/${committed.data_file}`)
}
if (staged === 0) console.log('  [skip] no locally staged GGUFs - manifest parity ran 0 models (CI mode)')

// ── 3. Behavior: progressive growth, range-fallback equivalence, loud rejects ──
console.log('behavior checks...')
{
  // growth: force a tiny first fetch by draining through a fetchRange that serves at most
  // 4 KiB more than asked each round - fromGguf must retry with 4x sizes until the header fits.
  const anyGguf = (() => {
    for (const dir of readdirSync(join(root, 'models'), { withFileTypes: true })) {
      if (!dir.isDirectory() || !dir.name.endsWith('-gguf')) continue
      const m = JSON.parse(readFileSync(join(root, 'models', dir.name, 'manifest.json'), 'utf8'))
      const p = join(root, 'examples', `model-${dir.name.replace(/^bonsai-/, '')}`, m.data_file)
      if (existsSync(p)) return p
    }
    return null
  })()
  if (anyGguf) {
    const { fetchRange, calls } = fileRange(anyGguf)
    const clipped = async (url: string, off: number, len: number) => (await fetchRange(url, off, len)).slice(0, Math.min(len, 4096 * calls.length))
    let grew = false
    try {
      await fromGguf('https://example.test/x.gguf', { fetchRange: clipped })
      grew = false // a 4 KiB prefix can never hold a Bonsai header
    } catch (e) {
      grew = String(e).includes('truncated')
    }
    check('short prefix fails loudly as truncated', grew)
    const full = fileRange(anyGguf)
    const parsed = await fromGguf('https://example.test/x.gguf', { fetchRange: full.fetchRange })
    check('growth path converges', parsed.manifest.arch.layers > 0, `(fetches: ${full.calls.join(' -> ')})`)
  } else {
    console.log('  [skip] growth checks need one staged GGUF')
  }
  // rejects
  let threw = ''
  try {
    fromGgufBytes(new TextEncoder().encode('definitely not a gguf file, padded to enough bytes.....').buffer as ArrayBuffer, 'x.gguf')
  } catch (e) {
    threw = String(e)
  }
  check('non-GGUF bytes rejected loudly', threw.includes('bad magic'), threw.slice(0, 60))
}

// ── 4. Hybrid qwen35 parse from synthetic minimal headers ──
// The real qwen35 GGUFs are 0.4 - 7.6 GB (no CI weights), so the branch is exercised on tiny
// hand-built headers: 4 blocks (3 linear + 1 full). The parser never reads tensor data, so
// dummy offsets are fine. One builder covers both families that share the architecture: the
// 1-bit Bonsai-27B layout, and the Ternary-Bonsai-2 layout in each of its packings with the
// Hadamard metadata, dense F32 / BF16 decay projections, and the optional MTP block.
interface SynthOpts {
  /** ggml type of every projection: 41 (Q1_0) or a ternary packing (42 / 142 / 143) */
  pack: number
  /** ggml type of ssm_alpha / ssm_beta: the packing itself (gen-1), 0 (F32) or 30 (BF16) */
  ab?: number
  tied?: boolean
  /** prism.hadamard.* keys; `null` drops a key, any other value replaces the default */
  hadamard?: Record<string, unknown> | false
  /** extra trailing multi-token-prediction blocks */
  nextn?: number
  /** lay type-42 tensors out with one scale per 128 weights (34 bytes), as PrismML's
   *  first-generation Q2_0 files do, in place of upstream's one per 64 (18 bytes) */
  legacy42?: boolean
  /** edit the tensor list before it is written */
  tweak?: (tn: Array<{ n: string; d: number[]; t: number }>) => void
  /** extra metadata: [key, GGUF value type (4 u32, 5 i32, 6 f32, 8 string), value] */
  meta?: Array<[string, 4 | 5 | 6 | 8, number | string]>
}
function synthQwen35(o: SynthOpts): ArrayBuffer {
  const enc = new TextEncoder()
  const bytes: number[] = []
  const u8 = (v: number): void => void bytes.push(v & 0xff)
  const u32 = (v: number): void => { for (let i = 0; i < 4; i++) u8(v >>> (8 * i)) }
  const u64 = (v: number): void => { let b = BigInt(v); for (let i = 0; i < 8; i++) { u8(Number(b & 0xffn)); b >>= 8n } }
  const f32v = (v: number): void => { const d = new DataView(new ArrayBuffer(4)); d.setFloat32(0, v, true); for (let i = 0; i < 4; i++) u8(d.getUint8(i)) }
  const str = (s: string): void => { const by = enc.encode(s); u64(by.length); by.forEach((x) => u8(x)) }
  const kv: Array<() => void> = []
  const kU32 = (k: string, v: number) => kv.push(() => { str(k); u32(4); u32(v) })
  const kF32 = (k: string, v: number) => kv.push(() => { str(k); u32(6); f32v(v) })
  const kStr = (k: string, v: string) => kv.push(() => { str(k); u32(8); str(v) })
  const kBool = (k: string, v: boolean) => kv.push(() => { str(k); u32(7); u8(v ? 1 : 0) })
  const kArrI32 = (k: string, v: number[]) => kv.push(() => { str(k); u32(9); u32(5); u64(v.length); v.forEach((x) => u32(x >>> 0)) })
  const kArrStr = (k: string, v: string[]) => kv.push(() => { str(k); u32(9); u32(8); u64(v.length); v.forEach((x) => str(x)) })
  const BLOCKS = 4, nextn = o.nextn ?? 0, tied = o.tied ?? false
  kStr('general.architecture', 'qwen35')
  kU32('qwen35.embedding_length', 256); kU32('qwen35.block_count', BLOCKS + nextn); kU32('qwen35.feed_forward_length', 512)
  kU32('qwen35.attention.head_count', 2); kU32('qwen35.attention.head_count_kv', 1)
  kU32('qwen35.attention.key_length', 128); kU32('qwen35.attention.value_length', 128)
  kU32('qwen35.full_attention_interval', 4)
  kU32('qwen35.ssm.group_count', 2); kU32('qwen35.ssm.time_step_rank', 4); kU32('qwen35.ssm.state_size', 128)
  kU32('qwen35.ssm.conv_kernel', 4); kU32('qwen35.ssm.inner_size', 512)
  kU32('qwen35.rope.dimension_count', 64); kF32('qwen35.rope.freq_base', 1e6)
  kF32('qwen35.attention.layer_norm_rms_epsilon', 1e-6); kU32('qwen35.context_length', 262144)
  kU32('tokenizer.ggml.eos_token_id', 42)
  if (nextn) kU32('qwen35.nextn_predict_layers', nextn)
  for (const [k, t, v] of o.meta ?? []) {
    if (t === 4) kU32(k, v as number)
    else if (t === 5) kv.push(() => { str(k); u32(5); u32((v as number) >>> 0) })
    else if (t === 6) kF32(k, v as number)
    else kStr(k, v as string)
  }
  const F32T = 0, Q = o.pack, AB = o.ab ?? o.pack
  const tn: Array<{ n: string; d: number[]; t: number }> = [{ n: 'token_embd.weight', d: [256, 256], t: Q }, { n: 'output_norm.weight', d: [256], t: F32T }]
  if (!tied) tn.push({ n: 'output.weight', d: [256, 256], t: Q })
  const proj: string[] = [] // every projection of the model proper, i.e. what a rotated model lists
  const P = (n: string, d: number[], t = Q): void => { tn.push({ n, d, t }); if (t === Q) proj.push(n) }
  for (let li = 0; li < BLOCKS + nextn; li++) {
    tn.push({ n: `blk.${li}.attn_norm.weight`, d: [256], t: F32T }, { n: `blk.${li}.post_attention_norm.weight`, d: [256], t: F32T })
    P(`blk.${li}.ffn_gate.weight`, [256, 512]); P(`blk.${li}.ffn_up.weight`, [256, 512]); P(`blk.${li}.ffn_down.weight`, [512, 256])
    if (li % 4 === 3 || li >= BLOCKS) {
      P(`blk.${li}.attn_q.weight`, [256, 512]); P(`blk.${li}.attn_k.weight`, [256, 128]); P(`blk.${li}.attn_v.weight`, [256, 128]); P(`blk.${li}.attn_output.weight`, [256, 256])
      tn.push({ n: `blk.${li}.attn_q_norm.weight`, d: [128], t: F32T }, { n: `blk.${li}.attn_k_norm.weight`, d: [128], t: F32T })
    } else {
      P(`blk.${li}.attn_qkv.weight`, [256, 1024]); P(`blk.${li}.attn_gate.weight`, [256, 512])
      P(`blk.${li}.ssm_alpha.weight`, [256, 4], AB); P(`blk.${li}.ssm_beta.weight`, [256, 4], AB)
      tn.push({ n: `blk.${li}.ssm_conv1d.weight`, d: [4, 1024], t: F32T }, { n: `blk.${li}.ssm_a`, d: [4], t: F32T },
        { n: `blk.${li}.ssm_dt.bias`, d: [4], t: F32T }, { n: `blk.${li}.ssm_norm.weight`, d: [128], t: F32T })
      P(`blk.${li}.ssm_out.weight`, [512, 256])
    }
  }
  if (o.hadamard !== false && o.pack !== 41) {
    // widths 256 (hidden, attn_output input) and 512 (MLP down, ssm_out input); block 128
    const signs = Array.from({ length: 256 + 512 }, (_, i) => ((i * 7 + (i >> 3)) % 3 === 0 ? -1 : 1))
    const H: Record<string, unknown> = {
      version: tied ? 2 : 1, block_size: 128, transform: 'normalized-sylvester-walsh-hadamard', axis: 'input-last-dimension', sign_mode: 'explicit',
      weight_names: [...(tied ? [] : ['output.weight']), ...proj], sign_widths: [256, 512], sign_values: signs, inverse_weight_names: ['token_embd.weight'],
      ...(tied ? { tied_output: true } : {}), gdn_v_grouped: true, ...(o.hadamard ?? {}),
    }
    for (const [k, v] of Object.entries(H)) {
      const key = `prism.hadamard.${k}`
      if (v === null) continue
      if (typeof v === 'number') kU32(key, v)
      else if (typeof v === 'string') kStr(key, v)
      else if (typeof v === 'boolean') kBool(key, v)
      else if (Array.isArray(v) && typeof v[0] === 'number') kArrI32(key, v as number[])
      else kArrStr(key, v as string[])
    }
  }
  o.tweak?.(tn)
  enc.encode('GGUF').forEach((x) => u8(x)); u32(3); u64(tn.length); u64(kv.length)
  kv.forEach((f) => f())
  // offsets as a GGUF writer lays them out: each tensor's bytes, padded to 32
  const size = (t: { d: number[]; t: number }): number => {
    const n = t.d.reduce((a, b) => a * b, 1)
    if (t.t === 0) return n * 4
    if (t.t === 30) return n * 2
    if (t.t === 41) return (n / 128) * 18
    if (t.t === 42) return o.legacy42 ? (n / 128) * 34 : (n / 64) * 18
    if (t.t === 142) return (n / 128) * 34
    if (t.t === 143) return (n / 128) * 28
    return n // a type the reader does not know: any size
  }
  let at = 0
  tn.forEach((t) => { str(t.n); u32(t.d.length); t.d.forEach((d) => u64(d)); u32(t.t); u64(at); at = Math.ceil((at + size(t)) / 32) * 32 })
  for (let i = 0; i < 64; i++) u8(0) // pad past the header
  return new Uint8Array(bytes).buffer as ArrayBuffer
}
const rejects = (o: SynthOpts, needle: string): boolean => {
  try { fromGgufBytes(synthQwen35(o), 'x.gguf'); return false } catch (e) { return String(e).includes(needle) }
}

console.log('hybrid qwen35 parse, 1-bit (synthetic header)...')
{
  const buf = synthQwen35({ pack: 41 })
  const { manifest: m, aux } = fromGgufBytes(buf, 'tiny-qwen35.gguf')
  const A = m.arch, Hb = A.hybrid, Tn = m.tensors
  check('qwen35 model_type', A.model_type === 'qwen3_5')
  check('qwen35 hybrid present', Hb !== undefined)
  check('qwen35 layer_types', JSON.stringify(Hb?.layer_types) === JSON.stringify(['linear', 'linear', 'linear', 'full']))
  check('qwen35 linear dims', Hb?.linear_key_heads === 2 && Hb?.linear_value_heads === 4 && Hb?.linear_head_dim === 128 && Hb?.conv_kernel === 4 && Hb?.rotary_dim === 64)
  check('qwen35 not tied', A.tie_word_embeddings === false && Tn['lm_head'].weight!.off !== Tn['embed_tokens'].weight!.off)
  check('qwen35 L0.linear.in_qkv', Tn['layers.0.linear.in_qkv']?.N === 1024 && Tn['layers.0.linear.in_qkv']?.K === 256)
  check('qwen35 L0.linear.conv1d', Tn['layers.0.linear.conv1d']?.kind === 'f32' && JSON.stringify(Tn['layers.0.linear.conv1d']?.weight?.shape) === '[4,1024]')
  check('qwen35 L3.attn.q_proj doubled', Tn['layers.3.attn.q_proj']?.N === 512 && Tn['layers.0.attn.q_proj'] === undefined)
  check('qwen35 1-bit a/b stay Q1_0 projections', Tn['layers.0.linear.a']?.kind === 'binary' && Tn['layers.0.linear.a']?.container === 'q1_0')
  check('qwen35 1-bit: no Hadamard, aux is the LUTs only', A.hadamard === undefined && aux.length === 1536 && Object.values(Tn).every((t) => t.hadamard === undefined))
  check('qwen35 bad-arch still rejected', (() => { try { fromGgufBytes(buf.slice(0, 4), 'x.gguf'); return false } catch { return true } })())
}

console.log('hybrid qwen35 parse, Ternary-Bonsai-2 layout (synthetic headers)...')
{
  // the three packings: scale-group size and bytes per group
  for (const [type, container, group, blk] of [[42, 'q2_0', 64, 18], [142, 'pq2_0', 128, 34], [143, 'ptq1_0', 128, 28]] as const) {
    const { manifest: m } = fromGgufBytes(synthQwen35({ pack: type, ab: 0 }), 't.gguf')
    const t = m.tensors['layers.0.mlp.down_proj'] // N 256, K 512
    check(`type ${type} -> ${container}, group ${group}, ${blk} bytes per group`,
      t.kind === 'ternary' && t.container === container && t.block === group && t.weight!.len === 256 * (512 / group) * blk && m.tensors['embed_tokens'].container === container)
  }
  // untied (Hadamard version 1), F32 decay projections
  const u = fromGgufBytes(synthQwen35({ pack: 142, ab: 0 }), 't.gguf')
  const Tu = u.manifest.tensors, Hu = u.manifest.arch.hadamard
  check('version 1: untied head from output.weight, input-rotated', Hu?.version === 1 && Tu['lm_head'].weight!.off !== Tu['embed_tokens'].weight!.off && Tu['lm_head'].hadamard === 'input')
  check('embedding is inverse-rotated', Tu['embed_tokens'].hadamard === 'inverse' && Tu['embed_tokens'].kind === 'ternary' && Tu['embed_tokens'].N === 256 && Tu['embed_tokens'].K === 256)
  check('every projection is input-rotated', ['layers.0.linear.in_qkv', 'layers.0.linear.z', 'layers.0.linear.out_proj', 'layers.0.mlp.gate_proj', 'layers.0.mlp.up_proj', 'layers.0.mlp.down_proj',
    'layers.3.attn.q_proj', 'layers.3.attn.k_proj', 'layers.3.attn.v_proj', 'layers.3.attn.o_proj'].every((n) => Tu[n].hadamard === 'input'))
  check('F32 a/b: dense [value_heads, hidden], not rotated', Tu['layers.0.linear.a'].kind === 'f32' && Tu['layers.0.linear.a'].N === 4 && Tu['layers.0.linear.a'].K === 256
    && Tu['layers.0.linear.a'].weight!.dtype === 'FLOAT' && Tu['layers.0.linear.a'].weight!.len === 4 * 256 * 4 && Tu['layers.0.linear.a'].hadamard === undefined && Tu['layers.0.linear.b'].kind === 'f32')
  check('block size and gdn_v_grouped carried', Hu?.block_size === 128 && Hu?.gdn_v_grouped === true)
  const s256 = Hu?.signs['256'], s512 = Hu?.signs['512']
  const want = Array.from({ length: 768 }, (_, i) => ((i * 7 + (i >> 3)) % 3 === 0 ? 0xff : 1))
  check('sign vectors: one per input width, int8 in the aux file after the LUTs', s256?.off === 1536 && s256?.len === 256 && s512?.off === 1536 + 256 && s512?.len === 512 && s256?.src === 'aux' && s256?.dtype === 'INT8'
    && u.aux.length === 1536 + 768 && want.every((v, i) => u.aux[1536 + i] === v) && Buffer.from(u.aux.subarray(0, 1536)).equals(Buffer.from(ggufLuts())))
  // BF16 decay projections (the 2-27B)
  const bf = fromGgufBytes(synthQwen35({ pack: 142, ab: 30 }), 't.gguf').manifest.tensors['layers.1.linear.b']
  check('BF16 a/b: dense, dtype BFLOAT16, 2 bytes per weight', bf.kind === 'f32' && bf.N === 4 && bf.K === 256 && bf.weight!.dtype === 'BFLOAT16' && bf.weight!.len === 4 * 256 * 2 && JSON.stringify(bf.weight!.shape) === '[4,256]')
  // tied (Hadamard version 2)
  const t2 = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, tied: true }), 't.gguf').manifest
  check('version 2: tied head is the embedding bytes, input-rotated', t2.arch.hadamard?.version === 2 && t2.arch.tie_word_embeddings === true
    && t2.tensors['lm_head'].weight!.off === t2.tensors['embed_tokens'].weight!.off && t2.tensors['lm_head'].hadamard === 'input' && t2.tensors['embed_tokens'].hadamard === 'inverse')
  // gdn_v_grouped absent (the 2B), sign_mode identity
  const ng = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, hadamard: { gdn_v_grouped: null } }), 't.gguf').manifest
  check('gdn_v_grouped absent stays absent', ng.arch.hadamard !== undefined && ng.arch.hadamard.gdn_v_grouped === undefined)
  const idn = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, hadamard: { sign_mode: 'identity', sign_values: null } }), 't.gguf')
  check('sign_mode identity: all-plus sign vectors', idn.aux.length === 1536 + 768 && idn.aux.subarray(1536).every((v) => v === 1))
  // multi-token-prediction file: the extra block is not part of the model
  const mtp = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, nextn: 1 }), 't.gguf').manifest
  check('MTP file: layers = block_count - nextn_predict_layers, extra block ignored', mtp.arch.layers === 4 && mtp.arch.hybrid?.layer_types.length === 4
    && mtp.tensors['layers.4.final_norm_layernorm'] !== undefined && !Object.keys(mtp.tensors).some((n) => n.startsWith('layers.4.mlp')))
  // a type-42 file laid out with one scale per 128 weights (first-generation Q2_0): refused by
  // its byte spans, with and without Hadamard metadata, and the message names the layout
  check('rejects type 42 in the older 128-weight layout (byte spans)', rejects({ pack: 42, ab: 0, legacy42: true }, 'older type-42 layout') && rejects({ pack: 42, hadamard: false, legacy42: true }, 'one scale per 128 weights'))
  check('upstream type 42 (one scale per 64 weights) still reads', (() => { try { fromGgufBytes(synthQwen35({ pack: 42, ab: 0 }), 't.gguf'); return true } catch { return false } })())
  // loud rejects: a rotated model read wrong generates fluent garbage, so nothing is guessed
  check('rejects an unknown Hadamard version', rejects({ pack: 142, ab: 0, hadamard: { version: 3 } }, 'version 3'))
  check('rejects version 2 with an untied head', rejects({ pack: 142, ab: 0, hadamard: { version: 2, tied_output: true } }, 'output.weight'))
  check('rejects version 1 with a tied head', rejects({ pack: 142, ab: 0, tied: true, hadamard: { version: 1, tied_output: null } }, 'tied_output'))
  check('rejects an unknown transform', rejects({ pack: 142, ab: 0, hadamard: { transform: 'sequency-walsh' } }, 'transform'))
  check('rejects an unknown axis', rejects({ pack: 142, ab: 0, hadamard: { axis: 'output' } }, 'axis'))
  check('rejects an unknown sign_mode', rejects({ pack: 142, ab: 0, hadamard: { sign_mode: 'seeded' } }, 'sign_mode'))
  check('rejects sign_values of the wrong length', rejects({ pack: 142, ab: 0, hadamard: { sign_values: [1, -1, 1] } }, 'sign_values'))
  check('rejects a sign value other than +1/-1', rejects({ pack: 142, ab: 0, hadamard: { sign_values: Array.from({ length: 768 }, (_, i) => (i === 5 ? 0 : 1)) } }, 'must be +1 or -1'))
  check('rejects a width that is not a multiple of the block', rejects({ pack: 142, ab: 0, hadamard: { block_size: 1024 } }, 'multiple of block_size'))
  check('rejects a block size that is not a power of two', rejects({ pack: 142, ab: 0, hadamard: { block_size: 96 } }, 'power of two'))
  check('rejects a rotated matrix with no sign vector for its width', rejects({ pack: 142, ab: 0, hadamard: { sign_widths: [256], sign_values: Array(256).fill(1) } }, 'sign_widths has no vector'))
  check('rejects a rotated name it cannot map', rejects({ pack: 142, ab: 0, hadamard: { weight_names: ['blk.0.mystery.weight'] } }, 'mystery'))
  check('rejects a second inverse-rotated tensor', rejects({ pack: 142, ab: 0, hadamard: { inverse_weight_names: ['token_embd.weight', 'output.weight'] } }, 'inverse_weight_names'))
  check('rejects mixed packings', rejects({ pack: 142, ab: 0, tweak: (tn) => { tn.find((t) => t.n === 'blk.0.ffn_up.weight')!.t = 42 } }, 'mixed weight packings'))
  check('rejects an unknown tensor type', rejects({ pack: 142, ab: 0, tweak: (tn) => { tn.find((t) => t.n === 'blk.0.ffn_up.weight')!.t = 12 } }, 'got type 12'))
}

// ── 5. Hostile headers: counts, prototype keys, alignment ──
console.log('hostile headers...')
await (async () => {
  const { parseHeader, OutOfData } = await import('../src/gguf-header')
  const enc = new TextEncoder()
  /** a GGUF v3 prefix: the counts as given, then `body` bytes, then `pad` zero bytes */
  const hdr = (nTensors: bigint, nKv: bigint, body: number[] = [], pad = 64): ArrayBuffer => {
    const b: number[] = [...enc.encode('GGUF'), 3, 0, 0, 0]
    const u64 = (v: bigint): void => { for (let i = 0; i < 8; i++) b.push(Number((v >> BigInt(8 * i)) & 0xffn)) }
    u64(nTensors); u64(nKv)
    return new Uint8Array([...b, ...body, ...new Array(pad).fill(0)]).buffer as ArrayBuffer
  }
  const le = (v: bigint, n: number): number[] => Array.from({ length: n }, (_, i) => Number((v >> BigInt(8 * i)) & 0xffn))
  const str = (x: string): number[] => [...le(BigInt(enc.encode(x).length), 8), ...enc.encode(x)]
  const outcome = (buf: ArrayBuffer): string => {
    try { parseHeader(buf); return 'parsed' } catch (e) { return e instanceof OutOfData ? 'OutOfData' : (e as Error).message }
  }
  const timed = (f: () => string): [string, number] => { const t0 = performance.now(); const r = f(); return [r, performance.now() - t0] }
  const big = 2n ** 40n
  for (const [name, buf] of [
    ['kv count 2^40', hdr(0n, big)],
    ['tensor count 2^40', hdr(big, 0n)],
    ['array length 2^40 (u8 elements)', hdr(0n, 1n, [...str('k'), ...le(9n, 4), ...le(0n, 4), ...le(big, 8)])],
    ['array length 2^29 of strings (8 bytes each at least)', hdr(0n, 1n, [...str('k'), ...le(9n, 4), ...le(8n, 4), ...le(2n ** 29n, 8)])],
    ['string length 2^40', hdr(0n, 1n, [...le(big, 8)])],
    ['tensor dimension count 2^32 - 1', hdr(1n, 0n, [...str('t'), ...le(0xffffffffn, 4)])],
  ] as const) {
    const [r, ms] = timed(() => outcome(buf))
    check(`${name}: a clear error before any allocation`, /cannot fit in a GGUF header/.test(r) && ms < 50, `${r} (${ms.toFixed(1)} ms)`)
  }
  // arrays of arrays: 4 levels read, a fifth (or a hostile million-deep chain) refused at once
  const nest = (levels: number): number[] => {
    const out: number[] = [...str('k'), ...le(9n, 4)]
    for (let i = 1; i < levels; i++) out.push(...le(9n, 4), ...le(1n, 8)) // element type array, one element
    out.push(...le(4n, 4), ...le(1n, 8), ...le(7n, 4)) // innermost: one u32
    return out
  }
  const n4 = (() => { try { return JSON.stringify(parseHeader(hdr(0n, 1n, nest(4))).meta.k) } catch (e) { return (e as Error).message } })()
  check('arrays nested 4 deep are read', n4 === '[[[[7]]]]', n4)
  check('arrays nested 5 deep are refused with a clear error', /arrays nested more than 4 deep/.test(outcome(hdr(0n, 1n, nest(5)))))
  const deepChain: number[] = [...str('k'), ...le(9n, 4)]
  for (let i = 0; i < 1_000_000; i++) deepChain.push(9, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
  const head = new Uint8Array(hdr(0n, 1n, [], 0))
  const chain = new Uint8Array(head.length + deepChain.length)
  chain.set(head)
  chain.set(deepChain, head.length)
  const [dc, msDc] = timed(() => outcome(chain.buffer as ArrayBuffer))
  check('a million-deep chain of arrays: the same error, no stack overflow', /arrays nested more than 4 deep/.test(dc) && msDc < 200, `${dc.slice(0, 60)} (${msDc.toFixed(1)} ms)`)
  const [mid, msMid] = timed(() => outcome(hdr(0n, 1n, [...str('k'), ...le(9n, 4), ...le(0n, 4), ...le(1000000n, 8)])))
  check('an array longer than the prefix asks for more bytes (OutOfData), at once', mid === 'OutOfData' && msMid < 50, `${mid} (${msMid.toFixed(1)} ms)`)
  check('fromGgufBytes reports such a buffer as ending inside the header', (() => { try { fromGgufBytes(hdr(0n, 1n, [...str('k'), ...le(9n, 4), ...le(0n, 4), ...le(1000000n, 8)]), 'x.gguf'); return false } catch (e) { return /ends inside the GGUF header/.test(String(e)) } })())
  // prototype keys are ordinary keys
  const proto = hdr(2n, 2n, [
    ...str('__proto__'), ...le(8n, 4), ...str('polluted'),
    ...str('constructor'), ...le(4n, 4), ...le(7n, 4),
    ...str('__proto__'), ...le(1n, 4), ...le(4n, 8), ...le(0n, 4), ...le(0n, 8),
    ...str('toString'), ...le(1n, 4), ...le(8n, 8), ...le(0n, 4), ...le(32n, 8),
  ])
  const h = parseHeader(proto)
  check('a "__proto__" key is an own metadata value, the prototype untouched', Object.getPrototypeOf(h.meta) === null && Object.hasOwn(h.meta, '__proto__') && h.meta['__proto__'] === 'polluted' && h.meta['constructor'] === 7 && ({} as Record<string, unknown>).polluted === undefined && Object.getPrototypeOf({}) === Object.prototype)
  check('tensors named "__proto__" and "toString" are own entries; no inherited name resolves', Object.getPrototypeOf(h.tensors) === null && h.tensors['__proto__']?.dims[0] === 4 && h.tensors['toString']?.off === 32 && h.tensors['constructor'] === undefined && Object.keys(h.tensors).join() === '__proto__,toString')
  check('null-prototype metadata still serializes and spreads', JSON.stringify(h.meta) === '{"__proto__":"polluted","constructor":7}' && Object.keys({ ...h.tensors }).length === 2)
  const withProto = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, meta: [['__proto__', 8, 'x'], ['constructor', 4, 1], ['toString', 8, 'y']] }), 'x.gguf')
  // the same header with keys of the same lengths (so the data offsets match)
  const plain = fromGgufBytes(synthQwen35({ pack: 142, ab: 0, meta: [['x_proto__', 8, 'x'], ['xonstructor', 4, 1], ['xoString', 8, 'y']] }), 'x.gguf')
  check('a model header carrying those keys builds the same manifest and aux', JSON.stringify(withProto.manifest) === JSON.stringify(plain.manifest) && withProto.aux.every((v, i) => v === plain.aux[i]), JSON.stringify(deepEq(JSON.parse(JSON.stringify(withProto.manifest)), JSON.parse(JSON.stringify(plain.manifest)))))
  // general.alignment
  const align = (t: 4 | 5 | 6 | 8, v: number | string): string => { try { fromGgufBytes(synthQwen35({ pack: 142, ab: 0, meta: [['general.alignment', t, v]] }), 'x.gguf'); return 'ok' } catch (e) { return (e as Error).message } }
  check('general.alignment 32 (u32) is accepted', align(4, 32) === 'ok', align(4, 32))
  for (const [what, t, v] of [['0', 4, 0], ['-32 (i32)', 5, -32], ['0.5 (f32)', 6, 0.5], ['2^31 (u32)', 4, 2 ** 31], ['"32" (a string)', 8, '32']] as const)
    check(`general.alignment ${what} is refused`, /general\.alignment .* is not a positive integer up to 1048576/.test(align(t, v)), align(t, v))
  const alignHdr = (v: number[]): string => outcome(hdr(0n, 1n, [...str('general.alignment'), ...le(4n, 4), ...v]))
  check('parseHeader refuses alignment 0 itself (bitgpu/vision reads headers through it)', /general\.alignment 0/.test(alignHdr(le(0n, 4))) && alignHdr(le(64n, 4)) === 'parsed')
})()

// ── 6. Hadamard sign widths and the engine's manifest check (src/loader.ts) ──
console.log('sign widths, manifest check, weight plan...')
await (async () => {
  // sign_mode 'identity': nothing in the file bounds the widths, and the vectors are allocated
  // and filled from them (0.30.0: a negative sum threw a RangeError from the allocation, a huge
  // one allocated and filled gigabytes)
  for (const [what, widths] of [['a negative width', [256, 512, -(2 ** 31)]], ['a width of 2^30', [256, 512, 2 ** 30]]] as const) {
    const t0 = performance.now()
    const r = rejects({ pack: 142, ab: 0, hadamard: { sign_mode: 'identity', sign_values: null, sign_widths: [...widths] } }, 'are not positive widths totalling at most 16777216')
    check(`identity sign_widths with ${what}: refused before anything is allocated`, r && performance.now() - t0 < 100, `${(performance.now() - t0).toFixed(1)} ms`)
  }
  const L = await import('../src/loader')
  const man = (dir: string): Manifest => JSON.parse(readFileSync(join(root, 'models', dir, 'manifest.json'), 'utf8'))
  const auxOf = (dir: string): ArrayBuffer => {
    const b = readFileSync(join(root, 'models', dir, readdirSync(join(root, 'models', dir)).find((f) => f.endsWith('.aux.bin'))!))
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer
  }
  // the manifest object is left as it was, so a second load from it works (0.30.0 replaced each
  // packed tensor's weight ref with a buffer size, and the second check refused it)
  let unchanged = 0, again = 0, n = 0
  for (const d of readdirSync(join(root, 'models'), { withFileTypes: true }).filter((x) => x.isDirectory()).map((x) => x.name)) {
    const m = man(d), copy = structuredClone(m), aux = auxOf(d)
    const first = L.memoryPlan(m, aux)
    n++
    if (JSON.stringify(m) === JSON.stringify(copy)) unchanged++
    try { if (JSON.stringify(L.memoryPlan(m, aux)) === JSON.stringify(first)) again++ } catch { /* counted as failed */ }
  }
  check(`checkManifest leaves the ${n} committed manifests unchanged`, unchanged === n && n === 12, `${unchanged} of ${n}`)
  check('a second load from the same manifest object plans the same buffers', again === n, `${again} of ${n}`)
  const refused = (what: string, edit: (m: Manifest) => void, re: RegExp, dir = 'bonsai-1.7b-gguf'): void => {
    const m = man(dir)
    edit(m)
    let e = ''
    try { L.checkManifest(m); L.planWeights(m, false); e = 'accepted' } catch (x) { e = (x as Error).message }
    check(`refused: ${what}`, re.test(e), e.slice(0, 100))
  }
  refused('arch.layers 2.5', (m) => { m.arch.layers = 2.5 }, /arch\.layers 2\.5 is not a positive whole number/)
  refused('arch.heads 0', (m) => { m.arch.heads = 0 }, /arch\.heads 0/)
  refused('arch.vocab NaN', (m) => { m.arch.vocab = NaN }, /arch\.vocab NaN/)
  refused('a packed tensor with N -2048', (m) => { m.tensors['layers.0.attn.o_proj'].N = -2048; m.tensors['layers.0.attn.o_proj'].weight!.len *= -1 }, /needs N\/K/)
  refused('no lm_head', (m) => { delete (m.tensors as Record<string, unknown>).lm_head }, /missing the tensor 'lm_head'/)
  refused('a container named after an Object property', (m) => { m.tensors['layers.0.attn.o_proj'].container = 'constructor' }, /unknown container 'constructor'/)
  check('arch.hidden as a numeric string is still read', (() => { const m = man('bonsai-1.7b-gguf'); (m.arch as unknown as Record<string, unknown>).hidden = '2048'; try { L.checkManifest(m); return true } catch { return false } })())
  // ranges are checked where they are read: a NaN offset streamed nothing and the load went on
  {
    const m = man('bonsai-1.7b-gguf')
    m.tensors['layers.0.input_layernorm'].weight!.off = NaN
    L.checkManifest(m)
    const e = String(await errOf(() => L.createWeightLoader(mockDevice([]), m, L.createAuxReader(auxOf('bonsai-1.7b-gguf')).readRef, L.signTables(m, L.createAuxReader(auxOf('bonsai-1.7b-gguf')).readU8), true)))
    check('a dense tensor at offset NaN is refused when it is wired', /byte range NaN \+ 8192 in the data file is not two whole numbers/.test(e), e.slice(0, 100))
  }
  // sizes from 2 GiB: (x + 3) & ~3 is 32-bit (0.30.0: a buffer of 2 GiB + 256 planned as -2 GiB)
  {
    const m = man('bonsai-1.7b-gguf')
    const N = 8388609 // lm_head of 2^31 + 256 sign bytes (an untied head: its own region)
    Object.assign(m.tensors.lm_head, { N, weight: { dtype: 'UINT8', src: 'data', off: 1 << 30, len: N * 16 * 18, shape: [N, 288] } })
    L.checkManifest(m)
    const plan = L.planWeights(m, false)
    const sizes: number[] = []
    L.createWeightLoader(mockDevice(sizes), m, L.createAuxReader(auxOf('bonsai-1.7b-gguf')).readRef, L.signTables(m, L.createAuxReader(auxOf('bonsai-1.7b-gguf')).readU8), false)
    check('a 2 GiB + 256 byte buffer is planned and created at its size', plan.needBind === 2 ** 31 + 256 && sizes.includes(2 ** 31 + 256) && sizes.every((x) => x > 0), `needBind ${plan.needBind}`)
    check('pad4 == (x + 3) & ~3 below 2 GiB, and correct above', [0, 1, 2, 3, 4, 5, 1023, 2 ** 31 - 5, 2 ** 31 - 4].every((x) => L.pad4(x) === ((x + 3) & ~3)) && L.pad4(2 ** 31 - 3) === 2 ** 31 && L.pad4(3 * 2 ** 30 + 1) === 3 * 2 ** 30 + 4)
  }
  // a dense tensor in the aux file: its own bytes (0.30.0 read a 4-byte type at an unaligned
  // offset from the start of a copy, and BFLOAT16 not at all)
  {
    const m = man('bonsai-1.7b-gguf')
    const base = auxOf('bonsai-1.7b-gguf')
    const aux = new Uint8Array(base.byteLength + 64)
    aux.set(new Uint8Array(base))
    for (let i = 0; i < 64; i++) aux[base.byteLength + i] = (i * 29 + 5) & 255
    const at = base.byteLength + 2 // unaligned
    m.tensors['layers.0.input_layernorm'].weight = { dtype: 'FLOAT', src: 'aux', off: at, len: 16 }
    m.tensors['layers.0.post_attention_layernorm'].weight = { dtype: 'BFLOAT16', src: 'aux', off: at + 16, len: 8 }
    L.checkManifest(m)
    const writes: number[][] = []
    const dev = mockDevice([], writes)
    const r = L.createAuxReader(aux.buffer as ArrayBuffer)
    let e = ''
    try { L.createWeightLoader(dev, m, r.readRef, L.signTables(m, r.readU8), true) } catch (x) { e = (x as Error).message }
    const want = [...aux.subarray(at, at + 16)]
    const wantBf = [...aux.subarray(at + 16, at + 24)].flatMap((v, i) => (i % 2 === 0 ? [0, 0, v] : [v]))
    check('an f32 tensor at an unaligned aux offset streams its own bytes', !e && writes.some((w) => w.join() === want.join()), e)
    check('a BFLOAT16 tensor in the aux file is widened like a data-file one', !e && writes.some((w) => w.join() === wantBf.join()), e)
  }
  // YaRN with equal ramp bounds (no published model: their bounds are 17/34, 15/30, 20/37)
  {
    const A = { head_dim: 128, rope: { rope_theta: 10000, rope_type: 'yarn', factor: 4, original_max_position_embeddings: 1809557 } }
    const [cos, sin] = L.synthRope(A, 4)
    const mscale = Math.fround(0.1 * Math.log(4) + 1)
    check('YaRN with lo === hi: no NaN, the boundary dimension keeps its frequency', !cos.some(Number.isNaN) && !sin.some(Number.isNaN) && cos[64 + 63] === Math.fround(Math.cos(1 / 10000 ** (126 / 128)) * mscale))
  }
})()

console.log(failures === 0 ? 'ALL GGUF CHECKS PASSED' : `${failures} GGUF CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
