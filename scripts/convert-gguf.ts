// Write a bitgpu model (manifest.json + the aux LUT file) for a 1-bit Q1_0 GGUF.
//
//   npm run convert:gguf -- --gguf <file.gguf | https://.../file.gguf> [--out <dir>] [--aux-name <name>.aux.bin] [--mmproj <file>] [--no-check]
//
// --mmproj names the model's vision file (next to the weights file) in the manifest, so that
// bitgpu/vision's createVision(engine) finds it; nothing else reads the entry.
//
// The manifest is built by src/gguf.ts - the same code `fromGguf()` runs in the browser - so
// there is one definition of how a GGUF maps to a manifest. This script only reads the header,
// serializes the result (scripts/manifest-json.ts) and writes the two small files; the GGUF
// itself stays the data file, streamed byte for byte from wherever it is hosted.
//
// Run it when you want committed or CDN-hosted manifest files, or fixtures for the GPU gate
// (tools/reference.py reads the manifest it writes). For plain consumption no offline step is
// needed: pass `await fromGguf(url)` to createEngine.
//
// A URL is read with HTTP ranges: only the header is transferred (a few MB), never the weights.
// With a local file the first weight row is also read back and checked (see selfCheck).
import { closeSync, fstatSync, mkdirSync, openSync, readSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { fromGguf } from '../src/gguf'
import type { Manifest } from '../src/types'
import { manifestJson } from './manifest-json'

const args = process.argv.slice(2)
const opt = (name: string): string | undefined => {
  const i = args.indexOf(name)
  return i >= 0 ? args[i + 1] : undefined
}
const src = opt('--gguf') ?? ''
if (!src) {
  console.error('usage: npm run convert:gguf -- --gguf <file.gguf | url> [--out <dir>] [--aux-name <name>.aux.bin] [--mmproj <file>] [--no-check]')
  process.exit(2)
}
const isUrl = /^https?:\/\//.test(src)
const out = opt('--out') ?? (isUrl ? '.' : dirname(src) || '.')

/** Read `len` bytes at `off` of a local file (short at end of file, like an HTTP range). */
function readAt(path: string, off: number, len: number): Uint8Array {
  const fd = openSync(path, 'r')
  try {
    const take = Math.min(len, Math.max(fstatSync(fd).size - off, 0))
    const buf = new Uint8Array(take)
    readSync(fd, buf, 0, take, off)
    return buf
  } finally {
    closeSync(fd)
  }
}

/** Layout check on real weight bytes: the first row of the first 1-bit tensor must decode, by
 *  the manifest's own offsets, to finite non-zero block scales with both signs present. A
 *  manifest that points at the wrong bytes (an offset or dimension slip) fails here instead of
 *  producing a model that loads and generates garbage. */
function selfCheck(path: string, manifest: Manifest): void {
  const [name, t] = Object.entries(manifest.tensors).find(([, v]) => v.kind === 'binary')!
  const K = t.K!
  const row = readAt(path, t.weight!.off, (K / 128) * 18)
  if (row.length !== (K / 128) * 18) throw new Error(`self-check: ${name} row is past the end of the file (truncated GGUF?)`)
  const f16 = new Float16Array(1)
  const raw = new Uint16Array(f16.buffer)
  let ones = 0
  for (let b = 0; b < K / 128; b++) {
    raw[0] = row[b * 18] | (row[b * 18 + 1] << 8)
    if (!Number.isFinite(f16[0]) || f16[0] === 0) throw new Error(`self-check: ${name} block ${b} has scale ${f16[0]}; the file does not match Q1_0 at the manifest's offsets`)
    for (let i = 2; i < 18; i++) for (let v = row[b * 18 + i]; v; v &= v - 1) ones++
  }
  if (ones === 0 || ones === K) throw new Error(`self-check: ${name} row 0 has a single sign for all ${K} weights; the file does not match Q1_0 at the manifest's offsets`)
  console.log(`self-check (${name} row 0, read back through the manifest): ${K} weights, ${K / 128} finite non-zero scales, ${ones} positive OK`)
}

const { manifest, aux } = await fromGguf(src, { mmproj: opt('--mmproj'), ...(isUrl ? {} : { fetchRange: async (_url: string, off: number, len: number) => readAt(src, off, len).buffer as ArrayBuffer }) })
// fromGguf names the data file after the URL's last path segment; for a local path that is the
// file's basename, which is what the manifest should carry.
manifest.data_file = basename(isUrl ? new URL(src).pathname : src)
manifest.aux_file = opt('--aux-name') ?? `${manifest.data_file.replace(/\.gguf$/i, '')}.aux.bin`

mkdirSync(out, { recursive: true })
writeFileSync(join(out, manifest.aux_file), aux)
writeFileSync(join(out, 'manifest.json'), manifestJson(manifest))
const kinds: Record<string, number> = {}
for (const t of Object.values(manifest.tensors)) kinds[String(t.kind)] = (kinds[String(t.kind)] ?? 0) + 1
console.log(`${join(out, 'manifest.json')}: ${Object.keys(manifest.tensors).length} tensors (${manifest.arch.model_type}, ${manifest.arch.tie_word_embeddings ? 'tied' : 'untied'} lm_head) | ${manifest.aux_file}: ${aux.length} B`)
console.log('tensor kinds:', kinds, '| rope:', manifest.arch.rope, '| max_positions:', manifest.arch.max_positions)
if (isUrl) console.log('self-check skipped: only the header of a URL is read')
else if (!args.includes('--no-check')) selfCheck(src, manifest)
