// One vision file against the numpy reference, without its language model: for the towers whose
// models do not fit this machine (the 9B and 27B files: 27 blocks of width 1152, with `ffn_down`
// stored as F16), and for any new vision file.
//
//   node scripts/verify-vision-tower.mjs <mmproj.gguf> [picture.png ...] [--kernels]
//
// Default pictures: test-fixtures/vision/shapes-640x480.png and chart-500x333.png (the second is
// resized). Per picture: the pixels the tower sees == Pillow's, the embeddings vs
// tools/reference-vision.py (relative error), the time, the longest GPU submission, the same
// bits when encoded again and under another time budget (other block cuts), and a hash of the
// rows (to compare browsers). --kernels also encodes with every linear kernel (vit_linear,
// vit_lintq, vit_lintq16 where the device has shader-f16) and asks for the same bits.
// Needs python3 with numpy and pillow, and system Chrome + WebGPU (BROWSER=safari or firefox for those).
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, statSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { REPO, browserName, blankPage, runInBrowser, serveRepo } from './lib/harness.mjs'

const file = process.argv[2] && resolve(process.argv[2])
if (!file || !existsSync(file)) { console.log('usage: node scripts/verify-vision-tower.mjs <mmproj.gguf> [picture.png ...]'); process.exit(2) }
if (!existsSync(join(REPO, 'dist', 'vision.js'))) { console.log('build first: npm run build'); process.exit(1) }
const kernels = process.argv.includes('--kernels')
const picArgs = process.argv.slice(3).filter((a) => a !== '--kernels')
const pics = (picArgs.length ? picArgs : ['shapes-640x480.png', 'chart-500x333.png'].map((n) => join(REPO, 'test-fixtures', 'vision', n))).map((p) => resolve(p))
const cache = join(REPO, 'test-fixtures', '.vision-live')
mkdirSync(cache, { recursive: true })
const stem = basename(file).replace(/\.gguf$/, '')
let proj = 0
for (const p of pics) {
  const pre = join(cache, `${stem}--${basename(p).replace(/\.\w+$/, '')}`)
  if (!(existsSync(`${pre}.emb`) && [p, file, join(REPO, 'tools', 'vision_numpy.py')].every((d) => statSync(`${pre}.emb`).mtimeMs >= statSync(d).mtimeMs))) {
    console.log(`numpy: ${basename(p)} ...`)
    execFileSync('python3', [join(REPO, 'tools', 'reference-vision.py'), file, p, pre], { stdio: ['ignore', 'ignore', 'inherit'] })
  }
}

async function inPage({ url, pics, kernels }) {
  const { createVision } = await import('/dist/vision.js')
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  // shader-f16 where the adapter has it, as the engine asks for it
  const f16 = adapter.features.has('shader-f16')
  const device = await adapter.requestDevice({ requiredFeatures: f16 ? ['shader-f16'] : [], requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage) } })
  let lost = null
  device.lost.then((i) => { lost = i.message || i.reason })
  // the row width comes from the file: ask for a wrong one first and read it from the refusal
  const host = { device, visionHost: { hidden: 0, mmprojUrl: url, ok: true } }
  const probe = await createVision(host).then(() => '', (e) => String(e.message))
  host.visionHost.hidden = Number(/projects to (\d+) values/.exec(probe)?.[1] ?? 0)
  if (!host.visionHost.hidden) return { err: `could not read the row width: ${probe}` }
  const t0 = performance.now()
  const vision = await createVision(host)
  const out = { ua: navigator.userAgent.replace(/.*(Chrome|Version)\/(\d+[.\d]*).*/, '$1 $2'), loadMs: performance.now() - t0, info: vision.info, f16, pics: [] }
  const bin = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer())
  const bits = (a) => { let h = 2166136261; const u = new Uint32Array(a.buffer, a.byteOffset, a.length); for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619) >>> 0; return h }
  globalThis.__VIT_KEEP_RGB = true
  for (const p of pics) {
    const blob = await (await fetch(p.url)).blob()
    globalThis.__VIT_LOG = []
    const e = await vision.encode(blob)
    const slow1 = Math.max(...globalThis.__VIT_LOG)
    const rgb = globalThis.__VIT_RGB, want = await bin(p.ref + '.rgb')
    let off = 0
    for (let i = 0; i < rgb.data.length; i++) if (rgb.data[i] !== want[8 + i]) off++
    const e2 = await vision.encode(blob)
    globalThis.__VIT_BUDGET_MS = 150 // other block cuts
    const e3 = await vision.encode(blob)
    delete globalThis.__VIT_BUDGET_MS
    const lin = {}
    if (kernels) {
      for (const k of ['vit_linear', 'vit_lintq', ...(f16 ? ['vit_lintq16'] : [])]) {
        globalThis.__VIT_LINEAR = k
        lin[k] = bits((await vision.encode(blob)).rows) === bits(e.rows)
      }
      delete globalThis.__VIT_LINEAR
    }
    const gold = new Float32Array((await bin(p.ref + '.emb')).buffer.slice(8))
    let d2 = 0, n2 = 0, mx = 0
    for (let i = 0; i < gold.length; i++) { d2 += (e.rows[i] - gold[i]) ** 2; n2 += gold[i] ** 2; mx = Math.max(mx, Math.abs(e.rows[i] - gold[i])) }
    out.pics.push({ name: p.name, size: [e.width, e.height], grid: e.grid, tokens: e.tokens, pixelsOff: off, len: e.rows.length === gold.length, rel: Math.sqrt(d2 / n2), max: mx, hash: bits(e.rows).toString(16).padStart(8, '0'), again: bits(e.rows) === bits(e2.rows), cuts: bits(e.rows) === bits(e3.rows), lin, ms: e2.ms, firstMs: e.ms, submits: e2.stats.submits, slowest: Math.max(slow1, e2.stats.slowestMs) })
  }
  out.lost = lost
  out.ok = true
  return out
}

const srv = await serveRepo({ pages: { '/': blankPage('vision gate') }, mounts: { '/tower/': dirname(file) + '/', '/px/': cache + '/', ...Object.fromEntries(pics.map((p, k) => [`/pic${k}/`, dirname(p) + '/'])) }, range: true })
const out = await runInBrowser(srv, inPage, { url: `/tower/${basename(file)}`, kernels, pics: pics.map((p, k) => ({ name: basename(p), url: `/pic${k}/${basename(p)}`, ref: `/px/${stem}--${basename(p).replace(/\.\w+$/, '')}` })) })
srv.close()
if (!out?.ok) { console.log('ERROR:', out?.err ?? 'no result'); process.exit(1) }
let fail = 0
const check = (name, ok, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`); if (!ok) fail++ }
const i = out.info
console.log(`${out.ua}: ${basename(file)}: ${i.blocks} blocks x ${i.C}, ${i.heads} heads, ffn ${i.ffn}, rows of ${i.proj}; loaded in ${(out.loadMs / 1000).toFixed(1)} s, ${(i.gpuBytes / 1048576).toFixed(0)} MB on the GPU; shader-f16 ${out.f16 ? 'on' : 'off'}`)
for (const p of out.pics) {
  console.log(`${p.name}: ${p.size.join('x')}, ${p.grid.join('x')} = ${p.tokens} tokens, ${(p.ms / 1000).toFixed(2)} s (first ${(p.firstMs / 1000).toFixed(2)} s), ${p.submits} submissions, longest ${Math.round(p.slowest)} ms, rows hash ${p.hash}`)
  check('pixels == Pillow', p.pixelsOff === 0, p.pixelsOff ? `${p.pixelsOff} values differ` : '')
  check('embeddings == numpy', p.len && p.rel < 5e-4, `rel ${p.rel.toExponential(2)} max|d| ${p.max.toExponential(2)}`)
  check('longest submission under 2 s', p.slowest < 2000)
  check('the same bits when encoded again, and under another time budget', p.again && p.cuts)
  if (kernels) check(`${Object.keys(p.lin).join(', ')} give the same bits`, Object.values(p.lin).every(Boolean), JSON.stringify(p.lin))
}
check('no GPU device loss', !out.lost, out.lost ?? '')
console.log(fail ? `\nTOWER CHECK (${browserName()}): ${fail} FAILED` : `\nTOWER CHECK PASS (${browserName()})`)
process.exit(fail ? 1 : 0)
