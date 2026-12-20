// Per-kernel WebGPU validation, headless. Isolates each kernel before the end-to-end gate.
//
// 1. Oracle cases: the Qwen3.5 hybrid kernels and the Ternary-Bonsai-2 kernels (ternary matmul
//    family at both scale-group sizes, embedding gather, Hadamard rotation passes, dense f32
//    matmul, value-head regroup) run against numpy-oracle cases
//    (tools/gen-kernel-cases.py -> .kernel-cases/*.json); reports max|Δ| / cosine vs expected.
// 2. Generated variants: every kernel scripts/gen-shaders.ts generates from a base kernel
//    (shaders/.generated/, the _kv16 and _af16 families) runs on the same random inputs as its
//    base. A variant that only changes how a buffer is STORED must reproduce the base exactly on
//    the f16-rounded values; one that computes in f16 must stay within f16 rounding of it.
// 3. WebKit's unrolled kernels (src/unroll.ts, the list WEBKIT_UNROLL in src/pipelines.ts): every
//    listed kernel, specialized as the engine does it on WebKit, must compile and reproduce its
//    source form bit for bit - on the oracle cases of its shader, on a random-input pair, or as
//    the 'unrolled' form of the decode attention chain. A listed kernel with no comparison fails.
//    One exception by GPU vendor: the unrolled deltanet_scan is bit for bit only on Apple GPUs (the
//    only ones WebKit runs on); elsewhere it is held to the oracle tolerance.
// Binding convention (matches bitgpu shaders): 0 = Params uniform, 1..k = input storage (read),
// k+1 = output storage (read_write). Needs system Chrome + WebGPU (a LOCAL gate, like verify:headless).
//   python tools/gen-kernel-cases.py && node scripts/verify-kernels.mjs   (== npm run test:kernels)
import { readFileSync, readdirSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, launchChrome, serveRepo } from './lib/harness.mjs'
import { stripTypeScriptTypes } from 'node:module'

// the specializer, from its TypeScript source: as a module here and as text for the page
const unrollJs = stripTypeScriptTypes(readFileSync(join(REPO, 'src', 'unroll.ts'), 'utf8'))
const unrollUrl = 'data:text/javascript,' + encodeURIComponent(unrollJs)
const { specialize } = await import(unrollUrl)
// the kernel list, read from the source (the engine module needs a browser)
const UNROLL = (() => {
  const body = /export const WEBKIT_UNROLL[^=]*=\s*\{([\s\S]*?)\n\}/.exec(readFileSync(join(REPO, 'src', 'pipelines.ts'), 'utf8'))
  if (!body) throw new Error('WEBKIT_UNROLL not found in src/pipelines.ts')
  return new Function(`return {${body[1].replace(/\/\/[^\n]*/g, '')}}`)()
})()
const planOf = (name, consts) => (typeof UNROLL[name] === 'function' ? UNROLL[name](consts) : UNROLL[name])
const unrollSeen = new Map(Object.keys(UNROLL).map((k) => [k, 0]))
const casesDir = process.argv[2] || join(REPO, '.kernel-cases')
if (!existsSync(casesDir)) { console.log(`no cases dir ${casesDir} (run: python tools/gen-kernel-cases.py)`); process.exit(1) }

const paramBytes = (fields) => {
  const buf = new ArrayBuffer(Math.max(Math.ceil(fields.length / 4) * 16, 16))
  const dv = new DataView(buf)
  fields.forEach((f, i) => (f[0] === 'f' ? dv.setFloat32(i * 4, f[1], true) : dv.setUint32(i * 4, f[1] >>> 0, true)))
  return Array.from(new Uint8Array(buf))
}

// runs entirely in the page (WebGPU context)
const runKernel = async ({ src, pbytes, inputs, outLen, outLen2, outs, sg, dispatch, overrides, quant }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) return { err: 'no adapter' }
  // a subgroup kernel needs workgroup_size == the device's (uniform) subgroup size
  const info = adapter.info ?? {}
  const sgSize = info.subgroupMaxSize ?? 32
  if (sg && (!adapter.features.has('subgroups') || (info.subgroupMinSize ?? sgSize) !== sgSize)) return { skip: 'no uniform subgroups' }
  const device = await adapter.requestDevice(sg ? { requiredFeatures: ['subgroups'] } : undefined)
  device.pushErrorScope('validation')
  device.pushErrorScope('out-of-memory')
  const U = GPUBufferUsage
  let pipeline
  try {
    const module = device.createShaderModule({ code: src })
    const info = await module.getCompilationInfo()
    const errs = info.messages.filter((m) => m.type === 'error')
    if (errs.length) return { err: 'compile: ' + errs.map((m) => `${m.lineNum}:${m.message}`).join(' | ') }
    pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main', constants: { ...(overrides || {}), ...(sg ? { SG: sgSize } : {}) } } })
  } catch (e) {
    return { err: 'pipeline: ' + String(e) }
  }
  const pbuf = device.createBuffer({ size: Math.max(pbytes.length, 16), usage: U.UNIFORM | U.COPY_DST })
  device.queue.writeBuffer(pbuf, 0, new Uint8Array(pbytes))
  const ibufs = inputs.map((arr) => {
    const a = Array.isArray(arr) ? new Float32Array(arr) : new Uint32Array(arr.u32) // floats, or packed u32 (weights, ids)
    const b = device.createBuffer({ size: Math.max(a.byteLength, 4), usage: U.STORAGE | U.COPY_DST })
    device.queue.writeBuffer(b, 0, a)
    return b
  })
  // outputs: `outs` = every output, all compared (concatenated); otherwise the first output of
  // outLen, plus an optional secondary one (e.g. the DeltaNet state) that is bound, not compared
  const lens = outs ?? [outLen]
  const obufs = lens.map((n) => device.createBuffer({ size: Math.max(n, 1) * 4, usage: U.STORAGE | U.COPY_SRC }))
  const entries = [{ binding: 0, resource: { buffer: pbuf } }]
  ibufs.forEach((b, i) => entries.push({ binding: i + 1, resource: { buffer: b } }))
  obufs.forEach((b, i) => entries.push({ binding: ibufs.length + 1 + i, resource: { buffer: b } }))
  if (outLen2) entries.push({ binding: ibufs.length + 2, resource: { buffer: device.createBuffer({ size: outLen2 * 4, usage: U.STORAGE }) } })
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries })
  const enc = device.createCommandEncoder()
  const pass = enc.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bg)
  pass.dispatchWorkgroups(dispatch[0], dispatch[1] || 1, dispatch[2] || 1)
  pass.end()
  const rbs = obufs.map((b, i) => {
    const rb = device.createBuffer({ size: Math.max(lens[i], 1) * 4, usage: U.MAP_READ | U.COPY_DST })
    enc.copyBufferToBuffer(b, 0, rb, 0, Math.max(lens[i], 1) * 4)
    return rb
  })
  device.queue.submit([enc.finish()])
  const out = []
  for (let i = 0; i < rbs.length; i++) {
    await rbs[i].mapAsync(GPUMapMode.READ)
    const bytes = rbs[i].getMappedRange().slice(0)
    if (quant && i === rbs.length - 1) {
      // int8 bit planes -> the float values they stand for, plus what the kernel must guarantee:
      // per 32-element unit the scale is max|v| / QM, so some element has |q| = QM (or all are 0)
      const u = new Uint32Array(bytes), f = new Float32Array(bytes)
      const STR = quant.mb + 2 + (quant.magp ?? 0), QM = (1 << quant.mb) - 1
      let peak = true, sums = true
      for (let unit = 0; unit < (lens[i] / (STR * 4)) * 4; unit++) {
        const o = (unit >> 2) * STR * 4 + (unit & 3)
        let top = 0, sum = 0
        for (let e = 0; e < 32; e++) {
          let q = 0
          for (let m = 0; m < quant.mb; m++) q = q * 2 + ((u[o + (m + 1) * 4] >>> e) & 1)
          top = Math.max(top, q)
          sum += q
          out.push(((u[o] >>> e) & 1 ? -q : q) * f[o + (quant.mb + 1) * 4])
        }
        if (top !== QM && top !== 0) peak = false
        if (quant.magp && u[o + (quant.mb + 2) * 4] !== sum) sums = false
      }
      if (!sums) return { err: 'a stored unit sum of |q| does not match its planes' }
      if (!peak) return { err: 'a quantized unit does not use its full range (scale is not max|v| / QM)' }
      continue
    }
    out.push(...new Float32Array(bytes, 0, lens[i]))
  }
  const oom = await device.popErrorScope()
  const val = await device.popErrorScope()
  return { out, err: (val && val.message) || (oom && oom.message) || null }
}

const files = readdirSync(casesDir).filter((f) => f.endsWith('.json'))
if (!files.length) { console.log('no cases (run tools/gen-kernel-cases.py first)'); process.exit(1) }

// WebGPU needs a secure context (localhost qualifies); serve a blank page.
const server = await serveRepo({ pages: { '/': blankPage('kh') } })
const port = server.port
const browser = await launchChrome()
let fails = 0
const outByName = new Map() // sameAs: outputs that must be bit-identical between two cases
const sameAs = []
let rowsChecked = 0
let unrollBad = 0
try {
  const page = await browser.newPage()
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()) })
  await page.goto(`http://127.0.0.1:${port}/`)
  await page.waitForFunction(() => !!navigator.gpu, { timeout: 10000 })
  // The unrolled deltanet_scan is compiled only under WebKit, so only on Apple GPUs. There it must be
  // the loop form bit for bit. Another vendor's compiler may contract its written-out sums
  // differently (NVIDIA on Vulkan: the last bit of about 3% of the values), so there it is held to
  // the oracle tolerance of the loop form instead. The loop form, the one that ships outside WebKit,
  // stays bit-identical to its 0.31.0 form on every adapter (sameAs, below).
  const appleGpu = (await page.evaluate(async () => (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }))?.info?.vendor ?? '')) === 'apple'
  let scanTol = 0
  for (const f of files.sort()) {
    const c = JSON.parse(readFileSync(join(casesDir, f), 'utf8'))
    const src = readFileSync(join(REPO, 'shaders', c.shader), 'utf8')
    const { out, err, skip } = await page.evaluate(runKernel, {
      src, pbytes: paramBytes(c.params), inputs: c.inputs, outLen: c.outLen, outLen2: c.outLen2, outs: c.outs, sg: c.sg, dispatch: c.dispatch, overrides: c.overrides, quant: c.quant,
    })
    if (skip) { console.log(`  [SKIP] ${c.name.padEnd(22)} ${skip} on this adapter`); continue }
    if (err || !out) { console.log(`  [FAIL] ${c.name}: ${err}`); fails++; continue }
    const kname = c.shader.replace(/\.wgsl$/, '')
    if (UNROLL[kname]) {
      // the unrolled form on the same inputs: bit for bit the source form's output
      const sp = specialize(src, c.overrides ?? {}, planOf(kname, c.overrides ?? {}))
      const u = await page.evaluate(runKernel, { src: sp.code, pbytes: paramBytes(c.params), inputs: c.inputs, outLen: c.outLen, outLen2: c.outLen2, outs: c.outs, sg: c.sg, dispatch: c.dispatch, overrides: sp.constants, quant: c.quant })
      const diff = u.err || !u.out ? -1 : u.out.length !== out.length ? -2 : u.out.reduce((n, v, i) => n + (Object.is(v, out[i]) ? 0 : 1), 0)
      unrollSeen.set(kname, unrollSeen.get(kname) + 1)
      let tolOk = false
      if (diff > 0 && kname === 'deltanet_scan' && !appleGpu) {
        let m = 0, d = 0, x = 0, y = 0
        for (let i = 0; i < c.expected.length; i++) { m = Math.max(m, Math.abs(u.out[i] - c.expected[i])); d += u.out[i] * c.expected[i]; x += u.out[i] * u.out[i]; y += c.expected[i] * c.expected[i] }
        const cs = d / (Math.sqrt(x) * Math.sqrt(y) + 1e-9)
        tolOk = m < 2e-3 && cs > 0.99999
        if (tolOk) { scanTol++; console.log(`  [PASS] ${c.name} unrolled: not an Apple GPU, ${diff} of ${out.length} values differ from the source form; against the oracle max|Δ|=${m.toExponential(2)} cos=${cs.toFixed(6)}`) }
      }
      if (diff !== 0 && !tolOk) { console.log(`  [FAIL] ${c.name} unrolled: ${diff === -1 ? u.err : diff === -2 ? 'output size differs' : `${diff} of ${out.length} values differ from the source form`}`); fails++; unrollBad++ }
    }
    outByName.set(c.name, new Float32Array(out))
    if (c.sameAs) sameAs.push([c.name, c.sameAs])
    if (c.rowsSame) {
      // matmul_pop_rows: a row of its first output = matmul_pop on that row alone, bit for bit
      const o32 = new Float32Array(out)
      for (const [m, ref] of Object.entries(c.rowsSame.rows)) {
        const r = outByName.get(ref)
        let bad = !r
        for (let i = 0; r && i < c.rowsSame.n; i++) if (!Object.is(o32[m * c.rowsSame.n + i], r[i])) bad = true
        rowsChecked++
        if (bad) { console.log(`  [FAIL] ${c.name}: row ${m} differs from ${ref}`); fails++ }
      }
    }
    let mad = 0, dot = 0, na = 0, nb = 0
    for (let i = 0; i < c.expected.length; i++) {
      mad = Math.max(mad, Math.abs(out[i] - c.expected[i]))
      dot += out[i] * c.expected[i]; na += out[i] * out[i]; nb += c.expected[i] * c.expected[i]
    }
    const cos = dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9)
    // exact: integer-valued results that must match bit for bit. quant: int8 bit planes, each
    // value within half a quantization step of the float result (a step is at most max|v| / QM
    // of its unit; bounded here by the largest expected magnitude)
    let ok = mad < 2e-3 && cos > 0.99999
    if (c.exact) ok = mad === 0
    if (c.quant) {
      let peak = 0
      for (const v of c.expected) peak = Math.max(peak, Math.abs(v))
      ok = mad <= (0.5 * peak) / ((1 << c.quant.mb) - 1) + 1e-5 && cos > 0.9995
    }
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${c.name.padEnd(22)} max|Δ|=${mad.toExponential(2)} cos=${cos.toFixed(6)} (n=${c.expected.length})${c.exact ? ' exact' : ''}`)
    if (!ok) fails++
  }
  // cases that must give another case's output bit for bit: the integer decode kernel at every
  // shape, the DeltaNet scan built for its head dim against the form that read it from the
  // uniform, the rotation's quantizer against its one-thread-per-unit form
  let sameBad = 0
  for (const [name, ref] of sameAs) {
    const a = outByName.get(name), b = outByName.get(ref)
    const ua = a && new Uint32Array(a.buffer), ub = b && new Uint32Array(b.buffer)
    if (!a || !b || ua.length !== ub.length || ua.some((v, i) => v !== ub[i])) { console.log(`  [FAIL] ${name}: not bit-identical to ${ref}`); sameBad++ }
  }
  { const n = [...unrollSeen].filter(([, v]) => v > 0); console.log(`  [${unrollBad ? 'FAIL' : 'PASS'}] unrolled (WebKit) form bit-identical to the source form on every oracle case of: ${n.map(([k, v]) => `${k} (${v})`).join(', ')}${scanTol ? `; except ${scanTol} deltanet_scan case(s) held to the oracle tolerance (not an Apple GPU)` : ''}`) }
  if (rowsChecked) console.log(`  [INFO] matmul_pop_rows: ${rowsChecked} rows compared bit for bit with matmul_pop on the row alone`)
  if (sameAs.length) {
    const scan = sameAs.filter(([n]) => n.startsWith('deltanet_scan')), unitq = sameAs.filter(([n]) => n.startsWith('hadamard_wg_unitq')), pop = sameAs.length - scan.length - unitq.length
    if (pop) console.log(`  [${sameBad ? 'FAIL' : 'PASS'}] matmul_pop: ${pop} shape cases bit-identical to the first shape of their inputs`)
    if (scan.length) console.log(`  [${sameBad ? 'FAIL' : 'PASS'}] deltanet_scan built for its head dim bit-identical to the form reading it from the uniform: ${scan.map(([n, r]) => `${r} = ${n}`).join(', ')}`)
    if (unitq.length) console.log(`  [${sameBad ? 'FAIL' : 'PASS'}] hadamard_wg quantizing a word per thread bit-identical to one thread per unit: ${unitq.map(([, r]) => r).join(', ')}`)
  }
  fails += sameBad
} catch (e) {
  await browser.close()
  server.close()
  throw e
}

// ── generated variants vs their base kernel ────────────────────────────────────────────────
// Buffer kinds: 'f32' / 'u32' are the same bytes for both kernels. 't' is a buffer of the
// family's alias type: the variant gets f16 values, the base gets the SAME values widened to
// f32 (so a kernel that only stores narrower sees identical numbers). 'f16u32' is packed f16
// weight scales. Output checks: 'exact' = bitwise equal f32; 'round' = the variant's f16 output
// is the base's f32 output rounded to f16 (at most 1 ulp apart: WGSL leaves the rounding
// direction to the implementation); 'close' = the kernel computes its dots in f16, so the output
// (f32, or f16 for a 't' output) is held to cosine and max-error bounds against the base.
const S_ = 3, H_ = 4, KVH = 2, D_ = 128, POS0 = 5, LTOT = S_ + POS0
const attn = (roll) => ({
  params: [['u', S_], ['u', H_], ['u', KVH], ['u', D_], ['u', POS0], ['u', LTOT]],
  ins: [['f32', S_ * H_ * D_], ['t', LTOT * KVH * D_], ['t', LTOT * KVH * D_], ...(roll ? [['f32', LTOT * (D_ / 2)], ['f32', LTOT * (D_ / 2)]] : [])],
  outs: [['f32', S_ * H_ * D_, 'exact']],
  dispatch: [S_ * H_, 1],
})
const K_ = 1024, NB = K_ / 128
const VARIANT_CASES = {
  copy_kv16: { params: [['u', 1000], ['u', 24], ['u', 0], ['u', 0]], ins: [['f32', 1000]], outs: [['t', 1024, 'round']], dispatch: [16, 1] },
  rmsnorm_rope_sg_kv16: { sg: true, params: [['u', 4], ['u', D_], ['f', 1e-6], ['u', 256], ['u', D_], ['u', 0]], ins: [['f32', 4 * D_], ['f32', D_], ['f32', D_], ['f32', D_]], outs: [['t', 256 + 4 * D_, 'round']], dispatch: [4, 1] },
  attention_sg_kv16: { sg: true, ...attn(false) },
  attention_sg_kv16_roll: { sg: true, ...attn(true) },
  attention_wg_kv16: attn(false),
  attention_wg_kv16_roll: attn(true),
  // G = 1 (the default): one query head per kv head, so H = KV here
  attn1_scores_kv16: { params: [['u', KVH], ['u', KVH], ['u', D_], ['u', LTOT], ['f', 1 / Math.sqrt(D_)], ['u', 0], ['u', 0], ['u', 0]], ins: [['f32', KVH * D_], ['t', LTOT * KVH * D_], ['f32', LTOT * (D_ / 2)], ['f32', LTOT * (D_ / 2)]], outs: [['f32', KVH * LTOT, 'exact']], dispatch: [Math.ceil((KVH * LTOT) / 64), 1] },
  attn1_scores_sg_kv16: { sg: true, params: [['u', KVH], ['u', KVH], ['u', D_], ['u', LTOT], ['f', 1 / Math.sqrt(D_)], ['u', 0], ['u', 0], ['u', 0]], ins: [['f32', KVH * D_], ['t', LTOT * KVH * D_], ['f32', LTOT * (D_ / 2)], ['f32', LTOT * (D_ / 2)]], outs: [['f32', KVH * LTOT, 'exact']], dispatch: [KVH * Math.ceil(LTOT / 8), 1] },
  // defaults: one subgroup, one lane (needs D_ / 4 == the subgroup size, as the sg cases above)
  attn1_flash_kv16: { sg: true, params: [['u', KVH], ['u', KVH], ['u', D_], ['u', LTOT], ['f', 1 / Math.sqrt(D_)], ['u', 0], ['u', 0], ['u', 0]], ins: [['f32', KVH * D_], ['t', LTOT * KVH * D_], ['t', LTOT * KVH * D_], ['f32', LTOT * (D_ / 2)], ['f32', LTOT * (D_ / 2)]], outs: [['f32', Math.ceil(LTOT / 128) * KVH * (D_ + 4), 'unwritten'], ['f32', KVH * D_, 'exact']], dispatch: [KVH * Math.ceil(LTOT / 128), 1] },
  attn1_softmix_kv16: { params: [['u', H_], ['u', KVH], ['u', D_], ['u', LTOT], ['u', 0], ['u', 0], ['u', 0], ['u', 0]], ins: [['f32', H_ * LTOT], ['t', LTOT * KVH * D_]], outs: [['f32', H_ * D_, 'exact']], dispatch: [(H_ * D_) / 4, 1] },
  attn1_mix_kv16: { params: [['u', KVH], ['u', KVH], ['u', D_], ['u', LTOT], ['u', 0], ['u', 0], ['u', 0], ['u', 0]], ins: [['f32', KVH * LTOT], ['t', LTOT * KVH * D_]], outs: [['f32', 2 * KVH * D_, 'exact']], dispatch: [KVH, 1] },
  rmsnorm_sg_af16: { sg: true, params: [['u', 3], ['u', K_], ['f', 1e-6], ['u', 0]], ins: [['f32', 3 * K_], ['f32', K_]], outs: [['t', 3 * K_, 'round']], dispatch: [3, 1] },
  matmul_split_sg_af16: { sg: true, params: [['u', K_], ['u', NB], ['u', 40], ['u', 24], ['u', 24], ['u', 88]], ins: [['t', K_], ['u32', 88 * (K_ / 32)], ['f16u32', 88 * NB]], outs: [['f32', 40, 'close'], ['f32', 24, 'close'], ['f32', 24, 'close']], dispatch: [88, 1] },
  matmul_resid_mr_sg_af16: { sg: true, rows: 4, params: [['u', 90], ['u', K_], ['u', NB], ['u', 23], ['u', 0], ['u', 0]], ins: [['t', K_], ['u32', 90 * (K_ / 32)], ['f16u32', 90 * NB], ['f32', 90]], outs: [['f32', 90, 'close']], dispatch: [23, 1] },
  matmul_swiglu_mr_sg_af16: { sg: true, rows: 4, params: [['u', K_], ['u', NB], ['u', 70], ['u', 18], ['u', 0], ['u', 0]], ins: [['t', K_], ['u32', 140 * (K_ / 32)], ['f16u32', 140 * NB]], outs: [['t', 70, 'close']], dispatch: [18, 1] },
}

// runs entirely in the page: base and variant on the same inputs, returns per-output stats
const runPair = async ({ baseSrc, varSrc, pbytes, ins, outs, dispatch, sg, rows, seed, same, varConsts }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) return { err: 'no adapter' }
  if (!adapter.features.has('shader-f16')) return { skip: 'no shader-f16' }
  const info = adapter.info ?? {}
  const sgSize = info.subgroupMaxSize ?? 32
  if (sg && (!adapter.features.has('subgroups') || (info.subgroupMinSize ?? sgSize) !== sgSize)) return { skip: 'no uniform subgroups' }
  const device = await adapter.requestDevice({ requiredFeatures: sg ? ['shader-f16', 'subgroups'] : ['shader-f16'] })
  let rs = seed >>> 0
  const rnd = () => { rs = (rs + 0x6d2b79f5) >>> 0; let t = rs; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  // one data set, materialized per kernel: [base bytes, variant bytes]
  const data = ins.map(([kind, n]) => {
    if (kind === 'u32') { const u = new Uint32Array(n); for (let i = 0; i < n; i++) u[i] = (rnd() * 4294967296) >>> 0; return [u, u] }
    if (kind === 'f16u32') { const h = new Float16Array(n + (n & 1)); for (let i = 0; i < n; i++) h[i] = 0.02 + rnd() * 0.05; const u = new Uint32Array(h.buffer); return [u, u] }
    const f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = rnd() * 4 - 2
    if (kind === 'f32') return [f, f]
    const h = new Float16Array(f) // 't': the variant's f16 values; the base reads them widened
    const hp = new Uint8Array((h.byteLength + 3) & ~3); hp.set(new Uint8Array(h.buffer))
    return [new Float32Array(h), hp]
  })
  const U = GPUBufferUsage
  const run = async (src, which, given) => {
    device.pushErrorScope('validation')
    const module = device.createShaderModule({ code: src })
    const ci = await module.getCompilationInfo()
    const errs = ci.messages.filter((m) => m.type === 'error')
    if (errs.length) return { err: 'compile: ' + errs.map((m) => `${m.lineNum}:${m.message}`).join(' | ') }
    const constants = {}
    if (sg) constants.SG = sgSize
    if (rows) constants.ROWS = rows
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main', constants: given ?? constants } })
    const pbuf = device.createBuffer({ size: Math.max(pbytes.length, 16), usage: U.UNIFORM | U.COPY_DST })
    device.queue.writeBuffer(pbuf, 0, new Uint8Array(pbytes))
    const entries = [{ binding: 0, resource: { buffer: pbuf } }]
    data.forEach((d, i) => {
      const a = d[which]
      const b = device.createBuffer({ size: Math.max((a.byteLength + 3) & ~3, 4), usage: U.STORAGE | U.COPY_DST })
      device.queue.writeBuffer(b, 0, a)
      entries.push({ binding: i + 1, resource: { buffer: b } })
    })
    const obufs = outs.map(([kind, n], i) => {
      const bytes = (((kind === 't' && which === 1 ? 2 : 4) * n) + 3) & ~3
      const b = device.createBuffer({ size: bytes, usage: U.STORAGE | U.COPY_SRC })
      entries.push({ binding: data.length + 1 + i, resource: { buffer: b } })
      return [b, bytes]
    })
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }))
    pass.dispatchWorkgroups(dispatch[0], dispatch[1] || 1, 1)
    pass.end()
    const rbs = obufs.map(([b, bytes]) => { const rb = device.createBuffer({ size: bytes, usage: U.MAP_READ | U.COPY_DST }); enc.copyBufferToBuffer(b, 0, rb, 0, bytes); return rb })
    device.queue.submit([enc.finish()])
    const res = []
    for (const rb of rbs) { await rb.mapAsync(GPUMapMode.READ); res.push(rb.getMappedRange().slice(0)) }
    const val = await device.popErrorScope()
    return val ? { err: val.message } : { res }
  }
  // same: both kernels read the variant's bytes (an unrolled kernel against its own source form)
  const a = await run(baseSrc, same ? 1 : 0)
  if (a.err) return { err: 'base: ' + a.err }
  const b = await run(varSrc, 1, varConsts)
  if (b.err) return { err: 'variant: ' + b.err }
  const stats = outs.map(([kind, n, check], i) => {
    const base = new Float32Array(a.res[i], 0, n)
    if (check === 'exact' || check === 'unwritten') { // unwritten: a binding this case leaves alone (equal, and all zero)
      const x = new Uint32Array(a.res[i], 0, n), y = new Uint32Array(b.res[i], 0, n)
      let diff = 0, nz = 0
      for (let j = 0; j < n; j++) { if (x[j] !== y[j]) diff++; if (base[j] !== 0) nz++ }
      return { check, ok: diff === 0 && (check === 'unwritten' ? nz === 0 : nz > n / 2), msg: `${diff} of ${n} values differ` }
    }
    if (check === 'round') {
      const want = new Uint16Array(new Float16Array(base).buffer), got = new Uint16Array(b.res[i], 0, n)
      let exact = 0, worst = 0, nz = 0
      for (let j = 0; j < n; j++) { const d = Math.abs(want[j] - got[j]); if (d === 0) exact++; worst = Math.max(worst, d); if (base[j] !== 0) nz++ }
      return { check, ok: worst <= 1 && nz > n / 4, msg: `${exact} of ${n} equal the base rounded to f16, worst ${worst} ulp` }
    }
    const v = kind === 't' ? new Float32Array(new Float16Array(b.res[i], 0, n)) : new Float32Array(b.res[i], 0, n)
    let mad = 0, dot = 0, na = 0, nb = 0
    for (let j = 0; j < n; j++) { mad = Math.max(mad, Math.abs(v[j] - base[j])); dot += v[j] * base[j]; na += v[j] * v[j]; nb += base[j] * base[j] }
    const rms = Math.sqrt(nb / n), cos = dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-30)
    return { check, ok: cos > 0.999999 && mad < 5e-3 * rms && rms > 0, msg: `cos=${cos.toFixed(7)} max|Δ|=${mad.toExponential(2)} (rms ${rms.toExponential(2)})` }
  })
  device.destroy()
  return { stats }
}

const variantDir = join(REPO, 'shaders', '.generated')
if (!existsSync(join(variantDir, 'variants.json'))) { console.log('no shaders/.generated (run: npm run gen:shaders)'); process.exit(1) }
const variants = JSON.parse(readFileSync(join(variantDir, 'variants.json'), 'utf8'))
console.log('\ngenerated variants vs base kernel')
{
  const page = await browser.newPage()
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()) })
  await page.goto(`http://127.0.0.1:${port}/`)
  await page.waitForFunction(() => !!navigator.gpu, { timeout: 10000 })
  let seed = 1
  for (const [name, { base }] of Object.entries(variants)) {
    const c = VARIANT_CASES[name]
    if (!c) { console.log(`  [FAIL] ${name}: generated from ${base} but has no case in VARIANT_CASES`); fails++; continue }
    const r = await page.evaluate(runPair, {
      baseSrc: readFileSync(join(REPO, 'shaders', `${base}.wgsl`), 'utf8'), varSrc: readFileSync(join(variantDir, `${name}.wgsl`), 'utf8'),
      pbytes: paramBytes(c.params), ins: c.ins, outs: c.outs, dispatch: c.dispatch, sg: !!c.sg, rows: c.rows, seed: seed++,
    })
    if (r.skip) { console.log(`  [SKIP] ${name.padEnd(26)} ${r.skip} on this adapter`); continue }
    if (r.err) { console.log(`  [FAIL] ${name}: ${r.err}`); fails++; continue }
    const ok = r.stats.every((x) => x.ok)
    if (!ok) fails++
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name.padEnd(26)} vs ${base}: ${r.stats.map((x) => `${x.check} - ${x.msg}`).join('; ')}`)
  }
  for (const name of Object.keys(VARIANT_CASES)) if (!variants[name]) { console.log(`  [FAIL] ${name}: has a case but is not a generated variant`); fails++ }
  // WebKit's unrolled form of the listed kernels that have no oracle case: against their source
  // form on random inputs, bit for bit
  console.log('\nunrolled (WebKit) kernels vs their source form')
  const pairs = {
    rmsnorm_wg: { params: [['u', 3], ['u', K_], ['f', 1e-6], ['u', 0]], ins: [['f32', 3 * K_], ['f32', K_]], outs: [['f32', 3 * K_, 'exact']], dispatch: [3, 1] },
    attn1_scores_kv16: VARIANT_CASES.attn1_scores_kv16,
    attn1_mix_kv16: VARIANT_CASES.attn1_mix_kv16,
  }
  for (const [name, c] of Object.entries(pairs)) {
    if (!UNROLL[name]) { console.log(`  [FAIL] ${name}: has an unroll case but is not in WEBKIT_UNROLL`); fails++; continue }
    const code = readFileSync(existsSync(join(REPO, 'shaders', `${name}.wgsl`)) ? join(REPO, 'shaders', `${name}.wgsl`) : join(variantDir, `${name}.wgsl`), 'utf8')
    const sp = specialize(code, {}, planOf(name, {}))
    const r = await page.evaluate(runPair, { baseSrc: code, varSrc: sp.code, varConsts: sp.constants, same: true, pbytes: paramBytes(c.params), ins: c.ins, outs: c.outs, dispatch: c.dispatch, sg: false, seed: seed++ })
    unrollSeen.set(name, unrollSeen.get(name) + 1)
    if (r.skip) { console.log(`  [SKIP] ${name.padEnd(26)} ${r.skip} on this adapter`); continue }
    if (r.err) { console.log(`  [FAIL] ${name}: ${r.err}`); fails++; continue }
    const ok = r.stats.every((x) => x.ok) && sp.code !== code
    if (!ok) fails++
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name.padEnd(26)} unrolled: ${r.stats.map((x) => `${x.check} - ${x.msg}`).join('; ')}`)
  }
  await page.close()
}
// 3. Top-K: the topk_scan + topk_merge chain must give, bit for bit, what K rounds of
//    argmax_masked give and what a CPU sort gives (descending value, lowest id first among
//    equals) - on logits with many exact ties (the candidate list overflows: the full-vocabulary
//    path), banned (-inf) entries, chunks that do not divide the vocabulary, a vocabulary with
//    fewer finite logits than K or fewer chunks than K, and K from 1 to 64.
const runTopK = async ({ scanSrc, mergeSrc, roundsSrc, chunksSrc, pickSrc, cases }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  const device = await adapter.requestDevice()
  device.pushErrorScope('validation')
  const U = GPUBufferUsage
  const mk = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
  const pScan = mk(scanSrc), pMerge = mk(mergeSrc), pRounds = mk(roundsSrc), pChunks = mk(chunksSrc), pPick = mk(pickSrc)
  const uni = (a) => { const b = device.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST }); device.queue.writeBuffer(b, 0, new Uint32Array(a)); return b }
  const sto = (n) => device.createBuffer({ size: Math.max(n, 1) * 4, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST })
  const bind = (p, bufs) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) })
  const read = async (b, n) => {
    const rb = device.createBuffer({ size: n * 4, usage: U.MAP_READ | U.COPY_DST })
    const e = device.createCommandEncoder(); e.copyBufferToBuffer(b, 0, rb, 0, n * 4); device.queue.submit([e.finish()])
    await rb.mapAsync(GPUMapMode.READ)
    const out = Array.from(new Uint32Array(rb.getMappedRange().slice(0))); rb.destroy(); return out
  }
  const out = []
  for (const { name, N, K, C, kind, seed, cap } of cases) {
    // logits (deterministic LCG); `ties` draws from 9 distinct values, `bans` sets 30% to -inf,
    // `sparse` leaves only K-3 finite logits
    let s = seed >>> 0
    const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296)
    const lg = new Float32Array(N)
    for (let i = 0; i < N; i++) lg[i] = kind === 'ties' ? Math.floor(rnd() * 9) - 4 : (rnd() - 0.5) * 30
    if (kind === 'bans') for (let i = 0; i < N; i++) if (rnd() < 0.3) lg[i] = -Infinity
    if (kind === 'none') lg.fill(-Infinity)
    if (kind === 'sparse') { for (let i = 0; i < N; i++) if (i % Math.ceil(N / (K - 3)) !== 0) lg[i] = -Infinity }
    const lgBuf = sto(N); device.queue.writeBuffer(lgBuf, 0, lg)
    const chunks = Math.ceil(N / C), CAP = cap ?? 1024
    const cMax = sto(chunks), tI = sto(K), tV = sto(K), cnt = sto(1), lI = sto(CAP), lV = sto(CAP), cI = sto(K), cV = sto(K), rI = sto(K), rV = sto(K)
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    const wgs = Math.ceil(chunks / 64)
    pass.setPipeline(pScan); pass.setBindGroup(0, bind(pScan, [uni([N, K, C, 0, CAP, 0, 0, 0]), lgBuf, tV, cMax, cnt, lI, lV])); pass.dispatchWorkgroups(wgs)
    pass.setPipeline(pMerge); pass.setBindGroup(0, bind(pMerge, [uni([0, K, chunks, 2]), lI, lV, cMax, cnt, tI, tV])); pass.dispatchWorkgroups(1)
    pass.setPipeline(pScan); pass.setBindGroup(0, bind(pScan, [uni([N, K, C, 1, CAP, 0, 0, 0]), lgBuf, tV, cMax, cnt, lI, lV])); pass.dispatchWorkgroups(wgs)
    pass.setPipeline(pMerge); pass.setBindGroup(0, bind(pMerge, [uni([CAP, K, N, 1]), lI, lV, lgBuf, cnt, cI, cV])); pass.dispatchWorkgroups(1)
    // the greedy argmax pair (argmax_chunks + argmax_pick): token and its logit
    const aC = 64, aChunks = Math.ceil(N / aC), aMax = sto(aChunks), aTok = sto(4), aVal = sto(4)
    pass.setPipeline(pChunks); pass.setBindGroup(0, bind(pChunks, [uni([N, aC, 0, 0]), lgBuf, aMax])); pass.dispatchWorkgroups(Math.ceil(aChunks / 64))
    pass.setPipeline(pPick); pass.setBindGroup(0, bind(pPick, [uni([N, aChunks, aC, 2]), lgBuf, aMax, aTok, aVal])); pass.dispatchWorkgroups(1)
    for (let r = 0; r < K; r++) { pass.setPipeline(pRounds); pass.setBindGroup(0, bind(pRounds, [uni([N, r, 0, 0]), lgBuf, rI, rV])); pass.dispatchWorkgroups(1) }
    pass.end()
    device.queue.submit([enc.finish()])
    const got = [...(await read(cI, K)), ...(await read(cV, K))]
    const rounds = [...(await read(rI, K)), ...(await read(rV, K))]
    // CPU: finite logits sorted (value desc, id asc); short lists padded with (0, -3.4e38)
    const order = Array.from(lg.keys()).filter((i) => lg[i] > -3.4e38).sort((a, b) => lg[b] - lg[a] || a - b).slice(0, K)
    const cpuI = new Uint32Array(K), cpuV = new Float32Array(K).fill(-3.4e38)
    order.forEach((id, r) => { cpuI[r] = id; cpuV[r] = lg[id] })
    const cpu = [...cpuI, ...new Uint32Array(cpuV.buffer)]
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i])
    // argmax_masked repeats its round-0 pick once the finite logits run out; only the CPU order
    // defines that case
    const listed = (await read(cnt, 1))[0]
    const amax = (await read(aTok, 4))[2] === cpuI[0] && (await read(aVal, 4))[2] === new Uint32Array(cpuV.buffer)[0]
    out.push({ name, vsCpu: same(got, cpu), vsRounds: kind === 'sparse' || kind === 'none' ? null : same(got, rounds), listed, over: listed > CAP, amax })
    for (const b of [lgBuf, cMax, tI, tV, cnt, lI, lV, cI, cV, rI, rV, aMax, aTok, aVal]) b.destroy()
  }
  const val = await device.popErrorScope()
  device.destroy()
  return { out, err: val && val.message }
}
console.log('\ntop-K (topk_scan + topk_merge) and greedy argmax (argmax_chunks + argmax_pick) vs argmax_masked rounds and a CPU sort')
{
  const page = await browser.newPage()
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()) })
  await page.goto(`http://127.0.0.1:${port}/`)
  await page.waitForFunction(() => !!navigator.gpu, { timeout: 10000 })
  const cases = []
  let seed = 7
  for (const kind of ['random', 'ties', 'bans', 'sparse'])
    for (const [N, K, C] of [[248320, 20, 64], [151669, 20, 64], [151669, 32, 64], [248320, 64, 64], [5000, 1, 64], [5000, 7, 333], [300, 20, 64], [70, 40, 16]])
      if (kind !== 'sparse' || K > 3) cases.push({ name: `${kind} N=${N} K=${K} C=${C}`, N, K, C, kind, seed: seed++ })
  cases.push({ name: 'no finite logit N=5000 K=5', N: 5000, K: 5, C: 64, kind: 'none', seed: seed++ })
  cases.push({ name: 'random N=248320 K=20, list capacity 8', N: 248320, K: 20, C: 64, kind: 'random', seed: seed++, cap: 8 }) // forced overflow
  const src = (n) => readFileSync(join(REPO, 'shaders', `${n}.wgsl`), 'utf8')
  const r = await page.evaluate(runTopK, { scanSrc: src('topk_scan'), mergeSrc: src('topk_merge'), roundsSrc: readFileSync(join(REPO, 'shaders', 'reference', 'argmax_masked.wgsl'), 'utf8'), chunksSrc: src('argmax_chunks'), pickSrc: src('argmax_pick'), cases })
  if (r.err) { console.log(`  [FAIL] validation: ${r.err}`); fails++ }
  for (const c of r.out) {
    const ok = c.vsCpu && c.vsRounds !== false && c.amax
    if (!ok) fails++
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${c.name.padEnd(40)} == CPU sort: ${c.vsCpu}${c.vsRounds === null ? '' : `, == argmax_masked rounds: ${c.vsRounds}`} (${c.listed} candidates${c.over ? ': overflow, full-vocabulary path' : ''}); greedy argmax pair == top-1: ${c.amax}`)
  }
  await page.close()
}
// 4. Decode attention: attn1_scores + attn1_mix (and their q8 KV variants) against the online
//    kernel they replace on a decode step, attention_online_cache(_kv8), on the same query and
//    cache - short and long contexts, a context that is not a multiple of the 64 threads.
const runAttn1 = async ({ src, cases, unrollUrl, unroll }) => {
  const { specialize } = await import(unrollUrl)
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  const info = adapter.info ?? {}
  const sgMax = info.subgroupMaxSize ?? 32
  // the subgroup scores form: only with uniform subgroups (a workgroup must be one subgroup)
  const sgSize = adapter.features.has('subgroups') && (info.subgroupMinSize ?? sgMax) === sgMax ? sgMax : 0
  const device = await adapter.requestDevice({ requiredFeatures: sgSize ? ['subgroups'] : [] })
  device.pushErrorScope('validation')
  const U = GPUBufferUsage
  const mk = (code, constants) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main', constants } })
  // a kernel as WebKit gets it: constants folded, loops written out (it must be on the list)
  const mkU = (name, constants) => { if (!unroll[name]) return mk(src[name], constants); const r = specialize(src[name], constants ?? {}, unroll[name]); return mk(r.code, r.constants) } // not listed: the source form, as on WebKit
  const uni = (words) => { const b = device.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST }); device.queue.writeBuffer(b, 0, words); return b }
  const up = (a) => { const b = device.createBuffer({ size: a.byteLength, usage: U.STORAGE | U.COPY_DST | U.COPY_SRC }); device.queue.writeBuffer(b, 0, a); return b }
  const sto = (n) => device.createBuffer({ size: n * 4, usage: U.STORAGE | U.COPY_SRC })
  const bind = (p, bufs) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) })
  const read = async (b, n) => { const rb = device.createBuffer({ size: n * 4, usage: U.MAP_READ | U.COPY_DST }); const e = device.createCommandEncoder(); e.copyBufferToBuffer(b, 0, rb, 0, n * 4); device.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ); const o = new Float32Array(rb.getMappedRange().slice(0)); rb.destroy(); return o }
  const out = []
  for (const { name, H, KV, D, L, q8, seed } of cases) {
    let s = seed >>> 0
    const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296) - 0.5
    const q = new Float32Array(H * D).map(() => rnd() * 2)
    const params = (a, b, c, d, f, S = 1, r0 = 0) => { const buf = new ArrayBuffer(32); const dv = new DataView(buf); [a, b, c, d].forEach((v, i) => dv.setUint32(i * 4, v, true)); if (f !== undefined) dv.setFloat32(16, f, true); dv.setUint32(20, S, true); dv.setUint32(24, r0, true); return new Uint8Array(buf) }
    const params2 = (...w) => { const buf = new ArrayBuffer(32); const dv = new DataView(buf); w.forEach((v, i) => dv.setUint32(i * 4, v, true)); return new Uint8Array(buf) }
    const scale = 1 / Math.sqrt(D)
    let kB, vB
    if (q8) { // packed snorm8 + one scale per 32 elements
      const pack = () => { const w = new Uint32Array(L * KV * D / 4).map(() => (Math.random() * 4294967296) >>> 0); const sc = new Float32Array(L * KV * D / 32).map(() => 0.5 + Math.abs(rnd())); return [up(w), up(sc)] }
      kB = pack(); vB = pack()
    } else { kB = [up(new Float32Array(L * KV * D).map(() => rnd() * 2))]; vB = [up(new Float32Array(L * KV * D).map(() => rnd() * 2))] }
    const qB = up(q), a = sto(H * D), b = sto(H * D)
    const sfx = q8 ? '_kv8' : ''
    const G = H / KV, D4 = D / 4, LN = Math.max(1, 64 / D4), P = 128
    const pR = mk(src['attention_online_cache' + sfx], { WGD: D })
    const pFR = mk(src.attn1_flash_reduce, { P }), pSM = mk(src['attn1_softmix' + sfx])
    const pSoft = mk(src.attn1_soft), pM = mk(src['attn1_mix' + sfx], { G, P, D4, LN }), pRed = mk(src.attn1_reduce, { P, LN })
    const pSoftU = mkU('attn1_soft'), pMU = mkU('attn1_mix' + sfx, { G, P, D4, LN }), pRedU = mkU('attn1_reduce', { P, LN })
    const grid = (wg) => { const y = Math.ceil(wg / 65535); return [Math.ceil(wg / y), y] }
    // the four stages for S queries (query s = row r0 + s of qBuf, seeing L0 + s positions) into `outB`
    const chain = (pass, pS, sgForm, qBuf, S, r0, L0, outB) => {
      const Lm = L0 + S - 1, chunks = Math.ceil(Lm / P)
      if (sgForm === 'short') { // row scores, then softmax and value sum in one kernel
        const sc = sto(S * H * Lm), uS = uni(params(H, KV, D, L0, scale, S, r0)), uM = uni(params2(H, KV, D, L0, S, r0))
        pass.setPipeline(pS); pass.setBindGroup(0, bind(pS, [uS, qBuf, ...kB, qBuf, qBuf, sc])); pass.dispatchWorkgroups(...grid(Math.ceil((S * Lm * KV) / 64)), 1)
        pass.setPipeline(pSM); pass.setBindGroup(0, bind(pSM, [uM, sc, ...vB, outB])); pass.dispatchWorkgroups(...grid(S * H * D4), 1)
        return
      }
      if (sgForm === 'flash') {
        const part = sto(S * chunks * H * (D4 + 1) * 4), uF = uni(params(H, KV, D, L0, scale, S, r0))
        pass.setPipeline(pS); pass.setBindGroup(0, bind(pS, q8 ? [uF, qBuf, ...kB, ...vB, part, outB] : [uF, qBuf, ...kB, ...vB, qBuf, qBuf, part, outB]))
        pass.dispatchWorkgroups(...grid(S * chunks * KV), 1)
        if (Lm > P) { pass.setPipeline(pFR); pass.setBindGroup(0, bind(pFR, [uF, part, outB])); pass.dispatchWorkgroups(...grid(Math.ceil((S * H * D4) / 64)), 1) }
        return
      }
      const sc = sto(S * H * Lm), part = sto(S * chunks * LN * H * D), sum = sto(S * H)
      const uS = uni(params(H, KV, D, L0, scale, S, r0)), uM = uni(params2(H, KV, D, L0, S, r0))
      const sg = sgForm === true, un = sgForm === 'unrolled'
      const kSoft = un ? pSoftU : pSoft, kM = un ? pMU : pM, kRed = un ? pRedU : pRed
      pass.setPipeline(pS); pass.setBindGroup(0, bind(pS, [uS, qBuf, ...kB, qBuf, qBuf, sc]))
      pass.dispatchWorkgroups(...(sg ? grid(S * Math.ceil(Lm / 8) * KV) : grid(Math.ceil((S * Lm * KV) / 64))), 1)
      pass.setPipeline(kSoft); pass.setBindGroup(0, bind(kSoft, [uM, sc, sum])); pass.dispatchWorkgroups(...grid(S * H), 1)
      pass.setPipeline(kM); pass.setBindGroup(0, bind(kM, [uM, sc, ...vB, part])); pass.dispatchWorkgroups(...grid(S * chunks * KV), 1)
      pass.setPipeline(kRed); pass.setBindGroup(0, bind(kRed, [uM, part, sum, outB])); pass.dispatchWorkgroups(...grid(Math.ceil((S * H * D4) / 64)), 1)
    }
    const forms = [['', mk(src['attn1_scores' + sfx], { G }), false]]
    forms.push(['short ', mk(src['attn1_scores' + sfx], { G }), 'short'])
    forms.push(['unrolled ', mkU('attn1_scores' + sfx, { G }), 'unrolled']) // forms[2]: the four stages as WebKit compiles them
    if (sgSize && D4 % sgSize === 0 && D4 / sgSize <= 4 && G <= 8) forms.push(['sg ', mk(src['attn1_scores_sg' + sfx], { SG: sgSize, G, PC: 8, NSG: D4 / sgSize }), true])
    if (sgSize && D4 % sgSize === 0 && D4 / sgSize <= 4 && G <= 8) { forms.push(['flash ', mk(src['attn1_flash' + sfx], { SG: sgSize, NSG: D4 / sgSize, G, P }), 'flash']); const ln = 128 / D4; if (ln > 1 && 4 * (D4 / sgSize) * P * G + 16 * 128 * G + 512 <= 16384) forms.push(['flashL', mk(src['attn1_flash' + sfx], { SG: sgSize, NSG: D4 / sgSize, LN: ln, G, P }), 'flash']) }
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    const outs = forms.map(() => sto(H * D))
    forms.forEach(([, pS, sgForm], i) => chain(pass, pS, sgForm, qB, 1, 0, L, outs[i]))
    // the reference: S = 1 query at position L - 1 (Params: S, H, KV, D, scale, posBase)
    const rp = new ArrayBuffer(32); const dv = new DataView(rp); [1, H, KV, D].forEach((v, i) => dv.setUint32(i * 4, v, true)); dv.setFloat32(16, scale, true); dv.setUint32(20, L - 1, true)
    pass.setPipeline(pR); pass.setBindGroup(0, bind(pR, [uni(new Uint8Array(rp)), qB, ...(q8 ? [kB[0], kB[1], vB[0], vB[1]] : [kB[0], vB[0]]), b])); pass.dispatchWorkgroups(H)
    pass.end()
    device.queue.submit([enc.finish()])
    const gb = await read(b, H * D)
    { // the unrolled stages against the source ones (forms[0]), bit for bit
      const x = new Uint32Array((await read(outs[0], H * D)).buffer), y = new Uint32Array((await read(outs[2], H * D)).buffer)
      let diff = 0
      for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) diff++
      out.push({ name: 'unrolled == source ' + name, mad: diff, ref: 1, exact: true })
    }
    for (let f = 0; f < forms.length; f++) {
      const ga = await read(outs[f], H * D)
      let mad = 0, ref = 0
      for (let i = 0; i < ga.length; i++) { mad = Math.max(mad, Math.abs(ga[i] - gb[i])); ref = Math.max(ref, Math.abs(gb[i])) }
      out.push({ name: forms[f][0] + name, mad, ref })
    }
    // Rows: S queries in one dispatch (query s sees L0 + s positions), at a row offset, against
    // each query alone - bit for bit, which is what makes a prefilled row equal a decode step.
    for (const [S, R0] of L >= 60 ? [[3, 2], [40, 1]] : L >= 4 ? [[3, 2]] : []) {
      const L0 = L - S + 1
      const qRows = new Float32Array((R0 + S) * H * D).map(() => rnd() * 2), qRB = up(qRows)
      for (const [label, pS, sgForm] of forms) {
        const e3 = device.createCommandEncoder(), p3 = e3.beginComputePass()
        const all = sto((R0 + S) * H * D), one = Array.from({ length: S }, () => sto((R0 + S) * H * D))
        chain(p3, pS, sgForm, qRB, S, R0, L0, all)
        for (let q1 = 0; q1 < S; q1++) chain(p3, pS, sgForm, qRB, 1, R0 + q1, L0 + q1, one[q1])
        p3.end(); device.queue.submit([e3.finish()])
        const A_ = new Uint32Array((await read(all, (R0 + S) * H * D)).buffer)
        let diff = 0, nz = 0
        for (let q1 = 0; q1 < S; q1++) {
          const B_ = new Uint32Array((await read(one[q1], (R0 + S) * H * D)).buffer), o = (R0 + q1) * H * D
          for (let i = 0; i < H * D; i++) { if (A_[o + i] !== B_[o + i]) diff++; if (A_[o + i] !== 0) nz++ }
        }
        out.push({ name: `${label}rows${S > 3 ? S : ''} ${name}`, mad: diff + (nz > 0 ? 0 : 1), ref: 1, exact: true })
      }
    }
    {
      // ROLL = 1 (overflow: 'sinks': keys cached unroped, rotated at read by their cache row).
      // f32 cache: against ROLL = 0 on the same keys roped on the GPU by rope.wgsl, as the cache
      // write does - bit for bit, in each form (thread per row, its WebKit-unrolled form, and
      // subgroups). q8 cache: against a float64 sum over the dequantized, rotated keys, and the
      // unrolled form against the source one, bit for bit. Rows: S queries in one dispatch
      // against each query alone, bit for bit.
      const half = D / 2
      const cosT = new Float32Array(L * half), sinT = new Float32Array(L * half)
      for (let i = 0; i < cosT.length; i++) { const t = rnd() * 6; cosT[i] = Math.cos(t); sinT[i] = Math.sin(t) }
      const cT = up(cosT), sT = up(sinT)
      const sgOk = sgSize && D4 % sgSize === 0 && D4 / sgSize <= 4 && G <= 8
      const rollForms = [['roll', mk(src['attn1_scores' + sfx], { ROLL: 1, G }), mk(src['attn1_scores' + sfx], { G }), false], ['roll unrolled', mkU('attn1_scores' + sfx, { ROLL: 1, G }), null, false]]
      if (sgOk) rollForms.push(['roll sg', mk(src['attn1_scores_sg' + sfx], { ROLL: 1, SG: sgSize, G, PC: 8, NSG: D4 / sgSize }), mk(src['attn1_scores_sg' + sfx], { SG: sgSize, G, PC: 8, NSG: D4 / sgSize }), true])
      const scoresOf = (p, pS, sg, keys, tabs, S, r0, L0, outB) => {
        const Lm = L0 + S - 1
        p.setPipeline(pS); p.setBindGroup(0, bind(pS, [uni(params(H, KV, D, L0, scale, S, r0)), qRoll, ...keys, ...tabs, outB]))
        p.dispatchWorkgroups(...(sg ? grid(S * Math.ceil(Lm / 8) * KV) : grid(Math.ceil((S * Lm * KV) / 64))), 1)
      }
      const RS = L >= 4 ? 3 : 1, RR0 = 2 // rows: RS queries from row RR0, the last seeing L positions
      const qRoll = up(new Float32Array((RR0 + RS) * H * D).map(() => rnd() * 2))
      const e2 = device.createCommandEncoder(), p2 = e2.beginComputePass()
      let kRoped = null
      if (!q8) { // the keys roped as the cache write ropes them: rope.wgsl, [positions, KV, D] with full-width tables
        const cosF = new Float32Array(L * D), sinF = new Float32Array(L * D)
        for (let j = 0; j < L; j++) for (let d = 0; d < D; d++) { cosF[j * D + d] = cosT[j * half + (d % half)]; sinF[j * D + d] = sinT[j * half + (d % half)] }
        kRoped = sto(L * KV * D)
        const pRope = mk(src.rope)
        p2.setPipeline(pRope); p2.setBindGroup(0, bind(pRope, [uni(params2(L, KV, D, 0)), kB[0], up(cosF), up(sinF), kRoped])); p2.dispatchWorkgroups(...grid(Math.ceil((L * KV * D) / 64)), 1)
      }
      const res = rollForms.map(([label, pS, p0, sg]) => {
        const one = sto(H * L), zero = sto(H * L), all = sto(RS * H * L), each = Array.from({ length: RS }, () => sto(H * L))
        scoresOf(p2, pS, sg, kB, [cT, sT], 1, RR0 + RS - 1, L, one)
        if (p0 && !q8) scoresOf(p2, p0, sg, [kRoped], [qRoll, qRoll], 1, RR0 + RS - 1, L, zero)
        scoresOf(p2, pS, sg, kB, [cT, sT], RS, RR0, L - RS + 1, all)
        for (let s1 = 0; s1 < RS; s1++) scoresOf(p2, pS, sg, kB, [cT, sT], 1, RR0 + s1, L - RS + 1 + s1, each[s1])
        return { label, one, zero, all, each, p0 }
      })
      p2.end(); device.queue.submit([e2.finish()])
      const bits = async (b, n) => new Uint32Array((await read(b, n)).buffer)
      // float64 reference of the last query's scores (q8: the dequantized keys)
      let ref64 = null
      if (q8) {
        const kw = new Uint32Array(await (async () => { const rb = device.createBuffer({ size: L * KV * D, usage: U.MAP_READ | U.COPY_DST }); const e = device.createCommandEncoder(); e.copyBufferToBuffer(kB[0], 0, rb, 0, L * KV * D); device.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ); const o = rb.getMappedRange().slice(0); rb.destroy(); return o })())
        const ks = await read(kB[1], L * KV * D / 32)
        const qv = await read(qRoll, (RR0 + RS) * H * D)
        const deq = (r, d) => { const byte = (kw[r * D / 4 + (d >> 2)] >>> (8 * (d & 3))) & 255; const sb = byte >= 128 ? byte - 256 : byte; return Math.max(sb / 127, -1) * ks[r * D / 32 + (d >> 5)] }
        ref64 = new Float64Array(H * L)
        const qr0 = (RR0 + RS - 1) * H * D
        for (let j = 0; j < L; j++) for (let kh = 0; kh < KV; kh++) for (let g = 0; g < G; g++) {
          let acc = 0
          for (let d = 0; d < D; d++) {
            const r = j * KV + kh, c = cosT[j * half + (d % half)], sn = sinT[j * half + (d % half)]
            const rot = d < half ? -deq(r, d + half) : deq(r, d - half)
            acc += qv[qr0 + (kh * G + g) * D + d] * (deq(r, d) * c + rot * sn)
          }
          ref64[(kh * G + g) * L + j] = acc * scale
        }
      }
      const src0 = await bits(res[0].one, H * L)
      for (const { label, one, zero, all, each, p0 } of res) {
        const a1 = await bits(one, H * L)
        if (p0 && !q8) { // ROLL = 1 == ROLL = 0 on the roped keys
          const z = await bits(zero, H * L)
          let diff = 0; for (let i = 0; i < a1.length; i++) if (a1[i] !== z[i]) diff++
          out.push({ name: `${label} == roped ${name}`, mad: diff, ref: 1, exact: true })
        }
        if (label === 'roll unrolled') { // as WebKit compiles it: the source form's bits
          let diff = 0; for (let i = 0; i < a1.length; i++) if (a1[i] !== src0[i]) diff++
          out.push({ name: `${label} == source ${name}`, mad: diff, ref: 1, exact: true })
        }
        if (ref64) {
          const v = new Float32Array(a1.buffer)
          let m = 0, rf = 0; for (let i = 0; i < v.length; i++) { m = Math.max(m, Math.abs(v[i] - ref64[i])); rf = Math.max(rf, Math.abs(ref64[i])) }
          out.push({ name: `${label} vs float64 ${name}`, mad: m, ref: rf })
        }
        if (RS > 1) { // rows == one query at a time
          const Lm = L, A_ = await bits(all, RS * H * Lm)
          let diff = 0
          for (let s1 = 0; s1 < RS; s1++) {
            const L1 = L - RS + 1 + s1, B_ = await bits(each[s1], H * L)
            for (let h = 0; h < H; h++) for (let j = 0; j < L1; j++) if (A_[(s1 * H + h) * Lm + j] !== B_[h * L1 + j]) diff++
          }
          out.push({ name: `${label} rows ${name}`, mad: diff, ref: 1, exact: true })
        }
      }
    }
  }
  const val = await device.popErrorScope()
  device.destroy()
  return { out, err: val && val.message }
}
console.log('\ndecode attention (attn1 scores, soft, mix, reduce) vs the online kernel; rows vs one query, bit for bit')
{
  const page = await browser.newPage()
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()) })
  await page.goto(`http://127.0.0.1:${port}/`)
  await page.waitForFunction(() => !!navigator.gpu, { timeout: 10000 })
  const src = Object.fromEntries(['rope', 'attn1_scores', 'attn1_scores_sg', 'attn1_soft', 'attn1_mix', 'attn1_reduce', 'attn1_scores_kv8', 'attn1_scores_sg_kv8', 'attn1_mix_kv8', 'attn1_flash', 'attn1_flash_kv8', 'attn1_flash_reduce', 'attn1_softmix', 'attn1_softmix_kv8', 'reference/attention_online_cache', 'reference/attention_online_cache_kv8'].map((n) => [n.replace('reference/', ''), readFileSync(join(REPO, 'shaders', `${n}.wgsl`), 'utf8')]))
  const cases = []
  let seed = 11
  for (const q8 of [false, true]) for (const [H, KV, D, L] of [[8, 2, 256, 1], [8, 2, 256, 37], [8, 2, 256, 430], [16, 4, 256, 1500], [4, 2, 128, 65], [16, 8, 128, 130], [16, 8, 128, 200], [16, 8, 128, 300]]) cases.push({ name: `${q8 ? 'q8 ' : 'f32'} H=${H} KV=${KV} D=${D} L=${L}`, H, KV, D, L, q8, seed: seed++ })
  const r = await page.evaluate(runAttn1, { src, cases, unrollUrl, unroll: Object.fromEntries(Object.entries(UNROLL).filter(([, v]) => typeof v !== 'function')) })
  for (const k of ['attn1_scores', 'attn1_scores_kv8', 'attn1_soft', 'attn1_mix', 'attn1_reduce']) if (unrollSeen.has(k)) unrollSeen.set(k, unrollSeen.get(k) + 1)
  if (r.err) { console.log(`  [FAIL] validation: ${r.err}`); fails++ }
  for (const c of r.out) {
    const ok = c.exact ? c.mad === 0 : c.mad <= 2e-5 * Math.max(1, c.ref) && c.ref > 0
    if (!ok) fails++
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${c.name.padEnd(28)} max|Δ|=${c.mad.toExponential(2)} (largest value ${c.ref.toFixed(2)})`)
  }
  await page.close()
}
await browser.close()
server.close()
for (const [k, n] of unrollSeen) if (!n) { console.log(`  [FAIL] ${k}: in WEBKIT_UNROLL but never compared with its source form`); fails++ }
console.log(fails === 0 ? '\nALL KERNELS PASS' : `\n${fails} KERNEL(S) FAILED`)
process.exit(fails === 0 ? 0 : 1)
