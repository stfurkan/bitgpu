// Weight-free gate for image input (`npm run test:vision`): the built `bitgpu/vision` encoder and
// the engine's embedding rows, on the synthetic hybrid model and a synthetic vision file in the
// real mmproj format (tools/synth_vision.py: the 9B / 27B layout, heads of 72 values, Q8_0
// matrices, an `ffn_up` too narrow for the tiled kernel and an F16 `ffn_down`). The references are
// numpy (tools/vision_numpy.py, tools/qwen35_numpy.py) and Pillow, none of which shares code with
// the kernels.
//
//   1. the bundles: dist/index.js, chat.js and gguf.js hold no vision kernel; vision.js holds them
//   2. the size rule == the reference's on a list of picture sizes (both pixel limits)
//   3. the resize == Pillow's bicubic, value for value
//   4. embeddings == numpy on three pictures (one needs a pixel resize, two a resized position
//      table), and encoding twice gives the same bits, also under another time budget (other
//      block cuts); the tiled linear kernels (vit_lintq16 where the device has shader-f16, and
//      vit_lintq) give vit_linear's bits; a raw-pixel source == the same PNG as a Blob; the same
//      in a module worker with its own engine (no DOM)
//   5. a prompt with two pictures: forward() logits == numpy (rows injected, multi-axis positions)
//   6. state: a picture turn then reuseCache == the whole conversation cold; restore of a
//      snapshot == the live conversation; after resetCache, an aborted prefill and a stop-token
//      turn the next text-only prompt == a fresh engine; text-only logits are not touched by the
//      code path (== an engine that never saw a picture, bit for bit)
//   7. errors: a vision file for another hidden size, embeds on a dense model shape
//
//   python3 tools/gen-synth-qwen35.py && npm run build && node scripts/verify-vision.mjs
// Needs system Chrome + WebGPU. BROWSER=safari runs it through safaridriver, BROWSER=firefox in
// the installed Firefox (scripts/lib/harness.mjs).
import { existsSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { REPO, blankPage, runInBrowser, serveRepo } from './lib/harness.mjs'

const FX = join(REPO, 'test-fixtures', 'vision-synth')
const MODEL = join(REPO, 'examples', 'model-synth-qwen35')
if (!existsSync(join(MODEL, 'mmproj-synth.gguf'))) { console.log('stage the fixtures first: python3 tools/gen-synth-qwen35.py'); process.exit(1) }
if (!existsSync(join(REPO, 'dist', 'vision.js'))) { console.log('build first: npm run build'); process.exit(1) }
const params = JSON.parse(readFileSync(join(FX, 'params.json'), 'utf8'))
let fail = 0
const check = (name, ok, detail = '') => { console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`); if (!ok) fail++ }

// ---- 1. bundles ----
const KERNELS = ['vit_linear', 'vit_lintq', 'vit_lintq16', 'vit_norm', 'vit_split', 'vit_flash']
const GONE = ['vit_scores', 'vit_smax', 'vit_sexp', 'vit_mix', 'vit_mixr'] // the attention vit_flash replaced
const dist = (f) => readFileSync(join(REPO, 'dist', f), 'utf8')
const chunksOf = (f) => [...dist(f).matchAll(/from\s*["']\.\/([^"']+)["']/g)].map((m) => m[1])
for (const f of ['index.js', 'chat.js', 'gguf.js']) {
  const text = [f, ...chunksOf(f)].map(dist).join('\n')
  check(`dist/${f} holds no vision kernel`, ![...KERNELS, ...GONE, 'vit_'].some((k) => text.includes(k)) && !/vision/i.test(chunksOf(f).join(' ')), `(${(statSync(join(REPO, 'dist', f)).size / 1024).toFixed(0)} KB${chunksOf(f).length ? ', imports ' + chunksOf(f).join(', ') : ''})`)
}
check('dist/vision.js holds the vision kernels, and not the replaced ones', KERNELS.every((k) => dist('vision.js').includes(k)) && !GONE.some((k) => dist('vision.js').includes(k)), `(${(statSync(join(REPO, 'dist', 'vision.js')).size / 1024).toFixed(0)} KB)`)
check('dist/index.js does not import dist/vision.js', !/vision/.test(chunksOf('index.js').join(' ')) && !dist('index.js').includes("vision.js"))

// ---- the in-page part ----
async function inPage({ params }) {
  const out = { ua: navigator.userAgent.replace(/.*(Chrome|Version)\/(\d+[.\d]*).*/, '$1 $2') }
  try {
    const { createEngine } = await import('/dist/index.js')
    const { createVision } = await import('/dist/vision.js')
    const dir = '/examples/model-synth-qwen35'
    const bin = async (n) => new Uint8Array(await (await fetch(`/test-fixtures/vision-synth/${n}`)).arrayBuffer())
    const rawImage = async (n) => { const b = await bin(n); const dv = new DataView(b.buffer); return { width: dv.getUint32(0, true), height: dv.getUint32(4, true), data: b.slice(8) } }
    const f32 = async (n, skip) => new Float32Array((await bin(n)).buffer.slice(skip))
    const bits = (a) => { let h = 2166136261; const u = new Uint32Array(a.buffer, a.byteOffset, a.length); for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619) >>> 0; return h }
    const cmp = (a, b) => { let d2 = 0, n2 = 0, mx = 0; for (let i = 0; i < b.length; i++) { d2 += (a[i] - b[i]) ** 2; n2 += b[i] ** 2; mx = Math.max(mx, Math.abs(a[i] - b[i])) } return { rel: Math.sqrt(d2 / n2), max: mx, len: a.length === b.length } }
    const mk = (o = {}) => createEngine({ modelUrl: dir, activation: 'f32', ...o })
    const engine = await mk()
    const vision = await createVision(engine, { mmprojUrl: `${dir}/mmproj-synth.gguf` })
    out.info = vision.info
    out.f16 = engine.device.features.has('shader-f16')

    // 2. size rule
    out.sizes = params.sizes.map(([w, h, lo, hi, tw, th]) => { const p = vision.plan(w, h, { minTokens: lo, maxTokens: hi }); return [w, h, lo, hi, tw, th, p.width, p.height, p.tokens] })

    // 3 + 4. resize and embeddings
    out.images = []
    const emb = {}
    globalThis.__VIT_KEEP_RGB = true
    for (const im of params.images) {
      const raw = await rawImage(`${im.name}.raw`)
      const e = await vision.encode(raw)
      const want = await rawImage(`${im.name}.rgb`)
      const got = globalThis.__VIT_RGB
      let diff = 0; for (let i = 0; i < want.data.length; i++) if (want.data[i] !== got.data[i]) diff++
      globalThis.__VIT_BUDGET_MS = 1 // other block sizes and submissions: the bits must not follow the timing
      const e2 = await vision.encode(raw)
      delete globalThis.__VIT_BUDGET_MS
      // every tileable matrix through each linear kernel in turn: the same bits as the default
      const lin = {}
      for (const k of ['vit_linear', 'vit_lintq', ...(out.f16 ? ['vit_lintq16'] : [])]) {
        globalThis.__VIT_LINEAR = k
        lin[k] = bits((await vision.encode(raw)).rows) === bits(e.rows)
      }
      delete globalThis.__VIT_LINEAR
      const gold = await f32(`${im.name}.emb`, 8)
      // the same pixels as RGBA, and through a canvas where there is one
      const rgba = new Uint8ClampedArray(raw.width * raw.height * 4); for (let i = 0, j = 0; i < raw.data.length; i += 3, j += 4) { rgba[j] = raw.data[i]; rgba[j + 1] = raw.data[i + 1]; rgba[j + 2] = raw.data[i + 2]; rgba[j + 3] = 255 }
      const e3 = await vision.encode({ width: raw.width, height: raw.height, data: rgba })
      let viaCanvas = null
      if (typeof OffscreenCanvas !== 'undefined') {
        const cv = new OffscreenCanvas(raw.width, raw.height); cv.getContext('2d').putImageData(new ImageData(rgba, raw.width, raw.height), 0, 0)
        const e4 = await vision.encode(cv); const e5 = await vision.encode(await cv.convertToBlob({ type: 'image/png' })); const e6 = await vision.encode(await createImageBitmap(cv))
        viaCanvas = bits(e4.rows) === bits(e.rows) && bits(e5.rows) === bits(e.rows) && bits(e6.rows) === bits(e.rows)
      }
      out.images.push({ name: im.name, size: [got.width, got.height], wantSize: [want.width, want.height], pixelsOff: diff, grid: e.grid, wantGrid: [im.nx, im.ny], tokens: e.tokens, ...cmp(e.rows, gold), again: bits(e.rows) === bits(e2.rows), lin, rgba: bits(e.rows) === bits(e3.rows), viaCanvas })
      emb[im.name] = e
    }
    delete globalThis.__VIT_KEEP_RGB

    // 5. two pictures in a prompt
    const embeds = params.embeds.map((x) => ({ at: x.at, rows: emb[x.image].rows, grid: emb[x.image].grid }))
    const fw = await engine.forward(params.ids, { embeds })
    const last = fw.logits.slice((params.ids.length - 1) * fw.vocab)
    out.prompt = { ...cmp(last, await f32('logits-last.bin', 0)), argmax: last.indexOf(Math.max(...last)) }
    // the positions matter: the same rows on another grid give other logits
    const e0 = embeds[0], swapped = [{ at: e0.at, rows: e0.rows, grid: [e0.grid[0] * e0.grid[1], 1] }, embeds[1]]
    const fw2 = await engine.forward(params.ids, { embeds: swapped })
    out.prompt.gridMatters = bits(fw2.logits.slice((params.ids.length - 1) * fw.vocab)) !== bits(last)

    // 6. state
    const ids = params.ids, N = 12
    const cut = embeds[1].at - 1 // turn 1: text + picture a + text; turn 2: the rest (picture b + text)
    const turn2 = ids.slice(cut), emb2 = [{ ...embeds[1], at: embeds[1].at - cut }]
    const gen = async (e, a, o) => (await e.generate(a, { maxTokens: N, ...o })).tokens.join(',')
    const cold = await gen(engine, ids, { embeds })
    await engine.generate(ids.slice(0, cut), { maxTokens: 0, embeds: [embeds[0]] })
    const reuse = await gen(engine, turn2, { embeds: emb2, reuseCache: true })
    // prefill() + reuse
    await engine.prefill(ids.slice(0, cut), { embeds: [embeds[0]] })
    const reuseP = await gen(engine, turn2, { embeds: emb2, reuseCache: true })
    // snapshot after turn 1, restored into another engine; a third turn of text on both
    await engine.generate(ids.slice(0, cut), { maxTokens: 0, embeds: [embeds[0]] })
    const snap = await engine.saveCache()
    const live2 = await gen(engine, turn2, { embeds: emb2, reuseCache: true })
    const more = [11, 12, 13, 14, 15]
    const live3 = await gen(engine, more, { reuseCache: true })
    const e2 = await mk()
    await e2.restoreCache(structuredClone(snap))
    const rest2 = await gen(e2, turn2, { embeds: emb2, reuseCache: true })
    const rest3 = await gen(e2, more, { reuseCache: true })
    // a second snapshot, taken with both pictures and generated tokens in the cache
    const snapB = await e2.saveCache()
    const e3 = await mk()
    await e3.restoreCache(snapB)
    const tail = [21, 22, 23]
    const restB = await gen(e3, tail, { reuseCache: true }), liveB = await gen(e2, tail, { reuseCache: true })
    out.state = { cold, reuse, reuseP, live2, rest2, live3, rest3, restB, liveB, snapEmbeds: snap.embeds?.length ?? 0, snapBEmbeds: snapB.embeds?.map((x) => x.at) }

    // text-only after pictures == a fresh engine, bit for bit
    const text = ids.filter((t) => t !== 7).slice(0, 24)
    const fresh = await mk()
    const hashOf = async (e) => bits((await e.forward(text)).logits)
    const want = { logits: await hashOf(fresh), gen: await gen(fresh, text, {}) }
    const afterPictures = { logits: await hashOf(engine), gen: await gen(engine, text, {}) }
    // (reuseCache appends to what is cached, so each of the two calls comes right after a reset:
    // with nothing cached, reuse is a full prefill)
    await engine.generate(ids, { maxTokens: 4, embeds }); engine.resetCache()
    const reuseAfterReset = await gen(engine, text, { reuseCache: true })
    await engine.generate(ids, { maxTokens: 4, embeds }); engine.resetCache()
    const afterReset = { gen: await gen(engine, text, {}), reuse: reuseAfterReset }
    // an aborted prefill of a picture prompt (pinned 4-row segments so the abort lands mid-prompt)
    globalThis.__SEG = 4
    const ac = new AbortController()
    const pending = engine.generate(ids, { maxTokens: 4, embeds, signal: ac.signal })
    setTimeout(() => ac.abort(), 0)
    const aborted = (await pending).tokens.length
    delete globalThis.__SEG
    const afterAbort = { gen: await gen(engine, text, { reuseCache: true }) }
    // a stop-token turn with pictures, then text appended == the conversation cold
    const first = (await engine.generate(ids, { maxTokens: 6, embeds })).tokens
    const stopped = (await engine.generate(ids, { maxTokens: 6, embeds, stopTokens: [first[3]] })).tokens
    const afterStop = await gen(engine, [first[3], ...more], { reuseCache: true })
    const coldStop = await gen(fresh, [...ids, ...stopped, first[3], ...more], { embeds })
    // a failed call (bad embeds) leaves the conversation usable
    await engine.generate(ids.slice(0, cut), { maxTokens: 0, embeds: [embeds[0]] })
    let threw = ''
    try { await engine.generate(turn2, { reuseCache: true, embeds: [{ at: 0, rows: new Float32Array(3), grid: [1, 1] }] }) } catch (e) { threw = String(e.message) }
    const afterThrow = await gen(engine, turn2, { embeds: emb2, reuseCache: true })
    out.text = { want, afterPictures, afterReset, afterAbort, aborted, stoppedAt: stopped.length, afterStop, coldStop, threw, afterThrow }

    // in a worker: its own engine and encoder, a PNG blob and raw pixels in, the same bits out
    {
      const src = `
        import { createEngine } from '${location.origin}/dist/index.js'
        import { createVision } from '${location.origin}/dist/vision.js'
        const bits = (a) => { let h = 2166136261; const u = new Uint32Array(a.buffer, a.byteOffset, a.length); for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619) >>> 0; return h }
        onmessage = async (ev) => {
          try {
            const engine = await createEngine({ modelUrl: '${location.origin}${dir}', activation: 'f32' })
            const vision = await createVision(engine, { mmprojUrl: '${location.origin}${dir}/mmproj-synth.gguf' })
            const a = await vision.encode(ev.data.raw), b = await vision.encode(ev.data.png)
            postMessage({ raw: bits(a.rows), png: bits(b.rows), hasDom: typeof document !== 'undefined' })
          } catch (e) { postMessage({ err: String((e && e.stack) || e) }) }
        }`
      const raw = await rawImage('c.raw')
      const rgba = new Uint8ClampedArray(raw.width * raw.height * 4); for (let i = 0, j = 0; i < raw.data.length; i += 3, j += 4) { rgba[j] = raw.data[i]; rgba[j + 1] = raw.data[i + 1]; rgba[j + 2] = raw.data[i + 2]; rgba[j + 3] = 255 }
      const cv = new OffscreenCanvas(raw.width, raw.height); cv.getContext('2d').putImageData(new ImageData(rgba, raw.width, raw.height), 0, 0)
      const png = await cv.convertToBlob({ type: 'image/png' })
      const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), { type: 'module' })
      const got = await new Promise((res) => { w.onmessage = (ev) => res(ev.data); w.onerror = (ev) => res({ err: String(ev.message) }); w.postMessage({ raw, png }) })
      w.terminate()
      out.worker = { ...got, want: bits(emb.c.rows) }
    }

    // 7. errors
    out.errors = {}
    try { await createVision(await createEngine({ modelUrl: '/examples/model-synth-qwen35', overflow: 'sinks' }).catch((e) => { throw new Error('ENGINE ' + e.message) }), { mmprojUrl: `${dir}/mmproj-synth.gguf` }); out.errors.sinks = 'no error' } catch (e) { out.errors.sinks = String(e.message) }
    try { await engine.generate([1, 2, 3], { embeds: [{ at: 1, rows: new Float32Array(params.hidden * 4), grid: [2, 2] }] }); out.errors.fit = 'no error' } catch (e) { out.errors.fit = String(e.message) }
    try { await createVision(engine); out.errors.noUrl = 'no error' } catch (e) { out.errors.noUrl = String(e.message) }
    // refusals reject at once, not after the engine's wait for a device loss (0.30.1: 250 ms)
    const ms = async (p) => { const t0 = performance.now(); try { await p; return 'no error' } catch (e) { return `${e.name} ${(performance.now() - t0).toFixed(1)}` } }
    const rawC = await rawImage('c.raw')
    out.quick = { aborted: await ms(vision.encode(rawC, { signal: AbortSignal.abort() })), range: await ms(vision.encode(rawC, { maxTokens: NaN })), fit: await ms(engine.generate([1, 2, 3], { embeds: [{ at: 1, rows: new Float32Array(params.hidden * 4), grid: [2, 2] }] })) }
    vision.dispose()
    try { await vision.encode(await rawImage('c.raw')); out.errors.disposed = 'no error' } catch (e) { out.errors.disposed = String(e.message) }
    out.quick.disposed = await ms(vision.encode(rawC))
    out.ok = true
  } catch (e) { out.err = String((e && e.stack) || e) }
  return out
}

const srv = await serveRepo({ pages: { '/': blankPage('vision gate') }, range: true })
const out = await runInBrowser(srv, inPage, { params })
srv.close()
if (!out?.ok) { console.log('ERROR:', out?.err ?? 'no result'); process.exit(1) }
console.log(`${out.ua}: tower ${out.info.blocks} blocks x ${out.info.C}, ${out.info.heads} heads, ${(out.info.gpuBytes / 1024).toFixed(0)} KB on the GPU; shader-f16 ${out.f16 ? 'on (vit_lintq16)' : 'off (vit_lintq)'}`)

check('size rule == reference', out.sizes.every((s) => s[4] === s[6] && s[5] === s[7]), out.sizes.filter((s) => s[4] !== s[6] || s[5] !== s[7]).map((s) => `${s[0]}x${s[1]} [${s[2]},${s[3]}]: want ${s[4]}x${s[5]} got ${s[6]}x${s[7]}`).join('; ') || `(${out.sizes.length} sizes)`)
for (const im of out.images) {
  check(`picture ${im.name}: resized to ${im.wantSize.join('x')}, pixels == Pillow`, im.size.join() === im.wantSize.join() && im.pixelsOff === 0, im.pixelsOff ? `${im.pixelsOff} values differ` : '')
  check(`picture ${im.name}: ${im.wantGrid.join('x')} tokens, embeddings == numpy`, im.grid.join() === im.wantGrid.join() && im.len && im.rel < 2e-4, `rel ${im.rel.toExponential(2)} max|d| ${im.max.toExponential(2)}`)
  check(`picture ${im.name}: same bits when encoded again under another time budget, from RGBA${im.viaCanvas === null ? '' : ', from a canvas, a PNG blob and an ImageBitmap'}`, im.again && im.rgba && im.viaCanvas !== false)
  check(`picture ${im.name}: ${Object.keys(im.lin).join(', ')} give the same bits`, Object.keys(im.lin).length === (out.f16 ? 3 : 2) && Object.values(im.lin).every(Boolean), JSON.stringify(im.lin))
}
check('in a worker (no DOM): a PNG blob and raw pixels encode to the main thread\'s bits', !out.worker.err && out.worker.hasDom === false && out.worker.raw === out.worker.want && out.worker.png === out.worker.want, out.worker.err?.slice(0, 160) ?? '')
check('prompt with two pictures: logits == numpy', out.prompt.len && out.prompt.rel < 2e-3 && out.prompt.argmax === params.argmax_last, `rel ${out.prompt.rel.toExponential(2)} max|d| ${out.prompt.max.toExponential(2)} argmax ${out.prompt.argmax} (numpy ${params.argmax_last})`)
check('the grid of a picture changes the logits (positions are applied)', out.prompt.gridMatters)
const s = out.state, t = out.text
check('picture turn, then reuseCache == the conversation cold', s.reuse === s.cold, s.reuse === s.cold ? '' : `${s.reuse} vs ${s.cold}`)
check('prefill() with a picture, then reuseCache == cold', s.reuseP === s.cold)
check('snapshot carries the picture rows', s.snapEmbeds === 1 && s.snapBEmbeds?.length === 2)
check('restore == live: next picture turn, then a text turn', s.rest2 === s.live2 && s.rest3 === s.live3 && s.live2 === s.cold)
check('restore of a snapshot with two pictures and generated tokens == live', s.restB === s.liveB)
check('text-only after picture turns == a fresh engine (logits bit for bit, tokens)', t.afterPictures.logits === t.want.logits && t.afterPictures.gen === t.want.gen)
check('after resetCache: text-only == fresh', t.afterReset.gen === t.want.gen && t.afterReset.reuse === t.want.gen, t.afterReset.gen === t.want.gen && t.afterReset.reuse === t.want.gen ? '' : `${t.afterReset.gen} / ${t.afterReset.reuse} vs ${t.want.gen}`)
check('after an aborted picture prefill: text-only == fresh', t.afterAbort.gen === t.want.gen, `(aborted turn gave ${t.aborted} tokens)`)
check('stop-token turn with pictures, then reuseCache == cold', t.afterStop === t.coldStop, `(stopped after ${t.stoppedAt} tokens)`)
check('a rejected call leaves the conversation as it was', /embeds/.test(t.threw) && t.afterThrow === s.cold, t.threw.slice(0, 80))
check("createVision refuses overflow: 'sinks'", /hybrid|sinks/.test(out.errors.sinks), out.errors.sinks.slice(0, 90))
check('embeds that do not fit the prompt are refused', /does not fit/.test(out.errors.fit))
check('createVision without a URL or a manifest entry says so', /mmprojUrl/.test(out.errors.noUrl))
check('encode after dispose is refused', /dispose/.test(out.errors.disposed))
{
  const q = out.quick, at = (v, name) => new RegExp(`^${name} (\\d+\\.\\d)$`).exec(v ?? '')?.[1] < 100
  check('refusals reject at once (under 100 ms; 0.30.1 waited 250 ms for a device loss): an aborted encode, a NaN token limit, embeds that do not fit, encode after dispose', at(q.aborted, 'AbortError') && at(q.range, 'RangeError') && at(q.fit, 'Error') && at(q.disposed, 'Error'), JSON.stringify(q))
}
console.log(fail ? `\nVISION GATE: ${fail} FAILED` : '\nVISION GATE PASS')
process.exit(fail ? 1 : 0)
