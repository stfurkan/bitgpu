// Engine calls at their edges, in a browser (0.30.1): what dispose() does to the calls running,
// queued and made after it; resetCache() taking its place in the call queue; the inputs that
// 0.30.0 crashed on or turned into garbage (refused now, without touching the conversation) and
// the ones it ran (still run, with the same tokens); integer decode's stored tuning records
// (bad ones replaced, a tiny maxSeqLen no longer stores a failed check); pooled buffers
// released when a decode step's buffers change. With Bonsai-1.7B staged, also: prompt lookup
// under a rolling window that evicts during the probation, a turn that stops on its first
// token under a rolling window followed by a reuse turn, integer decode's check inside prompt
// lookup, and fractional prompt-lookup sizes.
//
//   python3 tools/gen-synth-qwen35.py && npm run build && node scripts/verify-engine.mjs
//   (== npm run test:engine; BROWSER=firefox / safari run the same page there; ENGINE_DENSE=0
//   leaves out the 1.7B; DIST=<dir> serves another build's dist/ in place of this one, to see
//   which of the checks an earlier release fails)
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { REPO, blankPage, browserName, runInBrowser, serveRepo } from './lib/harness.mjs'

const SYNTH = join(REPO, 'examples', 'model-synth-qwen35')
if (!existsSync(join(SYNTH, 'manifest.json')) || !existsSync(join(REPO, 'examples', 'model-synth-qwen35-pq2', 'manifest.json'))) { console.log('stage the models first: python3 tools/gen-synth-qwen35.py && python3 tools/gen-synth-qwen35.py --variant pq2'); process.exit(1) }
const DIST = process.env.DIST ? resolve(process.env.DIST) : join(REPO, 'dist')
if (!existsSync(join(DIST, 'index.js'))) { console.log('build first: npm run build'); process.exit(1) }
const dense = process.env.ENGINE_DENSE !== '0' && existsSync(join(REPO, 'examples', 'model-1.7b-gguf', 'manifest.json'))
const synthIds = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-synth-qwen35', 'params.json'), 'utf8')).ids
const fx = JSON.parse(readFileSync(join(REPO, 'test-fixtures', 'forward-1.7b-gguf', 'params.json'), 'utf8'))
const server = await serveRepo({ pages: { '/': blankPage('engine') }, mounts: { '/dist/': DIST + '/' } })

// Runs in the page. Returns [name, ok, detail] rows.
const pageRun = async ({ synthIds, denseIds, knownGood, dense }) => {
  const rows = []
  const check = (name, ok, detail = '') => rows.push([name, !!ok, detail])
  const { createEngine, DeviceLostError } = await import('/dist/index.js')
  const synth = '/examples/model-synth-qwen35'
  const settle = async (p, ms = 8000) => {
    const t0 = performance.now()
    let timer
    const r = await Promise.race([Promise.resolve(p).then((value) => ({ value }), (error) => ({ error })), new Promise((res) => (timer = setTimeout(() => res({ timeout: true }), ms)))])
    clearTimeout(timer)
    return { ...r, ms: performance.now() - t0 }
  }
  const say = (r) => (r.timeout ? `TIMEOUT after ${Math.round(r.ms)} ms` : r.error ? `${r.error.name}: ${String(r.error.message).slice(0, 110)} (${r.ms.toFixed(1)} ms)` : `resolved (${r.ms.toFixed(1)} ms)`)
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i])
  // a section that throws is one failed row (an earlier build fails some of these by throwing)
  const section = async (name, fn) => {
    try {
      await fn()
    } catch (err) {
      check(`${name}: runs without throwing`, false, String(err?.stack ?? err).slice(0, 300))
    }
  }
  const disposedErr = (r) => !!r.error && !(r.error instanceof DeviceLostError) && /disposed/.test(String(r.error.message))
  const ids = synthIds.slice(0, 12)
  const delta = synthIds.slice(12, 18)

  // ── dispose ──
  await section('dispose', async () => {
    const lostCb = []
    const e = await createEngine({ modelUrl: synth, tune: false, onDeviceLost: (i) => lostCb.push(i) })
    await e.generate(ids, { maxTokens: 3 })
    const snap = await e.saveCache()
    e.dispose()
    for (const [name, call] of [
      ['generate', () => e.generate(ids, { maxTokens: 3 })],
      ['generate, sampled', () => e.generate(ids, { maxTokens: 3, temperature: 0.7, seed: 1 })],
      ['prefill', () => e.prefill(ids)],
      ['forward', () => e.forward(ids.slice(0, 3))],
      ['saveCache', () => e.saveCache()],
      ['restoreCache', () => e.restoreCache(snap)],
    ]) {
      const r = await settle(call())
      check(`dispose: a later ${name} rejects with the disposed error at once (not a device loss)`, disposedErr(r) && r.ms < 100, say(r))
    }
    let threw = null
    try { e.resetCache() } catch (err) { threw = err }
    check('dispose: resetCache afterwards does not throw (as in 0.30.0)', threw === null, String(threw))
    const li = await settle(e.lost)
    check("dispose: engine.lost resolves 'destroyed', onDeviceLost not called", li.value?.reason === 'destroyed' && lostCb.length === 0, JSON.stringify(li.value))
    for (const mode of ['greedy', 'sampled']) {
      const e2 = await createEngine({ modelUrl: synth, tune: false })
      let n = 0, tD = 0
      const p = e2.generate(ids, { maxTokens: 400, ...(mode === 'sampled' ? { temperature: 0.7, seed: 1 } : {}), onToken: () => { if (++n === 3) { tD = performance.now(); e2.dispose() } } })
      const q = e2.generate(ids, { maxTokens: 4 })
      const q2 = e2.prefill(ids)
      const r = await settle(p)
      const since = performance.now() - tD
      check(`dispose during a ${mode} generate: it rejects with the disposed error`, disposedErr(r), say(r))
      check(`dispose during a ${mode} generate: within 100 ms of dispose()`, since < 100, `${since.toFixed(1)} ms`)
      const rq = await settle(q), rq2 = await settle(q2)
      check(`dispose during a ${mode} generate: the queued generate and prefill reject with it`, disposedErr(rq) && disposedErr(rq2), `${say(rq)}; ${say(rq2)}`)
    }
    {
      const e3 = await createEngine({ modelUrl: synth, tune: false })
      const long = Array.from({ length: 300 }, (_, i) => synthIds[i % synthIds.length])
      const p = e3.prefill(long)
      setTimeout(() => e3.dispose(), 2)
      const r = await settle(p)
      check('dispose during a prefill: it rejects with the disposed error (0.30.0 resolved as if done)', disposedErr(r), say(r))
    }
  })

  // ── resetCache in the queue ──
  await section('resetCache in the queue', async () => {
    const e = await createEngine({ modelUrl: synth, tune: false })
    const cold = (await e.generate([...ids, ...delta], { maxTokens: 6 })).tokens
    e.resetCache()
    const first = (await e.generate(ids, { maxTokens: 1 })).tokens[0]
    e.resetCache()
    // a turn that stops on its first token on the hybrid: the next reuse turn rebuilds the
    // recurrent state first (an await inside the call); a reset made meanwhile waits for it
    const t1 = await e.generate(ids, { maxTokens: 6, stopTokens: [first] })
    check('reset race: the first turn stops on its first token', t1.tokens.length === 0)
    const p = e.generate(delta, { maxTokens: 6, reuseCache: true })
    setTimeout(() => e.resetCache(), 0)
    const r = await settle(p)
    check('reset race: a reset during a reuse turn\'s state rebuild waits; the turn continues the conversation', r.value && same(r.value.tokens, cold), r.value ? `[${r.value.tokens}] vs cold [${cold}]` : say(r))
    check('reset race: the reset lands after it (empty conversation)', e.contextTokens === 0 && (await e.saveCache()) === null, `contextTokens ${e.contextTokens}`)
    await e.generate(ids, { maxTokens: 4 })
    const want = e.contextTokens
    const s = e.saveCache()
    setTimeout(() => e.resetCache(), 0)
    const snap = (await settle(s)).value
    check('reset race: a reset during a snapshot\'s readback waits; the snapshot holds the conversation', snap && snap.ids.length === want, snap ? `${snap.ids.length} ids, ${snap.data.byteLength} bytes` : 'no snapshot')
    // program order: restoreCache, then resetCache (not awaited in between) ends empty
    const rr = e.restoreCache(snap)
    e.resetCache()
    check('reset right after an unawaited restoreCache: contextTokens reads 0 at once', e.contextTokens === 0)
    await settle(rr)
    check('reset right after an unawaited restoreCache: empty once both ran', e.contextTokens === 0 && (await e.saveCache()) === null)
    // a reset followed by a prefill behaves as before
    e.resetCache()
    await e.prefill(ids)
    check('a reset followed by a prefill: the prefilled conversation', e.contextTokens === ids.length, String(e.contextTokens))
    e.dispose()
  })

  // ── inputs ──
  await section('inputs', async () => {
    const e = await createEngine({ modelUrl: synth, tune: false })
    const base = (await e.generate(ids, { maxTokens: 6 })).tokens
    const cont = (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
    e.resetCache()
    // each refused call leaves the conversation as it was: a reuse turn after it gives `cont`;
    // and it rejects at once (0.30.1 waited LOST_GRACE_MS, 250 ms, for a device loss first)
    const waits = []
    const refused = async (name, call, re) => {
      e.resetCache()
      await e.generate(ids, { maxTokens: 6 })
      const r = await settle(call())
      waits.push([name, r.ms])
      const after = await settle(e.generate(delta, { maxTokens: 6, reuseCache: true }))
      check(`refused: ${name}`, !!r.error && re.test(String(r.error.message)) && after.value && same(after.value.tokens, cont), `${say(r)} | reuse after: ${after.value ? (same(after.value.tokens, cont) ? 'same' : `[${after.value.tokens}]`) : say(after)}`)
    }
    const G = (o, p = ids) => () => e.generate(p, o)
    await refused('ids with -1', G({ maxTokens: 4 }, [...delta, -1]), /token id -1/)
    await refused('ids with the vocabulary size', G({ maxTokens: 4 }, [...delta, 256]), /token id 256/)
    await refused('ids with NaN', G({ maxTokens: 4 }, [...delta, NaN]), /token id NaN/)
    await refused('ids with null', G({ maxTokens: 4 }, [...delta, null]), /token id null/)
    await refused('ids undefined', () => e.generate(undefined, { maxTokens: 4 }), /must be an array/)
    await refused('ids as a string', () => e.generate('1,2,3', { maxTokens: 4 }), /must be an array/)
    await refused('maxTokens NaN', G({ maxTokens: NaN }), /maxTokens/)
    await refused('topK 10.5 when sampling', G({ maxTokens: 4, temperature: 0.7, seed: 1, topK: 10.5 }), /topK/)
    await refused('topK NaN when sampling', G({ maxTokens: 4, temperature: 0.7, seed: 1, topK: NaN }), /topK/)
    await refused('repetitionPenalty 0', G({ maxTokens: 4, repetitionPenalty: 0 }), /repetitionPenalty/)
    await refused('repetitionPenalty -1', G({ maxTokens: 4, temperature: 0.7, repetitionPenalty: -1 }), /repetitionPenalty/)
    await refused('repetitionPenalty NaN', G({ maxTokens: 4, temperature: 0.7, repetitionPenalty: NaN }), /repetitionPenalty/)
    await refused('seed Infinity', G({ maxTokens: 4, temperature: 0.7, seed: Infinity }), /seed/)
    await refused('prefill with an id past the vocabulary', () => e.prefill([...ids, 300]), /token id 300/)
    await refused('forward with -1', () => e.forward([1, -1]), /token id -1/)
    await refused('generate with no tokens', () => e.generate([], { maxTokens: 4 }), /no tokens/)
    await refused('prefill with no tokens', () => e.prefill([]), /no tokens/)
    await refused('saveCache with a delta on the hybrid', () => e.saveCache({ from: 3 }), /delta/)
    await refused('restoreCache of version 9', () => e.restoreCache({ version: 9 }), /version/)
    {
      const worst = waits.reduce((a, b) => (b[1] > a[1] ? b : a))
      check(`refused calls reject at once, not after the wait for a device loss (${waits.length} calls, under 100 ms each)`, worst[1] < 100, `slowest: ${worst[0]} ${worst[1].toFixed(1)} ms`)
    }
    // what the caller's callbacks throw reaches the caller at once, as the same error
    for (const [name, o] of [['greedy', {}], ['sampled on the GPU', { temperature: 0.7, seed: 1 }], ['sampled on the CPU', { temperature: 0.7, seed: 1, penaltyLastN: 8, repetitionPenalty: 1.1 }]]) {
      const mine = new Error('from onToken')
      let n = 0, t = 0
      e.resetCache()
      const r = await settle(e.generate(ids, { maxTokens: 20, ...o, onToken: () => { if (++n === 3) { t = performance.now(); throw mine } } }))
      const since = performance.now() - t
      check(`an onToken that throws (${name}): the call rejects with that error within 100 ms`, r.error === mine && since < 100, `${say(r)}; ${since.toFixed(1)} ms after the throw`)
    }
    {
      const mine = new Error('from candidateFilter')
      let n = 0, t = 0
      e.resetCache()
      const r = await settle(e.generate(ids, { maxTokens: 20, candidateFilter: (c) => { if (++n === 3) { t = performance.now(); throw mine } return Array.from(c) } }))
      const since = performance.now() - t
      check('a candidateFilter that throws: the call rejects with that error within 100 ms', r.error === mine && since < 100, `${say(r)}; ${since.toFixed(1)} ms after the throw`)
      e.resetCache()
      const g = await settle(e.generate(ids, { maxTokens: 6, candidateFilter: (c) => Array.from(c), onToken: () => {} }))
      check('callbacks that do not throw: the same tokens', g.value && same(g.value.tokens, base), g.value ? `[${g.value.tokens}]` : say(g))
    }
    // still accepted, with the tokens 0.30.0 gave (or, where 0.30.0 threw, those of the whole count)
    const toks = async (o, p = ids) => {
      e.resetCache()
      const r = await settle(e.generate(p, o))
      return r.value ? r.value.tokens : [say(r)]
    }
    const eq = async (name, a, b) => { const x = await a, y = await b; check(`accepted: ${name}`, same(x, y), `[${x}] vs [${y}]`) }
    await eq('ids as a Uint32Array', toks({ maxTokens: 6 }, Uint32Array.from(ids)), toks({ maxTokens: 6 }))
    await eq('an id of 1.5 reads as 1', toks({ maxTokens: 6 }, [...ids, 1.5]), toks({ maxTokens: 6 }, [...ids, 1]))
    await eq('an id as a numeric string', toks({ maxTokens: 6 }, [...ids.slice(0, -1), String(ids.at(-1))]), toks({ maxTokens: 6 }))
    await eq('maxTokens 10.5 = 11 (greedy; 0.30.0 threw)', toks({ maxTokens: 10.5 }), toks({ maxTokens: 11 }))
    await eq('maxTokens 10.5 = 11 (sampled on the GPU; 0.30.0 threw)', toks({ maxTokens: 10.5, temperature: 0.7, seed: 3 }), toks({ maxTokens: 11, temperature: 0.7, seed: 3 }))
    await eq('maxTokens 10.5 = 11 (sampled on the CPU; 0.30.0 gave garbage)', toks({ maxTokens: 10.5, temperature: 0.7, seed: 3, penaltyLastN: 8, repetitionPenalty: 1.1 }), toks({ maxTokens: 11, temperature: 0.7, seed: 3, penaltyLastN: 8, repetitionPenalty: 1.1 }))
    await eq('maxTokens 0.5 prefills only (as 0)', toks({ maxTokens: 0.5 }), Promise.resolve([]))
    await eq('maxTokens -3 prefills only', toks({ maxTokens: -3 }), Promise.resolve([]))
    await eq('topK 10.5 when greedy (unused)', toks({ maxTokens: 6, topK: 10.5 }), Promise.resolve(base))
    await eq('topK Infinity when sampling = any topK past the vocabulary', toks({ maxTokens: 6, temperature: 0.7, seed: 3, topK: Infinity }), toks({ maxTokens: 6, temperature: 0.7, seed: 3, topK: 1e6 }))
    await eq('seed NaN = seed 0', toks({ maxTokens: 6, temperature: 0.7, seed: NaN }), toks({ maxTokens: 6, temperature: 0.7, seed: 0 }))
    await eq('temperature 1e-39 = greedy (0.30.0: the last candidate every step)', toks({ maxTokens: 6, temperature: 1e-39, seed: 3 }), Promise.resolve(base))
    await eq('noRepeatNgramSize 0.5 bans nothing', toks({ maxTokens: 6, noRepeatNgramSize: 0.5 }), Promise.resolve(base))
    // error paths of the diagnostics: a token count the buffers cannot take fails the call and
    // leaves nothing behind (0.30.0: an Infinity left the profiling switch on, so the next turn
    // that does not set it - a CPU-sampled one, a prefill - ran every kernel as one workgroup; a
    // NaN left the KV growth's error scope pushed)
    {
      const cpu = { maxTokens: 6, temperature: 0.7, seed: 3, penaltyLastN: 8, repetitionPenalty: 1.1 }
      const want = await toks(cpu)
      const r1 = await settle(e.profileDecode(ids, Infinity, new Set()))
      await eq('profileDecode with Infinity tokens fails and leaves the next CPU-sampled turn as it was', toks(cpu), Promise.resolve(want))
      const r2 = await settle(e.profileDecode(ids, NaN))
      const scope = await settle(e.device.popErrorScope())
      check('profileDecode with NaN tokens fails and leaves no error scope pushed', !!r1.error && !!r2.error && !!scope.error, `${say(r1)}; ${say(r2)}; popErrorScope after: ${say(scope)}`)
      // an error from the GPU side (a buffer of that size) is not one the engine can tell from a
      // device loss's first symptom: it still waits for a loss before it is thrown
      check('an error from the GPU side still waits for a device loss (250 ms)', r1.ms >= 240 && r2.ms >= 240, `${r1.ms.toFixed(1)} / ${r2.ms.toFixed(1)} ms`)
    }
    // snapshots: a Uint8Array or Float32Array view of the bytes restores like the ArrayBuffer
    e.resetCache()
    await e.generate(ids, { maxTokens: 6 })
    const snap = await e.saveCache()
    const after = async () => (await e.generate(delta, { maxTokens: 6, reuseCache: true })).tokens
    await e.restoreCache(snap)
    const ref = await after()
    await e.restoreCache({ ...snap, data: new Uint8Array(snap.data) })
    await eq('restoreCache with the data as a Uint8Array', after(), Promise.resolve(ref))
    await e.restoreCache({ ...snap, data: new Float32Array(snap.data) })
    await eq('restoreCache with the data as a Float32Array (0.30.0 read it at the wrong offsets)', after(), Promise.resolve(ref))
    await refused('restoreCache without data', () => e.restoreCache({ ...snap, data: undefined }), /must be an ArrayBuffer/)
    await refused('restoreCache with an id past the vocabulary', () => e.restoreCache({ ...snap, ids: [...snap.ids.slice(0, -1), 999] }), /token id 999/)
    e.dispose()
    for (const [name, o, re] of [['syncSteps 2.5', { syncSteps: 2.5 }, /syncSteps/], ['syncSteps NaN', { syncSteps: NaN }, /syncSteps/], ['syncSteps Infinity', { syncSteps: Infinity }, /syncSteps/], ['maxSeqLen NaN', { maxSeqLen: NaN }, /maxSeqLen/]]) {
      const r = await settle(createEngine({ modelUrl: synth, tune: false, ...o }))
      if (r.value) r.value.dispose()
      check(`createEngine refuses ${name} before loading`, !!r.error && re.test(String(r.error.message)), say(r))
    }
    {
      const e2 = await createEngine({ modelUrl: synth, tune: false, maxSeqLen: 100.5, syncSteps: 0 })
      const g = await e2.generate(ids, { maxTokens: Infinity })
      check('createEngine: maxSeqLen 100.5 is a window of 100, syncSteps 0 runs as 1, and maxTokens Infinity fills the window', e2.capabilities.maxSeqLen === 100 && g.tokens.length === 100 - ids.length, `maxSeqLen ${e2.capabilities.maxSeqLen}, ${g.tokens.length} tokens`)
      e2.dispose()
    }
  })

  // ── refusal messages, character for character ──
  // Every refusal the engine's calls make, with the error type and the message text 0.30.2
  // gave for the same input (0.30.3 builds these messages from shared pieces; DIST=<0.30.2's
  // dist> passes the same rows). The 1.7B section below covers the dense-only and rolling-window
  // ones. Unreachable, so not here: embeds under overflow 'sinks' (a dense model refuses embeds
  // first, and the hybrid refuses 'sinks' at load).
  const exact = async (name, call, type, msg) => {
    const r = await settle(call())
    check(`refusal message: ${name}`, !!r.error && r.error.constructor === globalThis[type] && r.error.message === msg, r.error ? `${r.error.constructor?.name}: ${r.error.message}` : say(r))
  }
  await section('refusal messages', async () => {
    const e = await createEngine({ modelUrl: synth, tune: false, maxSeqLen: 64 })
    const long = Array.from({ length: 70 }, (_, i) => synthIds[i % synthIds.length])
    const G = (p, o = {}) => () => e.generate(p, { maxTokens: 4, ...o })
    await exact('ids not an array', G(undefined), 'TypeError', 'generate: token ids must be an array')
    await exact('an id past the vocabulary', G([1, 300]), 'RangeError', 'generate: token id 300 at 1 is not in [0, 256)')
    await exact('maxTokens NaN', G(ids, { maxTokens: NaN }), 'RangeError', 'generate: invalid maxTokens NaN')
    await exact('seed Infinity', G(ids, { temperature: 0.7, seed: Infinity }), 'RangeError', 'generate: invalid seed Infinity')
    await exact('topK 10.5', G(ids, { temperature: 0.7, topK: 10.5 }), 'RangeError', 'generate: invalid topK 10.5 (a whole number)')
    await exact('repetitionPenalty 0', G(ids, { repetitionPenalty: 0 }), 'RangeError', 'generate: invalid repetitionPenalty 0 (above 0)')
    await exact('dryMultiplier with promptLookup', G(ids, { dryMultiplier: 1, promptLookup: true }), 'Error', 'bitgpu: dryMultiplier/topNSigma are not supported with promptLookup (they need per-position statistics; auto simply disables lookup)')
    await exact('promptLookup on the hybrid', G(ids, { promptLookup: true }), 'Error', "bitgpu: promptLookup is not supported on the qwen3_5 hybrid backbone (rejected drafts would corrupt the linear-attention recurrent state); use promptLookup: 'auto' or omit it")
    await exact('generate with no tokens', G([]), 'Error', 'generate: no tokens to process')
    await exact('generate past maxSeqLen', G(long), 'Error', 'generate: prompt length 70 exceeds maxSeqLen 64; trim history or raise maxSeqLen')
    await exact('a candidateFilter that permits nothing', G(ids, { candidateFilter: () => [] }), 'Error', 'bitgpu: candidateFilter permitted no token in the entire vocabulary')
    const row = new Float32Array(256)
    await exact('embeds grid', G(ids, { embeds: [{ at: 0, grid: [0, 1], rows: row }] }), 'Error', 'generate: embeds grid must be [columns, lines] of positive integers')
    await exact('embeds rows', G(ids, { embeds: [{ at: 0, grid: [1, 1], rows: new Float32Array(3) }] }), 'Error', 'generate: embeds rows must hold 1 x 256 values (got 3)')
    await exact('embeds at', G(ids, { embeds: [{ at: 100, grid: [1, 1], rows: row }] }), 'Error', 'generate: embeds at 100 (1 rows) does not fit the 12 prompt tokens, or overlaps another block')
    await exact('prefill with no tokens', () => e.prefill([]), 'Error', 'prefill: no tokens to process')
    await exact('prefill past maxSeqLen', () => e.prefill(long), 'Error', 'prefill: sequence length 70 exceeds maxSeqLen 64')
    await exact('prefill embeds grid', () => e.prefill(ids, { embeds: [{ at: 0, grid: [1, 0.5], rows: row }] }), 'Error', 'prefill: embeds grid must be [columns, lines] of positive integers')
    await exact('forward with -1', () => e.forward([1, -1]), 'RangeError', 'forward: token id -1 at 1 is not in [0, 256)')
    await exact('forward with no tokens', () => e.forward([]), 'Error', 'forward: no tokens to process')
    await exact('forward past maxSeqLen', () => e.forward(long), 'Error', 'forward: sequence length 70 exceeds maxSeqLen 64')
    await e.generate(ids, { maxTokens: 4 })
    const snap = await e.saveCache()
    await exact('saveCache delta on the hybrid', () => e.saveCache({ from: 3 }), 'Error', 'saveCache: delta snapshots ({ from }) are not supported for the qwen3_5 hybrid backbone')
    const R = (s) => () => e.restoreCache(s)
    await exact('restoreCache of nothing', R(undefined), 'Error', 'restoreCache: unsupported snapshot version undefined')
    await exact('restoreCache of version 9', R({ ...snap, version: 9 }), 'Error', 'restoreCache: unsupported snapshot version 9')
    await exact("restoreCache of a 'sinks' snapshot", R({ ...snap, version: 2 }), 'Error', "restoreCache: snapshot was saved under overflow 'sinks' (unroped keys); this engine runs overflow 'error'")
    await exact('restoreCache of another kvCache', R({ ...snap, kvCache: 'q8' }), 'Error', "restoreCache: snapshot was saved under kvCache 'q8' but this engine runs 'f32' - snapshots do not convert across modes")
    await exact('restoreCache of another model', R({ ...snap, model: { ...snap.model, layers: 5 } }), 'Error', 'restoreCache: snapshot is from a different model (architecture mismatch)')
    await exact('restoreCache with no ids', R({ ...snap, ids: [] }), 'Error', 'restoreCache: snapshot holds no tokens')
    await exact('restoreCache with an id past the vocabulary', R({ ...snap, ids: [1, 999] }), 'RangeError', 'restoreCache: token id 999 at 1 is not in [0, 256)')
    await exact('restoreCache without data', R({ ...snap, data: undefined }), 'TypeError', 'restoreCache: snapshot data must be an ArrayBuffer')
    await exact('restoreCache embeds rows', R({ ...snap, embeds: [{ at: 0, grid: [1, 1], rows: null }] }), 'Error', 'restoreCache: embeds rows must hold 1 x 256 values (got undefined)')
    await exact('restoreCache delta on the hybrid', R({ ...snap, base: 3 }), 'Error', 'restoreCache: delta snapshots are not supported for the qwen3_5 hybrid backbone')
    await exact('restoreCache past maxSeqLen', R({ ...snap, ids: long }), 'Error', 'restoreCache: snapshot needs 70 cache slots but maxSeqLen is 64')
    await exact('restoreCache of the wrong size', R({ ...snap, data: new ArrayBuffer(8) }), 'Error', `restoreCache: snapshot data is 8 bytes, expected ${snap.data.byteLength}`)
    e.dispose()
  })

  // ── stored tuning records ──
  await section('stored tuning records', async () => {
    const idb = () => new Promise((res, rej) => { const r = indexedDB.open('bitgpu', 1); r.onupgradeneeded = () => r.result.createObjectStore('tune'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error) })
    const op = async (mode, fn) => { const db = await idb(); try { return await new Promise((res, rej) => { const tx = db.transaction('tune', mode); const q = fn(tx.objectStore('tune')); tx.oncomplete = () => res(q?.result); tx.onerror = () => rej(tx.error) }) } finally { db.close() } }
    const synthKeys = async () => (await op('readonly', (s) => s.getAllKeys())).filter((k) => /\|w1\|g128\|mb8\|h256\|i512\|v256\|L4$/.test(k))
    const valid = (v) => !!v && typeof v === 'object' && typeof v.checked === 'boolean' && v.shapes && typeof v.shapes === 'object' && Object.values(v.shapes).every((s) => Array.isArray(s) && s.length === 2 && s.every((x) => Number.isInteger(x) && x >= 1 && x <= 16))
    for (const k of await synthKeys()) await op('readwrite', (s) => s.delete(k)) // (Safari keeps its profile: records of other browser versions)
    let e = await createEngine({ modelUrl: synth })
    await new Promise((res) => setTimeout(res, 200)) // the record is stored after the load returns
    const int8 = e.capabilities.activation
    const want = (await e.generate(ids, { maxTokens: 8 })).tokens
    e.dispose()
    const [key, ...more] = await synthKeys()
    check('tuning: the synthetic model has integer decode and one stored record', int8 === 'int8' && !!key && more.length === 0, `${int8}; ${key ? 1 + more.length : 0} records`)
    if (key) {
      const good = await op('readonly', (s) => s.get(key))
      for (const [name, rec] of [
        ['shapes of strings', { shapes: { head: ['a', 'b'] }, checked: true, rows: true }],
        ['a shape with NaN', { shapes: { head: [NaN, 4] }, checked: true, rows: true }],
        ['a shape with a huge number', { shapes: { '0:256': [1e9, 1e9] }, checked: true, rows: true }],
        ['checked missing', { shapes: good.shapes, rows: true }],
        ['shapes missing', { checked: true, rows: true }],
        ['a mode that does not exist', { shapes: { '7:256': [1, 4] }, checked: true, rows: true }],
        ['a string', 'pop3'],
      ]) {
        await op('readwrite', (s) => s.put(rec, key))
        const r = await settle(createEngine({ modelUrl: synth }), 30000)
        const g = r.value ? (await r.value.generate(ids, { maxTokens: 8 })).tokens : []
        const act = r.value?.capabilities.activation
        r.value?.dispose()
        await new Promise((res) => setTimeout(res, 200))
        const now = await op('readonly', (s) => s.get(key))
        check(`tuning: a stored record with ${name} is replaced and the load works`, r.value && act === 'int8' && same(g, want) && valid(now), r.value ? `${act}; stored now ${JSON.stringify(now).slice(0, 80)}` : say(r))
      }
      await op('readwrite', (s) => s.put({ ...good, note: 'extra' }, key))
      e = await createEngine({ modelUrl: synth })
      check('tuning: a record with an extra field is read (integer decode, the same tokens)', e.capabilities.activation === 'int8' && same((await e.generate(ids, { maxTokens: 8 })).tokens, want))
      e.dispose()
      // a failed check stored before 0.30.2 (no v: 0.30.0 stored one after a check cut short by
      // maxSeqLen under 5) is checked again once, with its shapes kept (no timing); a failed check
      // stored from 0.30.2 on (v) is trusted; a device whose check really fails is stored as
      // failed again after the one recheck, and stays on the float kernels
      {
        const mine = Object.fromEntries(Object.keys(good.shapes).map((k) => [k, [1, 2]]))
        const load = async (rec, hook) => {
          if (rec) await op('readwrite', (s) => s.put(rec, key))
          if (hook) globalThis.__POP_FAULT_LOAD = true
          const r = await settle(createEngine({ modelUrl: synth }), 30000)
          delete globalThis.__POP_FAULT_LOAD
          const g = r.value ? (await r.value.generate(ids, { maxTokens: 8 })).tokens : []
          const act = r.value?.capabilities.activation
          r.value?.dispose()
          await new Promise((res) => setTimeout(res, 200))
          return { act, g, now: await op('readonly', (s) => s.get(key)), r }
        }
        const sameShapes = (a, b) => JSON.stringify(a) === JSON.stringify(b)
        let x = await load({ shapes: mine, checked: false, rows: false })
        check('tuning: a failed check stored without v (0.30.1 and earlier) is checked again: integer decode, the same tokens', x.act === 'int8' && same(x.g, want), `${x.act}; [${x.g}]`)
        check('tuning: ... its shapes are kept (no timing) and the record now says passed, with v', x.now?.checked === true && x.now?.rows === true && x.now?.v === 2 && sameShapes(x.now?.shapes, mine), JSON.stringify(x.now))
        x = await load({ shapes: mine, checked: false, rows: false, v: 2 })
        check('tuning: a failed check stored with v is trusted: the float kernels, the record kept', x.act === 'f32' && x.now?.checked === false && x.now?.v === 2, `${x.act}; ${JSON.stringify(x.now)}`)
        x = await load({ shapes: mine, checked: false, rows: false }, true)
        check('tuning: a failed check without v on a device that fails it again: the float kernels, stored as failed with v', x.act === 'f32' && x.now?.checked === false && x.now?.v === 2 && sameShapes(x.now?.shapes, mine), `${x.act}; ${JSON.stringify(x.now)}`)
        x = await load(null)
        check('tuning: ... and the next load trusts it (the float kernels, no check)', x.act === 'f32' && x.now?.checked === false, `${x.act}; ${JSON.stringify(x.now)}`)
      }
      // maxSeqLen under the self-check's 5 tokens: no failed check stored for the model
      await op('readwrite', (s) => s.delete(key))
      e = await createEngine({ modelUrl: synth, maxSeqLen: 2 })
      const small = e.capabilities.activation
      const g2 = (await e.generate(ids.slice(0, 1), { maxTokens: 1 })).tokens
      e.dispose()
      await new Promise((res) => setTimeout(res, 200))
      const stored = await op('readonly', (s) => s.get(key))
      e = await createEngine({ modelUrl: synth })
      const next = e.capabilities.activation
      e.dispose()
      await new Promise((res) => setTimeout(res, 200))
      check('tuning: maxSeqLen 2 loads with integer decode and stores no record', small === 'int8' && g2.length === 1 && stored === undefined, `${small}; stored ${JSON.stringify(stored)}`)
      check('tuning: the next load (default maxSeqLen) checks, stores a passed check and runs integer decode', next === 'int8' && (await op('readonly', (s) => s.get(key)))?.checked === true, next)
    }
  })

  // ── pooled buffers ──
  await section('pooled buffers', async () => {
    let live = 0
    const cb0 = GPUDevice.prototype.createBuffer
    const d0 = GPUBuffer.prototype.destroy
    const dead = new WeakSet()
    GPUDevice.prototype.createBuffer = function (...a) { live++; return cb0.apply(this, a) }
    GPUBuffer.prototype.destroy = function () { if (!dead.has(this)) { dead.add(this); live-- } return d0.call(this) }
    try {
      const e = await createEngine({ modelUrl: synth, tune: false })
      const step = async (pop) => { e.debugPop(pop); e.resetCache(); await e.generate(ids, { maxTokens: 12 }) }
      await step(true)
      await step(false)
      const l0 = live
      for (let i = 0; i < 4; i++) { await step(true); await step(false) }
      check('pooled buffers: switching integer decode off and on four times leaves no buffer behind', live === l0, `${live - l0} more live buffers`)
      e.dispose()
    } finally {
      GPUDevice.prototype.createBuffer = cb0
      GPUBuffer.prototype.destroy = d0
    }
  })

  // ── the buffer wake (WebKit) forced on every call ──
  // globalThis.__WAKE_MS = 0 (read at creation) makes every call, and the load-time check, first
  // read one word of each of the engine's buffers in small waited submissions, as WebKit does
  // after a pause: the same tokens, logits (bit for bit) and snapshot bytes as without it, more
  // submissions, and no buffer left behind.
  const wakeSame = async (url, label, P, D) => {
    const subs = { n: 0 }
    const sub0 = GPUQueue.prototype.submit
    GPUQueue.prototype.submit = function (...a) { subs.n++; return sub0.apply(this, a) }
    let live = 0
    const cb0 = GPUDevice.prototype.createBuffer
    const d0 = GPUBuffer.prototype.destroy
    const gone = new WeakSet()
    GPUDevice.prototype.createBuffer = function (...a) { live++; return cb0.apply(this, a) }
    GPUBuffer.prototype.destroy = function () { if (!gone.has(this)) { gone.add(this); live-- } return d0.call(this) }
    const bits = (f) => Array.from(new Uint32Array(f.buffer, f.byteOffset, f.length))
    const run = async (wake) => {
      if (wake) globalThis.__WAKE_MS = 0
      const e = await createEngine({ modelUrl: url, tune: false })
      delete globalThis.__WAKE_MS
      const out = {}
      const s0 = subs.n
      out.greedy = (await e.generate(P, { maxTokens: 8 })).tokens
      out.reuse = (await e.generate(D, { maxTokens: 6, reuseCache: true })).tokens
      out.subs = subs.n - s0
      const snap = await e.saveCache()
      out.snap = Array.from(new Uint8Array(snap.data))
      e.resetCache()
      out.gpuSampled = (await e.generate(P, { maxTokens: 8, temperature: 0.7, seed: 5 })).tokens
      out.cpuSampled = (await e.generate(P, { maxTokens: 8, temperature: 0.7, seed: 5, penaltyLastN: 8, repetitionPenalty: 1.1 })).tokens
      await e.restoreCache(snap)
      out.restored = (await e.generate(D, { maxTokens: 6, reuseCache: true })).tokens
      await e.prefill(P)
      out.afterPrefill = (await e.generate(D, { maxTokens: 6, reuseCache: true })).tokens
      out.logits = bits((await e.forward(P.slice(0, 6))).logits)
      const l0 = live
      for (let i = 0; i < 3; i++) {
        e.resetCache()
        await e.generate(P, { maxTokens: 4 })
        await e.saveCache()
      }
      out.leaked = live - l0
      e.dispose()
      return out
    }
    try {
      const off = await run(false)
      const on = await run(true)
      for (const k of ['greedy', 'reuse', 'gpuSampled', 'cpuSampled', 'restored', 'afterPrefill']) check(`wake forced (${label}): ${k} tokens as without it`, same(on[k], off[k]), `[${on[k]}] vs [${off[k]}]`)
      check(`wake forced (${label}): forward logits bit for bit as without it`, same(on.logits, off.logits), `${on.logits.length} values, first difference at ${on.logits.findIndex((v, i) => v !== off.logits[i])}`)
      check(`wake forced (${label}): snapshot bytes as without it`, same(on.snap, off.snap), `${on.snap.length} bytes`)
      check(`wake forced (${label}): the wake ran (more submissions)`, on.subs > off.subs, `${on.subs} submissions for two turns, ${off.subs} without it`)
      check(`wake forced (${label}): no buffer left behind after three more calls`, on.leaked === 0 && off.leaked === 0, `${on.leaked} with the wake, ${off.leaked} without`)
    } finally {
      GPUQueue.prototype.submit = sub0
      GPUDevice.prototype.createBuffer = cb0
      GPUBuffer.prototype.destroy = d0
    }
  }
  await section('wake forced', () => wakeSame(synth, 'synthetic hybrid', ids, delta))

  // ── a prefill aborted between two of its submissions (0.32.0) ──
  // Outside WebKit a prefill segment is submitted a layer at a time and an abort lands between
  // two submissions. The aborted call settles with no tokens, the conversation is dropped (the
  // K/V and the recurrent state are half written) and the next call, reusing or not, gives what a
  // fresh engine gives. Submitting per layer changes no value: K/V and state equal the whole-
  // segment submission's bit for bit.
  const hashOf = (ab) => { const u = new Uint32Array(ab); let h = 2166136261; for (let i = 0; i < u.length; i++) { h ^= u[i]; h = Math.imul(h, 16777619) >>> 0 } return h }
  const abortMid = async (url, name, prompt, next, layers) => {
    const fresh = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024 })
    const want = (await fresh.generate(next, { maxTokens: 8 })).tokens
    fresh.dispose()
    const e = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024 })
    const sub = GPUQueue.prototype.submit
    try {
      // WebKit submits a segment whole (segments sized by time, from a 4-token probe): there the
      // abort lands at the end of the segment the submission belongs to
      const webkit = /AppleWebKit/.test(navigator.userAgent) && !/Chrome|Chromium|Edg\//.test(navigator.userAgent)
      const cases = webkit ? [['at the end of its first segment', 1], ['at the end of its third segment', 3]] : [['in its first segment', 2], ['in its second segment', layers + 2]]
      for (const [where, k] of cases) {
        let n = 0
        const ac = new AbortController()
        GPUQueue.prototype.submit = function (cbs) { const r = sub.call(this, cbs); if (++n === k) ac.abort(); return r }
        e.resetCache()
        n = 0
        const r = await settle(e.generate(prompt, { maxTokens: 8, signal: ac.signal }), 60000)
        GPUQueue.prototype.submit = sub
        const fell = n < layers * 2 // it stopped submitting long before the prompt's two segments were through
        check(`${name}: a prefill aborted after its submission ${k} (${where}) settles with no tokens and drops the conversation`, !r.error && !r.timeout && r.value.tokens.length === 0 && e.contextTokens === 0 && fell, `${say(r)}, ${n} submissions, contextTokens ${e.contextTokens}`)
        const g1 = (await e.generate(next, { maxTokens: 8 })).tokens
        e.resetCache()
        await settle(e.generate(prompt, { maxTokens: 8, signal: AbortSignal.abort() }))
        let m = 0
        const ac2 = new AbortController()
        GPUQueue.prototype.submit = function (cbs) { const r2 = sub.call(this, cbs); if (++m === k) ac2.abort(); return r2 }
        await settle(e.generate(prompt, { maxTokens: 8, signal: ac2.signal }), 60000)
        GPUQueue.prototype.submit = sub
        const g2 = (await e.generate(next, { maxTokens: 8, reuseCache: true })).tokens
        check(`${name}: after it, the next call and a reuseCache call give a fresh engine's tokens`, same(g1, want) && same(g2, want), `[${g1}] / [${g2}] vs [${want}]`)
      }
      // per-layer submissions vs one submission per segment: the same K/V and recurrent state
      e.resetCache()
      await e.generate(prompt, { maxTokens: 0 })
      const a = hashOf((await e.saveCache()).data)
      globalThis.__PREFILL_SPLIT = false
      e.resetCache()
      await e.generate(prompt, { maxTokens: 0 })
      const b = hashOf((await e.saveCache()).data)
      delete globalThis.__PREFILL_SPLIT
      check(`${name}: a ${prompt.length}-token prefill submitted a layer at a time leaves the K/V and recurrent state of one submission per segment, bit for bit`, a === b, `${a.toString(16)} vs ${b.toString(16)}`)
    } finally {
      GPUQueue.prototype.submit = sub
      delete globalThis.__PREFILL_SPLIT
      e.dispose()
    }
  }
  await section('abort mid-prefill', () => abortMid(synth, 'synthetic hybrid', [...synthIds, ...synthIds.slice(0, 40)], synthIds.slice(40, 60), 4))

  // ── reusePrefix and recurrent-state checkpoints (0.32.0) ──
  // A call with reusePrefix keeps what the cache holds exactly of the whole prompt and prefills
  // the rest; its result must equal a cold prefill of the whole prompt: the tokens, and the cache
  // bytes (K/V and recurrent state) a snapshot reads back. The cold run is the same engine after
  // forward() (which clobbers the cache from position 0) without reusePrefix.
  // Checkpoint buffers are counted by size (a checkpoint's bytes) and usage (copy only).
  const ckAcct = () => {
    const cb0 = GPUDevice.prototype.createBuffer, d0 = GPUBuffer.prototype.destroy
    const live = new Set(), all = { made: 0 }
    let size = -1
    GPUDevice.prototype.createBuffer = function (d) {
      const b = cb0.call(this, d)
      if (d.size === size && d.usage === (GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)) { live.add(b); all.made++ }
      return b
    }
    GPUBuffer.prototype.destroy = function () { live.delete(this); return d0.call(this) }
    return { setSize: (n) => (size = n), live: () => live.size, made: () => all.made, done: () => { GPUDevice.prototype.createBuffer = cb0; GPUBuffer.prototype.destroy = d0 } }
  }
  const reuseCase = async (e, name, prompt, want, o = {}) => {
    const r = await e.generate(prompt, { maxTokens: 8, reusePrefix: true, ...o })
    const snapR = hashOf((await e.saveCache()).data)
    await e.forward([1, 2])
    const c = await e.generate(prompt, { maxTokens: 8, ...o })
    const snapC = hashOf((await e.saveCache()).data)
    check(`${name}: reusePrefix kept ${r.reusedTokens} of ${prompt.length} prompt positions and gives a cold prefill's tokens and cache bytes`, want(r.reusedTokens) && same(r.tokens, c.tokens) && snapR === snapC && c.reusedTokens === 0, `reused ${r.reusedTokens}; [${r.tokens}] vs [${c.tokens}]; ${snapR.toString(16)} vs ${snapC.toString(16)}`)
    return r
  }
  const reuseSuite = async (url, label, P, more, dense, extra = {}) => {
    // P: a prompt longer than one 256-token segment; more: other tokens
    const sys = P.slice(0, 120), rest = P.slice(120)
    const acct = ckAcct()
    try {
      const e = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024, ...extra })
      acct.setSize(e.debugReuse.ckBytes)
      check(`${label}: a new engine holds no checkpoint buffer`, acct.made() === 0 && e.debugReuse.checkpoints.length === 0)
      await e.prefill(sys)
      check(`${label}: prefill() keeps ${dense ? 'no checkpoint (dense)' : 'one checkpoint at its end, allocated then'}`, dense ? acct.made() === 0 && e.debugReuse.checkpoints.length === 0 : acct.live() === 1 && e.debugReuse.checkpoints.length === 1 && e.debugReuse.checkpoints[0].pos === sys.length - 1, `${acct.live()} live, ${JSON.stringify(e.debugReuse.checkpoints)}`)
      const t1 = await e.generate(rest, { maxTokens: 12, reuseCache: true })
      const conv = [...sys, ...rest, ...t1.tokens]
      check(`${label}: reusedTokens of a reuseCache turn is the cached prefix it extended`, t1.reusedTokens === sys.length - 1, `${t1.reusedTokens}`)
      const restore = async () => { e.resetCache(); await e.prefill(sys); await e.generate(rest, { maxTokens: 12, reuseCache: true }) }
      await reuseCase(e, `${label}: identical conversation plus a new turn`, [...conv, ...more.slice(0, 10)], (n) => (dense ? n === conv.length - 1 : n === sys.length - 1))
      await restore()
      await reuseCase(e, `${label}: an edit past the first segment (position 300)`, [...conv.slice(0, 300), ...more.slice(0, 7), ...conv.slice(310)], (n) => (dense ? n === 300 : n === sys.length - 1))
      await restore()
      await reuseCase(e, `${label}: an edit inside the generated reply`, [...conv.slice(0, conv.length - 5), ...more.slice(3, 9)], (n) => (dense ? n === conv.length - 5 : n === sys.length - 1))
      await restore()
      await reuseCase(e, `${label}: an edit at position 0`, [more[0] === conv[0] ? more[1] : more[0], ...conv.slice(1)], (n) => n === 0)
      await restore()
      await reuseCase(e, `${label}: the same prompt again (a strict prefix of the cache)`, conv.slice(0, 200), (n) => (dense ? n === 199 : n === sys.length - 1))
      await restore()
      await reuseCase(e, `${label}: sampled with a seed and penalties`, [...conv.slice(0, 250), ...more.slice(0, 5)], (n) => n > 0, { temperature: 0.8, seed: 3, presencePenalty: 0.5, penaltyLastN: 32 })
      if (dense) {
        await restore()
        await reuseCase(e, `${label}: promptLookup`, [...conv, ...conv.slice(130, 150)], (n) => n === conv.length - 1, { promptLookup: true })
      }
      // prefill() of a prefix the rows already hold prefills nothing again: the same cache bytes
      await restore()
      const warm = hashOf((await e.saveCache()).data)
      await e.forward([1, 2])
      await restore()
      const cold = hashOf((await e.saveCache()).data)
      check(`${label}: prefill() of a prefix the cache holds, then a turn: the cache bytes of a cold prefill() and turn`, warm === cold, `${warm.toString(16)} vs ${cold.toString(16)}`)
      // after resetCache() the rows stay: a new conversation with the same prefix keeps it
      await restore()
      e.resetCache()
      await reuseCase(e, `${label}: after resetCache(), a new conversation starting with the prewarmed prefix`, [...sys, ...more.slice(0, 30)], (n) => (dense ? n >= sys.length - 1 : n === sys.length - 1))
      // forward() and restoreCache() leave nothing to reuse
      await restore()
      const snap = await e.saveCache()
      await e.forward([1, 2])
      check(`${label}: forward() drops the exact rows and every checkpoint`, e.debugReuse.rows === 0 && e.debugReuse.checkpoints.length === 0 && acct.live() === 0, JSON.stringify(e.debugReuse))
      await e.restoreCache(snap)
      const rr = await e.generate([...conv.slice(0, 200), ...more.slice(0, 4)], { maxTokens: 4, reusePrefix: true })
      check(`${label}: after restoreCache() reusePrefix keeps nothing of the restored rows (they may not be a prefill's)`, rr.reusedTokens === 0)
      // a prompt longer than maxSeqLen is refused as without reusePrefix
      const long = await settle(e.generate(Array.from({ length: 1100 }, (_, i) => P[i % P.length]), { reusePrefix: true }))
      check(`${label}: a prompt past maxSeqLen is refused with reusePrefix as without it`, !!long.error && /maxSeqLen/.test(String(long.error.message)), say(long))
      e.dispose()
      check(`${label}: dispose() destroys every checkpoint buffer`, acct.live() === 0, `${acct.live()} live of ${acct.made()}`)
      if (!dense) {
        // stateCheckpoints 0: nothing kept, nothing reused, nothing allocated
        const z = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024, stateCheckpoints: 0 })
        const m0 = acct.made()
        await z.prefill(sys)
        await reuseCase(z, `${label}, stateCheckpoints 0: a prompt starting with the prefill() prefix`, [...sys, ...more.slice(0, 20)], (n) => n === 0)
        check(`${label}, stateCheckpoints 0: no checkpoint buffer was allocated`, acct.made() === m0)
        z.dispose()
        // stateCheckpoints 3: the prefill one plus at most two turn checkpoints, spread out
        const t = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024, stateCheckpoints: 3 })
        await t.prefill(sys)
        let p = [...sys]
        const seen = []
        for (let k = 0; k < 5; k++) {
          p = [...p, ...more.slice(k * 9, k * 9 + 30)]
          const g = await t.generate(p, { maxTokens: 6, reusePrefix: true })
          p = [...p, ...g.tokens]
          seen.push(JSON.stringify(t.debugReuse.checkpoints))
        }
        const cs = t.debugReuse.checkpoints
        check(`${label}, stateCheckpoints 3: the prefill checkpoint stays and at most two turn checkpoints are kept (as many buffers live)`, cs.length === 3 && cs[0].prefix && cs[0].pos === sys.length - 1 && !cs[1].prefix && acct.live() === 3, seen.join(' / '))
        await reuseCase(t, `${label}, stateCheckpoints 3: an edit after the second turn checkpoint`, [...p.slice(0, cs[2].pos + 3), ...more.slice(60, 70)], (n) => n === cs[2].pos)
        t.dispose()
        check(`${label}: dispose() destroys the turn checkpoints too`, acct.live() === 0)
      }
    } finally {
      acct.done()
    }
  }
  // (the ternary synthetic hybrid: its integer prefill rows do not depend on the segmentation; the
  // 1-bit one runs its decay / beta projections on the float kernels, so nothing is reused there)
  const synthT = '/examples/model-synth-qwen35-pq2'
  await section('reusePrefix: 1-bit hybrid', async () => {
    const e = await createEngine({ modelUrl: synth, tune: false, maxSeqLen: 1024 })
    await e.prefill(synthIds.slice(0, 100))
    await reuseCase(e, 'synthetic 1-bit hybrid: a prompt starting with the prefill() prefix', [...synthIds.slice(0, 100), ...synthIds.slice(150, 180)], (n) => n === 0)
    check('synthetic 1-bit hybrid: no checkpoint taken', e.debugReuse.checkpoints.length === 0)
    e.dispose()
  })
  await section('reusePrefix', () => reuseSuite(synthT, 'synthetic ternary hybrid', [...synthIds, ...synthIds.slice(0, 80)].map((t, i) => (t + (i > 300 ? 1 : 0)) % 256), synthIds.slice(150, 250).map((t) => (t + 7) % 256), false))
  await section('reusePrefix: pictures', async () => {
    // an embedding block: the same block (position, grid, rows) is kept; other rows in it cut the prefix before it
    const e = await createEngine({ modelUrl: synthT, tune: false, maxSeqLen: 1024, stateCheckpoints: 4 })
    const H = 256
    const block = (v) => ({ at: 60, grid: [2, 2], rows: new Float32Array(4 * H).map((_, i) => Math.sin(i * v)) })
    const P0 = synthIds.slice(0, 150)
    await e.generate(P0, { maxTokens: 4, embeds: [block(0.1)] })
    await e.generate(P0.slice(0, 100), { maxTokens: 2, reusePrefix: true, embeds: [block(0.1)] }) // a checkpoint at 100 (after the block)
    const ckPos = e.debugReuse.checkpoints.map((c) => c.pos)
    await reuseCase(e, 'synthetic ternary hybrid, the same picture', [...P0.slice(0, 120), ...synthIds.slice(200, 210)], (n) => n === 100, { embeds: [block(0.1)] })
    await e.generate(P0.slice(0, 100), { maxTokens: 2, reusePrefix: true, embeds: [block(0.1)] })
    await reuseCase(e, 'synthetic ternary hybrid, another picture at the same place', [...P0.slice(0, 120), ...synthIds.slice(200, 210)], (n) => n < 60, { embeds: [block(0.2)] })
    check('synthetic ternary hybrid: the checkpoint after the picture was taken', ckPos.includes(100), JSON.stringify(ckPos))
    e.dispose()
  })
  await section('reusePrefix: device loss', async () => {
    // a device lost (not disposed): the checkpoint buffers are destroyed with it
    const acct = ckAcct()
    try {
      const e = await createEngine({ modelUrl: synthT, tune: false, maxSeqLen: 1024, stateCheckpoints: 2 })
      acct.setSize(e.debugReuse.ckBytes)
      await e.prefill(synthIds.slice(0, 100))
      await e.generate([...synthIds.slice(0, 100), ...synthIds.slice(120, 150)], { maxTokens: 2, reusePrefix: true })
      const before = acct.live()
      e.device.destroy()
      await e.lost
      check('synthetic ternary hybrid: a lost device takes its checkpoint buffers with it', before === 2 && acct.live() === 0, `${before} live before, ${acct.live()} after`)
      const r = await settle(e.generate(synthIds.slice(0, 20), { reusePrefix: true }))
      check('... and a reusePrefix call afterwards rejects with the DeviceLostError', !!r.error && r.error instanceof DeviceLostError, say(r))
    } finally {
      acct.done()
    }
  })
  await section('reusePrefix: abort', async () => {
    // aborted once its first segment is through (the segment log's first entry): the abort lands
    // in the second segment (between two submissions, or at its start on WebKit), and the rows of
    // the completed first segment stay exact
    const e = await createEngine({ modelUrl: synthT, tune: false, maxSeqLen: 1024 })
    const P = [...synthIds, ...synthIds.slice(0, 80)]
    const ac = new AbortController()
    const log = []
    log.push = function (x) { ac.abort(); return Array.prototype.push.call(this, x) }
    globalThis.__SEG_LOG = log
    try { await e.generate(P, { maxTokens: 4, signal: ac.signal }) } finally { delete globalThis.__SEG_LOG }
    const kept = e.debugReuse.rows
    check('synthetic ternary hybrid: a prefill aborted after its first segment leaves that segment as exact rows', log.length > 0 && kept === log[0][0] && kept < P.length, `rows ${kept}, first segment ${log[0]?.[0]}`)
    await reuseCase(e, 'synthetic ternary hybrid: then reusePrefix on the same prompt', P, (r) => r === 0)
    e.dispose()
  })

  if (!dense) return rows
  await section('1.7B: wake forced', () => wakeSame('/examples/model-1.7b-gguf', '1.7B', denseIds.concat(knownGood.slice(0, 4)), knownGood.slice(4, 10)))

  // ── Bonsai-1.7B ──
  const url = '/examples/model-1.7b-gguf'
  const P = denseIds.concat(knownGood) // "The capital of France is Paris. ..." with its known-good continuation
  await section('1.7B: abort mid-prefill', () => abortMid(url, '1.7B', Array.from({ length: 300 }, (_, i) => P[i % P.length]), knownGood.slice(5, 25), 28))
  await section('1.7B: reusePrefix', () => reuseSuite(url, '1.7B', Array.from({ length: 330 }, (_, i) => (P[i % P.length] + Math.floor(i / P.length) * 17) % 150000), knownGood.map((t) => (t + 11) % 150000).concat(denseIds.map((t) => (t + 5) % 150000), knownGood, knownGood, knownGood), true))
  await section('1.7B: reusePrefix, q8 cache and rows written by decode', async () => {
    const Q = Array.from({ length: 300 }, (_, i) => (P[i % P.length] + Math.floor(i / P.length) * 13) % 150000)
    const e = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024, kvCache: 'q8' })
    const g = await e.generate(Q, { maxTokens: 16 })
    const conv = [...Q, ...g.tokens]
    await reuseCase(e, '1.7B, q8 cache: an edit inside the reply', [...conv.slice(0, 309), ...knownGood.slice(0, 5)], (n) => n === 309)
    e.dispose()
    // where prefill rows and decode steps are not equal bit for bit (the test hook), rows a decode step wrote are not kept
    globalThis.__ROWS_INEXACT = true
    const f = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024 })
    delete globalThis.__ROWS_INEXACT
    const g2 = await f.generate(Q, { maxTokens: 16 })
    const conv2 = [...Q, ...g2.tokens]
    await reuseCase(f, '1.7B, decode rows not equal to prefill rows: an edit inside the reply keeps only the prompt', [...conv2.slice(0, 309), ...knownGood.slice(0, 5)], (n) => n === 300)
    f.dispose()
    // the float path: decode steps and prefill rows differ, the prompt rows are kept
    const fl = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 1024, activation: 'f32' })
    const g3 = await fl.generate(Q, { maxTokens: 16 })
    await reuseCase(fl, '1.7B, activation f32: float prefill rows depend on the segmentation, nothing is kept', [...Q, ...g3.tokens.slice(0, 9), ...knownGood.slice(0, 5)], (n) => n === 0)
    fl.dispose()
    // overflow 'sinks': reuse before the window rolls; after it rolls, nothing
    const sk = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 400, overflow: 'sinks' })
    const g4 = await sk.generate(Q.slice(0, 200), { maxTokens: 16 })
    await reuseCase(sk, '1.7B, sinks, before the window rolls', [...Q.slice(0, 200), ...g4.tokens, ...knownGood.slice(0, 5)], (n) => n === 199 + g4.tokens.length)
    sk.resetCache()
    await sk.generate(Q.slice(0, 300), { maxTokens: 8 })
    await sk.generate(knownGood.slice(0, 30), { maxTokens: 120, reuseCache: true }) // rolls the window
    const after = await sk.generate(Q.slice(0, 250), { maxTokens: 4, reusePrefix: true })
    check('1.7B, sinks: once the window rolled, reusePrefix keeps nothing', after.reusedTokens === 0, `${after.reusedTokens}`)
    sk.dispose()
  })
  await section('1.7B: prompt lookup under a rolling window', async () => {
    // prompt lookup under a rolling window that evicts during the probation: 'auto' runs 24
    // tokens of prompt lookup, then continues (with or without it) from the last one, which is
    // what a reuse turn does from where the probation stopped. 0.30.0 continued at the slot the
    // turn would have reached without the eviction, past the window.
    const e = await createEngine({ modelUrl: url, overflow: 'sinks', maxSeqLen: 128 })
    const prompt = [...P, ...P, ...P.slice(0, 22)]
    e.resetCache()
    const r = await e.generate(prompt, { maxTokens: 60, promptLookup: 'auto' })
    e.resetCache()
    const a = (await e.generate(prompt, { maxTokens: 24, promptLookup: true })).tokens
    const b = (await e.generate([], { maxTokens: 36, reuseCache: true, promptLookup: !r.speculation.bailed })).tokens
    check(`sinks window of 128, ${prompt.length}-token prompt: promptLookup 'auto' = 24 tokens with it, then a reuse turn ${r.speculation.bailed ? 'without' : 'with'} it`, same(r.tokens, [...a, ...b]), `first difference at ${r.tokens.findIndex((t, i) => t !== [...a, ...b][i])} of ${r.tokens.length}`)
    const rf = await settle(e.generate(P, { maxTokens: Infinity }))
    check("refused: maxTokens Infinity under overflow 'sinks' (0.30.0 threw a GPU buffer error)", !!rf.error && /maxTokens/.test(rf.error.message), say(rf))
    e.resetCache()
    await e.generate(P, { maxTokens: 4 })
    const snap = await e.saveCache()
    const rb = await settle(e.restoreCache({ ...snap, base: 3 }))
    check("refused: a delta snapshot under overflow 'sinks'", !!rb.error && /delta/.test(rb.error.message), say(rb))
    const rc = await settle(e.restoreCache({ ...snap, roll: { ...snap.roll, cacheLen: 10.5 } }))
    check('refused: a snapshot whose roll.cacheLen is not a whole number', !!rc.error && /cacheLen/.test(rc.error.message), say(rc))
    e.dispose()
  })
  await section('1.7B: refusal messages', async () => {
    // the refusals the synthetic hybrid cannot reach (see 'refusal messages' above)
    const e = await createEngine({ modelUrl: url, tune: false, maxSeqLen: 256 })
    const V = 151669 // the 1.7B's vocabulary
    await exact('embeds on a dense model', () => e.generate(denseIds, { maxTokens: 2, embeds: [{ at: 0, grid: [1, 1], rows: new Float32Array(2048) }] }), 'Error', 'generate: embeds need a Qwen3.5 (hybrid) model')
    await exact('promptLookup.maxDraft NaN', () => e.generate(denseIds, { maxTokens: 2, promptLookup: { maxDraft: NaN } }), 'RangeError', 'generate: invalid promptLookup.maxDraft NaN')
    await exact('an id past a large vocabulary', () => e.prefill([1, V]), 'RangeError', `prefill: token id ${V} at 1 is not in [0, ${V})`)
    await e.generate(denseIds, { maxTokens: 4 })
    const delta = await e.saveCache({ from: 2 })
    e.resetCache()
    await exact('a delta snapshot on an empty cache', () => e.restoreCache(delta), 'Error', 'restoreCache: delta snapshot expects the cache at position 2 (prewarm the shared prefix first); it is at 0')
    await e.prefill([denseIds[1], denseIds[0], denseIds[2]])
    await exact('a delta snapshot on another prefix', () => e.restoreCache(delta), 'Error', 'restoreCache: delta snapshot prefix does not match the current prewarm (token 0)')
    const v1 = await (async () => { await e.generate(denseIds, { maxTokens: 2 }); return e.saveCache() })()
    e.dispose()
    const s = await createEngine({ modelUrl: url, tune: false, overflow: 'sinks', maxSeqLen: 128 })
    const long = Array.from({ length: 200 }, (_, i) => denseIds[i % denseIds.length])
    await exact("maxTokens Infinity under 'sinks'", () => s.generate(denseIds, { maxTokens: Infinity }), 'RangeError', "generate: invalid maxTokens Infinity (finite under overflow 'sinks')")
    await exact("a prompt longer than the 'sinks' window", () => s.generate(long, { maxTokens: 2 }), 'Error', 'generate: prompt length 200 exceeds the rolling window (maxSeqLen 128 minus 4 sinks); trim the prompt')
    await exact("a v1 snapshot into 'sinks'", () => s.restoreCache(v1), 'Error', "restoreCache: snapshot was saved under overflow 'error' (roped keys); this engine runs overflow 'sinks'")
    await s.generate(denseIds, { maxTokens: 4 })
    const v2 = await s.saveCache()
    await exact("saveCache delta under 'sinks'", () => s.saveCache({ from: 3 }), 'Error', "saveCache: delta snapshots ({ from }) are not supported under overflow 'sinks'")
    await exact('restoreCache with other sink tokens', () => s.restoreCache({ ...v2, roll: { ...v2.roll, sinkTokens: 8 } }), 'Error', 'restoreCache: snapshot uses 8 sink tokens but this engine uses 4')
    await exact('restoreCache with roll.cacheLen 10.5', () => s.restoreCache({ ...v2, roll: { ...v2.roll, cacheLen: 10.5 } }), 'Error', 'restoreCache: invalid roll.cacheLen 10.5')
    await exact("restoreCache delta under 'sinks'", () => s.restoreCache({ ...v2, base: 3 }), 'Error', "restoreCache: delta snapshots are not supported under overflow 'sinks'")
    s.dispose()
  })
  await section('1.7B: first-token stops under a rolling window', async () => {
    // a turn that stops on its first token under a rolling window, then a reuse turn: the same
    // tokens as a cold turn of the whole conversation (0.30.0 fed the prompt's last token twice)
    const e = await createEngine({ modelUrl: url, overflow: 'sinks', maxSeqLen: 256 })
    const D = knownGood.slice(0, 9)
    for (const [name, o] of [['greedy', {}], ['sampled on the GPU', { temperature: 0.7, seed: 2 }], ['sampled on the CPU', { temperature: 0.7, seed: 2, penaltyLastN: 16, repetitionPenalty: 1.1 }], ['promptLookup', { promptLookup: true }]]) {
      e.resetCache()
      const cold = (await e.generate([...denseIds, ...D], { maxTokens: 12, ...o })).tokens
      e.resetCache()
      const first = (await e.generate(denseIds, { maxTokens: 1, ...o })).tokens[0]
      e.resetCache()
      const t1 = await e.generate(denseIds, { maxTokens: 12, stopTokens: [first], ...o })
      const ctx = e.contextTokens
      const t2 = (await e.generate(D, { maxTokens: 12, reuseCache: true, ...o })).tokens
      check(`sinks, ${name}: a turn stopped on its first token, then a reuse turn = the cold turn`, t1.tokens.length === 0 && ctx === denseIds.length && same(t2, cold), `contextTokens ${ctx}; [${t2.slice(0, 8)}...] vs [${cold.slice(0, 8)}...]`)
    }
    e.dispose()
  })
  await section('1.7B: integer decode check in prompt lookup', async () => {
    // prompt lookup with integer prefill: integer decode's per-token check now runs inside it
    const prompt = [...P, ...P.slice(0, 20)]
    const ref = await createEngine({ modelUrl: url, tune: false })
    const i1 = (await ref.generate(prompt, { maxTokens: 12 })).tokens
    const pl = await ref.generate(prompt, { maxTokens: 12, promptLookup: true })
    check('promptLookup with integer prefill: plain decoding\'s tokens, with drafts accepted', ref.capabilities.activation === 'int8' && ref.popPrefill && same(pl.tokens, i1) && pl.speculation.accepted > 0, `${pl.speculation.accepted} accepted`)
    const fr = await ref.generate(prompt, { maxTokens: 12, promptLookup: { ngramSize: 2.5, maxDraft: 2.5 } })
    check('promptLookup { ngramSize: 2.5, maxDraft: 2.5 }: plain decoding\'s tokens (0.30.0: every token 0)', same(fr.tokens, i1), `[${fr.tokens}]`)
    ref.dispose()
    // a failing check (the test hook fails the k-th one) inside prompt lookup gives what it gives
    // in plain decoding: the tokens before it, then the float kernels from that state on
    const faulted = async (k, o) => {
      globalThis.__POP_FAULT = k
      const eT = await createEngine({ modelUrl: url, tune: false })
      delete globalThis.__POP_FAULT
      const g = (await eT.generate(prompt, { maxTokens: 12, ...o })).tokens
      const act = eT.capabilities.activation
      eT.dispose()
      return { g, act }
    }
    for (const k of [1, 4, 6]) {
      const pl = await faulted(k, { promptLookup: true })
      const plain = await faulted(k, {})
      check(`promptLookup, integer decode's check failing at token ${k}: the earlier tokens, then the float kernels, as in plain decoding`, pl.act === 'f32' && plain.act === 'f32' && same(pl.g, plain.g) && same(pl.g.slice(0, k - 1), i1.slice(0, k - 1)), `[${pl.g}] vs plain [${plain.g}]`)
    }
  })
  return rows
}

let fail = 0
console.log(`===== ${browserName()} =====`)
const rows = await runInBrowser(server, pageRun, { synthIds, denseIds: fx.ids, knownGood: fx.known_good, dense }, { timeoutMs: 30 * 60000 })
server.close()
const list = Array.isArray(rows) ? rows : [['the page ran and returned its result', false, rows?.err ?? JSON.stringify(rows)]]
for (const [name, ok, detail] of list) {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) fail++
}
if (!dense) console.log(`  [skip] the 1.7B cases: ${process.env.ENGINE_DENSE === '0' ? 'ENGINE_DENSE=0' : 'examples/model-1.7b-gguf is not staged'}`)
console.log(fail ? `\nENGINE EDGE GATE FAIL (${fail})` : '\nENGINE EDGE GATE PASS')
process.exit(fail ? 1 : 0)
