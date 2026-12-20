// Headless checks for the integer-decode tuner's storage and timing setup (src/tune.ts), against a
// mocked IndexedDB and a mocked GPUDevice (no browser, no GPU):
//
//  1. Records: what tuneRecord accepts as a stored tuning record (the shapes the tuner writes,
//     records from before integer prefill without `rows`) and what it refuses (wrong types, NaN,
//     shapes out of range, unknown shape keys, missing fields, a `v` that is not a whole number);
//     which failed checks are trusted (those with `v`, written from 0.30.2 on) and which are
//     checked again once (those without, which 0.30.0 could store after a cut-short check). A refused record reads as none,
//     so the engine tunes or checks again and stores a new one over it (the browser side of
//     that is in test:engine).
//  2. tuneGet: a stored record comes back normalized, a bad one as null; an open that was
//     blocked and later goes through has its connection closed; a transaction that aborts
//     without a request event answers null instead of leaving the load waiting.
//  3. tunePop: the buffers a split matrix (q|k|v) is timed with hold all of its rows, and every
//     buffer it makes is destroyed.
//
// Run: npx tsx scripts/verify-tune.ts
/// <reference types="@webgpu/types" />
import { POP_CANDIDATES, staleFail, tuneGet, tunePop, tuneRecord, type PopUse } from '../src/tune'
import { popKernel, popNorm, type PopCfg } from '../src/pipelines'

let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}

// ── 1. records ──
console.log('records')
{
  const good = { shapes: { head: [1, 4], '0:2048': [2, 4], '1:6144': [1, 8], '2:2048': [4, 4] }, checked: true, rows: true, v: 2 }
  const r = tuneRecord(good)
  check('a record as the engine writes it', JSON.stringify(r) === JSON.stringify(good), JSON.stringify(r))
  const { v: _v, ...old } = good
  check('a record as 0.30.1 wrote it (no v)', JSON.stringify(tuneRecord(old)) === JSON.stringify(old))
  // failed checks: trusted with v, checked again once without it
  const failed = (o: object) => staleFail(tuneRecord({ shapes: old.shapes, ...o })!)
  check('a failed check without v (up to 0.30.1) is checked again', failed({ checked: false, rows: false }) && failed({ checked: false }))
  check('a failed check with v (0.30.2 on) is trusted', !failed({ checked: false, rows: false, v: 2 }))
  check('a passed check is never checked again for this, with or without v', !failed({ checked: true, rows: true }) && !failed({ checked: true, rows: false }) && !failed({ checked: true, rows: true, v: 2 }))
  check('a record from before integer prefill (no rows)', JSON.stringify(tuneRecord({ shapes: { head: [1, 4] }, checked: true })) === '{"shapes":{"head":[1,4]},"checked":true}')
  check('a failed check (checked false) is a record too', tuneRecord({ shapes: {}, checked: false })?.checked === false)
  check('extra top-level fields are dropped', JSON.stringify(tuneRecord({ ...good, when: 123, note: 'x' })) === JSON.stringify(good))
  check('fields are read whatever their order (v first)', JSON.stringify(tuneRecord({ v: 2, rows: true, checked: true, shapes: good.shapes })) === JSON.stringify(good))
  // 0.32: whether integer prefill rows equal the decode steps bit for bit (absent before: the engine checks again once)
  const withExact = { shapes: good.shapes, checked: true, rows: true, exact: true, v: 2 }
  check('a record with exact (0.32) keeps it', JSON.stringify(tuneRecord(withExact)) === JSON.stringify(withExact) && tuneRecord({ ...withExact, exact: false })?.exact === false)
  for (const c of POP_CANDIDATES) check(`candidate ${c} for every mode`, [0, 1, 2].every((m) => tuneRecord({ shapes: { [`${m}:128`]: popNorm(m, c) }, checked: true }) !== null))
  const bad: Array<[string, unknown]> = [
    ['null', null],
    ['a string', 'shapes'],
    ['an array', [1, 4]],
    ['no shapes', { checked: true }],
    ['no checked', { shapes: {} }],
    ['checked as a string', { shapes: {}, checked: 'true' }],
    ['rows as a number', { shapes: {}, checked: true, rows: 1 }],
    ['exact as a string', { shapes: {}, checked: true, rows: true, exact: 'yes' }],
    ['v as a string', { shapes: {}, checked: false, v: '2' }],
    ['v NaN', { shapes: {}, checked: false, v: Number.NaN }],
    ['v as a fraction', { shapes: {}, checked: false, v: 2.5 }],
    ['shapes as an array', { shapes: [[1, 4]], checked: true }],
    ['a shape as a string', { shapes: { head: 'ab' }, checked: true }],
    ['a shape of three numbers', { shapes: { head: [1, 4, 2] }, checked: true }],
    ['a shape with NaN', { shapes: { head: [Number.NaN, 4] }, checked: true }],
    ['a shape with Infinity', { shapes: { head: [1, Infinity] }, checked: true }],
    ['a shape with a huge number', { shapes: { head: [1e9, 4] }, checked: true }],
    ['a shape with 0', { shapes: { head: [0, 4] }, checked: true }],
    ['a shape with a fraction', { shapes: { head: [1.5, 4] }, checked: true }],
    ['a shape with a negative', { shapes: { head: [1, -4] }, checked: true }],
    ['a shape with too many threads', { shapes: { head: [1, 32] }, checked: true }],
    ['a key with mode 7', { shapes: { '7:2048': [1, 4] }, checked: true }],
    ['a key without a width', { shapes: { '0:': [1, 4] }, checked: true }],
    ['a key that is a word', { shapes: { gate: [1, 4] }, checked: true }],
  ]
  for (const [name, v] of bad) check(`refused: ${name}`, tuneRecord(v) === null)
}

// ── 2. tuneGet against a mocked IndexedDB ──
console.log('tuneGet')
{
  type Scenario = 'ok' | 'blocked-then-ok' | 'abort'
  let scenario: Scenario = 'ok'
  let stored: unknown = undefined
  let opened = 0
  let closed = 0
  const later = (fn: () => void, ms = 0): void => void setTimeout(fn, ms)
  const makeDb = () => {
    opened++
    return {
      onversionchange: null as null | (() => void),
      close: () => void closed++,
      transaction: () => {
        const tx: Record<string, unknown> = {}
        tx.objectStore = () => ({
          get: () => {
            const req: Record<string, unknown> = {}
            if (scenario === 'abort') later(() => (tx.onabort as () => void)?.())
            else later(() => { req.result = stored; (req.onsuccess as () => void)?.() })
            return req
          },
        })
        return tx
      },
    }
  }
  Object.defineProperty(globalThis, 'indexedDB', {
    configurable: true,
    value: {
      open: () => {
        const req: Record<string, unknown> = {}
        if (scenario === 'blocked-then-ok') {
          later(() => (req.onblocked as () => void)?.())
          later(() => { req.result = makeDb(); (req.onsuccess as () => void)?.() }, 20)
        } else later(() => { req.result = makeDb(); (req.onsuccess as () => void)?.() })
        return req
      },
    },
  })
  stored = { shapes: { head: [1, 8] }, checked: true, rows: true, extra: 1 }
  check('a stored record comes back without its extra fields', JSON.stringify(await tuneGet('k')) === '{"shapes":{"head":[1,8]},"checked":true,"rows":true}')
  check('and the connection is closed', opened === closed, `${opened} opened, ${closed} closed`)
  stored = { shapes: { head: ['x', 'y'] }, checked: true }
  check('a bad stored record reads as none', (await tuneGet('k')) === null)
  stored = undefined
  check('no record reads as none', (await tuneGet('k')) === null)
  scenario = 'blocked-then-ok'
  check('a blocked open answers none', (await tuneGet('k')) === null)
  await new Promise((r) => setTimeout(r, 50))
  check('the connection that opened after the block is closed', opened === closed, `${opened} opened, ${closed} closed`)
  scenario = 'abort'
  const t = await Promise.race([tuneGet('k'), new Promise((r) => setTimeout(() => r('hang'), 1000))])
  check('an aborted transaction answers none (no hang)', t === null, String(t))
  check('and its connection is closed', opened === closed, `${opened} opened, ${closed} closed`)
}

// ── 3. tunePop's buffers ──
console.log('tunePop')
{
  Object.assign(globalThis, { GPUBufferUsage: { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 } })
  const made: Array<{ size: number; destroyed: boolean; destroy(): void }> = []
  const binds: Array<Array<{ binding: number; resource: { buffer: { size: number } } }>> = []
  const device = {
    createBuffer: ({ size }: { size: number }) => {
      const b = { size, destroyed: false, destroy() { this.destroyed = true } }
      made.push(b)
      return b
    },
    queue: { writeBuffer: () => {}, submit: () => {}, onSubmittedWorkDone: async () => {} },
    createBindGroup: ({ entries }: { entries: Array<{ binding: number; resource: { buffer: { size: number } } }> }) => (binds.push(entries), {}),
    createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }), finish: () => ({}) }),
  } as unknown as GPUDevice
  const pop: PopCfg = { wbits: 1, mb: 8, def: [1, 4], shapes: {} }
  const pipelines: Record<string, GPUComputePipeline> = {}
  for (const mode of [0, 1, 2]) for (const c of POP_CANDIDATES) pipelines[popKernel(mode, popNorm(mode, c))] = { getBindGroupLayout: () => ({}) } as unknown as GPUComputePipeline
  const w = { K: 2048, nb: 16, sign: {}, scales: {} } as unknown as PopUse['w']
  const uses: PopUse[] = [
    { key: '0:2048', mode: 0, w, n: [2048, 1024, 1024] }, // q | k | v
    { key: 'head', mode: 0, w, n: [151669, 0, 0] },
    { key: '1:2048', mode: 1, w, n: [2048, 0, 0] },
    { key: '2:2048', mode: 2, w, n: [6144, 0, 0] },
  ]
  const shapes = await tunePop(device, pipelines, pop, uses, POP_CANDIDATES)
  check('a shape per use', Object.keys(shapes).sort().join() === '0:2048,1:2048,2:2048,head')
  // the uses are told apart by their resid buffer (rows x 4 bytes, rows = n0 + n1 + n2)
  const outs = (e: (typeof binds)[number]): string => [5, 6, 7].map((i) => e[i].resource.buffer.size).join('/')
  const of = (rows: number) => binds.filter((e) => e[4].resource.buffer.size === rows * 4).map(outs)
  const qkv = of(2048 + 1024 + 1024)
  check('q|k|v: out0 / out1 / out2 hold 2048 / 1024 / 1024 rows', qkv.length > 0 && qkv.every((o) => o === `${2048 * 4}/${1024 * 4}/${1024 * 4}`), [...new Set(qkv)].join(', '))
  const head = of(151669)
  check('the head (one row range): everything in out0', head.length > 0 && head.every((o) => o === `${151669 * 4}/16/16`), [...new Set(head)].join(', '))
  const resid = of(2048), swiglu = of(6144)
  check('residual and SwiGLU modes: everything in out0', resid.length > 0 && swiglu.length > 0 && resid.every((o) => o === `${2048 * 4}/16/16`) && swiglu.every((o) => o === `${6144 * 4}/16/16`))
  check('every buffer it made is destroyed', made.length > 0 && made.every((b) => b.destroyed), `${made.filter((b) => !b.destroyed).length} of ${made.length} left`)
}

if (failures) {
  console.error(`${failures} FAILURE(S)`)
  process.exit(1)
}
console.log('ALL TUNE CHECKS PASSED')
