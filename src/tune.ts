// Decode micro-tuner for the integer decode kernel (matmul_pop): which shape - outputs per
// thread group, threads per group - is fastest for each kind of matrix on THIS adapter and
// browser. The shapes only move work between threads (every one gives the same integer sums),
// but how a GPU likes its work cut differs: threads are slow in series on Apple silicon, other
// vendors differ, and the same GPU behaves differently under Chrome and Safari. Every shape
// computes the same values bit for bit (see matmul_pop.wgsl), so this is purely a speed choice.
//
// The engine times a handful of candidate shapes per matrix kind on the model's own weight
// buffers once, right after the first load on a device, and keeps the winners (and the fact that
// the integer path passed its self-check there) in IndexedDB
// (window and worker) under a key made of the adapter, the browser version and the matrix
// dimensions. Later loads read them back and compile only those. Timing is wall-clock around
// onSubmittedWorkDone, so it needs no adapter feature.
import { popKernel, popNorm, popStride, type PopCfg } from './pipelines'
import type { GpuWeight } from './loader'

/** Candidate shapes [outputs per thread group, threads per group], the default first. */
export const POP_CANDIDATES: Array<[number, number]> = [
  [1, 4],
  [1, 2],
  [2, 4],
  [1, 8],
  [4, 4],
]

/** WebKit's shape for every matrix, in place of the timing. Its kernels are compiled with their
 *  loops written out (src/unroll.ts), which moves the best shape to more threads per output,
 *  and the timing there was too noisy to find it: across loads it picked shapes that decoded
 *  3-10% slower than this one. Measured in Safari 27.2 on an M1 with one shape for all matrices
 *  (tok/s at [1,4] / [1,8] / [1,16] / [2,8]): Bonsai 1.7B 75 / 79 / 75 / 73, 4B 43 / 45 / 40 / 43,
 *  8B 27 / 32 / 32 / 29, Ternary-Bonsai-2 2B 49 / 54 / 56 / 48, 4B 27 / 30 / 29 / 26. A different
 *  shape for the LM head alone changed nothing beyond the noise (1.7B, 2B, 8B). Skipping the
 *  timing also saves compiling every candidate at the first load. */
export const POP_WEBKIT: [number, number] = [1, 8]

/** One kind of integer matmul in a model: its PopCfg key, mode, weight and row counts. */
export interface PopUse {
  key: string
  mode: number
  w: GpuWeight
  n: [number, number, number]
}

const DB = 'bitgpu'
const STORE = 'tune'
function open(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') return resolve(null)
      let settled = false
      const req = indexedDB.open(DB, 1)
      req.onupgradeneeded = () => req.result.createObjectStore(STORE)
      req.onsuccess = () => {
        const db = req.result
        // An open that was blocked (another connection held an older version) has already been
        // answered with null; when it goes through later, its connection is closed here instead
        // of staying open (up to 0.30.0 it did, blocking any later version change of the database).
        if (settled) return db.close()
        settled = true
        db.onversionchange = () => db.close() // never hold up another page's upgrade
        resolve(db)
      }
      req.onerror = req.onblocked = () => {
        settled = true
        resolve(null)
      }
    } catch {
      resolve(null) // storage disabled (private mode, sandboxed frame): tune every load
    }
  })
}
/** What is kept per adapter + browser + model: the kernel shapes, and whether the integer path
 *  passed its self-check there (false: the engine goes straight to the float kernels). */
export interface TuneRecord {
  shapes: Record<string, [number, number]>
  checked: boolean
  /** integer prefill passed its check too (absent in records written before it existed: treated as failed, so the check runs again only when the record is rewritten) */
  rows?: boolean
  /** integer prefill rows equal the decode steps bit for bit (0.32; absent in older records and when `rows` is false) */
  exact?: boolean
  /** 2 in records written from 0.30.2 on (see staleFail) */
  v?: number
}
/** A failed check in a record written before 0.30.2 (no `v`). Up to 0.30.0 an engine with
 *  maxSeqLen under 5 ran the check past its cache, failed it with NaN logits and stored that, so
 *  every later load of the model on that adapter + browser ran the float kernels. Such a record
 *  is not trusted: the engine keeps its shapes (no timing again), runs the check once more, and
 *  stores the outcome with `v`, so a device whose check really fails is stored as failed again. */
export const staleFail = (r: TuneRecord): boolean => !r.checked && r.v === undefined
const SHAPE_KEY = /^(head|[012]:[1-9][0-9]*)$/
// `v` as a tuning record, or null when it is not exactly one: an object with `checked` (and
// `rows` and `exact`, when present) a boolean and `shapes` an object whose keys are `head` or
// `<mode 0-2>:<width>` and whose values are [outputs per group 1..8, threads per group 1..16]
// as whole numbers, and `v`, when present, a whole number. Other fields are dropped. Up to 0.30.0 any object with a `shapes` object
// was taken: a shape that was not two numbers named a kernel with NaN constants, the pipeline
// failed to compile and createEngine threw on every load, the bad record never replaced. A
// record refused here is read as none, so the engine tunes (or checks) again and stores a
// new one over it.
export function tuneRecord(v: unknown): TuneRecord | null {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return null
  const r = v as Record<string, unknown>
  if (typeof r.checked !== 'boolean' || (r.rows !== undefined && typeof r.rows !== 'boolean') || (r.exact !== undefined && typeof r.exact !== 'boolean') || (r.v !== undefined && !Number.isInteger(r.v))) return null
  const sh = r.shapes
  if (!sh || typeof sh !== 'object' || Array.isArray(sh)) return null
  const shapes: Record<string, [number, number]> = {}
  for (const [k, s] of Object.entries(sh)) {
    const [a, b] = Array.isArray(s) && s.length === 2 ? (s as number[]) : []
    if (!SHAPE_KEY.test(k) || !(Number.isInteger(a) && a >= 1 && a <= 8 && Number.isInteger(b) && b >= 1 && b <= 16)) return null
    shapes[k] = [a, b]
  }
  return { shapes, checked: r.checked, ...(r.rows !== undefined ? { rows: r.rows as boolean } : {}), ...(r.exact !== undefined ? { exact: r.exact as boolean } : {}), ...(r.v !== undefined ? { v: r.v as number } : {}) }
}
/** A stored tuning record, or null. Never throws. */
export async function tuneGet(key: string): Promise<TuneRecord | null> {
  const db = await open()
  if (!db) return null
  return new Promise((resolve) => {
    const done = (v: TuneRecord | null): void => {
      db.close()
      resolve(v)
    }
    try {
      const tx = db.transaction(STORE, 'readonly')
      const req = tx.objectStore(STORE).get(key)
      req.onsuccess = () => done(tuneRecord(req.result))
      req.onerror = () => done(null)
      // a transaction that ends without a request event (aborted by the browser, the connection
      // closed under it) answers null instead of leaving the load waiting
      tx.onabort = () => done(null)
      tx.onerror = () => done(null)
    } catch {
      done(null)
    }
  })
}
/** Store a tuning record. Never throws. */
export async function tuneSet(key: string, record: TuneRecord): Promise<void> {
  const db = await open()
  if (!db) return
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE, 'readwrite')
      tx.objectStore(STORE).put(record, key)
      tx.oncomplete = () => resolve()
      tx.onerror = () => resolve()
      tx.onabort = () => resolve()
    } catch {
      resolve()
    }
  })
  db.close()
}

/** The storage key: what a tuning result depends on - the adapter, the browser and its major
 *  version, and `model` (the dimensions that set the matrix sizes). */
export function tuneKey(adapter: GPUAdapter, model: string): string {
  const i = adapter.info ?? ({} as GPUAdapterInfo)
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : ''
  const browser = /(Edg|OPR|Firefox|Chrome|Version)\/(\d+)/.exec(ua)
  // 'pop4': records written before 0.29 (pop3) hold, for the 1-bit hybrid, shapes timed on its
  // projections one at a time, which it now runs fused (gate|up as SwiGLU under a key that
  // did not exist, q|k|v and in_qkv|z as one split matrix each), so they are not read again.
  // ('pop3' replaced 'pop2' in 0.25: WebKit's 'no integer prefill' and its shapes timed on
  // kernels compiled differently.)
  return ['pop4', i.vendor, i.architecture, i.device, i.description, browser ? browser[0] : '?', /Safari/.test(ua) && !/Chrome/.test(ua) ? 'webkit' : '', model].join('|')
}

/** Time every candidate shape of every use and return the fastest per key. The pipelines for
 *  all candidates must be compiled (planKernels does that when `pop.tune` is set). */
export async function tunePop(device: GPUDevice, pipelines: Record<string, GPUComputePipeline>, pop: PopCfg, uses: PopUse[], candidates: Array<[number, number]>): Promise<Record<string, [number, number]>> {
  const S = GPUBufferUsage.STORAGE
  const out: Record<string, [number, number]> = {}
  const made: GPUBuffer[] = []
  const buf = (bytes: number, usage = S): GPUBuffer => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage })
    made.push(b)
    return b
  }
  try {
    for (const u of uses) {
      const K = u.w.K!
      const rows = u.mode === 2 ? u.n[0] : u.n[0] + u.n[1] + u.n[2]
      // activation planes: any bits will do for timing; a zeroed buffer has zero scales (finite results)
      const xq = buf((K / 128) * popStride(pop) * 16)
      const resid = buf(rows * 4)
      // the outputs as the kernel writes them: a split matrix (mode 0) its three row ranges, the
      // others everything to out0 (up to 0.30.0 out1 and out2 were 16 bytes for every mode, so a
      // split matrix's q|k|v timing wrote most of its rows out of bounds)
      const outs = u.mode === 0 ? [buf(u.n[0] * 4), buf(u.n[1] * 4), buf(u.n[2] * 4)] : [buf(rows * 4), buf(16), buf(16)]
      let best: [number, number] = candidates[0]
      let bestMs = Infinity
      const seen = new Set<string>()
      for (const c of candidates) {
        const shape = popNorm(u.mode, c)
        const name = popKernel(u.mode, shape)
        const pipe = pipelines[name]
        if (!pipe || seen.has(name)) continue
        seen.add(name)
        const groups = Math.ceil(rows / shape[0])
        const nwg = Math.ceil(groups / (64 / shape[1]))
        const gx = Math.min(nwg, 65535)
        const gy = Math.ceil(nwg / gx)
        const ub = buf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
        device.queue.writeBuffer(ub, 0, new Uint32Array([K, u.w.nb!, u.n[0], u.n[1], u.n[2], gx, 0, 0]))
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [ub, xq, u.w.sign!, u.w.scales!, resid, ...outs].map((buffer, binding) => ({ binding, resource: { buffer } })),
        })
        // enough repetitions that a trial is a few milliseconds of GPU work, whatever the matrix
        const reps = Math.max(1, Math.min(24, Math.round(4e6 / (rows * (K / 128)))))
        let ms = Infinity
        for (let trial = 0; trial < 3; trial++) {
          const enc = device.createCommandEncoder()
          const pass = enc.beginComputePass()
          pass.setPipeline(pipe)
          pass.setBindGroup(0, bg)
          for (let r = 0; r < reps; r++) pass.dispatchWorkgroups(gx, gy)
          pass.end()
          const t0 = performance.now()
          device.queue.submit([enc.finish()])
          await device.queue.onSubmittedWorkDone()
          if (trial > 0) ms = Math.min(ms, (performance.now() - t0) / reps) // trial 0 warms the pipeline up
        }
        // a challenger must win by 3%: equal shapes keep the default, so results do not flip between loads
        if (ms < bestMs * (bestMs === Infinity ? 1 : 0.97)) {
          bestMs = ms
          best = shape
        }
      }
      out[u.key] = best
    }
  } finally {
    for (const b of made) b.destroy()
  }
  return out
}
