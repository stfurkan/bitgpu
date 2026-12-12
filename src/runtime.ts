// WebGPU dispatch runtime: the buffers, pools and dispatch helpers every kernel call goes
// through. It knows nothing about the model: the ops (src/ops.ts) and the layer runners
// (src/layers/) are written against it, and the engine (src/engine.ts) drives it.
//
//   transients  per-call scratch, destroyed as soon as its submission completes
//   arena       reuse of a layer's temporaries by later layers inside one prefill pass
//   pools       decode-loop scratch + uniform buffers + bind groups, reused across batches
//   setup/run*  set pipeline + bind group and dispatch
//
// The mutable switches (FULL, SMALLM, POP, FLOAT, SNR, Q8SIM, TS_PROFILE, transients, arena) are
// accessor properties on the returned object, so the engine and the layer runners read and set
// the same state.
export type Field = ['f' | 'u', number]

export const isWebKit = (): boolean => {
  const ua = typeof navigator !== 'undefined' ? (navigator.userAgent ?? '') : ''
  return /AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg\//.test(ua) // iOS Chrome/Firefox say CriOS/FxiOS: WebKit too
}

const PARAM_AB = new ArrayBuffer(64)
const PARAM_DV = new DataView(PARAM_AB)
const PARAM_U8 = new Uint8Array(PARAM_AB)
function makeParams(fields: Field[]): Uint8Array {
  // fills a reused buffer (no per-dispatch alloc)
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i]
    if (f[0] === 'f') PARAM_DV.setFloat32(i * 4, f[1], true)
    else PARAM_DV.setUint32(i * 4, f[1] >>> 0, true)
  }
  // The rest of the last 16-byte row is zeroed: it held whatever an earlier dispatch with more
  // fields left there, which no kernel reads but which made the pooled uniform look changed (a
  // writeBuffer for nothing, see setup).
  const end = Math.ceil(fields.length / 4) * 16
  for (let b = fields.length * 4; b < end; b++) PARAM_U8[b] = 0
  return PARAM_U8.subarray(0, end)
}
const eqBytes = (a: Uint8Array, b: Uint8Array): boolean => {
  for (let i = 0; i < b.length; i++) if (a[i] !== b[i]) return false
  return true
}

export interface DispSlot {
  uni: GPUBuffer
  bg: GPUBindGroup | null
  last: Uint8Array | null
  /** The buffers the cached bind group was built against. Most buffers are stable within a call,
   *  but the hybrid's recurrent/conv state PING-PONGS between two halves every stack() call - a
   *  bind group cached at one parity would silently freeze the recurrence (state_in re-read from
   *  the same half forever), so the cache must key on buffer identity, not just the slot. */
  bufs: GPUBuffer[] | null
  /** The kernel the bind group was built for: a slot can change kernels between steps (decode
   *  attention switches form with the context length), and a bind group belongs to one layout. */
  name: string
}
// NAMED pools: each distinct dispatch sequence gets its own slot array ('decode' = the fused
// token loop, 'pld1' / 'pldm' = speculative single-token and verify steps). Selecting a pool
// also resets the slot indices (the old per-batch poolReset).
export interface Pool { buf: GPUBuffer[]; disp: DispSlot[] }

export function createRuntime(device: GPUDevice, pipelines: Record<string, GPUComputePipeline>) {
  const S_ = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST,
    CS = GPUBufferUsage.COPY_SRC,
    U = GPUBufferUsage.UNIFORM
  // Per-call transient tracking: generate/prefill/forward set `transients = []` so every scratch
  // buffer they create (activations, per-dispatch uniforms, prompt embeddings) is destroyed as soon
  // as its submission completes, instead of lingering until GC. A long prefill otherwise holds
  // ~S x 4.3 MB of dead VRAM (2+ GB for a 512-token prompt) - real memory pressure on 8 GB devices.
  let transients: GPUBuffer[] | null = null
  const flushTransients = (): void => {
    if (!transients) return
    for (const b of transients) b.destroy()
    transients = []
    arena = null // any pooled-for-reuse scratch was just destroyed
    arenaCur = null // (stack() clears it after each layer; a throw inside a layer left it set)
  }
  // ── Prefill scratch ARENA ──────────────────────────────────────────────────
  // Without reuse, one prefill segment keeps EVERY layer's transient activations alive at once
  // (they are all encoded into a single submission): sum-over-layers ~= 31.5 MB/token on the 27B,
  // which is what forced the small memory-bounded segments (HYBRID_SCRATCH_BUDGET). But a layer's
  // temporaries are dead the moment its own dispatches are encoded - only the hidden-state buffer
  // flows forward - and WebGPU executes dispatches in a compute pass as-if serially (each dispatch
  // observes prior dispatches' writes, and write-after-read hazards are ordered the same way), so
  // a later layer may safely REUSE an earlier layer's buffers within the same pass. stack() frees
  // each layer's allocations (minus its returned hidden) into size-keyed lists as it encodes the
  // next, cutting live prefill scratch from sum-over-layers to ~2 layers' worth. Buffers stay
  // owned by `transients` (the arena only recycles; flushTransients still destroys). Uniform
  // buffers never enter the arena (poolless setup() uses upload(): queue.writeBuffer ordering
  // would corrupt earlier dispatches if a uniform buffer were rewritten for a later one).
  let arena: Map<number, GPUBuffer[]> | null = null
  let arenaCur: GPUBuffer[] | null = null
  const arenaFree = (b: GPUBuffer): void => {
    if (!arena) return
    const list = arena.get(b.size)
    if (list) list.push(b)
    else arena.set(b.size, [b])
  }
  const upload = (typed: ArrayBufferView, usage: number = S_ | CD): GPUBuffer => {
    const b = device.createBuffer({ size: typed.byteLength, usage })
    device.queue.writeBuffer(b, 0, typed as BufferSource)
    transients?.push(b)
    return b
  }
  // Decode resource pool: in the decode loop the dispatch sequence is identical every batch, so reuse
  // the scratch + uniform buffers across batches (createBuffer is the dominant per-token record cost).
  // Counters increment per call and reset per batch, so within a batch every dispatch still gets its
  // own buffer (no aliasing of in-flight work); reuse happens only across batches (after the sync).
  const pools: Record<string, Pool> = {}
  let pool: Pool | null = null
  let bufIdx = 0
  let dispIdx = 0
  // Verify-step rounding: buffer sizes are S x per-row elements, so rounding S up to a fixed row
  // count gives every draft length identical buffer sizes - and therefore stable buffer
  // identities, which the cached bind groups depend on. n / from * to is exact by construction.
  let poolRoundFrom = 0
  let poolRoundTo = 0
  const poolUse = (name: string | null, roundFrom = 0, roundTo = 0): void => {
    pool = name ? (pools[name] ??= { buf: [], disp: [] }) : null
    poolRoundFrom = roundFrom
    poolRoundTo = roundTo
    bufIdx = 0
    dispIdx = 0
  }
  // The cached bind groups reference this generate() call's buffers (tokBuf/lg/candIds/... are created
  // per call). A later call creates new buffers, so the cache MUST be rebuilt at each decode entry or it
  // would bind the previous call's (dead) buffers - or, across greedy<->sampled, a different pipeline's
  // auto-layout bind group (a validation error). Buffers are stable within a call, so one rebuild suffices.
  const poolInvalidate = (): void => {
    for (const p of Object.values(pools)) {
      for (const s of p.disp) {
        s.bg = null
        s.last = null
      }
    }
  }
  const actBuf = (n: number): GPUBuffer => {
    if (!pool) {
      const hit = arena?.get(n * 4)?.pop()
      if (hit) {
        arenaCur?.push(hit)
        return hit
      }
      const b = device.createBuffer({ size: n * 4, usage: S_ | CS | CD })
      transients?.push(b)
      arenaCur?.push(b)
      return b
    }
    const alloc = poolRoundFrom > 0 ? (n / poolRoundFrom) * poolRoundTo : n
    let b = pool.buf[bufIdx]
    if (!b || b.size !== alloc * 4) {
      // A slot changes size when the step's sequence of buffers changes (integer decode turned
      // off, another attention form): the old buffer is only in work already submitted (each slot
      // appears once per batch), which keeps it until that work is done, so it is released now
      // instead of whenever the garbage collector finds it.
      b?.destroy()
      b = device.createBuffer({ size: alloc * 4, usage: S_ | CS | CD })
      pool.buf[bufIdx] = b
    }
    bufIdx++
    return b
  }
  // f16 activation scratch (activation:'f16' decode path): n f16 elements = n*2 bytes. Shares the
  // decode pool by slot index like actBuf; the per-layer call sequence is fixed for a given mode,
  // so each slot keeps a consistent size across tokens. Decode sizes are fixed (no poolRound).
  const actBuf16 = (n: number): GPUBuffer => {
    const bytes = n * 2
    if (!pool) {
      const b = device.createBuffer({ size: bytes, usage: S_ | CS | CD })
      transients?.push(b)
      return b
    }
    let b = pool.buf[bufIdx]
    if (!b || b.size !== bytes) {
      b?.destroy() // (see actBuf)
      b = device.createBuffer({ size: bytes, usage: S_ | CS | CD })
      pool.buf[bufIdx] = b
    }
    bufIdx++
    return b
  }
  // diagnostic: FULL = null -> every kernel at real size; FULL = Set(names) -> only those at real size,
  // all others dispatched as 1 workgroup. Lets us measure each kernel type's true in-context cost.
  let FULL: Set<string> | null = null
  // diagnostic: TS_PROFILE (set only by profileDecode, on a timestamp-capable device) wraps each
  // decode batch's passes with begin/end timestamp writes, so the profiler reads TRUE on-GPU decode
  // time instead of CPU wall-clock. Off for every shipping path -> those passes are byte-identical.
  let TS_PROFILE = false
  let _tsQ: GPUQuerySet | null = null
  let _tsResolve: GPUBuffer | null = null
  let _tsRead: GPUBuffer | null = null
  const tsQ = (): GPUQuerySet => (_tsQ ??= device.createQuerySet({ type: 'timestamp', count: 2 }))
  const tsResolveBuf = (): GPUBuffer => (_tsResolve ??= device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | CS }))
  const tsReadBuf = (): GPUBuffer => (_tsRead ??= device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | CD }))
  // embed_gather_batch is exempt from profiling skeletons: it produces the PREFILL INPUT (the
  // CPU used to), and skeleton-skipping it feeds NaN/garbage activations into every profiled
  // kernel - numerically meaningless and, on GPUs with slow non-finite handling, much slower.
  const isFull = (name: string): boolean => FULL === null || FULL.has(name) || name === 'embed_gather_batch'
  let POP = true // integer decode allowed (when the engine compiled it); false = the float fallback
  let FLOAT = false // this pass runs the float kernels whatever POP says: prefill, forward(), the float side of a check
  // Small-batch routing: when set to S (2..9, subgroup path only), the matmuls of an S-row pass
  // use the _sm kernels, which read each weight word once for all S rows - the lever that makes
  // the speculative-decode verify pass profitable. 0 = off (scalar/tiled prefill kernels).
  // Set ONLY around the PLD verify-step encode; every shipped non-PLD path keeps its kernels.
  let SMALLM = 0
  // Integer-decode check: while set, every integer matmul also runs its float kernel on the same
  // (unquantized) input and both outputs are recorded here: [name, integer result, float result, length].
  let SNR: Array<[string, GPUBuffer, GPUBuffer, number]> | null = null
  // Study switch (scripts/quality-int8.mjs on a 1-bit model): round every decode matmul input to
  // int8 per 32 values, in float (quant32.wgsl), to measure what integer decode would cost there.
  let Q8SIM = false
  // set pipeline + bind group for a dispatch. When pooling (decode loop), the uniform buffer AND the
  // bind group are cached per dispatch slot, so only writeBuffer of the changed params runs per token.
  function setup(pass: GPUComputePassEncoder, name: string, fields: Field[], ins: GPUBuffer[], outs: GPUBuffer[]): void {
    pass.setPipeline(pipelines[name])
    if (pool) {
      let slot = pool.disp[dispIdx]
      if (!slot) {
        slot = { uni: device.createBuffer({ size: 64, usage: U | CD }), bg: null, last: null, bufs: null, name }
        pool.disp[dispIdx] = slot
      }
      const data2 = makeParams(fields) // reused view; only writeBuffer when the params changed
      if (!slot.last || !eqBytes(slot.last, data2)) {
        device.queue.writeBuffer(slot.uni, 0, data2 as BufferSource)
        slot.last = data2.slice()
      }
      // rebuild when any bound buffer changed (see DispSlot.bufs - the hybrid state ping-pong)
      if (slot.name !== name) {
        slot.bg = null
        slot.name = name
      }
      if (slot.bg && slot.bufs) {
        const nb = ins.length + outs.length
        if (slot.bufs.length !== nb) slot.bg = null
        else {
          for (let i = 0; i < ins.length; i++) if (slot.bufs[i] !== ins[i]) { slot.bg = null; break }
          if (slot.bg) for (let i = 0; i < outs.length; i++) if (slot.bufs[ins.length + i] !== outs[i]) { slot.bg = null; break }
        }
      }
      if (!slot.bg) {
        const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: slot.uni } }]
        ins.forEach((b, i) => entries.push({ binding: i + 1, resource: { buffer: b } }))
        outs.forEach((b, i) => entries.push({ binding: 1 + ins.length + i, resource: { buffer: b } }))
        slot.bg = device.createBindGroup({ layout: pipelines[name].getBindGroupLayout(0), entries })
        slot.bufs = [...ins, ...outs]
      }
      pass.setBindGroup(0, slot.bg)
      dispIdx++
    } else {
      const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: upload(makeParams(fields), U | CD) } }]
      ins.forEach((b, i) => entries.push({ binding: i + 1, resource: { buffer: b } }))
      outs.forEach((b, i) => entries.push({ binding: 1 + ins.length + i, resource: { buffer: b } }))
      pass.setBindGroup(0, device.createBindGroup({ layout: pipelines[name].getBindGroupLayout(0), entries }))
    }
  }
  // Split a 1D workgroup count into a 2D grid so no dimension exceeds WebGPU's 65535 cap (a long
  // prefill can need >65535 workgroups, e.g. the swiglu kernel does ceil(S*6144/64) = S*96). The flat
  // kernels reconstruct the linear index as (wid.y*num_workgroups.x + wid.x)*64 + lid.x, which equals
  // global_invocation_id.x when the grid is 1D (y=1) - so it stays correct for the common small case.
  const grid2d = (wg: number): [number, number] => {
    const y = Math.ceil(wg / 65535)
    return [Math.ceil(wg / y), y]
  }
  function runIO(pass: GPUComputePassEncoder, name: string, fields: Field[], ins: GPUBuffer[], outs: GPUBuffer[], threads: number): void {
    setup(pass, name, fields, ins, outs)
    if (!isFull(name)) return void pass.dispatchWorkgroups(1)
    const [x, y] = grid2d(Math.ceil(threads / 64))
    pass.dispatchWorkgroups(x, y, 1)
  }
  const run = (pass: GPUComputePassEncoder, name: string, fields: Field[], ins: GPUBuffer[], out: GPUBuffer, threads: number): void =>
    runIO(pass, name, fields, ins, [out], threads)
  // dispatch exactly nWG workgroups (subgroup kernels: one workgroup per row / per (query,head))
  function runN(pass: GPUComputePassEncoder, name: string, fields: Field[], ins: GPUBuffer[], out: GPUBuffer, nWG: number): void {
    setup(pass, name, fields, ins, [out])
    pass.dispatchWorkgroups(isFull(name) ? nWG : 1)
  }
  // 2D workgroup dispatch (subgroup GEMV: one workgroup per output column)
  function runWG(pass: GPUComputePassEncoder, name: string, fields: Field[], ins: GPUBuffer[], outs: GPUBuffer[], wgX: number, wgY: number): void {
    setup(pass, name, fields, ins, outs)
    const f = isFull(name)
    pass.dispatchWorkgroups(f ? wgX : 1, f ? wgY : 1, 1)
  }
  return {
    upload, flushTransients, arenaFree, poolUse, poolInvalidate, actBuf, actBuf16,
    isFull, setup, grid2d, runIO, run, runN, runWG, tsQ, tsResolveBuf, tsReadBuf,
    get transients(): GPUBuffer[] | null { return transients },
    set transients(v: GPUBuffer[] | null) { transients = v },
    get arena(): Map<number, GPUBuffer[]> | null { return arena },
    set arena(v: Map<number, GPUBuffer[]> | null) { arena = v },
    get arenaCur(): GPUBuffer[] | null { return arenaCur },
    set arenaCur(v: GPUBuffer[] | null) { arenaCur = v },
    /** The active decode pool, null on the poolless (prefill / forward) path. */
    get pool(): Pool | null { return pool },
    get FULL(): Set<string> | null { return FULL },
    set FULL(v: Set<string> | null) { FULL = v },
    get TS_PROFILE(): boolean { return TS_PROFILE },
    set TS_PROFILE(v: boolean) { TS_PROFILE = v },
    get Q8SIM(): boolean { return Q8SIM },
    set Q8SIM(v: boolean) { Q8SIM = v },
    get POP(): boolean { return POP },
    get FLOAT(): boolean { return FLOAT },
    set FLOAT(v: boolean) { FLOAT = v },
    set POP(v: boolean) { POP = v },
    get SMALLM(): number { return SMALLM },
    set SMALLM(v: number) { SMALLM = v },
    get SNR(): Array<[string, GPUBuffer, GPUBuffer, number]> | null { return SNR },
    set SNR(v: Array<[string, GPUBuffer, GPUBuffer, number]> | null) { SNR = v },
  }
}
export type Runtime = ReturnType<typeof createRuntime>
