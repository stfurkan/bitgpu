// A WGSL specializer for WebKit: the override constants a pipeline is built with become literals
// in the source, and `for` loops whose trip count is then known are written out iteration by
// iteration.
//
// Why. WebKit's WGSL -> Metal translation leaves loops as loops, and a loop iteration there costs
// about 90 ns of latency on an M1 (Safari 27.2), three times Chrome's. A local array indexed by a
// loop counter - the per-row arrays of the integer matmuls, the bit planes of the quantizer -
// stays in memory because of it; the same array indexed by literals is as fast as scalars. With
// the inner loops written out, matmul_pop runs 2.2-2.6x faster in Safari, matmul_pop_rows 3.3x
// and quant_planes 1.9x, with outputs equal bit for bit (the operations and their order do not
// change; scripts/verify-kernels.mjs checks every listed kernel against its source form).
//
// It is applied per kernel from an explicit list (WEBKIT_UNROLL in pipelines.ts), never blindly:
// written out too far, a kernel holds more live values than the GPU has registers and gets
// several times slower in every browser (matmul_pop_rows with its lane and activation-row loops
// unrolled), and Chrome's compiler already unrolls what pays, so there the sources run as they are.
//
// What is unrolled: `for (var i = A; i < B; i = f(i))` (also <=, >, >=, !=, i++, i += C) where A, B
// and every step of f evaluate to u32 constants once the overrides are folded, the body has no
// break / continue of its own and does not assign i, and the loop variable is not in `skip`.
// Each iteration becomes a block with i replaced by its value, so declarations in the body keep
// their scope. Everything else is left as written.

/** Loops (by loop-variable name) to leave as loops in one kernel. */
export interface UnrollOpt {
  skip?: string[]
}
/** At most this many iterations of one loop are written out; a longer loop stays a loop. */
const MAX_TRIP = 64
/** A specialized source longer than this falls back to the folded, not unrolled, form. */
const MAX_BYTES = 256 << 10

const tokens = (s: string): string[] => s.match(/\d+u?|<<|>>|[-+*/%()]|\S/g) ?? []
/** The value of a u32 constant expression (literals, + - * / % << >>, parentheses), or null. */
export function evalU32(src: string): number | null {
  const t = tokens(src.trim())
  let i = 0
  const prim = (): number => {
    const x = t[i++]
    if (x === '(') {
      const v = shift()
      if (t[i++] !== ')') throw new Error('paren')
      return v
    }
    if (x !== undefined && /^\d+u?$/.test(x)) return parseInt(x, 10) >>> 0
    throw new Error('token')
  }
  const mul = (): number => {
    let v = prim()
    for (;;) {
      const o = t[i]
      if (o === '*') { i++; v = Math.imul(v, prim()) >>> 0 }
      else if (o === '/' || o === '%') {
        i++
        const d = prim()
        if (d === 0) throw new Error('div')
        v = o === '/' ? Math.floor(v / d) >>> 0 : (v % d) >>> 0
      } else return v
    }
  }
  const add = (): number => {
    let v = mul()
    for (;;) {
      const o = t[i]
      if (o === '+') { i++; v = (v + mul()) >>> 0 }
      else if (o === '-') { i++; v = (v - mul()) >>> 0 }
      else return v
    }
  }
  const shift = (): number => {
    let v = add()
    for (;;) {
      const o = t[i]
      if (o === '<<') { i++; v = (v << add()) >>> 0 }
      else if (o === '>>') { i++; v = v >>> add() }
      else return v
    }
  }
  try {
    const v = shift()
    return i === t.length ? v : null
  } catch {
    return null
  }
}

/** `name` as an identifier of its own: not a member (`p.K`), not a declaration (`K: u32`). */
const subst = (text: string, name: string, lit: string): string => text.replace(new RegExp(`(?<![.\\w])${name}\\b(?!\\s*:)`, 'g'), lit)
/** The index of the bracket that closes the one at `open`. */
function closing(s: string, open: number, o: string, c: string): number {
  let d = 0
  for (let i = open; i < s.length; i++) {
    if (s[i] === o) d++
    else if (s[i] === c && --d === 0) return i
  }
  return -1
}
/** `body` without the bodies of the loops nested in it (what a break / continue there belongs to). */
function withoutNestedLoops(body: string): string {
  let flat = body
  for (;;) {
    const n = /\b(?:for|while)\s*\(|\bloop\s*\{/.exec(flat)
    if (!n) return flat
    const paren = n[0].endsWith('(') ? closing(flat, n.index + n[0].length - 1, '(', ')') : n.index
    const b0 = flat.indexOf('{', paren)
    const b1 = b0 < 0 ? -1 : closing(flat, b0, '{', '}')
    if (b1 < 0) return flat
    flat = flat.slice(0, n.index) + flat.slice(b1 + 1)
  }
}

/** The values a loop variable takes, or null when they are not compile-time constants. */
function tripValues(v: string, init: string, test: string, update: string): number[] | null {
  const cond = new RegExp(`^${v}\\s*(<=|>=|<|>|!=)\\s*(.+)$`).exec(test)
  if (!cond) return null
  const plus = new RegExp(`^${v}\\s*\\+=\\s*(.+)$`).exec(update)
  const next = update === `${v}++` ? `${v} + 1u` : plus ? `${v} + (${plus[1]})` : (new RegExp(`^${v}\\s*=\\s*(.+)$`).exec(update)?.[1] ?? null)
  let x = evalU32(init)
  const lim = evalU32(cond[2])
  if (x === null || lim === null || next === null) return null
  const holds = (a: number): boolean => (cond[1] === '<' ? a < lim : cond[1] === '<=' ? a <= lim : cond[1] === '>' ? a > lim : cond[1] === '>=' ? a >= lim : a !== lim)
  const out: number[] = []
  while (holds(x)) {
    out.push(x)
    if (out.length > MAX_TRIP) return null
    const nx = evalU32(subst(next, v, `${x}u`))
    if (nx === null) return null
    x = nx
  }
  return out
}

function unrollLoops(text: string, skip: string[]): string {
  let out = ''
  let pos = 0
  const re = /\bfor\s*\(/g
  for (;;) {
    re.lastIndex = pos
    const f = re.exec(text)
    if (!f) return out + text.slice(pos)
    const ho = f.index + f[0].length - 1
    const hc = closing(text, ho, '(', ')')
    const bo = hc < 0 ? -1 : text.indexOf('{', hc)
    const bc = bo < 0 ? -1 : closing(text, bo, '{', '}')
    if (bc < 0) return out + text.slice(pos) // not a loop this reads: leave the rest as written
    const head = text.slice(ho + 1, hc).split(';').map((s) => s.trim())
    const body = text.slice(bo + 1, bc)
    out += text.slice(pos, f.index)
    pos = bc + 1
    const init = head.length === 3 ? /^var\s+(\w+)\s*(?::\s*u32\s*)?=\s*(.+)$/.exec(head[0]) : null
    let values: number[] | null = null
    if (init && !skip.includes(init[1])) {
      const v = init[1]
      const jumps = /\b(break|continue|return)\b/.test(withoutNestedLoops(body))
      const assigned = new RegExp(`(?<![.\\w])${v}\\s*(=(?!=)|\\+=|-=|\\+\\+|--)`).test(body)
      if (!jumps && !assigned) values = tripValues(v, init[2], head[1], head[2])
    }
    if (values && init) for (const x of values) out += `{ ${unrollLoops(subst(body, init[1], `${x}u`), skip)} }\n`
    else out += text.slice(f.index, bo + 1) + unrollLoops(body, skip) + '}'
  }
}

/** `code` with the u32 overrides and constants it declares folded to literals (an override takes
 *  its value from `constants`, else its default) and, unless `opt` is null, its constant-count
 *  loops written out. `constants` comes back without the overrides that were folded: what is
 *  left is what the pipeline must still be created with. */
export function specialize(code: string, constants: Record<string, number> = {}, opt: UnrollOpt | null = {}): { code: string; constants: Record<string, number> } {
  let src = code.replace(/\/\/[^\n]*/g, '')
  const env = new Map<string, number>()
  const decls = [...src.matchAll(/^(override|const)\s+(\w+)\s*:\s*u32\s*=\s*([^;]+);[ \t]*$/gm)]
  for (const [full, kind, name, expr] of decls) {
    let e = expr
    for (const [k, v] of env) e = subst(e, k, `${v}u`)
    const given = kind === 'override' ? constants[name] : undefined
    const v = given !== undefined ? given >>> 0 : evalU32(e)
    if (v === null) continue
    env.set(name, v)
    src = src.replace(full, '')
  }
  for (const [k, v] of env) src = subst(src, k, `${v}u`)
  const left: Record<string, number> = {}
  for (const [k, v] of Object.entries(constants)) if (!env.has(k)) left[k] = v
  if (opt === null) return { code: src, constants: left }
  const unrolled = unrollLoops(src, opt.skip ?? [])
  return { code: unrolled.length <= MAX_BYTES ? unrolled : src, constants: left }
}
