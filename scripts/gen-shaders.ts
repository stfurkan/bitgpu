// Codegen: inline every kernel into src/shaders.generated.ts as a string map, so the runtime
// never fetch()es shader files. JSON.stringify handles all escaping (newlines, quotes).
//
// COMMENTS. The kernels' comments stay in shaders/*.wgsl; the inlined strings carry none
// (stripWgsl below: comments removed, trailing space trimmed, blank lines dropped, nothing else
// touched; at 0.29 the kernel text is 346 KB with comments and 207 KB without). The engine's
// text rewrites of kernel sources (nativeF16Scales in src/pipelines.ts, the WebKit unroller in
// src/unroll.ts) match code, never comments, so they act the same on either form.
//
// VARIANTS. Two kernel families exist only to change one storage type, so they are generated
// from their base kernel instead of being kept in lockstep by hand:
//
//   _kv16   the K/V cache is stored as f16 (kvCache: 'f16')
//   _af16   the decode activations are f16 (activation: 'f16')
//
// The base kernel names its varying type with a WGSL alias (`alias kv_t = f32;`) and writes
// every read or write of it through a conversion (`f32(Kc[i])`, `kv_t(v)`), which is the
// identity while the alias is f32. A variant is the base with that one alias line re-pointed
// to f16 and `enable f16;` added: nothing else is rewritten, so the generated WGSL reads like
// the base and cannot drift from it. Kernels whose logic really differs (the q8 cache, the
// rolling window, the no-subgroup reductions) stay hand-written files.
//
//   vit_lintq16   (bitgpu/vision) the vision encoder's tiled linear kernel with its integer
//                 weight codes held as f16 in workgroup memory
//
// The generated variants are also written to shaders/.generated/<name>.wgsl (git-ignored) so
// they can be read and so `npm run test:kernels` runs each engine variant against its base (the
// vision gate compares vit_lintq16 with vit_lintq and vit_linear).
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const shaderDir = join(here, '..', 'shaders')
const variantDir = join(shaderDir, '.generated')
const outFile = join(here, '..', 'src', 'shaders.generated.ts')

interface Family {
  /** the alias the base kernel declares as `alias <alias> = f32;` */
  alias: string
  what: string
  /** variant name -> base kernel */
  kernels: Record<string, string>
}
const FAMILIES: Family[] = [
  {
    alias: 'kv_t',
    what: "an f16-storage K/V cache (kvCache: 'f16'): one f32 -> f16 rounding at the cache write, all arithmetic f32",
    kernels: {
      attention_sg_kv16: 'attention_sg',
      attention_sg_kv16_roll: 'attention_sg_roll',
      attention_wg_kv16: 'attention_wg',
      attention_wg_kv16_roll: 'attention_wg_roll',
      rmsnorm_rope_sg_kv16: 'rmsnorm_rope_sg',
      copy_kv16: 'copy',
      attn1_scores_kv16: 'attn1_scores',
      attn1_scores_sg_kv16: 'attn1_scores_sg',
      attn1_flash_kv16: 'attn1_flash',
      attn1_softmix_kv16: 'attn1_softmix',
      attn1_mix_kv16: 'attn1_mix',
    },
  },
  {
    alias: 'act_t',
    what: "f16 decode activations (activation: 'f16'): f16 reads, writes and per-group dots, f32 accumulation",
    kernels: {
      rmsnorm_sg_af16: 'rmsnorm_sg',
      matmul_split_sg_af16: 'matmul_split_sg',
      matmul_resid_mr_sg_af16: 'matmul_resid_mr_sg',
      matmul_swiglu_mr_sg_af16: 'matmul_swiglu_mr_sg',
    },
  },
]

const files = readdirSync(shaderDir)
  .filter((f) => f.endsWith('.wgsl'))
  .sort()
const shaders = new Map<string, string>()
for (const file of files) shaders.set(file.slice(0, -'.wgsl'.length), readFileSync(join(shaderDir, file), 'utf8'))

// A variable declared inside a loop without an initializer must be written before it is read.
// WGSL zero-initializes it each time the declaration is reached, but Chrome on NVIDIA / Vulkan
// keeps the previous iteration's value (Tesla T4, Chrome 158: integer decode produced running
// totals there until 0.22.2). So every such declaration is listed here once it has been read
// for that property; a new one fails the build until it gets an initializer, an explicit
// zeroing loop, or an entry.
const LOOP_VARS_WRITTEN_FIRST = new Set([
  'attention_sg_roll:kd', 'attention_sg_roll:rot', 'attention_wg_roll:rot', 'norm_rope:rot',
  'rmsnorm_rope_sg:pd', 'rmsnorm_rope_sg:sgn', 'rmsnorm_rope_sg_kv8:pd', 'rmsnorm_rope_sg_kv8:sgn',
  'matmul_resid_tiled:xr', 'matmul_split_tiled:xr',
  'matmul_pop:la', 'matmul_pop_rows:la', 'hadamard_wg_unitq:pl', 'attn1_scores_kv8:blk', 'attn1_scores_sg:d', 'attn1_scores_sg_kv8:d', // zeroed by hand on the next line
])
function loopVars(name: string, src: string): string[] {
  const code = src.replace(/\/\/[^\n]*/g, '')
  const decls = new Map<number, string>()
  for (const m of code.matchAll(/\bvar\s+(\w+)\s*:\s*[^=;()]+;/g)) decls.set(m.index, m[1])
  const found: string[] = []
  const loops: boolean[] = []
  let stmt = 0 // where the text that leads up to the next '{' starts
  for (let i = 0; i < code.length; i++) {
    if (decls.has(i) && loops.some(Boolean)) found.push(`${name}:${decls.get(i)}`)
    const c = code[i]
    if (c === '{') loops.push(/\b(for|while|loop)\b/.test(code.slice(stmt, i)))
    else if (c === '}') loops.pop()
    // a for header holds two ';' inside its parentheses: only a ';' at depth 0 ends a statement
    if (c === '{' || c === '}' || (c === ';' && depthAt(code, stmt, i) === 0)) stmt = i + 1
  }
  return found
}
function depthAt(code: string, from: number, to: number): number {
  let d = 0
  for (let i = from; i < to; i++) d += code[i] === '(' ? 1 : code[i] === ')' ? -1 : 0
  return d
}
// The vision encoder's kernels (shaders/vision/) go to their own module, which only
// bitgpu/vision imports: the engine bundle carries none of them. Same loop-variable rule.
const visionDir = join(shaderDir, 'vision')
const vision = new Map<string, string>()
for (const file of readdirSync(visionDir).filter((f) => f.endsWith('.wgsl')).sort()) vision.set(file.slice(0, -'.wgsl'.length), readFileSync(join(visionDir, file), 'utf8'))
for (const name of vision.keys()) if (shaders.has(name)) throw new Error(`gen-shaders: shaders/vision/${name}.wgsl has the name of an engine kernel`)

// shaders/reference/: kernels the engine no longer runs, kept as what scripts/verify-kernels.mjs
// compares the engine's kernels with. They are inlined nowhere; the same loop-variable rule.
const refDir = join(shaderDir, 'reference')
const reference = new Map(readdirSync(refDir).filter((f) => f.endsWith('.wgsl')).map((f) => [f.slice(0, -'.wgsl'.length), readFileSync(join(refDir, f), 'utf8')]))

const unlisted = [...shaders, ...vision, ...reference].flatMap(([name, src]) => loopVars(name, src)).filter((v) => !LOOP_VARS_WRITTEN_FIRST.has(v))
if (unlisted.length) {
  console.error(`gen-shaders: loop-scoped variable(s) without an initializer: ${unlisted.join(', ')}\n  give each an initializer or zero it by hand (see LOOP_VARS_WRITTEN_FIRST in scripts/gen-shaders.ts)`)
  process.exit(1)
}

/** WGSL without its comments: `//` line comments and (nested) block comments removed, trailing
 *  space trimmed, blank lines dropped. Indentation and every code token stay as written (a block
 *  comment between two tokens becomes a space, so they cannot join). */
function stripWgsl(src: string): string {
  let out = ''
  for (let i = 0; i < src.length; ) {
    if (src.startsWith('//', i)) {
      const e = src.indexOf('\n', i)
      i = e < 0 ? src.length : e
    } else if (src.startsWith('/*', i)) {
      let depth = 1
      for (i += 2; i < src.length && depth > 0; ) {
        if (src.startsWith('/*', i)) (depth++, (i += 2))
        else if (src.startsWith('*/', i)) (depth--, (i += 2))
        else i++
      }
      out += ' '
    } else out += src[i++]
  }
  return out
    .split('\n')
    .map((l) => l.replace(/[ \t\r]+$/, ''))
    .filter((l) => l !== '')
    .join('\n') + '\n'
}

function variantOf(name: string, base: string, fam: Family, from: Map<string, string> = shaders, dir = 'shaders'): string {
  const code = from.get(base)
  if (code === undefined) throw new Error(`gen-shaders: ${name} is generated from ${base}, which does not exist`)
  const decl = new RegExp(`^alias ${fam.alias} = f32;.*$`, 'gm')
  if ((code.match(decl) ?? []).length !== 1) throw new Error(`gen-shaders: ${dir}/${base}.wgsl must declare 'alias ${fam.alias} = f32;' exactly once (it has the ${name} variant)`)
  const lines = code.replace(decl, `alias ${fam.alias} = f16;`).split('\n')
  // `enable` directives must precede every declaration: put it at the first line of code
  const first = lines.findIndex((l) => l.trim() !== '' && !l.startsWith('//'))
  if (!lines.some((l) => l.trim() === 'enable f16;')) lines.splice(first, 0, 'enable f16;')
  return `// ${name}: ${base} with ${fam.what}.\n// Generated by scripts/gen-shaders.ts from ${dir}/${base}.wgsl - change that file, not this text.\n//\n${lines.join('\n')}`
}

rmSync(variantDir, { recursive: true, force: true })
mkdirSync(variantDir)
let nVariants = 0
for (const fam of FAMILIES)
  for (const [name, base] of Object.entries(fam.kernels)) {
    if (shaders.has(name)) throw new Error(`gen-shaders: ${name} is generated from ${base}; remove the hand-written shaders/${name}.wgsl`)
    const code = variantOf(name, base, fam)
    shaders.set(name, code)
    writeFileSync(join(variantDir, `${name}.wgsl`), code)
    nVariants++
  }
// the kernel test reads this to know which (variant, base) pairs to compare
writeFileSync(join(variantDir, 'variants.json'), JSON.stringify(Object.fromEntries(FAMILIES.flatMap((f) => Object.entries(f.kernels).map(([name, base]) => [name, { base, alias: f.alias }]))), null, 2) + '\n')

let body = ''
let rawBytes = 0
let strippedBytes = 0
const inline = (code: string): string => {
  const t = stripWgsl(code)
  rawBytes += code.length
  strippedBytes += t.length
  return JSON.stringify(t)
}
for (const name of [...shaders.keys()].sort()) body += `  ${JSON.stringify(name)}: ${inline(shaders.get(name)!)},\n`

const out =
  '// AUTO-GENERATED by scripts/gen-shaders.ts from shaders/*.wgsl. Do not edit by hand.\n' +
  `export const SHADERS: Record<string, string> = {\n${body}}\n`

writeFileSync(outFile, out)
// the vision kernels' own variant (same mechanism; not in variants.json, which lists engine kernels)
let nVisionVariants = 0
const VISION_FAMILIES: Family[] = [
  {
    alias: 'code_t',
    what: 'its integer weight codes held as f16 in workgroup memory (shader-f16): exact for -127..127, so the same bits in half the memory',
    kernels: { vit_lintq16: 'vit_lintq' },
  },
]
for (const fam of VISION_FAMILIES)
  for (const [name, base] of Object.entries(fam.kernels)) {
    if (vision.has(name)) throw new Error(`gen-shaders: ${name} is generated from ${base}; remove the hand-written shaders/vision/${name}.wgsl`)
    const code = variantOf(name, base, fam, vision, 'shaders/vision')
    vision.set(name, code)
    writeFileSync(join(variantDir, `${name}.wgsl`), code)
    nVisionVariants++
  }
let vbody = ''
for (const name of [...vision.keys()].sort()) vbody += `  ${JSON.stringify(name)}: ${inline(vision.get(name)!)},\n`
writeFileSync(join(here, '..', 'src', 'vision', 'shaders.generated.ts'), '// AUTO-GENERATED by scripts/gen-shaders.ts from shaders/vision/*.wgsl. Do not edit by hand.\n' + `export const VISION_SHADERS: Record<string, string> = {\n${vbody}}\n`)
console.log(`gen-shaders: inlined ${shaders.size} shaders (${files.length} files + ${nVariants} generated variants) -> src/shaders.generated.ts, ${vision.size} vision shaders (${nVisionVariants} generated) -> src/vision/shaders.generated.ts; ${(rawBytes / 1024).toFixed(0)} KB of WGSL, ${(strippedBytes / 1024).toFixed(0)} KB without comments`)
