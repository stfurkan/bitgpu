// Byte-level incremental JSON validator + schema enforcer for constrained decoding
// (format: 'json' and format: { json: { schema } }).
//
// Operates on UTF-8 BYTES, not characters, because tokens are byte sequences: a multi-byte
// character can be split across tokens, and at the byte level that is unambiguous (multi-byte
// sequences only occur inside strings, where the machine tracks the UTF-8 sequence state).
// The machine answers two questions the candidate filter needs, incrementally and cheaply:
//   - would appending these bytes keep the text a valid (schema-conforming) JSON prefix?
//   - is the root value complete?
// The root must be an object or an array (like every "JSON mode" in practice); that also makes
// completion detection unambiguous (a root number would be extendable forever).
//
// The schema SUBSET is enforced token-by-token, so a conforming document is the only thing the
// model can produce: value types, object required keys + additionalProperties: false (key names
// become a prefix-constrained choice set), array minItems/maxItems (closing early or adding past
// the cap is filtered out), string enums (byte-prefix matching against the literals), integer
// (no fraction/exponent), nested to any depth. Local `$ref`s (to `#/$defs/x` / `#/definitions/x`)
// are inlined, `type: [T, 'null']` and an `anyOf` / `oneOf` with a `{ type: 'null' }` branch make
// a value nullable, `const` is a one-value enum, and `anyOf` is accepted where it is a
// discriminated union (resolveJsonSchema, run before validation). validateJsonSchema THROWS on any
// CONSTRAINING keyword outside the subset - silent partial enforcement would be false confidence. Purely
// ANNOTATION keywords (description, title, default, examples, $schema, ...) carry no constraint,
// so they are accepted and ignored: real MCP / OpenAI tool schemas pass through unmodified, and a
// property's `description` reaches the model through the chat template even though the byte machine
// never looks at it.

/** The enforceable JSON Schema subset (see validateJsonSchema). */
export interface JsonSchema {
  /** One type, or a type and `'null'` (`['string', 'null']`: a string or null). A list of two
   *  non-null types throws. */
  type?: 'object' | 'array' | 'string' | 'number' | 'integer' | 'boolean' | 'null' | ['object' | 'array' | 'string' | 'number' | 'integer' | 'boolean' | 'null', 'object' | 'array' | 'string' | 'number' | 'integer' | 'boolean' | 'null']
  properties?: Record<string, JsonSchema>
  required?: string[]
  additionalProperties?: boolean
  items?: JsonSchema
  minItems?: number
  maxItems?: number
  /** String literals; a `null` in the list makes the value nullable when the type allows null. */
  enum?: (string | null)[]
  /** A single string literal (a one-value enum), or null. */
  const?: string | null
  /** DISCRIMINATED union only: every branch an object with additionalProperties: false, sharing
   *  one required property whose single-value enum differs per branch (the discriminator), with
   *  any other shared property schema identical across branches. General oneOf throws. A branch
   *  `{ type: 'null' }` makes the value nullable instead (two branches: "the other one, or null"). */
  oneOf?: JsonSchema[]
  /** Accepted where `oneOf` is: a discriminated union, or one schema and `{ type: 'null' }`. */
  anyOf?: JsonSchema[]
  /** A local reference, `#/$defs/<name>` or `#/definitions/<name>` (resolved against the root
   *  schema and inlined; recursive references throw). Only annotations may stand beside it. */
  $ref?: string
  /** Definitions for `$ref` (read at the root). */
  $defs?: Record<string, JsonSchema>
  definitions?: Record<string, JsonSchema>
  /** Integer range (type 'integer' only - float ranges are not incrementally enforceable).
   *  Enforced with prefix feasibility: a digit is only permitted while SOME completion can still
   *  land in range, so the machine can never get stuck mid-number. */
  minimum?: number
  maximum?: number
  /** String length in code points (a \uXXXX escape counts as one); type 'string' only, and not
   *  combinable with enum (the literals already fix the length). */
  minLength?: number
  maxLength?: number
  // ── annotation / metadata keywords: carried, never enforced (see ANNOTATIONS) ──
  /** Human-readable docs. Ignored by the enforcer, but the chat template renders the tools list
   *  (parameters included) into the model's prompt, so a property `description` DOES reach the
   *  model - the reason MCP/OpenAI tool schemas pass through unmodified. */
  description?: string
  title?: string
  default?: unknown
  examples?: unknown[]
  deprecated?: boolean
  readOnly?: boolean
  writeOnly?: boolean
  $comment?: string
  $schema?: string
  $id?: string
}

const SUPPORTED = new Set(['type', 'properties', 'required', 'additionalProperties', 'items', 'minItems', 'maxItems', 'enum', 'oneOf', 'minimum', 'maximum', 'minLength', 'maxLength'])
// Annotation / metadata keywords carry NO constraint, so accepting-and-ignoring them is lossless -
// not "silent partial enforcement" (that risk is only for keywords that LOOK enforced but aren't).
// This lets real MCP / OpenAI tool schemas - which put `description` on nearly every property, and
// `$schema` at the root - pass through untouched, and their descriptions reach the model via the
// chat template. Genuinely-constraining-but-unsupported keywords (pattern, format, multipleOf,
// allOf, not, contains, uniqueItems, ...) still THROW - stripping just those is a far smaller ask
// than stripping all documentation. ($ref, const, anyOf and nullable types are read by the
// resolve pass below, which throws for the forms of them it cannot enforce.)
const ANNOTATIONS = new Set(['description', 'title', 'default', 'examples', 'deprecated', 'readOnly', 'writeOnly', '$comment', '$schema', '$id'])
const TYPES = new Set(['object', 'array', 'string', 'number', 'integer', 'boolean', 'null'])

// ── the resolve pass ─────────────────────────────────────────────────────────
// resolveJsonSchema turns the accepted forms into the subset the machine enforces: `$ref`s
// inlined (one shared object per definition), `$defs` / `definitions` dropped, a nullable value
// marked with NULLABLE (a symbol: never seen by Object.keys or JSON.stringify), `const` and an
// enum's `null` folded into `enum` + NULLABLE, `anyOf` renamed to `oneOf`. A schema that uses none
// of these comes back as the same object, so everything that validated before is enforced from
// the same objects as before. Every node it returns is remembered (READY) and not resolved again.
const NULLABLE: unique symbol = Symbol('bitgpu nullable')
type Node = JsonSchema & { [NULLABLE]?: true }
const READY = new WeakSet<object>()
const ANYOF = new WeakSet<object>() // oneOf nodes written as anyOf (for error messages)
/** The value may also be the literal null (after resolveJsonSchema). */
export const isNullable = (s: JsonSchema | null | undefined): boolean => !!s && (s as Node)[NULLABLE] === true
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const typeOf = (s: JsonSchema | null | undefined): string | undefined => s?.type as string | undefined

/** Resolve a schema for enforcement (see above). Throws, naming the place, on a `$ref` that is
 *  not local (`#/$defs/<name>` or `#/definitions/<name>`), names no definition, refers to itself
 *  through any chain, or stands beside a constraining keyword; on a type list that is not
 *  [T, 'null']; on a `const` that is not a string or null. Never loops: a recursive chain is
 *  detected when it closes. */
export function resolveJsonSchema(schema: JsonSchema, path = 'schema'): JsonSchema {
  if (!isObj(schema) || READY.has(schema)) return schema
  const root = schema
  const memo = new Map<string, JsonSchema>()
  const open: string[] = []
  const constraining = (node: Record<string, unknown>, except: string[]): string[] =>
    Object.keys(node).filter((k) => !except.includes(k) && !ANNOTATIONS.has(k) && k !== '$defs' && k !== 'definitions')
  const ref = (r: unknown, at: string): JsonSchema => {
    const m = typeof r === 'string' ? /^#\/(\$defs|definitions)\/([^/]+)$/.exec(r) : null
    if (!m) throw new Error(`bitgpu/chat: $ref ${JSON.stringify(r)} at ${at} is not supported (only local references to #/$defs/<name> or #/definitions/<name>)`)
    const hit = memo.get(r as string)
    if (hit) return hit
    if (open.includes(r as string)) throw new Error(`bitgpu/chat: $ref ${JSON.stringify(r)} at ${at} is recursive (${[...open.slice(open.indexOf(r as string)), r].join(' -> ')}); recursive schemas are not supported`)
    let name = m[2].replace(/~1/g, '/').replace(/~0/g, '~')
    try {
      name = decodeURIComponent(name)
    } catch {
      // not percent-encoded: keep the name as written
    }
    const defs = (root as Record<string, unknown>)[m[1]]
    const target = isObj(defs) && Object.hasOwn(defs, name) ? defs[name] : undefined
    if (!isObj(target)) throw new Error(`bitgpu/chat: $ref ${JSON.stringify(r)} at ${at} names no definition (the root schema's ${m[1]} has no '${name}')`)
    open.push(r as string)
    const out = norm(target as JsonSchema, `#/${m[1]}/${name}`)
    open.pop()
    memo.set(r as string, out)
    return out
  }
  const norm = (node: JsonSchema, at: string): JsonSchema => {
    if (!isObj(node) || READY.has(node)) return node
    const n = node as Record<string, unknown>
    if (n.$ref !== undefined) {
      const extra = constraining(n, ['$ref'])
      if (extra.length) throw new Error(`bitgpu/chat: $ref at ${at} cannot be combined with ${extra.join(', ')} (only annotations may stand beside it)`)
      return ref(n.$ref, at)
    }
    let out: Record<string, unknown> | null = null
    const edit = (): Record<string, unknown> => (out ??= { ...n })
    if (n.$defs !== undefined) delete edit().$defs
    if (n.definitions !== undefined) delete edit().definitions
    let nullable = (node as Node)[NULLABLE] === true
    let typeAllowsNull = n.type === undefined || n.type === 'null'
    if (Array.isArray(n.type)) {
      const ts = n.type as unknown[]
      if (ts.length === 1) edit().type = ts[0]
      else if (ts.length === 2 && ts[0] !== ts[1] && ts.includes('null')) {
        edit().type = ts[0] === 'null' ? ts[1] : ts[0]
        nullable = typeAllowsNull = true
      } else throw new Error(`bitgpu/chat: type ${JSON.stringify(ts)} at ${at} is not supported (a type list must be one type and 'null'; a union of two non-null types is not enforceable)`)
    }
    if (n.const !== undefined) {
      if (n.enum !== undefined) throw new Error(`bitgpu/chat: const and enum at ${at} cannot be combined`)
      if (typeof n.const === 'string') edit().enum = [n.const]
      else if (n.const === null) {
        if (!typeAllowsNull) throw new Error(`bitgpu/chat: const null at ${at} contradicts its type`)
        edit().type = 'null'
        nullable = false
      } else throw new Error(`bitgpu/chat: const at ${at} must be a string or null (got ${JSON.stringify(n.const)})`)
      delete edit().const
    }
    const en = (out ?? n).enum
    if (Array.isArray(en) && en.includes(null)) {
      const strs = en.filter((v) => v !== null)
      if (strs.length === 0) {
        if (!typeAllowsNull) throw new Error(`bitgpu/chat: enum [null] at ${at} contradicts its type`)
        delete edit().enum
        edit().type = 'null'
        nullable = false
      } else {
        edit().enum = strs
        nullable = typeAllowsNull
      }
    } else if (Array.isArray(en) && Array.isArray(n.type)) nullable = false // null is not among the literals
    if (n.anyOf !== undefined && n.oneOf !== undefined) throw new Error(`bitgpu/chat: anyOf and oneOf at ${at} cannot be combined`)
    const kw = n.anyOf !== undefined ? 'anyOf' : n.oneOf !== undefined ? 'oneOf' : null
    if (kw && Array.isArray(n[kw])) {
      const branches = (n[kw] as JsonSchema[]).map((b, i) => norm(b, `${at}.${kw}[${i}]`))
      const isNull = (b: JsonSchema): boolean => isObj(b) && b.type === 'null' && !isNullable(b) && constraining(b as Record<string, unknown>, ['type']).length === 0
      const rest = branches.filter((b) => !isNull(b))
      if (branches.length - rest.length > 1) throw new Error(`bitgpu/chat: ${kw} at ${at} has more than one null branch`)
      if (rest.length < branches.length) {
        const extra = constraining(out ?? n, [kw])
        if (extra.length) throw new Error(`bitgpu/chat: ${kw} at ${at} cannot combine with other keywords (got ${extra.join(', ')})`)
        if (rest.length === 0) throw new Error(`bitgpu/chat: ${kw} at ${at} has no branch besides null`)
        const merged: Record<string, unknown> = rest.length === 1 ? { ...(rest[0] as Record<string, unknown>) } : { oneOf: rest }
        if (rest.length > 1 && kw === 'anyOf') ANYOF.add(merged)
        ;(merged as Node)[NULLABLE] = true
        READY.add(merged)
        return merged as JsonSchema
      }
      if (kw === 'anyOf' || branches.some((b, i) => b !== (n[kw] as JsonSchema[])[i])) {
        const o = edit()
        delete o[kw]
        o.oneOf = branches
        if (kw === 'anyOf') ANYOF.add(o)
      }
    }
    if (isObj(n.properties)) {
      const props = n.properties as Record<string, JsonSchema>
      let changed = false
      const np: Record<string, JsonSchema> = {}
      for (const [k, v] of Object.entries(props)) {
        const r = norm(v, `${at}.properties.${k}`)
        // an own key, whatever its name ("__proto__" would set the prototype by assignment)
        Object.defineProperty(np, k, { value: r, enumerable: true, writable: true, configurable: true })
        if (r !== v) changed = true
      }
      if (changed) edit().properties = np
    }
    if (isObj(n.items)) {
      const it = norm(n.items as JsonSchema, `${at}.items`)
      if (it !== n.items) edit().items = it
    }
    if (nullable !== ((node as Node)[NULLABLE] === true)) {
      const o = edit() as Node
      if (nullable) o[NULLABLE] = true
      else delete o[NULLABLE]
    }
    const res = (out ?? node) as JsonSchema
    READY.add(res)
    return res
  }
  return norm(root, path)
}

/** Structural identity of schemas for the shared-property comparison of union branches: two
 *  get the same key exactly when their JSON text (with nullability, which JSON.stringify cannot
 *  see) is the same. Each node is keyed once (a WeakMap) and a child is named by the number of
 *  its distinct structure, so a definition reached along many paths (a diamond of $refs) costs
 *  its size once, not once per path as JSON text of the expanded tree would. */
function schemaKeys(): (v: JsonSchema) => string {
  const memo = new WeakMap<object, string>()
  const intern = new Map<string, string>()
  const skip = (x: unknown): boolean => x === undefined || typeof x === 'function' || typeof x === 'symbol' // as JSON.stringify
  const key = (v: unknown): string => {
    if (typeof v !== 'object' || v === null) return JSON.stringify(v) ?? 'null'
    const hit = memo.get(v)
    if (hit !== undefined) return hit
    let text: string
    if (Array.isArray(v)) text = `[${v.map((x) => (skip(x) ? 'null' : key(x))).join(',')}]`
    else {
      const parts: string[] = []
      for (const [k, x] of Object.entries(v)) if (!skip(x)) parts.push(`${JSON.stringify(k)}:${key(x)}`)
      if ((v as Node)[NULLABLE]) parts.push('"\u0000nullable":true')
      text = `{${parts.join(',')}}`
    }
    let id = intern.get(text)
    if (id === undefined) intern.set(text, (id = `#${intern.size}`))
    memo.set(v, id)
    return id
  }
  return key
}

/** The discriminator of a branch list: a property required by every branch, with a single-value
 *  string enum in every branch, all values distinct. null when the union is not discriminated. */
export function findDiscriminator(branches: JsonSchema[]): string | null {
  const prop = (b: JsonSchema, k: string): JsonSchema | undefined => (b.properties && Object.hasOwn(b.properties, k) ? b.properties[k] : undefined) // own keys only
  for (const k of Object.keys(branches[0]?.properties ?? {})) {
    if (branches.every((b) => b.required?.includes(k) && prop(b, k)?.enum?.length === 1)) {
      const vals = branches.map((b) => (b.properties as Record<string, JsonSchema>)[k].enum?.[0])
      if (new Set(vals).size === branches.length) return k
    }
  }
  return null
}

/** Validate a schema against the enforceable subset; throws listing anything unsupported. Local
 *  `$ref`s, nullable forms, `const` and `anyOf` are resolved first. */
export function validateJsonSchema(schema: JsonSchema, path = 'schema', isRoot = true): void {
  validateNode(resolveJsonSchema(schema, path), path, isRoot, { seen: new Set(), key: schemaKeys() })
}

// `seen`: the nodes already validated in this call. A definition referenced from many places is
// one shared object after resolving; it is checked once, not once per path to it.
function validateNode(schema: JsonSchema, path: string, isRoot: boolean, cx: { seen: Set<JsonSchema>; key: (v: JsonSchema) => string }): void {
  if (!isRoot && cx.seen.has(schema)) return
  cx.seen.add(schema)
  const unknown = Object.keys(schema).filter((k) => !SUPPORTED.has(k) && !ANNOTATIONS.has(k))
  if (unknown.length) throw new Error(`bitgpu/chat: unsupported JSON Schema keyword(s) at ${path}: ${unknown.join(', ')} (enforceable subset: ${[...SUPPORTED].join(', ')}, and local $ref, const, anyOf, nullable types; annotations accepted-and-ignored: ${[...ANNOTATIONS].join(', ')})`)
  if (isRoot && isNullable(schema)) throw new Error(`bitgpu/chat: the schema root at ${path} cannot be nullable; JSON mode requires a container root`)
  if (schema.oneOf !== undefined) {
    const kw = ANYOF.has(schema) ? 'anyOf' : 'oneOf'
    const extra = Object.keys(schema).filter((k) => k !== 'oneOf' && !ANNOTATIONS.has(k))
    if (extra.length) throw new Error(`bitgpu/chat: ${kw} at ${path} cannot combine with other keywords (got ${extra.join(', ')})`)
    if (!Array.isArray(schema.oneOf) || schema.oneOf.length < 2) throw new Error(`bitgpu/chat: ${kw} at ${path} needs at least 2 branches`)
    schema.oneOf.forEach((b, i) => {
      validateNode(resolveJsonSchema(b, `${path}.${kw}[${i}]`), `${path}.${kw}[${i}]`, false, cx)
      if (b.type !== 'object' || b.additionalProperties !== false || b.properties === undefined || isNullable(b))
        throw new Error(`bitgpu/chat: every ${kw} branch must be { type: 'object', additionalProperties: false, properties: ... } (${path}.${kw}[${i}])`)
    })
    const disc = findDiscriminator(schema.oneOf)
    if (disc === null)
      throw new Error(`bitgpu/chat: ${kw} at ${path} must be a DISCRIMINATED union - a property required by every branch whose single-value enum differs per branch`)
    const shared = new Map<string, string>()
    for (const b of schema.oneOf)
      for (const [k, v] of Object.entries(b.properties ?? {})) {
        if (k === disc) continue
        const s = cx.key(v)
        const prev = shared.get(k)
        if (prev !== undefined && prev !== s)
          throw new Error(`bitgpu/chat: property '${k}' differs between ${kw} branches at ${path} (non-discriminator properties shared by branches must be identical)`)
        shared.set(k, s)
      }
    return // a oneOf node carries nothing else
  }
  if (schema.type !== undefined && !TYPES.has(typeOf(schema) as string)) throw new Error(`bitgpu/chat: unsupported type '${schema.type}' at ${path}`)
  if (schema.minimum !== undefined || schema.maximum !== undefined) {
    if (schema.type !== 'integer') throw new Error(`bitgpu/chat: minimum/maximum at ${path} require type 'integer' (float ranges are not incrementally enforceable)`)
    if (schema.minimum !== undefined && !Number.isSafeInteger(schema.minimum)) throw new Error(`bitgpu/chat: minimum at ${path} must be a safe integer`)
    if (schema.maximum !== undefined && !Number.isSafeInteger(schema.maximum)) throw new Error(`bitgpu/chat: maximum at ${path} must be a safe integer`)
    if (schema.minimum !== undefined && schema.maximum !== undefined && schema.minimum > schema.maximum) throw new Error(`bitgpu/chat: minimum > maximum at ${path}`)
  }
  if (schema.minLength !== undefined || schema.maxLength !== undefined) {
    if (schema.type !== 'string') throw new Error(`bitgpu/chat: minLength/maxLength at ${path} require type 'string'`)
    if (schema.enum !== undefined) throw new Error(`bitgpu/chat: minLength/maxLength at ${path} cannot combine with enum`)
    for (const [k, v] of [['minLength', schema.minLength], ['maxLength', schema.maxLength]] as const)
      if (v !== undefined && (!Number.isSafeInteger(v) || v < 0)) throw new Error(`bitgpu/chat: ${k} at ${path} must be a non-negative integer`)
    if (schema.minLength !== undefined && schema.maxLength !== undefined && schema.minLength > schema.maxLength) throw new Error(`bitgpu/chat: minLength > maxLength at ${path}`)
  }
  if (isRoot && schema.type !== undefined && schema.type !== 'object' && schema.type !== 'array')
    throw new Error(`bitgpu/chat: the schema root must be an object or array (got '${schema.type}'); JSON mode requires a container root`)
  if (schema.enum !== undefined) {
    if (!Array.isArray(schema.enum) || schema.enum.length === 0 || !schema.enum.every((v) => typeof v === 'string'))
      throw new Error(`bitgpu/chat: enum at ${path} must be a non-empty array of strings`)
    for (const v of schema.enum as string[])
      if (/["\\\u0000-\u001f]/.test(v)) throw new Error(`bitgpu/chat: enum value ${JSON.stringify(v)} at ${path} contains characters that require JSON escaping (unsupported)`)
    if (schema.type !== undefined && schema.type !== 'string') throw new Error(`bitgpu/chat: enum at ${path} requires type 'string'`)
  }
  if (schema.required !== undefined && schema.properties !== undefined)
    for (const k of schema.required) if (!Object.hasOwn(schema.properties, k)) throw new Error(`bitgpu/chat: required key '${k}' at ${path} is missing from properties`)
  if (schema.additionalProperties === false && schema.properties === undefined)
    throw new Error(`bitgpu/chat: additionalProperties: false at ${path} needs a properties map`)
  if (schema.properties !== undefined)
    for (const [k, v] of Object.entries(schema.properties)) {
      if (/["\\\u0000-\u001f]/.test(k)) throw new Error(`bitgpu/chat: property name ${JSON.stringify(k)} at ${path} contains characters that require JSON escaping (unsupported)`)
      validateNode(resolveJsonSchema(v, `${path}.properties.${k}`), `${path}.properties.${k}`, false, cx)
    }
  if (schema.items !== undefined) validateNode(resolveJsonSchema(schema.items, `${path}.items`), `${path}.items`, false, cx)
  if (schema.minItems !== undefined && schema.maxItems !== undefined && schema.minItems > schema.maxItems)
    throw new Error(`bitgpu/chat: minItems > maxItems at ${path}`)
}

const enum P {
  ROOT, // expecting ws | { | [
  VALUE, // expecting a value (after ':' or after ',' in an array - a close is NOT valid here)
  ARR0, // in array, right after '[': value or ']'
  KEY_OR_CLOSE, // in object, after '{': key string or '}'
  KEY, // in object, after ',': key string
  COLON, // in object, after a key string
  AFTER, // after a value: ',' | container close (or DONE at root)
  STRING, // inside a string (strKind tells key / plain value / enum value)
  STR_ESC, // after '\' in a string
  STR_U, // inside \uXXXX (uLeft hex digits remaining)
  NUMBER, // inside a number (numSub tracks the numeric sub-state)
  LITERAL, // inside true/false/null (litWord/litPos)
  DONE, // root value complete: whitespace only
}

const enum N {
  INT0, // after '-' : expecting first integer digit
  INTZ, // after leading '0' : only . e E or end
  INT, // in integer digits
  FRAC0, // after '.' : expecting first fraction digit
  FRAC, // in fraction digits
  EXPS, // after e/E : expecting sign or digit
  EXP0, // after exponent sign : expecting first digit
  EXP, // in exponent digits
}

const WS = new Set([0x20, 0x09, 0x0a, 0x0d])
const isDigit = (b: number): boolean => b >= 0x30 && b <= 0x39
const isHex = (b: number): boolean => isDigit(b) || (b >= 0x41 && b <= 0x46) || (b >= 0x61 && b <= 0x66)
// A number can legally END at ws , ] } - the terminating byte is re-dispatched to AFTER.
const numberDone = (s: N): boolean => s === N.INTZ || s === N.INT || s === N.FRAC || s === N.EXP

/** Per-open-container schema context (parallel to the container stack). */
interface Ctx {
  kind: '{' | '['
  node: JsonSchema | null // the schema governing this container (null = unconstrained)
  seen: string[] // objects: property names already committed (byte space)
  count: number // arrays: completed items
  // oneOf: the still-live branches of a discriminated union (pruned as keys commit and when the
  // discriminator value lands); null for plain containers.
  branches: JsonSchema[] | null
  discRaw: string | null // discriminator property name (raw)
  discKey: string | null // discriminator property name (byte space)
  discPending: boolean // the string value currently open is the discriminator
}

const utf8 = new TextEncoder()

export class JsonMachine {
  private stack: Ctx[] = []
  private phase: P = P.ROOT
  private uLeft = 0
  private utf8Left = 0 // pending UTF-8 continuation bytes inside a string
  private numSub: N = N.INT
  private numInt = false // integer schema: fraction/exponent banned
  private litWord = ''
  private litPos = 0
  private strKind: 'key' | 'value' | 'enum' = 'value'
  private strBuf = '' // raw bytes (as charcodes) of the current key / enum string
  private strTracking = false // whether strBuf is being accumulated
  private enumCands: string[] | null = null // byte-space enum literals for the current string
  private strLenOn = false // minLength/maxLength active for the current string
  private strCount = 0 // code points so far (continuation bytes and \uXXXX tails do not count)
  private strMin = 0
  private strMax = Infinity
  private numMin: number | null = null // integer bounds for the current number (null = none)
  private numMax: number | null = null
  private numBuf = '' // the number's text so far (only maintained while bounds are active)
  private pending: JsonSchema | null = null // schema of the value about to open
  private wsRun = 0 // consecutive STRUCTURAL whitespace bytes (between JSON tokens)

  private readonly root: JsonSchema | null
  constructor(root: JsonSchema | null = null) {
    // resolved once per schema (a resolved node is remembered, so clones skip this)
    this.root = root && resolveJsonSchema(root)
    this.pending = this.root
  }

  clone(): JsonMachine {
    const m = new JsonMachine(this.root)
    m.stack = this.stack.map((c) => ({ kind: c.kind, node: c.node, seen: c.seen.slice(), count: c.count, branches: c.branches ? c.branches.slice() : null, discRaw: c.discRaw, discKey: c.discKey, discPending: c.discPending }))
    m.phase = this.phase
    m.uLeft = this.uLeft
    m.utf8Left = this.utf8Left
    m.numSub = this.numSub
    m.numInt = this.numInt
    m.litWord = this.litWord
    m.litPos = this.litPos
    m.strKind = this.strKind
    m.strBuf = this.strBuf
    m.strTracking = this.strTracking
    m.enumCands = this.enumCands
    m.strLenOn = this.strLenOn
    m.strCount = this.strCount
    m.strMin = this.strMin
    m.strMax = this.strMax
    m.numMin = this.numMin
    m.numMax = this.numMax
    m.numBuf = this.numBuf
    m.pending = this.pending
    m.wsRun = this.wsRun
    return m
  }

  get complete(): boolean {
    return this.phase === P.DONE
  }

  /** Feed bytes; false = the text stopped being a valid schema-conforming prefix (state is then undefined). */
  feed(bytes: Uint8Array): boolean {
    for (let i = 0; i < bytes.length; i++) if (!this.byte(bytes[i])) return false
    return true
  }

  private top(): Ctx | undefined {
    return this.stack[this.stack.length - 1]
  }

  /** Byte-space form of a string literal (what strBuf accumulates). */
  private static bytesOf(s: string): string {
    return String.fromCharCode(...utf8.encode(s))
  }

  private openValue(b: number): boolean {
    const sc = this.pending
    const t = typeOf(sc)
    if (b === 0x6e && isNullable(sc)) {
      // a nullable value: the literal null, whatever else the schema allows
      this.litWord = 'null'
      this.litPos = 1
      this.phase = P.LITERAL
      this.pending = null
      return true
    }
    if (sc?.enum !== undefined && b !== 0x22) return false // an enum value can only be a string
    if (sc?.oneOf !== undefined) {
      // discriminated union: always an object; keys draw from the union of the live branches
      // until the discriminator value commits to exactly one
      if (b !== 0x7b) return false
      const discRaw = findDiscriminator(sc.oneOf) as string // guaranteed by validation
      this.stack.push({ kind: '{', node: null, seen: [], count: 0, branches: sc.oneOf.slice(), discRaw, discKey: JsonMachine.bytesOf(discRaw), discPending: false })
      this.phase = P.KEY_OR_CLOSE
      this.pending = null
      return true
    }
    if (b === 0x7b) {
      if (t !== undefined && t !== 'object') return false
      this.stack.push({ kind: '{', node: sc ?? null, seen: [], count: 0, branches: null, discRaw: null, discKey: null, discPending: false })
      this.phase = P.KEY_OR_CLOSE
    } else if (b === 0x5b) {
      if (t !== undefined && t !== 'array') return false
      this.stack.push({ kind: '[', node: sc ?? null, seen: [], count: 0, branches: null, discRaw: null, discKey: null, discPending: false })
      this.phase = P.ARR0
    } else if (b === 0x22) {
      if (t !== undefined && t !== 'string') return false
      this.strKind = sc?.enum ? 'enum' : 'value'
      this.enumCands = sc?.enum ? (sc.enum as string[]).map(JsonMachine.bytesOf) : null
      this.strBuf = ''
      this.strTracking = this.strKind === 'enum'
      this.strLenOn = sc?.minLength !== undefined || sc?.maxLength !== undefined
      this.strCount = 0
      this.strMin = sc?.minLength ?? 0
      this.strMax = sc?.maxLength ?? Infinity
      this.phase = P.STRING
    } else if (b === 0x2d || isDigit(b)) {
      if (t !== undefined && t !== 'number' && t !== 'integer') return false
      this.numInt = t === 'integer'
      this.numMin = this.numInt ? (sc?.minimum ?? null) : null
      this.numMax = this.numInt ? (sc?.maximum ?? null) : null
      this.numBuf = String.fromCharCode(b)
      if (!this.intFeasible()) return false
      this.numSub = b === 0x2d ? N.INT0 : b === 0x30 ? N.INTZ : N.INT
      this.phase = P.NUMBER
    } else if (b === 0x74 || b === 0x66 || b === 0x6e) {
      const word = b === 0x74 ? 'true' : b === 0x66 ? 'false' : 'null'
      if (t !== undefined && !((word === 'null' && t === 'null') || (word !== 'null' && t === 'boolean'))) return false
      this.litWord = word
      this.litPos = 1
      this.phase = P.LITERAL
    } else return false
    this.pending = null
    return true
  }

  /** A value just finished; land per the enclosing container and count array items. */
  private closeValue(): void {
    const c = this.top()
    if (c === undefined) {
      this.phase = P.DONE
      return
    }
    if (c.kind === '[') c.count++
    this.phase = P.AFTER
  }

  private closeContainer(b: number): boolean {
    const c = this.top()
    if (!c || c.kind !== (b === 0x7d ? '{' : '[')) return false
    if (c.kind === '{') {
      if (c.branches) {
        // a discriminated object may close only when some live branch has all its required keys
        // (the discriminator is required everywhere, so a committed branch is the only survivor)
        if (!c.branches.some((br) => (br.required ?? []).every((k) => c.seen.includes(JsonMachine.bytesOf(k))))) return false
      } else if (c.node?.required) {
        for (const k of c.node.required) if (!c.seen.includes(JsonMachine.bytesOf(k))) return false
      }
    }
    if (c.kind === '[' && c.node?.minItems !== undefined && c.count < c.node.minItems) return false
    this.stack.pop()
    this.closeValue()
    return true
  }

  /** Candidate property names for the key being typed (null = unconstrained). */
  private keyCands(c: Ctx): string[] | null {
    if (c.branches) {
      // union of the live branches' remaining keys (every branch has additionalProperties: false)
      const out = new Set<string>()
      for (const b of c.branches) for (const k of Object.keys(b.properties ?? {})) {
        const kb = JsonMachine.bytesOf(k)
        if (!c.seen.includes(kb)) out.add(kb)
      }
      return [...out]
    }
    if (!c.node || c.node.additionalProperties !== false) return null
    return Object.keys(c.node.properties ?? {}).map(JsonMachine.bytesOf).filter((k) => !c.seen.includes(k))
  }

  private startKey(c: Ctx): void {
    this.strKind = 'key'
    this.enumCands = this.keyCands(c)
    this.strBuf = ''
    this.strTracking = true // keys are always tracked (to select the property schema)
    this.phase = P.STRING
  }

  /** Structural whitespace is never REQUIRED by JSON, so capping a run cannot make the grammar
   *  unsatisfiable - but without a cap, a model denied prose can loop on whitespace forever (the
   *  grammar permits it unboundedly) and burn the whole token budget producing "[ ". 16 bytes
   *  allows generous pretty-printing indentation while forcing real progress. */
  private ws(): boolean {
    return ++this.wsRun <= 16
  }

  /** Integer bounds: can SOME digit-extension of the current number prefix (including "stop
   *  here") land inside [min, max]? The attainable values from digit string D are
   *  union over k >= 0 of sign * [D*10^k, (D+1)*10^k - 1]; leading-zero rules make 0 / -0
   *  terminal-only. Rejecting infeasible digits up front means the machine can never trap the
   *  model in an unfinishable number. */
  private intFeasible(): boolean {
    if (this.numMin === null && this.numMax === null) return true
    const lo = this.numMin ?? -Infinity
    const hi = this.numMax ?? Infinity
    const neg = this.numBuf[0] === '-'
    const ds = neg ? this.numBuf.slice(1) : this.numBuf
    if (ds === '') return lo <= 0 // bare '-': attainable values are exactly (-inf, 0]
    if (ds === '0') return lo <= 0 && 0 <= hi // 0 / -0 cannot grow (no leading zeros)
    const D = Number(ds)
    for (let pow = 1; ; pow *= 10) {
      const a = D * pow // smallest magnitude reachable at this depth
      const b = (D + 1) * pow - 1 // largest
      const va = neg ? -b : a
      const vb = neg ? -a : b
      if (va <= hi && vb >= lo) return true
      if (neg ? vb < lo : va > hi) return false // every deeper extension moves further away
      if (!Number.isSafeInteger((D + 1) * pow * 10)) return false
    }
  }

  /** May the current number END here (bounds permitting)? */
  private intInRange(): boolean {
    if (this.numMin === null && this.numMax === null) return true
    const v = Number(this.numBuf)
    return (this.numMin === null || v >= this.numMin) && (this.numMax === null || v <= this.numMax)
  }

  /** Accept a digit into the current number, bounds permitting. */
  private numAppend(b: number): boolean {
    if (this.numMin === null && this.numMax === null) return true
    this.numBuf += String.fromCharCode(b)
    return this.intFeasible()
  }

  /** Count one code point of the current string, maxLength permitting. */
  private strChar(): boolean {
    return !this.strLenOn || ++this.strCount <= this.strMax
  }

  private byte(b: number): boolean {
    if (!WS.has(b)) this.wsRun = 0 // any non-whitespace byte ends the run
    switch (this.phase) {
      case P.ROOT: {
        if (WS.has(b)) return this.ws()
        if (b === 0x7b || b === 0x5b) return this.openValue(b)
        // Schema-less roots stay object/array-only (an unambiguous reply for format:'json').
        // A root SCHEMA that names a scalar type (number/boolean/...) legalizes that scalar -
        // openValue enforces it - which the XML tool-value grammar relies on (a '<parameter=>'
        // value with a number schema is a bare JSON number).
        const rt = typeOf(this.root)
        if (rt !== undefined && rt !== 'object' && rt !== 'array') return this.openValue(b)
        if (b === 0x6e && isNullable(this.root)) return this.openValue(b) // a nullable XML tool value
        return false
      }
      case P.VALUE:
        if (WS.has(b)) return this.ws()
        return this.openValue(b)
      case P.ARR0: {
        if (WS.has(b)) return this.ws()
        if (b === 0x5d) return this.closeContainer(b) // empty array (minItems permitting)
        const c = this.top() as Ctx
        if (c.node?.maxItems === 0) return false // array must stay empty: only ']' is valid
        this.pending = c.node?.items ?? null
        return this.openValue(b)
      }
      case P.KEY_OR_CLOSE: {
        if (WS.has(b)) return this.ws()
        if (b === 0x7d) return this.closeContainer(b)
        if (b === 0x22) {
          const c = this.top() as Ctx
          if (this.keyCands(c)?.length === 0) return false // no keys left to open
          this.startKey(c)
          return true
        }
        return false
      }
      case P.KEY:
        if (WS.has(b)) return this.ws()
        if (b === 0x22) {
          this.startKey(this.top() as Ctx)
          return true
        }
        return false
      case P.COLON:
        if (WS.has(b)) return this.ws()
        if (b === 0x3a) {
          const c = this.top() as Ctx
          const key = c.seen[c.seen.length - 1]
          if (c.branches) {
            if (key === c.discKey) {
              // the discriminator: its value is an enum over the LIVE branches' tag values, and
              // the string-close handler prunes to the matching branch
              this.pending = { enum: c.branches.map((br) => (br.properties as Record<string, JsonSchema>)[c.discRaw as string].enum?.[0] as string) }
              c.discPending = true
            } else {
              // shared properties are validated identical across branches: any live one will do
              let prop: JsonSchema | null = null
              for (const br of c.branches) {
                const hit = Object.entries(br.properties ?? {}).find(([k]) => JsonMachine.bytesOf(k) === key)
                if (hit) {
                  prop = hit[1]
                  break
                }
              }
              this.pending = prop
            }
          } else {
            // byte-space key -> original property name (properties are validated escape-free)
            const prop = c.node?.properties ? Object.entries(c.node.properties).find(([k]) => JsonMachine.bytesOf(k) === key) : undefined
            this.pending = prop ? prop[1] : null
          }
          this.phase = P.VALUE
          return true
        }
        return false
      case P.AFTER: {
        if (WS.has(b)) return this.ws()
        const c = this.top()
        if (b === 0x2c && c) {
          if (c.kind === '{') {
            if (this.keyCands(c)?.length === 0) return false // every allowed key present: only '}' remains
            this.phase = P.KEY
          } else {
            if (c.node?.maxItems !== undefined && c.count >= c.node.maxItems) return false // array full: only ']' remains
            this.pending = c.node?.items ?? null
            this.phase = P.VALUE
          }
          return true
        }
        if ((b === 0x7d || b === 0x5d) && c) return this.closeContainer(b)
        return false
      }
      case P.STRING:
        if (this.utf8Left > 0) {
          if (b >= 0x80 && b <= 0xbf) {
            this.utf8Left--
            if (this.strTracking) this.strBuf += String.fromCharCode(b)
            return this.enumOk()
          }
          return false
        }
        if (b === 0x22) {
          if (this.strKind === 'key') {
            const c = this.top() as Ctx
            if (this.enumCands !== null && !this.enumCands.includes(this.strBuf)) return false // key must be a remaining allowed property
            if ((c.node?.properties || c.branches) && c.seen.includes(this.strBuf)) return false // no duplicate tracked keys
            c.seen.push(this.strBuf)
            if (c.branches) {
              // only branches that declare this key stay live
              c.branches = c.branches.filter((br) => Object.keys(br.properties ?? {}).some((k) => JsonMachine.bytesOf(k) === this.strBuf))
              if (c.branches.length === 0) return false // unreachable: the key came from the union
            }
            this.phase = P.COLON
          } else {
            if (this.strKind === 'enum' && !(this.enumCands as string[]).includes(this.strBuf)) return false // must be a complete literal
            if (this.strLenOn && this.strCount < this.strMin) return false // too short to close
            const c = this.top()
            if (c?.discPending) {
              // the discriminator value landed: commit to its branch
              c.branches = (c.branches as JsonSchema[]).filter((br) => JsonMachine.bytesOf((br.properties as Record<string, JsonSchema>)[c.discRaw as string].enum?.[0] as string) === this.strBuf)
              c.discPending = false
              if (c.branches.length === 0) return false // unreachable: the enum came from the live values
            }
            this.closeValue()
          }
          this.strTracking = false
          this.strLenOn = false
          return true
        }
        if (b === 0x5c) {
          if (this.strKind === 'enum' || (this.strKind === 'key' && this.enumCands !== null)) return false // constrained strings are escape-free
          if (!this.strChar()) return false // an escape is one code point, counted here
          this.phase = P.STR_ESC
          return true
        }
        if (b < 0x20) return false // raw control bytes must be escaped
        if (b < 0x80) {
          if (!this.strChar()) return false
          if (this.strTracking) this.strBuf += String.fromCharCode(b)
          return this.enumOk()
        }
        // UTF-8 lead byte: enforce well-formed sequences (no mojibake in constrained output)
        if (b >= 0xc2 && b <= 0xdf) this.utf8Left = 1
        else if (b >= 0xe0 && b <= 0xef) this.utf8Left = 2
        else if (b >= 0xf0 && b <= 0xf4) this.utf8Left = 3
        else return false // 0x80-0xC1 stray continuation / overlong, 0xF5+ invalid
        if (!this.strChar()) return false
        if (this.strTracking) this.strBuf += String.fromCharCode(b)
        return this.enumOk()
      case P.STR_ESC:
        if (b === 0x75) {
          this.uLeft = 4
          this.phase = P.STR_U
          return true
        }
        if ([0x22, 0x5c, 0x2f, 0x62, 0x66, 0x6e, 0x72, 0x74].includes(b)) {
          if (this.strTracking) this.strBuf += '\\' + String.fromCharCode(b) // keys with escapes never match a property (validated escape-free)
          this.phase = P.STRING
          return true
        }
        return false
      case P.STR_U:
        if (!isHex(b)) return false
        if (this.strTracking) this.strBuf += String.fromCharCode(b)
        if (--this.uLeft === 0) this.phase = P.STRING
        return true
      case P.NUMBER:
        switch (this.numSub) {
          case N.INT0:
            if (!isDigit(b)) return false
            this.numSub = b === 0x30 ? N.INTZ : N.INT
            return this.numAppend(b)
          case N.INTZ:
          case N.INT:
            if (isDigit(b)) {
              if (this.numSub === N.INTZ) return false // no leading zeros
              return this.numAppend(b)
            }
            break
          case N.FRAC0:
            if (!isDigit(b)) return false
            this.numSub = N.FRAC
            return true
          case N.FRAC:
            if (isDigit(b)) return true
            break
          case N.EXPS:
            if (b === 0x2b || b === 0x2d) {
              this.numSub = N.EXP0
              return true
            }
            if (!isDigit(b)) return false
            this.numSub = N.EXP
            return true
          case N.EXP0:
            if (!isDigit(b)) return false
            this.numSub = N.EXP
            return true
          case N.EXP:
            if (isDigit(b)) return true
            break
        }
        // shared transitions out of digit runs (banned for type 'integer')
        if (b === 0x2e && !this.numInt && (this.numSub === N.INTZ || this.numSub === N.INT)) {
          this.numSub = N.FRAC0
          return true
        }
        if ((b === 0x65 || b === 0x45) && !this.numInt && numberDone(this.numSub) && this.numSub !== N.EXP) {
          this.numSub = N.EXPS
          return true
        }
        if (numberDone(this.numSub)) {
          if (!this.intInRange()) return false // integer bounds gate the exit
          this.closeValue() // the number ended; re-dispatch this byte in AFTER
          return this.byte(b)
        }
        return false
      case P.LITERAL:
        if (b !== this.litWord.charCodeAt(this.litPos)) return false
        if (++this.litPos === this.litWord.length) this.closeValue()
        return true
      case P.DONE:
        return WS.has(b) // only trailing whitespace after the root closes
    }
  }

  /** In an enum/key-constrained string, the accumulated bytes must remain a prefix of some candidate. */
  private enumOk(): boolean {
    if (!this.strTracking || this.enumCands === null) return true
    const buf = this.strBuf
    for (const c of this.enumCands) if (c.startsWith(buf)) return true
    return false
  }
}

// ── token bytes ──────────────────────────────────────────────────────────────
// Byte-level BPE vocabularies store each token as a string of BYTE ALIASES (the GPT-2
// bytes_to_unicode mapping). A token's raw bytes are therefore context-free: invert the alias.
function aliasToByte(): Map<number, number> {
  const bs: number[] = []
  for (let i = 33; i <= 126; i++) bs.push(i)
  for (let i = 161; i <= 172; i++) bs.push(i)
  for (let i = 174; i <= 255; i++) bs.push(i)
  const cs = [...bs]
  let n = 0
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b)
      cs.push(256 + n)
      n++
    }
  }
  return new Map(bs.map((b, i) => [cs[i], b]))
}

export interface TokenBytesSource {
  idToToken(id: number): string | undefined
  addedTokenIds(): Set<number>
}

/** Precomputed id -> raw bytes lookup (lazy per id; added/special tokens map to null). */
export class TokenByteTable {
  private readonly cache = new Map<number, Uint8Array | null>()
  private readonly inv = aliasToByte()
  private readonly added: Set<number>
  constructor(private readonly tk: TokenBytesSource) {
    this.added = tk.addedTokenIds()
  }
  bytes(id: number): Uint8Array | null {
    const hit = this.cache.get(id)
    if (hit !== undefined) return hit
    let out: Uint8Array | null = null
    if (!this.added.has(id)) {
      const s = this.tk.idToToken(id)
      if (s !== undefined) {
        const b = new Uint8Array(s.length)
        let ok = true
        for (let i = 0; i < s.length; i++) {
          const v = this.inv.get(s.charCodeAt(i))
          if (v === undefined) {
            ok = false
            break
          }
          b[i] = v
        }
        out = ok ? b : null
      }
    }
    this.cache.set(id, out)
    return out
  }
}

/** The per-step candidate filter for format:'json': permit candidates whose bytes keep the text
 *  a valid, schema-conforming JSON prefix; once the root value is complete, permit ONLY eos so
 *  generation ends naturally. Call advance() with each chosen token to move the real machine. */
export function makeJsonFilter(table: TokenByteTable, eosTokenId: number, schema: JsonSchema | null = null): {
  filter: (ids: Uint32Array | number[]) => number[]
  advance: (id: number) => void
  readonly machine: JsonMachine
} {
  const machine = new JsonMachine(schema)
  return {
    machine,
    filter: (ids: Uint32Array | number[]): number[] => {
      const out: number[] = []
      for (const id of ids) {
        if (machine.complete) {
          if (id === eosTokenId) out.push(Number(id))
          continue
        }
        const bytes = table.bytes(Number(id))
        if (!bytes || bytes.length === 0) continue // special/added tokens are never JSON content
        if (machine.clone().feed(bytes)) out.push(Number(id))
      }
      return out
    },
    advance: (id: number): void => {
      if (machine.complete) return // the eos that ends the turn advances nothing
      const bytes = table.bytes(id)
      if (bytes) machine.feed(bytes)
    },
  }
}
