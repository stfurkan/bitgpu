// Tool calling for bitgpu/chat, implementing the model's OWN protocol (the Qwen3-family chat
// template): a `tools` list rendered into the system block by the template itself, and
// <tool_call>{"name": ..., "arguments": ...}</tool_call> blocks in the assistant reply. This
// module is deliberately an ENGINE feature, not an agent framework: it renders, extracts,
// validates, and (via the candidate filter) ENFORCES tool calls - executing them, looping, and
// retrying stay with the app.
//
// Enforcement rides the same byte-level machinery as format:'json': the <tool_call> / </tool_call>
// markers are single added tokens in the vocabulary (checked at prepare time), so the filter
// tracks them by token id, and between them the body is forced byte-by-byte to the canonical
// trained shape `{"name": "<a declared tool>", "arguments": <that tool's parameters schema>}`.
// A bitgpu tool call therefore cannot be malformed: the name is always one of the declared tools
// and the arguments always conform to that tool's schema.
import { isNullable, JsonMachine, resolveJsonSchema, validateJsonSchema, type JsonSchema, type TokenByteTable } from './json'

/** A tool declaration, in the shape Qwen-family models were trained on (and the shape the
 *  OpenAI/HF ecosystems use); the template serializes it verbatim into the system block. */
export interface ChatTool {
  type: 'function'
  function: {
    name: string
    description?: string
    /** JSON Schema for the arguments object - the same enforceable SUBSET as
     *  format: { json: { schema } }, and the root must be an object. When omitted, the
     *  arguments are only forced to be a valid JSON object. */
    parameters?: JsonSchema
  }
}

/** One parsed tool call from the reply. With tools enabled the arguments are grammar-enforced,
 *  so `JSON.parse` can never have failed; `raw` keeps the exact block text for forensics (and is
 *  the only place to look if a block was cut short by maxTokens - then `name` is ''). */
export interface ToolCall {
  name: string
  arguments: Record<string, unknown>
  /** The exact text between <tool_call> and </tool_call>. */
  raw: string
}

/** Which tool the model must (or may) call. 'auto' (the default when tools are present) lets the
 *  model decide; { name } FORCES a call to that tool as the entire reply - the forced path is
 *  fully enforced end to end and is the reliable way to use small models. 'required': the reply
 *  opens with a call to one of the tools (the model picks which), after which the 'auto' rules
 *  apply (more calls, text, or the end). 'none' ignores the tools for this turn. */
export type ToolChoice = 'auto' | 'none' | 'required' | { name: string }

const BAD_NAME = /["\\\u0000-\u001f]/

// A tool as the enforcer sees it: its parameters resolved (resolveJsonSchema). The same object
// when the parameters use nothing that resolving changes.
const resolvedTools = new WeakMap<ChatTool, ChatTool>()
function resolveTool(t: ChatTool, path = `tool '${t?.function?.name}' parameters`): ChatTool {
  const hit = resolvedTools.get(t)
  if (hit) return hit
  const p = t.function?.parameters
  const r = p === undefined ? p : resolveJsonSchema(p, path)
  const out = r === p ? t : { ...t, function: { ...t.function, parameters: r } }
  resolvedTools.set(t, out)
  return out
}

/** Validate a tools list + choice; throws on anything the enforcer cannot guarantee. */
export function validateTools(tools: readonly ChatTool[], choice: ToolChoice): void {
  if (tools.length === 0) throw new Error('bitgpu/chat: tools is empty')
  const seen = new Set<string>()
  for (let i = 0; i < tools.length; i++) {
    const t = tools[i]
    if (t?.type !== 'function' || typeof t.function?.name !== 'string' || t.function.name.length === 0)
      throw new Error(`bitgpu/chat: tools[${i}] must be { type: 'function', function: { name, ... } }`)
    const name = t.function.name
    if (BAD_NAME.test(name)) throw new Error(`bitgpu/chat: tool name ${JSON.stringify(name)} contains characters that require JSON escaping (unsupported)`)
    if (seen.has(name)) throw new Error(`bitgpu/chat: duplicate tool name '${name}'`)
    seen.add(name)
    const p = resolveTool(t, `tools[${i}].function.parameters`).function.parameters
    if (p !== undefined) {
      if (p.type !== undefined && p.type !== 'object')
        throw new Error(`bitgpu/chat: tools[${i}].function.parameters must describe an object (got type '${p.type}')`)
      validateJsonSchema(p.type === undefined ? { ...p, type: 'object' } : p, `tools[${i}].function.parameters`, true)
    }
  }
  if (typeof choice === 'object' && !seen.has(choice.name))
    throw new Error(`bitgpu/chat: toolChoice names unknown tool '${choice.name}'`)
  if (typeof choice === 'string' && !['auto', 'none', 'required'].includes(choice))
    throw new Error(`bitgpu/chat: unknown toolChoice '${choice}' ('auto', 'none', 'required' or { name })`)
}

/** The arguments schema the enforcer uses for a tool (parameters, defaulted to "any object"). */
export function argsSchemaOf(t: ChatTool): JsonSchema {
  const p = resolveTool(t).function.parameters
  if (p === undefined) return { type: 'object' }
  return p.type === undefined ? { ...p, type: 'object' } : p
}

// ── the call-body grammar ────────────────────────────────────────────────────
// Byte machine for the text between <tool_call> and </tool_call>, strict to the canonical
// trained shape (the filter FORCES generation onto it, so strictness costs nothing):
//   ws* { "name": " <name> ", "arguments": <args per schema> } ws*
// with the literal spacing the template's own example uses. Name bytes are prefix-constrained
// against the declared tool names (like string enums); the closing quote commits the name and
// selects that tool's arguments schema.

const utf8 = new TextEncoder()
const LIT1 = utf8.encode('{"name": "')
const LIT2 = utf8.encode('", "arguments": ')
const WS = new Set([0x20, 0x09, 0x0a, 0x0d])
const WS_CAP = 4 // canonical is a single '\n' on each side; a few extra never hurt

const enum B {
  PRE, // optional ws, then LIT1
  LIT1,
  NAME,
  LIT2,
  ARGS,
  POST, // after args complete: '}' then optional ws; complete once '}' lands
}

export class ToolBodyMachine {
  private phase: B = B.PRE
  private lit = 0 // position inside LIT1/LIT2
  private nameBuf = ''
  private args: JsonMachine | null = null
  private wsRun = 0
  /** true once the closing '}' has landed (only trailing ws may follow). */
  complete = false
  /** the committed tool name (set when its closing quote lands). */
  name = ''

  /** byte-space tool names, and each name's arguments schema */
  constructor(private readonly cands: readonly string[], private readonly schemas: ReadonlyMap<string, JsonSchema>) {}

  clone(): ToolBodyMachine {
    const m = new ToolBodyMachine(this.cands, this.schemas)
    m.phase = this.phase
    m.lit = this.lit
    m.nameBuf = this.nameBuf
    m.args = this.args ? this.args.clone() : null
    m.wsRun = this.wsRun
    m.complete = this.complete
    m.name = this.name
    return m
  }

  static bytesOf(s: string): string {
    return String.fromCharCode(...utf8.encode(s))
  }

  feed(bytes: Uint8Array): boolean {
    for (let i = 0; i < bytes.length; i++) if (!this.byte(bytes[i])) return false
    return true
  }

  private byte(b: number): boolean {
    switch (this.phase) {
      case B.PRE:
        if (WS.has(b)) return ++this.wsRun <= WS_CAP
        if (b !== LIT1[0]) return false
        this.phase = B.LIT1
        this.lit = 1
        return true
      case B.LIT1:
        if (b !== LIT1[this.lit]) return false
        if (++this.lit === LIT1.length) {
          this.phase = B.NAME
          this.nameBuf = ''
        }
        return true
      case B.NAME:
        if (b === 0x22) {
          // closing quote: the name must be EXACTLY one of the declared tools
          if (!this.cands.includes(this.nameBuf)) return false
          this.name = this.nameBuf
          this.phase = B.LIT2
          this.lit = 1 // LIT2[0] IS this quote
          return true
        }
        this.nameBuf += String.fromCharCode(b)
        for (const c of this.cands) if (c.startsWith(this.nameBuf)) return true
        return false
      case B.LIT2:
        if (b !== LIT2[this.lit]) return false
        if (++this.lit === LIT2.length) {
          this.phase = B.ARGS
          this.args = new JsonMachine(this.schemas.get(this.name) ?? { type: 'object' })
        }
        return true
      case B.ARGS: {
        const a = this.args as JsonMachine
        if (a.complete) {
          // the arguments value closed; only ws then the wrapper's '}' may follow
          if (WS.has(b)) return ++this.wsRun <= WS_CAP
          if (b !== 0x7d) return false
          this.wsRun = 0
          this.phase = B.POST
          this.complete = true
          return true
        }
        return a.feed(Uint8Array.of(b))
      }
      case B.POST:
        return WS.has(b) && ++this.wsRun <= WS_CAP
    }
  }
}

// ── the XML call-body grammar (Qwen3.5 family) ───────────────────────────────
// Body between <tool_call> and </tool_call> for templates that use the XML tool protocol:
//   ws* <function=NAME> ( <parameter=KEY> RAWVALUE </parameter> )* </function> ws*
// The scaffolding tags, the function NAME (prefix-constrained to the declared tools) and each KEY
// (constrained to that tool's declared properties, no duplicates) are FORCED byte-by-byte, so the
// model is held on the rails of a real call. VALUES are constrained by the parameter's schema
// (0.18): non-string params run a JsonMachine over the value text (numbers, booleans, integer
// bounds, arrays/objects - exactly what parseToolCallXml will JSON.parse), string enums are
// prefix-forced over the literals, and plain strings stay free raw text, except that '</parameter'
// in them must be the closer (0.31.0: a closer missing its '>' let the rest of a call run into
// the value). parseToolCallXml still
// validates at parse time, so a surfaced call is never malformed even without enforcement. Same
// feed/clone/complete/name surface as ToolBodyMachine, so the filter treats both formats alike.

const X_FUNC = utf8.encode('<function=')
const X_PARAM = utf8.encode('<parameter=')
const X_FCLOSE = utf8.encode('</function>')
const X_PCLOSE = utf8.encode('</parameter>')
const X_NLPCLOSE = utf8.encode('\n</parameter>') // a raw value's canonical ending: the scaffold newline, then the closer
const NULL_TEXT = utf8.encode('null')
/** Whether an XML parameter's value is JSON text (else raw text): a type other than string, a
 *  union, or - type omitted - the keywords of an object or array (`properties`, `items`, ...),
 *  whose values only JSON can carry. The machine (value grammar) and parseToolCallXml (coercion)
 *  both decide by this. */
const XML_CONTAINER_KEYS = ['properties', 'required', 'additionalProperties', 'items', 'minItems', 'maxItems'] as const
const xmlJsonValued = (sch: JsonSchema | undefined): boolean =>
  !!sch && (sch.oneOf !== undefined || (sch.type !== undefined ? sch.type !== 'string' : XML_CONTAINER_KEYS.some((k) => sch[k] !== undefined)))
/** Length of the longest suffix of `buf` that is a prefix of `lit`. */
const suffixPrefix = (buf: readonly number[], lit: Uint8Array): number => {
  for (let k = Math.min(buf.length, lit.length); k > 0; k--) {
    let ok = true
    for (let i = 0; i < k && ok; i++) ok = buf[buf.length - k + i] === lit[i]
    if (ok) return k
  }
  return 0
}
const litPrefix = (buf: readonly number[], lit: Uint8Array): boolean => {
  if (buf.length > lit.length) return false
  for (let i = 0; i < buf.length; i++) if (buf[i] !== lit[i]) return false
  return true
}
const litEq = (buf: readonly number[], lit: Uint8Array): boolean => buf.length === lit.length && litPrefix(buf, lit)
/** Whether `buf` ends with the first `n` bytes of `lit`. */
const endsWithLit = (buf: readonly number[], lit: Uint8Array, n: number): boolean => {
  if (buf.length < n) return false
  for (let i = 0; i < n; i++) if (buf[buf.length - n + i] !== lit[i]) return false
  return true
}
// '</parameter' with the closer's '>' still to come: in a raw value nothing else may follow it
const X_PCLOSE_OPEN = X_PCLOSE.length - 1

/** The subset of ToolBodyMachine the candidate filter relies on (both format machines implement it). */
export interface ToolBody {
  readonly complete: boolean
  readonly name: string
  feed(bytes: Uint8Array): boolean
  clone(): ToolBody
  /** When the machine sits at a DETERMINISTIC single-byte scaffold position (the '>' that commits a
   *  name/key, the canonical scaffold '\n'), the byte that must come next - the filter then permits
   *  ONLY the exact single-byte token, pinning the token boundaries to the model's canonical
   *  tokenization (merged tokens like '>\n' produce identical text but off-distribution token ids,
   *  which a 1-bit model cannot recover from). -1 = free position. */
  forcedNext?(): number
}

const enum X { PRE, FUNC, NAME, ELEM, KEY, VAL, VCLOSE, POST }
type ValMode = 'raw' | 'enum' | 'json'

/** Per-tool spec the XML machine constrains against (all string keys/literals in BYTE space). */
export interface XmlToolProps {
  keys: readonly string[]
  required: readonly string[]
  /** byte-space property key -> that parameter's schema (used to pick the value grammar). */
  schemas?: ReadonlyMap<string, JsonSchema>
}

export class ToolBodyMachineXml implements ToolBody {
  private phase: X = X.PRE
  private lit = 0
  private nameBuf = ''
  private wsRun = 0
  private elem: number[] = []
  private keyBuf = ''
  private keyCands: string[] = []
  private declared = false // the committed tool declares at least one property
  private valWs = 0 // whitespace accepted after a completed json-mode value (canonical: one)
  private reqLeft: string[] = []
  private valTail: number[] = []
  private valStarted = false
  private valMode: ValMode = 'raw'
  private valBuf = '' //           enum mode: the literal so far (byte space)
  private valEnum: string[] = [] //  enum mode: byte-space literals
  private valJson: JsonMachine | null = null // json mode
  // raw mode with minLength / maxLength: code points fed so far (the closer included while it
  // is being written), how many of the last bytes may be the closer, and the bounds
  private valChars = 0
  private valClosing = 0
  private valMin = 0
  private valMax = Infinity
  // raw mode, nullable parameter: the value text `null` is read as null (whatever the length
  // bounds), so while the value is a prefix of `null` the bounds wait
  private valNull = false
  private nullHead = true // the value's first (up to) four bytes are those of `null`
  private valBytes = 0
  private closeLit = 0 //          VCLOSE: position inside </parameter>
  complete = false
  name = ''

  /** byte-space tool names, and per name its property keys / required subset / param schemas */
  constructor(private readonly cands: readonly string[], private readonly props: ReadonlyMap<string, XmlToolProps>) {}

  clone(): ToolBodyMachineXml {
    const m = new ToolBodyMachineXml(this.cands, this.props)
    m.phase = this.phase; m.lit = this.lit; m.nameBuf = this.nameBuf; m.wsRun = this.wsRun
    m.elem = [...this.elem]; m.keyBuf = this.keyBuf; m.keyCands = [...this.keyCands]; m.reqLeft = [...this.reqLeft]; m.valTail = [...this.valTail]; m.declared = this.declared; m.valWs = this.valWs
    m.valStarted = this.valStarted; m.complete = this.complete; m.name = this.name
    m.valMode = this.valMode; m.valBuf = this.valBuf; m.valEnum = [...this.valEnum]; m.valJson = this.valJson ? this.valJson.clone() : null; m.closeLit = this.closeLit
    m.valChars = this.valChars; m.valClosing = this.valClosing; m.valMin = this.valMin; m.valMax = this.valMax
    m.valNull = this.valNull; m.nullHead = this.nullHead; m.valBytes = this.valBytes
    return m
  }

  feed(bytes: Uint8Array): boolean {
    for (let i = 0; i < bytes.length; i++) if (!this.byte(bytes[i])) return false
    return true
  }

  forcedNext(): number {
    switch (this.phase) {
      case X.NAME: // the '>' that commits a COMPLETE, unambiguous name
        return this.cands.includes(this.nameBuf) && !this.cands.some((c) => c !== this.nameBuf && c.startsWith(this.nameBuf)) ? 0x3e : -1
      case X.KEY: // the '>' that commits a COMPLETE, unambiguous key
        return this.keyCands.length > 0 && this.keyCands.includes(this.keyBuf) && !this.keyCands.some((c) => c !== this.keyBuf && c.startsWith(this.keyBuf)) ? 0x3e : -1
      case X.ELEM: // the canonical scaffold '\n' after '>' / '</parameter>'
        return this.elem.length === 0 && this.wsRun === 0 ? 0x0a : -1
      case X.VAL: // the canonical scaffold '\n' after '<parameter=KEY>'
        if (this.wsRun === 0) return 0x0a
        // enum value fully matched and no other literal extends it: the post-literal '\n' is
        // deterministic scaffold (the closer follows), so pin it like the others
        if (this.valMode === 'enum' && this.valEnum.includes(this.valBuf) && !this.valEnum.some((c) => c !== this.valBuf && c.startsWith(this.valBuf))) return 0x0a
        // a raw string at its maxLength: only the scaffold newline before the closer can follow
        // (unless a nullable value is still on its way to `null`)
        if (this.valMode === 'raw' && this.valClosing === 0 && this.valChars >= this.valMax && !(this.valNull && this.nullHead && this.valChars < 4)) return 0x0a
        return -1
      default:
        return -1
    }
  }

  private byte(b: number): boolean {
    switch (this.phase) {
      case X.PRE:
        if (WS.has(b)) return ++this.wsRun <= WS_CAP
        if (b !== X_FUNC[0]) return false
        this.phase = X.FUNC; this.lit = 1; return true
      case X.FUNC:
        if (b !== X_FUNC[this.lit]) return false
        if (++this.lit === X_FUNC.length) { this.phase = X.NAME; this.nameBuf = '' }
        return true
      case X.NAME:
        if (b === 0x3e) { // '>' commits the name and selects its property set
          if (!this.cands.includes(this.nameBuf)) return false
          this.name = this.nameBuf
          const spec = this.props.get(this.nameBuf)
          this.keyCands = [...(spec?.keys ?? [])]
          this.declared = this.keyCands.length > 0
          this.reqLeft = [...(spec?.required ?? [])]
          this.phase = X.ELEM; this.elem = []; this.wsRun = 0
          return true
        }
        this.nameBuf += String.fromCharCode(b)
        for (const c of this.cands) if (c.startsWith(this.nameBuf)) return true
        return false
      case X.ELEM: { // the template's single '\n', then either another '<parameter=' or '</function>'.
        // The scaffolding is FORCED to the canonical single newline: near-tied scaffolding logits
        // (e.g. '\n' vs a 4-space indent token) otherwise let f32-vs-bf16 rounding flip a 1-bit
        // model onto legal-but-off-distribution whitespace, after which the value degenerates.
        if (this.elem.length === 0 && this.wsRun === 0) {
          if (b !== 0x0a) return false
          this.wsRun = 1
          return true
        }
        this.elem.push(b)
        // A tool WITH declared properties may only open as many <parameter= elements as it has
        // unused keys: an exhausted candidate list must not degrade into "any key accepted"
        // (duplicates silently overwrite on parse; undeclared keys make the call a dud). A tool
        // with NO declared properties keeps the permissive behavior on purpose.
        const canParam = this.keyCands.length > 0 || !this.declared
        if (litEq(this.elem, X_PARAM)) {
          if (!canParam) return false
          this.phase = X.KEY; this.keyBuf = ''; return true
        }
        if (litEq(this.elem, X_FCLOSE)) { // may close only once every required parameter has been given
          if (this.reqLeft.length) return false
          this.phase = X.POST; this.complete = true; this.wsRun = 0; return true
        }
        const pP = litPrefix(this.elem, X_PARAM) && canParam
        const pF = litPrefix(this.elem, X_FCLOSE)
        if (pF && !pP && this.reqLeft.length) return false // committing to </function> with required params left
        return pP || pF
      }
      case X.KEY:
        if (b === 0x3e) { // '>' commits the key (must be a declared, not-yet-seen property)
          if (this.keyCands.length && !this.keyCands.includes(this.keyBuf)) return false
          this.keyCands = this.keyCands.filter((k) => k !== this.keyBuf)
          this.reqLeft = this.reqLeft.filter((k) => k !== this.keyBuf)
          this.phase = X.VAL; this.valTail = []; this.wsRun = 0; this.valStarted = false // canonical leading '\n' still owed
          // the parameter's schema picks the value grammar, mirroring parseToolCallXml's coercion:
          // non-string type -> the value text is JSON (JsonMachine over the param schema);
          // string enum -> the raw literal set; anything else -> free raw text
          // (a nullable parameter: json mode reads the literal null itself; enum and raw mode
          // take the text `null` as null, see parseToolCallXml)
          const sch = this.props.get(this.name)?.schemas?.get(this.keyBuf)
          if (xmlJsonValued(sch)) {
            this.valMode = 'json'; this.valJson = new JsonMachine(sch)
          } else if (sch?.enum?.length) {
            this.valMode = 'enum'; this.valBuf = ''; this.valEnum = (sch.enum as string[]).map(ToolBodyMachine.bytesOf)
            if (isNullable(sch)) this.valEnum.push('null')
          } else {
            // free raw text, held to the schema's minLength / maxLength (code points of the
            // value as parseToolCallXml returns it: without the scaffold newlines)
            this.valMode = 'raw'
            this.valChars = 0; this.valClosing = 0
            this.valMin = sch?.minLength ?? 0
            this.valMax = sch?.maxLength ?? Infinity
            this.valNull = isNullable(sch); this.nullHead = true; this.valBytes = 0
          }
          return true
        }
        this.keyBuf += String.fromCharCode(b)
        if (!this.keyCands.length) return true // tool declares no properties: any key name
        for (const c of this.keyCands) if (c.startsWith(this.keyBuf)) return true
        return false
      case X.VAL: { // the canonical leading '\n' (forced, same reason as ELEM), then the value
        if (this.wsRun === 0) {
          if (b !== 0x0a) return false
          this.wsRun = 1
          return true // the scaffolding newline is not part of the value (parse strips it anyway)
        }
        // The value must not BEGIN with another newline: '\n' vs '\n\n' are byte-prefix-equal, so
        // the near-tie logit flip would otherwise land on '\n\n' - legal text, but off-canonical
        // token-wise, and the model degenerates from there. Values may contain newlines later.
        if (!this.valStarted) {
          // (a string held to maxLength 0 is empty: its only form is the closer on its own line,
          // '\n</parameter>', as the template writes an empty value)
          if (b === 0x0a && !(this.valMode === 'raw' && this.valMax === 0)) return false
          this.valStarted = true
        }
        if (this.valMode === 'json') {
          // JSON value per the param schema. Once the machine says the root is complete, its DONE
          // state keeps accepting trailing whitespace (the canonical '\n' before the closer lands
          // there); the first byte it REJECTS after completion must start '</parameter>'.
          const j = this.valJson as JsonMachine
          if (j.feed(Uint8Array.of(b))) {
            // A JSON string may not spell '</parameter>' (parseToolCallXml ends the value at the
            // first one, so such a call could never parse); '\u003c' spells the '<' instead.
            this.valTail.push(b)
            if (this.valTail.length > X_PCLOSE.length) this.valTail.shift()
            if (b === 0x3e && endsWithLit(this.valTail, X_PCLOSE, X_PCLOSE.length)) return false
            // Once the root is complete, the machine's DONE state accepts whitespace forever;
            // canonically exactly ONE '\n' precedes '</parameter>'. Cap it so a whitespace-happy
            // model cannot burn the whole token budget inside the value. (Mid-value completeness,
            // e.g. a number that could gain digits, resets the cap on any non-ws byte.)
            if (j.complete && (b === 0x0a || b === 0x20 || b === 0x09 || b === 0x0d)) {
              if (++this.valWs > 1) return false
            } else this.valWs = 0
            return true
          }
          if (!j.complete || b !== X_PCLOSE[0]) return false
          this.phase = X.VCLOSE; this.closeLit = 1
          return true
        }
        if (this.valMode === 'enum') {
          // raw literal from the enum set: every byte must keep the buffer a prefix of a literal;
          // once a full literal is matched, the canonical '\n' hands over to the closer. (If one
          // literal is a prefix of another, extension wins - a byte machine cannot fork - so avoid
          // enum sets where a literal + '\n' is a prefix of a sibling literal.)
          const next = this.valBuf + String.fromCharCode(b)
          if (this.valEnum.some((c) => c.startsWith(next))) { this.valBuf = next; return true }
          if (b === 0x0a && this.valEnum.includes(this.valBuf)) { this.phase = X.VCLOSE; this.closeLit = 0; return true }
          return false
        }
        // '</parameter' is the closer on its way: only its '>' may follow. Anything else would put
        // an unclosed '</parameter' into the value, after which the rest of the call (the next
        // parameters, a file's contents) would run into this value up to the next real closer
        // (0.31.0; parseToolCallXml refuses such a value too). '</parameters>' and the like
        // therefore cannot appear in a raw value, as '</parameter>' never could.
        if (b !== 0x3e && endsWithLit(this.valTail, X_PCLOSE, X_PCLOSE_OPEN)) return false
        this.valTail.push(b)
        if (this.valTail.length > X_NLPCLOSE.length) this.valTail.shift()
        if ((b & 0xc0) !== 0x80) this.valChars++ // a code point starts at every byte that is not a UTF-8 continuation
        if (this.valNull) {
          if (this.valBytes < 4 && b !== NULL_TEXT[this.valBytes]) this.nullHead = false
          this.valBytes++
        }
        // The trailing bytes that may turn out to be the closer do not count as value yet; what
        // is certainly value may not pass maxLength (the value only grows from here).
        const viaNl = suffixPrefix(this.valTail, X_NLPCLOSE)
        const direct = suffixPrefix(this.valTail, X_PCLOSE)
        this.valClosing = Math.max(viaNl, direct)
        const len = this.valChars - this.valClosing
        const asNull = this.valNull && this.nullHead && len <= 4 // the value so far is a prefix of `null`
        if (len > this.valMax && !asNull) return false
        // (a value still too short to close may not write '</parameter' either: only the closing
        // '>' could follow it, and that would be refused)
        if (direct === X_PCLOSE_OPEN && len < this.valMin && !(asNull && len === 4)) return false
        if (viaNl === X_NLPCLOSE.length || direct === X_PCLOSE.length) {
          if (len < this.valMin && !(asNull && len === 4)) return false // too short to close (`null` excepted)
          this.phase = X.ELEM; this.elem = []; this.wsRun = 0
        }
        return true
      }
      case X.VCLOSE: // the '</parameter>' literal after a grammar-terminated (json/enum) value
        if (b !== X_PCLOSE[this.closeLit]) return false
        if (++this.closeLit === X_PCLOSE.length) { this.phase = X.ELEM; this.elem = []; this.wsRun = 0 }
        return true
      case X.POST:
        return WS.has(b) && ++this.wsRun <= WS_CAP
    }
  }
}

// ── the candidate filter ─────────────────────────────────────────────────────

export interface ToolMarkerIds {
  open: number // <tool_call>
  close: number // </tool_call>
  eos: number
  thinkOpen?: number // <think> - tool markers inside a think block are the model musing, not a call
  thinkClose?: number
}

export interface PreparedTools {
  tools: readonly ChatTool[]
  ids: ToolMarkerIds
  /** null = 'auto'; a name = forced single call */
  forced: string | null
  /** the tool-call wire format the model's template uses: 'json' (Qwen3) or 'xml' (Qwen3.5) */
  format: 'json' | 'xml'
  /** toolChoice 'required': the reply opens with a call to any of the tools, then 'auto' */
  required?: boolean
  /** no further <tool_call> may open after this many calls (unset: no limit) */
  maxCalls?: number
  /** with maxCalls (1 or more): once that many calls have closed, only eos may follow */
  stopAtMax?: boolean
}

/** Per-step candidate filter for tool turns. Auto mode: free text (everything permitted) until
 *  the model opens <tool_call>, then the body grammar takes over until </tool_call>, then free
 *  text again (another call, prose, or eos). Forced mode: the FIRST token must be <tool_call>,
 *  the body is constrained to the named tool, and after </tool_call> only eos is permitted.
 *  Required mode: the first token must be <tool_call> (any tool), then auto. With `maxCalls`,
 *  <tool_call> is removed from the candidates once that many calls have opened, and with
 *  `stopAtMax` too only eos is permitted once the last of them has closed.
 *  Call advance() with each emitted token to move the real machine. */
export function makeToolFilter(table: TokenByteTable, prep: PreparedTools, startInThink = false): {
  filter: (ids: Uint32Array | number[]) => number[]
  advance: (id: number) => void
} {
  const { ids, forced } = prep
  const tools = prep.tools.map((t) => resolveTool(t))
  const active = forced ? tools.filter((t) => t.function.name === forced) : tools
  const names = active.map((t) => t.function.name)
  const cands = names.map(ToolBodyMachine.bytesOf)
  const schemas = new Map(tools.map((t) => [ToolBodyMachine.bytesOf(t.function.name), argsSchemaOf(t)]))
  // XML format: each tool's byte-space property keys (for the KEY constraint) + required subset
  const props = new Map(
    tools.map((t) => {
      const p = t.function.parameters
      const schemas = new Map(Object.entries(p?.properties ?? {}).map(([k, v]) => [ToolBodyMachine.bytesOf(k), v as JsonSchema] as const))
      return [ToolBodyMachine.bytesOf(t.function.name), { keys: [...schemas.keys()], required: (p?.required ?? []).map(ToolBodyMachine.bytesOf), schemas }] as const
    }),
  )
  if (prep.format === 'xml')
    for (const t of tools) {
      // '>' ends a name or key in the XML protocol: such a tool or parameter could never be written
      if (t.function.name.includes('>')) throw new Error(`bitgpu/chat: tool name ${JSON.stringify(t.function.name)} contains '>', which the XML tool protocol cannot represent (it ends the name)`)
      for (const [k, s] of Object.entries(t.function.parameters?.properties ?? {})) {
        if (k.includes('>')) throw new Error(`bitgpu/chat: parameter name ${JSON.stringify(k)} of tool '${t.function.name}' contains '>', which the XML tool protocol cannot represent (it ends the key)`)
        const sch = s as JsonSchema
        if (sch.enum?.some((v) => v === ''))
          throw new Error(`bitgpu/chat: enum on parameter '${t.function.name}.${k}' contains an empty string, which the XML tool protocol cannot represent (the value scaffold newline would be ambiguous)`)
        if (isNullable(sch) && sch.enum?.includes('null'))
          throw new Error(`bitgpu/chat: the nullable enum on parameter '${t.function.name}.${k}' lists the string 'null', which the XML tool protocol cannot tell from null`)
      }
    }
  const newBody = (): ToolBody => (prep.format === 'xml' ? new ToolBodyMachineXml(cands, props) : new ToolBodyMachine(cands, schemas))
  // The token-level grammar gates the close-marker TOKEN, but ToolCallSplitter closes blocks on
  // the decoded TEXT - so a value spelling out '</tool_call>' byte-by-byte would truncate the
  // block early and leak its remainder into the visible reply. Reject any token that would make
  // the body text contain the marker (values always have alternative spellings, no dead ends).
  const CLOSE_TEXT = ToolBodyMachine.bytesOf('</tool_call>')
  let bodyTail = ''
  // The same between calls: ToolCallSplitter opens a block on the TEXT '<tool_call>', which
  // ordinary tokens can spell too ('<', 'tool', '_call', '>' in the Qwen vocabularies). Such a
  // block would bypass the body grammar and maxToolCalls, so a token that completes that text is
  // refused; a call opens only through the marker token. (Only a token holding '>' can complete it.)
  const OPEN_TEXT = ToolBodyMachine.bytesOf('<tool_call>')
  let textTail = ''
  const enum S {
    TEXT, // auto mode outside a call: everything permitted
    OPEN, // forced mode start: only <tool_call>
    BODY,
    EOS, // forced mode after the call: only eos
  }
  let state: S = forced || prep.required ? S.OPEN : S.TEXT
  let body: ToolBody | null = null
  let inThink = startInThink // a pre-opened <think> (Qwen3.5 thinking mode): musing, not a call, until </think>
  let opened = 0 // calls opened so far (for maxCalls)
  const limit = prep.maxCalls ?? Infinity
  return {
    filter: (candidates: Uint32Array | number[]): number[] => {
      if (inThink) return Array.from(candidates, Number)
      if (state === S.TEXT) {
        const out: number[] = []
        for (const id of candidates) {
          const n = Number(id)
          if (n === ids.open) {
            if (opened < limit) out.push(n)
            continue
          }
          const bytes = table.bytes(n)
          if (bytes && bytes.includes(0x3e) && (textTail + String.fromCharCode(...bytes)).includes(OPEN_TEXT)) continue // would spell '<tool_call>' as text
          out.push(n)
        }
        return out
      }
      const out: number[] = []
      for (const id of candidates) {
        const n = Number(id)
        if (state === S.OPEN) {
          if (n === ids.open) out.push(n)
          continue
        }
        if (state === S.EOS) {
          if (n === ids.eos) out.push(n)
          continue
        }
        // BODY: the close marker only once the wrapper object is complete; otherwise bytes that
        // keep the body a valid prefix (added/special tokens have no bytes and are never body)
        const m = body as ToolBody
        if (n === ids.close) {
          if (m.complete) out.push(n)
          continue
        }
        const bytes = table.bytes(n)
        if (!bytes || bytes.length === 0) continue
        if ((bodyTail + String.fromCharCode(...bytes)).includes(CLOSE_TEXT)) continue // would embed '</tool_call>' as text
        // deterministic scaffold position: only the exact single-byte token (pins token boundaries
        // to the canonical tokenization - see ToolBody.forcedNext)
        const fb = m.forcedNext?.() ?? -1
        if (fb >= 0) {
          if (bytes.length === 1 && bytes[0] === fb) out.push(n)
          continue
        }
        if (m.clone().feed(bytes)) out.push(n)
      }
      return out
    },
    advance: (id: number): void => {
      if (id === ids.thinkOpen) {
        inThink = true
        return
      }
      if (id === ids.thinkClose) {
        inThink = false
        return
      }
      if (inThink) return
      switch (state) {
        case S.TEXT:
        case S.OPEN:
          if (id === ids.open) {
            state = S.BODY
            body = newBody()
            bodyTail = ''
            opened++
          } else {
            // (an added token has no bytes: the tail is kept, as for a special token, which the
            // visible text does not show)
            const bytes = table.bytes(id)
            if (bytes) textTail = (textTail + String.fromCharCode(...bytes)).slice(1 - OPEN_TEXT.length)
          }
          return
        case S.BODY:
          if (id === ids.close) {
            // (stopAtMax: the last call allowed has closed, so the reply ends here, at eos, instead
            // of going on with text the model often fills with stray closing tags)
            state = forced || (prep.stopAtMax && opened >= limit) ? S.EOS : S.TEXT
            body = null
            textTail = ''
            return
          }
          {
            const bytes = table.bytes(id)
            if (bytes) {
              ;(body as ToolBody).feed(bytes)
              bodyTail = (bodyTail + String.fromCharCode(...bytes)).slice(1 - CLOSE_TEXT.length)
            }
          }
          return
        case S.EOS:
          return
      }
    },
  }
}

// ── extraction ───────────────────────────────────────────────────────────────

/** Longest suffix of `s` that is a proper prefix of `tag` (what must be held back). */
function holdback(s: string, tag: string): number {
  const max = Math.min(s.length, tag.length - 1)
  for (let k = max; k > 0; k--) if (tag.startsWith(s.slice(s.length - k))) return s.length - k
  return s.length
}

/** Stream-safe <tool_call> block extraction (the tool sibling of ThinkSplitter): visible text on
 *  one channel, each COMPLETED block's content as its own string, tags never surfacing anywhere.
 *  Tags can straddle token boundaries, so chunk edges hold back possible partial tags. */
export class ToolCallSplitter {
  private inside = false
  private hold = ''
  private buf = ''
  constructor(
    private readonly open = '<tool_call>',
    private readonly close = '</tool_call>',
  ) {
    if (!open || !close) throw new TypeError('ToolCallSplitter: the open and close tags must be non-empty strings')
  }

  push(chunk: string): { text: string; blocks: string[] } {
    let s = this.hold + chunk
    this.hold = ''
    let text = ''
    const blocks: string[] = []
    for (;;) {
      if (!this.inside) {
        const i = s.indexOf(this.open)
        if (i === -1) {
          const safe = holdback(s, this.open)
          text += s.slice(0, safe)
          this.hold = s.slice(safe)
          return { text, blocks }
        }
        text += s.slice(0, i)
        s = s.slice(i + this.open.length)
        this.inside = true
        this.buf = ''
      } else {
        const i = s.indexOf(this.close)
        if (i === -1) {
          const safe = holdback(s, this.close)
          this.buf += s.slice(0, safe)
          this.hold = s.slice(safe)
          return { text, blocks }
        }
        blocks.push(this.buf + s.slice(0, i))
        this.buf = ''
        s = s.slice(i + this.close.length)
        this.inside = false
      }
    }
  }

  /** Emit whatever is held back. A block cut short by maxTokens surfaces as `partial` (its
   *  content never reaches the visible text). */
  flush(): { text: string; blocks: string[]; partial: string | null } {
    const r = this.inside ? { text: '', blocks: [], partial: this.buf + this.hold } : { text: this.hold, blocks: [], partial: null }
    this.hold = ''
    this.buf = ''
    this.inside = false
    return r
  }
}

/** Parse one block's content into a ToolCall. With enforcement on this cannot fail for a
 *  completed block; a failure (unenforced or truncated content) yields name '' and the raw text. */
export function parseToolCall(raw: string): ToolCall {
  try {
    const v = JSON.parse(raw.trim()) as { name?: unknown; arguments?: unknown }
    const name = typeof v?.name === 'string' ? v.name : ''
    let args = v?.arguments
    if (typeof args === 'string') args = JSON.parse(args) // templates also accept stringified arguments
    if (name && args !== null && typeof args === 'object' && !Array.isArray(args))
      return { name, arguments: args as Record<string, unknown>, raw }
  } catch {
    // fall through
  }
  return { name: '', arguments: {}, raw }
}

/** Parse one XML block's content into a ToolCall (the Qwen3.5 `<function=…><parameter=…>` protocol).
 *  Values are coerced by the tool's schema - string params keep their raw text, everything else is
 *  JSON.parse'd; for a nullable parameter the text `null` is null, also when the parameter is a
 *  string (such a parameter cannot carry the string "null"). Returns name '' if the block names an unknown tool/property, a required property is
 *  missing, or a non-string value is not valid JSON (so a surfaced call always conforms), a text
 *  value contains `</parameter` (a closer without its `>`: the rest of the call ran into it), and when
 *  the block is not closed: no `</function>` after the last parameter, or a `<parameter=` that
 *  never closes (a call cut short). Reads the text in one pass (time linear in its length). */
export function parseToolCallXml(raw: string, tools: readonly ChatTool[]): ToolCall {
  // The scan finds what /<function=([^>]*)>/ and then /<parameter=([^>]*)>([\s\S]*?)<\/parameter>/g
  // found, without their quadratic backtracking on text with many openers and no closer: a
  // start that has no '>' (or no '</parameter>') after it has none after any later start either.
  const FN = '<function=', PO = '<parameter=', PC = '</parameter>'
  const f0 = raw.indexOf(FN)
  const f1 = f0 < 0 ? -1 : raw.indexOf('>', f0 + FN.length)
  if (f1 < 0) return { name: '', arguments: {}, raw }
  const name = raw.slice(f0 + FN.length, f1)
  const found = tools.find((t) => t.function.name === name)
  if (!found) return { name: '', arguments: {}, raw }
  const tool = resolveTool(found)
  const schema = tool.function.parameters
  const props = schema?.properties ?? {}
  // own keys only: a parameter named toString, constructor or __proto__ is an ordinary key, never
  // an inherited lookup, and storing it never touches a prototype
  const propOf = (k: string): JsonSchema | undefined => (Object.hasOwn(props, k) ? (props[k] as JsonSchema) : undefined)
  const args: Record<string, unknown> = {}
  const put = (k: string, v: unknown): void => void Object.defineProperty(args, k, { value: v, enumerable: true, writable: true, configurable: true })
  let at = 0 // where the next parameter is looked for (the end of the last one)
  for (;;) {
    const p0 = raw.indexOf(PO, at)
    const p1 = p0 < 0 ? -1 : raw.indexOf('>', p0 + PO.length)
    const p2 = p1 < 0 ? -1 : raw.indexOf(PC, p1 + 1)
    if (p2 < 0) break
    at = p2 + PC.length
    const key = raw.slice(p0 + PO.length, p1)
    let valText = raw.slice(p1 + 1, p2)
    // strip the template's scaffolding newlines
    if (valText.startsWith('\n')) valText = valText.slice(1)
    if (valText.endsWith('\n')) valText = valText.slice(0, -1)
    const pschema = propOf(key)
    if (isNullable(pschema) && valText === 'null') {
      put(key, null) // a nullable parameter: the text `null` is null (also for strings)
      continue
    }
    if (xmlJsonValued(pschema)) {
      try {
        put(key, JSON.parse(valText))
      } catch {
        return { name: '', arguments: {}, raw }
      }
    } else {
      // a text value holding '</parameter' was not closed where it ended (a closer missing its
      // '>', say): what follows it is the rest of the call, not this value
      // (a declared enum literal is what the grammar forced, whatever its text)
      if (valText.includes(PC.slice(0, -1)) && !pschema?.enum?.includes(valText)) return { name: '', arguments: {}, raw }
      put(key, valText)
    }
  }
  // a complete call: '</function>' after the last parameter, and no parameter left open
  const rest = raw.slice(at)
  if (!rest.includes('</function>') || rest.includes(PO)) return { name: '', arguments: {}, raw }
  if (schema) {
    for (const req of schema.required ?? []) if (!Object.hasOwn(args, req)) return { name: '', arguments: {}, raw }
    if (schema.additionalProperties === false) for (const k of Object.keys(args)) if (!Object.hasOwn(props, k)) return { name: '', arguments: {}, raw }
  }
  return { name, arguments: args, raw }
}
