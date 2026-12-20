// bitgpu/chat - messages in, streamed text out, entirely on-device.
//
// A thin, correctness-obsessed layer over the bitgpu engine that owns the text boundary:
// chat-template rendering (the model's own Jinja template), tokenization, incremental
// UTF-8-safe decode streaming, <think> block routing, EOS handling, and cross-turn KV-cache
// reuse with exact token bookkeeping. Everything the engine's design pushes to the caller
// ("token ids in, token ids out") lives here instead of being reimplemented per app.
//
// The two text libraries (@huggingface/tokenizers, @huggingface/jinja - pure JS, Apache-2.0)
// are inlined into dist/chat.js at build time, the same way the engine inlines its WGSL:
// `bitgpu` stays a zero-dependency package, and importing plain `bitgpu` never loads chat code.
import { fetchJson } from '../fetch'
import type { Engine, GenerateOptions, GenerateResult, KvSnapshot, PromptEmbeds, TokenLogprobs } from '../types'
import { ChatTokenizer, type ChatImage, type ChatMessage, type DecoderStream, type ReasoningEffort } from './tokenizer'
import { ThinkSplitter, StopScanner, ThinkBudget } from './think'
import { streamOf } from './pump'
import { makeJsonFilter, resolveJsonSchema, TokenByteTable, validateJsonSchema, type JsonSchema } from './json'
import { makeToolFilter, parseToolCall, parseToolCallXml, ToolCallSplitter, validateTools, type ChatTool, type PreparedTools, type ToolCall, type ToolChoice } from './tools'

export { ChatTokenizer } from './tokenizer'
export type { ChatContentPart, ChatImage, ChatMessage, DecoderStream, ReasoningEffort, TemplateOptions } from './tokenizer'
export { ThinkSplitter, StopScanner, ThinkBudget } from './think'
export { JsonMachine, validateJsonSchema } from './json'
export type { JsonSchema } from './json'
export { ToolBodyMachine, ToolBodyMachineXml, ToolCallSplitter, makeToolFilter, parseToolCall, parseToolCallXml, validateTools } from './tools'
export type { ChatTool, ToolCall, ToolChoice } from './tools'
export { createRecoverableChat } from './recover'
export type { RecoverableChat, RecoverableChatOptions, RecoverableParts } from './recover'

/** Sampling settings from the Ternary-Bonsai-2 2B / 4B / 9B model cards, as {@link ChatSendOptions}
 *  fields: spread the one that matches the turn's `think` setting. The cards advise against
 *  greedy decoding with thinking on (it can get stuck reasoning), and to leave thinking mode
 *  room to finish (thousands of tokens on some prompts). The 27B cards use the same values
 *  except `presencePenalty: 0` in thinking mode. A manifest's own `sampling` field
 *  (`engine.capabilities.sampling`) carries what the GGUF header records: the thinking-mode
 *  temperature / top-k / top-p. */
export const BONSAI2_SAMPLING = {
  thinking: { temperature: 1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 1, repetitionPenalty: 1, penaltyLastN: 64 },
  nonThinking: { temperature: 0.7, topP: 0.8, topK: 20, minP: 0, presencePenalty: 1.5, repetitionPenalty: 1, penaltyLastN: 64 },
} as const

/** Sampling settings for Bonsai-27B (the 1-bit Qwen3.5 hybrid), as {@link ChatSendOptions}
 *  fields: spread the one that matches the turn's `think` setting. `thinking` is what its GGUF
 *  header records (`general.sampling.*`, the same values its manifest's `sampling` carries);
 *  `nonThinking` is PrismML's recommendation on the model card for direct answers (what the
 *  demo uses). */
export const BONSAI_27B_SAMPLING = {
  thinking: { temperature: 1, topP: 0.95, topK: 20 },
  nonThinking: { temperature: 0.5, topP: 0.85, topK: 20 },
} as const

/** Options for {@link createChat}. Point it at the model directory (which already hosts
 *  tokenizer.json + tokenizer_config.json next to the manifest), at explicit URLs, or at
 *  preloaded JSON (bring your own caching, e.g. OPFS). */
export interface ChatOptions {
  /** Directory holding tokenizer.json + tokenizer_config.json (usually the same modelUrl passed
   *  to createEngine). */
  modelUrl?: string
  /** Explicit URLs (when the tokenizer files live elsewhere than the weights). */
  tokenizerJsonUrl?: string
  tokenizerConfigUrl?: string
  /** Preloaded tokenizer files (skips fetching entirely). */
  tokenizer?: { json: unknown; config: Record<string, unknown> }
  /** Override fetching (custom caching / retries). Defaults to fetch + res.json(). */
  fetchJson?: (url: string) => Promise<unknown>
  /** The picture encoder for messages with image parts: what `createVision(engine)` from
   *  `bitgpu/vision` returns. Without it only already encoded images ({@link ChatImage}) are
   *  accepted. bitgpu/chat itself contains no vision code. */
  vision?: ChatVision
}

/** The part of `bitgpu/vision`'s `Vision` the chat layer uses. */
export interface ChatVision {
  encode(image: never, options?: { signal?: AbortSignal }): Promise<ChatImage>
  /** How many image tokens `encode` gives a `width` x `height` picture, without encoding it:
   *  {@link Chat.countTokens} counts a picture that is not encoded yet with it (0.31.0). An
   *  encoder may give nothing (undefined) when it cannot tell yet. */
  plan?(width: number, height: number): { tokens: number } | undefined
}

/** Per-turn options. Sampling fields pass through to the engine (same semantics as
 *  {@link GenerateOptions}); the rest control the chat layer. */
export interface ChatSendOptions {
  maxTokens?: number
  temperature?: number
  topK?: number
  topP?: number
  minP?: number
  repetitionPenalty?: number
  presencePenalty?: number
  /** Apply the two penalties above over the last N tokens only (see GenerateOptions.penaltyLastN). */
  penaltyLastN?: number
  /** DRY anti-loop penalty strength (see GenerateOptions.dryMultiplier). When set, the chat layer
   *  supplies sequence-breaker token ids from the tokenizer (newline/punctuation/list markers) so
   *  structural repetition is never penalized; pass `dryBreakers` to override. */
  dryMultiplier?: number
  dryBase?: number
  dryAllowedLength?: number
  dryRange?: number
  dryBreakers?: number[]
  topNSigma?: number
  noRepeatNgramSize?: number
  seed?: number
  promptLookup?: GenerateOptions['promptLookup']
  /** Per-token TRUE logprobs, N top alternatives per step (see GenerateOptions.logprobs) -
   *  surface model confidence: a low top-1 logprob or a flat top-N is the model guessing.
   *  Disables promptLookup for the turn. */
  logprobs?: number
  /** Extra stop token ids, in addition to the model's eos. */
  stopTokens?: number[]
  /** Stop STRINGS: generation ends when the visible reply contains one (matched across token
   *  boundaries); the stop text and anything after it is never emitted, and `finishReason` is
   *  'stop'. A stop-sequence turn drops the KV cache afterwards (the cache holds a short token
   *  overrun past the cut). Empty strings are ignored. */
  stopSequences?: string[]
  /** Called when the prompt alone exceeds the engine's KV window (maxSeqLen). Return a trimmed
   *  message list to retry ONCE with (a clean full prefill), or null to rethrow the error. Pair
   *  with {@link Chat.countTokens} to implement the trim policy. */
  onOverflow?: (info: { promptTokenCount: number; maxSeqLen: number }) => ChatMessage[] | null
  signal?: AbortSignal
  /** Render the template with enable_thinking and let the model reason. Think content streams to
   *  `onThink` and lands in `result.thinkText`; it never appears in the visible reply. A think
   *  turn drops the KV cache afterwards (the stripped reply cannot reproduce the cached tokens).
   *  Default false. */
  think?: boolean
  /** Reasoning effort, for templates that take one (the Ternary-Bonsai-2 27B and 2.5 27B
   *  templates: `'xhigh'` is their default, `'medium'` reasons less; they add an instruction to
   *  the system block in thinking mode). Templates without the variable ignore it. Unset = the
   *  template's own default. */
  reasoningEffort?: ReasoningEffort
  /** Whether past assistant turns keep their reasoning in the rendered history, for templates
   *  with a `preserve_thinking` switch (same two templates; their default is to keep it). The
   *  reasoning comes from each past message's `reasoning_content`. Templates without the
   *  variable ignore it. */
  preserveThinking?: boolean
  /** Cap on reasoning length (thinking mode only): after this many generated think tokens the
   *  engine may only emit `</think>`, so the model wraps up and answers - "budget forcing" for
   *  slow on-device decode. `0` suppresses reasoning entirely (thinking template, no think
   *  tokens). Unset = unlimited. Ignored when `think` is off. */
  thinkBudget?: number
  /** ADAPTIVE early stop for the reasoning phase (thinking mode only; composes with
   *  `thinkBudget`, which stays the hard cap): when the model has been decisively confident -
   *  top-1 vs top-2 logit gap >= `gap` - for `window` consecutive think tokens after at least
   *  `minTokens` of reasoning, `</think>` is forced and the answer begins. Sustained certainty
   *  inside a think block is the signature of rote continuation, not active reasoning; cutting
   *  there buys latency at little answer-quality cost. Pass `true` for the calibrated defaults. */
  thinkEarlyStop?: boolean | { gap?: number; window?: number; minTokens?: number }
  /** Streamed visible reply text (clean deltas: UTF-8-safe, think blocks removed). */
  onText?: (delta: string) => void
  /** Streamed think content (only meaningful with `think: true`). */
  onThink?: (delta: string) => void
  /** Reuse the KV cache when this turn is a clean append to the previous one (the committed
   *  conversation plus one new user turn). Default true; set false to force a full prefill. */
  reuseCache?: boolean
  /** Tools the model may call this turn, in the trained (OpenAI-shaped) declaration format. The
   *  model's own chat template renders them into the system block; any <tool_call> blocks in the
   *  reply are extracted (never shown as text), grammar-ENFORCED against the declared names and
   *  each tool's `parameters` schema, and returned parsed in {@link ChatResult.toolCalls}. The
   *  app executes a call and feeds the result back as a `tool` role message (plus the assistant
   *  turn with its `tool_calls`); the engine never executes anything. Enforcement guarantees the
   *  call's SHAPE, not its judgment - whether and what to call is model quality. Cannot combine
   *  with `format`; disables `promptLookup` for the turn. */
  tools?: ChatTool[]
  /** 'auto' (default): the model decides. { name }: FORCE a call to that tool as the whole reply
   *  (fully enforced end to end - the reliable mode for small models; implies think: false).
   *  'required': the reply opens with a call to one of the tools, the model picking which (also
   *  implies think: false); after it, more calls or text may follow as in 'auto'.
   *  'none': ignore `tools` this turn. */
  toolChoice?: ToolChoice
  /** At most this many tool calls in the reply: after that many `<tool_call>` blocks have
   *  opened, no further one may open (the model continues with text or ends). A non-negative
   *  integer; at least 1 with toolChoice { name } or 'required'. Unset: no limit. */
  maxToolCalls?: number
  /** With `maxToolCalls` (1 or more): end the reply right after that many calls have closed,
   *  at the model's end-of-turn token, instead of letting it go on (once no further call may
   *  open, models often write stray closing tags such as `</function> </tool_call>` until they
   *  stop). The turn ends as any reply that made calls does (`finishReason: 'tool_calls'`, the
   *  text before and between the calls in `text`) and stays in the KV cache, so giving back the
   *  results extends it. Default false (the reply continues as before). No effect without
   *  `maxToolCalls`, with `maxToolCalls: 0`, or when fewer calls are made. */
  stopAtMaxToolCalls?: boolean
  /** Fired as each completed tool call is parsed during streaming. */
  onToolCall?: (call: ToolCall) => void
  /** Constrained decoding. `'json'` guarantees the reply is one complete, valid JSON value with
   *  an object or array root: every generated token is validated against an incremental JSON
   *  machine (invalid candidates are never sampled), and generation ends when the root value
   *  closes. `{ json: { schema } }` additionally enforces a JSON Schema SUBSET token-by-token -
   *  value types, `properties`/`required`/`additionalProperties: false`, `items`,
   *  `minItems`/`maxItems`, string `enum` / `const`, `integer`, discriminated `oneOf` / `anyOf`,
   *  local `$ref`s to `$defs`, nullable values (`type: [T, 'null']`, a null branch) - so the
   *  reply cannot even be shaped wrong (an array that must hold 5 items cannot close at 1).
   *  Unsupported schema keywords throw
   *  loudly up front. Check `finishReason === 'stop'` - `'length'` means maxTokens cut the value
   *  short. Forces `think: false` and disables `promptLookup`. The guarantee is structural, not
   *  semantic: a schema makes the output parse into the right shape, not be true. */
  format?: 'json' | { json: { schema?: JsonSchema } }
}

export interface ChatResult {
  /** The visible reply (think blocks and tool_call blocks removed). */
  text: string
  /** Content of <think> blocks, when the model emitted any. */
  thinkText: string
  /** Parsed tool calls, in emission order (empty when the model answered in prose or no tools
   *  were given). Grammar enforcement makes every COMPLETED call well-formed; a call cut short
   *  by maxTokens has name '' and its partial text in `raw` (finishReason is then 'length'). */
  toolCalls: ToolCall[]
  /** Generated token ids (as returned by the engine; excludes the prompt). */
  tokens: number[]
  /** The exact token ids fed to the engine this turn (the full prompt, or the reuse delta). */
  inputTokenIds: number[]
  /** Why generation ended ('tool_calls' = ended at eos after making tool calls). */
  finishReason: 'stop' | 'length' | 'abort' | 'tool_calls'
  /** True when this turn extended the KV cache instead of a full prefill. */
  reusedCache: boolean
  /** Prompt positions this turn took from the KV cache instead of prefilling them (0.32.0): on a
   *  turn that extended the cache (`reusedCache`), the cached conversation before it (minus its
   *  last token, which is fed again); on any other turn, the part of the freshly rendered prompt
   *  the engine still held exactly (`GenerateOptions.reusePrefix`: an earlier turn edited or
   *  dropped, a thinking conversation, the first turn after reset() with the same system prompt
   *  and tools), the result being that of a full prefill; 0 when nothing was kept. Absent with an
   *  engine that does not report it (a hand-made one). */
  reusedTokens?: number
  /** The conversation's length in tokens when this turn's generation ended: what the engine's KV
   *  window held then - the cached part (earlier turns, a prewarm, a restored snapshot), this
   *  turn's input and the generated tokens (the stop token is not one of them). Compare it with
   *  `engine.capabilities.maxSeqLen` for a context meter or a compaction trigger. After a turn
   *  the chat does not keep in the cache (thinking, a stop string, an abort, an empty reply, a
   *  tool call cut short) it is still that length, and the next turn prefills afresh. After an
   *  onOverflow retry it is the retried turn's. Under `overflow: 'sinks'` it counts what the
   *  rolling window holds (at most maxSeqLen), not the evicted tokens. An abort during the
   *  prompt's prefill leaves 0 (the engine drops a partly written prompt). */
  contextTokens: number
  /** Per-token logprob records aligned with `tokens` (present when options.logprobs was set). */
  logprobs?: TokenLogprobs[]
  prefillMs: number
  decodeMs: number
  tokensPerSecond: number
}

/** A saved conversation from {@link Chat.save}: the engine's {@link KvSnapshot} plus the
 *  chat-layer bookkeeping that makes cache reuse safe. Structured-cloneable (store in
 *  IndexedDB / OPFS or postMessage as-is; NOT `JSON.stringify`-able - the KV buffer would be
 *  lost). Treat the fields as opaque. */
export interface ChatSnapshot {
  /** Snapshot format version (currently `1`). */
  version: 1
  /** The engine-level KV cache + token history snapshot. */
  engine: KvSnapshot
  /** The committed transcript the cache holds, as messages. */
  committed: ChatMessage[]
  /** Whether the cached token sequence already ends with the eos token. */
  cacheEndsAtEos: boolean
  /** Canonical JSON of the tools list the conversation was rendered with (null = no tools). */
  toolsKey: string | null
  /** The encoded pictures of each committed message, in order (absent: no pictures). After a
   *  restore a later turn extends the cache only if its pictures encode to the same values. */
  images?: ChatImage[][]
}

export interface Chat {
  /** Generate a reply for the message list. Resolves with the full result; stream text via
   *  `onText`. Turns are serialized: overlapping calls queue instead of interleaving. */
  send(messages: ChatMessage[], options?: ChatSendOptions): Promise<ChatResult>
  /** Generate a reply as an async generator of visible-text deltas; the final {@link ChatResult}
   *  is the generator's return value: `const it = chat.stream(msgs); for await (const d of it) ...`
   *  Leaving the loop early (`break`, `return`, a throw) aborts the turn, as `signal` would. */
  stream(messages: ChatMessage[], options?: ChatSendOptions): AsyncGenerator<string, ChatResult>
  /** Prefill a message prefix (e.g. the static system prompt) into the KV cache without decoding,
   *  so the first real turn is a cheap cache-append instead of a cold full prefill. Pass the same
   *  `tools` the turns will use - the template renders them into the system block, so a prewarm
   *  without them warms a different prompt. A system-only prefix works on every template: the
   *  Qwen3.5 ones (Ternary-Bonsai-2, Bonsai-27B), which render nothing without a user turn, are
   *  given one and the part before it is kept (0.30.4 threw "No user query found"). The first
   *  turn then extends the cache with only its own tokens unless it thinks (`think: true`
   *  prefills afresh, as on every template). */
  prewarm(messages: ChatMessage[], opts?: { tools?: ChatTool[] }): Promise<void>
  /** Token count of the rendered prompt for a message list (chat template applied) - use for
   *  window budgeting against `engine.capabilities.maxSeqLen`, e.g. in an onOverflow policy.
   *
   *  A picture counts its image tokens. An encoded one (by an earlier turn, or a `vision.encode`
   *  result) counts exactly. One not encoded yet (0.31.0; up to 0.30.4 this threw) counts what
   *  the chat's encoder plans for its size, which is what `send()` then uses: the size is read
   *  from the source without decoding it (`naturalWidth` / `naturalHeight` of an `<img>`,
   *  `width` / `height` of an ImageBitmap, a canvas, ImageData or raw pixels). Where it cannot be
   *  read (a Blob or File, an `<img>` not loaded yet) or there is no encoder with `plan`, the
   *  picture counts `imageTokens` if given (an estimate: a positive integer, e.g. the encoder's
   *  `maxTokens`, 2116 by default, as an upper bound); otherwise this throws. */
  countTokens(messages: ChatMessage[], opts?: { addGenerationPrompt?: boolean; think?: boolean; tools?: ChatTool[]; reasoningEffort?: ReasoningEffort; preserveThinking?: boolean; imageTokens?: number }): number
  /** Forget the conversation: clears the engine's KV cache and the chat's committed transcript.
   *  Use this (not engine.resetCache()) so the two stay in sync. */
  reset(): void
  /** Snapshot the conversation - the engine's KV cache plus the chat's committed-transcript
   *  bookkeeping - as one structured-cloneable object. Persist it (IndexedDB / OPFS) or ship it
   *  to another worker; restoring it into a chat on the same model and `kvCache` mode makes the
   *  next clean-append turn extend the cache exactly as if the conversation never stopped (no
   *  re-prefill). Returns null when no conversation is committed. Queues behind in-flight turns
   *  like send/stream.
   *
   *  `{ delta: true }` makes a DELTA snapshot that excludes the shared prewarmed prefix (the system
   *  messages + tools warmed with {@link Chat.prewarm}), so a per-conversation snapshot drops the
   *  redundant system-prompt KV - tens of MB at chat scale, and a smaller structured-clone. Restore
   *  it into a chat freshly `prewarm()`ed with the SAME system + tools (restore validates and throws
   *  on a mismatch). Requires a prior prewarm(); throws otherwise. */
  save(opts?: { delta?: boolean }): Promise<ChatSnapshot | null>
  /** Replace the current conversation with a saved snapshot (see {@link Chat.save}). Throws when
   *  the snapshot does not match this engine's model or `kvCache` mode. */
  restore(snapshot: ChatSnapshot): Promise<void>
  /** The model's end-of-sequence token id. */
  readonly eosTokenId: number
  /** Escape hatch: encode/decode/applyChatTemplate for callers that need the text boundary. */
  readonly tokenizer: ChatTokenizer
}

/** Chat-template wrappers, derived from the tokenizer's own template at load (never hardcoded).
 *  `genPrompt` is what add_generation_prompt appends; `userPrefix`/`userSuffix` wrap a user turn.
 *  null when the template is not standard ChatML - cross-turn reuse is then disabled (each turn
 *  full-prefills: correct, just slower). */
interface ChatWrap {
  genPrompt: string
  userPrefix: string
  userSuffix: string
  /** the template trims a user turn's text (the Qwen3.5 templates: `|trim`) */
  trim: boolean
}

function deriveChatWrap(tk: ChatTokenizer): ChatWrap | null {
  if (!tk.hasChatTemplate) return null
  try {
    const render = (msgs: ChatMessage[], agp: boolean): string => tk.applyChatTemplate(msgs, { addGenerationPrompt: agp, enableThinking: false })
    const SENT = 'BITGPUSENTINEL'
    const userOnly = render([{ role: 'user', content: SENT }], false)
    const userGen = render([{ role: 'user', content: SENT }], true)
    const genPrompt = userGen.slice(userOnly.length)
    const i = userOnly.indexOf(SENT)
    if (i < 0 || !userGen.startsWith(userOnly) || !genPrompt.includes('assistant')) return null
    const userPrefix = userOnly.slice(0, i)
    const userSuffix = userOnly.slice(i + SENT.length)
    // The reuse delta reconstructs "<eos>\n<userPrefix>content<userSuffix><genPrompt>"; that shape
    // requires ChatML-style turns terminated by the eos token.
    if (!userSuffix.includes(tk.eosToken)) return null
    // Whether the template trims the text of a user turn: the delta must then trim it too, or a
    // message with leading or trailing whitespace extends the cache with other tokens than a cold
    // render of the conversation has (up to 0.30.4 it did, on the Qwen3.5 templates)
    const trim = render([{ role: 'user', content: ` \n${SENT}\n ` }], false) === userOnly
    return { genPrompt, userPrefix, userSuffix, trim }
  } catch {
    return null
  }
}

// tool_calls compare by name+arguments only, so feeding ChatResult.toolCalls (which carries the
// extra `raw` field) back into the transcript still counts as the same message.
const tcKey = (tcs: ChatMessage['tool_calls']): string => JSON.stringify(tcs?.map((t) => [t.name, t.arguments]) ?? null)

// A message as the rest of this module handles it: its content one string, each picture
// replaced by the template's image marker; the encoded pictures hang on the object (imgsOf).
type Msg = ChatMessage & { content: string }
const imgsOf = new WeakMap<ChatMessage, ChatImage[]>()
const NO_IMAGES: ChatImage[] = []
const imgEq = (a: ChatImage, b: ChatImage): boolean => {
  if (a === b) return true
  // the grid first: the same rows on another grid are another picture (other image positions)
  if (a.grid[0] !== b.grid[0] || a.grid[1] !== b.grid[1]) return false
  if (a.rows === b.rows) return true
  if (a.rows.length !== b.rows.length) return false
  for (let i = 0; i < a.rows.length; i++) if (a.rows[i] !== b.rows[i]) return false
  return true
}

function msgEq(a: ChatMessage, b: ChatMessage): boolean {
  if (a.role !== b.role || a.content !== b.content || tcKey(a.tool_calls) !== tcKey(b.tool_calls)) return false
  // a past turn's reasoning is rendered by templates that keep it (absent and '' render alike)
  if ((a.reasoning_content ?? '') !== (b.reasoning_content ?? '')) return false
  const ia = imgsOf.get(a) ?? NO_IMAGES, ib = imgsOf.get(b) ?? NO_IMAGES
  return ia.length === ib.length && ia.every((x, i) => imgEq(x, ib[i]))
}

/** A message as the chat keeps it in `committed`: its own object, so a caller that edits its
 *  messages in place cannot change what the KV cache is compared against. Tool calls are copied
 *  (as JSON, the form they are compared and saved in); the pictures carry over. */
function keep(m: ChatMessage): ChatMessage {
  const c: ChatMessage = { ...m }
  if (m.tool_calls !== undefined) c.tool_calls = JSON.parse(JSON.stringify(m.tool_calls)) as ChatMessage['tool_calls']
  const im = imgsOf.get(m)
  if (im) imgsOf.set(c, im)
  return c
}

/** True iff `next` is exactly `committed` plus one new trailing user turn - a clean append, so the
 *  engine can extend its KV cache with just that turn. Compared as MESSAGES, not token ids: chat
 *  templates render past assistant turns differently from live ones (e.g. Qwen3's empty <think>
 *  block), so a re-tokenized history is never a token-prefix of what the cache holds. */
function isCleanAppend(committed: readonly ChatMessage[] | null, next: readonly ChatMessage[]): boolean {
  if (!committed || next.length !== committed.length + 1) return false
  if (next[next.length - 1].role !== 'user') return false
  for (let i = 0; i < committed.length; i++) if (!msgEq(next[i], committed[i])) return false
  return true
}

/** True iff `next` is `committed` (whose last turn is an assistant turn WITH tool calls) plus
 *  only trailing `tool` result messages - the continuation leg of a tool round trip, appendable
 *  to the KV cache the same way a user turn is. */
function isToolAppend(committed: readonly ChatMessage[] | null, next: readonly ChatMessage[]): boolean {
  if (!committed || committed.length === 0 || next.length <= committed.length) return false
  const last = committed[committed.length - 1]
  if (last.role !== 'assistant' || !last.tool_calls?.length) return false
  for (let i = 0; i < committed.length; i++) if (!msgEq(next[i], committed[i])) return false
  for (let i = committed.length; i < next.length; i++) if (next[i].role !== 'tool') return false
  return true
}

/** Throws when the tool results given back do not match the calls they answer: an assistant
 *  message with `tool_calls` that is followed by `tool` messages must be followed by exactly one
 *  per call (in call order). An assistant turn with calls followed directly by another role is
 *  left alone (its calls were not run), as before. */
function checkToolResults(messages: readonly ChatMessage[]): void {
  for (let i = 0; i < messages.length; i++) {
    const n = messages[i].role === 'assistant' ? (messages[i].tool_calls?.length ?? 0) : 0
    if (n === 0) continue
    let k = 0
    while (messages[i + 1 + k]?.role === 'tool') k++
    if (k > 0 && k !== n)
      throw new Error(`bitgpu/chat: messages[${i}] (assistant) made ${n} tool call(s) but ${k} tool message(s) follow it; give back one tool message per call, in the order of the calls`)
  }
}

/** Load the tokenizer files and return a {@link Chat} bound to the engine. */
export async function createChat(engine: Engine, options: ChatOptions): Promise<Chat> {
  let tk: ChatTokenizer
  if (options.tokenizer) {
    tk = new ChatTokenizer(options.tokenizer.json, options.tokenizer.config)
  } else {
    const base = options.modelUrl?.replace(/\/$/, '')
    const jsonUrl = options.tokenizerJsonUrl ?? (base ? `${base}/tokenizer.json` : null)
    const cfgUrl = options.tokenizerConfigUrl ?? (base ? `${base}/tokenizer_config.json` : null)
    if (!jsonUrl || !cfgUrl) throw new Error('bitgpu/chat: provide modelUrl, tokenizerJsonUrl+tokenizerConfigUrl, or a preloaded tokenizer')
    const get = options.fetchJson ?? ((url: string): Promise<unknown> => fetchJson(url, 'bitgpu/chat'))
    const [json, cfg] = await Promise.all([get(jsonUrl), get(cfgUrl)])
    tk = new ChatTokenizer(json, cfg as Record<string, unknown>)
  }
  const wrap = deriveChatWrap(tk)
  // Some templates (Qwen3.5) PRE-OPEN <think> in the thinking-mode generation prompt: the opening tag
  // is in the prompt, not the generated stream, so the ThinkSplitter and tool filter must start
  // already inside the think block (else the reasoning + </think> leak into the visible reply).
  const thinkPreopened = ((): boolean => {
    if (!tk.hasChatTemplate) return false
    try {
      const r = tk.applyChatTemplate([{ role: 'user', content: 'x' }], { addGenerationPrompt: true, enableThinking: true })
      return r.lastIndexOf('<think>') > r.lastIndexOf('</think>')
    } catch {
      return false
    }
  })()

  // ── pictures ──
  // The template writes a picture as a marker with ONE placeholder token; the engine wants one
  // placeholder per image token and the picture's rows in their place. `lower` turns a message
  // list into string contents (pictures encoded, markers in their place), `expand` widens the
  // placeholders of a token sequence and builds the engine's `embeds`.
  const imageMarker = ((): { text: string; pad: number } | null => {
    const pad = tk.tokenToId('<|image_pad|>')
    if (pad === undefined || !tk.hasChatTemplate) return null
    try {
      const SENT = 'BITGPUSENTINEL'
      const r = tk.applyChatTemplate([{ role: 'user', content: [{ type: 'text', text: SENT }, { type: 'image', image: null }, { type: 'text', text: SENT }] }], { addGenerationPrompt: false })
      const a = r.indexOf(SENT), b = r.lastIndexOf(SENT)
      const text = a >= 0 && b > a ? r.slice(a + SENT.length, b) : ''
      return tk.encode(text).filter((t) => t === pad).length === 1 ? { text, pad } : null
    } catch {
      return null
    }
  })()
  const encoded = new WeakMap<object, ChatImage>() // source object -> its encoding
  const isEncoded = (v: unknown): v is ChatImage => typeof v === 'object' && v !== null && (v as ChatImage).rows instanceof Float32Array && Array.isArray((v as ChatImage).grid)
  /** null = a source that has not been encoded yet */
  const knownImage = (image: unknown): ChatImage | null => (isEncoded(image) ? image : typeof image === 'object' && image !== null ? (encoded.get(image) ?? null) : null)
  /** The image tokens the encoder plans for a source not encoded yet, from the size the source
   *  states without decoding (an <img>'s natural size, a bitmap's, a canvas's, raw pixels'), or
   *  undefined when that size or the encoder's plan is not to be had. */
  const plannedTokens = (image: unknown): number | undefined => {
    const plan = options.vision?.plan
    if (!plan || typeof image !== 'object' || image === null) return undefined
    const o = image as { naturalWidth?: unknown; naturalHeight?: unknown; width?: unknown; height?: unknown }
    const ok = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0
    const [w, h] = 'naturalWidth' in o ? [o.naturalWidth, o.naturalHeight] : [o.width, o.height]
    if (!ok(w) || !ok(h)) return undefined
    try {
      const t = plan.call(options.vision, w, h)?.tokens
      return Number.isSafeInteger(t) && (t as number) > 0 ? t : undefined
    } catch {
      return undefined
    }
  }
  async function lower(messages: readonly ChatMessage[], signal?: AbortSignal): Promise<Msg[]> {
    const out: Msg[] = []
    for (const m of messages) {
      if (typeof m.content === 'string') {
        out.push(m as Msg)
        continue
      }
      let text = ''
      const imgs: ChatImage[] = []
      for (const part of m.content) {
        if (part.type === 'text') text += part.text
        else if (part.type === 'image') {
          if (!imageMarker) throw new Error("bitgpu/chat: this model's tokenizer and template have no image placeholder (it takes no pictures)")
          let img = knownImage(part.image)
          if (!img) {
            if (typeof part.image !== 'object' || part.image === null) throw new Error('bitgpu/chat: an image part needs an image source or an encoded image')
            if (!options.vision) throw new Error("bitgpu/chat: a message holds a picture but the chat has no encoder: createChat(engine, { vision: await createVision(engine) }) from 'bitgpu/vision'")
            img = await options.vision.encode(part.image as never, { signal })
            encoded.set(part.image, img)
          }
          imgs.push(img)
          text += imageMarker.text
        } else throw new Error(`bitgpu/chat: unknown content part type '${(part as { type: string }).type}'`)
      }
      const lowered = { ...m, content: text } as Msg
      if (imgs.length) imgsOf.set(lowered, imgs)
      out.push(lowered)
    }
    return out
  }
  function expand(ids: number[], msgs: readonly ChatMessage[]): { ids: number[]; embeds: PromptEmbeds[] | undefined } {
    const imgs = msgs.flatMap((m) => imgsOf.get(m) ?? NO_IMAGES)
    const pads = imageMarker ? ids.reduce((n, t) => n + (t === imageMarker.pad ? 1 : 0), 0) : 0
    if (pads !== imgs.length) throw new Error(`bitgpu/chat: the prompt holds ${pads} image placeholder token(s) for ${imgs.length} picture(s) (message text must not contain the placeholder itself)`)
    if (imgs.length === 0) return { ids, embeds: undefined }
    const out: number[] = []
    const embeds: PromptEmbeds[] = []
    let k = 0
    for (const t of ids) {
      if (t !== imageMarker!.pad) {
        out.push(t)
        continue
      }
      const img = imgs[k++]
      const n = img.grid[0] * img.grid[1]
      embeds.push({ at: out.length, rows: img.rows, grid: [img.grid[0], img.grid[1]] })
      for (let i = 0; i < n; i++) out.push(t)
    }
    return { ids: out, embeds }
  }

  // ── conversation state ──
  // `committed` mirrors what the engine's KV cache holds, as messages; null = cache not usable.
  // `cacheEndsAtEos` tracks whether the cached token sequence already ends with the eos token:
  // true after prewarm (the rendered prefix ends at eos), false after a generate turn (the engine
  // stops AT eos without recording it), in which case the next reuse delta must re-insert it so
  // reuse stays token-exact with a cold prefill of the same conversation.
  let committed: ChatMessage[] | null = null
  let cacheEndsAtEos = false
  // The tools list the committed conversation was rendered with (as canonical JSON; null = no
  // tools). The template puts tools in the SYSTEM block, so a cache built with one tools list
  // cannot be extended by a turn using another - reuse requires an exact match.
  let committedToolsKey: string | null = null
  // Tokens prefilled by the last prewarm() (0 = none / a non-prewarm cache). save({ delta: true })
  // snapshots only the KV AFTER this shared prefix; a fresh prewarm caches prewarmLen-1 positions,
  // so the delta base is prewarmLen-1 (the last prewarm token's K/V is written on the first turn).
  let prewarmLen = 0
  // Bumped by reset(): a turn in flight when reset() lands must not commit its transcript over
  // the cleared state (same hazard as the engine's own resetCache-vs-generate race).
  let resetEpoch = 0
  // The template switches the committed conversation was rendered with (see sameRender).
  let committedTmpl: { reasoningEffort?: ReasoningEffort; preserveThinking?: boolean } = {}
  // The tokens the engine's KV window holds for the committed conversation, as this chat counts
  // them (what ChatResult.contextTokens falls back to when the engine does not report it).
  let cachedTokens = 0
  const dropCache = (): void => {
    committed = null
    committedToolsKey = null
    committedTmpl = {}
    prewarmLen = 0
    cachedTokens = 0
    engine.resetCache()
  }
  // The engine's own count of the conversation in its KV window (bitgpu engines from 0.30.1; a
  // window under overflow 'sinks' counts what it holds), or null for an engine that has none.
  const engineTokens = (): number | null => {
    const v = (engine as { contextTokens?: unknown }).contextTokens
    return typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : null
  }

  // Tool support is a property of the model (template + vocabulary); probe once, loudly.
  let templateToolsOk: boolean | null = null
  let toolFormat: 'json' | 'xml' = 'json'
  function probeToolTemplate(): void {
    if (templateToolsOk !== null) return
    try {
      const probe = tk.applyChatTemplate([{ role: 'user', content: 'x' }], {
        addGenerationPrompt: false,
        tools: [{ type: 'function', function: { name: 'bitgpu_probe_tool' } }],
      })
      // The template must both render the declarations and instruct the <tool_call> format
      // this module extracts and enforces.
      templateToolsOk = probe.includes('bitgpu_probe_tool') && probe.includes('<tool_call>')
      // Which call format the template trains: the Qwen3.5 family instructs the XML
      // `<function=…><parameter=…>` shape; everyone else the canonical JSON `{"name":…}`.
      toolFormat = probe.includes('<function=') ? 'xml' : 'json'
    } catch {
      templateToolsOk = false
    }
  }
  // A null argument of a past call (a nullable parameter) on an XML-format template: the Qwen3.5
  // templates write each argument as `value | string`, which @huggingface/jinja refuses for null.
  // Rendered as the text `null` instead - what the model wrote for it - so the history renders
  // and matches the cached tokens. Arguments given as a JSON string (the form JSON-format
  // templates also take) are read into their object for these templates, which iterate the
  // arguments and cannot read a string; a string that is not a JSON object is passed on as it is.
  // Messages without such arguments pass through unchanged.
  const render = (msgs: readonly ChatMessage[], o: Parameters<ChatTokenizer['applyChatTemplate']>[1]): string => {
    const odd = (a: unknown): boolean => typeof a === 'string' || (typeof a === 'object' && a !== null && Object.values(a).includes(null))
    const hasOdd = msgs.some((m) => m.role === 'assistant' && m.tool_calls?.some((c) => odd(c.arguments)))
    if (hasOdd) probeToolTemplate()
    if (!hasOdd || toolFormat !== 'xml') return tk.applyChatTemplate(msgs as ChatMessage[], o)
    const fix = (a: unknown): unknown => {
      if (typeof a === 'string') {
        try {
          const v: unknown = JSON.parse(a)
          if (typeof v !== 'object' || v === null || Array.isArray(v)) return a
          a = v
        } catch {
          return a
        }
      }
      if (typeof a !== 'object' || a === null) return a
      return Object.fromEntries(Object.entries(a).map(([k, v]) => [k, v === null ? 'null' : v]))
    }
    const fixed = msgs.map((m) => (m.role === 'assistant' && m.tool_calls?.length ? { ...m, tool_calls: m.tool_calls.map((c) => ({ ...c, arguments: fix(c.arguments) as Record<string, unknown> })) } : m))
    return tk.applyChatTemplate(fixed, o)
  }
  function prepareTools(tools: ChatTool[], choice: ToolChoice, maxCalls?: number, stopAtMax?: boolean): PreparedTools {
    validateTools(tools, choice)
    if (maxCalls !== undefined) {
      if (!Number.isSafeInteger(maxCalls) || maxCalls < 0) throw new Error(`bitgpu/chat: maxToolCalls must be a non-negative integer (got ${maxCalls})`)
      if (maxCalls === 0 && (typeof choice === 'object' || choice === 'required'))
        throw new Error(`bitgpu/chat: maxToolCalls 0 contradicts toolChoice ${JSON.stringify(choice)} (the reply must call a tool)`)
    }
    probeToolTemplate()
    if (!templateToolsOk) throw new Error("bitgpu/chat: this model's chat template does not support tools")
    const open = tk.tokenToId('<tool_call>')
    const close = tk.tokenToId('</tool_call>')
    if (open === undefined || close === undefined)
      throw new Error('bitgpu/chat: the vocabulary has no <tool_call> marker tokens, so tool calls cannot be enforced')
    return {
      tools,
      forced: typeof choice === 'object' ? choice.name : null,
      ...(choice === 'required' ? { required: true } : {}),
      ...(maxCalls !== undefined ? { maxCalls } : {}),
      ...(maxCalls !== undefined && stopAtMax ? { stopAtMax: true } : {}),
      format: toolFormat,
      ids: { open, close, eos: tk.eosTokenId, thinkOpen: tk.tokenToId('<think>'), thinkClose: tk.tokenToId('</think>') },
    }
  }

  // Serialize chat turns: send/stream/prewarm share the committed-transcript bookkeeping, so
  // overlapping calls queue (the engine additionally serializes its own GPU ops). Once the
  // engine's GPU device is lost, every call rejects with the engine's DeviceLostError at once
  // (engines from 0.29 on; a call already running gets it from the engine call it waits on).
  let chain: Promise<unknown> = Promise.resolve()
  const engineAlive = (): void => (engine as { alive?: () => void }).alive?.()
  const serialize = <Args extends unknown[], R>(fn: (...args: Args) => Promise<R>): ((...args: Args) => Promise<R>) => {
    return (...args: Args) => {
      try {
        engineAlive()
      } catch (e) {
        return Promise.reject(e)
      }
      const run = chain.then(
        () => fn(...args),
        () => fn(...args), // a failed predecessor must not poison the queue
      )
      chain = run.catch(() => undefined)
      return run
    }
  }

  let byteTable: TokenByteTable | null = null // per-token byte lookup, built once, shared by json turns
  // DRY sequence breakers: the ids the tokenizer produces for common structural strings (newlines,
  // punctuation, list markers) - matching across them would penalize legitimate structure (lists,
  // code, JSON). Built once on first DRY-enabled turn.
  let dryBreakerIds: number[] | null = null
  const defaultDryBreakers = (): number[] => {
    if (dryBreakerIds) return dryBreakerIds
    const ids = new Set<number>()
    for (const t of ['\n', '\n\n', ':', ';', ',', '"', "'", '*', '-', '|', '#', '.', '.\n']) for (const id of tk.encode(t)) ids.add(id)
    return (dryBreakerIds = [...ids])
  }

  async function sendImpl(input: ChatMessage[], o: ChatSendOptions = {}): Promise<ChatResult> {
    if (input.length === 0) throw new Error('bitgpu/chat: no messages')
    checkToolResults(input)
    const messages = await lower(input, o.signal)
    const json = o.format !== undefined
    const given = typeof o.format === 'object' ? (o.format.json.schema ?? null) : null
    const schema = given && resolveJsonSchema(given) // $ref inlined, nullable / const / anyOf forms read
    if (schema) validateJsonSchema(schema) // throws on anything outside the enforceable subset
    // a forced or required call with no tools to call: the turn could not keep that promise (it
    // used to run as a plain turn and return prose, silently)
    if ((o.toolChoice === 'required' || (typeof o.toolChoice === 'object' && o.toolChoice !== null)) && !o.tools?.length)
      throw new Error(`bitgpu/chat: toolChoice ${JSON.stringify(o.toolChoice)} needs tools, and none were given`)
    const toolsGiven = o.tools !== undefined && o.tools.length > 0 && o.toolChoice !== 'none'
    if (toolsGiven && json) throw new Error('bitgpu/chat: tools cannot be combined with format (a constrained-JSON reply has no room for tool calls)')
    const prep = toolsGiven ? prepareTools(o.tools as ChatTool[], o.toolChoice ?? 'auto', o.maxToolCalls, o.stopAtMaxToolCalls) : null
    const toolsKey = prep ? JSON.stringify(prep.tools) : null
    // format wins over think (a think block cannot be valid JSON); a FORCED or required tool
    // call also implies think: false (the reply opens with the enforced call).
    const think = !json && prep?.forced == null && !prep?.required && (o.think ?? false)
    const tmplExtra = { reasoningEffort: o.reasoningEffort, preserveThinking: o.preserveThinking }
    // The cache holds the conversation as rendered with the committed turn's template switches; a
    // turn with other switches extends it only if they render the committed messages alike (they
    // only differ where a template uses them, e.g. preserve_thinking on past reasoning).
    const sameRender = (): boolean => {
      if (committed === null || (committedTmpl.reasoningEffort === o.reasoningEffort && committedTmpl.preserveThinking === o.preserveThinking)) return true
      if (!committed.some((m) => m.role === 'assistant')) return true // (a prewarmed system prompt: nothing they act on)
      try {
        const at = (t: typeof committedTmpl): string => render(committed as ChatMessage[], { addGenerationPrompt: false, enableThinking: false, tools: prep?.tools, ...t })
        return at(committedTmpl) === at(tmplExtra)
      } catch {
        return false
      }
    }
    const wantReuse = (o.reuseCache ?? true) && !think && wrap !== null && toolsKey === committedToolsKey && sameRender()
    const userAppend = wantReuse && isCleanAppend(committed, messages)
    const toolAppend = wantReuse && !userAppend && isToolAppend(committed, messages)
    let canReuse = userAppend || toolAppend

    let inputTokenIds: number[]
    let promptMsgs: readonly ChatMessage[] = messages // the messages whose pictures the prompt (or delta) holds
    if (userAppend) {
      promptMsgs = messages.slice(-1)
      const w = wrap as ChatWrap
      const userText = w.trim ? messages[messages.length - 1].content.trim() : messages[messages.length - 1].content
      // Reconstruct exactly what a cold render of [committed..., user] appends after the cached
      // tokens: the previous turn's eos terminator (unless the cache already ends with it), the
      // inter-turn newline, the wrapped user turn, and the generation prompt.
      const deltaStr = `${cacheEndsAtEos ? '' : tk.eosToken}\n${w.userPrefix}${userText}${w.userSuffix}${w.genPrompt}`
      inputTokenIds = tk.encode(deltaStr, false)
    } else if (toolAppend) {
      // The continuation leg of a tool round trip: everything appended after the cached assistant
      // turn is the tool messages plus the generation prompt.
      const toolMsgs = messages.slice((committed as ChatMessage[]).length)
      promptMsgs = toolMsgs
      let deltaStr: string | null = null
      try {
        // Fast path: the tool turns rendered standalone (the template wraps them in a user turn),
        // byte-identical to a cold append for position-independent ChatML templates (e.g. Qwen3).
        deltaStr = `${cacheEndsAtEos ? '' : tk.eosToken}\n` + render(toolMsgs, { addGenerationPrompt: true, enableThinking: false })
      } catch {
        // Some templates render tool turns only in the context of the whole conversation (e.g.
        // Qwen3.5 scans all messages for the user query and raises without one), so a standalone
        // render throws. Reconstruct the delta by diffing the full renders: what a cold render of
        // `messages` adds after the committed prefix. Sound only when the committed render is a
        // byte-prefix of the new one (true here - appending tool results after the last user query
        // leaves every earlier turn's rendering unchanged).
        const tools = prep?.tools
        const fullNew = render(messages, { addGenerationPrompt: true, enableThinking: false, tools, preserveThinking: o.preserveThinking })
        const committedRender = render(committed as ChatMessage[], { addGenerationPrompt: false, enableThinking: false, tools, preserveThinking: o.preserveThinking }).replace(/\n$/, '')
        if (fullNew.startsWith(committedRender)) deltaStr = `${cacheEndsAtEos ? '' : tk.eosToken}` + fullNew.slice(committedRender.length)
      }
      if (deltaStr !== null) {
        inputTokenIds = tk.encode(deltaStr, false)
      } else {
        // Neither reconstruction is valid: full-prefill the conversation (correct, no cache reuse).
        dropCache()
        canReuse = false
        promptMsgs = messages
        inputTokenIds = tk.encode(render(messages, { addGenerationPrompt: true, enableThinking: think, tools: prep?.tools, ...tmplExtra }), false)
      }
    } else {
      dropCache()
      inputTokenIds = tk.encode(render(messages, { addGenerationPrompt: true, enableThinking: think, tools: prep?.tools, ...tmplExtra }), false)
    }

    const expanded = expand(inputTokenIds, promptMsgs)
    inputTokenIds = expanded.ids

    const decoder: DecoderStream = tk.createDecoderStream(true)
    const splitter = new ThinkSplitter('<think>', '</think>', think && thinkPreopened)
    // Stop sequences scan the VISIBLE channel; on a match the engine is aborted via an internal
    // signal (a few overrun tokens may generate before the per-step abort check lands - the text
    // is cut exactly, and the cache is dropped afterwards so the overrun can never be reused).
    const stopList = o.stopSequences?.filter((st) => st !== '') ?? [] // an empty stop string would match at once: ignored
    const stops = stopList.length ? new StopScanner(stopList) : null
    const stopCtl = stops ? new AbortController() : null
    const signal = stopCtl ? (o.signal ? AbortSignal.any([o.signal, stopCtl.signal]) : stopCtl.signal) : o.signal
    let text = ''
    let thinkText = ''
    // Tool-call blocks route to their own channel (never the visible reply), each completed
    // block parsing into a ToolCall as it closes.
    const toolSplit = prep ? new ToolCallSplitter() : null
    const toolCalls: ToolCall[] = []
    const pushBlock = (block: string): void => {
      const call = prep?.format === 'xml' ? parseToolCallXml(block, prep.tools) : parseToolCall(block)
      toolCalls.push(call)
      if (call.name) o.onToolCall?.(call)
    }
    const emitVisible = (vis: string): void => {
      if (!vis) return
      const visible = stops ? stops.push(vis) : vis
      if (visible) {
        text += visible
        o.onText?.(visible)
      }
      if (stops?.matched) stopCtl?.abort()
    }
    const emit = (chunk: { text: string; think: string }): void => {
      if (chunk.text) {
        if (toolSplit) {
          const r = toolSplit.push(chunk.text)
          for (const b of r.blocks) pushBlock(b)
          emitVisible(r.text)
        } else emitVisible(chunk.text)
      }
      if (chunk.think) {
        thinkText += chunk.think
        o.onThink?.(chunk.think)
      }
    }

    const maxTokens = o.maxTokens ?? (think ? 1024 : 512)
    const epoch0 = resetEpoch
    // format:'json' - the candidate filter permits only tokens that keep the text a valid JSON
    // prefix; once the root value completes it permits only eos, so generation ends naturally
    // through the normal stop path. advance() moves the real machine on each emitted token.
    const jf = json ? makeJsonFilter((byteTable ??= new TokenByteTable(tk)), tk.eosTokenId, schema) : null
    // Tool turns: free text until <tool_call> opens, then the body grammar (declared names +
    // per-tool schema) until </tool_call>; a forced choice pins the whole reply to one call.
    const tf = prep ? makeToolFilter((byteTable ??= new TokenByteTable(tk)), prep, think && thinkPreopened) : null
    // thinkBudget: once the budget is spent inside <think>, the ONLY permitted candidate is
    // </think> (the engine's constrained pick walks the full vocab when it is outside the top-K),
    // then generation continues unconstrained into the visible reply.
    // thinkEarlyStop defaults = the measured-best adaptive point on the real Bonsai-27B (Modal
    // A100 calibration, tools/eval-thinkstop-modal.py: 75% acc @ 244 avg think tokens vs 67% @ 899
    // unbounded). NOTE the same eval found a plain thinkBudget of 128-256 SCORED HIGHER (83%) on
    // that uniformly-easy set - reach for the hard cap first; the adaptive stop is for mixed-
    // difficulty workloads where one cap can't fit every question.
    const tes = o.thinkEarlyStop ? { gap: 6, window: 16, minTokens: 64, ...(o.thinkEarlyStop === true ? {} : o.thinkEarlyStop) } : null
    const tb =
      think && (o.thinkBudget != null || tes) && tk.tokenToId('</think>') != null
        ? new ThinkBudget(tk.tokenToId('<think>'), tk.tokenToId('</think>'), Math.max(0, o.thinkBudget ?? Infinity), thinkPreopened, tes)
        : null
    // the tokens the cache already holds, which this turn's input extends
    const priorTokens = canReuse ? (engineTokens() ?? cachedTokens) : 0
    let result: GenerateResult
    try {
      result = await engine.generate(inputTokenIds, {
        maxTokens,
        temperature: o.temperature,
        topK: o.topK,
        topP: o.topP,
        minP: o.minP,
        repetitionPenalty: o.repetitionPenalty,
        presencePenalty: o.presencePenalty,
        penaltyLastN: o.penaltyLastN,
        dryMultiplier: o.dryMultiplier,
        dryBase: o.dryBase,
        dryAllowedLength: o.dryAllowedLength,
        dryRange: o.dryRange,
        dryBreakers: (o.dryMultiplier ?? 0) > 0 ? (o.dryBreakers ?? defaultDryBreakers()) : undefined,
        topNSigma: o.topNSigma,
        noRepeatNgramSize: o.noRepeatNgramSize,
        seed: o.seed,
        logprobs: o.logprobs,
        promptLookup: json || prep ? false : o.promptLookup,
        stopTokens: [tk.eosTokenId, ...(o.stopTokens ?? [])],
        reuseCache: canReuse,
        // not extending the cache: the whole rendered prompt, of which the engine keeps what its
        // cache still holds exactly (an engine without reusePrefix prefills it all, as before)
        ...(canReuse ? {} : { reusePrefix: true }),
        embeds: expanded.embeds,
        signal,
        candidateFilter:
          jf || tf || tb
            ? (ids, vals) => {
                tb?.observe(vals)
                const forced = tb?.force()
                if (forced != null) return [forced]
                return jf ? jf.filter(ids) : tf ? tf.filter(ids) : Array.from(ids)
              }
            : undefined,
        onToken: (id) => {
          tb?.advance(id)
          jf?.advance(id)
          tf?.advance(id)
          emit(splitter.push(decoder.push(id)))
        },
      })
    } catch (err) {
      if (/maxSeqLen/.test(String((err as Error | undefined)?.message))) {
        // Thrown BEFORE the engine mutates any state, so the cache is still valid. Offer the
        // app one shot at recovery: onOverflow returns a trimmed transcript to retry with.
        if (o.onOverflow) {
          // the whole prompt: the cached tokens and this turn's input (on a reuse turn the input
          // is only the delta)
          const trimmed = o.onOverflow({ promptTokenCount: priorTokens + inputTokenIds.length, maxSeqLen: engine.capabilities.maxSeqLen })
          if (trimmed && trimmed.length > 0) {
            dropCache() // the trimmed transcript is a different conversation; start clean
            return await sendImpl(trimmed, { ...o, onOverflow: undefined, reuseCache: false })
          }
        }
      } else dropCache() // every other failure leaves the KV state unknown
      throw err
    }
    const contextTokens = engineTokens() ?? priorTokens + inputTokenIds.length + result.tokens.length
    emit(splitter.push(decoder.flush()))
    emit(splitter.flush())
    if (toolSplit) {
      const fr = toolSplit.flush()
      for (const b of fr.blocks) pushBlock(b)
      if (fr.partial !== null) pushBlock(fr.partial) // maxTokens cut a block: parses to name '' + raw
      emitVisible(fr.text)
    }
    // A stop string's held-back prefix is reply text when the reply ended (eos, maxTokens, abort)
    // without completing it; after a match there is nothing held.
    if (stops && !stops.matched) {
      const rest = stops.flush()
      if (rest) {
        text += rest
        o.onText?.(rest)
      }
    }

    // ── cache bookkeeping ──
    const aborted = o.signal?.aborted ?? false
    const callsClean = toolCalls.every((c) => c.name !== '')
    if (aborted || stops?.matched) {
      dropCache() // barge-in, or a stop-sequence cut (the cache holds a token overrun past it)
    } else if (think) {
      dropCache() // the cached tokens contain reasoning the stripped reply won't reproduce
    } else if (wrap !== null && (text.trim() || toolCalls.length > 0) && callsClean && resetEpoch === epoch0) {
      const assistant: ChatMessage = { role: 'assistant', content: text }
      if (toolCalls.length) assistant.tool_calls = toolCalls.map((c) => ({ name: c.name, arguments: c.arguments }))
      committed = [...messages.map(keep), assistant]
      committedToolsKey = toolsKey
      committedTmpl = tmplExtra
      cacheEndsAtEos = false // the engine stopped AT eos without recording it
      cachedTokens = contextTokens
    } else {
      dropCache() // empty reply, a truncated tool call, a non-ChatML template, or a reset() raced this turn
    }

    return {
      text,
      thinkText,
      toolCalls,
      tokens: result.tokens,
      inputTokenIds,
      finishReason:
        aborted ? 'abort'
        : stops?.matched ? 'stop'
        : result.tokens.length >= maxTokens ? 'length'
        : toolCalls.length > 0 ? 'tool_calls'
        : 'stop',
      reusedCache: canReuse,
      ...(typeof result.reusedTokens === 'number' ? { reusedTokens: result.reusedTokens } : {}),
      contextTokens,
      ...(result.logprobs ? { logprobs: result.logprobs } : {}),
      prefillMs: result.prefillMs,
      decodeMs: result.decodeMs,
      tokensPerSecond: result.tokensPerSecond,
    }
  }

  const send = serialize(sendImpl)

  async function prewarmImpl(input: ChatMessage[], opts: { tools?: ChatTool[] } = {}): Promise<void> {
    if (wrap === null) return // no ChatML wrappers -> reuse is disabled anyway, nothing to warm
    const messages = await lower(input)
    const prep = opts.tools?.length ? prepareTools(opts.tools, 'auto') : null
    // Render WITHOUT the generation prompt and drop the trailing newline so the cache ends exactly
    // at the eos token; the standard reuse delta (which begins with "\n") then reconstructs the
    // next prompt token-for-token.
    const tmpl = { addGenerationPrompt: false, enableThinking: false, tools: prep?.tools }
    let str: string
    try {
      str = render(messages, tmpl).replace(/\n$/, '')
    } catch (e) {
      // Templates that refuse a conversation without a user query (Qwen3.5: "No user query found
      // in messages") cannot render a system-only prefix (0.30.4 threw here). Render it with a
      // user turn after it instead, twice with different text, and keep what comes before that
      // turn: the part every first turn starts with. Sound only when both renders agree on it
      // and it ends at the eos token, as the reuse delta of the next turn assumes.
      const w = wrap
      const before = (q: string): string | null => {
        try {
          const s = render([...messages, { role: 'user', content: q }], tmpl)
          const turn = `${w.userPrefix}${q}${w.userSuffix}` // (neither text has whitespace to trim)
          return s.endsWith(turn) ? s.slice(0, s.length - turn.length) : null
        } catch {
          return null
        }
      }
      const a = before('BITGPUSENTINEL'), b = before('A different first question?')
      if (a === null || a !== b || !a.endsWith(`${tk.eosToken}\n`)) throw e
      str = a.slice(0, -1)
    }
    const { ids: toks, embeds } = expand(tk.encode(str, false), messages)
    const epoch0 = resetEpoch
    try {
      await engine.prefill(toks, embeds ? { embeds } : undefined)
    } catch (e) {
      // the engine cleared its history before the prefill failed: the committed conversation is
      // no longer in the cache, so a later turn must not be sent as a delta onto it
      dropCache()
      throw e
    }
    if (resetEpoch !== epoch0) return // a reset() landed mid-prefill: stay forgotten
    committed = messages.map(keep)
    committedToolsKey = prep ? JSON.stringify(prep.tools) : null
    committedTmpl = {}
    prewarmLen = toks.length // the shared prefix delta snapshots exclude
    cacheEndsAtEos = true
    cachedTokens = toks.length
  }

  return {
    send,
    // the onText callback pumped into an async generator; leaving it early aborts the turn
    stream: (messages: ChatMessage[], options: ChatSendOptions = {}): AsyncGenerator<string, ChatResult> => streamOf(send, messages, options),
    prewarm: serialize(prewarmImpl),
    countTokens: (messages: ChatMessage[], opts?: { addGenerationPrompt?: boolean; think?: boolean; tools?: ChatTool[]; reasoningEffort?: ReasoningEffort; preserveThinking?: boolean; imageTokens?: number }): number => {
      // a picture counts its image tokens (the template's single placeholder stands for all of
      // them): exactly once encoded; before, what the encoder plans for its size, or imageTokens
      const fallback = opts?.imageTokens
      if (fallback !== undefined && !(Number.isSafeInteger(fallback) && fallback >= 1)) throw new RangeError(`bitgpu/chat: countTokens imageTokens must be a positive integer (got ${fallback})`)
      let extra = 0
      for (const m of messages)
        if (typeof m.content !== 'string')
          for (const part of m.content)
            if (part.type === 'image') {
              const img = knownImage(part.image)
              const n = img ? img.grid[0] * img.grid[1] : (plannedTokens(part.image) ?? fallback)
              if (n === undefined)
                throw new Error("bitgpu/chat: countTokens cannot count a picture that is not encoded yet: its size cannot be read without decoding it (a Blob or File, an <img> not loaded yet) or the chat's encoder has no plan(); pass imageTokens, or pictures that are already encoded (sent once, or vision.encode results)")
              extra += n - 1
            }
      return extra + tk.encode(render(messages, { addGenerationPrompt: opts?.addGenerationPrompt ?? true, enableThinking: opts?.think ?? false, tools: opts?.tools, reasoningEffort: opts?.reasoningEffort, preserveThinking: opts?.preserveThinking }), false).length
    },
    reset: (): void => {
      // Synchronous like engine.resetCache(); a turn in flight sees the epoch bump and will not
      // commit, so the next turn starts from the cleared transcript (a clean full prefill).
      engineAlive()
      resetEpoch++
      dropCache()
    },
    // Messages are deep-copied through JSON (they are JSON-safe by construction - the template
    // renders them) so a caller mutating its message objects cannot corrupt a saved snapshot.
    save: serialize(async (opts?: { delta?: boolean }): Promise<ChatSnapshot | null> => {
      if (committed === null) return null
      // delta: snapshot only the KV after the shared prewarmed prefix (restore into a chat freshly
      // prewarmed with the same system messages + tools). Drops the redundant prefix per snapshot.
      if (opts?.delta && prewarmLen <= 0)
        throw new Error('bitgpu/chat: save({ delta: true }) needs a prewarm() first (no shared prefix to exclude)')
      const eng = await engine.saveCache(opts?.delta ? { from: prewarmLen - 1 } : undefined)
      if (!eng) return null
      return {
        version: 1,
        engine: eng,
        committed: JSON.parse(JSON.stringify(committed)) as ChatMessage[],
        cacheEndsAtEos,
        toolsKey: committedToolsKey,
        ...(committed.some((m) => imgsOf.has(m)) ? { images: committed.map((m) => (imgsOf.get(m) ?? NO_IMAGES).map((g) => ({ rows: g.rows, grid: [g.grid[0], g.grid[1]] as [number, number] }))) } : {}),
      }
    }),
    restore: serialize(async (snap: ChatSnapshot): Promise<void> => {
      if (!snap || snap.version !== 1) throw new Error('bitgpu/chat: unsupported chat snapshot version')
      if (!Array.isArray(snap.committed) || snap.committed.length === 0) throw new Error('bitgpu/chat: chat snapshot holds no committed transcript')
      // Everything the chat takes from the snapshot is read, checked and copied BEFORE the engine
      // is touched: a snapshot refused here leaves the current conversation as it was, and one
      // that passes cannot leave the engine restored under the old transcript.
      const msgs = JSON.parse(JSON.stringify(snap.committed)) as ChatMessage[]
      const imgs = snap.images
      const isImg = (g: unknown): g is ChatImage => {
        const x = g as ChatImage
        return typeof g === 'object' && g !== null && x.rows instanceof Float32Array && Array.isArray(x.grid) && x.grid.length === 2 && x.grid.every((v) => Number.isSafeInteger(v) && v > 0) && x.rows.length % (x.grid[0] * x.grid[1]) === 0
      }
      if (imgs !== undefined && (!Array.isArray(imgs) || !imgs.every((l) => Array.isArray(l) && l.every(isImg))))
        throw new Error('bitgpu/chat: chat snapshot images must be one list of encoded pictures ({ rows: Float32Array, grid: [columns, lines] }) per committed message')
      const kept = imgs?.map((l) => l.map((g) => ({ rows: g.rows.slice(), grid: [g.grid[0], g.grid[1]] as [number, number] })))
      const toolsKey = snap.toolsKey ?? null
      const endsAtEos = !!snap.cacheEndsAtEos
      const eng = snap.engine
      const delta = !!eng?.base
      const held = eng?.version === 2 && eng.roll ? eng.roll.cacheLen + 1 : Array.isArray(eng?.ids) ? eng.ids.length : 0
      // A DELTA snapshot (snap.engine.base) restores onto the current prewarm: engine.restoreCache
      // validates the cache is exactly at that prefix (prewarm() the same system+tools first) and
      // throws otherwise. Keep prewarmLen from that prewarm so a re-save stays a delta; a full
      // snapshot replaces the whole cache, so there is no shared prefix afterward.
      await engine.restoreCache(eng) // validates model + kvCache mode + delta prefix
      resetEpoch++ // same hazard as reset(): a raced turn must not commit over the restored state
      committed = msgs
      kept?.forEach((l, i) => void (l.length && msgs[i] && imgsOf.set(msgs[i], l)))
      committedToolsKey = toolsKey
      committedTmpl = {}
      cacheEndsAtEos = endsAtEos
      cachedTokens = engineTokens() ?? held
      if (!delta) prewarmLen = 0
    }),
    eosTokenId: tk.eosTokenId,
    tokenizer: tk,
  }
}
