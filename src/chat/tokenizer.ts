/*!
 * bitgpu/chat bundles @huggingface/tokenizers and @huggingface/jinja (Apache-2.0,
 * (c) Hugging Face) at build time so the published package stays dependency-free.
 * See THIRD_PARTY_LICENSES.md in the package root.
 */
// Tokenizer + chat-template layer: wraps the canonical HF tokenizer (@huggingface/tokenizers,
// the same byte-level BPE transformers.js uses) and the canonical template engine
// (@huggingface/jinja). The engine itself stays tokenizer-free (token ids in, ids out); this
// module is the text boundary, verified byte-exact against transformers.js (scripts/verify-chat.ts).
import { Tokenizer } from '@huggingface/tokenizers'
import { Template } from '@huggingface/jinja'

/** An encoded picture: what `bitgpu/vision`'s `encode` returns (rows of the model's hidden
 *  width, one per image token, on a `[columns, lines]` grid). */
export interface ChatImage {
  rows: Float32Array
  grid: [number, number]
}
/** One piece of a message that mixes text and pictures. An image is either already encoded
 *  ({@link ChatImage}) or any source the chat's `vision` encoder accepts (a Blob, an
 *  ImageBitmap, a canvas, an <img>, raw pixels); a source is encoded once and remembered by
 *  object identity, so pass the same object on later turns. */
export type ChatContentPart = { type: 'text'; text: string } | { type: 'image'; image: unknown }

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool' | (string & {})
  /** Text, or text and pictures in order (pictures need a model with a vision file and
   *  `createChat(engine, { vision })`). */
  content: string | ChatContentPart[]
  /** Tool calls made on a past assistant turn (the template renders them back as <tool_call>
   *  blocks). Feed a turn's calls back verbatim from {@link ChatResult.toolCalls} when
   *  continuing a tool round trip; a `tool` role message then carries each result. */
  tool_calls?: { name: string; arguments: Record<string, unknown> | string }[]
  /** The reasoning of a past assistant turn ({@link ChatResult.thinkText}). Templates that keep
   *  reasoning in the history (see `preserveThinking`) render it back inside the turn's think
   *  block; other templates ignore it. */
  reasoning_content?: string
}

/** Reasoning effort levels of templates that take one (Ternary-Bonsai-2 27B / 2.5 27B). */
export type ReasoningEffort = 'low' | 'medium' | 'xhigh'

/** Template variables beyond the message list. */
export interface TemplateOptions {
  addGenerationPrompt?: boolean
  enableThinking?: boolean
  tools?: readonly unknown[]
  /** `reasoning_effort`: passed only when set, so the template's own default applies otherwise. */
  reasoningEffort?: ReasoningEffort
  /** `preserve_thinking`: passed only when set. */
  preserveThinking?: boolean
}

/** Incremental decoder for streaming generation: feed token ids as they arrive, get the newly
 *  stable visible text each step. Re-decodes the running sequence and emits the delta, holding
 *  back a trailing incomplete multi-byte character (which byte-level BPE decodes as U+FFFD)
 *  until its remaining tokens arrive. */
export interface DecoderStream {
  push(tokenId: number): string
  flush(): string
}

const tokenString = (v: unknown): string | null =>
  typeof v === 'string' ? v : ((v as { content?: string } | null | undefined)?.content ?? null)

export class ChatTokenizer {
  private readonly tok: Tokenizer
  private readonly template: Template | null
  private readonly templateContext: Record<string, unknown>
  /** End-of-sequence token id (e.g. <|im_end|> for Qwen3-family models). */
  readonly eosTokenId: number
  /** The eos token's string form (used to reconstruct the template's turn terminator). */
  readonly eosToken: string

  constructor(tokenizerJson: unknown, tokenizerConfig: Record<string, unknown>) {
    this.tok = new Tokenizer(tokenizerJson as never, tokenizerConfig as never)
    const tmpl = tokenizerConfig['chat_template']
    this.template = typeof tmpl === 'string' ? new Template(tmpl) : null
    // transformers.js exposes the special tokens to the template context; templates that
    // reference bos_token/eos_token render identically with these present.
    this.templateContext = {}
    for (const k of ['bos_token', 'eos_token', 'pad_token', 'unk_token']) {
      const s = tokenString(tokenizerConfig[k])
      if (s !== null) this.templateContext[k] = s
    }
    const eosStr = tokenString(tokenizerConfig['eos_token'])
    const eosId = eosStr !== null ? this.tok.token_to_id(eosStr) : undefined
    if (eosStr === null || eosId === undefined)
      throw new Error('bitgpu/chat: tokenizer_config.json has no resolvable eos_token (needed to stop generation and to reconstruct cached turns)')
    this.eosToken = eosStr
    this.eosTokenId = eosId
  }

  /** Encode text to token ids. `addSpecialTokens` defaults to false: the chat template already
   *  inserts the control tokens, so prompt/delta encoding must not add more. */
  encode(text: string, addSpecialTokens = false): number[] {
    return Array.from(this.tok.encode(text, { add_special_tokens: addSpecialTokens }).ids, Number)
  }

  /** Decode token ids to text. `skipSpecialTokens` defaults to true (never surface control tokens). */
  decode(ids: number[], skipSpecialTokens = true): string {
    if (ids.length === 0) return '' // decode([]) throws in @huggingface/tokenizers
    return this.tok.decode(ids, { skip_special_tokens: skipSpecialTokens })
  }

  /** The raw vocab string for a token id (byte-alias space for byte-level BPE). */
  idToToken(id: number): string | undefined {
    return this.tok.id_to_token(id)
  }

  /** The id of an exact vocab token (e.g. the <tool_call> marker); undefined when absent. */
  tokenToId(token: string): number | undefined {
    return this.tok.token_to_id(token)
  }

  /** Ids of all added tokens (ChatML markers, <think>, etc.) - never plain content. */
  addedTokenIds(): Set<number> {
    return new Set(this.tok.get_added_tokens_decoder().keys())
  }

  get hasChatTemplate(): boolean {
    return this.template !== null
  }

  /** Render a message list to a prompt string via the model's own Jinja chat template
   *  (matches transformers.js apply_chat_template byte-exactly). `tools` is passed to the
   *  template verbatim (Qwen-family templates serialize each entry into the system block). */
  applyChatTemplate(messages: ChatMessage[], opts: TemplateOptions = {}): string {
    if (!this.template) throw new Error('bitgpu/chat: the model has no chat_template in tokenizer_config.json')
    return this.template.render({
      ...this.templateContext,
      messages,
      tools: opts.tools ?? null,
      add_generation_prompt: opts.addGenerationPrompt ?? true,
      enable_thinking: opts.enableThinking ?? false,
      // left undefined unless asked for: templates test `is undefined` to pick their default
      ...(opts.reasoningEffort !== undefined ? { reasoning_effort: opts.reasoningEffort } : {}),
      ...(opts.preserveThinking !== undefined ? { preserve_thinking: opts.preserveThinking } : {}),
    })
  }

  createDecoderStream(skipSpecialTokens = true): DecoderStream {
    const ids: number[] = []
    let emitted = 0
    const decodeAll = (): string => this.tok.decode(ids, { skip_special_tokens: skipSpecialTokens })
    return {
      push: (tokenId: number): string => {
        ids.push(tokenId)
        const text = decodeAll()
        let safe = text.length
        while (safe > emitted && text.charCodeAt(safe - 1) === 0xfffd) safe-- // hold back an incomplete trailing char
        const out = text.slice(emitted, safe)
        // Never back: a decoder that rewrites text across tokens can shorten the decoded text,
        // and moving `emitted` back would emit the regrown part a second time.
        emitted = Math.max(emitted, safe)
        return out
      },
      flush: (): string => {
        if (ids.length === 0) return '' // an aborted turn can flush before its first token
        const text = decodeAll()
        const out = text.slice(emitted)
        emitted = Math.max(emitted, text.length)
        return out
      },
    }
  }
}
