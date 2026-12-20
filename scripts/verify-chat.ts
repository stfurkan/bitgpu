// Verification for bitgpu/chat (Node, no GPU).
//
//   npm run test:chat
//
// Three tiers:
//  (A) ThinkSplitter stream logic - pure, always runs.
//  (B) Chat orchestration against a MOCK engine with a hermetic byte-level tokenizer and a
//      ChatML template - always runs (this is what CI covers): template wrap derivation,
//      reuse-delta token exactness, eos re-insertion, cache bookkeeping, reset() race,
//      finishReason, stream()==send().
//  (C) Parity vs @huggingface/transformers (AutoTokenizer.apply_chat_template + encode) using a
//      REAL staged model's tokenizer files (examples/model-<tag>) - auto-skips when not staged, runs
//      as part of the local release ritual alongside the GPU gate.
// Later sections: (D)-(F) JSON mode, schemas and tools, (G) thinkBudget, (K) audit regressions,
// (L) the Ternary-Bonsai-2 templates, (M) pictures, (N) $ref / nullable / const / anyOf schemas,
// (O) several tool calls per turn, toolChoice 'required', maxToolCalls, results per call,
// nullable and $ref tool parameters.
import { readFileSync, existsSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { BONSAI2_SAMPLING, BONSAI_27B_SAMPLING, createChat, ChatTokenizer, StopScanner, ThinkSplitter, ThinkBudget, ToolBodyMachine, ToolBodyMachineXml, ToolCallSplitter, parseToolCall, parseToolCallXml, validateTools, type Chat, type ChatMessage, type ChatResult, type ChatSendOptions, type ChatTool } from '../src/chat/index'
import { JsonMachine, TokenByteTable, validateJsonSchema, type JsonSchema } from '../src/chat/json'
import type { Engine, GenerateOptions, GenerateResult } from '../src/types'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? `  ${detail}` : ''}`)
  if (!ok) failures++
}

// ── (A) ThinkSplitter ────────────────────────────────────────────────────────
console.log('(A) ThinkSplitter stream logic')
{
  const feed = (chunks: string[]): { text: string; think: string } => {
    const sp = new ThinkSplitter()
    let text = ''
    let think = ''
    for (const c of chunks) {
      const r = sp.push(c)
      text += r.text
      think += r.think
    }
    const f = sp.flush()
    return { text: text + f.text, think: think + f.think }
  }
  let r = feed(['hello ', '<think>hidden</think>', 'world'])
  check('plain tags', r.text === 'hello world' && r.think === 'hidden', JSON.stringify(r))
  r = feed(['a<th', 'ink>b</th', 'ink>c'])
  check('tags straddling chunks', r.text === 'ac' && r.think === 'b', JSON.stringify(r))
  r = feed(['<', 't', 'h', 'i', 'n', 'k', '>', 'x', '<', '/', 't', 'h', 'i', 'n', 'k', '>', 'y'])
  check('single-char chunks', r.text === 'y' && r.think === 'x', JSON.stringify(r))
  r = feed(['before<think>never closed'])
  check('unterminated think flushes to think channel', r.text === 'before' && r.think === 'never closed', JSON.stringify(r))
  r = feed(['no tags < here > at all'])
  check('angle brackets that are not tags', r.text === 'no tags < here > at all' && r.think === '', JSON.stringify(r))
  r = feed(['a<thin'])
  check('trailing partial open tag flushes as text', r.text === 'a<thin' && r.think === '', JSON.stringify(r))
  r = feed(['<think>a</think>mid<think>b</think>end'])
  check('two think blocks', r.text === 'midend' && r.think === 'ab', JSON.stringify(r))
  // startInside: templates whose generation prompt PRE-OPENS <think> (Qwen3.5 thinking mode) leave
  // the opening tag in the prompt, so the generated stream begins inside the block.
  {
    const sp = new ThinkSplitter('<think>', '</think>', true)
    const a = sp.push('reasoning</think>the reply')
    const f = sp.flush()
    check('startInside: pre-opened reasoning routes to think, reply stays visible', a.think === 'reasoning' && a.text + f.text === 'the reply', JSON.stringify(a))
  }
}

// ── (B) orchestration: hermetic byte-level tokenizer + ChatML template + mock engine ─────────
console.log('(B) chat orchestration (mock engine, hermetic tokenizer)')

// GPT-2 bytes_to_unicode: the printable alias for every byte, the exact alphabet byte-level
// BPE vocabularies use.
function bytesToUnicode(): Map<number, string> {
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
  return new Map(bs.map((b, i) => [b, String.fromCharCode(cs[i])]))
}

// Mirrors the Qwen3 template's structure: an optional <tools> system block, per-message tool_calls
// rendering, tool-role messages wrapped as <tool_response> user turns, ChatML everywhere else.
const CHATML_TEMPLATE = [
  "{%- if tools %}{{ '<|im_start|>system\\n<tools>' }}{%- for tool in tools %}{{ '\\n' }}{{ tool | tojson }}{%- endfor %}",
  "{{ '\\n</tools>\\nWrap each call in <tool_call></tool_call> tags.<|im_end|>\\n' }}{%- endif %}",
  "{%- for message in messages %}",
  "{%- if message.role == 'tool' %}{{ '<|im_start|>user\\n<tool_response>\\n' + message.content + '\\n</tool_response><|im_end|>\\n' }}",
  "{%- else %}{{ '<|im_start|>' + message.role + '\\n' + message.content }}",
  "{%- if message.tool_calls %}{%- for tc in message.tool_calls %}{{ '\\n<tool_call>\\n{\"name\": \"' + tc.name + '\", \"arguments\": ' }}{{ tc.arguments | tojson }}{{ '}\\n</tool_call>' }}{%- endfor %}{%- endif %}",
  "{{ '<|im_end|>' + '\\n' }}{%- endif %}{%- endfor %}",
  "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
].join('')

// Mirrors the Qwen3.5 template's POSITION-DEPENDENT structure: a reverse scan for the last real
// user query (raising when there is none, so tool turns cannot be rendered standalone) and a
// think block gated by last_query_index. Exercises the tool-append delta's full-render-diff
// fallback (a standalone render throws; the delta must be reconstructed from the whole conversation).
const QWEN35_TEMPLATE = [
  "{%- if tools %}{{ '<|im_start|>system\\n<tools>' }}{%- for tool in tools %}{{ '\\n' }}{{ tool | tojson }}{%- endfor %}{{ '\\n</tools>\\nWrap each call in <tool_call></tool_call> tags.<|im_end|>\\n' }}{%- endif %}",
  "{%- set ns = namespace(multi_step_tool=true, last_query_index=(messages|length - 1)) %}",
  "{%- for message in messages[::-1] %}{%- set index = (messages|length - 1) - loop.index0 %}",
  "{%- if ns.multi_step_tool and message.role == 'user' and not message.content.startswith('<tool_response>') %}{%- set ns.multi_step_tool = false %}{%- set ns.last_query_index = index %}{%- endif %}{%- endfor %}",
  "{%- if ns.multi_step_tool %}{{ raise_exception('No user query found in messages.') }}{%- endif %}",
  "{%- for message in messages %}",
  "{%- if message.role == 'tool' %}{{ '<|im_start|>user\\n<tool_response>\\n' + message.content + '\\n</tool_response><|im_end|>\\n' }}",
  "{%- elif message.role == 'assistant' %}",
  "{%- if loop.index0 > ns.last_query_index %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + message.content }}{%- else %}{{ '<|im_start|>assistant\\n' + message.content }}{%- endif %}",
  "{%- if message.tool_calls %}{%- for tc in message.tool_calls %}{{ '\\n<tool_call>\\n{\"name\": \"' + tc.name + '\", \"arguments\": ' }}{{ tc.arguments | tojson }}{{ '}\\n</tool_call>' }}{%- endfor %}{%- endif %}{{ '<|im_end|>\\n' }}",
  "{%- else %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endif %}{%- endfor %}",
  "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
].join('')

// The Qwen3.5 XML tool protocol: tool declarations + a <function=…><parameter=…> call format in the
// system block (so bitgpu detects format:'xml'), and assistant tool_calls rendered as XML. Exercises
// ToolBodyMachineXml + parseToolCallXml end to end.
const QWEN35_XML_TEMPLATE = [
  "{%- if tools %}{{ '<|im_start|>system\\n<tools>' }}{%- for tool in tools %}{{ '\\n' }}{{ tool | tojson }}{%- endfor %}{{ '\\n</tools>\\nCall format: <tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call><|im_end|>\\n' }}{%- endif %}",
  "{%- for message in messages %}",
  "{%- if message.role == 'tool' %}{{ '<|im_start|>user\\n<tool_response>\\n' + message.content + '\\n</tool_response><|im_end|>\\n' }}",
  "{%- elif message.role == 'assistant' %}{{ '<|im_start|>assistant\\n' + message.content }}",
  "{%- if message.tool_calls %}{%- for tc in message.tool_calls %}{{ '\\n<tool_call>\\n<function=' + tc.name + '>\\n' }}{%- for k, v in tc.arguments|items %}{{ '<parameter=' + k + '>\\n' }}{{ v if v is string else (v | tojson) }}{{ '\\n</parameter>\\n' }}{%- endfor %}{{ '</function>\\n</tool_call>' }}{%- endfor %}{%- endif %}{{ '<|im_end|>\\n' }}",
  "{%- else %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endif %}{%- endfor %}",
  "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}",
].join('')

function miniTokenizer(template: string = CHATML_TEMPLATE): { json: unknown; config: Record<string, unknown> } {
  const b2u = bytesToUnicode()
  const vocab: Record<string, number> = {}
  for (const [, ch] of b2u) if (!(ch in vocab)) vocab[ch] = Object.keys(vocab).length
  // Specialness mirrors the real Qwen3 tokenizer: the ChatML markers are special (stripped from
  // decoded text) while <think>/</think> are NOT (they reach the decoder stream, where the
  // ThinkSplitter routes them - exactly how the real model behaves).
  const specials = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<|endoftext|>', '<|vision_start|>', '<|vision_end|>', '<|image_pad|>']
  const added = specials.map((content, i) => ({
    id: 256 + i,
    content,
    single_word: false,
    lstrip: false,
    rstrip: false,
    normalized: false,
    special: content.startsWith('<|'),
  }))
  return {
    json: {
      version: '1.0',
      truncation: null,
      padding: null,
      added_tokens: added,
      normalizer: null,
      pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
      post_processor: null,
      decoder: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
      model: { type: 'BPE', dropout: null, unk_token: null, continuing_subword_prefix: null, end_of_word_suffix: null, fuse_unk: false, byte_fallback: false, vocab, merges: [] },
    },
    config: {
      chat_template: template,
      eos_token: '<|im_end|>',
      model_max_length: 32768,
    },
  }
}

/** Mock engine: records every call; "generates" a scripted token-id reply per turn. */
function mockEngine(tk: ChatTokenizer): Engine & {
  calls: Array<{ ids: number[]; reuse: boolean; prefix?: boolean }>
  prefills: number[][]
  resets: number
  script: (replies: string[]) => void
} {
  const calls: Array<{ ids: number[]; reuse: boolean; prefix?: boolean }> = []
  const prefills: number[][] = []
  let queue: number[][] = []
  const m = {
    calls,
    prefills,
    resets: 0,
    script(replies: string[]): void {
      queue = replies.map((r) => tk.encode(r, false))
    },
    async generate(ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
      calls.push({ ids: [...ids], reuse: o.reuseCache ?? false, ...(o.reusePrefix ? { prefix: true } : {}) })
      const reply = queue.shift() ?? []
      const emitted: number[] = []
      for (const t of reply) {
        if (emitted.length >= (o.maxTokens ?? 256)) break
        if (o.signal?.aborted) break
        emitted.push(t)
        o.onToken?.(t)
      }
      const rep = (m as { report?: (ids: number[], o: GenerateOptions) => number }).report
      return { tokens: emitted, prefillMs: 1, decodeMs: 1, tokensPerSecond: emitted.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 }, ...(rep ? { reusedTokens: rep(ids, o) } : {}) }
    },
    async prefill(ids: number[]): Promise<{ prefillMs: number }> {
      prefills.push([...ids])
      return { prefillMs: 1 }
    },
    resetCache(): void {
      m.resets++
    },
    // Minimal snapshot stubs: chat.save()/restore() only need an opaque engine snapshot to
    // round-trip; the real GPU readback path is covered by the browser gate.
    async saveCache() {
      return { version: 1 as const, kvCache: 'f32' as const, model: { layers: 1, kvHeads: 1, headDim: 32, hidden: 32, vocab: 300 }, ids: [1], data: new ArrayBuffer(0) }
    },
    async restoreCache(): Promise<void> {},
    capabilities: { maxSeqLen: 128 },
  }
  return m as never
}

await (async () => {
  const { json, config } = miniTokenizer()
  const tk = new ChatTokenizer(json, config)

  // tokenizer basics on the hermetic vocab
  const round = 'héllo\nwörld 👍🏽 中文'
  check('byte-level roundtrip', tk.decode(tk.encode(round), false) === round)
  check('eos derivation', tk.eosToken === '<|im_end|>' && tk.eosTokenId === 257, `id=${tk.eosTokenId}`)
  const st = tk.createDecoderStream(false)
  const ids = tk.encode('café 👍🏽')
  let acc = ''
  for (const id of ids) acc += st.push(id)
  acc += st.flush()
  check('decoder stream == full decode (multi-byte holdback)', acc === 'café 👍🏽', JSON.stringify(acc))

  const engine = mockEngine(tk)
  const chat = await createChat(engine, { tokenizer: { json, config } })

  // template + wrap
  const u1: ChatMessage = { role: 'user', content: 'Hi there' }
  const rendered = tk.applyChatTemplate([u1], { addGenerationPrompt: true, enableThinking: false })
  check('single-turn render shape', rendered === '<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', JSON.stringify(rendered))

  // turn 1: full prefill of the rendered prompt
  engine.script(['Hello! How can I help?', 'Of course.', 'Sure thing.', 'And again.'])
  const r1 = await chat.send([u1], { seed: 1 })
  check('turn-1 input == rendered prompt ids', JSON.stringify(r1.inputTokenIds) === JSON.stringify(tk.encode(rendered)), `${r1.inputTokenIds.length} ids`)
  check('turn-1 no reuse, text captured', !r1.reusedCache && r1.text === 'Hello! How can I help?' && r1.finishReason === 'stop')

  // turn 2: clean append -> reuse; the delta must re-insert eos + reconstruct the wrapped turn,
  // so that [turn1 input + turn1 tokens + turn2 input] is a valid cold prompt.
  const u2: ChatMessage = { role: 'user', content: 'Thanks!' }
  const r2 = await chat.send([u1, { role: 'assistant', content: r1.text }, u2], { seed: 1 })
  const expectDelta = tk.encode('<|im_end|>\n<|im_start|>user\nThanks!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
  check('turn-2 reuses cache', r2.reusedCache && engine.calls[1].reuse)
  check('turn-2 delta ids exact (eos re-inserted)', JSON.stringify(r2.inputTokenIds) === JSON.stringify(expectDelta))
  const cold = tk.decode([...r1.inputTokenIds, ...r1.tokens, ...r2.inputTokenIds], false)
  const coldExpected = tk.applyChatTemplate([u1], { addGenerationPrompt: true, enableThinking: false }) + r1.text + '<|im_end|>\n<|im_start|>user\nThanks!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
  check('cached+delta == the conversation as the model saw it', cold === coldExpected)

  // non-clean append (edited history) -> full prefill
  const r3 = await chat.send([{ role: 'user', content: 'Different history' }], { seed: 1 })
  check('edited history -> full prefill', !r3.reusedCache && !engine.calls[2].reuse)

  // reuseCache: false forces full prefill even on a clean append
  const r4 = await chat.send([{ role: 'user', content: 'Different history' }, { role: 'assistant', content: r3.text }, { role: 'user', content: 'next' }], { seed: 1, reuseCache: false })
  check('reuseCache:false forces full prefill', !r4.reusedCache)

  // think turn: template renders with thinking enabled, think content routed, cache dropped after
  engine.script(['<think>step by step</think>The answer is 4.', 'follow-up reply'])
  let thinkStream = ''
  const rt = await chat.send([{ role: 'user', content: '2+2?' }], { think: true, onThink: (d) => (thinkStream += d) })
  check('think content routed out of the reply', rt.text === 'The answer is 4.' && rt.thinkText === 'step by step' && thinkStream === rt.thinkText, JSON.stringify(rt.text))
  check('think render omits the empty think block', !tk.decode(rt.inputTokenIds, false).includes('<think>\n\n</think>'))
  const resetsBefore = engine.resets
  const rAfterThink = await chat.send([{ role: 'user', content: '2+2?' }, { role: 'assistant', content: rt.text }, { role: 'user', content: 'why?' }])
  check('think turn drops the cache (next turn full-prefills)', !rAfterThink.reusedCache && engine.resets > resetsBefore)

  // stream(): deltas concatenate to the final text; result is the generator return value
  engine.script(['streamed reply text'])
  const it = chat.stream([{ role: 'user', content: 'stream test' }])
  let streamed = ''
  let final: Awaited<ReturnType<typeof chat.send>> | undefined
  for (;;) {
    const n = await it.next()
    if (n.done) {
      final = n.value
      break
    }
    streamed += n.value
  }
  check('stream deltas == final text', streamed === 'streamed reply text' && final?.text === streamed)

  // reset() race: a reset landing MID-GENERATION (from inside the stream callback, after the
  // engine has started) must not let the finishing turn resurrect the transcript.
  engine.script(['racy reply', 'post-reset reply'])
  let resetOnce = false
  await chat.send([{ role: 'user', content: 'race' }], {
    onText: () => {
      if (!resetOnce) {
        resetOnce = true
        chat.reset()
      }
    },
  })
  const rPost = await chat.send([{ role: 'user', content: 'race' }, { role: 'assistant', content: 'racy reply' }, { role: 'user', content: 'again' }])
  check('reset() mid-generation prevents commit (no stale reuse)', !rPost.reusedCache)

  // prewarm: prefix ids end at eos; the next turn is a reuse append starting with "\n"
  engine.script(['warmed reply'])
  const sys: ChatMessage = { role: 'system', content: 'Be brief.' }
  await chat.prewarm([sys])
  const warmIds = engine.prefills[0]
  check('prewarm prefix ends at eos (trailing newline stripped)', warmIds[warmIds.length - 1] === tk.eosTokenId)
  const rw = await chat.send([sys, { role: 'user', content: 'hello' }])
  check('turn after prewarm reuses the cache with a newline-led delta', rw.reusedCache && tk.decode(rw.inputTokenIds, false).startsWith('\n<|im_start|>user'))

  // countTokens == encode(render) length
  const ctMsgs: ChatMessage[] = [sys, { role: 'user', content: 'How long is this?' }]
  const ctWant = tk.encode(tk.applyChatTemplate(ctMsgs, { addGenerationPrompt: true, enableThinking: false }), false).length
  check('countTokens == rendered prompt token count', chat.countTokens(ctMsgs) === ctWant, `${chat.countTokens(ctMsgs)} vs ${ctWant}`)

  // stopSequences: matched across token boundaries (byte-level mock emits one char per token),
  // the stop text never emitted, finishReason 'stop', and the cache dropped (no stale reuse)
  engine.script(['Hello STOP world', 'later reply'])
  let stopStreamed = ''
  const rs = await chat.send([{ role: 'user', content: 'stop test' }], { stopSequences: ['STOP'], onText: (d) => (stopStreamed += d) })
  check('stopSequences cuts the text exactly and reports stop', rs.text === 'Hello ' && stopStreamed === rs.text && rs.finishReason === 'stop', JSON.stringify(rs.text))
  const rsNext = await chat.send([{ role: 'user', content: 'stop test' }, { role: 'assistant', content: rs.text }, { role: 'user', content: 'next' }])
  check('stop-sequence turn drops the cache (token overrun never reused)', !rsNext.reusedCache)

  // onOverflow: first attempt throws the engine's maxSeqLen error; the trimmed retry succeeds
  {
    let calls = 0
    let overflowInfo: { promptTokenCount: number; maxSeqLen: number } | null = null
    const ofEngine = {
      async generate(ids: number[], o2: GenerateOptions = {}): Promise<GenerateResult> {
        calls++
        if (calls === 1) throw new Error(`generate: prompt length ${ids.length} exceeds maxSeqLen 128; trim history or raise maxSeqLen`)
        const reply = tk.encode('trimmed reply', false)
        for (const t of reply) o2.onToken?.(t)
        return { tokens: reply, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
      capabilities: { maxSeqLen: 128 },
    } as never as Engine
    const ofChat = await createChat(ofEngine, { tokenizer: { json, config } })
    const long: ChatMessage[] = [sys, { role: 'user', content: 'old turn' }, { role: 'assistant', content: 'old reply' }, { role: 'user', content: 'new question' }]
    const rOf = await ofChat.send(long, {
      onOverflow: (info) => {
        overflowInfo = info
        return [sys, long[long.length - 1]] // drop the middle turns, keep system + latest question
      },
    })
    check('onOverflow retries once with the trimmed transcript', rOf.text === 'trimmed reply' && calls === 2)
    const oi = overflowInfo as { promptTokenCount: number; maxSeqLen: number } | null // TS cannot see the callback assignment
    check('onOverflow receives prompt token count + maxSeqLen', oi !== null && oi.promptTokenCount > 0 && oi.maxSeqLen === 128)
  }

  // save()/restore(): the snapshot must capture the committed-transcript bookkeeping, so a
  // restored conversation's next clean-append turn is a cache REUSE with the exact same delta
  // ids as the live continuation (the engine-side KV bytes are covered by the browser gate).
  engine.script(['snap reply', 'live follow-up', 'unrelated', 'restored follow-up'])
  const su: ChatMessage = { role: 'user', content: 'snapshot test' }
  const rSnap = await chat.send([su])
  const snap = await chat.save()
  check('save() returns the committed snapshot', snap !== null && snap.version === 1 && snap.committed.length === 2 && snap.committed[1].content === rSnap.text)
  const followMsgs: ChatMessage[] = [su, { role: 'assistant', content: rSnap.text }, { role: 'user', content: 'more' }]
  const rLive = await chat.send(followMsgs)
  await chat.send([{ role: 'user', content: 'pollute' }]) // full prefill commits an unrelated transcript
  await chat.restore(snap!)
  const rBack = await chat.send(followMsgs)
  check('restore() re-enables clean-append reuse', rLive.reusedCache && rBack.reusedCache)
  check('restored delta ids == live delta ids', JSON.stringify(rBack.inputTokenIds) === JSON.stringify(rLive.inputTokenIds))
})()

// ── (D) JSON constrained decoding: machine, byte table, filter, mock-engine e2e ──────────────
console.log('(D) JSON constrained decoding')
{
  const enc = new TextEncoder()
  const feed = (s: string, byByte = false): { ok: boolean; complete: boolean } => {
    const m = new JsonMachine()
    const bytes = enc.encode(s)
    let ok = true
    if (byByte) {
      for (const b of bytes) if (!m.feed(new Uint8Array([b]))) { ok = false; break }
    } else ok = m.feed(bytes)
    return { ok, complete: ok && m.complete }
  }
  const COMPLETE = [
    '{}', '[]', '{"a":1}', '[1,2,3]', '{"a":[1,2,{"b":null}],"c":true,"d":false}',
    ' { "a" : 1 , "b" : [ true , false ] } ', '[[],{}]', '{"n":-1.5e+10,"z":0,"f":0.25,"E":2E3}',
    '{"s":"esc \\" \\\\ \\/ \\b \\f \\n \\r \\t \\u00e9 ok"}', '{"unicode":"héllo 👍🏽 中文"}',
    '[1]', '{"a":{"b":{"c":[]}}}', '{} ',
  ]
  const VALID_PREFIX = ['{', '{"a"', '{"a":', '{"a":1', '[1', '[1,', '{"a":tru', '{"s":"half', '{"s":"\\u00', '[-']
  const INVALID = [
    'true', '1', '"s"', 'null', // JSON mode requires an object/array root
    '{,}', '{"a"}', '{"a":}', '{1:2}', '[1,]', '{"a":1,}', '[,]', '{]', '[}', '{}{', '{} x',
    '{"a":01}', '{"a":1.}', '{"a":.5}', '{"a":-}', '{"a":1e}', '{"a":1e+}', '{"a":+1}', '{"a":--1}',
    '{"a":"\\x"}', '{"a":"raw\ntab"}', '{"a":true1}', '{"a":nul}',
  ]
  let mOk = true
  for (const s of COMPLETE) {
    const whole = feed(s)
    const single = feed(s, true)
    if (!whole.ok || !whole.complete || !single.ok || !single.complete) { mOk = false; console.log(`    machine FAILED to accept: ${JSON.stringify(s)}`) }
  }
  check(`machine accepts + completes ${COMPLETE.length} valid docs (whole and byte-by-byte)`, mOk)
  mOk = true
  for (const s of VALID_PREFIX) {
    const r = feed(s, true)
    if (!r.ok || r.complete) { mOk = false; console.log(`    machine mis-judged prefix: ${JSON.stringify(s)}`) }
  }
  check(`machine holds ${VALID_PREFIX.length} valid prefixes open`, mOk)
  mOk = true
  for (const s of INVALID) {
    const r = feed(s, true)
    const whole = feed(s)
    if (r.ok || whole.ok) { mOk = false; console.log(`    machine ACCEPTED invalid: ${JSON.stringify(s)}`) }
  }
  check(`machine rejects ${INVALID.length} invalid docs`, mOk)
  // UTF-8 byte-sequence enforcement inside strings
  const m1 = new JsonMachine()
  check('utf8: split multi-byte char across feeds', m1.feed(enc.encode('{"a":"')) && m1.feed(new Uint8Array([0xc3])) && m1.feed(new Uint8Array([0xa9])) && m1.feed(enc.encode('"}')) && m1.complete)
  const m2 = new JsonMachine()
  check('utf8: lead byte followed by ascii rejected', m2.feed(enc.encode('{"a":"')) && m2.feed(new Uint8Array([0xc3])) && !m2.feed(new Uint8Array([0x61])))
  const m3 = new JsonMachine()
  check('utf8: stray continuation byte rejected', m3.feed(enc.encode('{"a":"')) && !m3.feed(new Uint8Array([0x80])))
  const m4 = new JsonMachine()
  check('utf8: string cannot close mid-sequence', m4.feed(enc.encode('{"a":"')) && m4.feed(new Uint8Array([0xe4])) && !m4.feed(enc.encode('"')))

  // byte table + filter + full chat e2e on the hermetic tokenizer with a candidate-driven mock
  const { json: tj, config: tc } = miniTokenizer()
  const tk = new ChatTokenizer(tj, tc)
  const table = new TokenByteTable(tk)
  const id = (ch: string): number => tk.encode(ch, false)[0]
  check('byte table: ascii token bytes', String.fromCharCode(...(table.bytes(id('{')) ?? [])) === '{')
  const eBytes = table.bytes(tk.encode('é', false)[0])
  check('byte table: multi-byte lead token', eBytes !== null && eBytes![0] === 0xc3)
  check('byte table: added tokens are null', table.bytes(tk.eosTokenId) === null)

  // candidate-driven mock engine: per step, present scripted rank-ordered candidates, apply the
  // filter in chunks of 4 (exercising multi-batch), emit the first permitted (greedy semantics)
  const candEngine = (steps: number[][]): Engine => {
    return {
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        const tokens: number[] = []
        for (const step of steps) {
          if (tokens.length >= (o.maxTokens ?? 256)) break
          let chosen: number | null = null
          for (let i = 0; i < step.length && chosen === null; i += 4) {
            const batch = step.slice(i, i + 4)
            const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(batch), new Float32Array(batch.length)) : batch
            for (const b of batch) if (perm.includes(b)) { chosen = b; break }
          }
          if (chosen === null) throw new Error('no permitted token')
          if (o.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          o.onToken?.(chosen)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: tokens.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
    } as never
  }
  // the "model" wants prose ('h','e','y'), then structure; the filter must force valid JSON:
  // step lists put invalid candidates FIRST so any filter mistake changes the output.
  const steps = [
    [id('h'), id('e'), id('{')], // -> {
    [id('}'), id('"')], // -> } would close root|wait root open: '}' IS valid (empty obj)... use it
    [id('a'), tk.eosTokenId], // root complete -> only eos permitted -> stops
  ]
  const jEngine = candEngine(steps)
  const jChat = await createChat(jEngine, { tokenizer: { json: tj, config: tc } })
  const jr = await jChat.send([{ role: 'user', content: 'json please' }], { format: 'json', maxTokens: 8 })
  check('mock e2e: filter forces valid JSON and stops at completion', jr.text === '{}' && jr.finishReason === 'stop', JSON.stringify(jr.text))
  // think tags are structurally impossible in json mode: <think> is an added token -> always rejected
  const steps3 = [[tk.encode('<think>', false)[0], id('[')], [id(']')], [tk.eosTokenId]]
  const jr3 = await (await createChat(candEngine(steps3), { tokenizer: { json: tj, config: tc } })).send([{ role: 'user', content: 'x' }], { format: 'json' })
  check('mock e2e: added tokens (e.g. <think>) never enter JSON output', jr3.text === '[]', JSON.stringify(jr3.text))

  // ── (E) JSON Schema enforcement ──
  console.log('(E) JSON Schema enforcement')
  const throws = (fn: () => void): string | null => {
    try { fn(); return null } catch (e) { return (e as Error).message }
  }
  check('schema: unsupported keyword throws', /unsupported JSON Schema keyword.*pattern/.test(throws(() => validateJsonSchema({ type: 'object', pattern: 'x' } as never)) ?? ''))
  check('schema: scalar root throws', /root must be an object or array/.test(throws(() => validateJsonSchema({ type: 'string' })) ?? ''))
  check('schema: enum needing escapes throws', /require JSON escaping/.test(throws(() => validateJsonSchema({ type: 'object', properties: { a: { enum: ['ok', 'not "ok"'] } } })) ?? ''))
  check('schema: required key missing from properties throws', /missing from properties/.test(throws(() => validateJsonSchema({ type: 'object', required: ['x'], properties: { y: {} } })) ?? ''))
  check('schema: minItems > maxItems throws', /minItems > maxItems/.test(throws(() => validateJsonSchema({ type: 'array', minItems: 3, maxItems: 1 })) ?? ''))
  // annotation-only keywords are ACCEPTED and ignored (so real MCP / OpenAI tool schemas pass
  // through unmodified); genuinely-constraining unknown keywords still THROW.
  check('schema: property description accepted (annotation)', throws(() => validateJsonSchema({ type: 'object', properties: { a: { type: 'string', description: 'the a field' } } })) === null)
  check('schema: root $schema/title/default/examples accepted', throws(() => validateJsonSchema({ $schema: 'https://json-schema.org/draft/2020-12/schema', title: 'Args', type: 'object', properties: { n: { type: 'integer', default: 1, examples: [1, 2] } } } as never)) === null)
  check('schema: constraining unknown keyword still throws (format)', /unsupported JSON Schema keyword.*format/.test(throws(() => validateJsonSchema({ type: 'object', properties: { d: { type: 'string', format: 'date-time' } } } as never)) ?? ''))
  check('schema: constraining unknown keyword still throws (pattern)', /unsupported JSON Schema keyword.*pattern/.test(throws(() => validateJsonSchema({ type: 'object', properties: { s: { type: 'string', pattern: '^x' } } } as never)) ?? ''))

  const enc2 = new TextEncoder()
  const feedS = (schema: import('../src/chat/json').JsonSchema, s: string): { ok: boolean; complete: boolean } => {
    const m = new JsonMachine(schema)
    const ok = m.feed(enc2.encode(s))
    return { ok, complete: ok && m.complete }
  }
  const TURKEY: import('../src/chat/json').JsonSchema = {
    type: 'array', minItems: 5, maxItems: 5,
    items: { type: 'object', required: ['name', 'population'], additionalProperties: false, properties: { name: { type: 'string' }, population: { type: 'number' } } },
  }
  const item = (n: string, p: number): string => `{"name":${JSON.stringify(n)},"population":${p}}`
  check('schema: object root rejected when root is array', !feedS(TURKEY, '{').ok)
  check('schema: 5-item conforming doc completes', feedS(TURKEY, `[${[1, 2, 3, 4, 5].map((i) => item('c' + i, i)).join(',')}]`).complete)
  check('schema: closing at 4 items rejected (minItems)', !feedS(TURKEY, `[${[1, 2, 3, 4].map((i) => item('c' + i, i)).join(',')}]`).ok)
  check('schema: a 6th item rejected (maxItems)', !feedS(TURKEY, `[${[1, 2, 3, 4, 5].map((i) => item('c' + i, i)).join(',')},`).ok)
  check('schema: unknown key rejected at first byte (additionalProperties false)', !feedS(TURKEY, '[{"x').ok)
  check('schema: duplicate key rejected', !feedS(TURKEY, '[{"name":"a","name').ok)
  check('schema: object close without required keys rejected', !feedS(TURKEY, '[{"name":"a"}').ok)
  check('schema: wrong value type rejected (string where number)', !feedS(TURKEY, '[{"name":"a","population":"').ok)
  check('schema: comma after all allowed keys present rejected', !feedS(TURKEY, '[{"name":"a","population":1,').ok)
  check('schema: maxItems 0 keeps the array empty', feedS({ type: 'array', maxItems: 0 }, '[]').complete && !feedS({ type: 'array', maxItems: 0 }, '[1').ok)
  const INT = { type: 'object' as const, required: ['n'], properties: { n: { type: 'integer' as const } } }
  check('schema: integer bans fraction and exponent', feedS(INT, '{"n":42}').complete && !feedS(INT, '{"n":4.').ok && !feedS(INT, '{"n":4e').ok)
  // enforcement is byte-for-byte UNCHANGED when annotations are present (they are never read)
  const DOCD = { type: 'object' as const, required: ['n'], additionalProperties: false, properties: { n: { type: 'integer' as const, description: 'a count', minimum: 1, maximum: 3 } } }
  check('schema: annotated schema still enforces (in-range int accepted)', feedS(DOCD, '{"n":2}').complete)
  check('schema: annotated schema still enforces (out-of-range int rejected)', !feedS(DOCD, '{"n":9').ok)
  check('schema: annotated schema still enforces (unknown key rejected)', !feedS(DOCD, '{"x').ok)
  const ENUM = { type: 'object' as const, required: ['mood'], additionalProperties: false, properties: { mood: { enum: ['positive', 'negative', 'neutral'] } } }
  check('schema: enum accepts a listed literal', feedS(ENUM, '{"mood":"neutral"}').complete)
  check('schema: enum rejects a non-prefix first byte', !feedS(ENUM, '{"mood":"x').ok)
  check('schema: enum rejects closing on an incomplete literal', !feedS(ENUM, '{"mood":"neg"').ok)
  check('schema: enum diverging past a shared prefix rejected', !feedS(ENUM, '{"mood":"negx').ok)
  check('schema: enum string rejects escapes', !feedS(ENUM, '{"mood":"\\\\').ok)
  const NEST = { type: 'object' as const, required: ['tags'], properties: { tags: { type: 'array' as const, minItems: 1, items: { enum: ['a', 'b'] } } } }
  check('schema: nested array of enums enforced', feedS(NEST, '{"tags":["a","b"]}').complete && !feedS(NEST, '{"tags":[]').ok && !feedS(NEST, '{"tags":["c').ok)
  check('schema: booleans and null typed', feedS({ type: 'object' as const, properties: { b: { type: 'boolean' as const } } }, '{"b":true}').complete && !feedS({ type: 'object' as const, properties: { b: { type: 'boolean' as const } } }, '{"b":n').ok)
  // structural-whitespace run cap: a model denied prose must not be able to loop on whitespace
  // (the 8B did exactly that on real hardware and burned its whole budget producing "[ ")
  check('ws cap: pretty-printing survives', feedS({ type: 'array' as const }, '[\n  {\n    "a": 1\n  },\n  2\n]').complete)
  check('ws cap: a 17-byte structural whitespace run is rejected', !feedS({ type: 'array' as const }, '[' + ' '.repeat(17)).ok)
  check('ws cap: spaces inside strings are content, not capped', feedS({ type: 'array' as const }, `["${' '.repeat(40)}"]`).complete)
  check('ws cap: run resets after a structural byte', feedS({ type: 'array' as const }, '[' + ' '.repeat(10) + '1,' + ' '.repeat(10) + '2]').complete)

  // enum implies string: a type-less enum property must not admit any other value shape
  check('enum value cannot open an object', !feedS(ENUM, '{"mood":{').ok)
  check('enum value cannot be a number', !feedS(ENUM, '{"mood":1').ok)

  // oneOf: discriminated unions (validation)
  const BULLETS = { type: 'object' as const, required: ['type', 'title'], additionalProperties: false, properties: { type: { enum: ['bullets'] }, title: { type: 'string' as const }, bullets: { type: 'array' as const, items: { type: 'string' as const } } } }
  const QUOTE = { type: 'object' as const, required: ['type', 'quote'], additionalProperties: false, properties: { type: { enum: ['quote'] }, quote: { type: 'string' as const }, title: { type: 'string' as const } } }
  const SLIDE = { oneOf: [BULLETS, QUOTE] }
  check('oneOf: valid discriminated union validates', throws(() => validateJsonSchema(SLIDE)) === null)
  check('oneOf: an annotation (description) may accompany oneOf', throws(() => validateJsonSchema({ description: 'a slide', oneOf: [BULLETS, QUOTE] } as never)) === null)
  check('oneOf: combining with other keywords throws', /cannot combine/.test(throws(() => validateJsonSchema({ oneOf: [BULLETS, QUOTE], type: 'object' } as never)) ?? ''))
  check('oneOf: single branch throws', /at least 2 branches/.test(throws(() => validateJsonSchema({ oneOf: [BULLETS] })) ?? ''))
  check('oneOf: non-strict branch throws', /additionalProperties: false/.test(throws(() => validateJsonSchema({ oneOf: [BULLETS, { type: 'object', properties: { type: { enum: ['x'] } }, required: ['type'] }] })) ?? ''))
  check('oneOf: missing discriminator throws', /DISCRIMINATED/.test(throws(() => validateJsonSchema({ oneOf: [BULLETS, { ...QUOTE, required: ['quote'] }] })) ?? ''))
  check('oneOf: conflicting shared property throws', /must be identical/.test(throws(() => validateJsonSchema({ oneOf: [BULLETS, { ...QUOTE, properties: { ...QUOTE.properties, title: { type: 'number' } } }] } as never)) ?? ''))

  // oneOf: machine enforcement
  check('oneOf: bullets branch completes', feedS(SLIDE, '{"type":"bullets","title":"T"}').complete)
  check('oneOf: quote branch completes', feedS(SLIDE, '{"type":"quote","quote":"Q"}').complete)
  check('oneOf: shared key before the discriminator allowed', feedS(SLIDE, '{"title":"T","type":"quote","quote":"Q"}').complete)
  check('oneOf: cross-branch key after the discriminator rejected', !feedS(SLIDE, '{"type":"quote","b').ok)
  check('oneOf: branch-unique key prunes before the discriminator', !feedS(SLIDE, '{"bullets":[],"type":"q').ok && feedS(SLIDE, '{"bullets":[],"type":"bullets","title":"T"}').complete)
  check('oneOf: close without the live branch required keys rejected', !feedS(SLIDE, '{"type":"bullets"}').ok)
  check('oneOf: discriminator outside the enum rejected', !feedS(SLIDE, '{"type":"x').ok)
  check('oneOf: non-object root rejected', !feedS(SLIDE, '[').ok)

  // integer minimum/maximum: prefix feasibility (the machine can never get stuck mid-number)
  const RNG = (minimum: number, maximum: number): import('../src/chat/json').JsonSchema => ({ type: 'object', required: ['n'], properties: { n: { type: 'integer', minimum, maximum } } })
  check('range: bounds validate on integers only', /require type 'integer'/.test(throws(() => validateJsonSchema({ type: 'object', properties: { n: { type: 'number', minimum: 1 } } })) ?? ''))
  check('range: minimum > maximum throws', /minimum > maximum/.test(throws(() => validateJsonSchema({ type: 'object', properties: { n: { type: 'integer', minimum: 5, maximum: 1 } } })) ?? ''))
  check('range: in-range values complete', feedS(RNG(1, 10), '{"n":5}').complete && feedS(RNG(1, 10), '{"n":10}').complete && feedS(RNG(1, 10), '{"n":1}').complete)
  check('range: digit that overshoots rejected immediately', !feedS(RNG(1, 10), '{"n":11').ok)
  check('range: infeasible zero rejected', !feedS(RNG(1, 10), '{"n":0').ok)
  check('range: too-short number cannot terminate but can grow', !feedS(RNG(100, 999), '{"n":5}').ok && feedS(RNG(100, 999), '{"n":555}').complete)
  check('range: negative bounds enforced', feedS(RNG(-50, -2), '{"n":-7}').complete && !feedS(RNG(-50, -2), '{"n":7').ok && !feedS(RNG(-50, -2), '{"n":-0').ok && !feedS(RNG(-50, -2), '{"n":-100').ok)
  check('range: minus sign needs an attainable negative', !feedS(RNG(1, 10), '{"n":-').ok && feedS(RNG(-3, 10), '{"n":-3}').complete)

  // string minLength/maxLength: code points, not bytes
  const LEN = { type: 'object' as const, required: ['s'], properties: { s: { type: 'string' as const, minLength: 2, maxLength: 4 } } }
  check('length: bounds validate on strings only', /require type 'string'/.test(throws(() => validateJsonSchema({ type: 'object', properties: { s: { type: 'integer', maxLength: 3 } } } as never)) ?? ''))
  check('length: enum + length throws', /cannot combine with enum/.test(throws(() => validateJsonSchema({ type: 'object', properties: { s: { type: 'string', enum: ['a'], maxLength: 3 } } } as never)) ?? ''))
  check('length: in-range strings complete', feedS(LEN, '{"s":"ab"}').complete && feedS(LEN, '{"s":"abcd"}').complete)
  check('length: too short cannot close', !feedS(LEN, '{"s":"a"').ok)
  check('length: character past maxLength rejected', !feedS(LEN, '{"s":"abcde').ok)
  check('length: multi-byte characters count once', feedS(LEN, '{"s":"éé"}').complete && !feedS(LEN, '{"s":"ééééé').ok)
  check('length: escapes count once', feedS(LEN, '{"s":"\\n\\t"}').complete && !feedS(LEN, '{"s":"\\n"').ok)
  const LEN0 = { type: 'object' as const, properties: { s: { type: 'string' as const, maxLength: 0 } } }
  check('length: maxLength 0 admits only the empty string', feedS(LEN0, '{"s":""}').complete && !feedS(LEN0, '{"s":"a').ok)

  // e2e: the model "wants" the Ankara failure (open '{', close after 1 item) - the schema forbids
  // both. Candidates put the wrong choice FIRST at every decision point.
  const CITY = { type: 'array' as const, minItems: 2, maxItems: 2, items: { type: 'object' as const, required: ['name'], additionalProperties: false, properties: { name: { type: 'string' as const } } } }
  const chars = (s: string): number[][] => [...s].map((ch) => [id(ch)]) // one single-byte token per step
  const oneItem = (n: string): number[][] => [
    [id('{')],
    [id('}'), id('"')], // wants to close the empty object -> the required key is forced
    ...chars('name'),
    [id('"')], [id(':')], [id('"')], [id(n)], [id('"')],
    [id(']'), id('}')], // wants to end the array from inside the item -> } forced
  ]
  const stepsCity: number[][] = [
    [id('{'), id('[')], // wants an object root (the Ankara failure) -> [ forced
    ...oneItem('A'),
    [id(']'), id(',')], // wants to close at 1 item -> , forced (minItems 2)
    ...oneItem('B'),
    [id(','), id(']')], // wants a 3rd item -> ] forced (maxItems 2)
    [id('x'), tk.eosTokenId], // complete -> only eos permitted
  ]
  const cChat = await createChat(candEngine(stepsCity), { tokenizer: { json: tj, config: tc } })
  const cr = await cChat.send([{ role: 'user', content: 'cities' }], { format: { json: { schema: CITY } } })
  let cParsed: unknown = null
  try { cParsed = JSON.parse(cr.text) } catch { /* fail below */ }
  check('schema e2e: forced [ root, forced 2nd item, forced ] at max - parses to 2 items', Array.isArray(cParsed) && (cParsed as unknown[]).length === 2 && cr.finishReason === 'stop', JSON.stringify(cr.text))
  check('schema e2e: unsupported schema throws at send', /unsupported JSON Schema keyword.*pattern/.test((await cChat.send([{ role: 'user', content: 'x' }], { format: { json: { schema: { type: 'object', properties: { s: { type: 'string', pattern: 'x' } } } as never } } }).catch((e) => e.message))))
  check('schema e2e: a $ref beside a constraining keyword throws at send', /\$ref at schema cannot be combined with type/.test((await cChat.send([{ role: 'user', content: 'x' }], { format: { json: { schema: { type: 'object', $ref: '#/x' } as never } } }).catch((e) => e.message))))

  // ── (F) tool calling ──
  console.log('(F) tool calling')
  const TOOLS: ChatTool[] = [{ type: 'function', function: { name: 'get', description: 'lookup', parameters: { type: 'object', required: ['q'], additionalProperties: false, properties: { q: { enum: ['x'] } } } } }]
  const OTHER: ChatTool = { type: 'function', function: { name: 'go' } }
  const msg = (s: string): ChatMessage[] => [{ role: 'user', content: s }]

  // declaration validation
  check('tools: empty list throws', (throws(() => validateTools([], 'auto')) ?? '').includes('tools is empty'))
  check('tools: bad shape throws', (throws(() => validateTools([{ type: 'function', function: {} } as never], 'auto')) ?? '').includes('must be'))
  check('tools: duplicate names throw', (throws(() => validateTools([OTHER, OTHER], 'auto')) ?? '').includes('duplicate tool name'))
  check('tools: escape-y name throws', (throws(() => validateTools([{ type: 'function', function: { name: 'a"b' } }], 'auto')) ?? '').includes('JSON escaping'))
  check('tools: array parameters throw', (throws(() => validateTools([{ type: 'function', function: { name: 'a', parameters: { type: 'array' } } }] as ChatTool[], 'auto')) ?? '').includes('must describe an object'))
  check('tools: unknown forced name throws', (throws(() => validateTools(TOOLS, { name: 'nope' })) ?? '').includes("unknown tool 'nope'"))

  // body grammar machine
  const B_SCHEMAS = new Map([
    [ToolBodyMachine.bytesOf('get'), { type: 'object', required: ['q'], additionalProperties: false, properties: { q: { enum: ['x'] } } } as import('../src/chat/json').JsonSchema],
    [ToolBodyMachine.bytesOf('go2'), { type: 'object' } as import('../src/chat/json').JsonSchema],
  ])
  const feedB = (s: string): { ok: boolean; complete: boolean } => {
    const m = new ToolBodyMachine([ToolBodyMachine.bytesOf('get'), ToolBodyMachine.bytesOf('go2')], B_SCHEMAS)
    const ok = m.feed(enc2.encode(s))
    return { ok, complete: ok && m.complete }
  }
  check('body: canonical call completes (leading/trailing newline ok)', feedB('\n{"name": "get", "arguments": {"q": "x"}}\n').complete)
  check('body: parameter-less tool takes any object', feedB('{"name": "go2", "arguments": {"anything": [1, 2]}}').complete)
  check('body: name diverging from every declared prefix rejected', !feedB('{"name": "gz').ok)
  check('body: name that is only a prefix rejected at its quote', !feedB('{"name": "ge"').ok)
  check('body: deviation from the canonical literal rejected', !feedB('{ "name"').ok)
  check('body: argument key outside the tool schema rejected', !feedB('{"name": "get", "arguments": {"z').ok)
  check('body: argument enum enforced', !feedB('{"name": "get", "arguments": {"q": "y').ok)
  check('body: missing required argument cannot close', !feedB('{"name": "get", "arguments": {}').ok)
  check('body: whitespace run before the wrapper capped', !feedB('      {').ok)
  check('body: content after completion rejected', !feedB('{"name": "go2", "arguments": {}}x').ok)

  // block splitter
  {
    const sp = new ToolCallSplitter()
    const p1 = sp.push('before <tool')
    const p2 = sp.push('_call>{"a":1}</tool_call> after')
    check('splitter: tags straddling chunks', p1.text + p2.text === 'before  after' && p2.blocks.length === 1 && p2.blocks[0] === '{"a":1}', JSON.stringify(p2))
    const sp2 = new ToolCallSplitter()
    const q1 = sp2.push('<tool_call>A</tool_call><tool_call>B</tool_call>tail')
    const q2 = sp2.flush()
    check('splitter: two blocks + tail text', q1.blocks.join('|') === 'A|B' && q1.text + q2.text === 'tail' && q2.partial === null)
    const sp3 = new ToolCallSplitter()
    sp3.push('<tool_call>{"name": "ge')
    check('splitter: a cut block surfaces as partial, never as text', sp3.flush().partial === '{"name": "ge')
  }

  // block parsing
  {
    const good = parseToolCall('\n{"name": "get", "arguments": {"q": "x"}}\n')
    check('parse: object arguments', good.name === 'get' && JSON.stringify(good.arguments) === '{"q":"x"}')
    const strArgs = parseToolCall('{"name": "g", "arguments": "{\\"a\\": 1}"}')
    check('parse: stringified arguments unwrapped', strArgs.name === 'g' && JSON.stringify(strArgs.arguments) === '{"a":1}')
    const bad = parseToolCall('{"nam')
    check('parse: malformed keeps raw with name ""', bad.name === '' && bad.raw === '{"nam')
  }

  // send-level guards
  {
    const c = await createChat(candEngine([]), { tokenizer: { json: tj, config: tc } })
    check('send: tools + format throws', ((await c.send(msg('x'), { tools: TOOLS, format: 'json' }).catch((e) => e.message)) as string).includes('cannot be combined with format'))
    const simple = "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}"
    const cNo = await createChat(candEngine([]), { tokenizer: { json: tj, config: { ...tc, chat_template: simple } } })
    check('send: template without tools support throws', ((await cNo.send(msg('x'), { tools: TOOLS }).catch((e) => e.message)) as string).includes('does not support tools'))
    const { json: nj, config: nc } = miniTokenizer()
    ;(nj as { added_tokens: { content: string }[] }).added_tokens = (nj as { added_tokens: { content: string }[] }).added_tokens.filter((t) => !t.content.includes('tool_call'))
    const cNoVocab = await createChat(candEngine([]), { tokenizer: { json: nj, config: nc } })
    check('send: vocabulary without markers throws', ((await cNoVocab.send(msg('x'), { tools: TOOLS }).catch((e) => e.message)) as string).includes('no <tool_call> marker tokens'))
  }

  // filter e2e on the candidate-driven engine: the "model" tries the WRONG token first at every
  // body position ('z'); the filter must force the canonical enforced call instead.
  const toolOpen = tk.encode('<tool_call>', false)[0]
  const toolClose = tk.encode('</tool_call>', false)[0]
  const BODY = '{"name": "get", "arguments": {"q": "x"}}'
  const bodySteps: number[][] = [...BODY].map((ch) => [id('z'), id(ch)])
  const closeStep = [id('z'), toolClose]
  {
    const autoSteps = [[id('o')], [id('k')], [toolOpen], ...bodySteps, closeStep, [tk.eosTokenId]]
    let fired = 0
    const ca = await createChat(candEngine(autoSteps), { tokenizer: { json: tj, config: tc } })
    const ra = await ca.send(msg('what is x?'), { tools: TOOLS, onToolCall: () => fired++ })
    check(
      'tool e2e (auto): prose passes free, call body forced, block hidden from text',
      ra.text === 'ok' && ra.toolCalls.length === 1 && ra.toolCalls[0].name === 'get' && JSON.stringify(ra.toolCalls[0].arguments) === '{"q":"x"}' && ra.finishReason === 'tool_calls' && fired === 1,
      JSON.stringify({ text: ra.text, calls: ra.toolCalls.length }),
    )
    check('tool e2e (auto): tools rendered into the system block', tk.decode(ra.inputTokenIds, false).includes('<tools>') && tk.decode(ra.inputTokenIds, false).includes('"get"'))
  }
  {
    const forcedSteps = [[id('h'), toolOpen], ...bodySteps, closeStep, [id('z'), tk.eosTokenId]]
    const cf = await createChat(candEngine(forcedSteps), { tokenizer: { json: tj, config: tc } })
    const rf = await cf.send(msg('call it'), { tools: TOOLS, toolChoice: { name: 'get' } })
    check('tool e2e (forced): first token forced to <tool_call>, eos-only after the call', rf.text === '' && rf.toolCalls.length === 1 && rf.toolCalls[0].name === 'get' && rf.finishReason === 'tool_calls')
  }
  {
    const noneSteps = [[id('a')], [tk.eosTokenId]]
    const cn = await createChat(candEngine(noneSteps), { tokenizer: { json: tj, config: tc } })
    const rn = await cn.send(msg('hi'), { tools: TOOLS, toolChoice: 'none' })
    check("toolChoice 'none': tools not rendered, plain reply", rn.text === 'a' && rn.toolCalls.length === 0 && !tk.decode(rn.inputTokenIds, false).includes('<tools>'))
  }

  // round trip: call turn -> tool result extends the KV cache -> different tools full-prefill
  {
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json: tj, config: tc } })
    engine.script(['<tool_call>\n{"name": "get", "arguments": {"q": "x"}}\n</tool_call>', 'It is 42.', 'ok', 'sure'])
    const u: ChatMessage = { role: 'user', content: 'what is x?' }
    const t1 = await chat.send([u], { tools: TOOLS })
    check('round trip: pure call turn parsed, empty visible text, committed', t1.toolCalls.length === 1 && t1.text === '' && t1.finishReason === 'tool_calls')
    const asst: ChatMessage = { role: 'assistant', content: t1.text, tool_calls: t1.toolCalls }
    const t2 = await chat.send([u, asst, { role: 'tool', content: '42' }], { tools: TOOLS })
    const delta = tk.decode(t2.inputTokenIds, false)
    check('round trip: tool result extends the cache (reuse, no full prefill)', t2.reusedCache && t2.text === 'It is 42.')
    check('round trip: delta = eos + tool_response turn + gen prompt', delta === '<|im_end|>\n<|im_start|>user\n<tool_response>\n42\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', JSON.stringify(delta))
    const t3 = await chat.send([u, asst, { role: 'tool', content: '42' }, { role: 'assistant', content: t2.text }, { role: 'user', content: 'thanks' }], { tools: [...TOOLS, OTHER] })
    check('round trip: changed tools list -> full prefill (system block differs)', !t3.reusedCache)
    const t4 = await chat.send([u, asst, { role: 'tool', content: '42' }, { role: 'assistant', content: t2.text }, { role: 'user', content: 'thanks' }, { role: 'assistant', content: t3.text }, { role: 'user', content: 'more' }], { tools: [...TOOLS, OTHER] })
    check('round trip: same tools -> user append still reuses', t4.reusedCache)
  }

  // Qwen3.5-style position-dependent template: a standalone tool render raises (the whole-
  // conversation user-query scan), so the tool-append delta cannot be rendered in isolation and is
  // reconstructed by diffing full renders. Verifies the round trip does not crash, still reuses the
  // cache, and rebuilds the exact same delta bytes as a position-independent template would.
  {
    const { json: qj, config: qc } = miniTokenizer(QWEN35_TEMPLATE)
    const qtk = new ChatTokenizer(qj, qc)
    let standaloneThrew = false
    try { qtk.applyChatTemplate([{ role: 'tool', content: '42' }], { addGenerationPrompt: true, enableThinking: false, tools: TOOLS }) } catch { standaloneThrew = true }
    check('qwen3.5: a standalone tool render raises (the diff-fallback trigger)', standaloneThrew)

    const engine = mockEngine(qtk)
    const chat = await createChat(engine, { tokenizer: { json: qj, config: qc } })
    engine.script(['<tool_call>\n{"name": "get", "arguments": {"q": "x"}}\n</tool_call>', 'It is 42.', 'you are welcome'])
    const u: ChatMessage = { role: 'user', content: 'what is x?' }
    const t1 = await chat.send([u], { tools: TOOLS })
    check('qwen3.5: pure call turn parsed', t1.toolCalls.length === 1 && t1.text === '' && t1.finishReason === 'tool_calls')
    const asst: ChatMessage = { role: 'assistant', content: t1.text, tool_calls: t1.toolCalls }
    const t2 = await chat.send([u, asst, { role: 'tool', content: '42' }], { tools: TOOLS })
    check('qwen3.5: tool result reuses the cache (no crash, no full prefill)', t2.reusedCache && t2.text === 'It is 42.')
    const delta = qtk.decode(t2.inputTokenIds, false)
    check('qwen3.5: diff-reconstructed delta == the tool_response turn + gen prompt', delta === '<|im_end|>\n<|im_start|>user\n<tool_response>\n42\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', JSON.stringify(delta))
    const t3 = await chat.send([u, asst, { role: 'tool', content: '42' }, { role: 'assistant', content: t2.text }, { role: 'user', content: 'thanks' }], { tools: TOOLS })
    check('qwen3.5: a user turn after the tool round still reuses', t3.reusedCache)
  }

  // Qwen3.5 XML tool protocol: the model emits <function=…><parameter=…>; bitgpu detects the format,
  // enforces its grammar (ToolBodyMachineXml), and parses it back (parseToolCallXml).
  {
    const encX = new TextEncoder()
    // -- ToolBodyMachineXml grammar (byte-level enforcement) --
    const XCANDS = ['get', 'go2'].map(ToolBodyMachine.bytesOf)
    const XPROPS = new Map([
      [ToolBodyMachine.bytesOf('get'), { keys: ['q'].map(ToolBodyMachine.bytesOf), required: ['q'].map(ToolBodyMachine.bytesOf) }],
      [ToolBodyMachine.bytesOf('go2'), { keys: [], required: [] }],
    ])
    const feedX = (s: string): { ok: boolean; complete: boolean } => {
      const m = new ToolBodyMachineXml(XCANDS, XPROPS)
      const ok = m.feed(encX.encode(s))
      return { ok, complete: ok && m.complete }
    }
    check('xml body: canonical call completes', feedX('\n<function=get>\n<parameter=q>\nx\n</parameter>\n</function>\n').complete)
    check('xml body: parameter-less tool completes', feedX('<function=go2>\n</function>').complete)
    check('xml body: raw multi-line value accepted', feedX('<function=get>\n<parameter=q>\nline1\nline2\n</parameter>\n</function>').complete)
    check('xml body: unknown function name rejected', !feedX('<function=gz').ok)
    check('xml body: undeclared parameter key rejected', !feedX('<function=get>\n<parameter=z').ok)
    check('xml body: junk after the name-close rejected', !feedX('<function=get>x').ok)
    check('xml body: content after </function> rejected', !feedX('<function=go2>\n</function>x').ok)
    check('xml body: unterminated call does not complete', !feedX('<function=get>\n<parameter=q>\nx\n</parameter>\n').complete)
    check('xml body: cannot close while a required parameter is missing', !feedX('<function=get>\n</').ok)

    // -- typed VALUES (0.18): the parameter's schema constrains the value bytes --
    const bo = ToolBodyMachine.bytesOf
    const mkProps = (entries: Array<[string, JsonSchema]>, required: string[] = []): Map<string, { keys: string[]; required: string[]; schemas: Map<string, JsonSchema> }> =>
      new Map([[bo('f'), { keys: entries.map(([k]) => bo(k)), required: required.map(bo), schemas: new Map(entries.map(([k, v]) => [bo(k), v])) }]])
    const feedT = (props: ReturnType<typeof mkProps>, str: string): { ok: boolean; complete: boolean } => {
      const m = new ToolBodyMachineXml([bo('f')], props)
      const ok = m.feed(encX.encode(str))
      return { ok, complete: ok && m.complete }
    }
    const NUM = mkProps([['n', { type: 'number' }]])
    check('typed value: number param accepts a number', feedT(NUM, '<function=f>\n<parameter=n>\n12.5\n</parameter>\n</function>').complete)
    check('typed value: number param rejects prose', !feedT(NUM, '<function=f>\n<parameter=n>\nabc').ok)
    check('typed value: number param rejects trailing junk', !feedT(NUM, '<function=f>\n<parameter=n>\n12x').ok)
    const INT = mkProps([['n', { type: 'integer', minimum: 0, maximum: 10 }]])
    check('typed value: integer maximum rejects 42', !feedT(INT, '<function=f>\n<parameter=n>\n42').ok)
    check('typed value: integer in range completes', feedT(INT, '<function=f>\n<parameter=n>\n7\n</parameter>\n</function>').complete)
    check('typed value: integer rejects a fraction', !feedT(INT, '<function=f>\n<parameter=n>\n1.').ok)
    const BOOL = mkProps([['b', { type: 'boolean' }]])
    check('typed value: boolean accepts true', feedT(BOOL, '<function=f>\n<parameter=b>\ntrue\n</parameter>\n</function>').complete)
    check('typed value: boolean rejects "yes"', !feedT(BOOL, '<function=f>\n<parameter=b>\nyes').ok)
    const ARR = mkProps([['a', { type: 'array', items: { type: 'number' } }]])
    check('typed value: number-array accepted', feedT(ARR, '<function=f>\n<parameter=a>\n[1, 2.5]\n</parameter>\n</function>').complete)
    check('typed value: array rejects a string item', !feedT(ARR, '<function=f>\n<parameter=a>\n["x"').ok)
    const ENUM = mkProps([['u', { type: 'string', enum: ['celsius', 'fahrenheit'] }]])
    check('typed value: enum accepts a literal', feedT(ENUM, '<function=f>\n<parameter=u>\ncelsius\n</parameter>\n</function>').complete)
    check('typed value: enum rejects off-list bytes', !feedT(ENUM, '<function=f>\n<parameter=u>\nkelvin').ok)
    check('typed value: enum rejects ending on a bare prefix', !feedT(ENUM, '<function=f>\n<parameter=u>\ncels\n').ok)
    {
      const m = new ToolBodyMachineXml([bo('f')], ENUM)
      m.feed(encX.encode('<function=f>\n<parameter=u>\ncelsius'))
      check('typed value: completed unambiguous enum pins the closing newline', m.forcedNext?.() === 0x0a)
    }
    const RAWP = mkProps([['s', { type: 'string' }]])
    check('typed value: plain string stays free raw text', feedT(RAWP, '<function=f>\n<parameter=s>\nany bytes <ok> here\n</parameter>\n</function>').complete)

    // -- parseToolCallXml (extraction + schema validation) --
    const XTOOLS: ChatTool[] = [
      { type: 'function', function: { name: 'get', description: 'd', parameters: { type: 'object', required: ['q'], additionalProperties: false, properties: { q: { type: 'string' } } } } },
      { type: 'function', function: { name: 'calc', parameters: { type: 'object', required: ['n'], additionalProperties: false, properties: { n: { type: 'number' } } } } },
      { type: 'function', function: { name: 'go2' } },
    ]
    const px = (raw: string): ReturnType<typeof parseToolCallXml> => parseToolCallXml(raw, XTOOLS)
    const g = px('\n<function=get>\n<parameter=q>\nhello world\n</parameter>\n</function>\n')
    check('xml parse: string value kept raw', g.name === 'get' && g.arguments.q === 'hello world', JSON.stringify(g))
    const cnum = px('<function=calc>\n<parameter=n>\n42\n</parameter>\n</function>')
    check('xml parse: numeric value JSON-typed', cnum.name === 'calc' && cnum.arguments.n === 42, JSON.stringify(cnum.arguments))
    check('xml parse: parameter-less call', px('<function=go2>\n</function>').name === 'go2')
    check('xml parse: unknown tool -> name ""', px('<function=nope>\n</function>').name === '')
    check('xml parse: missing required -> name ""', px('<function=get>\n</function>').name === '')
    check('xml parse: non-JSON numeric value -> name ""', px('<function=calc>\n<parameter=n>\nabc\n</parameter>\n</function>').name === '')

    // -- end to end: format detection + XML parse + tool round-trip against the XML template --
    const { json: xj, config: xc } = miniTokenizer(QWEN35_XML_TEMPLATE)
    const xtk = new ChatTokenizer(xj, xc)
    const engine = mockEngine(xtk)
    const chat = await createChat(engine, { tokenizer: { json: xj, config: xc } })
    engine.script(['<tool_call>\n<function=get>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>', 'Result: 42.', 'ok'])
    const u: ChatMessage = { role: 'user', content: 'look up x' }
    const t1 = await chat.send([u], { tools: XTOOLS })
    check('xml e2e: XML call extracted + parsed to a typed call', t1.finishReason === 'tool_calls' && t1.toolCalls.length === 1 && t1.toolCalls[0].name === 'get' && t1.toolCalls[0].arguments.q === 'x', JSON.stringify(t1.toolCalls))
    const asst: ChatMessage = { role: 'assistant', content: t1.text, tool_calls: t1.toolCalls }
    const t2 = await chat.send([u, asst, { role: 'tool', content: '42' }], { tools: XTOOLS })
    check('xml e2e: tool result reuses the cache', t2.reusedCache && t2.text === 'Result: 42.')

    // -- e2e through the REAL candidate filter: a number param forces digits over the model's
    //    preferred prose (every step offers a decoy 'z' first; only grammar-legal bytes survive) --
    {
      const cid = (ch: string): number => xtk.encode(ch, false)[0]
      const body = '\n<function=calc>\n<parameter=n>\n42\n</parameter>\n</function>\n'
      const steps: number[][] = [[xtk.tokenToId('<tool_call>')!], ...[...body].map((ch) => [cid('z'), cid(ch)]), [xtk.tokenToId('</tool_call>')!], [xtk.eosTokenId]]
      const candEngine = (st: number[][]): Engine => {
        return {
          async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
            const tokens: number[] = []
            for (const step of st) {
              if (tokens.length >= (o.maxTokens ?? 256)) break
              let chosen: number | null = null
              const perm = o.candidateFilter ? [...o.candidateFilter(Uint32Array.from(step), new Float32Array(step.length))] : step
              for (const b of step) if (perm.includes(b)) { chosen = b; break }
              if (chosen === null) throw new Error('no permitted token')
              if (o.stopTokens?.includes(chosen)) break
              tokens.push(chosen)
              o.onToken?.(chosen)
            }
            return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: tokens.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
          },
          async prefill() { return { prefillMs: 1 } },
          resetCache() {},
        } as never
      }
      const fchat = await createChat(candEngine(steps), { tokenizer: { json: xj, config: xc } })
      const fr = await fchat.send([{ role: 'user', content: 'add' }], { tools: XTOOLS })
      check('xml filter e2e: number value forced through the grammar', fr.finishReason === 'tool_calls' && fr.toolCalls[0]?.name === 'calc' && fr.toolCalls[0]?.arguments.n === 42, JSON.stringify(fr.toolCalls))
    }
  }

  // Pre-opened <think> (Qwen3.5 thinking mode): createChat must detect that the thinking-mode
  // generation prompt leaves <think> open and start the splitter INSIDE it, so the reasoning routes
  // to thinkText and never leaks into the visible reply.
  {
    const PREOPEN = [
      "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}",
      "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking %}{{ '<think>\\n' }}{%- else %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
    ].join('')
    const { json: pj, config: pc } = miniTokenizer(PREOPEN)
    const ptk = new ChatTokenizer(pj, pc)
    const gen = ptk.applyChatTemplate([{ role: 'user', content: 'q' }], { addGenerationPrompt: true, enableThinking: true })
    check('preopen: thinking gen prompt leaves <think> open', gen.lastIndexOf('<think>') > gen.lastIndexOf('</think>'))
    const engine = mockEngine(ptk)
    const chat = await createChat(engine, { tokenizer: { json: pj, config: pc } })
    engine.script(['Let me reason step by step.</think>The answer is 42.'])
    const r = await chat.send([{ role: 'user', content: 'q' }], { think: true })
    check('preopen: reasoning routes to thinkText, reply stays clean', r.text === 'The answer is 42.' && r.thinkText.includes('Let me reason'), JSON.stringify({ text: r.text, think: r.thinkText }))
  }

  // prewarm with tools
  {
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json: tj, config: tc } })
    const sys: ChatMessage = { role: 'system', content: 'S.' }
    await chat.prewarm([sys], { tools: TOOLS })
    check('prewarm with tools renders the tools block', tk.decode(engine.prefills[0], false).includes('<tools>'))
    engine.script(['hi', 'again'])
    const rp = await chat.send([sys, { role: 'user', content: 'hey' }], { tools: TOOLS })
    check('turn after tools prewarm reuses the cache', rp.reusedCache)
    const rp2 = await chat.send([sys, { role: 'user', content: 'hey' }, { role: 'assistant', content: rp.text }, { role: 'user', content: 'more' }])
    check('tools dropped on a later turn -> full prefill', !rp2.reusedCache)
  }

  // tool markers inside a think block are the model musing, not a call
  {
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json: tj, config: tc } })
    engine.script(['<think>maybe <tool_call> syntax?</think>fine'])
    const rt = await chat.send(msg('x'), { tools: TOOLS, think: true })
    check('markers inside <think> stay reasoning', rt.toolCalls.length === 0 && rt.text === 'fine' && rt.thinkText.includes('<tool_call>'), JSON.stringify(rt.text))
  }

  // a call cut by maxTokens: 'length', name '', raw partial, no onToolCall, cache dropped
  {
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json: tj, config: tc } })
    const cutText = '<tool_call>\n{"name": "ge'
    engine.script([cutText, 'next'])
    let fired = 0
    const rc = await chat.send(msg('x'), { tools: TOOLS, maxTokens: tk.encode(cutText, false).length, onToolCall: () => fired++ })
    check('cut call: length + partial raw + no onToolCall', rc.finishReason === 'length' && rc.toolCalls.length === 1 && rc.toolCalls[0].name === '' && rc.toolCalls[0].raw.includes('"ge') && fired === 0 && rc.text === '', JSON.stringify(rc.toolCalls))
    const rcNext = await chat.send([...msg('x'), { role: 'assistant', content: '', tool_calls: rc.toolCalls }, { role: 'user', content: 'y' }], { tools: TOOLS })
    check('cut call: cache dropped (no stale reuse)', !rcNext.reusedCache)
  }
}

// ── (C) parity vs transformers.js on a real model (auto-skips when not staged) ───────────────
console.log('(C) parity vs @huggingface/transformers (real model tokenizer)')
const staged = ['model-1.7b-gguf', 'model-4b-gguf', 'model-8b-gguf'].find((d) => existsSync(join(root, 'examples', d, 'tokenizer.json')))
if (!staged) {
  console.log('  [skip] no staged model has tokenizer.json; run locally with a staged model for the parity tier')
} else {
  console.log(`  (using examples/${staged})`)
  const modelDir = join(root, 'examples', staged)
  const json = JSON.parse(readFileSync(join(modelDir, 'tokenizer.json'), 'utf8'))
  const config = JSON.parse(readFileSync(join(modelDir, 'tokenizer_config.json'), 'utf8'))
  const tk = new ChatTokenizer(json, config)

  const { env, AutoTokenizer } = await import('@huggingface/transformers')
  env.allowRemoteModels = false
  env.localModelPath = join(root, 'examples')
  const ref = await AutoTokenizer.from_pretrained(staged)

  const convs: ChatMessage[][] = [
    [{ role: 'user', content: 'The capital of France is Paris. The capital of Japan is' }],
    [
      { role: 'system', content: 'You are terse.' },
      { role: 'user', content: 'héllo wörld 👍🏽 中文 <tags> & "quotes"' },
      { role: 'assistant', content: 'Reply one.\nSecond line.' },
      { role: 'user', content: 'And again?' },
    ],
  ]
  for (const [i, msgs] of convs.entries()) {
    for (const thinking of [false, true]) {
      const ours = tk.applyChatTemplate(msgs, { addGenerationPrompt: true, enableThinking: thinking })
      const theirs = ref.apply_chat_template(msgs, { add_generation_prompt: true, tokenize: false, enable_thinking: thinking } as never) as unknown as string
      check(`chat template parity (conv ${i}, thinking=${thinking})`, ours === theirs)
      const ourIds = tk.encode(ours, false)
      const theirIds = Array.from((ref as never as { encode: (t: string, o: object) => number[] }).encode(ours, { add_special_tokens: false }), Number)
      check(`encode parity (conv ${i}, thinking=${thinking})`, JSON.stringify(ourIds) === JSON.stringify(theirIds), `${ourIds.length} ids`)
    }
  }
  check('eos id parity', tk.eosTokenId === Number(ref.eos_token_id ?? -1), `${tk.eosTokenId} vs ${ref.eos_token_id}`)

  // tool rendering parity on the REAL template: declarations in the system block, an assistant
  // turn carrying a call, and the tool response wrapped as a user turn
  const twTools = [{ type: 'function', function: { name: 'get_weather', description: 'Get the weather for a city', parameters: { type: 'object', required: ['city'], properties: { city: { type: 'string' } } } } }]
  const twMsgs: ChatMessage[] = [
    { role: 'user', content: 'Weather in Paris?' },
    { role: 'assistant', content: '', tool_calls: [{ name: 'get_weather', arguments: { city: 'Paris' } }] },
    { role: 'tool', content: '{"temp": 21}' },
  ]
  const oursT = tk.applyChatTemplate(twMsgs, { addGenerationPrompt: true, enableThinking: false, tools: twTools })
  const theirsT = ref.apply_chat_template(twMsgs as never, { add_generation_prompt: true, tokenize: false, enable_thinking: false, tools: twTools } as never) as unknown as string
  check('tool rendering parity (declarations + call + response)', oursT === theirsT, oursT === theirsT ? '' : JSON.stringify({ ours: oursT.slice(0, 120), theirs: (theirsT ?? '').slice(0, 120) }))
  // several calls in one turn and their results, rendered by the real template; then through the
  // chat on a mock engine: the results extend the cache and the cached tokens equal a cold render
  {
    const mcTools = [...twTools, { type: 'function', function: { name: 'add', parameters: { type: 'object', required: ['a', 'b'], properties: { a: { type: 'integer' }, b: { type: ['integer', 'null'] } } } } }] as ChatTool[]
    const u: ChatMessage = { role: 'user', content: 'Weather in Paris and Rome, and 2+3?' }
    const calls = [{ name: 'get_weather', arguments: { city: 'Paris' } }, { name: 'get_weather', arguments: { city: 'Rome' } }, { name: 'add', arguments: { a: 2, b: null } }]
    const conv: ChatMessage[] = [u, { role: 'assistant', content: '', tool_calls: calls }, { role: 'tool', content: 'sunny' }, { role: 'tool', content: '18 C' }, { role: 'tool', content: '5' }]
    const ours = tk.applyChatTemplate(conv, { addGenerationPrompt: true, enableThinking: false, tools: mcTools })
    const theirs = ref.apply_chat_template(conv as never, { add_generation_prompt: true, tokenize: false, enable_thinking: false, tools: mcTools } as never) as unknown as string
    check('three calls + three results: template parity', ours === theirs, ours === theirs ? '' : JSON.stringify({ ours: ours.slice(-200), theirs: (theirs ?? '').slice(-200) }))
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json, config } })
    const before = tk.applyChatTemplate([u], { addGenerationPrompt: true, enableThinking: false, tools: mcTools })
    const withAsst = tk.applyChatTemplate(conv.slice(0, 2), { addGenerationPrompt: false, enableThinking: false, tools: mcTools })
    const reply = withAsst.slice(before.length).replace(/<\|im_end\|>\n$/, '')
    engine.script([reply, 'Done.'])
    const r1 = await chat.send([u], { tools: mcTools })
    check('three calls in one reply on the real template (one with a null argument)', r1.toolCalls.map((c) => c.name).join() === 'get_weather,get_weather,add' && r1.toolCalls[2].arguments.b === null, JSON.stringify(r1.toolCalls.map((c) => c.arguments)))
    const conv2: ChatMessage[] = [u, { role: 'assistant', content: r1.text, tool_calls: r1.toolCalls }, ...conv.slice(2)]
    const r2 = await chat.send(conv2, { tools: mcTools })
    // (this template renders a past assistant turn without the empty think block the cache
    // holds, so the check is on the delta: exactly the three results and the generation prompt
    // of a cold render, as token ids)
    const cold = tk.applyChatTemplate(conv2, { addGenerationPrompt: true, enableThinking: false, tools: mcTools })
    const tail = tk.eosToken + cold.slice(cold.indexOf('\n<|im_start|>user\n<tool_response>'))
    check('three results extend the cache with exactly their rendered turn', r2.reusedCache && JSON.stringify(r2.inputTokenIds) === JSON.stringify(tk.encode(tail, false)) && (tail.match(/<tool_response>/g) ?? []).length === 3, JSON.stringify(tk.decode(r2.inputTokenIds, false).slice(0, 80)))
  }

  // decoder stream integrity on real BPE with multi-byte content
  const sample = 'Emoji 👍🏽 flag 🇹🇷 combining é́ CJK 世界 done.'
  const ids = tk.encode(sample, false)
  const st = tk.createDecoderStream(true)
  let acc = ''
  for (const id of ids) acc += st.push(id)
  acc += st.flush()
  check('decoder stream == full decode (real vocab)', acc === tk.decode(ids), JSON.stringify(acc.slice(0, 40)))

  // JSON constrained decoding against the real vocabulary: token bytes must reconstruct the
  // exact UTF-8 of the text, and a real-tokenized JSON doc must drive the machine to complete.
  const table = new TokenByteTable(tk)
  const doc = '{"name":"Ayşe 👍🏽","n":-1.5e+3,"list":[true,null,{"k":"v"}],"note":"esc \\" \\u00e9 done"}'
  const docIds = tk.encode(doc, false)
  const encBytes = new TextEncoder().encode(doc)
  const gathered: number[] = []
  for (const tid of docIds) {
    const b = table.bytes(tid)
    if (b) gathered.push(...b)
  }
  check('token bytes reconstruct exact UTF-8 (real vocab)', gathered.length === encBytes.length && gathered.every((v, i) => v === encBytes[i]), `${gathered.length}/${encBytes.length} bytes`)
  const jm = new JsonMachine()
  let jmOk = true
  for (const tid of docIds) {
    const b = table.bytes(tid)
    if (!b || !jm.feed(b)) { jmOk = false; break }
  }
  check('machine accepts a real-tokenized JSON doc token-by-token', jmOk && jm.complete)
}

// ── (C2) Ternary-Bonsai-2 tokenizer: parity vs transformers.js AND vs llama.cpp ─────────────
console.log('\n(C2) Ternary-Bonsai-2 tokenizer (real files; auto-skips when not staged)')
{
  const staged2 = ['model-t2-2b-gguf', 'model-t2-4b-gguf', 'model-t2-9b-gguf'].find((d) => existsSync(join(root, 'examples', d, 'tokenizer.json')))
  if (!staged2) console.log('  [skip] no staged Ternary-Bonsai-2 model has tokenizer.json')
  else {
    console.log(`  (using examples/${staged2})`)
    const dir = join(root, 'examples', staged2)
    const config = JSON.parse(readFileSync(join(dir, 'tokenizer_config.json'), 'utf8'))
    const tk = new ChatTokenizer(JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8')), config)
    check('the tokenizer files carry the same template as the GGUF header', config.chat_template === readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8'))
    const { env, AutoTokenizer } = await import('@huggingface/transformers')
    env.allowRemoteModels = false
    env.localModelPath = join(root, 'examples')
    const ref = await AutoTokenizer.from_pretrained(staged2)
    const tools = [{ type: 'function', function: { name: 'get_weather', description: 'Get the weather for a city', parameters: { type: 'object', required: ['city'], properties: { city: { type: 'string' } } } } }]
    const convs: Array<[string, ChatMessage[], unknown[] | undefined]> = [
      ['single user turn', [{ role: 'user', content: 'The capital of France is Paris. The capital of Japan is' }], undefined],
      ['system + history + unicode', [
        { role: 'system', content: 'You are terse.' },
        { role: 'user', content: 'héllo wörld 👍🏽 中文 <tags> & "quotes"' },
        { role: 'assistant', content: 'Reply one.\nSecond line.' },
        { role: 'user', content: 'And again?' },
      ], undefined],
      ['tool round trip', [
        { role: 'user', content: 'Weather in Paris?' },
        { role: 'assistant', content: '', tool_calls: [{ name: 'get_weather', arguments: { city: 'Paris' } }] },
        { role: 'tool', content: '{"temp": 21}' },
      ], tools],
      ['three calls, text before them, three results', [
        { role: 'user', content: 'Weather in Paris, Rome and Oslo?' },
        { role: 'assistant', content: 'Checking all three.', tool_calls: ['Paris', 'Rome', 'Oslo'].map((city) => ({ name: 'get_weather', arguments: { city } })) },
        { role: 'tool', content: '{"temp": 21}' },
        { role: 'tool', content: '{"temp": 18}' },
        { role: 'tool', content: '{"temp": 4}' },
      ], tools],
    ]
    for (const [name, msgs, tl] of convs) {
      for (const thinking of [false, true]) {
        const ours = tk.applyChatTemplate(msgs, { addGenerationPrompt: true, enableThinking: thinking, tools: tl })
        const theirs = ref.apply_chat_template(msgs as never, { add_generation_prompt: true, tokenize: false, enable_thinking: thinking, ...(tl ? { tools: tl } : {}) } as never) as unknown as string
        const ourIds = tk.encode(ours, false)
        const theirIds = Array.from((ref as never as { encode: (t: string, o: object) => number[] }).encode(ours, { add_special_tokens: false }), Number)
        check(`template + encode parity (${name}, thinking=${thinking})`, ours === theirs && JSON.stringify(ourIds) === JSON.stringify(theirIds), `${ourIds.length} ids`)
      }
    }
    check('eos id', tk.eosTokenId === 248046, String(tk.eosTokenId))
    // A third, independent tokenizer: the ids llama.cpp produced for the gate prompt (recorded in
    // the committed fixtures), which is also this template's non-thinking render of one question.
    for (const m of ['2b', '4b', '9b']) {
      const p = JSON.parse(readFileSync(join(root, 'test-fixtures', `forward-t2-${m}-gguf`, 'params.json'), 'utf8')) as { prompt: string; ids: number[] }
      const q = /<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>/.exec(p.prompt)?.[1] ?? ''
      const rendered = tk.applyChatTemplate([{ role: 'user', content: q }], { addGenerationPrompt: true, enableThinking: false })
      check(`${m}: rendered prompt and its ids == llama.cpp`, rendered === p.prompt && JSON.stringify(tk.encode(rendered, false)) === JSON.stringify(p.ids), `${p.ids.length} ids`)
    }
  }
}

// ── (G) thinkBudget: budget-forcing for the think channel ────────────────────────────────────
console.log('\n(G) thinkBudget (budget-forced </think>)')
await (async () => {
  // unit: the counter/forcing state machine
  {
    const b = new ThinkBudget(10, 11, 2, false)
    check('budget: inactive outside think', b.force() === null)
    b.advance(10) // <think> opens (not counted)
    check('budget: open tag does not spend budget', b.force() === null)
    b.advance(7) // 1st think token
    check('budget: under budget stays free', b.force() === null)
    b.advance(8) // 2nd think token -> budget spent
    check('budget: exhausted forces the close id', b.force() === 11)
    b.advance(11) // </think>
    check('budget: after close it never re-arms', b.force() === null)
    const z = new ThinkBudget(10, 11, 0, true)
    check('budget 0 (preopened): forces close immediately', z.force() === 11)
    const n = new ThinkBudget(10, undefined, 0, true)
    check('budget without a close id never forces', n.force() === null)
  }

  // candidate-driven mock (like section D): rank-ordered candidates per step, the filter picks
  const candEngine = (steps: number[][]): Engine => {
    return {
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        const tokens: number[] = []
        for (const step of steps) {
          if (tokens.length >= (o.maxTokens ?? 256)) break
          let chosen: number | null = null
          for (let i = 0; i < step.length && chosen === null; i += 4) {
            const batch = step.slice(i, i + 4)
            const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(batch), new Float32Array(batch.length)) : batch
            for (const b of batch) if ([...perm].includes(b)) { chosen = b; break }
          }
          if (chosen === null) throw new Error('no permitted token')
          if (o.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          o.onToken?.(chosen)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: tokens.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
    } as never
  }

  // e2e on the PRE-OPENED template (Qwen3.5 style): budget 2 cuts a would-be-endless reasoning
  {
    const PREOPEN = [
      "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}",
      "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking %}{{ '<think>\\n' }}{%- else %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
    ].join('')
    const { json: pj, config: pc } = miniTokenizer(PREOPEN)
    const ptk = new ChatTokenizer(pj, pc)
    const cid = (ch: string): number => ptk.encode(ch, false)[0]
    const close = ptk.tokenToId('</think>')!
    // the "model" would reason forever; every step lists </think> as a lower-ranked candidate
    // (standing in for the real engine's full-vocab fallback when it is outside the top-K)
    const steps = [
      [cid('a'), close],
      [cid('b'), close],
      [cid('c'), close], // budget 2 -> the filter forces </think> here
      [cid('o')],
      [cid('k')],
      [ptk.eosTokenId],
    ]
    const chat = await createChat(candEngine(steps), { tokenizer: { json: pj, config: pc } })
    const r = await chat.send([{ role: 'user', content: 'q' }], { think: true, thinkBudget: 2 })
    check('e2e preopen: budget cuts reasoning at 2 tokens', r.thinkText === 'ab', JSON.stringify(r.thinkText))
    check('e2e preopen: the answer continues after the forced close', r.text === 'ok', JSON.stringify(r.text))
    // budget 0: no reasoning at all
    const steps0 = [[cid('a'), close], [cid('y')], [ptk.eosTokenId]]
    const chat0 = await createChat(candEngine(steps0), { tokenizer: { json: pj, config: pc } })
    const r0 = await chat0.send([{ role: 'user', content: 'q' }], { think: true, thinkBudget: 0 })
    check('e2e preopen: budget 0 suppresses reasoning', r0.thinkText === '' && r0.text === 'y', JSON.stringify({ think: r0.thinkText, text: r0.text }))
    // no budget: same scripted model reasons freely until its own close
    const stepsFree = [[cid('a'), close], [cid('b'), close], [cid('c'), close], [close], [cid('o')], [cid('k')], [ptk.eosTokenId]]
    const chatF = await createChat(candEngine(stepsFree), { tokenizer: { json: pj, config: pc } })
    const rF = await chatF.send([{ role: 'user', content: 'q' }], { think: true })
    check('e2e preopen: without a budget reasoning is untouched', rF.thinkText === 'abc' && rF.text === 'ok', JSON.stringify(rF.thinkText))
  }

  // adaptive early stop: unit semantics (observe feeds each step's candidate logits pre-pick)
  {
    const CONF = [9, 3] // gap 6
    const UNSURE = [9, 8] // gap 1
    const b = new ThinkBudget(10, 11, Infinity, true, { gap: 5, window: 3, minTokens: 2 })
    b.observe(CONF); b.advance(7) // spent 1, run 1
    b.observe(CONF); b.advance(7) // spent 2, run 2
    check('early stop: quiet before the window fills', b.force() === null)
    b.observe(CONF) // run 3, spent 2 >= minTokens -> fires
    check('early stop: fires after window consecutive confident steps', b.force() === 11)
    const c = new ThinkBudget(10, 11, Infinity, true, { gap: 5, window: 3, minTokens: 2 })
    c.observe(CONF); c.advance(7); c.observe(CONF); c.advance(7)
    c.observe(UNSURE); c.advance(7) // resets the run
    c.observe(CONF); c.observe(CONF)
    check('early stop: an unconfident step resets the run', c.force() === null)
    const d = new ThinkBudget(10, 11, Infinity, true, { gap: 5, window: 1, minTokens: 50 })
    d.observe(CONF); d.advance(7)
    d.observe(CONF)
    check('early stop: never fires before minTokens', d.force() === null)
  }

  // e2e: a perpetually-confident "model" is cut by the early stop, then answers (vals flow
  // through the real candidateFilter callback)
  {
    const PREOPEN = [
      "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}",
      "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking %}{{ '<think>\\n' }}{%- else %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
    ].join('')
    const { json: pj, config: pc } = miniTokenizer(PREOPEN)
    const ptk = new ChatTokenizer(pj, pc)
    const cid = (ch: string): number => ptk.encode(ch, false)[0]
    const close = ptk.tokenToId('</think>')!
    const gapEngine = (steps: number[][]): Engine => {
      return {
        async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
          const tokens: number[] = []
          for (const step of steps) {
            if (tokens.length >= (o.maxTokens ?? 256)) break
            const vals = Float32Array.from(step, (_, i) => 20 - 10 * i) // top gap 10: always "confident"
            const perm = o.candidateFilter ? [...o.candidateFilter(Uint32Array.from(step), vals)] : step
            let chosen: number | null = null
            for (const b of step) if (perm.includes(b)) { chosen = b; break }
            if (chosen === null) throw new Error('no permitted token')
            if (o.stopTokens?.includes(chosen)) break
            tokens.push(chosen)
            o.onToken?.(chosen)
          }
          return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: tokens.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
        },
        async prefill() { return { prefillMs: 1 } },
        resetCache() {},
      } as never
    }
    const steps = [
      [cid('a'), close],
      [cid('b'), close],
      [cid('c'), close], // window 2 + minTokens 2 satisfied here -> forced close
      [cid('o')],
      [cid('k')],
      [ptk.eosTokenId],
    ]
    const chat = await createChat(gapEngine(steps), { tokenizer: { json: pj, config: pc } })
    const r = await chat.send([{ role: 'user', content: 'q' }], { think: true, thinkEarlyStop: { gap: 5, window: 2, minTokens: 2 } })
    check('e2e early stop: confident run cut, answer continues', r.thinkText === 'ab' && r.text === 'ok', JSON.stringify({ think: r.thinkText, text: r.text }))
    // without early stop the same model reasons until its own close
    const stepsFree = [[cid('a'), close], [cid('b'), close], [close], [cid('o')], [cid('k')], [ptk.eosTokenId]]
    const rF = await (await createChat(gapEngine(stepsFree), { tokenizer: { json: pj, config: pc } })).send([{ role: 'user', content: 'q' }], { think: true })
    check('e2e early stop: off by default', rF.thinkText === 'ab' && rF.text === 'ok', JSON.stringify(rF.thinkText))
  }

  // e2e on the standard template (model opens <think> itself): the open tag is not counted
  {
    const { json: gj, config: gc } = miniTokenizer()
    const gtk = new ChatTokenizer(gj, gc)
    const cid = (ch: string): number => gtk.encode(ch, false)[0]
    const open = gtk.tokenToId('<think>')!
    const close = gtk.tokenToId('</think>')!
    const steps = [
      [open],
      [cid('a'), close],
      [cid('b'), close], // budget 1 -> forced close here
      [cid('z')],
      [gtk.eosTokenId],
    ]
    const chat = await createChat(candEngine(steps), { tokenizer: { json: gj, config: gc } })
    const r = await chat.send([{ role: 'user', content: 'q' }], { think: true, thinkBudget: 1 })
    check('e2e self-opened: open tag uncounted, budget 1 leaves 1 think token', r.thinkText === 'a' && r.text === 'z', JSON.stringify({ think: r.thinkText, text: r.text }))
  }
})()


// ── (K) audit regressions (0.19.1) ───────────────────────────────────────────
console.log('\n(K) 0.19.1 audit regressions')
await (async () => {
  const enc = new TextEncoder()
  const bo = ToolBodyMachine.bytesOf

  // observe() counts at most once per emitted step: the engine's full-vocab walk re-invokes the
  // candidate filter once per 512-token batch, and those calls must not eat the early-stop window.
  {
    const b = new ThinkBudget(10, 11, 99, true, { gap: 5, window: 2, minTokens: 0 })
    b.observe([9, 1])
    b.observe([9, 1])
    b.observe([9, 1]) // same step re-invocations: window 2 must NOT be satisfied
    check('observe: batch re-invocations count once', b.force() === null)
    b.advance(7) // a think token emits -> next step
    b.observe([9, 1]) // second confident STEP -> window 2 met
    check('observe: two confident STEPS fire the early stop', b.force() === 11)
  }

  // Exhausted declared keys close the door: duplicates and post-exhaustion params rejected.
  {
    const props = new Map([[bo('get'), { keys: [bo('q')], required: [bo('q')], schemas: new Map<string, JsonSchema>() }]])
    const feed = (s: string): boolean => new ToolBodyMachineXml([bo('get')], props).feed(enc.encode(s))
    check('xml keys: duplicate parameter rejected', !feed('<function=get>\n<parameter=q>\nx\n</parameter>\n<parameter='))
    check('xml keys: close after exhausting keys still fine', (() => { const m = new ToolBodyMachineXml([bo('get')], props); return m.feed(enc.encode('<function=get>\n<parameter=q>\nx\n</parameter>\n</function>')) && m.complete })())
    const noProps = new Map([[bo('go'), { keys: [], required: [], schemas: new Map<string, JsonSchema>() }]])
    const m2 = new ToolBodyMachineXml([bo('go')], noProps)
    check('xml keys: schema-less tool keeps permissive keys', m2.feed(enc.encode('<function=go>\n<parameter=any>\nv\n</parameter>\n</function>')) && m2.complete)
  }

  // Whitespace after a completed json-mode value is capped at the canonical newline.
  {
    const props = new Map([[bo('f'), { keys: [bo('n')], required: [], schemas: new Map([[bo('n'), { type: 'number' } as JsonSchema]]) }]])
    const feed = (s: string): boolean => new ToolBodyMachineXml([bo('f')], props).feed(enc.encode(s))
    check('json value ws: single canonical newline ok', feed('<function=f>\n<parameter=n>\n42\n</parameter>'))
    check('json value ws: runaway whitespace rejected', !feed('<function=f>\n<parameter=n>\n42\n\n'))
    check('json value ws: number still extends past completeness', feed('<function=f>\n<parameter=n>\n425\n</parameter>'))
  }

  // oneOf params route through the JsonMachine (were unconstrained raw text).
  {
    const shape: JsonSchema = { oneOf: [
      { type: 'object', additionalProperties: false, properties: { kind: { type: 'string', enum: ['a'] }, v: { type: 'integer' } }, required: ['kind'] },
      { type: 'object', additionalProperties: false, properties: { kind: { type: 'string', enum: ['b'] }, v: { type: 'integer' } }, required: ['kind'] },
    ] }
    const props = new Map([[bo('f'), { keys: [bo('s')], required: [], schemas: new Map([[bo('s'), shape]]) }]])
    const feed = (s: string): boolean => new ToolBodyMachineXml([bo('f')], props).feed(enc.encode(s))
    check('oneOf param: valid discriminated object accepted', feed('<function=f>\n<parameter=s>\n{"kind": "a", "v": 1}\n</parameter>'))
    check('oneOf param: non-JSON garbage now rejected', !feed('<function=f>\n<parameter=s>\njunk'))
    const XT: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', properties: { s: shape } } } }]
    const parsed = parseToolCallXml('<function=f>\n<parameter=s>\n{"kind": "a", "v": 1}\n</parameter>\n</function>', XT)
    check('oneOf param: parse returns the OBJECT, not a string', parsed.name === 'f' && typeof parsed.arguments.s === 'object' && (parsed.arguments.s as { kind: string }).kind === 'a')
  }

  // makeToolFilter: body text may never spell out the close marker (the splitter scans TEXT), and
  // XML setup fails loudly on unenforceable schemas.
  {
    const { makeToolFilter } = await import('../src/chat/tools')
    const M = new Map<number, Uint8Array>([
      [100, enc.encode('</')], [101, enc.encode('tool')], [102, enc.encode('_call')], [103, enc.encode('>')],
      [104, enc.encode('x')], [105, enc.encode('\n<function=f>\n<parameter=q>\nsee ')],
    ])
    const tbl = { bytes: (id: number) => M.get(id) ?? null } as unknown as TokenByteTable
    const tool: ChatTool = { type: 'function', function: { name: 'f', parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] } } }
    const prep = { tools: [tool], ids: { open: 1, close: 2, eos: 3 }, forced: null, format: 'xml' as const }
    const f = makeToolFilter(tbl, prep)
    f.advance(1) // <tool_call> opens the body
    for (const id of [105, 100, 101, 102]) { check(`close-in-value: token ${id} legal en route`, f.filter([id, 104]).includes(id)); f.advance(id) }
    const last = f.filter([103, 104])
    check("close-in-value: the '>' completing </tool_call> as TEXT is rejected", !last.includes(103) && last.includes(104))
    // string minLength / maxLength in the XML format: enforced on the raw value (code points,
    // scaffold newlines not counted), where setup used to refuse the tool
    const lenTool: ChatTool = { type: 'function', function: { name: 'g', parameters: { type: 'object', properties: { s: { type: 'string', minLength: 2, maxLength: 4 } } } } }
    let threw = false
    try { makeToolFilter(tbl, { ...prep, tools: [lenTool] }) } catch { threw = true }
    check('xml setup: a string param with minLength/maxLength is accepted', !threw)
    {
      const lp = new Map([[bo('g'), { keys: [bo('s')], required: [], schemas: new Map([[bo('s'), { type: 'string', minLength: 2, maxLength: 4 } as JsonSchema]]) }]])
      const mk = (s: string): ToolBodyMachineXml => { const m = new ToolBodyMachineXml([bo('g')], lp); m.feed(enc.encode('<function=g>\n<parameter=s>\n')); return Object.assign(m, { ok: m.feed(enc.encode(s)) }) }
      const ok = (s: string): boolean => (mk(s) as unknown as { ok: boolean }).ok
      check('xml length: a value inside the bounds closes', ok('abc\n</parameter>\n</function>'))
      check('xml length: exactly maxLength closes', ok('abcd\n</parameter>'))
      check('xml length: one past maxLength is rejected', !ok('abcde'))
      check('xml length: at maxLength only the scaffold newline is next', mk('abcd').forcedNext() === 0x0a && mk('abc').forcedNext() === -1)
      check('xml length: below minLength cannot close', !ok('a\n</parameter>'))
      check('xml length: exactly minLength closes', ok('ab\n</parameter>'))
      check('xml length: code points, not bytes', ok('çğşı\n</parameter>') && !ok('çğşıö'))
      check('xml length: a closer look-alike inside the value still counts', ok('a<b\n</parameter>') && !ok('a</pa!'))
      check('xml length: a value closed without the newline', ok('abcd</parameter>') && !ok('a</parameter>'))
      const un = new Map([[bo('g'), { keys: [bo('s')], required: [], schemas: new Map([[bo('s'), { type: 'string' } as JsonSchema]]) }]])
      const mu = new ToolBodyMachineXml([bo('g')], un)
      check('xml length: an unbounded string is unchanged', mu.feed(enc.encode('<function=g>\n<parameter=s>\n' + 'x'.repeat(500) + '\n</parameter>\n</function>')) && mu.complete)
    }
    const badEnum: ChatTool = { type: 'function', function: { name: 'h', parameters: { type: 'object', properties: { s: { enum: ['ok', ''] } } } } }
    threw = false
    try { makeToolFilter(tbl, { ...prep, tools: [badEnum] }) } catch { threw = true }
    check('xml setup: empty-string enum literal fails loudly', threw)
  }
})()

// ── (L) Ternary-Bonsai-2 templates (the real template text, offline tokenizer) ───────────────
console.log('\n(L) Ternary-Bonsai-2 chat templates')
await (async () => {
  const tmpl = (name: string): string => readFileSync(join(root, 'test-fixtures', 'templates', `${name}.jinja`), 'utf8')
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  /** A chat over the mock engine that also records the options of each generate call. */
  const setup = async (name: string) => {
    const { json, config } = miniTokenizer(tmpl(name))
    const tk = new ChatTokenizer(json, config)
    const engine = mockEngine(tk)
    const opts: GenerateOptions[] = []
    const gen = engine.generate.bind(engine)
    engine.generate = (ids: number[], o: GenerateOptions = {}) => {
      opts.push(o)
      return gen(ids, o)
    }
    return { tk, engine, opts, chat: await createChat(engine, { tokenizer: { json, config } }) }
  }

  // 2B / 4B / 9B template
  {
    const { tk, engine, opts, chat } = await setup('ternary-bonsai-2')
    const off = tk.applyChatTemplate([U('hi')], { enableThinking: false })
    const on = tk.applyChatTemplate([U('hi')], { enableThinking: true })
    check('small: thinking off closes the think block in the prompt', off === '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', JSON.stringify(off))
    check('small: thinking on pre-opens the think block', on === '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n', JSON.stringify(on))
    check('small: reasoning effort and preserve-thinking are ignored by this template',
      tk.applyChatTemplate([U('hi')], { enableThinking: true, reasoningEffort: 'medium', preserveThinking: false }) === on)
    engine.script(['weighing it\n</think>\n\nFour.'])
    const r = await chat.send([U('2+2?')], { think: true, ...BONSAI2_SAMPLING.thinking })
    check('small: a thinking turn splits reasoning from the reply', r.text.trim() === 'Four.' && r.thinkText.trim() === 'weighing it', JSON.stringify([r.text, r.thinkText]))
    const o = opts[0]
    check('small: the card sampling reaches the engine (temperature 1, 64-token penalty window)',
      o.temperature === 1 && o.topP === 0.95 && o.topK === 20 && o.presencePenalty === 1 && o.penaltyLastN === 64, JSON.stringify([o.temperature, o.topP, o.topK, o.presencePenalty, o.penaltyLastN]))
    // tools: the template instructs the XML call format; a scripted XML call parses
    const tools: ChatTool[] = [{ type: 'function', function: { name: 'get_weather', description: 'Weather for a city', parameters: { type: 'object', required: ['city'], properties: { city: { type: 'string' } } } } }]
    engine.script(['<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>'])
    const t = await chat.send([U('Weather in Paris?')], { tools })
    check('small: XML tool call parsed', t.toolCalls.length === 1 && t.toolCalls[0].name === 'get_weather' && (t.toolCalls[0].arguments as { city?: string }).city === 'Paris', JSON.stringify(t.toolCalls))
    check('small: non-thinking preset', BONSAI2_SAMPLING.nonThinking.temperature === 0.7 && BONSAI2_SAMPLING.nonThinking.presencePenalty === 1.5)
  }

  // Bonsai-27B (1-bit hybrid): thinking = the GGUF header's values (its manifest's `sampling`), non-thinking = the card's
  {
    const { engine, opts, chat } = await setup('ternary-bonsai-2')
    const mf = JSON.parse(readFileSync(join(root, 'models', 'bonsai-27b-gguf', 'manifest.json'), 'utf8')).sampling
    check('Bonsai-27B: thinking preset == the committed manifest\'s sampling (the GGUF header)', Object.keys(mf).length === 3 && (['temperature', 'topP', 'topK'] as const).every((k) => BONSAI_27B_SAMPLING.thinking[k] === mf[k]), JSON.stringify([BONSAI_27B_SAMPLING.thinking, mf]))
    const n = BONSAI_27B_SAMPLING.nonThinking
    check('Bonsai-27B: non-thinking preset is the card\'s (temperature 0.5, top-p 0.85, top-k 20)', n.temperature === 0.5 && n.topP === 0.85 && n.topK === 20 && Object.keys(n).length === 3)
    engine.script(['Four.'])
    const before = opts.length
    await chat.send([U('2+2?')], { ...BONSAI_27B_SAMPLING.nonThinking })
    const o = opts[before]
    check('Bonsai-27B: the non-thinking preset reaches the engine', o?.temperature === 0.5 && o?.topP === 0.85 && o?.topK === 20, JSON.stringify(o && [o.temperature, o.topP, o.topK]))
  }

  // 2-27B / 2.5-27B template: reasoning_effort and preserve_thinking
  {
    const { tk, engine, chat } = await setup('ternary-bonsai-2-27b')
    const XHIGH = 'Reasoning effort is set to xhigh.'
    const LOW = 'Reasoning effort is set to low.'
    const r = (o: Parameters<ChatTokenizer['applyChatTemplate']>[1], msgs: ChatMessage[] = [U('hi')]): string => tk.applyChatTemplate(msgs, o)
    check('27B: thinking on, no effort given -> the xhigh instruction (the template default)', r({ enableThinking: true }).startsWith(`<|im_start|>system\n${XHIGH}`))
    check('27B: effort medium -> no instruction, no system block', r({ enableThinking: true, reasoningEffort: 'medium' }) === '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n')
    check('27B: effort low -> the low instruction', r({ enableThinking: true, reasoningEffort: 'low' }).includes(LOW))
    check('27B: thinking off -> no instruction whatever the effort', !r({ enableThinking: false, reasoningEffort: 'xhigh' }).includes('Reasoning effort'))
    const sys = r({ enableThinking: true, reasoningEffort: 'xhigh' }, [{ role: 'system', content: 'Be terse.' }, U('hi')])
    check('27B: the instruction goes before the system message', sys.startsWith(`<|im_start|>system\n${XHIGH}`) && sys.includes('\n\nBe terse.<|im_end|>'), JSON.stringify(sys.slice(0, 60)))
    let threw = false
    try { r({ enableThinking: true, reasoningEffort: 'huge' as never }) } catch { threw = true }
    check('27B: an unknown effort is rejected by the template', threw)
    const hist: ChatMessage[] = [U('q1'), { role: 'assistant', content: 'A1', reasoning_content: 'R1' }, U('q2')]
    check('27B: past reasoning is kept by default', r({ enableThinking: false }, hist).includes('<|im_start|>assistant\n<think>\nR1\n</think>\n\nA1<|im_end|>'))
    check('27B: preserveThinking false drops it', r({ enableThinking: false, preserveThinking: false }, hist).includes('<|im_start|>assistant\nA1<|im_end|>'))
    // send() passes both through to the cold render
    engine.script(['ok\n</think>\n\nA2'])
    const s1 = await chat.send(hist, { think: true, reasoningEffort: 'low', preserveThinking: false })
    const want = tk.encode(r({ enableThinking: true, reasoningEffort: 'low', preserveThinking: false }, hist), false)
    check('27B: send() renders with the turn\'s effort and preserve setting', JSON.stringify(s1.inputTokenIds) === JSON.stringify(want))
    check('27B: countTokens takes the same options', chat.countTokens(hist, { think: true, reasoningEffort: 'low', preserveThinking: false }) === want.length)
    // Non-thinking cache reuse is token-exact against a cold render of the whole conversation:
    // this template keeps the (empty) think block of past turns, which is what the cache holds.
    chat.reset()
    engine.calls.length = 0
    engine.script(['First answer.', 'Second answer.'])
    const a = await chat.send([U('one')])
    const conv: ChatMessage[] = [U('one'), { role: 'assistant', content: a.text }, U('two')]
    const b = await chat.send(conv)
    const cached = [...engine.calls[0].ids, ...a.tokens, ...engine.calls[1].ids]
    const cold = tk.encode(r({ enableThinking: false }, conv), false)
    check('27B: second turn extends the cache', b.reusedCache === true)
    check('27B: cached tokens == a cold render of the conversation', JSON.stringify(cached) === JSON.stringify(cold), `${cached.length} vs ${cold.length}`)
  }
})()

console.log('\n(M) pictures in messages')
await (async () => {
  const tmpl = readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8')
  const { json, config } = miniTokenizer(tmpl)
  const tk = new ChatTokenizer(json, config)
  const PAD = tk.tokenToId('<|image_pad|>') as number
  const HID = 4
  // a stand-in encoder: a picture is {nx, ny}; its rows are filled with a value of its own
  let encodes = 0
  const vision = { encode: async (im: { nx: number; ny: number; v: number }) => (encodes++, { rows: new Float32Array(im.nx * im.ny * HID).fill(im.v), grid: [im.nx, im.ny] as [number, number], tokens: im.nx * im.ny }) }
  const mk = async (withVision = true) => {
    const engine = mockEngine(tk)
    const opts: GenerateOptions[] = []
    const gen = engine.generate.bind(engine)
    engine.generate = (ids: number[], o: GenerateOptions = {}) => (opts.push(o), gen(ids, o))
    const pre: Array<{ embeds?: unknown[] } | undefined> = []
    const pf = engine.prefill.bind(engine)
    engine.prefill = ((ids: number[], o?: { embeds?: unknown[] }) => (pre.push(o), pf(ids))) as never
    return { engine, opts, pre, chat: await createChat(engine, { tokenizer: { json, config }, ...(withVision ? { vision: vision as never } : {}) }) }
  }
  const imgA = { nx: 3, ny: 2, v: 1 }, imgB = { nx: 2, ny: 2, v: 2 }
  const withImg = (img: unknown, text: string): ChatMessage => ({ role: 'user', content: [{ type: 'image', image: img }, { type: 'text', text }] })
  // what the template itself renders for a message with parts, placeholders widened by hand
  const widen = (ids: number[], counts: number[]): number[] => { let k = 0; return ids.flatMap((t) => (t === PAD ? new Array(counts[k++]).fill(PAD) : [t])) }

  const { engine, opts, chat } = await mk()
  engine.script(['A red box.', 'Yes.', 'Two of them.', 'Fresh.'])
  const u1 = withImg(imgA, 'What is this?')
  const r1 = await chat.send([u1])
  const native = tk.encode(tk.applyChatTemplate([u1], { enableThinking: false }), false)
  check('a picture renders as the template renders it, one placeholder per image token', JSON.stringify(r1.inputTokenIds) === JSON.stringify(widen(native, [6])), `${r1.inputTokenIds.length} ids`)
  const e1 = opts[0].embeds
  check('the engine gets the rows at the first placeholder', e1?.length === 1 && r1.inputTokenIds[e1[0].at] === PAD && r1.inputTokenIds[e1[0].at - 1] !== PAD && e1[0].rows.length === 6 * HID && e1[0].grid.join() === '3,2')
  check('countTokens counts the image tokens', chat.countTokens([u1]) === r1.inputTokenIds.length, `${chat.countTokens([u1])}`)

  // a text follow-up extends the cache; the picture is not encoded again and not sent again
  const a1: ChatMessage = { role: 'assistant', content: r1.text }
  const r2 = await chat.send([u1, a1, { role: 'user', content: 'Sure?' }])
  check('text follow-up: cache reused, no rows in the delta, one encode in all', r2.reusedCache && opts[1].embeds === undefined && encodes === 1)
  // a second picture in the next user turn: rows placed relative to the delta
  const a2: ChatMessage = { role: 'assistant', content: r2.text }
  const u3 = withImg(imgB, 'And this?')
  const r3 = await chat.send([u1, a1, { role: 'user', content: 'Sure?' }, a2, u3])
  const e3 = opts[2].embeds
  check('second picture in a follow-up: cache reused, rows placed inside the delta', r3.reusedCache && e3?.length === 1 && r3.inputTokenIds[e3[0].at] === PAD && r3.inputTokenIds.filter((t) => t === PAD).length === 4 && e3[0].rows[0] === 2 && encodes === 2)

  // snapshot: the pictures travel with it; after a restore the same picture (encoded again by
  // the caller's encoder, same values) still extends the cache
  const snap = await chat.save()
  check('snapshot lists the pictures per committed message', snap?.images?.map((x) => x.length).join() === '1,0,0,0,1,0')
  const other = await mk()
  await other.chat.restore(structuredClone(snap) as never)
  other.engine.script(['Still two.'])
  const conv4: ChatMessage[] = [u1, a1, { role: 'user', content: 'Sure?' }, a2, u3, { role: 'assistant', content: r3.text }, { role: 'user', content: 'Count?' }]
  const r4 = await other.chat.send(conv4.map((m) => (m === u1 ? withImg({ ...imgA }, 'What is this?') : m)))
  check('after restore: a picture with the same values extends the cache', r4.reusedCache === true)

  // another picture where the first one was: not the same conversation
  engine.script(['Fresh.'])
  const r5 = await chat.send([withImg({ nx: 3, ny: 2, v: 9 }, 'What is this?'), a1, { role: 'user', content: 'Sure?' }])
  check('a different picture in the history: full prefill with its rows', !r5.reusedCache && opts[3].embeds?.length === 1 && opts[3].embeds[0].rows[0] === 9)

  // two pictures in one message, in order; prewarm passes rows too
  const two = await mk()
  two.engine.script(['Both.'])
  const m2: ChatMessage = { role: 'user', content: [{ type: 'text', text: 'Compare ' }, { type: 'image', image: imgA }, { type: 'text', text: ' with ' }, { type: 'image', image: imgB }] }
  const r6 = await two.chat.send([m2])
  const e6 = two.opts[0].embeds
  check('two pictures in one message keep their order', e6?.length === 2 && e6[0].rows[0] === 1 && e6[1].rows[0] === 2 && e6[1].at === e6[0].at + 6 + tk.encode('<|vision_end|> with <|vision_start|>', false).length, JSON.stringify(e6?.map((x) => x.at)))
  check('two pictures: ids == the template render widened', JSON.stringify(r6.inputTokenIds) === JSON.stringify(widen(tk.encode(tk.applyChatTemplate([m2], { enableThinking: false }), false), [6, 4])))
  await two.chat.prewarm([m2])
  check('prewarm passes the rows', (two.pre[0]?.embeds?.length ?? 0) === 2 && two.engine.prefills[0].filter((t) => t === PAD).length === 10)

  // an already encoded picture needs no encoder; a source does
  const bare = await mk(false)
  bare.engine.script(['Ok.'])
  const enc = await vision.encode(imgA)
  const r7 = await bare.chat.send([withImg(enc, 'Hi')])
  check('an encoded picture works without an encoder', bare.opts[0].embeds?.[0].rows === enc.rows && r7.text === 'Ok.')
  const throws = async (f: () => Promise<unknown>): Promise<string> => { try { await f(); return '' } catch (e) { return String((e as Error).message) } }
  check('a picture source without an encoder is refused', /createVision/.test(await throws(() => bare.chat.send([withImg(imgA, 'Hi')]))))
  check('the placeholder typed as text is refused', /placeholder/.test(await throws(() => chat.send([{ role: 'user', content: 'look <|image_pad|> here' }]))))
  check('countTokens refuses a picture that was never encoded', /already encoded/.test((() => { try { chat.countTokens([withImg({ nx: 1, ny: 1, v: 0 }, 'x')]); return '' } catch (e) { return String((e as Error).message) } })()))
  // a model without the placeholder token takes no pictures
  const plain = miniTokenizer()
  const plainChat = await createChat(mockEngine(new ChatTokenizer(plain.json, plain.config)), { tokenizer: plain, vision: vision as never })
  check('a text-only template refuses pictures', /no image placeholder/.test(await throws(() => plainChat.send([withImg(imgA, 'Hi')]))))
})()

// ── (N) JSON Schema: $ref, nullable values, const, anyOf ─────────────────────────────────────
console.log('\n(N) JSON Schema: $ref, nullable, const, anyOf')
await (async () => {
  const { resolveJsonSchema } = await import('../src/chat/json')
  const enc = new TextEncoder()
  const err = (fn: () => unknown): string => { try { fn(); return '' } catch (e) { return (e as Error).message } }
  const feed = (schema: JsonSchema, text: string): { ok: boolean; complete: boolean } => {
    const m = new JsonMachine(schema)
    const ok = m.feed(enc.encode(text))
    return { ok, complete: ok && m.complete }
  }
  const valid = (schema: JsonSchema): string => err(() => validateJsonSchema(schema))
  const obj = (properties: Record<string, JsonSchema>, required: string[] = Object.keys(properties)): JsonSchema => ({ type: 'object', additionalProperties: false, required, properties })

  // $ref
  const CITY: JsonSchema = obj({ name: { type: 'string' }, population: { type: 'integer', minimum: 0 } })
  const REF: JsonSchema = { ...obj({ home: { $ref: '#/$defs/City' }, visited: { type: 'array', maxItems: 2, items: { $ref: '#/$defs/City' } } }), $defs: { City: CITY } }
  check('$ref: a schema with $defs validates', valid(REF) === '', valid(REF))
  check('$ref: the definition is enforced where it is referenced', feed(REF, '{"home":{"name":"A","population":1},"visited":[{"name":"B","population":2}]}').complete && !feed(REF, '{"home":{"x').ok && !feed(REF, '{"home":{"name":"A","population":"').ok && !feed(REF, '{"home":{"name":"A","population":-1').ok)
  check('$ref: a referenced item schema is enforced in arrays', !feed(REF, '{"home":{"name":"A","population":1},"visited":[{"q').ok && !feed(REF, '{"home":{"name":"A","population":1},"visited":[{"name":"B","population":2},{"name":"C","population":3},').ok)
  const resolved = resolveJsonSchema(REF)
  check('$ref: resolving inlines the definition once (one shared object) and drops $defs', !('$defs' in resolved) && resolved.properties?.home === resolved.properties?.visited.items && resolved.properties?.home.properties?.name.type === 'string')
  check('$ref: resolving is idempotent and leaves the input untouched', resolveJsonSchema(resolved) === resolved && (REF.properties?.home as JsonSchema).$ref === '#/$defs/City' && '$defs' in REF)
  const DEFS: JsonSchema = { type: 'object', required: ['a'], properties: { a: { $ref: '#/definitions/A' } }, definitions: { A: { type: 'boolean' } } }
  check('$ref: #/definitions/<name> works too', feed(DEFS, '{"a":true}').complete && !feed(DEFS, '{"a":1').ok)
  const ESC: JsonSchema = { type: 'object', required: ['a'], properties: { a: { $ref: '#/$defs/x~1y~0z' }, b: { $ref: '#/$defs/sp%20ace' } }, $defs: { 'x/y~z': { type: 'integer' }, 'sp ace': { type: 'null' } } }
  check('$ref: JSON-pointer escapes (~1, ~0) and percent-encoding in a name', feed(ESC, '{"a":3,"b":null}').complete && !feed(ESC, '{"a":"').ok)
  const ROOTREF: JsonSchema = { $ref: '#/$defs/Args', $defs: { Args: obj({ q: { type: 'string' } }) } }
  check('$ref: a root that is itself a reference', valid(ROOTREF) === '' && feed(ROOTREF, '{"q":"x"}').complete && !feed(ROOTREF, '[').ok)
  check('$ref: annotations beside a $ref are fine', valid({ type: 'object', properties: { a: { $ref: '#/$defs/A', description: 'the a', title: 'A' } }, $defs: { A: { type: 'string' } } } as JsonSchema) === '')
  check('$ref: a constraining keyword beside a $ref throws, naming it', /\$ref at schema\.properties\.a cannot be combined with type/.test(valid({ type: 'object', properties: { a: { $ref: '#/$defs/A', type: 'string' } }, $defs: { A: { type: 'string' } } } as JsonSchema)))
  check('$ref: an unknown definition throws', /\$ref "#\/\$defs\/Nope" at schema\.properties\.a names no definition/.test(valid({ type: 'object', properties: { a: { $ref: '#/$defs/Nope' } }, $defs: {} })))
  check('$ref: no $defs at all throws the same way', /names no definition/.test(valid({ type: 'object', properties: { a: { $ref: '#/$defs/A' } } })))
  for (const r of ['https://example.com/s.json', 'other.json#/$defs/A', '#/properties/a', '#', '#/$defs/A/properties/x'])
    check(`$ref: ${JSON.stringify(r)} is not supported (a clear error)`, /is not supported \(only local references/.test(valid({ type: 'object', properties: { a: { $ref: r } }, $defs: { A: { type: 'string' } } })))
  const t0 = performance.now()
  const selfRef = valid({ type: 'object', properties: { child: { $ref: '#/$defs/Node' } }, $defs: { Node: { type: 'object', properties: { child: { $ref: '#/$defs/Node' } } } } })
  const cycle = valid({ type: 'object', properties: { a: { $ref: '#/$defs/A' } }, $defs: { A: { type: 'array', items: { $ref: '#/$defs/B' } }, B: { type: 'object', properties: { back: { $ref: '#/$defs/A' } } } } })
  const rootCycle = valid({ $ref: '#/$defs/R', $defs: { R: { $ref: '#/$defs/R' } } } as JsonSchema)
  check('$ref: a self-referencing definition throws (recursive schemas are not supported)', /is recursive \(#\/\$defs\/Node -> #\/\$defs\/Node\)/.test(selfRef), selfRef)
  check('$ref: an indirect cycle throws with the chain', /is recursive \(#\/\$defs\/A -> #\/\$defs\/B -> #\/\$defs\/A\)/.test(cycle), cycle)
  check('$ref: a definition that is only a reference to itself throws', /is recursive/.test(rootCycle), rootCycle)
  check('$ref: the recursive cases fail at once (no hang)', performance.now() - t0 < 200, `${(performance.now() - t0).toFixed(1)} ms`)
  // a chain of definitions each referencing the next twice: 2^24 paths, resolved once each
  const chain: Record<string, JsonSchema> = { D24: { type: 'integer' } }
  for (let i = 23; i >= 0; i--) chain[`D${i}`] = { type: 'object', properties: { l: { $ref: `#/$defs/D${i + 1}` }, r: { $ref: `#/$defs/D${i + 1}` } } }
  const t1 = performance.now()
  const deep: JsonSchema = { type: 'object', properties: { top: { $ref: '#/$defs/D0' } }, $defs: chain }
  const deepErr = valid(deep)
  check('$ref: a definition referenced 2^24 times resolves once per definition (no blow-up)', deepErr === '' && performance.now() - t1 < 500 && feed(deep, '{"top":{"l":{"r":{"l":{').ok, `${(performance.now() - t1).toFixed(1)} ms ${deepErr}`)
  check('$ref: an unreferenced definition is not checked (it constrains nothing)', valid({ type: 'object', properties: { a: { type: 'string' } }, $defs: { Unused: { type: 'string', pattern: 'x' } as JsonSchema } }) === '')
  check('$ref: an unsupported keyword inside a referenced definition still throws', /unsupported JSON Schema keyword.*pattern/.test(valid({ type: 'object', properties: { a: { $ref: '#/$defs/S' } }, $defs: { S: { type: 'string', pattern: 'x' } as JsonSchema } })))
  check('$ref: JsonMachine resolves on its own (direct use)', feed({ type: 'object', required: ['a'], properties: { a: { $ref: '#/$defs/A' } }, $defs: { A: { enum: ['x', 'y'] } } }, '{"a":"y"}').complete)

  // nullable
  const NS: JsonSchema = { type: 'object', required: ['s'], additionalProperties: false, properties: { s: { type: ['string', 'null'], maxLength: 3 } } }
  check('nullable: type [string, null] takes a string or null', feed(NS, '{"s":"abc"}').complete && feed(NS, '{"s":null}').complete && !feed(NS, '{"s":1').ok && !feed(NS, '{"s":"abcd').ok && !feed(NS, '{"s":nul}').ok)
  const NI: JsonSchema = { type: 'object', required: ['n'], properties: { n: { type: ['null', 'integer'], minimum: 1, maximum: 9 } } }
  check("nullable: ['null', integer] keeps the integer bounds", feed(NI, '{"n":null}').complete && feed(NI, '{"n":7}').complete && !feed(NI, '{"n":12').ok && !feed(NI, '{"n":true').ok)
  for (const kw of ['anyOf', 'oneOf'] as const) {
    const A: JsonSchema = { type: 'object', required: ['v'], properties: { v: { [kw]: [{ type: 'string', enum: ['a', 'b'] }, { type: 'null', description: 'none' }], description: 'v' } } }
    check(`nullable: ${kw} [schema, {type: 'null'}] is "the schema, or null"`, valid(A) === '' && feed(A, '{"v":"a"}').complete && feed(A, '{"v":null}').complete && !feed(A, '{"v":"c').ok && !feed(A, '{"v":1').ok, valid(A))
  }
  const NREF: JsonSchema = { type: 'object', required: ['c'], properties: { c: { anyOf: [{ $ref: '#/$defs/City' }, { type: 'null' }] } }, $defs: { City: CITY } }
  check('nullable: anyOf [$ref, null] (the Pydantic Optional[Model] shape)', feed(NREF, '{"c":null}').complete && feed(NREF, '{"c":{"name":"A","population":3}}').complete && !feed(NREF, '{"c":{"x').ok)
  const NARR: JsonSchema = { type: 'object', required: ['a'], properties: { a: { type: ['array', 'null'], items: { type: 'integer' }, maxItems: 2 } } }
  check('nullable: an array or null', feed(NARR, '{"a":null}').complete && feed(NARR, '{"a":[1,2]}').complete && !feed(NARR, '{"a":[1,2,').ok)
  check('nullable: a required nullable key is satisfied by null', feed(NS, '{"s":null}').complete && !feed(NS, '{}').ok)
  check('nullable: a nested value of a non-nullable schema still refuses null', !feed(CITY, '{"name":null').ok)
  check('nullable: a list of two non-null types throws', /type \["string","number"\] at schema\.properties\.x is not supported.*two non-null types/.test(valid({ type: 'object', properties: { x: { type: ['string', 'number'] as never } } })))
  check('nullable: a list of three types throws', /is not supported/.test(valid({ type: 'object', properties: { x: { type: ['string', 'number', 'null'] as never } } })))
  check('nullable: a one-type list is that type', feed({ type: 'object', required: ['x'], properties: { x: { type: ['boolean'] as never } } }, '{"x":false}').complete)
  check('nullable: anyOf of two non-null schemas throws (not a discriminated union)', /every anyOf branch must be/.test(valid({ type: 'object', properties: { x: { anyOf: [{ type: 'string' }, { type: 'number' }] } } })))
  check('nullable: two null branches throw', /more than one null branch/.test(valid({ type: 'object', properties: { x: { anyOf: [{ type: 'string' }, { type: 'null' }, { type: 'null' }] } } })))
  check('nullable: only a null branch throws', /no branch besides null/.test(valid({ type: 'object', properties: { x: { anyOf: [{ type: 'null' }] } } })))
  check('nullable: a constraining keyword beside the anyOf throws', /anyOf at schema\.properties\.x cannot combine with other keywords \(got maxLength\)/.test(valid({ type: 'object', properties: { x: { anyOf: [{ type: 'string' }, { type: 'null' }], maxLength: 3 } } } as JsonSchema)))
  check('nullable: the root cannot be nullable', /root at schema cannot be nullable/.test(valid({ type: ['object', 'null'] } as JsonSchema)) && /cannot be nullable/.test(valid({ anyOf: [obj({ a: { type: 'string' } }), { type: 'null' }] })))
  // enum with null
  const EN = (s: JsonSchema): JsonSchema => ({ type: 'object', required: ['u'], properties: { u: s } })
  check("nullable: enum ['a', null] (no type) takes 'a' or null", feed(EN({ enum: ['a', null] }), '{"u":null}').complete && feed(EN({ enum: ['a', null] }), '{"u":"a"}').complete)
  check("nullable: type [string, null] + enum ['a', null] takes null", feed(EN({ type: ['string', 'null'], enum: ['a', null] }), '{"u":null}').complete)
  check("nullable: type [string, null] + enum ['a'] refuses null (null is not a literal)", !feed(EN({ type: ['string', 'null'], enum: ['a'] }), '{"u":n').ok && feed(EN({ type: ['string', 'null'], enum: ['a'] }), '{"u":"a"}').complete)
  check("nullable: type string + enum ['a', null] refuses null (the type does not allow it)", !feed(EN({ type: 'string', enum: ['a', null] }), '{"u":n').ok)
  // const
  check("const: a string const is a one-value enum", feed(EN({ const: 'x' }), '{"u":"x"}').complete && !feed(EN({ const: 'x' }), '{"u":"y').ok && feed(EN({ type: 'string', const: 'x' }), '{"u":"x"}').complete)
  check('const: null', feed(EN({ const: null }), '{"u":null}').complete && !feed(EN({ const: null }), '{"u":"').ok)
  check('const: a number throws', /const at schema\.properties\.u must be a string or null/.test(valid(EN({ const: 5 } as never))))
  check('const: const + enum throws', /const and enum .* cannot be combined/.test(valid(EN({ const: 'a', enum: ['a'] }))))
  check('const: a string const with a non-string type throws', /enum at schema\.properties\.u requires type 'string'/.test(valid(EN({ type: 'integer', const: 'a' } as JsonSchema))))
  // discriminated unions: const tags, anyOf, nullability in shared properties
  const BUL = obj({ type: { const: 'bullets' }, title: { type: 'string' }, items: { type: 'array', items: { type: 'string' } } }, ['type', 'title'])
  const QUO = obj({ type: { const: 'quote' }, quote: { type: 'string' }, title: { type: 'string' } }, ['type', 'quote'])
  for (const kw of ['oneOf', 'anyOf'] as const) {
    const U: JsonSchema = { [kw]: [BUL, QUO] }
    check(`${kw}: const tags make a discriminated union`, valid(U) === '' && feed(U, '{"type":"quote","quote":"Q"}').complete && feed(U, '{"type":"bullets","title":"T","items":[]}').complete && !feed(U, '{"type":"quote","items').ok, valid(U))
  }
  check('anyOf: a union that is not discriminated throws, naming anyOf', /anyOf at schema must be a DISCRIMINATED union/.test(valid({ anyOf: [obj({ a: { type: 'string' } }), obj({ b: { type: 'string' } })] })))
  const NU: JsonSchema = { type: 'object', required: ['s'], properties: { s: { anyOf: [{ $ref: '#/$defs/B' }, { $ref: '#/$defs/Q' }, { type: 'null' }] } }, $defs: { B: BUL, Q: QUO } }
  check('anyOf: a nullable discriminated union (two branches and null)', valid(NU) === '' && feed(NU, '{"s":null}').complete && feed(NU, '{"s":{"type":"quote","quote":"Q"}}').complete && !feed(NU, '{"s":{"type":"x').ok, valid(NU))
  const differ = valid({ oneOf: [obj({ k: { const: 'a' }, v: { type: 'string' } }, ['k']), obj({ k: { const: 'b' }, v: { type: ['string', 'null'] } }, ['k'])] })
  check('union: shared properties that differ only in nullability throw', /property 'v' differs between oneOf branches/.test(differ), differ)

  // format end to end through createChat (the filter on a candidate-driven engine)
  const { json: tj, config: tc } = miniTokenizer()
  const tk = new ChatTokenizer(tj, tc)
  const id = (ch: string): number => tk.encode(ch, false)[0]
  const cand = (steps: number[][]): Engine => ({
    async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
      const tokens: number[] = []
      for (const step of steps) {
        const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
        const chosen = step.find((b) => perm.includes(b))
        if (chosen === undefined) throw new Error('no permitted token')
        if (o.stopTokens?.includes(chosen)) break
        tokens.push(chosen)
        o.onToken?.(chosen)
      }
      return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
    },
    async prefill() { return { prefillMs: 1 } },
    resetCache() {},
  }) as never
  // the "model" wants a quote where the schema says null-or-integer, and a string where a $ref'd
  // enum is required: the filter forces null and the literal
  const SCH: JsonSchema = { type: 'object', required: ['n', 'm'], additionalProperties: false, properties: { n: { type: ['integer', 'null'] }, m: { $ref: '#/$defs/M' } }, $defs: { M: { const: 'ok' } } }
  const chars = (s: string): number[][] => [...s].map((c) => [id('"'), id(c)])
  const steps = [...chars('{"n":'), [id('"'), id('n')], ...chars('ull,"m":'), [id('"')], [id('x'), id('o')], [id('k')], [id('"')], [id('}')], [tk.eosTokenId]]
  const r = await (await createChat(cand(steps), { tokenizer: { json: tj, config: tc } })).send([{ role: 'user', content: 'x' }], { format: { json: { schema: SCH } } })
  check('format e2e: null forced into a nullable integer, a $ref const forced', r.text === '{"n":null,"m":"ok"}' && r.finishReason === 'stop', JSON.stringify(r.text))
})()

// ── (O) tools: several calls per turn, 'required', maxToolCalls, results per call ──────────────
console.log('\n(O) tools: several calls, required, maxToolCalls, nullable parameters, $ref parameters')
await (async () => {
  const enc = new TextEncoder()
  const bo = ToolBodyMachine.bytesOf
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  const T: ChatTool[] = [
    { type: 'function', function: { name: 'get', parameters: { type: 'object', required: ['q'], additionalProperties: false, properties: { q: { type: 'string' } } } } },
    { type: 'function', function: { name: 'add', parameters: { type: 'object', required: ['a', 'b'], additionalProperties: false, properties: { a: { type: 'integer' }, b: { type: 'integer' } } } } },
    { type: 'function', function: { name: 'ping' } },
  ]
  const jcall = (name: string, args: Record<string, unknown>): string => `<tool_call>\n{"name": "${name}", "arguments": ${JSON.stringify(args)}}\n</tool_call>`
  const xcall = (name: string, args: Record<string, unknown>): string => `<tool_call>\n<function=${name}>\n${Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${typeof v === 'string' ? v : JSON.stringify(v)}\n</parameter>\n`).join('')}</function>\n</tool_call>`
  const setups = [
    { fmt: 'json', template: CHATML_TEMPLATE, call: jcall },
    { fmt: 'xml', template: QWEN35_XML_TEMPLATE, call: xcall },
  ] as const
  for (const { fmt, template, call } of setups) {
    const { json, config } = miniTokenizer(template)
    const tk = new ChatTokenizer(json, config)
    // two and three calls in one turn, text between them
    {
      const engine = mockEngine(tk)
      const chat = await createChat(engine, { tokenizer: { json, config } })
      const fired: string[] = []
      engine.script([`Checking.${call('get', { q: 'x' })}\nThen:\n${call('add', { a: 2, b: 3 })}`, 'Done.'])
      const r = await chat.send([U('do two things')], { tools: T, onToolCall: (c) => fired.push(c.name) })
      check(`${fmt}: two calls in one turn, text between them stays text`, r.toolCalls.length === 2 && r.toolCalls[0].name === 'get' && r.toolCalls[0].arguments.q === 'x' && r.toolCalls[1].name === 'add' && r.toolCalls[1].arguments.b === 3 && r.text === 'Checking.\nThen:\n' && r.finishReason === 'tool_calls' && fired.join() === 'get,add', JSON.stringify([r.text, r.toolCalls.map((c) => [c.name, c.arguments])]))
      const asst: ChatMessage = { role: 'assistant', content: r.text, tool_calls: r.toolCalls }
      const r2 = await chat.send([U('do two things'), asst, { role: 'tool', content: 'R1' }, { role: 'tool', content: 'R2' }], { tools: T })
      const delta = tk.decode(r2.inputTokenIds, false)
      check(`${fmt}: two tool messages after the two calls extend the cache`, r2.reusedCache && r2.text === 'Done.' && delta.includes('R1') && delta.includes('R2') && delta.indexOf('R1') < delta.indexOf('R2') && !delta.includes('do two things'), JSON.stringify(delta))
    }
    {
      const engine = mockEngine(tk)
      const chat = await createChat(engine, { tokenizer: { json, config } })
      engine.script([`${call('ping', {})}${call('get', { q: 'y' })}${call('add', { a: 1, b: 1 })}`, 'All three.'])
      const r = await chat.send([U('three')], { tools: T })
      check(`${fmt}: three calls in one turn`, r.toolCalls.map((c) => c.name).join() === 'ping,get,add' && r.text === '' && r.finishReason === 'tool_calls', JSON.stringify(r.toolCalls))
      const conv = [U('three'), { role: 'assistant', content: r.text, tool_calls: r.toolCalls } as ChatMessage]
      const r2 = await chat.send([...conv, { role: 'tool', content: 'A' }, { role: 'tool', content: 'B' }, { role: 'tool', content: 'C' }], { tools: T })
      check(`${fmt}: three tool messages extend the cache`, r2.reusedCache && r2.text === 'All three.')
      let msg = ''
      try { await chat.send([...conv, { role: 'tool', content: 'A' }, { role: 'tool', content: 'B' }], { tools: T }) } catch (e) { msg = (e as Error).message }
      check(`${fmt}: two results for three calls is a clear error`, /messages\[1\] \(assistant\) made 3 tool call\(s\) but 2 tool message\(s\) follow it/.test(msg), msg)
      msg = ''
      try { await chat.send([...conv, { role: 'tool', content: 'A' }, { role: 'tool', content: 'B' }, { role: 'tool', content: 'C' }, { role: 'tool', content: 'D' }, U('more')], { tools: T }) } catch (e) { msg = (e as Error).message }
      check(`${fmt}: four results for three calls is a clear error`, /made 3 tool call\(s\) but 4 tool message\(s\)/.test(msg), msg)
      engine.script(['fine'])
      const r3 = await chat.send([...conv, U('never mind')], { tools: T })
      check(`${fmt}: calls followed directly by a user turn (not run) are accepted as before`, r3.text === 'fine')
    }
    // a cut second call
    {
      const engine = mockEngine(tk)
      const chat = await createChat(engine, { tokenizer: { json, config } })
      const first = call('get', { q: 'x' })
      const text = `${first}${call('add', { a: 4, b: 5 })}`
      const cut = tk.encode(first, false).length + 9
      engine.script([text, 'next'])
      let fired = 0
      const r = await chat.send([U('cut')], { tools: T, maxTokens: cut, onToolCall: () => fired++ })
      check(`${fmt}: a second call cut by maxTokens: the first parsed, the second partial, 'length'`, r.finishReason === 'length' && r.toolCalls.length === 2 && r.toolCalls[0].name === 'get' && r.toolCalls[1].name === '' && r.toolCalls[1].raw.length > 0 && fired === 1 && r.text === '', JSON.stringify(r.toolCalls))
      const r2 = await chat.send([U('cut'), { role: 'assistant', content: '', tool_calls: r.toolCalls }, U('again')], { tools: T })
      check(`${fmt}: ... and the cache is dropped (the next turn full-prefills)`, !r2.reusedCache)
    }
  }

  // toolChoice 'required' and maxToolCalls, through the filter (the "model" prefers the wrong token)
  for (const { fmt, template, call } of setups) {
    const { json, config } = miniTokenizer(template)
    const tk = new ChatTokenizer(json, config)
    const id = (ch: string): number => tk.encode(ch, false)[0]
    const OPEN = tk.tokenToId('<tool_call>') as number, CLOSE = tk.tokenToId('</tool_call>') as number
    // the call's tokens, each step offering a wrong token first ('z' is refused inside these
    // bodies: names and keys are declared, the values are integers or enum-free strings fed
    // after the decoy only where 'z' is not valid)
    const bodySteps = (c: string): number[][] => {
      const inner = c.slice('<tool_call>'.length, -'</tool_call>'.length)
      return [[id('z'), OPEN], ...[...inner].map((ch) => [id('z'), id(ch)]), [id('z'), CLOSE]]
    }
    const plainSteps = (c: string): number[][] => {
      const inner = c.slice('<tool_call>'.length, -'</tool_call>'.length)
      return [[OPEN], ...[...inner].map((ch) => [id(ch)]), [CLOSE]]
    }
    const seen: GenerateOptions[] = []
    const cand = (steps: number[][]): Engine => ({
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        seen.push(o)
        const tokens: number[] = []
        for (const step of steps) {
          if (tokens.length >= (o.maxTokens ?? 512)) break
          const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
          const chosen = step.find((b) => perm.includes(b))
          if (chosen === undefined) throw new Error('no permitted token')
          if (o.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          o.onToken?.(chosen)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
    }) as never
    // required: the model wants prose ('h', 'i') first; the reply is forced to open with a call
    // (to a tool of its choosing), after which text and the end are free again
    {
      const steps = [[id('h'), id('i'), OPEN], ...bodySteps(call('add', { a: 1, b: 2 })).slice(1), [id('o'), tk.eosTokenId], [id('k')], [tk.eosTokenId]]
      const chat = await createChat(cand(steps), { tokenizer: { json, config } })
      const r = await chat.send([U('add')], { tools: T, toolChoice: 'required', think: true })
      check(`${fmt} required: prose refused before the call, the model's tool chosen, text allowed after`, r.toolCalls.length === 1 && r.toolCalls[0].name === 'add' && r.toolCalls[0].arguments.b === 2 && r.text === 'ok' && r.finishReason === 'tool_calls', JSON.stringify([r.text, r.toolCalls]))
      check(`${fmt} required: implies think: false`, !tk.decode(r.inputTokenIds, false).endsWith('<think>\n') && JSON.stringify(seen.at(-1)?.promptLookup) === 'false')
      const none = await createChat(cand([[id('h')], [tk.eosTokenId]]), { tokenizer: { json, config } })
      let msg = ''
      try { await none.send([U('add')], { tools: T, toolChoice: 'required' }) } catch (e) { msg = (e as Error).message }
      check(`${fmt} required: with no call possible the filter permits nothing (never prose)`, /no permitted token/.test(msg), msg)
    }
    // maxToolCalls: the model wants a third call; with maxToolCalls 2 the open marker is refused
    {
      const c1 = call('get', { q: 'a' }), c2 = call('get', { q: 'b' })
      const steps = [...plainSteps(c1), ...plainSteps(c2), [OPEN, tk.eosTokenId]]
      const r = await (await createChat(cand(steps), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxToolCalls: 2 })
      check(`${fmt} maxToolCalls 2: the third <tool_call> is refused, the reply ends`, r.toolCalls.length === 2 && r.finishReason === 'tool_calls', JSON.stringify(r.toolCalls.map((c) => c.arguments)))
      const r0 = await (await createChat(cand([[OPEN, id('n')], [id('o')], [tk.eosTokenId]]), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxToolCalls: 0 })
      check(`${fmt} maxToolCalls 0: no call can open, tools still rendered`, r0.toolCalls.length === 0 && r0.text === 'no' && tk.decode(r0.inputTokenIds, false).includes('"get"'))
      const r3 = await (await createChat(cand([...plainSteps(c1), [OPEN, tk.eosTokenId]]), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxToolCalls: 1, toolChoice: 'required' })
      check(`${fmt} required + maxToolCalls 1: exactly one call`, r3.toolCalls.length === 1)
      const rf = await (await createChat(cand([...plainSteps(c1), [OPEN, tk.eosTokenId]]), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxToolCalls: 1, toolChoice: { name: 'get' } })
      check(`${fmt} forced + maxToolCalls 1`, rf.toolCalls.length === 1 && rf.toolCalls[0].name === 'get')
      const bad = async (o: object): Promise<string> => { try { await (await createChat(cand([]), { tokenizer: { json, config } })).send([U('x')], { tools: T, ...o }); return '' } catch (e) { return (e as Error).message } }
      check(`${fmt} maxToolCalls: -1, 1.5 and NaN throw`, /non-negative integer/.test(await bad({ maxToolCalls: -1 })) && /non-negative integer/.test(await bad({ maxToolCalls: 1.5 })) && /non-negative integer/.test(await bad({ maxToolCalls: NaN })))
      check(`${fmt} maxToolCalls 0 with required or a forced tool throws`, /contradicts toolChoice "required"/.test(await bad({ maxToolCalls: 0, toolChoice: 'required' })) && /contradicts toolChoice/.test(await bad({ maxToolCalls: 0, toolChoice: { name: 'get' } })))
      check(`${fmt} an unknown toolChoice string throws`, /unknown toolChoice 'sometimes'/.test(await bad({ toolChoice: 'sometimes' })))
    }
  }
  // maxToolCalls ignores markers inside a think block (not calls)
  {
    const { makeToolFilter } = await import('../src/chat/tools')
    const tbl = { bytes: () => enc.encode('x') } as unknown as TokenByteTable
    const f = makeToolFilter(tbl, { tools: T, ids: { open: 1, close: 2, eos: 3, thinkOpen: 4, thinkClose: 5 }, forced: null, format: 'json', maxCalls: 1 })
    f.advance(4); f.advance(1); f.advance(5)
    check('maxToolCalls: a <tool_call> inside <think> is not counted', f.filter([1, 9]).includes(1))
    f.advance(1); f.advance(2)
    check('maxToolCalls: after the one call, <tool_call> is refused, everything else permitted', JSON.stringify(f.filter([1, 9, 3])) === '[9,3]')
  }

  // nullable and $ref parameters
  {
    const NT: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', required: ['s', 'n'], additionalProperties: false, properties: {
      s: { type: ['string', 'null'] }, n: { anyOf: [{ type: 'integer', maximum: 9 }, { type: 'null' }] }, u: { $ref: '#/$defs/Unit' }, t: { type: 'string' }, k: { type: ['string', 'null'], maxLength: 2 }, m: { type: ['string', 'null'], minLength: 6 },
    } , $defs: { Unit: { type: ['string', 'null'], enum: ['c', 'f', null] } } } as JsonSchema } }]
    const parsed = parseToolCallXml('<function=f>\n<parameter=s>\nnull\n</parameter>\n<parameter=n>\nnull\n</parameter>\n<parameter=u>\nnull\n</parameter>\n<parameter=t>\nnull\n</parameter>\n</function>', NT)
    check('xml parse: the text null is null for a nullable string, integer and enum; a plain string keeps "null"', parsed.name === 'f' && parsed.arguments.s === null && parsed.arguments.n === null && parsed.arguments.u === null && parsed.arguments.t === 'null', JSON.stringify(parsed.arguments))
    const p2 = parseToolCallXml('<function=f>\n<parameter=s>\nnullx\n</parameter>\n<parameter=n>\n7\n</parameter>\n<parameter=u>\nf\n</parameter>\n</function>', NT)
    check('xml parse: other text stays a string; numbers and a $ref enum coerce as before', p2.arguments.s === 'nullx' && p2.arguments.n === 7 && p2.arguments.u === 'f', JSON.stringify(p2.arguments))
    check('xml parse: a non-nullable string parameter still reads "null" as text (unchanged)', parseToolCallXml('<function=get>\n<parameter=q>\nnull\n</parameter>\n</function>', T).arguments.q === 'null')
    const { makeToolFilter } = await import('../src/chat/tools')
    void makeToolFilter
    // the byte machine, with the props makeToolFilter builds (resolved)
    const { resolveJsonSchema } = await import('../src/chat/json')
    const params = resolveJsonSchema(NT[0].function.parameters as JsonSchema)
    const props = new Map([[bo('f'), { keys: Object.keys(params.properties ?? {}).map(bo), required: ['s', 'n'].map(bo), schemas: new Map(Object.entries(params.properties ?? {}).map(([k, v]) => [bo(k), v])) }]])
    const xm = (s: string): ToolBodyMachineXml & { ok: boolean } => { const m = new ToolBodyMachineXml([bo('f')], props); return Object.assign(m, { ok: m.feed(enc.encode('<function=f>\n' + s)) }) }
    check('xml body: a nullable integer takes null and digits, not text', xm('<parameter=n>\nnull\n</parameter>\n').ok && xm('<parameter=n>\n7\n</parameter>\n').ok && !xm('<parameter=n>\nnone').ok && !xm('<parameter=n>\n12').ok)
    check('xml body: a nullable $ref enum takes its literals and null', xm('<parameter=u>\nnull\n</parameter>\n').ok && xm('<parameter=u>\nc\n</parameter>\n').ok && !xm('<parameter=u>\nx').ok)
    check('xml body: a nullable string with maxLength 2 still takes null (4 characters)', xm('<parameter=k>\nnull\n</parameter>\n').ok && xm('<parameter=k>\nab\n</parameter>\n').ok && !xm('<parameter=k>\nnulx').ok && !xm('<parameter=k>\nabc').ok && !xm('<parameter=k>\nnull!').ok)
    check('xml body: ... with minLength 6, only null closes below it', xm('<parameter=m>\nnull\n</parameter>\n').ok && !xm('<parameter=m>\nnul\n</parameter>').ok && !xm('<parameter=m>\nabcde\n</parameter>').ok && xm('<parameter=m>\nabcdef\n</parameter>\n').ok)
    check('xml body: while the value is on its way to null, the newline is not forced at maxLength', xm('<parameter=k>\nnu').forcedNext() === -1 && xm('<parameter=k>\nnull').forcedNext() === 0x0a)
    let threw = ''
    try { makeToolFilter({ bytes: () => null } as unknown as TokenByteTable, { tools: [{ type: 'function', function: { name: 'g', parameters: { type: 'object', properties: { e: { type: ['string', 'null'], enum: ['null', 'x', null] } } } } }], ids: { open: 1, close: 2, eos: 3 }, forced: null, format: 'xml' }) } catch (e) { threw = (e as Error).message }
    check("xml setup: a nullable enum that lists the string 'null' throws (ambiguous)", /cannot tell from null/.test(threw), threw)
    // JSON format: null is JSON
    const jm = new ToolBodyMachine([bo('f')], new Map([[bo('f'), params]]))
    check('json body: nullable arguments take null', jm.feed(enc.encode('{"name": "f", "arguments": {"s": null, "n": null, "u": "c"}}')) && jm.complete)
    check('json parse: null arguments are null', parseToolCall('{"name": "f", "arguments": {"s": null}}').arguments.s === null)
    // the tools list reaches the template as given ($defs and all), enforcement uses the resolved one
    const { json, config } = miniTokenizer()
    const tk = new ChatTokenizer(json, config)
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json, config } })
    engine.script([jcall('f', { s: null, n: 3, u: 'f' })])
    const r = await chat.send([U('x')], { tools: NT })
    check('json e2e: the prompt renders the declared tool unchanged ($defs and $ref included)', tk.decode(r.inputTokenIds, false).includes('"$defs"') && tk.decode(r.inputTokenIds, false).includes('"$ref": "#/$defs/Unit"'))
    check('json e2e: a call with a null argument', r.toolCalls[0]?.name === 'f' && r.toolCalls[0].arguments.s === null && r.toolCalls[0].arguments.n === 3)
    check('validateTools: a $ref in parameters to a missing definition throws at send', /tools\[0\]\.function\.parameters\.properties\.a/.test((() => { try { validateTools([{ type: 'function', function: { name: 'g', parameters: { type: 'object', properties: { a: { $ref: '#/$defs/Nope' } } } } }], 'auto'); return '' } catch (e) { return (e as Error).message } })()))
    check('validateTools: a nullable parameters root throws', /cannot be nullable|must describe an object/.test((() => { try { validateTools([{ type: 'function', function: { name: 'g', parameters: { type: ['object', 'null'] } as JsonSchema } }], 'auto'); return '' } catch (e) { return (e as Error).message } })()))
  }

  // the real Ternary-Bonsai-2 template (XML): several calls and their results extend the cache
  // token for token (cached == a cold render of the conversation), with a null argument
  {
    const tmpl = readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8')
    const { json, config } = miniTokenizer(tmpl)
    const tk = new ChatTokenizer(json, config)
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json, config } })
    const XT: ChatTool[] = [
      { type: 'function', function: { name: 'get_weather', description: 'Weather for a city', parameters: { type: 'object', required: ['city'], properties: { city: { type: 'string' }, unit: { type: ['string', 'null'], enum: ['c', 'f', null] } } } } },
      { type: 'function', function: { name: 'add', parameters: { type: 'object', required: ['a', 'b'], properties: { a: { type: 'integer' }, b: { type: ['integer', 'null'] } } } } },
    ]
    const u = U('Weather in Paris and Rome, and 2+3?')
    const calls = [{ name: 'get_weather', arguments: { city: 'Paris', unit: null } }, { name: 'get_weather', arguments: { city: 'Rome', unit: 'c' } }, { name: 'add', arguments: { a: 2, b: 3 } }]
    // what the template renders for that assistant turn is what the "model" writes (nulls as the text null)
    const asText = calls.map((c) => ({ ...c, arguments: Object.fromEntries(Object.entries(c.arguments).map(([k, v]) => [k, v === null ? 'null' : v])) }))
    const before = tk.applyChatTemplate([u], { addGenerationPrompt: true, enableThinking: false, tools: XT })
    const withAsst = tk.applyChatTemplate([u, { role: 'assistant', content: '', tool_calls: asText }], { addGenerationPrompt: false, enableThinking: false, tools: XT })
    const reply = withAsst.slice(before.length).replace(/<\|im_end\|>\n$/, '')
    engine.script([reply, 'Paris is sunny, Rome is 18 C, and 2+3 = 5.'])
    const r1 = await chat.send([u], { tools: XT })
    check('real XML template: three calls parsed, a null argument read as null', r1.toolCalls.length === 3 && r1.toolCalls[0].arguments.unit === null && r1.toolCalls[1].arguments.unit === 'c' && r1.toolCalls[2].arguments.b === 3, JSON.stringify(r1.toolCalls.map((c) => c.arguments)))
    const conv: ChatMessage[] = [u, { role: 'assistant', content: r1.text, tool_calls: r1.toolCalls }, { role: 'tool', content: 'sunny' }, { role: 'tool', content: '18 C' }, { role: 'tool', content: '5' }]
    const r2 = await chat.send(conv, { tools: XT })
    const cached = [...engine.calls[0].ids, ...r1.tokens, ...engine.calls[1].ids]
    let cold: number[] = []
    let coldErr = ''
    try { cold = tk.encode(tk.applyChatTemplate(conv.map((m) => (m.tool_calls ? { ...m, tool_calls: asText } : m)), { addGenerationPrompt: true, enableThinking: false, tools: XT }), false) } catch (e) { coldErr = (e as Error).message }
    check('real XML template: the three results extend the cache', r2.reusedCache === true)
    check('real XML template: cached tokens == a cold render of the conversation (null rendered as the text null)', coldErr === '' && JSON.stringify(cached) === JSON.stringify(cold), coldErr || `${cached.length} vs ${cold.length}`)
    check('real XML template: countTokens renders a history with a null argument', chat.countTokens(conv, { tools: XT }) === cold.length)
    let jinjaErr = ''
    try { tk.applyChatTemplate(conv, { addGenerationPrompt: true, enableThinking: false, tools: XT }) } catch (e) { jinjaErr = (e as Error).message }
    check('real XML template: (the template itself cannot render a null argument, which is why the chat renders it as text)', /NullValue/.test(jinjaErr), jinjaErr)
    // two results for three calls
    let msg = ''
    try { await chat.send(conv.slice(0, 4), { tools: XT }) } catch (e) { msg = (e as Error).message }
    check('real XML template: a missing result is a clear error', /made 3 tool call\(s\) but 2 tool message\(s\)/.test(msg), msg)
  }
})()

// ── (Q) XML tool arguments with keys that name Object.prototype members ─────────────────────
console.log('\n(Q) XML tool arguments: own keys only')
{
  // JSON.parse makes "__proto__" an own key, as a schema loaded from JSON has it
  const props = JSON.parse('{"toString": {"type": "integer"}, "constructor": {"type": "string"}, "__proto__": {"type": "object"}, "q": {"type": "string"}}')
  const T = (extra: object = {}): ChatTool[] => [{ type: 'function', function: { name: 'f', parameters: { type: 'object', additionalProperties: false, properties: props, ...extra } } }]
  const x = (body: string, tools = T()): ReturnType<typeof parseToolCallXml> => parseToolCallXml(`<function=f>\n${body}</function>`, tools)
  const p = (k: string, v: string): string => `<parameter=${k}>\n${v}\n</parameter>\n`
  const own = (o: object, k: string): unknown => Object.getOwnPropertyDescriptor(o, k)?.value
  const r = x(p('toString', '5') + p('constructor', 'c') + p('__proto__', '{"polluted": 1}'))
  check('a parameter named toString is an own key with its declared type', r.name === 'f' && Object.hasOwn(r.arguments, 'toString') && own(r.arguments, 'toString') === 5, JSON.stringify(r.arguments))
  check('constructor too', Object.hasOwn(r.arguments, 'constructor') && own(r.arguments, 'constructor') === 'c')
  check('a parameter named __proto__ is an own key; no prototype is touched', Object.hasOwn(r.arguments, '__proto__') && JSON.stringify(Object.getOwnPropertyDescriptor(r.arguments, '__proto__')?.value) === '{"polluted":1}' && Object.getPrototypeOf(r.arguments) === Object.prototype && ({} as Record<string, unknown>).polluted === undefined)
  const strict: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', additionalProperties: false, properties: { q: { type: 'string' } } } } }]
  check('an undeclared toString / valueOf / __proto__ is refused under additionalProperties false (no inherited lookup)', x(p('q', 'a') + p('toString', 'x'), strict).name === '' && x(p('q', 'a') + p('valueOf', 'x'), strict).name === '' && x(p('q', 'a') + p('__proto__', 'x'), strict).name === '' && x(p('q', 'a'), strict).name === 'f')
  const req: ChatTool[] = JSON.parse('[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "required": ["valueOf"], "properties": {"valueOf": {"type": "string"}}}}}]')
  check('a required parameter named valueOf must really be given (no inherited match)', x('', req).name === '' && own(x(p('valueOf', 'v'), req).arguments, 'valueOf') === 'v')
  const loose: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', properties: { q: { type: 'string' } } } } }]
  const u = x(p('hasOwnProperty', '7') + p('__proto__', 'z'), loose)
  check('undeclared keys (additionalProperties not false) stay raw strings, own, prototype untouched', u.name === 'f' && own(u.arguments, 'hasOwnProperty') === '7' && Object.hasOwn(u.arguments, '__proto__') && Object.getPrototypeOf(u.arguments) === Object.prototype)
}

// ── (R) shared definitions (diamonds of $refs) and prototype-named properties in schemas ───────
console.log('\n(R) diamond $ref DAGs, prototype-named schema properties')
await (async () => {
  const { makeJsonFilter, findDiscriminator, resolveJsonSchema } = await import('../src/chat/json')
  const { makeToolFilter } = await import('../src/chat/tools')
  const enc = new TextEncoder()
  // D0 = {a: D1, b: D1}, D1 = {a: D2, b: D2}, ... D40 = integer: 2^40 paths, 41 definitions
  const defs: Record<string, JsonSchema> = { D40: { type: 'integer' } }
  for (let i = 39; i >= 0; i--) defs[`D${i}`] = { type: 'object', additionalProperties: false, required: ['a'], properties: { a: { $ref: `#/$defs/D${i + 1}` }, b: { $ref: `#/$defs/D${i + 1}` } } }
  const branch = (tag: string): JsonSchema => ({ type: 'object', additionalProperties: false, required: ['kind', 'v'], properties: { kind: { const: tag }, v: { $ref: '#/$defs/D0' } } })
  const DIAMOND: JsonSchema = { type: 'object', required: ['u'], properties: { u: { oneOf: [branch('x'), branch('y')] } }, $defs: defs }
  const t0 = performance.now()
  const err = (() => { try { validateJsonSchema(DIAMOND); return '' } catch (e) { return (e as Error).message } })()
  const tValid = performance.now() - t0
  // the shared property 'v' of the two union branches is compared structurally: same definition, same key
  check('a 40-level $ref diamond inside a discriminated union validates fast', err === '' && tValid < 300, `${tValid.toFixed(1)} ms ${err}`)
  const diffV = { ...DIAMOND, properties: { u: { oneOf: [branch('x'), { ...branch('y'), properties: { kind: { const: 'y' }, v: { $ref: '#/$defs/D1' } } }] } } } as JsonSchema
  const t1 = performance.now()
  const err2 = (() => { try { validateJsonSchema(diffV); return '' } catch (e) { return (e as Error).message } })()
  check('... and a branch whose shared property is a different definition is told apart, fast', /property 'v' differs between oneOf branches/.test(err2) && performance.now() - t1 < 300, `${(performance.now() - t1).toFixed(1)} ms`)
  const { json, config } = miniTokenizer()
  const tk = new ChatTokenizer(json, config)
  const t2 = performance.now()
  const f = makeJsonFilter(new TokenByteTable(tk), tk.eosTokenId, DIAMOND)
  const doc = '{"u":{"kind":"x","v":{"a":{"a":{"a":'
  for (const ch of doc) f.advance(tk.encode(ch, false)[0])
  const next = f.filter(Array.from({ length: 256 }, (_, i) => i))
  check('its JSON filter builds and walks 3 levels down fast', next.includes(tk.encode('{', false)[0]) && !next.includes(tk.encode('1', false)[0]) && performance.now() - t2 < 300, `${(performance.now() - t2).toFixed(1)} ms`)
  const DT: ChatTool[] = [{ type: 'function', function: { name: 'deep', parameters: { type: 'object', properties: { u: { oneOf: [branch('x'), branch('y')] } }, $defs: defs } as JsonSchema } }]
  const t3 = performance.now()
  validateTools(DT, 'auto')
  for (const format of ['json', 'xml'] as const) makeToolFilter(new TokenByteTable(tk), { tools: DT, ids: { open: 1, close: 2, eos: 3 }, forced: null, format })
  const engine = mockEngine(tk)
  engine.script(['ok'])
  const chat = await createChat(engine, { tokenizer: { json, config } })
  const r = await chat.send([{ role: 'user', content: 'x' }], { tools: DT })
  const n = chat.countTokens([{ role: 'user', content: 'x' }], { tools: DT })
  check('as tool parameters: validated, both grammars built, rendered (the declaration as given) and counted fast', r.text === 'ok' && n === r.inputTokenIds.length && performance.now() - t3 < 1000, `${(performance.now() - t3).toFixed(1)} ms, prompt ${n} tokens`)
  // properties named like Object.prototype members (own keys after JSON.parse)
  const P = JSON.parse('{"type": "object", "additionalProperties": false, "required": ["__proto__", "constructor", "toString"], "properties": {"__proto__": {"type": "integer"}, "constructor": {"type": "string"}, "toString": {"$ref": "#/$defs/B"}}, "$defs": {"B": {"type": "boolean"}}}')
  const R = resolveJsonSchema(P)
  check('resolving keeps a "__proto__" property an own key (and the copy\'s prototype ordinary)', Object.hasOwn(R.properties!, '__proto__') && Object.getPrototypeOf(R.properties) === Object.prototype && Object.keys(R.properties!).join() === '__proto__,constructor,toString' && R.properties!['toString'].type === 'boolean')
  const feed = (sc: JsonSchema, t: string): { ok: boolean; complete: boolean } => { const m = new JsonMachine(sc); const ok = m.feed(enc.encode(t)); return { ok, complete: ok && m.complete } }
  check('JSON mode: keys __proto__, constructor, toString enforced as declared', valid0(P) && feed(P, '{"__proto__":1,"constructor":"c","toString":true}').complete && !feed(P, '{"__proto__":"').ok && !feed(P, '{"valueOf').ok && !feed(P, '{"__proto__":1}').ok)
  const reqInherited = (() => { try { validateJsonSchema({ type: 'object', required: ['toString'], properties: { a: { type: 'string' } } }); return '' } catch (e) { return (e as Error).message } })()
  check("required: ['toString'] without such a property is refused (no inherited match)", /required key 'toString' .* is missing from properties/.test(reqInherited), reqInherited)
  check('findDiscriminator reads own properties only', findDiscriminator([{ type: 'object', properties: { k: { enum: ['a'] } }, required: ['k', 'constructor'] }, { type: 'object', properties: { k: { enum: ['b'] } }, required: ['k', 'constructor'] }]) === 'k' && findDiscriminator(JSON.parse('[{"properties": {"constructor": {"enum": ["a"]}}, "required": ["constructor"]}, {"properties": {}, "required": ["constructor"]}]')) === null)
  const PT: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: P } }]
  const bo = ToolBodyMachine.bytesOf
  const props = new Map([[bo('f'), { keys: Object.keys(R.properties!).map(bo), required: (R.required ?? []).map(bo), schemas: new Map(Object.entries(R.properties!).map(([k, v]) => [bo(k), v])) }]])
  const xm = new ToolBodyMachineXml([bo('f')], props)
  const xbody = '<function=f>\n<parameter=__proto__>\n1\n</parameter>\n<parameter=constructor>\nc\n</parameter>\n<parameter=toString>\ntrue\n</parameter>\n</function>'
  const xp = parseToolCallXml(xbody, PT)
  check('XML tools: the body grammar takes those keys; the parse gives them own and typed', xm.feed(enc.encode(xbody)) && xm.complete && xp.name === 'f' && Object.getOwnPropertyDescriptor(xp.arguments, '__proto__')?.value === 1 && Object.getOwnPropertyDescriptor(xp.arguments, 'toString')?.value === true && Object.getPrototypeOf(xp.arguments) === Object.prototype)
  const jm = new ToolBodyMachine([bo('f')], new Map([[bo('f'), R]]))
  const jbody = '{"name": "f", "arguments": {"__proto__": 1, "constructor": "c", "toString": false}}'
  const jp = parseToolCall(jbody)
  check('JSON tools: the body grammar takes those keys; the parse gives them own', jm.feed(enc.encode(jbody)) && jm.complete && Object.getOwnPropertyDescriptor(jp.arguments, '__proto__')?.value === 1 && Object.getOwnPropertyDescriptor(jp.arguments, 'toString')?.value === false && ({} as Record<string, unknown>).constructor === Object)
})()
function valid0(s: JsonSchema): boolean { try { validateJsonSchema(s); return true } catch { return false } }

// ── (P) createRecoverableChat on mock engines that lose their device ─────────────────────────
console.log('\n(P) createRecoverableChat (mock engines; the GPU version is in test:lost)')
await (async () => {
  const { createRecoverableChat } = await import('../src/chat/index')
  const { json, config } = miniTokenizer()
  const tk = new ChatTokenizer(json, config)
  class LostError extends Error {
    override readonly name = 'DeviceLostError'
    constructor(readonly info: { reason: string; message: string }) { super(`the GPU device was lost (${info.reason})`) }
  }
  type Eng = Engine & { kill(): void; disposed: number; dead: boolean; n: number; killAt: number | null; killOnCall: boolean; replies: string[] }
  /** an engine whose device can be lost: kill() rejects what runs and everything after, like the real one */
  const lostEngine = (n: number): Eng => {
    let resolveLost!: (i: { reason: string; message: string }) => void
    const lost = new Promise<{ reason: string; message: string }>((r) => (resolveLost = r))
    let err: LostError | null = null
    const e = {
      n, disposed: 0, dead: false, killAt: null as number | null, killOnCall: false, replies: [] as string[],
      lost,
      kill(): void {
        if (e.dead) return
        e.dead = true
        err = new LostError({ reason: 'unknown', message: `engine ${n}` })
        resolveLost(err.info)
      },
      alive(): void { if (err) throw err },
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        if (err) throw err
        if (e.killOnCall) { e.kill(); throw err }
        const toks = tk.encode(e.replies.shift() ?? `reply from engine ${n}`, false)
        const out: number[] = []
        for (const t of toks) {
          await Promise.resolve()
          if (e.killAt !== null && out.length === e.killAt) { e.kill(); throw err }
          out.push(t)
          o.onToken?.(t)
        }
        return { tokens: out, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill(): Promise<{ prefillMs: number }> { if (err) throw err; return { prefillMs: 1 } },
      resetCache(): void { if (err) throw err },
      async saveCache() { if (err) throw err; return { version: 1 as const, kvCache: 'f32' as const, model: { layers: 1, kvHeads: 1, headDim: 32, hidden: 32, vocab: 300 }, ids: [1], data: new ArrayBuffer(0) } },
      async restoreCache(): Promise<void> { if (err) throw err },
      dispose(): void { e.disposed++; resolveLost({ reason: 'destroyed', message: '' }) },
      capabilities: { maxSeqLen: 4096 },
    }
    return e as never
  }
  const tick = (ms = 0): Promise<void> => new Promise((r) => setTimeout(r, ms))
  const U = (c: string): ChatMessage => ({ role: 'user', content: c })
  // The lost engines here throw a class of this test's own named DeviceLostError, as an engine
  // from another copy of bitgpu (a CDN that builds each entry on its own) would: the chat and
  // the recovery must go by the name.
  await (async () => {
    const { DeviceLostError } = await import('../src/errors')
    const eng = lostEngine(0)
    const plain = await createChat(eng, { tokenizer: { json, config } })
    eng.kill()
    const got = await plain.send([U('a')]).catch((e: unknown) => e)
    check('a foreign-class DeviceLostError (not bitgpu\'s class): a plain chat rejects with the engine\'s own error object', got instanceof LostError && !(got instanceof DeviceLostError) && (got as Error).name === 'DeviceLostError')
  })()
  const setup = async (o: { retry?: 'before-output' | 'never'; maxRecoveries?: number; waitForVisible?: boolean; vision?: boolean; dispose?: boolean; createFails?: () => Error | null; killEach?: () => boolean } = {}) => {
    const engines: Eng[] = []
    const visions: Array<{ disposed: number }> = []
    const recovered: Array<{ attempt: number; info: { reason: string; message: string } }> = []
    let partsDisposed = 0
    const chat = await createRecoverableChat({
      create: async () => {
        const f = o.createFails?.()
        if (f) throw f
        const engine = lostEngine(engines.length + 1)
        engine.killOnCall = o.killEach?.() ?? false
        engines.push(engine)
        const vision = { disposed: 0, dispose(): void { this.disposed++; if (engine.dead) throw new Error('vision dispose on a lost device') } }
        visions.push(vision)
        return { engine, chat: await createChat(engine, { tokenizer: { json, config } }), ...(o.vision ? { vision } : {}), ...(o.dispose ? { dispose: () => { partsDisposed++; throw new Error('dispose on a lost device') } } : {}) }
      },
      retry: o.retry, maxRecoveries: o.maxRecoveries, waitForVisible: o.waitForVisible,
      onRecover: (e) => recovered.push(e),
    })
    return { chat, engines, visions, recovered, partsDisposed: () => partsDisposed }
  }

  // never lost: the same results as a plain chat on the same engine
  {
    const plainEng = lostEngine(1); plainEng.replies = ['one', 'two']
    const plain = await createChat(plainEng, { tokenizer: { json, config } })
    const { chat, engines } = await setup()
    engines[0].replies = ['one', 'two']
    const p1 = await plain.send([U('a')]), r1 = await chat.send([U('a')])
    const p2 = await plain.send([U('a'), { role: 'assistant', content: p1.text }, U('b')]), r2 = await chat.send([U('a'), { role: 'assistant', content: r1.text }, U('b')])
    check('no loss: tokens, text and cache reuse are those of a plain chat', JSON.stringify([r1.tokens, r1.text, r2.tokens, r2.reusedCache, r2.inputTokenIds]) === JSON.stringify([p1.tokens, p1.text, p2.tokens, p2.reusedCache, p2.inputTokenIds]) && r2.reusedCache)
    check('no loss: the wrapper exposes the engine and the chat\'s tokenizer', chat.engine === engines[0] && chat.eosTokenId === tk.eosTokenId && chat.countTokens([U('a')]) === plain.countTokens([U('a')]))
  }
  // loss while idle: recovered at once, the next send runs on the new engine (full prefill)
  {
    const { chat, engines, recovered } = await setup({ vision: true })
    await chat.send([U('a')])
    engines[0].kill()
    await tick(5)
    check('idle loss: recovered without a call (engine.lost)', engines.length === 2 && recovered.length === 1 && recovered[0].attempt === 1 && recovered[0].info.message === 'engine 1' && chat.engine === engines[1])
    check('idle loss: the old engine and vision encoder were released', engines[0].disposed === 1)
    const r = await chat.send([U('a'), { role: 'assistant', content: 'x' }, U('b')])
    check('idle loss: the next send works, a full prefill on the new engine', r.text === 'reply from engine 2' && !r.reusedCache && chat.recoveries === 0)
  }
  // loss before any output: the same call runs again on the new chat, its caller sees one reply
  {
    const { chat, engines, recovered } = await setup()
    engines[0].killOnCall = true
    let text = ''
    const r = await chat.send([U('a')], { onText: (d) => (text += d) })
    check('loss before output: retried silently on a new engine', r.text === 'reply from engine 2' && text === r.text && recovered.length === 1 && engines.length === 2)
  }
  // loss after output: that call rejects with the DeviceLostError, nothing twice; the next works
  {
    const { chat, engines, recovered } = await setup()
    engines[0].killAt = 5
    let text = ''
    let e: unknown = null
    try { await chat.send([U('a')], { onText: (d) => (text += d) }) } catch (x) { e = x }
    check('loss after output: the call rejects with the DeviceLostError', (e as Error)?.name === 'DeviceLostError' && text === 'reply' && recovered.length === 1, `${(e as Error)?.name} ${JSON.stringify(text)}`)
    const r = await chat.send([U('a')])
    check('loss after output: the next call works on the new engine', r.text === 'reply from engine 2' && engines.length === 2)
  }
  // a call queued behind the one that was cut is run again (it had emitted nothing)
  {
    const { chat, engines } = await setup()
    engines[0].killAt = 3
    const p = chat.send([U('a')], { onText: () => {} })
    const q = chat.send([U('b')])
    const [rp, rq] = await Promise.allSettled([p, q])
    check('queued behind a cut call: rejected the cut one, ran the queued one on the new engine', rp.status === 'rejected' && rq.status === 'fulfilled' && rq.value.text === 'reply from engine 2' && engines.length === 2)
  }
  // retry 'never'
  {
    const { chat, engines, recovered } = await setup({ retry: 'never' })
    engines[0].killOnCall = true
    let e: unknown = null
    try { await chat.send([U('a')]) } catch (x) { e = x }
    check("retry 'never': a loss before output rejects too, and the chat is recovered", (e as Error)?.name === 'DeviceLostError' && recovered.length === 1 && (await chat.send([U('a')])).text === 'reply from engine 2')
  }
  // repeated losses: up to maxRecoveries, then the error reaches the call and every later one
  {
    // every engine loses its device on its first call
    const { chat, engines, recovered } = await setup({ maxRecoveries: 2, killEach: () => true })
    const t0 = performance.now()
    let e: unknown = null
    try { await chat.send([U('a')]) } catch (x) { e = x }
    const ms = performance.now() - t0
    check('repeated losses: two recoveries, then the DeviceLostError', (e as Error)?.name === 'DeviceLostError' && recovered.map((r) => r.attempt).join() === '1,2' && engines.length === 3, `${recovered.length} recoveries, ${engines.length} engines`)
    check('repeated losses: the second recovery waited (backoff 250 ms)', ms >= 240 && ms < 2000, `${ms.toFixed(0)} ms`)
    let e2: unknown = null
    try { await chat.send([U('b')]) } catch (x) { e2 = x }
    check('repeated losses: later calls reject with it at once', e2 === e)
    let e3: unknown = null
    try { chat.reset() } catch (x) { e3 = x }
    check('repeated losses: reset throws it too', e3 === e)
  }
  // a successful call resets the count
  {
    const { chat, engines } = await setup({ maxRecoveries: 1 })
    engines[0].killOnCall = true
    await chat.send([U('a')])
    engines[1].killOnCall = true
    const r = await chat.send([U('a')])
    check('maxRecoveries counts recoveries in a row: a completed call resets it', r.text === 'reply from engine 3' && chat.recoveries === 0)
  }
  // release: vision.dispose + engine.dispose, or dispose() alone; their errors on a lost device are ignored
  {
    const a = await setup({ vision: true })
    a.engines[0].killOnCall = true
    await a.chat.send([U('a')])
    check('release: vision.dispose() and engine.dispose() are called (a throwing vision dispose is ignored)', a.visions[0].disposed === 1 && a.engines[0].disposed === 1)
    const b = await setup({ vision: true, dispose: true })
    b.engines[0].killOnCall = true
    const r = await b.chat.send([U('a')])
    check('release: a given dispose() is called instead (its throw is ignored)', b.partsDisposed() === 1 && b.visions[0].disposed === 0 && b.engines[0].disposed === 0 && r.text === 'reply from engine 2')
  }
  // stream: before output a silent retry, after output the generator throws
  {
    const { chat, engines } = await setup()
    engines[0].killOnCall = true
    let acc = ''
    for await (const d of chat.stream([U('a')])) acc += d
    check('stream: a loss before the first delta is retried silently', acc === 'reply from engine 2')
    engines[1].killAt = 4
    acc = ''
    let e: unknown = null
    try { for await (const d of chat.stream([U('a')])) acc += d } catch (x) { e = x }
    check('stream: a loss after a delta ends the stream with the DeviceLostError', (e as Error)?.name === 'DeviceLostError' && acc === 'repl' && engines.length === 3, JSON.stringify(acc))
  }
  // prewarm / save / restore / reset around a loss
  {
    const { chat, engines } = await setup()
    await chat.send([U('a')])
    const snap = await chat.save()
    engines[0].kill()
    await tick(5)
    check('after a recovery save() has no conversation yet (null)', (await chat.save()) === null)
    await chat.restore(snap!)
    const r = await chat.send([U('a'), { role: 'assistant', content: 'reply from engine 1' }, U('b')])
    check('a snapshot from before the loss restores into the new engine (cache reuse)', r.reusedCache === true)
    engines[1].kill()
    chat.reset() // during the recovery: a no-op (the new chat starts empty)
    await tick(5)
    await chat.prewarm([{ role: 'system', content: 's' }])
    check('reset during a recovery does not throw; prewarm runs on the new engine', engines.length === 3 && chat.engine === engines[2])
  }
  // a load that fails for another reason reaches the call; the next call tries again
  {
    let fail = false
    const { chat, engines } = await setup({ createFails: () => (fail ? new Error('network down') : null) })
    engines[0].killOnCall = true
    fail = true
    let e: unknown = null
    try { await chat.send([U('a')]) } catch (x) { e = x }
    check('create() failing with another error rejects the call with that error', (e as Error)?.message === 'network down')
    fail = false
    const r = await chat.send([U('a')])
    check('... and the next call recovers', r.text === 'reply from engine 2')
  }
  // create() finding no adapter (WebGPUUnavailableError, as Safari's requestAdapter() gives for a
  // while after its GPU process died): tried again after the backoff, within maxRecoveries; past
  // them the call gets the loss, not the missing adapter (0.30.2 rejected the call with it at once)
  {
    class NoAdapter extends Error { override readonly name = 'WebGPUUnavailableError' }
    let fails = 0
    const { chat, engines, recovered } = await setup({ createFails: () => (fails-- > 0 ? new NoAdapter('No suitable WebGPU adapter was found.') : null) })
    engines[0].killOnCall = true
    fails = 2
    const t0 = performance.now()
    const r = await chat.send([U('a')])
    const ms = performance.now() - t0
    check('create() with no adapter yet: tried again after the waits (250 + 500 ms), the call runs on the new engine', r.text === 'reply from engine 2' && recovered.map((x) => x.attempt).join() === '3' && ms >= 700 && ms < 3000, `${recovered.map((x) => x.attempt)} after ${ms.toFixed(0)} ms`)
    check('... its info is the loss the browser reported', recovered[0]?.info.message === 'engine 1')
    fails = 0
    const q = await setup({ maxRecoveries: 2, createFails: () => (fails-- > 0 ? new NoAdapter('No suitable WebGPU adapter was found.') : null) })
    q.engines[0].killOnCall = true
    fails = 5
    let e: unknown = null
    try { await q.chat.send([U('a')]) } catch (x) { e = x }
    check('create() with no adapter past maxRecoveries: the call rejects with the DeviceLostError', (e as Error)?.name === 'DeviceLostError' && q.engines.length === 1, `${(e as Error)?.name}: ${(e as Error)?.message}`)
  }
  // waitForVisible: no engine is created while the page is hidden
  {
    const listeners = new Set<() => void>()
    const doc = { visibilityState: 'hidden', addEventListener: (_: string, f: () => void) => listeners.add(f), removeEventListener: (_: string, f: () => void) => listeners.delete(f) }
    ;(globalThis as { document?: unknown }).document = doc
    try {
      const { chat, engines, recovered } = await setup()
      engines[0].kill()
      await tick(30)
      check('hidden page: no new engine while hidden', engines.length === 1 && recovered.length === 0 && listeners.size === 1)
      const p = chat.send([U('a')])
      await tick(10)
      doc.visibilityState = 'visible'
      for (const f of [...listeners]) f()
      const r = await p
      check('hidden page: recovered once visible, and a call made meanwhile ran on the new engine', engines.length === 2 && recovered.length === 1 && r.text === 'reply from engine 2' && listeners.size === 0)
      doc.visibilityState = 'hidden'
      const q = await setup({ waitForVisible: false })
      q.engines[0].kill()
      await tick(5)
      check('waitForVisible false: recovered while hidden', q.engines.length === 2)
    } finally {
      delete (globalThis as { document?: unknown }).document
    }
  }
  // create() failing for another reason, again and again: every call retries it and rejects with
  // its error, never runs on the released engine, never hangs; past maxRecoveries the loss
  {
    let fail = false
    const { chat, engines } = await setup({ maxRecoveries: 3, createFails: () => (fail ? new Error('network down') : null) })
    fail = true
    engines[0].kill() // an idle loss: its failed recovery is not lost, the next call meets it
    await tick(5)
    const msgs: string[] = []
    for (let i = 0; i < 4; i++) {
      const t0 = performance.now()
      try { await chat.send([U('a')]); msgs.push('resolved') } catch (e) { msgs.push(`${(e as Error).name}: ${(e as Error).message} (${(performance.now() - t0) < 3000 ? 'prompt' : 'slow'})`) }
    }
    check('create() failing each time: each call retries it and rejects with its error, then the loss past maxRecoveries', engines.length === 1 && msgs.slice(0, 2).every((m) => /^Error: network down \(prompt\)/.test(m)) && /^DeviceLostError/.test(msgs[3]), JSON.stringify(msgs))
  }
  // an aborted signal while the call waits for a recovery (a hidden page) rejects it at once
  {
    const listeners = new Set<() => void>()
    const doc = { visibilityState: 'hidden', addEventListener: (_: string, f: () => void) => listeners.add(f), removeEventListener: (_: string, f: () => void) => listeners.delete(f) }
    ;(globalThis as { document?: unknown }).document = doc
    try {
      const { chat, engines, recovered } = await setup()
      engines[0].kill()
      await tick(5)
      const ac = new AbortController()
      const p = chat.send([U('a')], { signal: ac.signal })
      await tick(10)
      const t0 = performance.now()
      ac.abort(new DOMException('stopped by the user', 'AbortError'))
      let e: unknown = null
      try { await p } catch (x) { e = x }
      check('signal aborted during a recovery: the call rejects with the abort reason at once', (e as Error)?.name === 'AbortError' && /stopped by the user/.test((e as Error).message) && performance.now() - t0 < 50 && recovered.length === 0)
      let e2: unknown = null
      try { await chat.send([U('a')], { signal: AbortSignal.abort() }) } catch (x) { e2 = x }
      check('an already aborted signal does not wait for the recovery either', (e2 as Error)?.name === 'AbortError')
      doc.visibilityState = 'visible'
      for (const f of [...listeners]) f()
      const r = await chat.send([U('a')])
      check('... and the recovery goes on for the next call', recovered.length === 1 && r.text === 'reply from engine 2')
    } finally {
      delete (globalThis as { document?: unknown }).document
    }
  }
  // dispose
  {
    const { chat, engines } = await setup({ vision: true })
    chat.dispose()
    let ct: unknown = null
    try { chat.countTokens([U('a')]) } catch (x) { ct = x }
    check('dispose(): countTokens throws the disposed error like every other method', /was disposed/.test((ct as Error)?.message ?? ''))
    let e: unknown = null
    try { await chat.send([U('a')]) } catch (x) { e = x }
    check('dispose(): releases the parts, later calls reject, a loss after it recovers nothing', engines[0].disposed === 1 && /was disposed/.test((e as Error)?.message ?? '') && engines.length === 1)
  }
})()

// ── (S) 0.30.1 audit regressions ───────────────────────────────────────────────────────────
console.log('\n(S) 0.30.1 audit regressions')
await (async () => {
  const { resolveJsonSchema, isNullable } = await import('../src/chat/json')
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  const errOf = (f: () => unknown): string => { try { f(); return '' } catch (e) { return `${(e as Error).name}: ${(e as Error).message}` } }

  // empty stop strings and tags (an empty stop matched before the first character: the reply was
  // empty; empty splitter tags looped forever)
  {
    const sc = new StopScanner(['', 'STOP'])
    const a = sc.push('ab') + sc.push('cST')
    check("StopScanner ignores '' (other stops still work)", a === 'abc' && !sc.matched && sc.push('OPx') === '' && sc.matched)
    const s0 = new StopScanner([''])
    check("StopScanner(['']) stops nothing", s0.push('hello') === 'hello' && !s0.matched && s0.flush() === '')
    check("ThinkSplitter / ToolCallSplitter refuse an empty tag (no endless loop)", /TypeError: ThinkSplitter/.test(errOf(() => new ThinkSplitter('', ''))) && /TypeError: ThinkSplitter/.test(errOf(() => new ThinkSplitter('<think>', ''))) && /TypeError: ToolCallSplitter/.test(errOf(() => new ToolCallSplitter('', '</tool_call>'))))
    const { json, config } = miniTokenizer()
    const tk = new ChatTokenizer(json, config)
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: { json, config } })
    engine.script(['a whole reply', 'next'])
    const r = await chat.send([U('x')], { stopSequences: [''] })
    const r2 = await chat.send([U('x'), { role: 'assistant', content: r.text }, U('y')])
    check("chat: stopSequences [''] leaves the reply whole and the cache kept", r.text === 'a whole reply' && r.finishReason === 'stop' && r2.reusedCache, JSON.stringify(r.text))
  }

  // DecoderStream: a decoder that rewrites text across tokens (here Fuse then Replace 'xy' -> '')
  // can shorten the decoded text; the stream must not move back and emit the regrown text twice
  {
    const json = { version: '1.0', truncation: null, padding: null, added_tokens: [{ id: 4, content: '<eos>', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true }], normalizer: null, pre_tokenizer: null, post_processor: null,
      decoder: { type: 'Sequence', decoders: [{ type: 'Fuse' }, { type: 'Replace', pattern: { String: 'xy' }, content: '' }] },
      model: { type: 'BPE', dropout: null, unk_token: null, continuing_subword_prefix: null, end_of_word_suffix: null, fuse_unk: false, byte_fallback: false, vocab: { a: 0, x: 1, y: 2, b: 3 }, merges: [] } }
    const tk = new ChatTokenizer(json, { eos_token: '<eos>' })
    const st = tk.createDecoderStream(true)
    let s = ''
    for (const id of [0, 1, 2, 1]) s += st.push(id)
    s += st.flush()
    check('DecoderStream never moves back when the decoded text shrinks (no text emitted twice)', tk.decode([0, 1, 2]) === 'a' && s === 'ax' && s === tk.decode([0, 1, 2, 1]), JSON.stringify(s))
  }

  // parseToolCallXml: one linear pass instead of the regexes
  {
    const T: ChatTool[] = [
      { type: 'function', function: { name: 'f', parameters: { type: 'object', properties: { s: { type: 'string' }, n: { type: 'integer' }, b: { type: 'boolean' }, ns: { type: ['string', 'null'] }, arr: { type: 'array', items: { type: 'integer' } }, obj: { type: 'object' } } } } },
      { type: 'function', function: { name: 'g', parameters: { type: 'object', required: ['q'], additionalProperties: false, properties: { q: { type: 'string' } } } } },
      { type: 'function', function: { name: 'h' } },
    ]
    // the parser of 0.30.0 (its two regexes and its coercion), and where its last parameter ended
    const fail = (raw: string) => ({ name: '', arguments: {}, raw })
    const oldParse = (raw: string): { call: { name: string; arguments: Record<string, unknown>; raw: string }; end: number } => {
      const fn = /<function=([^>]*)>/.exec(raw)
      if (!fn) return { call: fail(raw), end: -1 }
      const found = T.find((t) => t.function.name === fn[1])
      if (!found) return { call: fail(raw), end: -1 }
      const schema = found.function.parameters && resolveJsonSchema(found.function.parameters)
      const props = schema?.properties ?? {}
      const args: Record<string, unknown> = {}
      const re = /<parameter=([^>]*)>([\s\S]*?)<\/parameter>/g
      let end = 0
      for (let m = re.exec(raw); m !== null; m = re.exec(raw)) {
        end = re.lastIndex
        const key = m[1]
        const valText = m[2].replace(/^\n/, '').replace(/\n$/, '')
        const ps = Object.hasOwn(props, key) ? (props[key] as JsonSchema) : undefined
        if (isNullable(ps) && valText === 'null') { Object.defineProperty(args, key, { value: null, enumerable: true, writable: true, configurable: true }); continue }
        if (ps?.oneOf !== undefined || (ps?.type !== undefined && ps.type !== 'string')) {
          try { Object.defineProperty(args, key, { value: JSON.parse(valText), enumerable: true, writable: true, configurable: true }) } catch { return { call: fail(raw), end } }
        } else Object.defineProperty(args, key, { value: valText, enumerable: true, writable: true, configurable: true })
      }
      if (schema) {
        for (const req of schema.required ?? []) if (!Object.hasOwn(args, req)) return { call: fail(raw), end }
        if (schema.additionalProperties === false) for (const k of Object.keys(args)) if (!Object.hasOwn(props, k)) return { call: fail(raw), end }
      }
      return { call: { name: fn[1], arguments: args, raw }, end }
    }
    const same = (a: object, b: object): boolean => JSON.stringify(a) === JSON.stringify(b)
    let seed = 7
    const rnd = (n: number): number => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed % n }
    const pick = <X>(xs: readonly X[]): X => xs[rnd(xs.length)]
    // well-formed calls: every one parses exactly as before
    const str = (): string => Array.from({ length: rnd(12) }, () => pick(['a', 'b', ' ', '\n', '<', '>', '/', '=', 'é', '"', '{', 'parameter', 'function'])).join('')
    const values: Record<string, () => string> = { s: str, n: () => String(rnd(2000) - 1000), b: () => pick(['true', 'false']), ns: () => (rnd(3) ? str() : 'null'), arr: () => JSON.stringify(Array.from({ length: rnd(4) }, () => rnd(9))), obj: () => JSON.stringify({ k: str() }), q: str, zz: str }
    let wrong: string[] = []
    let n = 0
    for (let i = 0; i < 3000; i++) {
      const name = pick(['f', 'g', 'h', 'nope'])
      const keys = name === 'g' ? (rnd(4) ? ['q'] : ['q', 'zz']) : Object.keys(values).filter(() => rnd(2))
      const body = keys.map((k) => `<parameter=${k}>\n${values[k]()}\n</parameter>\n`).join('')
      const raw = `${pick(['', '\n', ' '])}<function=${name}>\n${body}</function>${pick(['', '\n'])}`
      if (raw.split('</parameter>').length - 1 !== keys.length) continue // a value spelled the closer: not well-formed
      n++
      const a = parseToolCallXml(raw, T), b = oldParse(raw).call
      if (!same(a, b)) wrong.push(`${JSON.stringify(raw)}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`)
    }
    check(`parseToolCallXml: ${n} generated well-formed calls parse exactly as with the 0.30.0 regexes`, wrong.length === 0 && n > 2500, wrong.slice(0, 2).join(' | '))
    // any text: the same as before where the call is closed, a failed parse where it is not
    wrong = []
    const frags = ['<function=', '<function=f>', '<function=g>', '<parameter=', '<parameter=s>', '<parameter=n>', '<parameter=q>', '>', '</parameter>', '</function>', 'a', '\n', '1', '"x"', '<', '/', 'null', '[1]',
      '<parameter=s>\nhi\n</parameter>\n', '<parameter=n>\n5\n</parameter>\n', '<parameter=q>\nq\n</parameter>\n', '<parameter=ns>\nnull\n</parameter>\n', '<parameter=b>\nyes\n</parameter>\n']
    let closedN = 0
    for (let i = 0; i < 20000; i++) {
      const raw = pick(['', '<function=f>\n', '<function=g>\n', '<function=h>']) + Array.from({ length: 1 + rnd(10) }, () => pick(frags)).join('') + pick(['', '</function>'])
      const o = oldParse(raw)
      const rest = o.end >= 0 ? raw.slice(o.end) : ''
      const closed = o.end >= 0 && rest.includes('</function>') && !rest.includes('<parameter=')
      if (closed) closedN++
      const want = closed ? o.call : fail(raw)
      const got = parseToolCallXml(raw, T)
      if (!same(got, want)) wrong.push(`${JSON.stringify(raw)}: ${JSON.stringify(got)} vs ${JSON.stringify(want)}`)
    }
    check(`parseToolCallXml on 20000 random texts: as before when the call is closed (${closedN}), name '' otherwise`, wrong.length === 0, wrong.slice(0, 2).join(' | '))
    // texts that made the regexes quadratic (0.30.0 on this machine: 15.3 s, 2.5 s, 16.5 s)
    const big = ['<function='.repeat(32000), '<function=f>' + '<parameter=a>'.repeat(32000), '<function=f>' + '<parameter='.repeat(32000)]
    const t0 = performance.now()
    const outs = big.map((r) => parseToolCallXml(r, T).name)
    const ms = performance.now() - t0
    check('parseToolCallXml reads 320-420 KB texts of unclosed openers in linear time', outs.every((x) => x === '') && ms < 250, `${ms.toFixed(1)} ms for 3 texts`)
    // a call cut short is never a call
    const full = '<function=f>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\nhi\n</parameter>\n</function>\n'
    const cutOk = Array.from({ length: full.length }, (_, k) => full.slice(0, k)).filter((p) => !p.includes('</function>')).every((p) => parseToolCallXml(p, T).name === '')
    check('every prefix of a call without its </function> parses to name \'\' (0.30.0 surfaced one with the parameters so far)', cutOk && oldParse(full.slice(0, full.indexOf('</function>'))).call.name === 'f' && parseToolCallXml(full, T).name === 'f')
    check("an unclosed <parameter= before </function> is not a call", parseToolCallXml('<function=f>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\nx</function>', T).name === '' && oldParse('<function=f>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\nx</function>').call.name === 'f')
  }
})()

// (S2) XML tool grammar: truncated calls, empty strings, '>' in names, untyped container
// parameters, '<tool_call>' spelled from ordinary tokens
await (async () => {
  const { makeToolFilter } = await import('../src/chat/tools')
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  const enc = new TextEncoder()
  const bo = ToolBodyMachine.bytesOf
  const errOf = async (f: () => Promise<unknown>): Promise<string> => { try { await f(); return '' } catch (e) { return (e as Error).message } }
  const { json, config } = miniTokenizer(QWEN35_XML_TEMPLATE)
  const tk = new ChatTokenizer(json, config)
  const id = (ch: string): number => tk.encode(ch, false)[0]
  const OPEN = tk.tokenToId('<tool_call>') as number, CLOSE = tk.tokenToId('</tool_call>') as number
  // a candidate-driven engine: each step offers ranked candidates, the first permitted is taken
  const cand = (steps: number[][]): Engine => ({
    async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
      const tokens: number[] = []
      for (const step of steps) {
        if (tokens.length >= (o.maxTokens ?? 512)) break
        const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
        const chosen = step.find((b) => perm.includes(b))
        if (chosen === undefined) throw new Error('no permitted token')
        if (o.stopTokens?.includes(chosen)) break
        tokens.push(chosen)
        o.onToken?.(chosen)
      }
      return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
    },
    async prefill() { return { prefillMs: 1 } },
    resetCache() {},
  }) as never
  const chars = (s: string): number[][] => [...s].map((c) => [id(c)])

  // a call cut by maxTokens after its last parameter, before </function>: not a call
  {
    const T: ChatTool[] = [{ type: 'function', function: { name: 'get', parameters: { type: 'object', properties: { q: { type: 'string' } } } } }]
    const body = '\n<function=get>\n<parameter=q>\nParis\n</parameter>\n</function>\n'
    const steps = [[OPEN], ...chars(body), [CLOSE], [tk.eosTokenId]]
    const cutAt = 1 + body.indexOf('</function>')
    let fired = 0
    const r = await (await createChat(cand(steps), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxTokens: cutAt, onToolCall: () => fired++ })
    check('xml: a call cut before </function> has name \'\', fires no onToolCall, finishReason length', r.finishReason === 'length' && r.toolCalls.length === 1 && r.toolCalls[0].name === '' && fired === 0, JSON.stringify(r.toolCalls))
    let fired2 = 0
    const r2 = await (await createChat(cand(steps), { tokenizer: { json, config } })).send([U('x')], { tools: T, onToolCall: () => fired2++ })
    check('xml: ... the whole call still parses and fires', r2.toolCalls[0]?.name === 'get' && r2.toolCalls[0].arguments.q === 'Paris' && fired2 === 1 && r2.finishReason === 'tool_calls')
  }

  // { type: 'string', maxLength: 0 }: the forced scaffold newline is accepted as the closer's
  // start (0.30.0 forced '\n', the machine refused it, and the turn wrote '\n' until maxTokens)
  {
    const T: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', required: ['e'], properties: { e: { type: 'string', maxLength: 0 } } } } }]
    const props = new Map([[bo('f'), { keys: [bo('e')], required: [bo('e')], schemas: new Map([[bo('e'), T[0].function.parameters!.properties!.e as JsonSchema]]) }]])
    const m = new ToolBodyMachineXml([bo('f')], props)
    const head = m.feed(enc.encode('\n<function=f>\n<parameter=e>\n'))
    const forced = m.forcedNext()
    const took = m.feed(Uint8Array.of(forced))
    const rest = m.feed(enc.encode('</parameter>\n</function>'))
    check('maxLength 0: the forced byte is taken and the value closes empty', head && forced === 0x0a && took && rest && m.complete && !m.clone().feed(enc.encode('x')))
    const m2 = new ToolBodyMachineXml([bo('f')], props)
    m2.feed(enc.encode('\n<function=f>\n<parameter=e>\n\n'))
    check('maxLength 0: no character may follow the newline but the closer', !m2.clone().feed(enc.encode('a')) && !m2.clone().feed(enc.encode('\n')) && m2.clone().feed(enc.encode('</parameter>')))
    // end to end: inside the value the "model" ranks another newline first, else the canonical text
    const NL = id('\n')
    const target = '\n<function=f>\n<parameter=e>\n\n</parameter>\n</function>\n'
    const nlEngine: Engine = {
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        const tokens: number[] = []
        let text = ''
        let state = 0 // 0 before the call, 1 in the body, 2 after
        while (tokens.length < (o.maxTokens ?? 512)) {
          const inValue = text.startsWith(target.slice(0, target.indexOf('<parameter=e>\n') + 14))
          const next = state === 0 ? [OPEN] : state === 2 ? [tk.eosTokenId] : text === target ? [CLOSE] : target.startsWith(text) ? (inValue ? [NL, id(target[text.length])] : [id(target[text.length])]) : [NL]
          const perm = o.candidateFilter!(Uint32Array.from(next), new Float32Array(next.length))
          const chosen = next.find((b) => perm.includes(b))
          if (chosen === undefined) throw new Error('no permitted token')
          if (o.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          o.onToken?.(chosen)
          if (chosen === OPEN) state = 1
          else if (chosen === CLOSE) state = 2
          else text += tk.decode([chosen], false)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
    } as never
    const r = await (await createChat(nlEngine, { tokenizer: { json, config } })).send([U('x')], { tools: T, toolChoice: { name: 'f' }, maxTokens: 200 })
    check('maxLength 0 end to end: the call completes with an empty string (0.30.0: newlines until maxTokens)', r.finishReason === 'tool_calls' && r.toolCalls.length === 1 && r.toolCalls[0].name === 'f' && r.toolCalls[0].arguments.e === '' && r.tokens.length < 60, `${r.tokens.length} tokens, ${r.finishReason}, ${JSON.stringify(r.toolCalls[0]?.arguments)}`)
  }

  // '>' in a tool or parameter name cannot be written in the XML protocol (it ends the name): in
  // 0.30.0 the grammar accepted no byte after '<function=a' for a tool 'a>b' (nor after
  // '<parameter=k' for a key 'k>v'), so a turn that opened such a call threw 'no token permitted'
  {
    const engine = cand([[OPEN]])
    const chat = await createChat(engine, { tokenizer: { json, config } })
    const e1 = await errOf(() => chat.send([U('x')], { tools: [{ type: 'function', function: { name: 'a>b' } }], toolChoice: { name: 'a>b' } }))
    const e2 = await errOf(() => chat.send([U('x')], { tools: [{ type: 'function', function: { name: 'f', parameters: { type: 'object', properties: { 'k>v': { type: 'string' } } } } }] }))
    check("xml: '>' in a tool name or a parameter name is refused up front", /tool name "a>b" contains '>'/.test(e1) && /parameter name "k>v" of tool 'f' contains '>'/.test(e2), `${e1} | ${e2}`)
    const { json: jj, config: jc } = miniTokenizer()
    const jtk = new ChatTokenizer(jj, jc)
    const je = mockEngine(jtk)
    je.script([`<tool_call>\n{"name": "a>b", "arguments": {}}\n</tool_call>`])
    const r = await (await createChat(je, { tokenizer: { json: jj, config: jc } })).send([U('x')], { tools: [{ type: 'function', function: { name: 'a>b' } }] })
    check("json protocol: a '>' in a tool name still works", r.toolCalls[0]?.name === 'a>b')
  }

  // a parameter schema without `type` but with object / array keywords is JSON, in the grammar
  // and in the parse (0.30.0 took free text and returned it as a string)
  {
    const T: ChatTool[] = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', required: ['o', 'a'], properties: { o: { properties: { x: { type: 'integer' } }, required: ['x'] }, a: { items: { type: 'integer' } }, any: { description: 'anything' } } } } }]
    const p = parseToolCallXml('<function=f>\n<parameter=o>\n{"x": 3}\n</parameter>\n<parameter=a>\n[1, 2]\n</parameter>\n<parameter=any>\nfree text\n</parameter>\n</function>', T)
    check('untyped object / array parameters parse as JSON; a schema with no such keyword stays raw text', p.name === 'f' && JSON.stringify(p.arguments) === '{"o":{"x":3},"a":[1,2],"any":"free text"}', JSON.stringify(p.arguments))
    check('... and text that is not JSON is not a call', parseToolCallXml('<function=f>\n<parameter=o>\nhello\n</parameter>\n<parameter=a>\n[1]\n</parameter>\n</function>', T).name === '')
    const props = new Map([[bo('f'), { keys: ['o', 'a', 'any'], required: ['o', 'a'], schemas: new Map(Object.entries(T[0].function.parameters!.properties!).map(([k, v]) => [k, v as JsonSchema])) }]])
    const m = new ToolBodyMachineXml([bo('f')], props)
    m.feed(enc.encode('<function=f>\n<parameter=o>\n'))
    check('the grammar holds an untyped object parameter to its schema', !m.clone().feed(enc.encode('h')) && m.clone().feed(enc.encode('{"x": 1}')) && !m.clone().feed(enc.encode('{"x": "s"')))
  }

  // '<tool_call>' spelled from ordinary tokens would open a block the grammar and maxToolCalls
  // never see: the filter refuses the token that completes that text
  {
    const T: ChatTool[] = [{ type: 'function', function: { name: 'ping' } }]
    const real = [[OPEN], ...chars('\n<function=ping>\n</function>\n'), [CLOSE]]
    const spelled = [...chars('<tool_call'), [id('>'), id('!')], ...chars('\n<function=ping>\n</function>\n'), [CLOSE, id('.')], [tk.eosTokenId]]
    const r = await (await createChat(cand([...real, ...spelled]), { tokenizer: { json, config } })).send([U('x')], { tools: T, maxToolCalls: 1 })
    check("a '<tool_call>' spelled from byte tokens cannot open a call (maxToolCalls 1 holds)", r.toolCalls.length === 1 && r.text.startsWith('<tool_call!') && !r.text.includes('<tool_call>'), JSON.stringify([r.text.slice(0, 40), r.toolCalls.length]))
    const r2 = await (await createChat(cand([...chars('Hi '), ...real, [tk.eosTokenId]]), { tokenizer: { json, config } })).send([U('x')], { tools: T })
    check('... a call through the marker token still works, and text with > elsewhere is untouched', r2.toolCalls.length === 1 && r2.text === 'Hi ')
    const r3 = await (await createChat(cand([...chars('a <b> <tool_cal> x>y'), [tk.eosTokenId]]), { tokenizer: { json, config } })).send([U('x')], { tools: T })
    check('... near misses are left alone', r3.text === 'a <b> <tool_cal> x>y', JSON.stringify(r3.text))
    // the real vocabulary: '<', 'tool', '_call', '>' are ordinary tokens that decode to the tag
    const dir = ['examples/model-1.7b-gguf', 'examples/model-t2-2b-gguf'].map((d) => join(root, d)).find((d) => existsSync(join(d, 'tokenizer.json')))
    if (dir) {
      const rj = JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8')), rc = JSON.parse(readFileSync(join(dir, 'tokenizer_config.json'), 'utf8'))
      const rtk = new ChatTokenizer(rj, rc)
      const pieces = ['<', 'tool', '_call', '>'].flatMap((p) => rtk.encode(p))
      const f = makeToolFilter(new TokenByteTable(rtk), { tools: T, ids: { open: rtk.tokenToId('<tool_call>')!, close: rtk.tokenToId('</tool_call>')!, eos: rtk.eosTokenId }, forced: null, format: 'json' })
      for (const t of pieces.slice(0, -1)) f.advance(t)
      check(`real vocabulary (${dir.split('/').pop()}): ${JSON.stringify(pieces)} decode to '<tool_call>' and the last one is refused after the others`, pieces.length === 4 && rtk.decode(pieces) === '<tool_call>' && !f.filter([pieces[3]]).includes(pieces[3]) && f.filter([rtk.tokenToId('<tool_call>')!]).length === 1)
    } else console.log('  [skip] no staged real tokenizer')
  }
})()

// (S3) the chat's turn bookkeeping: contextTokens, stop-string flush, a failed prewarm, restore
// order, stream early exit, toolChoice without tools, the overflow count, reuse checks
await (async () => {
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  const A = (content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ role: 'assistant', content, ...extra })
  const errOf = async (f: () => Promise<unknown>): Promise<string> => { try { await f(); return '' } catch (e) { return (e as Error).message } }
  const { json, config } = miniTokenizer()
  const tk = new ChatTokenizer(json, config)
  const fresh = async (): Promise<{ engine: ReturnType<typeof mockEngine>; chat: Awaited<ReturnType<typeof createChat>> }> => {
    const engine = mockEngine(tk)
    return { engine, chat: await createChat(engine, { tokenizer: { json, config } }) }
  }

  // contextTokens (an engine without the count: the chat's own arithmetic)
  {
    const { engine, chat } = await fresh()
    engine.script(['one two', 'three', 'four five six', 'x', 'y'])
    const r1 = await chat.send([U('hi')])
    const c2 = [U('hi'), A(r1.text), U('more')]
    const r2 = await chat.send(c2)
    check('contextTokens: a cold turn counts its prompt and reply', r1.contextTokens === r1.inputTokenIds.length + r1.tokens.length, `${r1.contextTokens}`)
    check('contextTokens: a reuse turn adds its delta and reply to what the cache held', r2.reusedCache && r2.contextTokens === r1.contextTokens + r2.inputTokenIds.length + r2.tokens.length, `${r2.contextTokens}`)
    const r3 = await chat.send([...c2, A(r2.text), U('again')], { reuseCache: false })
    check('contextTokens: reuseCache false counts the whole prompt again', !r3.reusedCache && r3.contextTokens === r3.inputTokenIds.length + r3.tokens.length)
    await chat.prewarm([{ role: 'system', content: 'S' }])
    const r4 = await chat.send([{ role: 'system', content: 'S' }, U('q')])
    check('contextTokens: after a prewarm, the prewarmed tokens count', r4.reusedCache && r4.contextTokens === engine.prefills.at(-1)!.length + r4.inputTokenIds.length + r4.tokens.length)
    // an engine that reports its own count wins (e.g. a rolled window)
    const counted = mockEngine(tk) as ReturnType<typeof mockEngine> & { contextTokens: number }
    counted.contextTokens = 77
    counted.script(['z'])
    const rc = await (await createChat(counted, { tokenizer: { json, config } })).send([U('hi')])
    check("contextTokens: the engine's own count is taken when it has one", rc.contextTokens === 77)
  }

  // a stop string's held-back prefix at the end of the reply is reply text
  {
    const { engine, chat } = await fresh()
    engine.script(['Hello ST', 'next', 'Hello ST', 'n2'])
    let streamed = ''
    const r = await chat.send([U('x')], { stopSequences: ['STOP'], onText: (d) => (streamed += d) })
    check('a reply that ends on a prefix of a stop string keeps it (text, onText)', r.text === 'Hello ST' && streamed === r.text && r.finishReason === 'stop', JSON.stringify([r.text, streamed]))
    const r2 = await chat.send([U('x'), A(r.text), U('y')])
    const { engine: e2, chat: c2 } = await fresh()
    e2.script(['Hello ST', 'next'])
    const p = await c2.send([U('x')])
    const q = await c2.send([U('x'), A(p.text), U('y')])
    check('... and the next turn extends the cache with the delta a turn without stop strings gets', r2.reusedCache && JSON.stringify(r2.inputTokenIds) === JSON.stringify(q.inputTokenIds))
    const rs = await (async () => { const f = await fresh(); f.engine.script(['ab STOP cd']); return f.chat.send([U('x')], { stopSequences: ['STOP'] }) })()
    check('a completed stop string still cuts there (nothing flushed after it)', rs.text === 'ab ' && rs.finishReason === 'stop')
  }

  // a prewarm whose prefill fails leaves no committed conversation behind
  {
    const { engine, chat } = await fresh()
    engine.script(['first', 'second'])
    const r1 = await chat.send([U('a')])
    const pf = engine.prefill.bind(engine)
    engine.prefill = (async () => { throw new Error('scratch out of memory') }) as never
    const e = await errOf(() => chat.prewarm([{ role: 'system', content: 'S' }]))
    engine.prefill = pf
    const r2 = await chat.send([U('a'), A(r1.text), U('b')])
    check('a failed prewarm: its error surfaces and the next turn is a full prefill (0.30.0 sent a delta onto an emptied engine)', /scratch out of memory/.test(e) && !r2.reusedCache && !engine.calls.at(-1)!.reuse)
  }

  // restore checks the snapshot before the engine is touched
  {
    const { engine, chat } = await fresh()
    engine.script(['old reply', 'snap reply', 'next'])
    const r0 = await chat.send([U('old')])
    const snap = (await chat.save())!
    let restores = 0
    engine.restoreCache = (async () => void restores++) as never
    const bad1 = await errOf(() => chat.restore({ ...snap, images: 'nope' as never }))
    const bad2 = await errOf(() => chat.restore({ ...snap, images: [[{ rows: [1, 2], grid: [1, 1] }]] as never }))
    const bad3 = await errOf(() => chat.restore({ ...snap, committed: [{ role: 'user', content: 'x', n: 1n }] as never }))
    check('restore refuses malformed images / a transcript that cannot be copied before the engine is touched', /images must be/.test(bad1) && /images must be/.test(bad2) && /BigInt/.test(bad3) && restores === 0, `${bad1} | ${bad2} | ${bad3}`)
    const r1 = await chat.send([U('old'), A(r0.text), U('more')])
    check('... and the current conversation stays as it was (the next turn extends it)', r1.reusedCache)
    // the restored transcript is the chat's own copy
    const snap2 = (await chat.save())!
    await chat.restore(snap2)
    ;(snap2.committed[0] as ChatMessage).content = 'edited after restore'
    const r2 = await chat.send([...snap.committed.slice(0, 0), U('old'), A(r0.text), U('more'), A(r1.text), U('again')])
    check('a snapshot edited after restore does not change the restored transcript', r2.reusedCache && restores === 1)
  }

  // stream(): leaving early aborts the turn; a falsy error is still an error
  {
    // an engine that takes a little time per token and honours the signal
    const slow = (tk2: ChatTokenizer) => {
      const e = mockEngine(tk2)
      const seen: { aborted: boolean; emitted: number }[] = []
      e.generate = async (ids: number[], o: GenerateOptions = {}) => {
        e.calls.push({ ids: [...ids], reuse: o.reuseCache ?? false })
        const out: number[] = []
        const rec = { aborted: false, emitted: 0 }
        seen.push(rec)
        for (const t of tk2.encode('word '.repeat(60), false)) {
          await new Promise((r) => setTimeout(r, 1))
          if (o.signal?.aborted) { rec.aborted = true; break }
          out.push(t)
          rec.emitted++
          o.onToken?.(t)
        }
        return { tokens: out, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      }
      return { e, seen }
    }
    const { e, seen } = slow(tk)
    const chat = await createChat(e, { tokenizer: { json, config } })
    const cold = await chat.send([U('s')])
    const full = seen[0].emitted
    let got = ''
    for await (const d of chat.stream([U('s')])) { got += d; break }
    const t0 = performance.now()
    const next = await chat.send([U('s'), A(cold.text), U('t')])
    const ms = performance.now() - t0
    check('stream(): a break aborts the turn at once (the engine saw the abort, a few tokens in)', seen[1].aborted && seen[1].emitted < 10 && got.length > 0, `${seen[1].emitted} of ${full} tokens`)
    check('... the next send runs after it, as a full prefill (the aborted turn kept no cache)', !next.reusedCache && seen.length === 3 && seen[2].emitted === full && ms < 1000, `${ms.toFixed(0)} ms`)
    const it = chat.stream([U('s')])
    await it.return(undefined as never)
    await new Promise((r) => setTimeout(r, 20))
    check('stream(): return() before the first next() aborts the turn too', seen[3]?.aborted === true, JSON.stringify(seen[3]))
    const user = new AbortController()
    let n = 0
    const fin = await (async () => { const g = chat.stream([U('s')], { signal: user.signal }); for (;;) { const x = await g.next(); if (x.done) return x.value; if (++n === 2) user.abort() } })()
    check("stream(): the caller's own signal still aborts (finishReason abort)", fin.finishReason === 'abort')
    // a send that rejects with a falsy value: the stream throws it (0.30.0 returned null as the result)
    const { createRecoverableChat } = await import('../src/chat/index')
    const falsy = await createRecoverableChat({ create: async () => ({ engine: { lost: new Promise(() => {}), alive() {} } as never, chat: { send: () => Promise.reject(0) } as never }) })
    let caught: unknown = 'nothing'
    try { for await (const _ of falsy.stream([U('s')])) void _ } catch (x) { caught = x }
    check('stream(): a rejection with a falsy value is thrown, not returned as a null result', caught === 0, String(caught))
    const { e: e2, seen: seen2 } = slow(tk)
    const rec = await createRecoverableChat({ create: async () => ({ engine: e2, chat: await createChat(e2, { tokenizer: { json, config } }) }) })
    for await (const _ of rec.stream([U('s')])) break
    await new Promise((r) => setTimeout(r, 20))
    check('createRecoverableChat stream(): a break aborts the turn too', seen2[0].aborted && seen2[0].emitted < 10)
  }

  // toolChoice that needs tools, without tools
  {
    const { engine, chat } = await fresh()
    engine.script(['prose'])
    const e1 = await errOf(() => chat.send([U('x')], { toolChoice: 'required' }))
    const e2 = await errOf(() => chat.send([U('x')], { tools: [], toolChoice: { name: 'get' } }))
    const ok = await chat.send([U('x')], { toolChoice: 'none' })
    check("toolChoice 'required' / { name } with no tools throws (0.30.0 ran a plain turn and returned prose)", /needs tools/.test(e1) && /needs tools/.test(e2) && ok.text === 'prose' && engine.calls.length === 1, `${e1} | ${e2}`)
  }

  // onOverflow on a reuse turn reports the whole prompt: the cached tokens plus the delta
  {
    const { engine, chat } = await fresh()
    engine.script(['a reply'])
    const r1 = await chat.send([U('q')])
    const gen = engine.generate.bind(engine)
    let info: { promptTokenCount: number; maxSeqLen: number } | null = null
    let delta = 0
    engine.generate = (async (ids: number[], o: GenerateOptions = {}) => {
      if (o.reuseCache) { delta = ids.length; throw new Error(`generate: prompt length ${r1.contextTokens + ids.length} exceeds maxSeqLen 128; trim history or raise maxSeqLen`) }
      return gen(ids, o)
    }) as never
    engine.script(['trimmed'])
    const r = await chat.send([U('q'), A(r1.text), U('next')], { onOverflow: (i) => ((info = i), [U('next')]) })
    const got = info as { promptTokenCount: number } | null
    check('onOverflow on a reuse turn: promptTokenCount is cached + delta (0.30.0 gave the delta alone)', got?.promptTokenCount === r1.contextTokens + delta && delta > 0 && r.text === 'trimmed' && r.contextTokens === r.inputTokenIds.length + r.tokens.length, `${got?.promptTokenCount} vs ${r1.contextTokens} + ${delta}`)
  }

  // reuse checks: the caller's message objects, reasoning, template switches, picture grids
  {
    const { engine, chat } = await fresh()
    engine.script(['r1', 'r2'])
    const u1 = U('first')
    const r1 = await chat.send([u1])
    u1.content = 'edited in place'
    const r2 = await chat.send([u1, A(r1.text), U('second')])
    check('a message edited in place after its turn is a different conversation (0.30.0 reused the cache)', !r2.reusedCache)
    const { engine: e2, chat: c2 } = await fresh()
    e2.script(['p1', 'p2', 'p3'])
    const p1 = await c2.send([U('a')])
    const p2 = await c2.send([U('a'), A(p1.text, { reasoning_content: '' }), U('b')])
    check("reasoning_content '' or absent on a past turn is the same message", p2.reusedCache)
    const r5 = await c2.send([U('a'), A(p1.text), U('b'), A(p2.text, { reasoning_content: 'thought' }), U('c')])
    check('a past turn given reasoning it did not have is a different conversation', !r5.reusedCache)
  }
  {
    const tmpl = readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2-27b.jinja'), 'utf8')
    const { json: j2, config: c2 } = miniTokenizer(tmpl)
    const t2 = new ChatTokenizer(j2, c2)
    const engine = mockEngine(t2)
    const chat = await createChat(engine, { tokenizer: { json: j2, config: c2 } })
    engine.script(['a', 'b', 'c', 'd'])
    const ra = await chat.send([U('one')])
    const rb = await chat.send([U('one'), A(ra.text), U('two')])
    const four = [U('one'), A(ra.text), U('two'), A(rb.text), U('three')]
    const differs = t2.applyChatTemplate(four.slice(0, 4), { addGenerationPrompt: false, enableThinking: false, preserveThinking: true }) !== t2.applyChatTemplate(four.slice(0, 4), { addGenerationPrompt: false, enableThinking: false, preserveThinking: false })
    const rc = await chat.send(four, { preserveThinking: false })
    check('27B template: a turn whose preserveThinking renders the history differently does not extend the cache', rb.reusedCache && differs && !rc.reusedCache)
    const rd = await chat.send([...four, A(rc.text), U('four')], { preserveThinking: false })
    check('... the same setting on the next turn does', rd.reusedCache)
  }
  {
    const tmpl = readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8')
    const { json: j3, config: c3 } = miniTokenizer(tmpl)
    const t3 = new ChatTokenizer(j3, c3)
    const engine = mockEngine(t3)
    const chat = await createChat(engine, { tokenizer: { json: j3, config: c3 } })
    engine.script(['seen', 'again', 'third'])
    const rows = new Float32Array(2 * 4).fill(1)
    const pic = (grid: [number, number]): ChatMessage => ({ role: 'user', content: [{ type: 'image', image: { rows, grid } }, { type: 'text', text: 'what?' }] })
    const r1 = await chat.send([pic([2, 1])])
    const same = await chat.send([pic([2, 1]), A(r1.text), U('more')])
    const r2 = await chat.send([pic([1, 2]), A(r1.text), U('more'), A(same.text), U('x')])
    check('the same rows on another grid are another picture (0.30.0 compared rows only when they were one array)', same.reusedCache && !r2.reusedCache)
  }
  // string arguments on an XML-format template, next to a null argument
  {
    const { json: jx, config: cx } = miniTokenizer(QWEN35_XML_TEMPLATE)
    const tx = new ChatTokenizer(jx, cx)
    const chat = await createChat(mockEngine(tx), { tokenizer: { json: jx, config: cx } })
    const hist: ChatMessage[] = [U('go'), A('', { tool_calls: [{ name: 'f', arguments: '{"a": 1}' }, { name: 'g', arguments: { b: null } }] }), { role: 'tool', content: '1' }, { role: 'tool', content: '2' }]
    const ids = chat.countTokens(hist)
    const text = tx.decode(tx.encode(tx.applyChatTemplate([U('go'), A('', { tool_calls: [{ name: 'f', arguments: { a: 1 } }, { name: 'g', arguments: { b: 'null' } }] }), { role: 'tool', content: '1' }, { role: 'tool', content: '2' }])), false)
    check('XML template: arguments given as a JSON string render as their object (0.30.0 turned them into one parameter per character)', ids === tx.encode(text, false).length, `${ids} vs ${tx.encode(text, false).length}`)
  }
})()

// ── (T) 0.31.0 ──────────────────────────────────────────────────────────────────────────────
console.log('\n(T) 0.31.0: unclosed </parameter, prewarm on Qwen3.5 templates, stopAtMaxToolCalls, countTokens with pictures')

// (T1) an XML text value cannot hold '</parameter' unless its '>' follows (it is the closer):
// a model that wrote '</parameter' and then a newline ran the rest of the call into the value
await (async () => {
  const { makeToolFilter } = await import('../src/chat/tools')
  const enc = new TextEncoder()
  const bo = ToolBodyMachine.bytesOf
  const S: JsonSchema = { type: 'string' }
  const props = (schemas: Record<string, JsonSchema>, required: string[] = []): Map<string, XmlProps> =>
    new Map([[bo('write'), { keys: Object.keys(schemas).map(bo), required: required.map(bo), schemas: new Map(Object.entries(schemas).map(([k, v]) => [bo(k), v])) }]])
  type XmlProps = { keys: string[]; required: string[]; schemas: Map<string, JsonSchema> }
  const WP = props({ path: S, content: S }, ['path', 'content'])
  const at = (p: Map<string, XmlProps>, head: string): ToolBodyMachineXml => { const m = new ToolBodyMachineXml([bo('write')], p); if (!m.feed(enc.encode(head))) throw new Error(`head refused: ${JSON.stringify(head)}`); return m }
  const ok = (m: ToolBodyMachineXml, s: string): boolean => m.clone().feed(enc.encode(s))
  const PATH = '<function=write>\n<parameter=path>\n'
  const m = at(WP, PATH + 'src/a.ts\n</parameter')
  check("xml text: after '</parameter' only '>' may follow (newline, space, '<', 's', end-of-value text refused)", ok(m, '>') && ok(m, '>\n<parameter=content>\nx') && !ok(m, '\n') && !ok(m, ' ') && !ok(m, '<') && !ok(m, 's') && !ok(m, '/') && !ok(m, 'x'))
  check("... the same without the scaffold newline before it", (() => { const d = at(WP, PATH + 'src/a.ts</parameter'); return ok(d, '>') && !ok(d, '\n') })())
  const bleed = PATH + 'src/a.ts\n</parameter\n<parameter=content>\nfile body\n</parameter>\n</function>'
  check('the call that bled a file into its path is refused by the grammar', !new ToolBodyMachineXml([bo('write')], WP).feed(enc.encode(bleed)))
  const T: ChatTool[] = [{ type: 'function', function: { name: 'write', parameters: { type: 'object', required: ['path', 'content'], properties: { path: { type: 'string' }, content: { type: 'string' } } } } }]
  const bled = parseToolCallXml(bleed, T)
  check("... and by parseToolCallXml (0.30.4 returned path = everything up to the content's closer)", bled.name === '' && bled.raw === bleed, JSON.stringify(bled.arguments))
  // legitimate code and markdown in a file-content value: unchanged, byte for byte
  const files = [
    '<p>Hello</p>\n</div>\n<br/>',
    'const a: Array<string> = []\nif (a < b && c </ d) {}\nx</p y</pa z</param w</paramete v</param>',
    '# Title\n\n```xml\n<parameters>\n  <parameter name="a">1</parameter >\n</parameter-list>\n```\n',
    '<function=evil>\n<parameter=x>\nnested looking text\n</function>\n',
    '</ parameter> and </PARAMETER and </Parameter and <\\/parameter',
    'ends with a lone <',
    'çğş </p> 👍🏽 </param ü',
  ]
  const isOk = files.filter((f) => !f.includes('</parameter')).every((f) => {
    const raw = `${PATH}x.html\n</parameter>\n<parameter=content>\n${f}\n</parameter>\n</function>`
    const mm = new ToolBodyMachineXml([bo('write')], WP)
    const p = parseToolCallXml(raw, T)
    return mm.feed(enc.encode(raw)) && mm.complete && p.name === 'write' && p.arguments.content === f && p.arguments.path === 'x.html'
  })
  check("code and markdown with '<', '</', '</p', '</param', '</paramete', '</PARAMETER' still go through, and parse back as written", isOk)
  const tags = ['<parameters>\n</parameters>', 'a</parameter-list>', '</parameterMap>', '</parameter >', '</parameter\n']
  check("'</parameters>', '</parameter-list>', '</parameter >' and the like cannot be written in a text value (as '</parameter>' never could)", tags.every((t) => !ok(at(WP, PATH), t)) && tags.every((t) => parseToolCallXml(`${PATH}${t}\n</parameter>\n<parameter=content>\nc\n</parameter>\n</function>`, T).name === ''))
  check('a value may still end right after a closer look-alike that is not one', ok(at(WP, PATH), 'a</paramete\n</parameter>') && ok(at(WP, PATH), 'a</param\n</parameter>') && ok(at(WP, PATH), 'a<\n</parameter>'))
  // minLength / maxLength / nullable next to the rule
  const L = props({ path: { type: 'string', minLength: 3, maxLength: 6 }, content: S }, ['path'])
  const L0 = at(L, PATH)
  check("minLength: a value too short to close may not write '</parameter' (it could only be followed by the refused '>')", !ok(L0, 'a</parameter') && !ok(L0, 'a\n</parameter') && ok(L0, 'a</paramete') && ok(L0, 'abc</parameter>') && ok(L0, 'abc\n</parameter>'))
  check('maxLength: unchanged at the bound', ok(L0, 'abcdef\n</parameter>') && !ok(L0, 'abcdefg') && at(L, PATH + 'abcdef').forcedNext() === 0x0a)
  const N = props({ path: { type: ['string', 'null'], minLength: 5 }, content: S })
  check("nullable: 'null' still closes below minLength", ok(at(N, PATH), 'null\n</parameter>') && ok(at(N, PATH), 'null</parameter>') && !ok(at(N, PATH), 'nul</parameter'))
  // JSON-valued parameters: a JSON string may not spell '</parameter>' (the parse ends the value
  // at the first one, so such a call never parsed); '</parameter' alone is harmless there
  const J = props({ path: S, content: { type: 'array', items: { type: 'string' } } })
  const J0 = at(J, '<function=write>\n<parameter=content>\n')
  check("json value: a string spelling '</parameter>' is refused at its '>', '\\u003c' spells it, '</parameter' alone is fine", !ok(J0, '["a</parameter>') && ok(J0, '["a</parameter"]\n</parameter>') && ok(J0, '["a\\u003c/parameter>"]\n</parameter>') && ok(J0, '["</parameters>"]\n</parameter>'))
  const JT: ChatTool[] = [{ type: 'function', function: { name: 'write', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'array', items: { type: 'string' } } } } } }]
  check("... and parseToolCallXml reads '</parameter' inside a JSON value as before", JSON.stringify(parseToolCallXml('<function=write>\n<parameter=content>\n["a</parameter", "</parameters>"]\n</parameter>\n</function>', JT).arguments.content) === '["a</parameter","</parameters>"]')
  const ET: ChatTool[] = [{ type: 'function', function: { name: 'write', parameters: { type: 'object', properties: { path: { enum: ['x</parameterY', 'z'] } } } } }]
  check("an enum literal holding '</parameter' still parses (the grammar forced it)", parseToolCallXml('<function=write>\n<parameter=path>\nx</parameterY\n</parameter>\n</function>', ET).arguments.path === 'x</parameterY')
  // the token level: fused and split tokens (a byte-level mock table)
  const toks = ['</', 'parameter', '>\n', '\n', '</parameter', 'parameter\n', 'parameters', '>', ' x', 'src/a.ts', PATH, '<parameter=content>\n', 'meter', 'para', '\n</parameter>\n']
  const tbl = { bytes: (i: number) => (i >= 100 && i < 100 + toks.length ? enc.encode(toks[i - 100]) : null) } as unknown as TokenByteTable
  const tid = (s: string): number => 100 + toks.indexOf(s)
  const prep = { tools: T, ids: { open: 1, close: 2, eos: 3 }, forced: null, format: 'xml' as const }
  const all = toks.map(tid)
  const f = makeToolFilter(tbl, prep)
  f.advance(1)
  for (const t of [PATH, 'src/a.ts', '\n']) f.advance(tid(t))
  const after = f.filter(all).map((i) => toks[i - 100])
  check("token level: after 'src/a.ts\\n' the split and fused spellings of the closer are allowed", after.includes('</') && after.includes('</parameter') && after.includes('parameter\n'), JSON.stringify(after))
  f.advance(tid('</'))
  const mid = f.filter(all).map((i) => toks[i - 100])
  check("token level: after '</', 'parameter' is allowed, 'parameter\\n' (fusing an unclosed closer) and 'parameters' are not", mid.includes('parameter') && !mid.includes('parameter\n') && !mid.includes('parameters') && mid.includes('para') && mid.includes(' x'), JSON.stringify(mid))
  f.advance(tid('parameter'))
  const end = f.filter(all).map((i) => toks[i - 100])
  check("token level: after '</parameter' only tokens starting with '>' are allowed ('>' and '>\\n')", end.length === 2 && end.includes('>') && end.includes('>\n'), JSON.stringify(end))
  // end to end on the mini XML template: the "model" wants a newline after '</parameter', the
  // filter takes the next candidate ('>'), and the call is the call that was meant
  {
    const { json, config } = miniTokenizer(QWEN35_XML_TEMPLATE)
    const tk = new ChatTokenizer(json, config)
    const id = (ch: string): number => tk.encode(ch, false)[0]
    const OPEN = tk.tokenToId('<tool_call>') as number, CLOSE = tk.tokenToId('</tool_call>') as number
    const chars = (s: string): number[][] => [...s].map((c) => [id(c)])
    const steps = [[OPEN], ...chars('\n<function=write>\n<parameter=path>\nsrc/a.ts\n</parameter'), [id('\n'), id('>')], ...chars('\n<parameter=content>\nlet a = 1 </p\n</parameter>\n</function>\n'), [CLOSE], [tk.eosTokenId]]
    const eng = {
      async generate(_ids: number[], o: GenerateOptions = {}): Promise<GenerateResult> {
        const tokens: number[] = []
        for (const step of steps) {
          const perm = o.candidateFilter ? o.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
          const chosen = step.find((b) => perm.includes(b))
          if (chosen === undefined) throw new Error('no permitted token')
          if (o.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          o.onToken?.(chosen)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
    } as never as Engine
    const r = await (await createChat(eng, { tokenizer: { json, config } })).send([{ role: 'user', content: 'write it' }], { tools: T })
    check("end to end: a newline wanted after '</parameter' becomes the '>', and path and content are what they should be", r.toolCalls.length === 1 && r.toolCalls[0].name === 'write' && r.toolCalls[0].arguments.path === 'src/a.ts' && r.toolCalls[0].arguments.content === 'let a = 1 </p', JSON.stringify(r.toolCalls[0]?.arguments))
  }
})()

// (T2) prewarm() of a system-only prefix on every template: the Qwen3.5 templates raise without a
// user query (0.30.4 threw); the prewarmed tokens plus the first turn's delta must be the cold
// render of that turn, token for token
await (async () => {
  const tmplOf = (name: string): string => readFileSync(join(root, 'test-fixtures', 'templates', `${name}.jinja`), 'utf8')
  const TOOLS: ChatTool[] = [{ type: 'function', function: { name: 'read_file', description: 'Read a file', parameters: { type: 'object', required: ['path'], properties: { path: { type: 'string', maxLength: 200 } } } } }]
  const SYS: ChatMessage = { role: 'system', content: 'You are a careful coding agent. Answer briefly.' }
  const FIRST = ['hi', 'What is in src/a.ts?', '  leading spaces and a trailing newline\n', '\nstarts with a newline', 'çğş 中文 👍🏽', 'x'.repeat(400), 'a <tool_call> look-alike and <|im_end|> as text']
  const cases: Array<{ label: string; tok: { json: unknown; config: Record<string, unknown> }; qwen35: boolean; effort?: boolean }> = [
    { label: 'mini ChatML (Qwen3 shape)', tok: miniTokenizer(), qwen35: false },
    { label: 'mini Qwen3.5 shape', tok: miniTokenizer(QWEN35_TEMPLATE), qwen35: true },
    { label: 'Ternary-Bonsai-2 template', tok: miniTokenizer(tmplOf('ternary-bonsai-2')), qwen35: true },
    { label: 'Ternary-Bonsai-2 27B template', tok: miniTokenizer(tmplOf('ternary-bonsai-2-27b')), qwen35: true, effort: true },
  ]
  // the real tokenizers too, where staged (the real BPE merges across the boundary)
  for (const [d, qwen35] of [['model-1.7b-gguf', false], ['model-t2-2b-gguf', true]] as const) {
    const p = join(root, 'examples', d)
    if (!existsSync(join(p, 'tokenizer.json'))) continue
    const json = JSON.parse(readFileSync(join(p, 'tokenizer.json'), 'utf8')), config = JSON.parse(readFileSync(join(p, 'tokenizer_config.json'), 'utf8'))
    cases.push({ label: `${d} (real tokenizer and template)`, tok: { json, config }, qwen35 })
    if (qwen35) cases.push({ label: `${d} tokenizer with the 27B template`, tok: { json, config: { ...config, chat_template: tmplOf('ternary-bonsai-2-27b') } }, qwen35, effort: true })
  }
  for (const c of cases) {
    const tk = new ChatTokenizer(c.tok.json, c.tok.config)
    const engine = mockEngine(tk)
    const chat = await createChat(engine, { tokenizer: c.tok })
    const cold = (msgs: ChatMessage[], o: Parameters<ChatTokenizer['applyChatTemplate']>[1]): number[] => tk.encode(tk.applyChatTemplate(msgs, o), false)
    let threwOld = false
    try { tk.applyChatTemplate([SYS], { addGenerationPrompt: false, enableThinking: false }) } catch { threwOld = true }
    check(`${c.label}: the template ${c.qwen35 ? 'refuses' : 'renders'} a system-only conversation`, threwOld === c.qwen35)
    let exact = 0, reused = 0, n = 0
    const bad: string[] = []
    for (const tools of [undefined, TOOLS]) {
      for (const q of FIRST) {
        chat.reset()
        await chat.prewarm([SYS], tools ? { tools } : {})
        const pre = engine.prefills[engine.prefills.length - 1]
        engine.script(['ok'])
        const msgs: ChatMessage[] = [SYS, { role: 'user', content: q }]
        const r = await chat.send(msgs, tools ? { tools } : {})
        n++
        if (r.reusedCache) reused++
        const want = cold(msgs, { addGenerationPrompt: true, enableThinking: false, tools })
        if (JSON.stringify([...pre, ...r.inputTokenIds]) === JSON.stringify(want)) exact++
        else bad.push(`${tools ? 'tools' : 'no tools'} ${JSON.stringify(q.slice(0, 20))}: ${pre.length}+${r.inputTokenIds.length} vs ${want.length}`)
        if (!c.qwen35 && JSON.stringify(pre) !== JSON.stringify(tk.encode(tk.applyChatTemplate([SYS], { addGenerationPrompt: false, enableThinking: false, tools }).replace(/\n$/, ''), false))) bad.push('prewarm tokens differ from the 0.30.4 render')
      }
    }
    check(`${c.label}: prewarm([system]) then the first turn: ${reused}/${n} extend the cache, prewarm + delta == the cold render in ${exact}/${n} (with and without tools, ${FIRST.length} first messages)`, reused === n && exact === n && bad.length === 0, bad.slice(0, 2).join(' | '))
    // a later turn with padded text: its delta is the template's own rendering of the turn (the
    // Qwen3.5 templates trim a user turn's text; up to 0.30.4 the delta kept the whitespace)
    {
      chat.reset()
      engine.script(['A1', 'A2'])
      const u1: ChatMessage = { role: 'user', content: '  one  ' }, u2: ChatMessage = { role: 'user', content: '\n two \n ' }
      const r1 = await chat.send([SYS, u1])
      const conv = [SYS, u1, { role: 'assistant', content: r1.text }, u2]
      const r2 = await chat.send(conv)
      const coldStr = tk.applyChatTemplate(conv, { addGenerationPrompt: true, enableThinking: false })
      const want = tk.encode(`${tk.eosToken}\n${coldStr.slice(coldStr.lastIndexOf('<|im_start|>user'))}`, false)
      check(`${c.label}: a later turn's delta renders its text as the template does (${tk.applyChatTemplate([{ role: 'user', content: ' x ' }]).includes(' x ') ? 'kept as written' : 'trimmed'})`, r2.reusedCache && JSON.stringify(r2.inputTokenIds) === JSON.stringify(want), JSON.stringify(tk.decode(r2.inputTokenIds, false).slice(0, 40)))
    }
    // thinking: a think turn prefills afresh (as on every template) and renders as a cold one
    chat.reset()
    await chat.prewarm([SYS], { tools: TOOLS })
    engine.script(['<think>\nhm\n</think>\n\nok'])
    const rt = await chat.send([SYS, { role: 'user', content: 'think first' }], { tools: TOOLS, think: true })
    check(`${c.label}: a thinking first turn after the prewarm prefills afresh with the thinking render`, !rt.reusedCache && JSON.stringify(rt.inputTokenIds) === JSON.stringify(cold([SYS, { role: 'user', content: 'think first' }], { addGenerationPrompt: true, enableThinking: true, tools: TOOLS })))
    if (c.effort) {
      chat.reset()
      await chat.prewarm([SYS])
      const pre = engine.prefills[engine.prefills.length - 1]
      engine.script(['ok'])
      const m2: ChatMessage[] = [SYS, { role: 'user', content: 'q' }]
      const re = await chat.send(m2, { reasoningEffort: 'low', preserveThinking: false })
      check(`${c.label}: a non-thinking turn with reasoningEffort / preserveThinking set still extends the prewarm token for token`, re.reusedCache && JSON.stringify([...pre, ...re.inputTokenIds]) === JSON.stringify(cold(m2, { addGenerationPrompt: true, enableThinking: false, reasoningEffort: 'low', preserveThinking: false })))
    }
    if (c.qwen35) {
      let e = ''
      try { await chat.prewarm([]) } catch (x) { e = (x as Error).message }
      check(`${c.label}: prewarm([]) still throws the template's own error`, /No messages provided|No user query/.test(e), e)
      // a longer prefix that renders on its own is warmed as before
      chat.reset()
      const hist: ChatMessage[] = [SYS, { role: 'user', content: 'u1' }, { role: 'assistant', content: 'a1' }]
      await chat.prewarm(hist)
      check(`${c.label}: a prefix with a user turn is rendered as in 0.30.4`, JSON.stringify(engine.prefills[engine.prefills.length - 1]) === JSON.stringify(tk.encode(tk.applyChatTemplate(hist, { addGenerationPrompt: false, enableThinking: false }).replace(/\n$/, ''), false)))
      // save({ delta: true }) works on the prewarmed prefix
      chat.reset()
      await chat.prewarm([SYS])
      engine.script(['fine'])
      await chat.send([SYS, { role: 'user', content: 'go' }])
      let se = ''
      try { await chat.save({ delta: true }) } catch (x) { se = (x as Error).message }
      check(`${c.label}: save({ delta: true }) after a system-only prewarm`, se === '', se)
    }
  }
})()

// (T3) stopAtMaxToolCalls: the reply ends at eos right after the last call maxToolCalls allows
// has closed (the "model" would go on with stray closing tags); default unchanged
await (async () => {
  const U = (content: string): ChatMessage => ({ role: 'user', content })
  const T: ChatTool[] = [
    { type: 'function', function: { name: 'get', parameters: { type: 'object', required: ['q'], properties: { q: { type: 'string' } } } } },
    { type: 'function', function: { name: 'ping' } },
  ]
  const jcall = (name: string, args: Record<string, unknown>): string => `\n{"name": "${name}", "arguments": ${JSON.stringify(args)}}\n`
  const xcall = (name: string, args: Record<string, unknown>): string => `\n<function=${name}>\n${Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>\n`).join('')}</function>\n`
  for (const { fmt, template, body } of [{ fmt: 'json', template: CHATML_TEMPLATE, body: jcall }, { fmt: 'xml', template: QWEN35_XML_TEMPLATE, body: xcall }] as const) {
    const { json, config } = miniTokenizer(template)
    const tk = new ChatTokenizer(json, config)
    const id = (ch: string): number => tk.encode(ch, false)[0]
    const OPEN = tk.tokenToId('<tool_call>') as number, CLOSE = tk.tokenToId('</tool_call>') as number, EOS = tk.eosTokenId
    const chars = (s: string): number[][] => [...s].map((c) => [id(c)])
    // after each close the "model" ranks stray text first and eos second
    const junk = [...' </function> </tool_call>'].map((c) => [id(c), EOS])
    const callSteps = (name: string, args: Record<string, unknown>): number[][] => [[OPEN], ...chars(body(name, args)), [CLOSE]]
    const run = async (steps: number[][], o: ChatSendOptions, chat?: Chat): Promise<{ r: ChatResult; chat: Chat; generated: number[][] }> => {
      const generated: number[][] = []
      const eng = {
        async generate(ids: number[], g: GenerateOptions = {}): Promise<GenerateResult> {
          generated.push(ids)
          const tokens: number[] = []
          for (const step of steps) {
            if (tokens.length >= (g.maxTokens ?? 512)) break
            const perm = g.candidateFilter ? g.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
            const chosen = step.find((b) => perm.includes(b))
            if (chosen === undefined) throw new Error('no permitted token')
            if (g.stopTokens?.includes(chosen)) break
            tokens.push(chosen)
            g.onToken?.(chosen)
          }
          return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
        },
        async prefill() { return { prefillMs: 1 } },
        resetCache() {},
      } as never as Engine
      const c = chat ?? (await createChat(eng, { tokenizer: { json, config } }))
      return { r: await c.send([U('go')], o), chat: c, generated }
    }
    const one = [...chars('Checking.'), ...callSteps('get', { q: 'x' }), ...junk, [EOS]]
    const off = await run(one, { tools: T, maxToolCalls: 1 })
    check(`${fmt}: without stopAtMaxToolCalls the reply goes on past the last call (as in 0.30.4)`, off.r.text === 'Checking. </function> </tool_call>' && off.r.toolCalls.length === 1 && off.r.finishReason === 'tool_calls', JSON.stringify(off.r.text))
    const on = await run(one, { tools: T, maxToolCalls: 1, stopAtMaxToolCalls: true })
    check(`${fmt}: with it the reply ends at eos right after the call closes: no trailing text, 'tool_calls'`, on.r.text === 'Checking.' && on.r.toolCalls.length === 1 && on.r.toolCalls[0].name === 'get' && on.r.tokens[on.r.tokens.length - 1] === CLOSE && on.r.finishReason === 'tool_calls', JSON.stringify([on.r.text, on.r.tokens.slice(-2)]))
    // two calls allowed: text after the first, the end after the second
    const two = [...callSteps('ping', {}), ...chars(' then'), ...callSteps('get', { q: 'y' }), ...junk, [EOS]]
    const t2 = await run(two, { tools: T, maxToolCalls: 2, stopAtMaxToolCalls: true })
    check(`${fmt}: maxToolCalls 2: text after the first call, the end right after the second`, t2.r.text === ' then' && t2.r.toolCalls.map((c) => c.name).join() === 'ping,get' && t2.r.tokens[t2.r.tokens.length - 1] === CLOSE, JSON.stringify(t2.r.text))
    // fewer calls than allowed: the reply continues as usual
    const few = await run([...callSteps('ping', {}), ...chars(' done'), [EOS]], { tools: T, maxToolCalls: 2, stopAtMaxToolCalls: true })
    check(`${fmt}: fewer calls than maxToolCalls: the reply goes on and ends at its own eos`, few.r.text === ' done' && few.r.toolCalls.length === 1)
    // 'required' and maxToolCalls 1
    const req = await run([...callSteps('get', { q: 'z' }), ...junk, [EOS]], { tools: T, toolChoice: 'required', maxToolCalls: 1, stopAtMaxToolCalls: true })
    check(`${fmt}: toolChoice 'required' + maxToolCalls 1: one call, then the end`, req.r.text === '' && req.r.toolCalls.length === 1 && req.r.finishReason === 'tool_calls')
    // no effect without maxToolCalls, or with 0
    const none = await run(one, { tools: T, stopAtMaxToolCalls: true })
    check(`${fmt}: no effect without maxToolCalls`, none.r.text === off.r.text)
    const zero = await run([...chars('No calls'), ...junk, [EOS]], { tools: T, maxToolCalls: 0, stopAtMaxToolCalls: true })
    check(`${fmt}: no effect with maxToolCalls 0 (the reply is text until its eos)`, zero.r.text === 'No calls </function> </tool_call>' && zero.r.toolCalls.length === 0)
    // the turn is kept: giving back the result extends the cache with the tool message only
    const keep = await run(one, { tools: T, maxToolCalls: 1, stopAtMaxToolCalls: true })
    const next = await keep.chat.send([U('go'), { role: 'assistant', content: keep.r.text, tool_calls: keep.r.toolCalls }, { role: 'tool', content: 'RESULT' }], { tools: T })
    const delta = tk.decode(next.inputTokenIds, false)
    check(`${fmt}: the stopped turn stays in the cache: the tool result extends it (eos re-inserted, then the result)`, next.reusedCache && delta.startsWith(`${tk.eosToken}\n`) && delta.includes('RESULT') && !delta.includes('go'), JSON.stringify(delta.slice(0, 60)))
    // createRecoverableChat passes the option through
    const { createRecoverableChat } = await import('../src/chat/index')
    const steps = one
    const eng = {
      async generate(_ids: number[], g: GenerateOptions = {}): Promise<GenerateResult> {
        const tokens: number[] = []
        for (const step of steps) {
          const perm = g.candidateFilter ? g.candidateFilter(Uint32Array.from(step), new Float32Array(step.length)) : step
          const chosen = step.find((b) => perm.includes(b)) as number
          if (g.stopTokens?.includes(chosen)) break
          tokens.push(chosen)
          g.onToken?.(chosen)
        }
        return { tokens, prefillMs: 1, decodeMs: 1, tokensPerSecond: 1, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
      },
      async prefill() { return { prefillMs: 1 } },
      resetCache() {},
      dispose() {},
      lost: new Promise(() => {}),
    } as never as Engine
    const rc = await createRecoverableChat({ create: async () => ({ engine: eng, chat: await createChat(eng, { tokenizer: { json, config } }) }) })
    const rr = await rc.send([U('go')], { tools: T, maxToolCalls: 1, stopAtMaxToolCalls: true })
    check(`${fmt}: createRecoverableChat passes stopAtMaxToolCalls through`, rr.text === 'Checking.' && rr.toolCalls.length === 1, JSON.stringify(rr.text))
    rc.dispose()
  }
})()

// (T4) countTokens with pictures not encoded yet: the encoder's plan for the size the source
// states (what send() then uses), or imageTokens; encoded pictures count exactly as before
await (async () => {
  const tmpl = readFileSync(join(root, 'test-fixtures', 'templates', 'ternary-bonsai-2.jinja'), 'utf8')
  const { json, config } = miniTokenizer(tmpl)
  const tk = new ChatTokenizer(json, config)
  const HID = 4, ALIGN = 32
  // a stand-in encoder: a picture of w x h pixels gets ceil(w/32) x ceil(h/32) tokens (at least 2 x 2)
  const planOf = (w: number, h: number): { tokens: number; grid: [number, number] } => {
    const g: [number, number] = [Math.max(2, Math.ceil(w / ALIGN)), Math.max(2, Math.ceil(h / ALIGN))]
    return { grid: g, tokens: g[0] * g[1] }
  }
  let encodes = 0
  const size = (im: Record<string, unknown>): [number, number] => ('naturalWidth' in im ? [im.naturalWidth as number, im.naturalHeight as number] : 'size' in im ? (im.decoded as [number, number]) : [im.width as number, im.height as number])
  const vision = {
    encode: async (im: Record<string, unknown>) => { encodes++; const p = planOf(...size(im)); return { rows: new Float32Array(p.tokens * HID).fill(1), grid: p.grid } },
    plan: (w: number, h: number) => planOf(w, h),
  }
  const mk = async (v: unknown = vision) => {
    const engine = mockEngine(tk)
    return { engine, chat: await createChat(engine, { tokenizer: { json, config }, ...(v ? { vision: v as never } : {}) }) }
  }
  const pic = (image: unknown, text = 'What is this?'): ChatMessage => ({ role: 'user', content: [{ type: 'image', image }, { type: 'text', text }] })
  const errOf = (f: () => unknown): string => { try { f(); return '' } catch (e) { return `${(e as Error).name}: ${(e as Error).message}` } }
  const { engine, chat } = await mk()
  // sources by kind: raw pixels / ImageData / canvas / ImageBitmap (width, height), an <img> (natural size)
  const sources: Array<[string, Record<string, unknown>]> = [
    ['raw pixels', { width: 100, height: 70, data: new Uint8Array(100 * 70 * 4) }],
    ['a canvas or ImageBitmap (width, height)', { width: 333, height: 129 }],
    ['an <img> (naturalWidth, naturalHeight; its CSS width ignored)', { naturalWidth: 640, naturalHeight: 480, width: 64, height: 48 }],
  ]
  for (const [label, src] of sources) {
    const before = encodes
    const counted = chat.countTokens([pic(src)])
    engine.script(['ok'])
    const r = await chat.send([pic(src)])
    check(`countTokens with a picture not encoded yet (${label}): the encoder's plan, = the tokens send() then uses, nothing encoded by the count`, counted === r.inputTokenIds.length && encodes === before + 1, `${counted} vs ${r.inputTokenIds.length}`)
    check(`... and once encoded, the same exact count`, chat.countTokens([pic(src)]) === r.inputTokenIds.length)
    chat.reset()
  }
  // a Blob-like source (no size without decoding it): imageTokens, or the error
  const blob = { size: 1234, type: 'image/png', decoded: [200, 200] }
  check('a source whose size cannot be read: throws without imageTokens (as 0.30.4 did for every unencoded picture)', /cannot count a picture that is not encoded yet.*already encoded/.test(errOf(() => chat.countTokens([pic(blob)]))))
  const withFallback = chat.countTokens([pic(blob)], { imageTokens: 2116 })
  const textOnly = tk.encode(tk.applyChatTemplate([pic(blob)], { addGenerationPrompt: true, enableThinking: false }), false).length
  check('... counts imageTokens with it (an estimate: the placeholder counts as those tokens)', withFallback === textOnly - 1 + 2116, `${withFallback}`)
  check('imageTokens must be a positive integer', ['0', '1.5', 'NaN', '-3'].every((v) => /RangeError: .*imageTokens/.test(errOf(() => chat.countTokens([pic(blob)], { imageTokens: Number(v) })))))
  check('imageTokens does not change the count of a picture whose size is known, or of an encoded one', chat.countTokens([pic(sources[0][1])], { imageTokens: 5 }) === chat.countTokens([pic(sources[0][1])]))
  check('an <img> not loaded yet (natural size 0) counts imageTokens', chat.countTokens([pic({ naturalWidth: 0, naturalHeight: 0, width: 10, height: 10 })], { imageTokens: 7 }) === textOnly - 1 + 7)
  // two pictures, one encoded and one not
  const enc = await vision.encode({ width: 64, height: 64 })
  const two: ChatMessage = { role: 'user', content: [{ type: 'image', image: enc }, { type: 'text', text: ' and ' }, { type: 'image', image: { width: 96, height: 32 } }] }
  const c2 = chat.countTokens([two])
  engine.script(['ok'])
  const r2 = await chat.send([two])
  check('an encoded and a planned picture in one message: = the tokens send() uses', c2 === r2.inputTokenIds.length, `${c2} vs ${r2.inputTokenIds.length}`)
  // no encoder, or one without plan: imageTokens or the error, as before
  const bare = await mk(null)
  check('no encoder: an unencoded picture throws without imageTokens, counts it with', /already encoded/.test(errOf(() => bare.chat.countTokens([pic({ width: 64, height: 64 })]))) && bare.chat.countTokens([pic({ width: 64, height: 64 })], { imageTokens: 9 }) === textOnly - 1 + 9)
  const noPlan = await mk({ encode: vision.encode })
  check('an encoder without plan: the same', /already encoded/.test(errOf(() => noPlan.chat.countTokens([pic({ width: 64, height: 64 })]))))
  const undef = await mk({ encode: vision.encode, plan: () => undefined })
  check('a plan that gives nothing (a worker with no encoder loaded yet): imageTokens or the error', undef.chat.countTokens([pic({ width: 64, height: 64 })], { imageTokens: 3 }) === textOnly - 1 + 3 && /already encoded/.test(errOf(() => undef.chat.countTokens([pic({ width: 64, height: 64 })]))))
  const { createRecoverableChat } = await import('../src/chat/index')
  const rc = await createRecoverableChat({ create: async () => { const m = await mk(); return { engine: Object.assign(m.engine, { lost: new Promise(() => {}), dispose() {} }) as never, chat: m.chat } } })
  check('createRecoverableChat passes imageTokens through', rc.countTokens([pic(blob)], { imageTokens: 2116 }) === withFallback && rc.countTokens([pic(sources[1][1])]) === chat.countTokens([pic(sources[1][1])]))
  rc.dispose()
})()

// ── (U) 0.32.0: a turn that does not extend the cache sends the whole prompt with reusePrefix ──
console.log('(U) reusePrefix: edits, prunes, thinking turns and resets send the whole rendered prompt with reusePrefix')
await (async () => {
  const { createRecoverableChat } = await import('../src/chat/index')
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i])
  const { json, config } = miniTokenizer(QWEN35_TEMPLATE)
  const tk = new ChatTokenizer(json, config)
  const engine = mockEngine(tk)
  // the engine reports reusedTokens: the cached length on a reuse turn, a stand-in 7 on a reusePrefix one
  let held = 0
  ;(engine as unknown as { report: (ids: number[], o: GenerateOptions) => number }).report = (_ids, o) => (o.reuseCache ? held : o.reusePrefix ? 7 : 0)
  const chat = await createChat(engine, { tokenizer: { json, config } })
  const sys: ChatMessage = { role: 'system', content: 'Rules. '.repeat(20) }
  const u1: ChatMessage = { role: 'user', content: 'first' }, a1: ChatMessage = { role: 'assistant', content: 'r1' }
  const u2: ChatMessage = { role: 'user', content: 'second' }, a2: ChatMessage = { role: 'assistant', content: 'r2' }
  const u3: ChatMessage = { role: 'user', content: 'third' }
  const cold = (msgs: ChatMessage[], think = false, tools?: ChatTool[]) => tk.encode(tk.applyChatTemplate(msgs, { addGenerationPrompt: true, enableThinking: think, tools }), false)
  const send = async (msgs: ChatMessage[], reply: string, o: Record<string, unknown> = {}) => {
    engine.script([reply])
    const n = engine.calls.length
    const r = await chat.send(msgs, o)
    const c = engine.calls[n]
    held = c.ids.length + r.tokens.length
    return { r, c }
  }
  await chat.prewarm([sys])
  const t1 = await send([sys, u1], 'r1')
  check('a turn that extends the cache: reuseCache, no reusePrefix, reusedTokens from the engine', t1.c.reuse && !t1.c.prefix && t1.r.reusedCache && typeof t1.r.reusedTokens === 'number')
  await send([sys, u1, a1, u2], 'r2')
  const edited = [sys, { role: 'user', content: 'first, edited' } as ChatMessage, a1, u2, a2, u3]
  const t3 = await send(edited, 'r3')
  check('an earlier turn edited: the whole cold-rendered prompt with reusePrefix', !t3.c.reuse && t3.c.prefix === true && same(t3.c.ids, cold(edited)) && !t3.r.reusedCache && t3.r.reusedTokens === 7, JSON.stringify({ reuse: t3.c.reuse, prefix: t3.c.prefix, reused: t3.r.reusedTokens }))
  const pruned = [sys, u2, a2, u3]
  const t4 = await send(pruned, 'r4')
  check('an earlier turn dropped: the same', t4.c.prefix === true && same(t4.c.ids, cold(pruned)))
  const t5 = await send(pruned, 'r5')
  check('the identical prompt sent again (not an append): the same', t5.c.prefix === true && same(t5.c.ids, cold(pruned)))
  const t6 = await send([...pruned, { role: 'assistant', content: 'r5' }, { role: 'user', content: 'think now' }], 'r6', { think: true })
  check('a thinking turn: the whole prompt with reusePrefix (it used to drop the cache and prefill from 0 without it)', t6.c.prefix === true && same(t6.c.ids, cold([...pruned, { role: 'assistant', content: 'r5' }, { role: 'user', content: 'think now' }], true)))
  const tools: ChatTool[] = [{ type: 'function', function: { name: 'f', description: 'f', parameters: { type: 'object', properties: {} } } }]
  const t7 = await send([sys, u1], 'r7', { tools })
  check('the tools changed: the same', t7.c.prefix === true && same(t7.c.ids, cold([sys, u1], false, tools)))
  await chat.prewarm([sys])
  chat.reset()
  const t8 = await send([sys, u1], 'r8')
  check('prewarm(), reset(), then the first turn: the whole prompt with reusePrefix (the engine keeps the prewarmed prefix)', t8.c.prefix === true && same(t8.c.ids, cold([sys, u1])) && !t8.r.reusedCache)
  // an engine that does not report reusedTokens (a hand-made one): the field is absent, the calls are the same
  delete (engine as unknown as { report?: unknown }).report
  const t9 = await send(edited, 'r9')
  check('an engine that does not report reusedTokens: ChatResult has none, the call is the same', !('reusedTokens' in t9.r) && t9.c.prefix === true && same(t9.c.ids, cold(edited)))
  // createRecoverableChat passes reusedTokens through
  ;(engine as unknown as { report: (ids: number[], o: GenerateOptions) => number }).report = (_ids, o) => (o.reusePrefix ? 5 : 0)
  const rc = await createRecoverableChat({ create: async () => ({ engine: Object.assign(engine, { lost: new Promise(() => {}), dispose() {} }) as never, chat }) })
  engine.script(['ok'])
  const rr = await rc.send(edited)
  check('createRecoverableChat passes reusedTokens through', rr.reusedTokens === 5)
  rc.dispose()
})()

console.log(failures === 0 ? '\nALL CHAT CHECKS PASSED' : `\n${failures} CHAT CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
