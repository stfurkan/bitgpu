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
import { readFileSync, existsSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { BONSAI2_SAMPLING, BONSAI_27B_SAMPLING, createChat, ChatTokenizer, ThinkSplitter, ThinkBudget, ToolBodyMachine, ToolBodyMachineXml, ToolCallSplitter, parseToolCall, parseToolCallXml, validateTools, type ChatMessage, type ChatTool } from '../src/chat/index'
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
  calls: Array<{ ids: number[]; reuse: boolean }>
  prefills: number[][]
  resets: number
  script: (replies: string[]) => void
} {
  const calls: Array<{ ids: number[]; reuse: boolean }> = []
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
      calls.push({ ids: [...ids], reuse: o.reuseCache ?? false })
      const reply = queue.shift() ?? []
      const emitted: number[] = []
      for (const t of reply) {
        if (emitted.length >= (o.maxTokens ?? 256)) break
        if (o.signal?.aborted) break
        emitted.push(t)
        o.onToken?.(t)
      }
      return { tokens: emitted, prefillMs: 1, decodeMs: 1, tokensPerSecond: emitted.length, timing: { recordMs: 0, gpuMs: 0, readbackMs: 0 } }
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
  check('schema e2e: unsupported schema throws at send', /unsupported JSON Schema keyword/.test((await cChat.send([{ role: 'user', content: 'x' }], { format: { json: { schema: { type: 'object', $ref: '#/x' } as never } } }).catch((e) => e.message))))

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

console.log(failures === 0 ? '\nALL CHAT CHECKS PASSED' : `\n${failures} CHAT CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
