// What each built entry may contain (`npm run check:bundle`, after `npm run build`). Every entry
// is opt-in: importing one must not load another's code. Table-driven: per file of dist/, the
// marker strings it must not contain, the chunks it may import, and an optional byte budget.
// A marker is a string that only the code it stands for contains (a kernel's `@compute`, the
// cache's directory name, a preset's Hub host).
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { REPO } from './lib/harness.mjs'

const DIST = join(REPO, 'dist')
const ENGINE = ['@compute', 'navigator.gpu', 'requestAdapter', 'createComputePipeline'] // the engine and its kernels
const VISION = ['vit_'] // bitgpu/vision's kernels
const CACHE = ['bitgpu-cache', 'createWritable', 'openModelCache'] // bitgpu/cache
const PRESETS = ['huggingface.co', 'cdn.jsdelivr.net'] // bitgpu/models' URLs
const CHAT = ['applyChatTemplate', 'createRecoverableChat'] // bitgpu/chat (its template code, its device-loss wrapper)
const TOKENIZER = ['ByteLevel'] // the tokenizer library bitgpu/chat inlines
const WORKER = ['postMessage', 'bitgpuWorker'] // bitgpu/worker's protocol

// file: a dist file name or a prefix ending in '-' (the shared chunks carry a hash)
// imports: the chunk prefixes it may import (relative imports only; nothing from node_modules)
// maxBytes: null = no budget yet. index.js: 405,743 bytes with checkWebGPU / checkModelFit (0.30
// work), budget about 1% above that (404,240 since the error classes moved to their own chunk,
// shared with bitgpu/worker); 410,644 bytes with the 0.30.1 input checks, dispose and reset
// ordering and integer decode's check in prompt lookup, budget again about 1% above. worker.js / worker-host.js: the measured sizes plus about 10%.
// The page side of the worker pair holds no engine, kernel, chat, tokenizer, vision or cache
// code; the worker side imports the engine and chat entries (./index.js, ./chat.js) and copies
// none of their code.
const WORKER_BUDGET = 19300 // 17,490 bytes measured
const HOST_BUDGET = 16000 // 14,464 bytes measured
const RULES = [
  { file: 'index.js', forbid: [...VISION, ...CACHE, ...PRESETS, ...CHAT, ...WORKER], imports: ['fetch-', 'errors-'], maxBytes: 415000 },
  { file: 'chat.js', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS], imports: ['fetch-'], maxBytes: null },
  { file: 'gguf.js', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS, ...CHAT], imports: ['fetch-', 'gguf-header-'], maxBytes: null },
  { file: 'vision.js', forbid: [...CACHE, ...PRESETS, ...CHAT], imports: ['fetch-', 'gguf-header-'], maxBytes: null },
  { file: 'cache.js', forbid: [...ENGINE, ...VISION, ...PRESETS, ...CHAT], imports: ['fetch-'], maxBytes: null },
  { file: 'models.js', forbid: [...ENGINE, ...VISION, ...CACHE, ...CHAT, 'fetch('], imports: [], maxBytes: null },
  { file: 'worker.js', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS, ...CHAT, ...TOKENIZER], imports: ['errors-'], maxBytes: WORKER_BUDGET },
  { file: 'worker-host.js', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS, 'applyChatTemplate', ...TOKENIZER], imports: ['index.js', 'chat.js', 'fetch-'], maxBytes: HOST_BUDGET },
  // (its doc comment names navigator.gpu: the engine's other markers stand for the engine here)
  { file: 'errors-', forbid: [...ENGINE.filter((m) => m !== 'navigator.gpu'), ...VISION, ...CACHE, ...PRESETS, ...CHAT, ...WORKER], imports: [], maxBytes: null },
  { file: 'fetch-', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS, ...CHAT], imports: [], maxBytes: null },
  { file: 'gguf-header-', forbid: [...ENGINE, ...VISION, ...CACHE, ...PRESETS, ...CHAT], imports: [], maxBytes: null },
]

if (!existsSync(join(DIST, 'index.js'))) {
  console.log('build first: npm run build')
  process.exit(2)
}
const files = readdirSync(DIST).filter((f) => f.endsWith('.js'))
let failed = 0
const say = (ok, text) => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${text}`)
  if (!ok) failed++
}
for (const f of files) {
  if (!RULES.some((r) => (r.file.endsWith('-') ? f.startsWith(r.file) : f === r.file))) say(false, `${f}: no rule names this file (add one to scripts/check-bundle.mjs)`)
}
for (const rule of RULES) {
  const matched = files.filter((f) => (rule.file.endsWith('-') ? f.startsWith(rule.file) : f === rule.file))
  if (!matched.length) {
    say(false, `${rule.file}: not in dist/`)
    continue
  }
  for (const f of matched) {
    const text = readFileSync(join(DIST, f), 'utf8')
    const bytes = statSync(join(DIST, f)).size
    const found = rule.forbid.filter((m) => text.includes(m))
    say(!found.length, `${f}: contains none of ${rule.forbid.length} foreign markers${found.length ? ` (found: ${found.join(', ')})` : ''}`)
    const specs = [...text.matchAll(/^\s*(?:import|export)\s[^'"]*?from\s*["']([^"']+)["']|^\s*import\s*["']([^"']+)["']|\bimport\(\s*["']([^"']+)["']\s*\)/gm)].map((m) => m[1] ?? m[2] ?? m[3])
    const bad = specs.filter((s) => !(s.startsWith('./') && rule.imports.some((p) => s.slice(2).startsWith(p))))
    say(!bad.length, `${f}: imports only ${rule.imports.length ? rule.imports.map((p) => `${p}*`).join(', ') : 'nothing'}${bad.length ? ` (also: ${bad.join(', ')})` : ''}`)
    if (rule.maxBytes != null) say(bytes <= rule.maxBytes, `${f}: ${bytes} bytes, budget ${rule.maxBytes}`)
    else console.log(`         ${f}: ${bytes} bytes (no budget)`)
  }
}
console.log(failed ? `\nBUNDLE CHECK: ${failed} FAILED` : '\nBUNDLE CHECK: PASS')
process.exit(failed ? 1 : 0)
