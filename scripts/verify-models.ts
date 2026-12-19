// Headless checks for bitgpu/models (no browser, no GPU, no network):
//
//  1. The table: the nine ids, twelve packings, every documented key and nothing else, the
//     value kinds, frozen objects.
//  2. preset(): default packings, the other packing, the errors for an unknown id and a packing a
//     model is not published in.
//  3. The helpers return exactly the documented keys, which fit the options of createEngine,
//     createChat and createVision (checked by the type checker below).
//  4. URLs: manifest and aux on jsDelivr at v<package.json version>, under the committed
//     models/<dir>/ with that manifest's file names; weights, tokenizer and vision file on the Hub
//     at a 40-hex commit (never a branch); https only.
//  5. The numbers and sampling sets against the committed manifests (memoryPlan, the engine's
//     own sizing arithmetic) and bitgpu/chat's sampling exports.
//  6. `gen-presets.ts --check`: the committed file is exactly what the inputs give.
//  7. No tracked file names a machine-local path (a scratch folder, a home directory).
//
// Run: npx tsx scripts/verify-models.ts
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { MODELS, chatOptions, engineOptions, preset, visionOptions, type ModelPreset, type PresetId } from '../src/models/index'
import { PRESETS, PRESETS_VERSION } from '../src/models/presets.generated'
import { memoryPlan } from '../src/loader'
import { checkModelFit } from '../src/adapter'
import { BONSAI2_SAMPLING, BONSAI_27B_SAMPLING, type ChatOptions } from '../src/chat/index'
import type { EngineOptions, Manifest } from '../src/types'
import type { VisionOptions } from '../src/vision/index'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
let failures = 0
const check = (name: string, ok: boolean, detail = ''): void => {
  console.log(`  ${ok ? '[PASS]' : '[FAIL]'} ${name}${detail ? '  ' + detail : ''}`)
  if (!ok) failures++
}
const throwsWith = (fn: () => unknown, re: RegExp): string | null => {
  try {
    fn()
    return 'no error'
  } catch (e) {
    return re.test((e as Error).message) ? null : (e as Error).message
  }
}
const version = (JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')) as { version: string }).version
const IDS: PresetId[] = ['bonsai-1.7b', 'bonsai-4b', 'bonsai-8b', 'bonsai-27b', 'ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b', 'ternary-bonsai-2-27b', 'ternary-bonsai-2.5-27b']
const KEYS = ['id', 'name', 'family', 'weights', 'packing', 'vision', 'downloadBytes', 'visionBytes', 'gpuBytes', 'kvBytesPerToken', 'largestBufferBytes', 'buffers', 'maxPositions', 'memoryGuide', 'sampling', 'urls']
const URL_KEYS = ['manifest', 'aux', 'data', 'tokenizerJson', 'tokenizerConfig', 'mmproj']
const all: ModelPreset[] = Object.values(PRESETS).flat()

// ── 1. the table ──
console.log('the table...')
check('MODELS has the nine ids, in order', Object.keys(MODELS).join() === IDS.join(), Object.keys(MODELS).join())
check('twelve packings in all', all.length === 12, String(all.length))
check('the 2B, 4B and 9B ternary models have PTQ1_0 (default) and PQ2_0; the others one packing', IDS.every((id) => {
  const ps = PRESETS[id].map((p) => p.packing).join()
  return /^ternary-bonsai-2-(2b|4b|9b)$/.test(id) ? ps === 'PTQ1_0,PQ2_0' : id.startsWith('ternary') ? ps === 'PTQ1_0' : ps === 'Q1_0'
}))
for (const p of all) {
  const keys = Object.keys(p)
  const want = KEYS.filter((k) => k !== 'visionBytes' || p.vision)
  check(`${p.id} ${p.packing}: exactly the documented keys`, keys.length === want.length && want.every((k) => keys.includes(k)), keys.join())
  const uk = Object.keys(p.urls)
  const wantU = URL_KEYS.filter((k) => k !== 'mmproj' || p.vision)
  check(`${p.id} ${p.packing}: urls has exactly ${wantU.join(', ')}`, uk.length === wantU.length && wantU.every((k) => uk.includes(k)))
  const int = (n: unknown): boolean => Number.isSafeInteger(n) && (n as number) > 0
  check(`${p.id} ${p.packing}: kinds`, typeof p.name === 'string' && p.name.length > 0 && ['dense', 'hybrid'].includes(p.family) && ['1-bit', 'ternary'].includes(p.weights) && ['Q1_0', 'PTQ1_0', 'PQ2_0'].includes(p.packing) && typeof p.vision === 'boolean' && int(p.downloadBytes) && (!p.vision || int(p.visionBytes)) && int(p.gpuBytes) && int(p.kvBytesPerToken) && int(p.largestBufferBytes) && /^\d+ GB\+$/.test(p.memoryGuide) && typeof p.sampling.default === 'object')
  check(`${p.id} ${p.packing}: weights and packing agree`, (p.weights === '1-bit') === (p.packing === 'Q1_0'))
  check(`${p.id} ${p.packing}: frozen`, Object.isFrozen(p) && Object.isFrozen(p.urls) && Object.isFrozen(p.sampling) && Object.isFrozen(p.sampling.default) && Object.isFrozen(p.buffers))
  check(`${p.id} ${p.packing}: maxPositions is a positive integer`, int(p.maxPositions))
  check(`${p.id} ${p.packing}: buffers has fixedBytes, kvValuesPerToken, kvLayers (positive integers)`, Object.keys(p.buffers).join() === 'fixedBytes,kvValuesPerToken,kvLayers' && Object.values(p.buffers).every(int))
}
check('MODELS is frozen', Object.isFrozen(MODELS))

// ── 2. preset() ──
console.log('preset()...')
check('preset(id) is the default packing', IDS.every((id) => preset(id) === MODELS[id] && preset(id) === PRESETS[id][0]))
check("preset(id, { packing: 'PQ2_0' }) selects the PQ2_0 packing of the 2B, 4B, 9B", (['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'] as const).every((id) => preset(id, { packing: 'PQ2_0' }).packing === 'PQ2_0' && preset(id, { packing: 'PTQ1_0' }) === MODELS[id]))
for (const [id, packing] of [['bonsai-1.7b', 'PQ2_0'], ['bonsai-27b', 'PTQ1_0'], ['ternary-bonsai-2-27b', 'PQ2_0'], ['ternary-bonsai-2.5-27b', 'PQ2_0']] as const) {
  const e = throwsWith(() => preset(id, { packing }), new RegExp(`${id.replace(/\./g, '\\.')} is not published as ${packing} \\(it is: `))
  check(`preset('${id}', { packing: '${packing}' }) throws`, e === null, e ?? '')
}
{
  const e = throwsWith(() => preset('bonsai-2b' as PresetId), /no preset 'bonsai-2b' \(there are: bonsai-1\.7b/)
  check('an unknown id throws and names the ids', e === null, e ?? '')
  const e2 = throwsWith(() => preset('toString' as PresetId), /no preset 'toString'/)
  check('an inherited property name is not an id', e2 === null, e2 ?? '')
}

// ── 3. helpers ──
console.log('helpers...')
for (const p of all) {
  const e = engineOptions(p), c = chatOptions(p)
  check(`${p.id} ${p.packing}: engineOptions keys and values`, Object.keys(e).join() === 'manifestUrl,auxUrl,dataUrl' && e.manifestUrl === p.urls.manifest && e.auxUrl === p.urls.aux && e.dataUrl === p.urls.data)
  check(`${p.id} ${p.packing}: chatOptions keys and values`, Object.keys(c).join() === 'tokenizerJsonUrl,tokenizerConfigUrl' && c.tokenizerJsonUrl === p.urls.tokenizerJson && c.tokenizerConfigUrl === p.urls.tokenizerConfig)
  if (p.vision) {
    const v = visionOptions(p)
    check(`${p.id} ${p.packing}: visionOptions keys and value`, Object.keys(v).join() === 'mmprojUrl' && v.mmprojUrl === p.urls.mmproj)
  } else {
    const err = throwsWith(() => visionOptions(p), /has no vision file/)
    check(`${p.id} ${p.packing}: visionOptions throws (no vision file)`, err === null, err ?? '')
  }
}
// the helpers' results spread into the real option types (a type error here fails `npm run typecheck`)
{
  const p = MODELS['ternary-bonsai-2-2b']
  const eo: EngineOptions = { ...engineOptions(p), kvCache: 'q8' }
  const co: ChatOptions = { ...chatOptions(p) }
  const vo: VisionOptions = { ...visionOptions(p) }
  check('helper results are EngineOptions / ChatOptions / VisionOptions', !!eo.manifestUrl && !!co.tokenizerJsonUrl && !!vo.mmprojUrl)
}

// ── 4. URLs ──
console.log('URLs...')
check('PRESETS_VERSION is package.json version', PRESETS_VERSION === version, `${PRESETS_VERSION} / ${version}`)
const HF = /^https:\/\/huggingface\.co\/[\w.-]+\/[\w.-]+\/resolve\/[0-9a-f]{40}\/[\w.-]+$/
for (const p of all) {
  const m = new RegExp(`^https://cdn\\.jsdelivr\\.net/gh/stfurkan/bitgpu@v${version.replace(/\./g, '\\.')}/models/([\\w.-]+)/([\\w.-]+)$`).exec(p.urls.manifest)
  const dir = m?.[1] ?? ''
  const man = existsSync(join(root, 'models', dir, 'manifest.json')) ? (JSON.parse(readFileSync(join(root, 'models', dir, 'manifest.json'), 'utf8')) as Manifest) : null
  check(`${p.id} ${p.packing}: manifest URL pinned to v${version}, models/${dir}/manifest.json exists`, !!m && m[2] === 'manifest.json' && !!man)
  if (!man) continue
  check(`${p.id} ${p.packing}: aux URL is that manifest's aux file`, p.urls.aux === `https://cdn.jsdelivr.net/gh/stfurkan/bitgpu@v${version}/models/${dir}/${man.aux_file}`)
  check(`${p.id} ${p.packing}: weights, tokenizer${p.vision ? ', vision file' : ''} pinned to a commit`, [p.urls.data, p.urls.tokenizerJson, p.urls.tokenizerConfig, ...(p.urls.mmproj ? [p.urls.mmproj] : [])].every((u) => HF.test(u)))
  check(`${p.id} ${p.packing}: no URL names a branch`, Object.values(p.urls).every((u) => !/\/(main|master)\//.test(u) && u.startsWith('https://')))
  check(`${p.id} ${p.packing}: data and vision file names are the manifest's`, p.urls.data.endsWith(`/${man.data_file}`) && (p.urls.mmproj ?? '').endsWith(man.vision?.mmproj ?? '') && p.vision === !!man.vision)
  check(`${p.id} ${p.packing}: tokenizer files`, p.urls.tokenizerJson.endsWith('/tokenizer.json') && p.urls.tokenizerConfig.endsWith('/tokenizer_config.json'))

  // ── 5. numbers and sampling ──
  const aux = readFileSync(join(root, 'models', dir, man.aux_file))
  const mem = memoryPlan(structuredClone(man), aux.buffer.slice(aux.byteOffset, aux.byteOffset + aux.byteLength) as ArrayBuffer)
  check(`${p.id} ${p.packing}: gpuBytes / kvBytesPerToken / largestBufferBytes = memoryPlan`, p.gpuBytes === mem.weightBytes && p.kvBytesPerToken === mem.kvBytesPerToken && p.largestBufferBytes === mem.largestBufferBytes, `${p.gpuBytes} / ${p.kvBytesPerToken} / ${p.largestBufferBytes}`)
  check(`${p.id} ${p.packing}: family is the manifest's`, (p.family === 'hybrid') === !!man.arch.hybrid)
  check(`${p.id} ${p.packing}: buffers = memoryPlan's, maxPositions = the manifest's max_positions`, JSON.stringify(p.buffers) === JSON.stringify(mem.buffers) && p.maxPositions === mem.maxPositions && p.maxPositions === (man.arch.max_positions ?? 40960), `${JSON.stringify(p.buffers)} ${p.maxPositions}`)
  // checkModelFit's sizing (0.31.0) against the engine's own arithmetic at other windows and cache
  // precisions: the largest binding and the KV bytes of a full window
  {
    const bad: string[] = []
    let n = 0
    for (const maxSeqLen of [1, 5, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 4097.9]) {
      for (const [kvCache, kvb, q8] of [['f32', 4, false], ['f16', 2, false], ['q8', 1, true]] as const) {
        for (const f16 of [true, false]) {
          n++
          const fit = checkModelFit({ available: true, isFallback: false, f16, subgroups: true, webkit: false, maxBufferSize: 64 * 2 ** 30, maxStorageBufferBindingSize: 64 * 2 ** 30 }, p, { maxSeqLen, kvCache })
          // what createEngine stores: f16 only on a dense model with shader-f16, else f32
          const eff = kvCache === 'f16' && (p.family === 'hybrid' || !f16) ? 4 : kvb
          const seq = Math.floor(maxSeqLen)
          const m = memoryPlan(structuredClone(man), aux.buffer.slice(aux.byteOffset, aux.byteOffset + aux.byteLength) as ArrayBuffer, { maxSeqLen: seq, kvBytesPerValue: eff, q8 })
          const ok = fit.sized?.largestBufferBytes === m.largestBufferBytes && fit.sized.kvBytes === m.kvBytesPerToken * seq && fit.sized.maxSeqLen === seq && fit.sized.kvCache === (eff === 4 ? 'f32' : kvCache) && (fit.fits === 'no') === (seq > p.maxPositions)
          if (!ok) bad.push(`${maxSeqLen}/${kvCache}/f16 ${f16}: ${JSON.stringify(fit.sized)} vs ${m.largestBufferBytes} / ${m.kvBytesPerToken * seq}`)
        }
      }
    }
    check(`${p.id} ${p.packing}: checkModelFit(s, preset, { maxSeqLen, kvCache }) sizes as the engine does (${n} windows x precisions x shader-f16)`, bad.length === 0, bad.slice(0, 2).join(' | '))
  }
  check(`${p.id} ${p.packing}: sampling.default is the manifest's sampling`, JSON.stringify(p.sampling.default) === JSON.stringify(man.sampling ?? {}))
}
const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b)
check('the 2B, 4B, 9B carry BONSAI2_SAMPLING', (['ternary-bonsai-2-2b', 'ternary-bonsai-2-4b', 'ternary-bonsai-2-9b'] as const).every((id) => PRESETS[id].every((p) => same(p.sampling.thinking, BONSAI2_SAMPLING.thinking) && same(p.sampling.nonThinking, BONSAI2_SAMPLING.nonThinking))))
check('Bonsai 27B carries BONSAI_27B_SAMPLING', same(MODELS['bonsai-27b'].sampling.thinking, BONSAI_27B_SAMPLING.thinking) && same(MODELS['bonsai-27b'].sampling.nonThinking, BONSAI_27B_SAMPLING.nonThinking))
check('the dense 1.7B / 4B / 8B have only the default set', (['bonsai-1.7b', 'bonsai-4b', 'bonsai-8b'] as const).every((id) => Object.keys(MODELS[id].sampling).join() === 'default'))
check('the ternary 27B models carry their card sets (min_p differs)', MODELS['ternary-bonsai-2-27b'].sampling.thinking?.minP === 0.05 && MODELS['ternary-bonsai-2.5-27b'].sampling.thinking?.minP === undefined && MODELS['ternary-bonsai-2-27b'].sampling.nonThinking?.presencePenalty === 1.5)
check('the 27B entries keep their memory guides', MODELS['ternary-bonsai-2-27b'].memoryGuide === '24 GB+' && MODELS['ternary-bonsai-2.5-27b'].memoryGuide === '24 GB+' && MODELS['bonsai-27b'].memoryGuide === '16 GB+')

// ── 6. the generator's offline check ──
console.log('gen-presets --check...')
{
  const r = spawnSync(process.execPath, ['--import', 'tsx', join(root, 'scripts', 'gen-presets.ts'), '--check'], { encoding: 'utf8', cwd: root })
  check('src/models/presets.generated.ts is what the inputs give', r.status === 0, (r.stdout + r.stderr).trim().split('\n').pop() ?? '')
}

// ── 7. no machine-local path in a tracked file (a scratch folder, a home directory) ──
console.log('tracked files...')
{
  const pat = ['/private/' + 'tmp', '/' + 'Users/', '/' + 'home/']
  const r = spawnSync('git', ['grep', '-n', '-I', '-F', ...pat.flatMap((x) => ['-e', x])], { encoding: 'utf8', cwd: root })
  const hits = r.status === 0 ? r.stdout.trim().split('\n') : []
  check('no tracked file names a machine-local path (git grep)', r.status === 1 && hits.length === 0, hits.slice(0, 3).join(' | ') || (r.status !== 1 ? `git grep status ${r.status}` : ''))
}

console.log(failures ? `\nMODELS: ${failures} FAILED` : '\nMODELS: PASS')
process.exit(failures ? 1 : 0)
