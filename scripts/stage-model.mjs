// Stages a model for the full gate (verify:headless): builds examples/model-<tag>/ from the
// committed manifest + aux in models/bonsai-<tag>/ and the public weights on the Hugging Face
// Hub. Used by the on-demand model-gate workflow; works the same on a dev machine.
//
//   node scripts/stage-model.mjs <tag> [<tag> ...]     tags: see MODELS below
//   node scripts/stage-model.mjs --list                print the known tags
//   node scripts/stage-model.mjs --key <tag>           print a cache key for the tag's downloads
//
// Every download is pinned to a Hub commit and checked against a recorded SHA-256, so a
// changed or truncated file fails here instead of producing a confusing gate result. A file
// already present with the right hash is kept (that is what makes the CI cache useful).
// Downloads resume (HTTP Range) and retry. An existing examples/model-<tag> that is a symlink
// (a hand-staged local model) is left alone.
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync, lstatSync, mkdirSync, copyFileSync, readFileSync, realpathSync, renameSync, rmSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const HUB = 'https://huggingface.co'

// The chat-layer checks need the tokenizer next to the manifest. GGUF repos carry none; all
// three Bonsai sizes share this one (standard Hugging Face tokenizer files).
const TOKENIZER = [
  { repo: 'onnx-community/Bonsai-4B-ONNX', rev: '584f02f4ca20c85ff8b5d38d2323cef2d24decd0', path: 'tokenizer.json',
    size: 9117036, sha256: '40ae5d1ee027b985684a3bbeef4ee16b2b5697d1d90658bec5bc5d2a73018bd7' },
  { repo: 'onnx-community/Bonsai-4B-ONNX', rev: '584f02f4ca20c85ff8b5d38d2323cef2d24decd0', path: 'tokenizer_config.json',
    size: 4598, sha256: 'a8342e0e0e791a478f628dd1adf825ab1f9afe4a1075959ad32d77f1318b9841' },
]
// Ternary-Bonsai-2 2B / 4B / 9B share one tokenizer and (given an explicit enable_thinking) one
// chat template, identical to the template in the GGUF headers. The GGUF repos carry no
// tokenizer files; the MLX repos of the same models do.
const TOKENIZER_T2 = [
  { repo: 'prism-ml/Ternary-Bonsai-2-4B-mlx-2bit', rev: 'dff2caaa23fa8706164c44c10f1b58feb405f76a', path: 'tokenizer.json',
    size: 12807982, sha256: '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42' },
  { repo: 'prism-ml/Ternary-Bonsai-2-4B-mlx-2bit', rev: 'dff2caaa23fa8706164c44c10f1b58feb405f76a', path: 'tokenizer_config.json',
    size: 16710, sha256: '316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8' },
]

/** tag -> the weights file the committed manifest's data_file points at. */
export const MODELS = {
  // the baseline tag: the driver also runs it with ?nosg=1 (no-subgroups fallback)
  '1.7b-gguf': { repo: 'prism-ml/Bonsai-1.7B-gguf', rev: '210a9e99f79cb184909d49595906526eb2b3dd9a', path: 'Bonsai-1.7B-Q1_0.gguf',
    size: 248302272, sha256: '3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3' },
  '4b-gguf': { repo: 'prism-ml/Bonsai-4B-gguf', rev: '78f2c2bacd0904ffaba24b4873ed975e5818354a', path: 'Bonsai-4B-Q1_0.gguf',
    size: 572270624, sha256: '4524b3f997f0f06444e568d1f26e2efd69effa3218c7ad3047432fb171e42168' },
  '8b-gguf': { repo: 'prism-ml/Bonsai-8B-gguf', rev: '48516770dd04643643e9f9019a2a349cf26c5dbd', path: 'Bonsai-8B-Q1_0.gguf',
    size: 1158654496, sha256: '284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54' },
  // Ternary-Bonsai-2 (qwen35 hybrid, Hadamard basis). `gate: 'ternary'`: gated by
  // scripts/verify-t2.mjs (numpy + llama.cpp references), not the dense verify page. `dir`:
  // its folder under models/.
  't2-2b-gguf': { repo: 'prism-ml/Ternary-Bonsai-2-2B-gguf', rev: 'a6032a5089ac27e96be3a80c7b42d1ad0bd89887', path: 'Ternary-Bonsai-2-2B-PQ2_0.gguf',
    size: 517312992, sha256: 'd5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928', dir: 'ternary-bonsai-2-2b-gguf', gate: 'ternary', tokenizer: TOKENIZER_T2,
    // the PTQ1_0 packing of the same weights (what the demo page loads): the gate checks it
    // against its own committed manifest and requires logits bit-identical to PQ2_0
    extra: [{ repo: 'prism-ml/Ternary-Bonsai-2-2B-gguf', rev: 'a6032a5089ac27e96be3a80c7b42d1ad0bd89887', path: 'Ternary-Bonsai-2-2B-PTQ1_0.gguf',
      size: 429183456, sha256: '36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa' },
      // the vision file (the tower and projector the manifest's `vision.mmproj` names): the
      // gate's picture checks run when it is there
      { repo: 'prism-ml/Ternary-Bonsai-2-2B-gguf', rev: 'a6032a5089ac27e96be3a80c7b42d1ad0bd89887', path: 'Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf',
        size: 364664352, sha256: 'ac9934e8d7966d0d62442c202ec8fdad99a045dea79366c1a4a246a46f5c0533' }] },
  // 4B: tied head like the 2B, plus the value-head regroup (value heads != key heads)
  't2-4b-gguf': { repo: 'prism-ml/Ternary-Bonsai-2-4B-gguf', rev: '50ebba61be85e5be07e8083db468ace0fc1bac43', path: 'Ternary-Bonsai-2-4B-PQ2_0.gguf',
    size: 1146465120, sha256: 'd406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409', dir: 'ternary-bonsai-2-4b-gguf', gate: 'ternary', tokenizer: TOKENIZER_T2 },
  // 9B: untied head (Hadamard version 1) and the 4096-element rotation block
  't2-9b-gguf': { repo: 'prism-ml/Ternary-Bonsai-2-9B-gguf', rev: '82265ccc78ddaac4700286a35e9badcc32376dd9', path: 'Ternary-Bonsai-2-9B-PQ2_0.gguf',
    size: 2416851840, sha256: '7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9', dir: 'ternary-bonsai-2-9b-gguf', gate: 'ternary', tokenizer: TOKENIZER_T2 },
}

const sha256 = async (file) => {
  const h = createHash('sha256')
  await pipeline(createReadStream(file), h)
  return h.digest('hex')
}

const ATTEMPTS = 6

/** Download `f` to `dest` (resuming a partial `.part`), then verify size + SHA-256. */
async function fetchFile(f, dest) {
  if (existsSync(dest) && statSync(dest).size === f.size && (await sha256(dest)) === f.sha256) {
    console.log(`  kept  ${dest.slice(root.length + 1)} (hash ok)`)
    return
  }
  const url = `${HUB}/${f.repo}/resolve/${f.rev}/${f.path}`
  const part = `${dest}.part`
  let lastErr
  for (let attempt = 1; attempt <= ATTEMPTS; attempt++) {
    try {
      let have = existsSync(part) ? statSync(part).size : 0
      if (have > f.size) { rmSync(part); have = 0 }
      if (have < f.size) {
        const res = await fetch(url, { headers: have ? { range: `bytes=${have}-` } : {}, redirect: 'follow' })
        if (have && res.status === 200) { rmSync(part); have = 0 } // server ignored the Range: start over
        else if (!res.ok) throw new Error(`HTTP ${res.status}`)
        await pipeline(Readable.fromWeb(res.body), createWriteStream(part, { flags: have ? 'a' : 'w' }))
      }
      const size = statSync(part).size
      if (size !== f.size) throw new Error(`got ${size} of ${f.size} bytes`)
      const got = await sha256(part)
      if (got !== f.sha256) {
        rmSync(part)
        throw new Error(`SHA-256 mismatch (got ${got})`)
      }
      renameSync(part, dest)
      console.log(`  fetched ${dest.slice(root.length + 1)} (${(f.size / 1048576).toFixed(0)} MiB, hash ok)`)
      return
    } catch (e) {
      lastErr = e
      console.log(`  attempt ${attempt}/${ATTEMPTS} for ${f.path} failed: ${e.message}`)
      if (attempt < ATTEMPTS) await new Promise((r) => setTimeout(r, 2000 * 2 ** (attempt - 1)))
    }
  }
  throw new Error(`could not download ${url}: ${lastErr?.message}`)
}

async function stage(tag) {
  const m = MODELS[tag]
  if (!m) throw new Error(`unknown model tag "${tag}" (known: ${Object.keys(MODELS).join(', ')})`)
  const src = join(root, 'models', m.dir ?? `bonsai-${tag}`)
  const dir = join(root, 'examples', `model-${tag}`)
  console.log(`staging ${tag} -> examples/model-${tag}`)
  if (existsSync(dir) && lstatSync(dir).isSymbolicLink()) {
    console.log('  is a symlink (hand-staged): left alone')
    return
  }
  mkdirSync(dir, { recursive: true })
  // The small files always come from this commit, never from a cache.
  const manifest = JSON.parse(readFileSync(join(src, 'manifest.json'), 'utf8'))
  copyFileSync(join(src, 'manifest.json'), join(dir, 'manifest.json'))
  copyFileSync(join(src, manifest.aux_file), join(dir, manifest.aux_file))
  await fetchFile(m, join(dir, manifest.data_file))
  for (const t of m.tokenizer ?? TOKENIZER) await fetchFile(t, join(dir, t.path))
  for (const x of m.extra ?? []) await fetchFile(x, join(dir, x.path))
}

// CLI only when run directly, so importing MODELS has no side effects.
if (process.argv[1] && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  const args = process.argv.slice(2)
  if (args[0] === '--list') {
    console.log(Object.keys(MODELS).join('\n'))
  } else if (args[0] === '--key') {
    const m = MODELS[args[1]]
    if (!m) { console.error(`unknown model tag "${args[1]}"`); process.exit(2) }
    // changes exactly when one of the tag's downloaded files does
    console.log(createHash('sha256').update([m, ...(m.tokenizer ?? TOKENIZER), ...(m.extra ?? [])].map((f) => f.sha256).join(' ')).digest('hex').slice(0, 16))
  } else if (args.length === 0) {
    console.error('usage: node scripts/stage-model.mjs <tag> [<tag> ...] | --list')
    process.exit(2)
  } else {
    for (const tag of args) await stage(tag)
  }
}
