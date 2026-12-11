// Which GPU gate does the current change need before a release? Mechanical, so it is not a
// judgement call:
//
//   node scripts/gate-level.mjs [base-ref]      default base: the latest v* tag
//
// It lists every file that differs from the base (committed, staged, unstaged and untracked)
// and prints FAST or FULL. The rule is an allowlist: FAST only when EVERY changed file is of a
// kind that cannot change what the engine computes. Anything else - the engine, the loaders,
// a shader, a manifest, a fixture, the gate itself, the build, or a file this list has never
// heard of - is FULL.
//
//   FAST  FAST=1 npm run verify:headless        (baseline model, core sections, local)
//   FULL  the model-gate workflow on GitHub     (every model, all sections)
//         + npm run test:safari locally         (hosted runners have no Safari WebGPU)
//
// Exit code: 0 for FAST, 10 for FULL, 2 on error - so a script can branch on it.
import { execFileSync } from 'node:child_process'

const git = (...a) => execFileSync('git', a, { encoding: 'utf8' }).trim()

/** Changes that cannot alter engine output. Everything not matched here needs the full gate. */
const SAFE = [
  /\.md$/, // docs
  /^docs\//,
  /^LICENSE$/,
  /^\.gitignore$/,
  /^\.github\//, // workflows are exercised by running them
  /^tools\//, // offline Python oracles; a changed fixture is caught under test-fixtures/
  /^examples\/(chat|benchmark|worker)\.(html|js)$/, // demos, not the gate page
  /^src\/chat\//, // CPU-side chat layer: test:chat + the FAST gate's chat section cover it
  /^scripts\/(verify-(sampler|pld|chat|gguf|unpack)\.ts|verify-(kernels|hybrid|safari|27b-live|t2|vision|vision-live|vision-tower)\.mjs|verify-firefox\.mjs|profile\.mjs|benchmark\.mjs|gate-level\.mjs)$/,
]

let base = process.argv[2]
try {
  base ??= git('describe', '--tags', '--abbrev=0', '--match', 'v*')
  const changed = new Set(
    [git('diff', '--name-only', base), git('ls-files', '--others', '--exclude-standard')]
      .join('\n').split('\n').filter(Boolean),
  )
  const full = [...changed].filter((f) => !SAFE.some((re) => re.test(f))).sort()
  console.log(`base ${base}: ${changed.size} changed file(s)`)
  if (full.length === 0) {
    console.log('gate level: FAST   (FAST=1 npm run verify:headless)')
    process.exit(0)
  }
  console.log('gate level: FULL   (gh workflow run model-gate.yml, then npm run test:safari)')
  console.log('because of:')
  for (const f of full) console.log(`  ${f}`)
  process.exit(10)
} catch (e) {
  console.error(`gate-level: ${e.message}`)
  process.exit(2)
}
