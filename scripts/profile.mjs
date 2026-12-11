// Headless dev profiler: prints the true GPU ms/token cost of each kernel group for the staged
// models, so perf work (P0 of the 0.15 perf theme) is evidence-driven. Uses the engine's
// timestamp-query path when the device has it (falls back to CPU wall-clock otherwise).
//
//   node scripts/profile.mjs [tag ...]     # default: every staged examples/model-<tag>-gguf
//
// Drives examples/verify.html?model=<tag>&profile=1 (the profile() routine there), which is NOT
// a correctness gate - run scripts/headless-verify.mjs for that.
import { existsSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { REPO as root, launchChrome, serveRepo } from './lib/harness.mjs'

// Which model tags to profile: CLI args, else every staged GGUF model with a fixture set.
let tags = process.argv.slice(2)
if (tags.length === 0) {
  tags = readdirSync(join(root, 'examples'), { withFileTypes: true })
    .map((d) => d.name.match(/^model-(.+-gguf)$/)?.[1])
    .filter((t) => t && existsSync(join(root, 'examples', `model-${t}`, 'manifest.json')) && existsSync(join(root, `test-fixtures/forward-${t}/params.json`)))
  if (tags.length === 0) { console.error('no staged GGUF models found (examples/model-<tag>-gguf)'); process.exit(2) }
}

const server = await serveRepo()
const browser = await launchChrome()
try {
  for (const tag of tags) {
    const url = `${server.base}/examples/verify.html?model=${encodeURIComponent(tag)}&profile=1`
    console.log(`\n===== profile ${tag} =====`)
    const page = await browser.newPage()
    page.on('pageerror', (e) => console.log('[pageerror]', e.message))
    await page.goto(url, { waitUntil: 'load', timeout: 30000 })
    await page.click('#run')
    try {
      await page.waitForFunction(() => /PROFILE OK|^ERROR:|\nERROR:/.test(document.getElementById('out').textContent), undefined, { timeout: 600000, polling: 1000 })
    } catch {
      console.log(`TIMED OUT; partial:\n${await page.evaluate(() => document.getElementById('out').textContent).catch(() => '(unresponsive)')}`)
      await page.close()
      continue
    }
    console.log(await page.evaluate(() => document.getElementById('out').textContent))
    await page.close()
  }
} finally {
  await browser.close()
  server.close()
}
