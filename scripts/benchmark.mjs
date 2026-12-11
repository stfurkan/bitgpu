// Headless driver for examples/benchmark.html - bitgpu vs transformers.js (dtype q1) on the same
// Bonsai model / GPU. Prints the prefill + decode tok/s comparison. Needs network (transformers.js
// loads from esm.sh + the ONNX weights from the HF Hub).
//
//   node scripts/benchmark.mjs [bitgpu-staged-dir] [hf-onnx-repo] [decodeN]
//     default: model-1.7b-gguf  onnx-community/Bonsai-1.7B-ONNX  64
import { launchChrome, serveRepo } from './lib/harness.mjs'

const server = await serveRepo()
const [model = 'model-1.7b-gguf', tjs = 'onnx-community/Bonsai-1.7B-ONNX', n = '64'] = process.argv.slice(2)
const url = `${server.base}/examples/benchmark.html?model=${encodeURIComponent(model)}&tjs=${encodeURIComponent(tjs)}&n=${encodeURIComponent(n)}`
const browser = await launchChrome()
try {
  const page = await browser.newPage()
  page.on('pageerror', (e) => console.log('[pageerror]', e.message))
  await page.goto(url, { waitUntil: 'load', timeout: 30000 })
  await page.click('#run')
  try {
    await page.waitForFunction(() => /BENCH OK|BENCH FAIL/.test(document.getElementById('out').textContent), undefined, { timeout: 600000, polling: 1000 })
  } catch {
    console.log(`TIMED OUT; partial:\n${await page.evaluate(() => document.getElementById('out').textContent).catch(() => '(unresponsive)')}`)
    process.exitCode = 1
  }
  console.log(await page.evaluate(() => document.getElementById('out').textContent))
} finally {
  await browser.close()
  server.close()
}
