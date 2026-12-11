import { defineConfig } from 'tsdown'

// ESM-only library build (2026 default: Node 23+ can require() ESM, so no CJS).
// Entries: the zero-dependency engine (`bitgpu`), the chat layer (`bitgpu/chat`), the
// in-browser GGUF header parser (`bitgpu/gguf`, types-only dependency on the engine), the
// vision encoder (`bitgpu/vision`: its kernels and its file reader are in that entry only) and
// the model-file cache (`bitgpu/cache`: browser storage only, no engine code).
// The chat entry INLINES @huggingface/tokenizers + @huggingface/jinja (pure JS, Apache-2.0)
// the same way the engine inlines its WGSL (scripts/gen-shaders.ts runs before this): the
// published package stays zero-runtime-dependency, and importing plain `bitgpu` never loads
// or bundles any of the chat code.
export default defineConfig({
  entry: { index: 'src/index.ts', chat: 'src/chat/index.ts', gguf: 'src/gguf.ts', vision: 'src/vision/index.ts', cache: 'src/cache/index.ts' },
  format: ['esm'],
  target: 'es2023',
  platform: 'browser',
  dts: true,
  clean: true,
  treeshake: true,
  // No source maps: the output is not minified (it reads like the sources), and in 0.28 the maps
  // were 1.5 MB of the package's 2.5 MB unpacked. None emitted, so no file points at a .map.
  sourcemap: false,
  // alwaysBundle inlines the two libraries; onlyBundle fails the build if anything else from
  // node_modules ever ends up in the output (the zero-runtime-dependency guarantee).
  deps: {
    alwaysBundle: ['@huggingface/tokenizers', '@huggingface/jinja'],
    onlyBundle: ['@huggingface/tokenizers', '@huggingface/jinja'],
  },
})
