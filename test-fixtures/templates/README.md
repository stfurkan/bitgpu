# Chat templates used by `npm run test:chat`

The `tokenizer.chat_template` strings of the published Ternary-Bonsai-2 GGUF files
(prism-ml, Apache-2.0), byte for byte:

- `ternary-bonsai-2.jinja`: the 2B, 4B and 9B files (one template for all three)
- `ternary-bonsai-2-27b.jinja`: the 2-27B and 2.5-27B files (adds `reasoning_effort` and
  `preserve_thinking`)

The chat tests render them with an offline tokenizer, so the template handling is checked on
every run without downloading a model.
