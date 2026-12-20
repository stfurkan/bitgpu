// Public types for bitgpu.

/** A byte range inside the data or aux file. */
export interface ManifestRef {
  src?: string
  dtype: string
  shape?: number[]
  off: number
  len: number
}
/** One tensor entry in a manifest. */
export interface ManifestTensor {
  kind?: string
  N?: number
  K?: number
  rows?: number
  cols?: number
  block?: number
  bits?: number
  lut?: string
  /** How the weight ref's bytes are packed in the GGUF; the loader splits each block in-flight
   *  into the code and scale buffers the kernels consume.
   *  - `'q1_0'` (1-bit): [f16 scale][16 sign bytes] per 128 weights.
   *  - `'q2_0'` (ternary, ggml type 42): [f16 scale][16 code bytes] per 64 weights.
   *  - `'pq2_0'` (ternary, type 142): [f16 scale][32 code bytes] per 128 weights.
   *  - `'ptq1_0'` (ternary, type 143): [24 + 2 trit bytes][f16 scale] per 128 weights, expanded
   *    to 2-bit codes at load.
   *  Ternary codes are 2 bits per weight, lowest bits first; a weight is `(code - 1) * scale`. */
  container?: string
  /** Hadamard basis of a ternary tensor (see {@link HadamardArch}): `'input'` = the stored weight
   *  expects its input activation rotated (`y = W * H(D .* x)`); `'inverse'` = the embedding
   *  table, whose looked-up row is rotated back (`h = D .* H(row)`). */
  hadamard?: 'input' | 'inverse'
  weight?: ManifestRef
  /** Not read from manifests. Up to 0.30.0 the loader wrote the raw packed region of a container
   *  tensor here (and replaced `weight`); it now leaves the manifest unchanged. */
  region?: ManifestRef
  /** Not read from manifests (up to 0.30.0 the loader wrote the size of the tensor's scale
   *  buffer here). */
  scales?: ManifestRef
}
/** The architecture contract of a manifest. */
export interface ManifestArch {
  model_type?: string
  layers: number
  hidden: number
  intermediate: number
  heads: number
  kv_heads: number
  head_dim: number
  rms_eps: number
  vocab: number
  eos: number
  act: string
  tie_word_embeddings?: boolean
  /** RoPE parameters; the engine synthesizes its cos/sin tables from these at load */
  rope?: { rope_theta: number; rope_type?: string; factor?: number; original_max_position_embeddings?: number }
  /** position cap for synthesized rope (GGUF context_length) */
  max_positions?: number
  /** Hybrid backbone (qwen3_5 / GGUF `qwen35`): a per-layer mix of gated-DeltaNet linear
   *  attention and gated full attention. Absent for the dense qwen3 models. When present, the
   *  full-attention layers use partial RoPE ({@link HybridArch.rotary_dim}) and an output gate. */
  hybrid?: HybridArch
  /** Hadamard-rotated weights (the Ternary-Bonsai-2 family, GGUF `prism.hadamard.*`). Absent
   *  when the weights are stored in the plain basis. */
  hadamard?: HadamardArch
}
/** Blockwise Hadamard rotation folded into the stored weights: `W_f = W * D * H`, so the runtime
 *  feeds every such matrix `H(D .* x)` - the input multiplied by a +/-1 sign vector, then a
 *  normalized Sylvester (natural-order) Walsh-Hadamard transform over consecutive
 *  `block_size`-element chunks. Tensors opt in with {@link ManifestTensor.hadamard}. */
export interface HadamardArch {
  /** GGUF `prism.hadamard.version`: 2 = the LM head is the (rotated) embedding table, 1 = untied. */
  version: 1 | 2
  /** Transform block length (a power of two that divides every rotated input width). */
  block_size: number
  /** One sign vector per rotated input width (int8 +1/-1, `width` bytes, in the aux file);
   *  every matrix with that input width shares it. Keyed by the width in decimal. */
  signs: Record<string, ManifestRef>
  /** The gated-DeltaNet value heads reach `ssm_out` in tiled order while its folded columns
   *  are in grouped order: permute that input (tiled -> grouped) before rotating it. */
  gdn_v_grouped?: boolean
}
/** The extra architecture contract for the hybrid qwen3_5 backbone. `heads`/`kv_heads`/`head_dim`
 *  on {@link ManifestArch} describe the FULL-attention layers; the linear layers are described here. */
export interface HybridArch {
  /** Per-layer token mixer, length = {@link ManifestArch.layers}: `'linear'` = gated DeltaNet,
   *  `'full'` = gated attention. Derived from the 3:1 `full_attention_interval` pattern. */
  layer_types: ('linear' | 'full')[]
  /** Number of key/query heads in the gated-DeltaNet layers (GGUF `ssm.group_count`). */
  linear_key_heads: number
  /** Number of value heads (>= key heads; query/key are repeat-interleaved to match). GGUF `ssm.time_step_rank`. */
  linear_value_heads: number
  /** Head dim of the linear-attention keys and values (they share it). GGUF `ssm.state_size`. */
  linear_head_dim: number
  /** Depthwise causal conv1d kernel width applied to the q/k/v stream (GGUF `ssm.conv_kernel`). */
  conv_kernel: number
  /** Rotary dims actually rotated in the full-attention layers (partial RoPE, GGUF `rope.dimension_count`);
   *  the remaining `head_dim - rotary_dim` dims pass through unrotated. */
  rotary_dim: number
  /** Multi-axis RoPE sections (GGUF `rope.dimension_sections`, [time, row, column]): rotary pair k
   *  takes the time index when `k % 3 == 0`, the row when `k % 3 == 1`, the column when
   *  `k % 3 == 2`, each while `k < 3 * section`. Text tokens carry the same value on all three,
   *  which is plain RoPE; image rows ({@link PromptEmbeds}) differ. Absent = the even split. */
  mrope_sections?: number[]
}
/** The small model-description file bitgpu loads (see docs/FORMAT.md). Usually fetched as
 *  `manifest.json`; `bitgpu/gguf` builds one in memory straight from a GGUF header. */
/** Sampling settings recommended by the model's publisher (GGUF `general.sampling.*`), in
 *  {@link GenerateOptions} terms. Informational: the engine never applies them on its own. */
export interface ManifestSampling {
  temperature?: number
  topK?: number
  topP?: number
  minP?: number
  repetitionPenalty?: number
}

export interface Manifest {
  version?: number
  data_file: string
  aux_file: string
  /** Publisher-recommended sampling, when the GGUF header carries it. */
  sampling?: ManifestSampling
  arch: ManifestArch
  /** The model's optional vision file (a GGUF `mmproj`), named relative to the weights file.
   *  Nothing reads it unless `bitgpu/vision`'s `createVision` is called. */
  vision?: { mmproj: string }
  luts: Record<string, ManifestRef>
  tensors: Record<string, ManifestTensor>
}

/** Progress event emitted while a model loads. The phases overlap: the weights download and the pipeline compilation run
 *  at the same time, so `'pipelines'` is reported when compilation starts, `'weights'` events
 *  (with byte counts) follow while the file streams, and `'pipelines'` is reported once more if
 *  the weights finish first. Treat the latest event as the current status.
 *
 *  Order: `'manifest'`, `'weights'` (no byte counts: the weights request has gone out), `'aux'`
 *  events while the small aux file downloads (only when it is fetched with a known length; not
 *  with an in-memory `aux` or a `fetchArrayBuffer` override), `'pipelines'`, then `'weights'`
 *  events with byte counts. Up to 0.28 the aux file's byte counts were reported under
 *  `'weights'`. */
export interface LoadProgress {
  phase: 'manifest' | 'weights' | 'aux' | 'pipelines'
  /** Bytes fetched so far (`'weights'`: of the weights file; `'aux'`: of the aux file). */
  loaded?: number
  /** Total bytes to fetch (`'weights'`: of the weights file; `'aux'`: of the aux file). */
  total?: number
}

/** Options for {@link createEngine}. Pass a string to use defaults with just a model URL.
 *  Provide either `modelUrl` (a directory holding manifest.json + the data/aux files) or the explicit
 *  `manifestUrl`/`dataUrl`/`auxUrl` (which lets the large data file come from one host, e.g. the HF Hub,
 *  and the small manifest/aux from another). The explicit URLs win over the `modelUrl`-relative ones. */
export interface EngineOptions {
  /** Base URL of the model directory containing `manifest.json` and its data/aux files. */
  modelUrl?: string
  /** Explicit URL for manifest.json (overrides `${modelUrl}/manifest.json`). */
  manifestUrl?: string
  /** Explicit URL for the weights data file (overrides `${modelUrl}/<data_file>`). */
  dataUrl?: string
  /** Explicit URL for the aux file (overrides `${modelUrl}/<aux_file>`). */
  auxUrl?: string
  /** An in-memory manifest (skips the manifest fetch). `bitgpu/gguf`'s `fromGguf` returns one
   *  parsed straight from a GGUF header. Requires `dataUrl` (or `modelUrl`) for the weights. */
  manifest?: Manifest
  /** In-memory aux bytes (skips the aux fetch). `fromGguf` computes them (the LUTs are derived,
   *  not stored, for GGUF models). */
  aux?: ArrayBuffer | Uint8Array
  /** Fetch JSON (manifest). Override to add caching. Default: `fetch(url).json()`. */
  fetchJson?: (url: string) => Promise<unknown>
  /** Fetch binary (data/aux). Override to add caching (e.g. OPFS) for the ~290MB data file. Default: `fetch(url).arrayBuffer()`. */
  fetchArrayBuffer?: (url: string) => Promise<ArrayBuffer>
  /** Stream the big weights DATA file: chunks flow straight into GPU buffers, so the whole
   *  ~290MB file never sits in memory at once (critical on phones, where the buffered peak gets
   *  the tab killed). Used for the data file only (manifest/aux stay on fetchJson/fetchArrayBuffer);
   *  when set it takes precedence over fetchArrayBuffer for that file. Point it at a cache stream,
   *  e.g. an OPFS file's `stream()`. Default: the data file streams from `fetch(url).body`
   *  (or through `fetchArrayBuffer` when that override is provided, for back compatibility). */
  fetchStream?: (url: string) => Promise<ReadableStream<Uint8Array>>
  /** GPU power preference. Default `'high-performance'` (picks the discrete GPU on multi-GPU machines).
   *  (Spelled out rather than `GPUPowerPreference` so the published d.ts resolves without @webgpu/types.) */
  powerPreference?: 'low-power' | 'high-performance'
  /** Weight scales are stored as f16 on the GPU. Where the adapter has `shader-f16` the kernels
   *  read them as a native f16 array; elsewhere they unpack the same bytes in core WGSL. Set
   *  `false` to force the core-WGSL reader (for testing that fallback). Outputs are identical
   *  either way. Default `true`. */
  nativeF16Scales?: boolean
  /** Force the no-subgroup reduction path (for testing the fallback). Default `false`. */
  forceNoSubgroups?: boolean
  /** Workgroup size for the no-subgroup reduction kernels. Default `64`. */
  noSubgroupWorkgroupSize?: number
  /** Decode steps chained per CPU sync (deferred readback). Higher hides latency; default `4`. */
  syncSteps?: number
  /** Prefill GEMM tiling: `'auto'` tiles the whole 64-row tiles of a prompt segment and runs the rows left over (and segments under 64 rows) on the multi-row scalar kernels, except on WebKit, where the 1-bit tiled kernel is slower and is not used (the ternary one is, from 64 rows); `'always'`/`'never'` force it. Default `'auto'`. */
  prefillTiling?: 'auto' | 'always' | 'never'
  /** Max KV-cache length (prompt + generated positions). Caps VRAM (~`maxSeqLen` x 224 KB at f32,
   *  half that with `kvCache: 'f16'`, ~a quarter with `'q8'`). Default `2048`. Capped by the
   *  model's `max_positions` (the GGUF context length) - exceeding it fails loudly at load. */
  maxSeqLen?: number
  /** KV-cache STORAGE precision. `'f16'` halves KV memory (all arithmetic stays f32; each cached
   *  K/V value is rounded once at cache-write); it falls back to `'f32'` silently when the
   *  adapter lacks `shader-f16`. `'q8'` QUARTERS KV memory vs f32 (packed 8-bit values with one
   *  f32 scale per 32-element block, llama.cpp q8_0-style, ~1.125 bytes/value) and needs no
   *  adapter feature, so it works even where f16 does not. Deep into a conversation it decodes
   *  about as fast as f16 or faster (attention reads half the bytes; Bonsai 1.7B on an M1 at
   *  4000 tokens of context: 62 tok/s against 57). Outputs under
   *  f16/q8 are no longer
   *  guaranteed bit-identical to f32 mode - q8 is the first knowingly-lossy tier, measured per
   *  model by the GPU gate - though WITHIN a mode decoding stays exact and deterministic (same
   *  seed -> same tokens; cache reuse == full prefill). See `capabilities.kvCache` for what's
   *  active. Default `'f32'`. */
  kvCache?: 'f32' | 'f16' | 'q8'
  /** Activation precision of the matmuls (the weight-heavy GEMVs that dominate decode).
   *
   *  `'int8'` (the default on the Ternary-Bonsai-2 and the 1-bit dense Bonsai models): the input
   *  of every decode projection is quantized to int8 per 32 values (by the Hadamard rotation a
   *  ternary model already runs; by its own small kernel, fused with the RMSNorms, on a 1-bit
   *  model), stored as bit planes, and the matmul becomes AND + popcount against the weights'
   *  own bits - about twice the decode speed of the float kernels on Apple silicon, on every
   *  device (no adapter feature needed). The integer arithmetic is
   *  exact; the int8 rounding is the only difference from f32, measured per model against the
   *  float kernels (signal-to-noise per projection, KL divergence, top-1 agreement and
   *  perplexity over 20k tokens, task checks: see docs/engine.md). The engine verifies the path
   *  against its float kernels once at load and checks every decoded token's logit, and falls
   *  back to f32 for good if either check fails; `capabilities.activation` then reads `'f32'`.
   *  Prefill runs the same integer arithmetic, batched, except on WebKit (Safari, and every
   *  browser on iOS), where the float prefill kernels are faster and stay in use. On the dense
   *  1-bit models a prefilled token then leaves exactly the values the decode step leaves, so a
   *  `reuseCache` turn equals a cold prefill of the same conversation and `promptLookup` works.
   *  On WebKit and on the hybrid (Ternary-Bonsai-2) models that is not guaranteed: within the
   *  mode decoding is deterministic (same seed -> same tokens), but a decoded token can leave a
   *  slightly different state than the same token prefilled. Ignored (f32) on the 1-bit hybrid
   *  27B.
   *
   *  `'f16'` (1-bit models): reads activations as f16 and runs the per-block dot in f16 (2x ALU
   *  rate on Apple/AMD/recent NVIDIA) with f32 accumulation; the residual stream and weights
   *  stay f32. It needs the `shader-f16` adapter feature and the subgroup path, and SILENTLY
   *  FALLS BACK to f32 without them, so it is safe to request unconditionally. Not bit-identical
   *  to f32 (measured near-lossless by the GPU gate, q8-KV tier). Ignored (f32) on ternary models.
   *
   *  `'f32'`: the float kernels, everywhere.
   *
   *  Default: `'int8'` wherever it exists (Ternary-Bonsai-2 and the dense 1-bit models), `'f32'`
   *  on the 1-bit hybrid 27B. Naming `'f16'` or `'f32'` turns integer decode off. */
  activation?: 'f32' | 'f16' | 'int8'
  /** Integer decode (`activation: 'int8'`) only. The kernel's thread layout is timed per kind of
   *  matrix on the first load on a device (a few hundred milliseconds, on the model's own weight
   *  buffers) and the result kept in IndexedDB, keyed by adapter, browser version and model
   *  dimensions; later loads read it back. Every layout computes the same values - this only
   *  picks the fastest. `false` skips the timing and the storage and uses the built-in default.
   *  Default `true`. */
  tune?: boolean
  /** What happens when a conversation outgrows `maxSeqLen`. `'error'` (default): generate
   *  throws, exactly as before. `'sinks'`: StreamingLLM-style rolling window - the first
   *  `sinkTokens` positions (attention sinks) plus the most recent window are kept and the
   *  middle is evicted in batches, so generation and multi-turn chat continue indefinitely in
   *  fixed memory. Keys are cached UNROPED and rotated at read by cache-relative position, so
   *  eviction never rewrites or (under q8) requantizes cache bytes. Sink mode is its own
   *  measured mode like f16/q8: within-mode decoding stays exact and deterministic, and before
   *  the first eviction f32+sinks matches default f32 (gated); after eviction the model
   *  genuinely forgets evicted middle context - that is the trade. Prompts longer than the
   *  window still throw (trim prompt-side, e.g. chat onOverflow). */
  overflow?: 'error' | 'sinks'
  /** Number of initial attention-sink positions kept forever under `overflow: 'sinks'`.
   *  Default `4` (the StreamingLLM setting). */
  sinkTokens?: number
  /** Hybrid (Qwen3.5) models: how many copies of the recurrent state {@link GenerateOptions.reusePrefix}
   *  may keep (0.32.0). The DeltaNet state cannot be rewound, so a prompt can only reuse the
   *  cache from a position where a copy was taken. `1` (default): the copy at the end of
   *  {@link Engine.prefill} (what `bitgpu/chat`'s `prewarm()` warms), so a conversation that
   *  starts again from the same prefix (a reset, a compaction) does not prefill it again. `N > 1`
   *  also keeps up to N - 1 copies taken at the end of other prompts prefilled from such a
   *  position, spread over the conversation (the copy closest to its predecessor is dropped
   *  first). `0`: none. A copy is allocated only when it is taken and freed when the rows before it
   *  are rewritten, when it is dropped, and with the engine; each holds every linear layer's
   *  recurrent and conv state: 19.3 MiB on Ternary-Bonsai-2 2B, 50.3 MiB on 4B and 9B, 149.6
   *  MiB on the 27B models. Dense models keep none (their cache needs no copy). */
  stateCheckpoints?: number
  /** Called as the model loads. */
  onProgress?: (progress: LoadProgress) => void
  /** Called if the GPU device is lost after creation (driver reset, OS reclaim, tab backgrounding
   *  on some platforms). The engine is unusable afterward: every call throws `DeviceLostError`,
   *  including the calls running at that moment; create a new one to recover. Not called for the
   *  intentional loss caused by {@link Engine.dispose}. */
  onDeviceLost?: (info: DeviceLostInfo) => void
}

/** Why the GPU device went away. Mirrors GPUDeviceLostInfo without requiring @webgpu/types. */
export interface DeviceLostInfo {
  /** 'destroyed' when the device was destroyed ({@link Engine.dispose}, or other code calling
   *  `destroy()` on it), otherwise the platform reason ('unknown', ...). */
  reason: string
  message: string
}

/** Options for a single {@link Engine.generate} call. Set `temperature` to a value other than 0 or 1
 *  to sample; otherwise decoding is greedy (argmax). Sampling matches transformers.js v4.2.0 exactly
 *  (repetition_penalty, no_repeat_ngram, temperature, top_k, multinomial via a Mersenne-Twister RNG). */
export interface GenerateOptions {
  /** Maximum number of new tokens to generate. Default `256`. `0` prefills the prompt into the
   *  KV cache and emits nothing (like {@link Engine.prefill}, but composable with `reuseCache`). */
  maxTokens?: number
  /** Reuse the KV cache from the previous turn: treat the passed token ids as the DELTA to append to
   *  the cached conversation (not a full prompt), prefilling only those tokens. Requires a prior
   *  generate on this engine (else it falls back to a full prefill). Default `false` (reset + full prefill). */
  reuseCache?: boolean
  /** The passed token ids are the WHOLE prompt, and the engine keeps what its KV cache already
   *  holds of it (0.32.0): the longest common prefix with the tokens the cache holds exactly as a
   *  cold prefill writes them (dense models: any position, including tokens an earlier turn
   *  generated where the engine's load-time check found its prefill and decode arithmetic equal
   *  bit for bit; hybrid models: the latest recurrent-state checkpoint at or before it, see
   *  {@link EngineOptions.stateCheckpoints}), then prefills only the rest. The result is the same
   *  as a fresh prefill of the whole prompt (tokens, logits, cache contents); only the work
   *  differs. The cache survives {@link Engine.resetCache} for this purpose. Ignored when
   *  `reuseCache` is set. Default `false`. */
  reusePrefix?: boolean
  /** Token ids that end generation when produced (e.g. EOS). The stop token is not emitted. */
  stopTokens?: number[]
  /** Called with each generated token id as it is produced (per-token when sampling). */
  onToken?: (tokenId: number) => void
  /** Aborts generation when signaled (checked at each step). */
  signal?: AbortSignal
  /** Embedding rows that replace placeholder tokens of this call's prompt (image input; see
   *  {@link PromptEmbeds}). Kept with the conversation: later `reuseCache` turns and snapshots
   *  carry them. */
  embeds?: PromptEmbeds[]
  /** Softmax temperature. Any value above 0 enables sampling, including `1` (the unscaled
   *  distribution, which several model cards recommend); `0` or unset is greedy. Up to 0.20 a
   *  value of exactly `1` was treated as greedy. */
  temperature?: number
  /** Top-k sampling cutoff (candidate count). Default `20` when sampling; clamped to `[1, vocab]`
   *  (the GPU reduces the logits to this many candidates, so `0` cannot mean "disabled"). */
  topK?: number
  /** Top-p (nucleus) cutoff, applied over the top-K candidates when sampling: keeps the shortest
   *  leading run whose cumulative probability reaches `topP`. Default `1` (off). Only affects
   *  sampling (greedy takes the penalized argmax regardless). */
  topP?: number
  /** Min-p cutoff, applied over the top-K candidates when sampling: keeps tokens whose probability
   *  is at least `minP` * (the top token's probability), so the pool tightens when the model is
   *  confident and widens when it is not. Default `0` (off). Robust for low-precision models. Only
   *  affects sampling. */
  minP?: number
  /** Repetition penalty over the deduped prompt+generated id set (`logit<0 ? *p : /p`). Default `1`
   *  (off). Applied under greedy decoding too (the penalized argmax), matching transformers.js. */
  repetitionPenalty?: number
  /** Presence penalty: subtracts this flat amount from the logit of every token seen so far (the
   *  additive anti-repetition knob the Qwen3.5 family recommends, applied after `repetitionPenalty`).
   *  Default `0` (off). Applied on the full vocab before top-k, under greedy decoding too. */
  presencePenalty?: number
  /** Limit `repetitionPenalty` and `presencePenalty` to the last N tokens of the history (prompt
   *  and generated). Default `0`: the whole history. llama.cpp's default window is 64, and the
   *  Bonsai 2 model cards recommend their penalties over that window. */
  penaltyLastN?: number
  /** DRY ("don't repeat yourself") repetition penalty strength. Default `0` (off). When a candidate
   *  token would EXTEND a repeat - the last L history tokens followed by it reproduce an earlier
   *  stretch - and L >= `dryAllowedLength`, its logit drops by
   *  `dryMultiplier * dryBase^(L - dryAllowedLength)`. Targets loops that per-token penalties miss
   *  while leaving legitimately repeated single tokens alone. Applied on the CPU over the top-K
   *  candidates (like `topP`/`minP`), under greedy decoding too; reported logprobs are pre-DRY.
   *  Not supported together with `promptLookup` (with `'auto'`, lookup simply stays off). */
  dryMultiplier?: number
  /** DRY exponential base (default `1.75`). */
  dryBase?: number
  /** Repeat length that DRY tolerates before penalizing (default `2`). */
  dryAllowedLength?: number
  /** DRY only searches the last `dryRange` history tokens (default `0` = the whole history). */
  dryRange?: number
  /** Token ids that act as DRY sequence breakers: matching never crosses them and they are never
   *  penalized themselves (structural tokens - newlines, quotes, list markers - legitimately
   *  repeat). Default none. `bitgpu/chat` fills this with the tokenizer's newline/punctuation
   *  tokens when DRY is enabled. */
  dryBreakers?: number[]
  /** Top-n-sigma sampling cutoff (arXiv 2411.07641): keep candidates whose logit is within
   *  `topNSigma` standard deviations of the max, with sigma computed on the GPU over the FULL
   *  penalized logit vector (not a top-K estimate). Robust for low-precision models: the
   *  threshold adapts to how peaked the distribution actually is. Typical value 1.0-1.5; default
   *  `0` (off, bit-identical draw). Only affects sampling; not combinable with `promptLookup`
   *  (with `'auto'`, lookup simply stays off). */
  topNSigma?: number
  /** Block any n-gram of this size from repeating. Default `0` (off). Applied under greedy decoding
   *  too, matching transformers.js. */
  noRepeatNgramSize?: number
  /** Seed for the sampler RNG. Omit to seed from entropy (non-deterministic, like production).
   *  The same seed, options and conversation give the same tokens. The draw itself runs on the
   *  GPU in f32 for the common options (temperature, `topK` 1..256, `topP`, `minP`,
   *  `repetitionPenalty` and `presencePenalty` without `penaltyLastN`) and on the CPU in f64 for
   *  the rest (`noRepeatNgramSize`, `penaltyLastN`, DRY, `topNSigma`, `logprobs`,
   *  `candidateFilter`); the two agree except when a random number lands on a boundary between
   *  two candidates, so a seed is not guaranteed to give one path's tokens on the other. */
  seed?: number
  /** EXPERIMENTAL. Per-step constrained-decoding hook: receives the top-K candidate token ids
   *  (rank order, penalized logits alongside) and returns the PERMITTED subset (any order).
   *  Greedy picks the best permitted candidate; sampling renormalizes the draw over them. When
   *  it permits none, the engine walks the full vocabulary in logit order (rare; the step costs
   *  a full logits readback) and throws if no token at all is permitted. Must be deterministic
   *  and synchronous; the engine calls it once per emitted token, in order. Incompatible with
   *  `promptLookup` (speculation is disabled while a filter is set). Used by bitgpu/chat's
   *  `format: 'json'`. */
  candidateFilter?: (candidateIds: Uint32Array, candidateLogits: Float32Array) => number[]
  /** EXPERIMENTAL. Prompt-lookup speculative decoding: draft the continuation from an n-gram
   *  match in the sequence so far and verify every draft in ONE batched forward. Output is
   *  identical to normal decoding, greedy AND sampled (each emitted token still comes from its
   *  true penalized distribution, and the RNG advances one draw per emitted token, in order).
   *  `'auto'` speculates for a short probation window, then keeps PLD only when the measured
   *  acceptance actually beats plain decoding for this content - and falls back to the plain
   *  path otherwise (output still identical; `speculation.bailed` reports the decision). Use
   *  `'auto'` unless you know the content repeats (quoting, lists, code), where `true` skips
   *  the probation. INCOMPATIBLE with `noRepeatNgramSize`: a prompt-lookup draft is the
   *  continuation of a repeated n-gram, which is exactly what the ngram ban forbids, so
   *  acceptance is ~zero when both are on (measured 0/320). No draft model, no extra VRAM.
   *  `true`/`'auto'` = `{ ngramSize: 3, maxDraft: 8 }`. Default `false`. A draft is verified in
   *  a batch of prefill rows, so prefill and decode must be the same arithmetic: it runs with
   *  float decode and with integer decode over integer prefill (the dense 1-bit models outside
   *  WebKit), and is ignored with integer decode over a float prefill (WebKit). */
  promptLookup?: boolean | 'auto' | { ngramSize?: number; maxDraft?: number }
  /** Per-token TRUE logprobs (log-softmax over the full vocabulary, after penalties): set to N
   *  (1..32) to receive the emitted token's logprob plus the top-N alternatives each step in
   *  {@link GenerateResult.logprobs}. Exact, not a top-K approximation - the normalizer is a GPU
   *  log-sum-exp over all logits (one extra f32 readback per step). Routes greedy turns through
   *  the per-step sampler path and disables `promptLookup` (a verified draft step has no
   *  per-token candidate readback); sampled turns pay nothing extra. Use it to expose model
   *  confidence: a low top-1 logprob or a flat top-N is the model guessing. Default off. */
  logprobs?: number
}

/** Rows of precomputed embeddings that stand in for prompt tokens: the image tokens of
 *  `bitgpu/vision`. The prompt holds one placeholder token id per row at `[at, at + columns *
 *  rows)`; the engine feeds `rows` there instead of the placeholders' embeddings and gives the
 *  rows two-dimensional positions (multi-axis RoPE): row i sits at line `i / columns`, column
 *  `i % columns`, and the whole block advances the text position by `max(columns, lines)`.
 *  Hybrid (Qwen3.5) models only. */
export interface PromptEmbeds {
  /** Index of the first placeholder in the token ids passed to the call. */
  at: number
  /** `[columns * lines, hidden]` values, row-major. Not copied: do not change it afterwards. */
  rows: Float32Array
  /** `[columns, lines]` of the block. */
  grid: [number, number]
}

/** One emitted token's logprob record (see {@link GenerateOptions.logprobs}). */
export interface TokenLogprobs {
  /** The emitted token's logprob (log-softmax over the full vocab, post-penalty). Under a
   *  candidateFilter this is the logprob of the token actually chosen, which the filter may
   *  have forced far below the top alternatives. */
  logprob: number
  /** The top-N (id, logprob) pairs in descending order, independent of what was emitted. */
  top: { id: number; logprob: number }[]
}

/** Result of a {@link Engine.generate} call. */
export interface GenerateResult {
  /** Generated token ids (excludes the prompt). */
  tokens: number[]
  /** Time to first token (prefill of the prompt), in milliseconds. */
  prefillMs: number
  /** Decode time for the remaining tokens, in milliseconds. */
  decodeMs: number
  /** Decode throughput (tokens / second), excluding prefill. */
  tokensPerSecond: number
  /** Per-token decode timing breakdown, in milliseconds. In sampled mode the GPU wait and the
   *  readback map share one sync, so the wait is attributed to `gpuMs` and `readbackMs` covers
   *  only the post-map CPU work (near zero). */
  timing: { recordMs: number; gpuMs: number; readbackMs: number }
  /** Present when prompt-lookup decoding ran: verify steps taken, tokens drafted, drafts
   *  accepted. With `promptLookup: 'auto'`, `bailed` reports whether the probation decided to
   *  stop speculating for the rest of the turn. */
  speculation?: { steps: number; drafted: number; accepted: number; bailed?: boolean }
  /** Present when {@link GenerateOptions.logprobs} was set: one record per emitted token,
   *  aligned with `tokens`. */
  logprobs?: TokenLogprobs[]
  /** Positions of the prompt the call took from the KV cache instead of prefilling them
   *  (0.32.0): with `reuseCache`, the cached conversation it extended (its length minus the last
   *  token, which is fed again); with `reusePrefix`, the common prefix it kept; otherwise 0. */
  reusedTokens?: number
}

/** Diagnostic result of {@link Engine.forward}: hidden states + logits for a single forward pass. */
export interface ForwardResult {
  embed: Float32Array
  layer0: Float32Array
  finalnorm: Float32Array
  logits: Float32Array
  vocab: number
  sequenceLength: number
}

/** What the engine detected about the host GPU and which code path it selected. */
export interface EngineCapabilities {
  /** Whether the fast subgroup path is in use (false = the workgroup-reduction fallback). */
  useSubgroups: boolean
  /** Subgroup width when the subgroup path is active. */
  subgroupSize: number
  /** Active KV-cache storage precision ('f16' only when requested AND the adapter has shader-f16;
   *  'q8' whenever requested - it needs no adapter feature). */
  kvCache: 'f32' | 'f16' | 'q8'
  /** Active activation precision of the decode matmuls: 'int8' on a Ternary-Bonsai-2 or 1-bit
   *  dense model unless another mode was requested - until the integer path fails one of its
   *  checks (it can change to 'f32' during a run); 'f16' only when requested AND the adapter has shader-f16 AND the subgroup
   *  path is in use; else 'f32'. */
  activation: 'f32' | 'f16' | 'int8'
  /** How the kernels read the f16 weight scales: `true` = as a native f16 array (adapter has
   *  `shader-f16`), `false` = unpacked in core WGSL. Same values either way. */
  nativeF16Scales: boolean
  /** Active overflow policy ('sinks' = rolling window with attention sinks). */
  overflow: 'error' | 'sinks'
  /** The engine's KV window in positions (the resolved maxSeqLen option). Under
   *  `overflow: 'error'` prompt + generated tokens must fit inside it; under `'sinks'` it is
   *  the rolling window size. */
  maxSeqLen: number
  /** Adapter identification, when the browser exposes it. */
  adapter: { vendor?: string; architecture?: string; device?: string; description?: string }
  /** Relevant adapter limits the engine codes against. */
  limits: { maxStorageBufferBindingSize: number; maxComputeWorkgroupStorageSize: number }
  /** Whether the device has the `timestamp-query` feature (true GPU-side kernel timing is
   *  available to the dev profiler; see the profileDecode diagnostics). */
  timestampQuery: boolean
  /** The publisher's recommended sampling settings from the manifest, when present. The engine
   *  does not apply them; `bitgpu/chat`'s `recommendedSampling()` builds on them. */
  sampling?: ManifestSampling
}

/** A saved KV cache + conversation token history, from {@link Engine.saveCache}. A plain object
 *  holding one `ArrayBuffer`, so it is structured-cloneable: store it in IndexedDB / OPFS or send
 *  it over `postMessage` as-is (it is NOT `JSON.stringify`-able - the buffer would be lost).
 *  Restore requires the SAME model architecture and the SAME `kvCache` mode; snapshots never
 *  convert across modes. Treat the fields as opaque. */
export interface KvSnapshot {
  /** Snapshot format version: `1` = default mode, `2` = saved under `overflow: 'sinks'`
   *  (the cache holds unroped keys and a rolled window; restore requires sink mode). */
  version: 1 | 2
  /** KV storage mode the snapshot was taken under. */
  kvCache: 'f32' | 'f16' | 'q8'
  /** Version 2 only: rolling-window state (sink count and filled cache slots). */
  roll?: { sinkTokens: number; cacheLen: number }
  /** Architecture stamp; restore rejects a snapshot from a different model shape. */
  model: { layers: number; kvHeads: number; headDim: number; hidden: number; vocab: number }
  /** The full conversation token sequence at save time. */
  ids: number[]
  /** DELTA snapshot: `data` holds only cache positions `[base, len)` - the leading `base` positions
   *  (e.g. a shared prewarmed system prompt) are NOT stored and must already be present in the
   *  restore target (restore into an engine freshly prewarmed with the same prefix). Absent/0 = a
   *  full snapshot (all positions in `data`). Restore validates the target is exactly at the base
   *  boundary with a matching token prefix. */
  base?: number
  /** Embedding rows of the conversation ({@link PromptEmbeds}, `at` counted in `ids`). */
  embeds?: PromptEmbeds[]
  /** Packed cached K/V bytes (and q8 block scales) for the stored positions, per KV-bearing layer;
   *  for the qwen3_5 hybrid the DeltaNet recurrent + conv state of each linear layer is appended. */
  data: ArrayBuffer
}

/** A loaded model ready to generate. Create one with {@link createEngine}. */
export interface Engine {
  /** Generate tokens from a prompt given as token ids. */
  generate(promptTokenIds: number[], options?: GenerateOptions): Promise<GenerateResult>
  /** Prefill a prompt PREFIX into the KV cache without decoding, so a later
   *  `generate(delta, { reuseCache: true })` continues from it. Use to warm a static system prompt
   *  at load time so the first real turn is a cheap cache-append, not a full prefill. Resets any
   *  existing cache (the prefix becomes the whole history). Returns the prefill wall-time. */
  prefill(promptTokenIds: number[], options?: { embeds?: PromptEmbeds[] }): Promise<{ prefillMs: number }>
  /** Run a single forward pass and return hidden states + logits (diagnostic / correctness checks). */
  forward(tokenIds: number[], options?: { embeds?: PromptEmbeds[] }): Promise<ForwardResult>
  /** Clear the cross-turn KV cache and token history (start a fresh conversation). */
  resetCache(): void
  /** Snapshot the current conversation - KV cache contents + token history - as a
   *  structured-cloneable {@link KvSnapshot} (GPU -> CPU readback). Restoring it, into this
   *  engine or a fresh one on the same model and `kvCache` mode, is bit-identical to having kept
   *  the conversation alive, so conversations survive engine disposal and page reloads (persist
   *  the snapshot in IndexedDB / OPFS). Size ~ tokens x layers x kvHeads x headDim x 2 x
   *  bytes-per-value (~224 KB/token at f32 on Bonsai-1.7B, ~63 KB/token at q8). Returns `null`
   *  when the cache is empty. Serialized with generate/prefill/forward like every engine op.
   *
   *  `from` makes a DELTA snapshot that excludes the first `from` cache positions (a shared
   *  prewarmed prefix), so per-conversation snapshots drop the redundant system-prompt KV (tens of
   *  MB at chat scale). Restore it into an engine freshly prewarmed with the SAME prefix - see the
   *  `base` field on {@link KvSnapshot}. `from` counts cache positions: for a prewarm of P tokens
   *  pass `from = P - 1` (a fresh prewarm caches P-1 positions; the last prewarm token's K/V is part
   *  of the delta). `bitgpu/chat`'s `save({ delta: true })` computes this for you. */
  saveCache(opts?: { from?: number }): Promise<KvSnapshot | null>
  /** Replace the current conversation with a {@link KvSnapshot} (CPU -> GPU upload). The next
   *  `generate(delta, { reuseCache: true })` continues the saved conversation exactly. Throws if
   *  the snapshot's model architecture or `kvCache` mode does not match this engine, or if it
   *  exceeds this engine's `maxSeqLen`. */
  restoreCache(snapshot: KvSnapshot): Promise<void>
  /** Detected GPU capabilities and selected code path. */
  readonly capabilities: EngineCapabilities
  /** Resolves when the GPU device is lost (including via {@link dispose}, with reason 'destroyed').
   *  After an unexpected loss the engine is dead: every call throws `DeviceLostError`; create a
   *  new one to recover. */
  readonly lost: Promise<DeviceLostInfo>
  /** Release GPU resources. The engine is unusable afterward. */
  dispose(): void
}
