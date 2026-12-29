# Inference Engine Internals

`gemma4-rs` is implemented from scratch in Rust with **zero external crate dependencies** (`Cargo.toml` has an empty `[dependencies]` section). Every subsystem—from JSON and Safetensors/GGUF parsing to PNG/WAV decoding, x86_64 AVX2 / ARM NEON SIMD, CUDA / Metal / Vulkan compute dispatch, and the OpenAI/`llama-server` HTTP/SSE server—lives inside `src/`.

---

## 1. End-to-End Execution Pipeline

```text
  User Input (CLI / Chat REPL / OpenAI HTTP JSON)
       │
       ├── Text ───────────────► Tokenizer (src/tokenizer.rs) ────────────► raw token IDs
       ├── JPEG/PNG/BMP/PPM ───► Image Preprocessor (src/media/image/) ───► ProcessedImage
       └── WAV Audio ──────────► Audio Preprocessor (src/media/audio.rs) ─► ProcessedAudio
                                                                                 │
       ┌─────────────────────────────────────────────────────────────────────────┘
       ▼
  expand_multimodal_tokens (src/model/multimodal.rs)
    Replaces <|image|> -> <|boi|> + <|image|>*N + <|eoi|>
             <|audio|> -> <|boa|> + <|audio|>*M + <|eoa|>
       │
       ▼
  Gemma4Model::forward / Gemma4Model::embed (src/model/mod.rs)
    1. Mask multimodal placeholder IDs to pad_token_id for embed_tokens & PLE lookup
    2. Run Gemma4VisionModel (padding-compacted) + embed_vision -> scatter into <|image|> slots
    3. Run Gemma4AudioModel + embed_audio -> scatter into <|audio|> slots
    4. Track vision_block_ids (26B-A4B vision bidir) or full bidirectional mask (EmbeddingGemma 2)
    5. Run Gemma4TextModel::forward (CPU AVX2/NEON, Apple Metal, Vulkan, or GPU-resident CUDA session)
    6. Causal LMs: lm_head + softcap -> greedy (4-byte GPU argmax) / Top-K/P/Min-P + penalties / JSON Schema / MTP speculative decode
       EmbeddingGemma 2: embedding_projection -> mean pool -> Matryoshka truncate -> L2 normalize
```

---

## 2. Subsystem Walkthrough

### `src/formats/` — Zero-Dependency Parsers & Loaders
- **`json.rs`**: Full RFC 8259 recursive-descent JSON parser (including UTF-16 surrogate pairs) and compact JSON serializer used for `config.json`, `tokenizer.json`, Safetensors headers, and OpenAI HTTP requests/responses.
- **`base64.rs`**: RFC 4648 base64 decoder for OpenAI API `data:image/...;base64,...` URIs and `input_audio.data` payloads.
- **`mmap.rs`**: Shared read-only POSIX `mmap` wrapper (`MmapFile`) and zero-copy byte slice handle (`SharedBytes`) with OS error reporting and documented safety invariants used by both `safetensors.rs` and `gguf.rs`.
- **`safetensors.rs`**: Zero-copy memory-mapped loader supporting both single `model.safetensors` and sharded `model.safetensors.index.json` checkpoints (with path-traversal and shape/offset validation). Decodes `F32`, `BF16`, and IEEE 754 `F16` (including subnormals) directly into contiguous `f32` buffers.
- **`gguf.rs`**: Zero-copy `mmap` GGUF v2/v3 parser exposing `SharedBytes` slices directly over the mapped file (avoiding host RAM copies on CPU), supporting all GGUF metadata types, embedded `tokenizer.ggml.*` vocabularies, and exact GGML block dequantizers for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`. Supports `gemma4` causal LMs, `gemma-embedding2` bidirectional embedding models, companion `llama.cpp` `mmproj` (`gemma4v` / `gemma4a`), and `gemma4-assistant` MTP drafters.

### `src/media/` — Multimodal Preprocessing
- **`jpeg.rs` & `image/`** (`mod.rs`, `decode.rs`):
  - Decodes **JPEG** (baseline SOF0, extended SOF1, progressive SOF2), **PNG** (8-bit grayscale/RGB/RGBA with a pure-Rust RFC 1950/1951 zlib/DEFLATE decompressor and all 5 PNG scanline filters), **BMP** (24/32-bit uncompressed), and **PPM** (`P3`/`P6`).
  - Computes `get_aspect_ratio_preserving_size`, applies separable Catmull-Rom **bicubic resampling**, rescales to `[0, 1]`, patchifies in `[ph, pw, patch_h, patch_w, C]` order matching `Gemma4ImageProcessorPil`, and pads to `max_patches` with `(-1, -1)` position IDs.
- **`audio.rs`**:
  - Decodes **WAV** (PCM 8/16-bit and IEEE float 32-bit, mono or multi-channel downmixed to mono, resampled to 16 kHz).
  - Extracts log-mel spectrograms using a pure-Rust radix-2 Cooley-Tukey FFT (`N = 512`), periodic Hann window (`L = 320`, hop `160`), 128-bin HTK Mel filterbank, and frame-aware validity masks matching `Gemma4AudioFeatureExtractor`.

### `src/tokenizer.rs` — Tokenizer & Chat Formatting
- Loads Hugging Face `tokenizer.json` (both object-based BPE/WordPiece and array-based Unigram vocabularies, ID-keyed $O(N \log N)$ min-heap BPE merges, $O(1)$ first-byte special-token filtering, SentencePiece `▁` metaspace normalization, `<0xXX>` byte fallback with stateful UTF-8 `StreamDecoder`, and `added_tokens`) as well as embedded GGUF `tokenizer.ggml.*` vocabularies.
- Formats multi-turn conversations into Gemma 4's native `<|turn>{role}\n{content}<turn|>\n<|turn>model\n` template (falling back to `<start_of_turn>`/`<end_of_turn>` only when a legacy tokenizer lacks `<|turn>`), with support for `<|think|>`, `<|channel>thought...<channel|>`, `<|tool>...<tool|>`, `<|tool_call>...<tool_call|>`, and `<|tool_response>...<tool_response|>`.

### `src/model/` — Gemma 4 Architecture & KV Cache
- **`config.rs`**: Parses `Gemma4Config` (for both Gemma 4 and `EmbeddingGemma2Model` via SafeTensors `config.json` or GGUF `gemma4` / `gemma-embedding2`), resolving per-layer `head_dim`, `num_key_value_heads`, KV-sharing boundaries, bidirectional symmetric SWA, `embedding_dim`, and sliding/full RoPE parameters.
- **`text/`** (`mod.rs`, `cuda_forward.rs`, `kv_cache.rs`, `embedding.rs`, `loader.rs`):
  - **`KvCache`** (`kv_cache.rs`): Allocates a `LayerKvCache` only for non-sharing layers (`layers[i] = None` for KV-shared layers). Shared layers read `cache.layers[src]` directly—zero extra memory and zero copies. Supports configurable storage precision (`KvCacheType` via `--kv-type` / `GEMMA4_KV_TYPE`): `F16` *(default)*, `Q8_0`, or `F32` on CPU, and `F16` *(default)* or `Q8_0` across CUDA, Metal, and Vulkan. Sliding-window layers use O(1) circular ring buffers, full-attention GPU KV capacity grows in linear **512-token increments** (instead of power-of-2 doubling) to prevent multi-GB VRAM spikes on tight GPUs, and `KvCache` supports `truncate(len)` + `KvSnapshot` disk/LRU roundtrips across all four backends.
  - **`EmbeddingTable`** (`embedding.rs`): Stores `F32` (`Arc<[f32]>`) or native GGML quantized embeddings backed by zero-copy `mmap` `SharedBytes`, sharing the same host buffer with tied `lm_head` weights.
  - **`Gemma4TextModel`** (`mod.rs`, `cuda_forward.rs`): Supports prefill (`seq_len > 1`, automatically chunked into **512-token tiles** for both text and multimodal prompts without splitting contiguous media blocks), single-token cached decode (`seq_len == 1`), full GPU-resident CUDA execution with **CUDA Graph capture & replay** (`forward_cuda_core` / `forward_cuda_greedy` / `forward_cuda_greedy_batch_with_hidden`), sliding-window & symmetric bidirectional masking, token+projection & projection-only PLE, and Top-K MoE routing.
- **`generate.rs` & `constrained/`** (`mod.rs`, `parser.rs`, `schema.rs`): Autoregressive decoding, sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`), and incremental JSON Schema constrained decoding (`--json`, `--json-schema`, `response_format`).
- **`vision.rs` & `audio.rs`**: Implement `Gemma4VisionModel`, `Gemma4AudioModel`, `ClippableLinear`, and `MultimodalEmbedder` matching both Hugging Face SafeTensors and `llama.cpp` `mmproj` GGUFs (including 4D CHW → HWC transpose for `v.patch_embd.weight`, padding-patch compaction before the ViT stack, and pre-softplus `per_dim_scale` handling for GGUF audio).
- **`mtp.rs`**: Implements `Gemma4MtpDrafter` for `gemma4-assistant` GGUF models with both CPU and GPU-resident CUDA draft steps (`forward_greedy` on-GPU `argmax` + batched target verification).

### `src/backend/` — Compute Backends (`cpu/`, `cuda/`, `metal/`, `vulkan/`)
- **`mod.rs`**: Defines the unified `Backend` enum and `DevicePreference` (`Auto` probes `CUDA → Metal → Vulkan → CPU`; explicit `Cpu`, `Gpu`, `Cuda`, `Metal`, `Vulkan` overrides) plus optional `--threads` / `GEMMA4_THREADS` worker count.
- **`cpu/`** (`mod.rs`, `avx2.rs`, `neon.rs`, `ops.rs`, `pool.rs`, `quant.rs`): Physical-core auto-detection (`default_cpu_threads`, overridable via `--threads` / `GEMMA4_THREADS`), lock-free/futex-free `CpuPool` with panic-safe `PoolWaitGuard`, fused `mlp_gate_up_geglu_quantized`, fused L1-tiled `argmax_matvec_quantized`, tiled Split-KV + GQA KV-head-grouped decode attention (`causal_gqa_attention` supporting `F16`, `Q8_0`, and `F32` KV caches), runtime-dispatched x86_64 AVX2+FMA+F16C kernels, ARM64 NEON kernels, and portable scalar fallback.
- **`cuda/`** (`mod.rs`, `ffi.rs`, `kernels.cu`, `session.rs`): Zero-dependency dynamic `libcuda.so.1` + `libnvrtc.so` backend with dedicated `CUstream`, scratch-generation-tracked CUDA Graphs, bounded/trimmed GPU scratch VRAM, FlashDecoding Split-KV GQA attention (`gqa_attn_split_f32` + `gqa_attn_reduce_f32` with 128-bit `uint4` F16 and `Q8_0` KV loads), 128-bit coalesced SMEM kernels, `sm_61+` `dp4a` kernels, and full GPU-resident decode/prefill/MTP.
- **`metal/`** (`mod.rs`, `ffi.rs`, `shaders.metal`): Zero-dependency dynamic `Metal.framework` + `libobjc.A.dylib` backend for macOS / Apple Silicon (`MTLResourceStorageModeShared` unified memory, embedded MSL JIT compilation, all 11 GGML quant types, 8-token tiled `Q4_0`/`Q8_0` batch prefill, fused MLP, batched MoE, persistent GPU `F16`/`Q8_0` KV cache + `half4` FlashDecoding Split-KV GQA attention, RMSNorm, GeGLU, and vision attention).
- **`vulkan/`** (`mod.rs`, `ffi.rs`): Zero-dependency dynamic `libvulkan.so.1` (and macOS MoltenVK `libvulkan.1.dylib`/`libMoltenVK.dylib`) compute backend with SPIR-V shaders (including `gqa_attn.comp` + `gqa_attn_reduce.comp` Split-KV FlashDecoding over persistent `F16`/`Q8_0` GPU KV buffers) and `DEVICE_LOCAL` VRAM staging.

### `src/server/` — OpenAI & `llama-server`-Compatible HTTP/1.1 Server
- **`mod.rs`, `http.rs`, & `routes.rs`**: Built directly on `std::net::TcpListener` with bounded concurrent connections (`64`), 30s read/write socket timeouts, strict HTTP header/body/chunked size & framing limits, lock-free `GET /props`, deferred engine mutex locking (after request parsing, media decoding, and tokenization), and a `Mutex<ServerEngine>` holding the loaded `Gemma4Model` plus a **persistent multi-turn prefix KV cache** (`cached_tokens` + `KvCache` + `PrefixCacheLru`, invoked via `Gemma4Model::generate_with_cache`). When consecutive chat/agent turns share a common token prefix, only the new suffix tokens are prefilled—eliminating redundant multi-second prefills on long coding-agent histories.
- Implements CORS preflight (`OPTIONS`), `Transfer-Encoding: chunked` request body decoding, `GET /health`, `GET /props`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, and `POST /v1/embeddings` (plus unprefixed `/models`, `/completions`, `/chat/completions`, `/embeddings` aliases).
- Supports both standard JSON responses (with `usage` token counts and `finish_reason`) and Server-Sent Events (`Content-Type: text/event-stream`, `stream_options.include_usage`, periodic `: keep-alive\n\n` heartbeats during tool-call buffering to prevent reverse-proxy timeouts, terminating with `data: [DONE]\n\n`).
- Parses OpenAI multimodal `content` arrays (`text`, `image_url`, and `input_audio`), `role: "developer"`, `top_k`, `min_p`, `repetition_penalty` (`repeat_penalty`), `presence_penalty`, `frequency_penalty`, `response_format` (`json_object` / `json_schema`), `stop` sequences, `enable_thinking`, and `reasoning_effort`.
- **`gemma4_tools.rs`**: Full native Gemma 4 tool-calling and reasoning bridge for coding agents (`pi`, `OpenCode`, Cline):
  - Formats OpenAI `tools` JSON schemas into Gemma 4 `<|tool>declaration:...<tool|>` blocks inside `<|turn>system`, injects `<|think|>\n` when thinking is enabled, and formats `role: "tool"` results as `<|tool_response>response:...<tool_response|>`.
  - Streams and parses `<|channel>thought...<channel|>` into `reasoning_content` / `delta.reasoning_content` and `<|tool_call>call:name{...}<tool_call|>` (supporting `<|"|>`, single-quoted, and JSON arguments) into structured OpenAI `tool_calls` with `finish_reason: "tool_calls"`, stopping cleanly if the model emits `<|tool_response>`.

### `src/cli/` — CLI, Chat REPL, Benchmarks, Hub, and Verification Harness
- `generate` (`commands.rs`): Single-shot prompt generation with `--mmproj`, `--mtp`, `--mtp-steps`, `--image`, `--audio`, `--image-tokens`, `--kv-type`, `--threads`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--json`, `--json-schema`, and live token streaming.
- `embed` (`commands.rs`): Multimodal embedding extraction (`--prompt`, `--image`, `--audio`, `--image-tokens`, `--dim`, `--no-normalize`) outputting JSON.
- `chat` (`chat.rs`, `render.rs`, `term.rs`): Multi-turn interactive REPL maintaining conversation history, KV cache, and attached images/audio across turns (`/image`, `/audio`, `/unattach`, `/undo`, `/retry`, `/system`, `/set`, `/think`, `/status`, `/save`, `/reset`, `/quit`).
- `serve` (`commands.rs`): Starts the OpenAI-compatible HTTP server.
- `bench` (`bench.rs`): Standardized inference benchmark suite sweeping prompt prefill (`pp<N>`), decode (`tg<N>`), prefilled KV depths (`@d<D>`), `--mtp` acceptance/throughput, and `EmbeddingGemma 2` (`embed<N>`), outputting Markdown, JSON, or CSV tables.
- `pull` & `update` (`hub.rs`, `update.rs`): Curated alias & HuggingFace GGUF downloader (with companion `mmproj` auto-resolution) and self-updater.
- `verify` (`commands.rs`): Deterministic numerical harness used by the cross-validation scripts to dump exact `f32` logits or hidden states for prefill, KV-cached decode, multimodal, MTP, and embedding inputs.

---

## 3. Cross-Validation Methodology

Five automated cross-validation scripts verify numerical parity against Hugging Face `transformers` and `llama.cpp` across CPU and GPU:

- `scripts/cross_validate.py` (**26 checks**): Dummy `E2B`, `E4B`, and `26B-A4B` SafeTensors checkpoints (text prefill, 4-step KV-cache decode, vision+text, audio+text, image+audio+text) — matches PyTorch `float32` within `~3e-5`.
- `scripts/cross_validate_gguf.py` (**36 checks**): `E2B`, `E4B`, and `26B-A4B` GGUFs across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K_M` vs `llama.cpp` on CPU and GPU.
- `scripts/cross_validate_mmproj.py` (**24 checks**): Quantized multimodal GGUF + `mmproj` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, using `llama.cpp`'s 4D CHW `v.patch_embd.weight` and pre-softplus `per_dim_scale`) on CPU and GPU.
- `scripts/cross_validate_mtp.py` (**20 checks**): Gemma 4 MTP speculative drafter GGUFs across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0` on CPU and GPU plus lossless greedy decode parity.
- `scripts/cross_validate_embedding.py` (**19 checks**): `EmbeddingGemma2Model` SafeTensors + GGUF `gemma-embedding2` + `mmproj` (text, vision, audio, combined, `F32`–`Q4_0`) + `gemma4 embed --dim 64` CLI Matryoshka/L2 parity.
