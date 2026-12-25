# Inference Engine Internals

`gemma4-rs` is implemented from scratch in Rust with **zero external crate dependencies** (`Cargo.toml` has an empty `[dependencies]` section). Every subsystem—from JSON and Safetensors parsing to PNG/WAV decoding, SIMD linear algebra, Vulkan compute dispatch, and the OpenAI HTTP/SSE server—lives inside `src/`.

---

## 1. End-to-End Execution Pipeline

```text
  User Input (CLI / Chat REPL / OpenAI HTTP JSON)
       │
       ├── Text ──────────► Tokenizer (src/tokenizer.rs) ──────────► raw token IDs
       ├── PNG/BMP/PPM ───► Image Preprocessor (src/media/image.rs) ─► ProcessedImage
       └── WAV Audio ─────► Audio Preprocessor (src/media/audio.rs) ─► ProcessedAudio
                                                                           │
       ┌───────────────────────────────────────────────────────────────────┘
       ▼
  expand_multimodal_tokens (src/model/mod.rs)
    Replaces <|image|> -> <|boi|> + <|image|>*N + <|eoi|>
             <|audio|> -> <|boa|> + <|audio|>*M + <|eoa|>
       │
       ▼
  Gemma4Model::forward / Gemma4Model::embed (src/model/mod.rs)
    1. Mask multimodal placeholder IDs to pad_token_id for embed_tokens & PLE lookup
    2. Run Gemma4VisionModel (padding-compacted) + embed_vision -> scatter into <|image|> slots
    3. Run Gemma4AudioModel + embed_audio -> scatter into <|audio|> slots
    4. Track vision_block_ids (26B-A4B vision bidir) or full bidirectional mask (EmbeddingGemma 2)
    5. Run Gemma4TextModel::forward (CPU AVX2 or GPU-resident CUDA session)
    6. Causal LMs: lm_head + softcap -> greedy (4-byte GPU argmax) / Top-K/P / MTP speculative decode
       EmbeddingGemma 2: embedding_projection -> mean pool -> Matryoshka truncate -> L2 normalize
```

---

## 2. Subsystem Walkthrough

### `src/formats/` — Zero-Dependency Parsers & Loaders
- **`json.rs`**: Full RFC 8259 recursive-descent JSON parser (including UTF-16 surrogate pairs) and compact JSON serializer used for `config.json`, `tokenizer.json`, Safetensors headers, and OpenAI HTTP requests/responses.
- **`base64.rs`**: RFC 4648 base64 decoder for OpenAI API `data:image/...;base64,...` URIs and `input_audio.data` payloads.
- **`safetensors.rs`**: Zero-copy memory-mapped (`mmap` via direct POSIX `extern "C"` FFI) loader supporting both single `model.safetensors` and sharded `model.safetensors.index.json` checkpoints. Decodes `F32`, `BF16`, and IEEE 754 `F16` (including subnormals) directly into contiguous `f32` buffers.
- **`gguf.rs`**: Zero-copy `mmap` GGUF v2/v3 parser supporting all GGUF metadata types, embedded `tokenizer.ggml.*` vocabularies, and exact GGML block dequantizers for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`. Supports `gemma4` causal LMs, `gemma-embedding2` bidirectional embedding models, companion `llama.cpp` `mmproj` (`gemma4v` / `gemma4a`), and `gemma4-assistant` MTP drafters.

### `src/media/` — Multimodal Preprocessing
- **`image.rs`**:
  - Decodes **PNG** (8-bit grayscale/RGB/RGBA with a pure-Rust RFC 1950/1951 zlib/DEFLATE decompressor and all 5 PNG scanline filters), **BMP** (24/32-bit uncompressed), and **PPM** (`P3`/`P6`).
  - Computes `get_aspect_ratio_preserving_size`, applies separable Catmull-Rom **bicubic resampling**, rescales to `[0, 1]`, patchifies in `[ph, pw, patch_h, patch_w, C]` order matching `Gemma4ImageProcessorPil`, and pads to `max_patches` with `(-1, -1)` position IDs.
- **`audio.rs`**:
  - Decodes **WAV** (PCM 8/16-bit and IEEE float 32-bit, mono or multi-channel downmixed to mono, resampled to 16 kHz).
  - Extracts log-mel spectrograms using a pure-Rust radix-2 Cooley-Tukey FFT (`N = 512`), periodic Hann window (`L = 320`, hop `160`), 128-bin HTK Mel filterbank, and frame-aware validity masks matching `Gemma4AudioFeatureExtractor`.

### `src/tokenizer.rs` — Tokenizer & Chat Formatting
- Loads Hugging Face `tokenizer.json` (both object-based BPE/WordPiece and array-based Unigram vocabularies, BPE merge ranks, SentencePiece `▁` metaspace normalization, `<0xXX>` byte fallback, and `added_tokens`).
- Formats multi-turn conversations into Gemma 4's `<start_of_turn>{role}\n{content}<end_of_turn>\n<start_of_turn>model\n` template.

### `src/model/` — Gemma 4 Architecture & KV Cache
- **`config.rs`**: Parses `Gemma4Config` (for both Gemma 4 and `EmbeddingGemma2Model` via SafeTensors `config.json` or GGUF `gemma4` / `gemma-embedding2`), resolving per-layer `head_dim`, `num_key_value_heads`, KV-sharing boundaries, bidirectional symmetric SWA, `embedding_dim`, and sliding/full RoPE parameters.
- **`text.rs`**:
  - **`KvCache`**: Allocates a `LayerKvCache` (host + optional GPU VRAM buffers `gpu_k`/`gpu_v`) only for non-sharing layers (`layers[i] = None` for KV-shared layers). Shared layers read `cache.layers[src]` directly—zero extra memory and zero copies. Supports `truncate(len)` for lossless MTP speculative rollback.
  - Supports prefill (`seq_len > 1`), single-token cached decode (`seq_len == 1`), full GPU-resident CUDA execution (`forward_cuda_core` / `forward_cuda_greedy`), sliding-window & symmetric bidirectional masking, token+projection & projection-only PLE, and Top-K MoE routing.
- **`vision.rs` & `audio.rs`**: Implement `Gemma4VisionModel`, `Gemma4AudioModel`, `ClippableLinear`, and `MultimodalEmbedder` matching both Hugging Face SafeTensors and `llama.cpp` `mmproj` GGUFs (including 4D CHW → HWC transpose for `v.patch_embd.weight`, padding-patch compaction before the ViT stack, and pre-softplus `per_dim_scale` handling for GGUF audio).
- **`mtp.rs`**: Implements `Gemma4MtpDrafter` for `gemma4-assistant` GGUF models with both CPU and GPU-resident CUDA draft steps.

### `src/server/mod.rs` — OpenAI-Compatible HTTP/1.1 Server
- Built directly on `std::net::TcpListener` with one OS thread per incoming connection and a `Mutex<Gemma4Model>` guarding model execution.
- Implements CORS preflight (`OPTIONS`), `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, and `POST /v1/embeddings` (supporting single/batched strings, multimodal content arrays, and Matryoshka `dimensions`).
- Supports both standard JSON responses (with `usage` token counts and `finish_reason`) and Server-Sent Events (`Content-Type: text/event-stream`, `data: {...}\n\n`, terminating with `data: [DONE]\n\n`).
- Parses OpenAI multimodal `content` arrays (`text`, `image_url`, and `input_audio`).

### `src/cli/mod.rs` — CLI, Chat REPL, Embeddings, and Verification Harness
- `generate`: Single-shot prompt generation with `--mmproj`, `--mtp`, `--mtp-steps`, `--image`, `--audio`, `--image-tokens`, and live token streaming.
- `embed`: Multimodal embedding extraction (`--prompt`, `--image`, `--audio`, `--image-tokens`, `--dim`, `--no-normalize`) outputting JSON.
- `chat`: Multi-turn interactive REPL maintaining conversation history and attached images/audio across turns (`/image`, `/audio`, `/reset`, `/quit`).
- `serve`: Starts the OpenAI-compatible HTTP server.
- `verify`: Deterministic numerical harness used by the cross-validation scripts to dump exact `f32` logits or hidden states for prefill, KV-cached decode, multimodal, MTP, and embedding inputs.

---

## 3. Cross-Validation Methodology

Five automated cross-validation scripts verify numerical parity against Hugging Face `transformers` and `llama.cpp` across CPU and GPU:

- `scripts/cross_validate.py` (**26 checks**): Dummy `E2B`, `E4B`, and `26B-A4B` SafeTensors checkpoints (text prefill, 4-step KV-cache decode, vision+text, audio+text, image+audio+text) — matches PyTorch `float32` within `~3e-5`.
- `scripts/cross_validate_gguf.py` (**36 checks**): `E2B`, `E4B`, and `26B-A4B` GGUFs across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K_M` vs `llama.cpp` on CPU and GPU.
- `scripts/cross_validate_mmproj.py` (**24 checks**): Quantized multimodal GGUF + `mmproj` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, using `llama.cpp`'s 4D CHW `v.patch_embd.weight` and pre-softplus `per_dim_scale`) on CPU and GPU.
- `scripts/cross_validate_mtp.py` (**20 checks**): Gemma 4 MTP speculative drafter GGUFs across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0` on CPU and GPU plus lossless greedy decode parity.
- `scripts/cross_validate_embedding.py` (**19 checks**): `EmbeddingGemma2Model` SafeTensors + GGUF `gemma-embedding2` + `mmproj` (text, vision, audio, combined, `F32`–`Q4_0`) + `gemma4 embed --dim 64` CLI Matryoshka/L2 parity.
