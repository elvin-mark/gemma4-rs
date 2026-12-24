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
  Gemma4Model::forward (src/model/mod.rs)
    1. Mask multimodal placeholder IDs to pad_token_id for embed_tokens & PLE lookup
    2. Run Gemma4VisionModel + embed_vision -> scatter into <|image|> slots
    3. Run Gemma4AudioModel  + embed_audio  -> scatter into <|audio|> slots
    4. Track contiguous vision_block_ids (for 26B-A4B bidirectional sliding mask)
    5. Run Gemma4TextModel::forward with KvCache (prefill: seq_len > 1, decode: seq_len == 1)
    6. Project final hidden state(s) through lm_head + apply final_logit_softcapping
       │
       ▼
  Autoregressive Decode Loop (Gemma4Model::generate)
    Greedy (temperature == 0) or Top-K / Top-P / Temperature sampling (xorshift64*)
    Streams tokens via callback to stdout (CLI/REPL) or SSE chunks (OpenAI server)
```

---

## 2. Subsystem Walkthrough

### `src/formats/` — Zero-Dependency Parsers & Loaders
- **`json.rs`**: Full RFC 8259 recursive-descent JSON parser (including UTF-16 surrogate pairs) and compact JSON serializer used for `config.json`, `tokenizer.json`, Safetensors headers, and OpenAI HTTP requests/responses.
- **`base64.rs`**: RFC 4648 base64 decoder for OpenAI API `data:image/...;base64,...` URIs and `input_audio.data` payloads.
- **`safetensors.rs`**: Zero-copy memory-mapped (`mmap` via direct POSIX `extern "C"` FFI) loader supporting both single `model.safetensors` and sharded `model.safetensors.index.json` checkpoints. Decodes `F32`, `BF16`, and IEEE 754 `F16` (including subnormals) directly into contiguous `f32` buffers.
- **`gguf.rs`**: Zero-copy `mmap` GGUF v2/v3 parser supporting all GGUF metadata types, embedded `tokenizer.ggml.*` vocabularies, and exact GGML block dequantizers for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`. Passing any `.gguf` file to `--model` automatically loads both the Gemma 4 weights and embedded tokenizer, and passing `--mmproj <PATH>` loads companion `llama.cpp` Gemma 4 Vision (`gemma4v`) and Audio (`gemma4a`) multimodal projector GGUFs (including quantized `mmproj` weights).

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
- **`config.rs`**: Parses `Gemma4Config`, `Gemma4TextConfig`, `Gemma4VisionConfig`, and `Gemma4AudioConfig`, resolving per-layer `head_dim`, `num_key_value_heads`, KV-sharing boundaries, and sliding/full RoPE parameters.
- **`text.rs`**:
  - **`KvCache`**: Allocates a `LayerKvCache` only for non-sharing layers (`layers[i] = None` for KV-shared layers). During model loading, each KV-shared layer records `kv_source_layer: Some(src)` pointing to the last non-sharing layer of the same `layer_type`. At runtime, shared layers read `cache.layers[src]` directly—zero extra memory and zero copies.
  - Supports prefill (`seq_len > 1`) and single-token cached decode (`seq_len == 1`) with identical code paths, sliding-window masking, vision bidirectional block masking, PLE projection/gating, and Top-K MoE routing.
- **`vision.rs` & `audio.rs`**: Implement `Gemma4VisionModel`, `Gemma4AudioModel`, `ClippableLinear`, and `MultimodalEmbedder` matching `transformers/models/gemma4/modeling_gemma4.py`.

### `src/server/mod.rs` — OpenAI-Compatible HTTP/1.1 Server
- Built directly on `std::net::TcpListener` with one OS thread per incoming connection and a `Mutex<Gemma4Model>` guarding model execution.
- Implements CORS preflight (`OPTIONS`), `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions`.
- Supports both standard JSON responses (with `usage` token counts and `finish_reason`) and Server-Sent Events (`Content-Type: text/event-stream`, `data: {...}\n\n`, terminating with `data: [DONE]\n\n`).
- Parses OpenAI multimodal `content` arrays (`text`, `image_url`, and `input_audio`).

### `src/cli/mod.rs` — CLI, Chat REPL, and Verification Harness
- `generate`: Single-shot prompt generation with repeatable `--image` and `--audio` flags and live token streaming.
- `chat`: Multi-turn interactive REPL maintaining conversation history and attached images/audio across turns (`/image`, `/audio`, `/reset`, `/quit`).
- `serve`: Starts the OpenAI-compatible HTTP server.
- `verify`: Deterministic numerical harness used by `scripts/cross_validate.py` to dump exact `f32` logits for prefill, multi-step KV-cached decode, and multimodal inputs.

---

## 3. Cross-Validation Methodology

`scripts/cross_validate.py` constructs small dummy checkpoints with the exact architectural topology of all three Gemma 4 models (`dummy_gemma4_e2b`, `dummy_gemma4_e4b`, `dummy_gemma4_26b_a4b`), randomizes unit-initialized parameters and buffers (`layer_scalar`, `std_bias`, `std_scale`, `per_dim_scale`, `router.scale`, `per_expert_scale`, and finite linear clip bounds) so no code path reduces to an identity no-op, saves them via `save_pretrained(..., safe_serialization=True)`, and compares `gemma4 verify` logits on **both CPU and Vulkan GPU** against PyTorch `Gemma4ForConditionalGeneration` in `float32`:

- All 26 checks (text prefill, 4-step KV-cache decode, vision+text, audio+text, and combined image+audio+text) match Hugging Face `transformers` within `2.7e-5` max absolute error (typical `~1e-6` to `~1e-5`).
