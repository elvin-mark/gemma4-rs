<p align="center">
  <img src="docs/banner.jpg" alt="gemma4-rs — Zero-Dependency Pure-Rust Multimodal Inference Engine" width="100%">
</p>

# gemma4-rs

A **zero-dependency** pure-Rust inference engine specialized for **Google Gemma 4** models and **EmbeddingGemma 2**:
- `google/gemma-4-E2B-it` (Dense + PLE + KV Sharing + Double-Wide MLP + Vision + Audio)
- `google/gemma-4-E4B-it` (Dense + PLE + KV Sharing + Vision + Audio)
- `google/gemma-4-12B-it` (Dense + `attention_k_eq_v` + Vision Bidirectional Attention + Encoder-Free Unified Vision & Raw-Waveform Audio)
- `google/gemma-4-26B-A4B-it` (Sparse MoE + Parallel Dense MLP + `attention_k_eq_v` + Vision Bidirectional Attention + Vision Standardization)
- `google/gemma-4-31B-it` (Dense 60-layer Flagship + `attention_k_eq_v` + Vision Bidirectional Attention + Vision Standardization)
- `google/embeddinggemma-2` (Bidirectional Multimodal Encoder + Symmetric SWA + Projection-Only PLE + 768-d Matryoshka Embeddings for Text, Image, and Audio)

## Architecture & Features

- **Zero external Rust crate dependencies** (`Cargo.toml` has an empty `[dependencies]` table). Everything is built from scratch in Rust:
  - JSON parser/serializer, Base64 decoder, zero-copy `mmap` **Safetensors** (`F32`/`BF16`/`F16`) and **GGUF v2/v3** (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) loaders with embedded GGUF tokenizer support (`gemma4`, `gemma-embedding2`, `clip` `mmproj`, and `gemma4-assistant` MTP)
  - HuggingFace `tokenizer.json` tokenizer & Gemma 4 chat template formatter
  - Pure-Rust **JPEG** (baseline SOF0, extended SOF1, progressive SOF2), PNG (with RFC 1951 DEFLATE/zlib), BMP, and PPM image decoder + Gemma 4 aspect-ratio-preserving bicubic resizer & patchifier (`--image-tokens 70..1120`)
  - Pure-Rust WAV PCM decoder + radix-2 FFT + HTK Mel filterbank audio feature extractor
  - **CPU backend**: Persistent worker pool (`--threads` / `GEMMA4_THREADS` override, defaulting to physical cores) with runtime-dispatched **x86_64 AVX2 + FMA + F16C** (`Q8_0`-activation integer `vpmaddubsw`/`vpmaddwd` quantized GEMV/GEMM), **ARM64 NEON** SIMD (`dot_f32`, `axpy_f32`, `Q4_0`, `Q8_0`, `BF16` kernels for Apple Silicon & ARM servers), `F16` (default) / `Q8_0` / `F32` KV cache (`--kv-type`), tiled Split-KV + GQA KV-head-grouped attention, and scalar fallback
  - **GPU backends** (`--device auto` picks `CUDA → Metal → Vulkan → CPU`, all supporting `F16` default and `--kv-type q8_0` quantized GPU KV caches):
    - **NVIDIA CUDA (NVRTC)** via dynamic `libcuda.so.1` + `libnvrtc.so` loading (works out of the box on **Google Colab T4/L4/A100/H100** with zero `nvcc` build dependency): full GPU-resident decoder on a dedicated `CUstream`, **CUDA Graph capture & replay** for `m == 1` greedy decode, **FlashDecoding Split-KV GQA attention** with 128-bit `uint4` F16 & `Q8_0` KV loads, 128-bit (`uint4`) coalesced SMEM-staged exact-`f32` `Q4_0`/`Q8_0`/`BF16` GEMV/MLP/MoE, **8-token tiled weight-reusing prefill & MTP verification** (`m >= 2`), fused `rmsnorm_rope_kv` & `rmsnorm_residual_add`, linear 512-token `F16`/`Q8_0` KV-cache growth + sliding-window ring buffers + 512-token chunked text & multimodal prefill + bounded/trimmed scratch VRAM, **hybrid CPU MoE offload** (`--cpu-moe` / `--n-cpu-moe`), GPU vision attention, GPU MTP drafter, and 4-byte on-GPU greedy `argmax`
    - **Apple Metal** (`--device metal`) via zero-dependency dynamic `Metal.framework` + `libobjc.A.dylib` loading on macOS (Apple Silicon unified memory via `MTLResourceStorageModeShared`): embedded MSL shaders JIT-compiled at startup covering all 11 GGML quant types, 8-token tiled `Q4_0`/`Q8_0` batch prefill, fused MLP, batched MoE, persistent GPU `F16`/`Q8_0` KV cache + **FlashDecoding Split-KV GQA attention** (`half4` vectorized), RMSNorm, GeGLU, and vision attention
    - **Vulkan 1.1+ Compute** via dynamic `libvulkan.so.1` (and macOS MoltenVK `libvulkan.1.dylib`/`libMoltenVK.dylib`) FFI with a **full GPU-resident single-command-buffer decoder (`VulkanSession`)**, packed 3D MoE experts, **hybrid CPU MoE offload** (`--cpu-moe` / `--n-cpu-moe`), custom GLSL → SPIR-V compute shaders (`matmul`, `matvec`, `matvec_quant`, `rmsnorm`, `rmsnorm_residual`, `rmsnorm_rope_kv`, `geglu`, `elementwise`, `gqa_attn`, `gqa_attn_reduce`, `moe_topk`, `moe_gate_up`, `moe_down_reduce`, `argmax`), persistent `F16`/`Q8_0` GPU KV cache + **FlashDecoding Split-KV GQA attention**, and `DEVICE_LOCAL` VRAM staging for discrete GPUs
- **Full Gemma 4 & EmbeddingGemma 2 fidelity**:
  - Per-Layer Embeddings (both token+projection PLE for E2B/E4B and projection-only PLE for EmbeddingGemma 2), cross-layer KV sharing, interleaved sliding-window (causal & symmetric bidirectional) & full attention, proportional & default RoPE, Q/K/V RMSNorm, `attention_k_eq_v`, double-wide MLP, Top-K MoE router & experts, `layer_scalar`, final logit softcapping, and **lossless MTP speculative decoding** (`--mtp`)
  - Full **Vision Tower** (2D axial RoPE, clippable linears, 4D CHW `mmproj` support, padding-patch compaction, spatial average pooling, optional standardization, `embed_vision`), **Audio Tower** (Conformer with 2x stride-2 Conv2d subsampling, chunked local relative-position attention, causal depthwise Conv1d, clippable linears, `embed_audio`), and **Encoder-Free Unified Multimodal Embedders** (`gemma4uv` merged `48×48×3` pixel patches + `LN → Dense → LN → +2D PosEmb → LN → RMSNorm → Linear`, `gemma4ua` raw 16 kHz waveform frames → `RMSNorm → Linear` for `gemma-4-12B-it`)
- **CLI (`generate`, `embed`, `chat`, `serve`, `bench`, `pull`, `update`, `verify`), Interactive REPL Chat, and OpenAI / `llama-server`-Compatible HTTP Server** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/props`) with full multimodal support (text, images, and audio), **sampling controls** (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`/`repeat_penalty`, `presence_penalty`, `frequency_penalty`), **structured outputs / JSON Schema constrained decoding** (`response_format`, `--json`, `--json-schema`), **coding-agent compatibility** (`pi`, `OpenCode`, Cline): native Gemma 4 tool calling, `<|think|>` / `reasoning_content` streaming, `stream_options.include_usage`, `stop` sequences, chunked HTTP request decoding, SSE keep-alive heartbeats, and **multi-turn text & multimodal prefix KV-cache reuse**.

## Project Layout

```text
.
├── .devcontainer/           # VS Code Dev Container (Rust, Vulkan, glslang, Python)
├── Dockerfile               # Multi-target production container (CPU, Vulkan GPU, NVIDIA CUDA)
├── k8s/                     # Kubernetes Kustomize manifests (base + CPU, CUDA, Vulkan overlays)
├── build.rs                 # Compiles GLSL compute shaders -> SPIR-V (glslc or glslangValidator)
├── shaders/                 # Vulkan GLSL compute shaders (matmul, matvec, matvec_quant, rmsnorm, geglu, gqa_attn, gqa_attn_reduce)
├── src/
│   ├── main.rs              # Minimal binary entrypoint
│   ├── lib.rs               # Library root
│   ├── error.rs             # Unified Error / Result
│   ├── cli/                 # CLI subcommands (generate, embed, chat REPL, serve, bench, pull, update, verify)
│   ├── formats/             # Zero-dependency JSON, Base64, zero-copy mmap Safetensors & GGUF loaders
│   ├── media/               # Pure-Rust JPEG/PNG/BMP/PPM image & WAV/FFT/Mel audio preprocessors
│   ├── backend/             # AVX2+FMA+F16C & ARM NEON CPU, NVIDIA CUDA, Apple Metal, & Vulkan GPU backends
│   ├── model/               # Gemma 4 / EmbeddingGemma 2 text, vision, audio, and MTP drafter
│   ├── server/              # OpenAI / llama-server HTTP+SSE server & native Gemma 4 tool/thinking parser
│   └── tokenizer.rs         # HuggingFace tokenizer.json & Gemma 4 chat template
├── tests/                   # Rust integration tests
├── docs/                    # Architecture, engine internals, and performance docs
└── scripts/                 # Transformers cross-validation & E2E multimodal test scripts
```

## Documentation

- [Documentation Index](docs/README.md)
- [Architecture Deep Dive (with Diagrams)](docs/architecture.md) (multi-model & multi-hardware Mermaid diagrams, unified `DecoderLayer`, `WeightMatrix`, CUDA Graphs)
- [Gemma 4 & EmbeddingGemma 2 Architectures](docs/models.md) (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`, `EmbeddingGemma 2`, & MTP details)
- [Inference Engine Internals](docs/engine-internals.md) (end-to-end pipeline & module walkthrough)
- [Performance Engineering](docs/performance.md) (AVX2+FMA+F16C & ARM NEON CPU, CUDA Graphs & coalesced SMEM, Apple Metal, Vulkan shaders, benchmarks)

## Install

Install the `gemma4` CLI with a single command (Linux & macOS, `x86_64` & `arm64`):

```bash
curl -fsSL https://raw.githubusercontent.com/elvin-mark/gemma4-rs/main/install.sh | sh
```

The installer checks for a prebuilt GitHub Release binary first and falls back to building from source (installing Rust via `rustup` if `cargo` isn't present). Since `gemma4-rs` has zero external Rust dependencies, source builds are fast and self-contained.

Custom options can be passed via environment variables or flags (with `sh -s --`):

```bash
# Install into a custom directory and force a source build
curl -fsSL https://raw.githubusercontent.com/elvin-mark/gemma4-rs/main/install.sh | sh -s -- --install-dir /usr/local/bin --from-source

# Or using environment variables
curl -fsSL https://raw.githubusercontent.com/elvin-mark/gemma4-rs/main/install.sh | GEMMA4_INSTALL_DIR="$HOME/.local/bin" GEMMA4_NO_RUSTUP=1 sh
```

### Quickstart

```bash
# Check installed version & update later
gemma4 --version
gemma4 update --check

# Pull a curated ggml-org GGUF model (+ companion mmproj if present) using a short alias
# Built-in aliases: e2b, e4b, 12b, 26b-a4b, 31b (Q4_0), embeddinggemma2 (Q8_0)
gemma4 pull e4b
# Or pull any HuggingFace GGUF repo directly
gemma4 pull <org>/<repo>:Q4_K_M

# Save defaults so you don't have to repeat --model / --device / --kv-type / --threads
export GEMMA4_MODEL=e4b
export GEMMA4_DEVICE=auto   # auto | cuda | metal | vulkan | cpu
export GEMMA4_KV_TYPE=f16   # f16 | q8_0 | f32
export GEMMA4_THREADS=8     # override CPU worker thread count (defaults to physical cores)
# Optional hybrid CPU MoE offload for 26B-A4B on 4–12 GB VRAM GPUs (CUDA / Vulkan):
# export GEMMA4_CPU_MOE=1   # keep all MoE experts in host RAM (~2–2.6 GB VRAM)
# export GEMMA4_N_CPU_MOE=18 # keep first 18 MoE layers on CPU, remaining 12 on GPU

# Start an interactive chat REPL (also accepts aliases or hf://org/repo:Q4_K_M directly)
gemma4 chat --model e4b

# Or start an OpenAI-compatible HTTP server on http://127.0.0.1:8080
gemma4 serve --port 8080
```

## Build

Requires Rust 2021 toolchain. For Vulkan GPU compute shaders, `glslc` or `glslangValidator` is used at build time (automatically falls back to CPU if unavailable).

```bash
cargo build --release
```

### macOS (Apple Silicon / Metal)

No Xcode Metal toolchain or external crates are required—`gemma4` dynamically loads `Metal.framework` and `libobjc.A.dylib` at runtime and JIT-compiles embedded MSL compute shaders onto Apple Silicon unified memory (with ARM64 NEON SIMD for CPU ops):

```bash
cargo build --release

# --device auto selects Apple Metal automatically on macOS (or pass --device metal / --device cpu)
./target/release/gemma4 generate \
  --model /path/to/gemma-4-E4B-it-Q4_0.gguf \
  --prompt "Explain how Apple Silicon unified memory helps LLM inference." \
  --device auto --max-tokens 128
```

### Google Colab (NVIDIA T4 / L4 / A100)

No `nvcc`, Vulkan ICD, or extra Rust crates are required—`gemma4` dynamically loads Colab's preinstalled `libcuda.so.1` and `libnvrtc.so` and keeps quantized GGUF weights compressed directly in GPU VRAM:

```bash
# Inside a Google Colab GPU cell:
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
!source $HOME/.cargo/env && cargo build --release

# Run quantized Gemma 4 on Colab's NVIDIA GPU (--device auto picks CUDA first):
!./target/release/gemma4 generate \
  --model /content/gemma-4-E4B-it-Q4_K_M.gguf \
  --prompt "Explain mixture of experts in 3 sentences." \
  --device cuda --max-tokens 128
```

### Docker

The multi-target [Dockerfile](Dockerfile) builds one universal binary and provides three runtime targets:
- `runtime` *(default)*: CPU + Vulkan GPU (`--device /dev/dri`)
- `cuda`: NVIDIA CUDA via NVRTC + CPU (`--gpus all`)
- `cpu`: Minimal CPU-only image (no GPU drivers)

```bash
# Build default image (CPU + Vulkan)
docker build -t gemma4-rs .

# Build NVIDIA CUDA image
docker build --target cuda -t gemma4-rs:cuda .

# Build minimal CPU-only image
docker build --target cpu -t gemma4-rs:cpu .

# Run OpenAI-compatible server on CPU
docker run --rm -p 8080:8080 -v /path/to/model:/model:ro \
  gemma4-rs:cpu serve --model /model --host 0.0.0.0 --port 8080 --device cpu

# Run with Vulkan GPU acceleration (/dev/dri)
docker run --rm --device /dev/dri -p 8080:8080 -v /path/to/model:/model:ro \
  gemma4-rs serve --model /model --host 0.0.0.0 --port 8080 --device gpu

# Run with NVIDIA CUDA acceleration (requires NVIDIA Container Toolkit)
docker run --rm --gpus all -p 8080:8080 -v /path/to/model:/model:ro \
  gemma4-rs:cuda serve --model /model --host 0.0.0.0 --port 8080 --device cuda
```

### Kubernetes

Ready-to-use Kustomize manifests for CPU, NVIDIA CUDA, and Vulkan GPU deployments are provided in [k8s/](k8s/README.md):

```bash
kubectl apply -k k8s/overlays/cpu      # CPU-only
kubectl apply -k k8s/overlays/cuda     # NVIDIA CUDA (nvidia.com/gpu: 1)
kubectl apply -k k8s/overlays/vulkan   # Vulkan GPU (/dev/dri)
```

### Dev Container

Open the repository in VS Code / Cursor and select **Reopen in Container**. The `.devcontainer` setup installs Rust (`clippy`, `rustfmt`), `glslang-tools`, Vulkan drivers (`mesa-vulkan-drivers`, `vulkan-tools`), and Python 3, forwarding `/dev/dri` and port `8080`.

## Usage

### Single-Prompt Generation (CLI)
```bash
# Text only
./target/release/gemma4 generate \
  --model /path/to/gemma-4-E2B-it \
  --prompt "Explain how Vulkan compute shaders work." \
  --device auto --max-tokens 128

# Multimodal (Image + Audio + Text)
./target/release/gemma4 generate \
  --model /path/to/gemma-4-E2B-it \
  --prompt "Describe this image and transcribe the audio." \
  --image photo.png \
  --audio clip.wav \
  --device gpu
# Multimodal with GGUF + mmproj (full precision or quantized F16/BF16/Q8/Q4)
# Optional: --image-tokens 560 (or 1120) for higher-resolution OCR
./target/release/gemma4 generate \
  --model /path/to/gemma-4-E4B-it-Q4_0.gguf \
  --mmproj /path/to/mmproj-gemma-4-E4B-it-Q8_0.gguf \
  --prompt "Describe this image and transcribe the audio." \
  --image photo.png \
  --audio clip.wav \
  --image-tokens 280 \
  --device auto

# Lossless MTP speculative decoding (works with E2B, E4B, 12B, 26B-A4B, and 31B)
./target/release/gemma4 generate \
  --model /path/to/gemma-4-E4B-it-Q4_0.gguf \
  --mtp /path/to/gemma-4-E4B-it-mtp-Q8_0.gguf \
  --mtp-steps 4 \
  --prompt "Explain how Vulkan compute shaders work." \
  --device auto --max-tokens 128

# Sampling, KV cache precision, and CPU thread controls
./target/release/gemma4 generate \
  --model e4b \
  --prompt "Write a concise haiku about Rust." \
  --temperature 0.7 --top-p 0.95 --top-k 40 --min-p 0.05 \
  --repeat-penalty 1.1 --presence-penalty 0.1 --frequency-penalty 0.1 \
  --kv-type q8_0 --threads 8 --max-tokens 128

# Run 26B-A4B on a 4–8 GB VRAM GPU (CUDA / Vulkan) by keeping MoE experts in host RAM
# (--cpu-moe offloads all 30 MoE layers to CPU; --n-cpu-moe N offloads the first N layers)
./target/release/gemma4 generate \
  --model 26b-a4b \
  --cpu-moe --kv-type q8_0 --threads 8 \
  --prompt "Explain Mixture-of-Experts routing."

./target/release/gemma4 serve \
  --model 26b-a4b \
  --n-cpu-moe 20 --threads 8 --port 8080
```

### Benchmarking (`gemma4 bench`)
```bash
# Standard prompt-prefill (pp512) and token-generation (tg128) benchmark
./target/release/gemma4 bench --model e4b --device auto

# Sweep prefill lengths, decode lengths, KV depths, and Q8_0 KV cache (Markdown, JSON, or CSV)
./target/release/gemma4 bench \
  --model /path/to/gemma-4-E4B-it-Q4_0.gguf \
  -p 128,512,2048 -n 128 -d 0,4096 -r 3 \
  --kv-type q8_0 --format md

# Benchmark MTP speculative decoding or EmbeddingGemma 2 throughput
./target/release/gemma4 bench --model e4b --mtp /path/to/gemma-4-E4B-it-mtp-Q8_0.gguf --mtp-steps 4
./target/release/gemma4 bench --model embeddinggemma2 -p 128,512 --format json
```

### Multimodal Embeddings (`google/embeddinggemma-2`)
```bash
# Image-only embedding with Matryoshka truncation to 256 dimensions
./target/release/gemma4 embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --mmproj /path/to/mmproj-embeddinggemma-2-Q8_0.gguf \
  --image photo.png \
  --dim 256 --device auto

# Audio-only or text embedding (--prompt is optional for image/audio)
./target/release/gemma4 embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --mmproj /path/to/mmproj-embeddinggemma-2-Q8_0.gguf \
  --audio clip.wav --dim 256 --device auto
```

### Interactive Chat REPL
```bash
./target/release/gemma4 chat --model /path/to/gemma-4-E2B-it --device auto
# Or with GGUF + mmproj:
./target/release/gemma4 chat \
  --model /path/to/gemma-4-E2B-it-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --device auto
```
Inside the REPL:
- `/image <path>` — attach a JPEG/PNG/BMP/PPM image to the next turn
- `/audio <path>` — attach a WAV audio file to the next turn
- `/unattach` — discard pending media attachments
- `/undo` | `/retry` — pop the last turn or regenerate the last reply
- `/system [text]` — show or update the system prompt
- `/set <key> <val>` — update sampling params (`temperature`, `top_p`, `top_k`, `min_p`, penalties) or think mode live
- `/think [on|off]` — toggle reasoning/thought display
- `/status` — show context usage, media, and params
- `/save <path>` — export transcript (`.md` or `.json`)
- `/reset` | `/clear` — clear conversation history and KV cache
- `/quit` | `/exit` — exit (run `/help` for the full list)

### OpenAI-Compatible API Server
```bash
./target/release/gemma4 serve \
  --model /path/to/gemma-4-E2B-it \
  --host 127.0.0.1 --port 8080 --device auto

# Or with GGUF + mmproj:
./target/release/gemma4 serve \
  --model /path/to/gemma-4-E2B-it-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080 --device auto
```

Supported endpoints (OpenAI & `llama-server` compatible):
- `GET /health`
- `GET /props` (`llama-server` model metadata / `n_ctx` / `modalities` probe)
- `GET /v1/models` (aliases `/models`)
- `POST /v1/completions` (streaming SSE & non-streaming, alias `/completions`)
- `POST /v1/chat/completions` (streaming SSE & non-streaming, alias `/chat/completions`):
  - Multimodal `image_url` (base64 `data:` URI) and `input_audio` (base64 WAV)
  - Native Gemma 4 **tool calling** (`tools`, `tool_choice`, `role: "tool"`, `tool_calls`, `finish_reason: "tool_calls"`)
  - Native **thinking / reasoning** (`enable_thinking`, `reasoning_effort`, `<|think|>` injection, and `reasoning_content` / `delta.reasoning_content` separation)
  - **Structured outputs** (`response_format`: `json_object` and `json_schema` with `properties`, `required`, `additionalProperties`, `enum`/`const`, `anyOf`/`oneOf`, `$ref`, and `items` constraints)
  - `role: "developer"`, `top_k`, `min_p`, `repetition_penalty` (`repeat_penalty`), `presence_penalty`, `frequency_penalty`, `stop` sequences, `stream_options.include_usage`, `Transfer-Encoding: chunked` request decoding, SSE `: keep-alive` heartbeats, and **multi-turn text & multimodal prefix KV-cache reuse**
- `POST /v1/embeddings` (text, batched strings, multimodal content arrays, and `dimensions` for Matryoshka truncation, alias `/embeddings`)

Works out of the box with coding agents such as **`pi`**, **`OpenCode`**, and **Cline** by pointing their custom OpenAI-compatible provider at `http://<host>:<port>/v1` (with `api: "openai-completions"`).

Example multimodal request:
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E2B-it",
    "stream": false,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image and audio?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "input_audio", "input_audio": {"data": "<BASE64_WAV>", "format": "wav"}}
      ]
    }]
  }'
```

## Cross-Validation & Testing

```bash
# Rust unit tests & clippy
cargo test
cargo clippy --all-targets -- -D warnings

# Generate dummy E2B, E4B, and 26B-A4B models and cross-validate CPU & GPU logits against HuggingFace transformers
python3 scripts/cross_validate.py

# Convert dummy E2B, E4B, and 26B-A4B models to GGUF (F32, F16, BF16, Q8_0, Q4_0, Q4_K_M) and cross-validate against llama.cpp
python3 scripts/cross_validate_gguf.py

# Cross-validate quantized multimodal GGUF + mmproj (F32, F16, BF16, Q8_0, Q4_0, Q4_1) on CPU & GPU
python3 scripts/cross_validate_mmproj.py

# Cross-validate Gemma 4 12B Unified (SafeTensors + GGUF + gemma4uv/gemma4ua mmproj) on CPU & GPU
python3 scripts/cross_validate_12b.py

# Cross-validate Gemma 4 31B Dense (SafeTensors + GGUF + gemma4v mmproj) on CPU & GPU
python3 scripts/cross_validate_31b.py

# Cross-validate Gemma 4 MTP speculative drafter GGUFs (F32, F16, BF16, Q8_0, Q4_0) & lossless greedy parity
python3 scripts/cross_validate_mtp.py

# Cross-validate google/embeddinggemma-2 (SafeTensors + GGUF + mmproj + CLI Matryoshka) on CPU & GPU
python3 scripts/cross_validate_embedding.py

# End-to-end multimodal tests for CLI generate, chat REPL, and OpenAI HTTP server
python3 scripts/test_e2e_multimodal.py
```
