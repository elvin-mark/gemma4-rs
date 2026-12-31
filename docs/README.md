# `gemma4-rs` Documentation

Welcome to the technical documentation for **`gemma4-rs`**, a zero-dependency pure-Rust inference engine specialized for Google Gemma 4 (`E2B`, `E4B`, `26B-A4B`, and MTP speculative drafters) and **`google/embeddinggemma-2`**.

## Contents

1. **[Architecture Deep Dive (with Diagrams)](architecture.md)**
   - End-to-end Mermaid diagrams showing how the zero-dependency engine supports diverse **model architectures** (`E2B`, `E4B`, `26B-A4B`, `EmbeddingGemma 2`, MTP), **weight formats** (SafeTensors, GGUF, `mmproj`), and **hardware backends** (`CUDA`, `Metal`, `Vulkan`, `AVX2`/`NEON` CPU)
   - Unified `DecoderLayer`, cross-layer KV sharing, dual-storage `WeightMatrix`, CUDA Graph capture/replay, and OpenAI/`llama-server` request flow
2. **[Gemma 4 & EmbeddingGemma 2 Architectures](models.md)**
   - Detailed breakdown of `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/embeddinggemma-2`, and Gemma 4 MTP drafters
   - Complete parameter comparison table from the official Hugging Face configs
   - Exact mathematical formulations for PLE (token+projection and projection-only), cross-layer KV sharing, proportional & default RoPE, causal & symmetric bidirectional sliding/full attention, parallel Dense+MoE blocks, Vision Tower (2D axial RoPE + spatial pooling), Audio Tower (Conformer), and Matryoshka embeddings
3. **[Inference Engine Internals](engine-internals.md)**
   - End-to-end execution flow from raw text/image/audio inputs to streamed tokens or pooled embeddings
   - Zero-dependency subsystems: zero-copy `mmap` (`SharedBytes`) Safetensors & GGUF (`gemma4`, `gemma-embedding2`, `mmproj`, `gemma4-assistant`), JSON, Base64, Tokenizer, JPEG/PNG/BMP/PPM & WAV/FFT/Mel preprocessors, JSON Schema constrained decoding, OpenAI/`llama-server` HTTP/SSE server with native Gemma 4 tool calling, `reasoning_content`, and multi-turn prefix KV-cache reuse
   - Multimodal token expansion, linear `F16`/`Q8_0` KV-cache growth & chunked text/multimodal prefill, MTP speculative decoding, `gemma4 bench`, and cross-validation against Hugging Face `transformers` and `llama.cpp`
4. **[Performance Engineering](performance.md)**
   - CPU SIMD (x86_64 AVX2+FMA+F16C `Q8_0`-activation integer `vpmaddubsw`/`vpmaddwd` kernels, ARM64 NEON SIMD, persistent worker pool with `--threads` override, `F16`/`Q8_0` CPU KV cache, multi-threaded GQA)
   - NVIDIA CUDA (NVRTC) full GPU-resident decoder, CUDA Graph capture & replay, `F16`/`Q8_0` GPU KV cache, 128-bit coalesced SMEM kernels, 8-token tiled prefill, fused RoPE/KV/residual kernels, 4-byte greedy argmax, `gemma4 bench`, and Colab L4 benchmarks
   - Apple Metal unified-memory GPU backend (`Metal.framework` + embedded MSL, `F16`/`Q8_0` KV cache), Vulkan 1.1+ compute pipeline (`DEVICE_LOCAL` VRAM staging + `F16`/`Q8_0` KV cache + MoltenVK), and roadmap for further speedups
5. **[Inference Engine Performance Playbook](performance-playbook.md)**
   - Exhaustive, architecture-agnostic catalog of every performance trick implemented from `71c6fa3` to `HEAD` across CPU (`x86_64` AVX2/FMA/F16C, `aarch64` NEON/`dotprod`, lock-free `CpuPool`), CUDA, Apple Metal, Vulkan 1.1, KV cache & prefix reuse, MTP speculative decoding, multimodal preprocessing, tokenizer, sampling, constrained decoding, and HTTP serving — with a prioritized implementation checklist for porting to new inference engines
