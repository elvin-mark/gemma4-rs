# `gemma4-rs` Documentation

Welcome to the technical documentation for **`gemma4-rs`**, a zero-dependency pure-Rust inference engine specialized for Google Gemma 4 (`E2B`, `E4B`, and `26B-A4B`).

## Contents

1. **[Gemma 4 Model Architectures](models.md)**
   - Detailed breakdown of `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, and `google/gemma-4-26B-A4B-it`
   - Complete parameter comparison table from the official Hugging Face configs
   - Exact mathematical formulations for PLE, cross-layer KV sharing, proportional RoPE, sliding/full attention, parallel Dense+MoE blocks, Vision Tower (2D axial RoPE + spatial pooling), and Audio Tower (Conformer)
2. **[Inference Engine Internals](engine-internals.md)**
   - End-to-end execution flow from raw text/image/audio inputs to streamed tokens
   - Zero-dependency subsystems: `mmap` Safetensors, JSON, Base64, Tokenizer, PNG/BMP/PPM & WAV/FFT/Mel preprocessors, OpenAI HTTP/SSE server
   - Multimodal token expansion, KV-cache layout, and cross-validation against Hugging Face `transformers`
3. **[Performance Engineering](performance.md)**
   - CPU SIMD (AVX2+FMA 4-row unrolled kernels + `std::thread::scope` M/N parallelization)
   - Vulkan 1.1+ GPU compute pipeline (resident weight buffers, tiled GEMM vs shared-memory GEMV, fused shaders)
   - Architectural efficiencies (zero-copy KV sharing, sparse MoE dispatch, last-token LM head) and roadmap for further speedups
