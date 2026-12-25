# Performance Engineering

LLM inference has two distinct performance regimes:

- **Prefill (`M > 1`)**: Compute-bound matrix-matrix multiplications (`GEMM`) across all prompt and multimodal tokens.
- **Autoregressive Decode (`M == 1`)**: Memory-bandwidth-bound matrix-vector multiplications (`GEMV`) reading model weights once per generated token.

`gemma4-rs` is structured so both the **CPU** and **Vulkan GPU** backends specialize for these two regimes while minimizing overhead and memory traffic.

---

## 1. CPU Backend Optimizations (`src/backend/cpu.rs`)

### Runtime-Dispatched AVX2 + FMA + F16C Integer Quantized Kernels
On `x86_64`, `cpu.rs` uses runtime CPUID detection (`avx2`, `fma`, `f16c`) without requiring non-portable `-C target-cpu=native` flags:
- **Pre-Quantized `Q8_0` Activations + `vpmaddubsw`/`vpmaddwd` (`Q4_0 × Q8_0` and `Q8_0 × Q8_0`)**: Quantizes input activation rows once into `Q8_0` blocks and runs 4-row unrolled integer dot-product kernels (`matvec_q4_0_q8_0_avx2_f16c`, `matmul_q4_0_q8_0_avx2_f16c`, `matvec_q8_0_q8_0_avx2_f16c`, `matmul_q8_0_q8_0_avx2_f16c`) with hardware `F16C` (`_mm_cvtph_ps`) scale conversion. On Ryzen 7 5825U DDR4, this achieves **31.0 GB/s** on `Q4_0` GEMV, **35.2 GB/s** on `Q8_0` GEMV (>90% memory bandwidth), and **273–289 GFLOP/s** on multi-token GEMM.
- **Inlined `F16C` `Q4_K` & 4-Row Unrolled F32 GEMV (`matvec_nt_avx2`)**: Loads an 8-float input vector once and keeps 4 independent FMA chains in flight across dual FMA ports.
- **Multi-Threaded SIMD GQA Attention (`causal_gqa_attention`)**: Parallelizes across attention heads using AVX2 `dot_f32_avx2`.
- **Portable Scalar Fallback**: Automatically runs clean scalar Rust on architectures without AVX2/FMA/F16C.

### Persistent Worker Pool (`CpuPool`) & Dynamic Work-Stealing
- Uses a persistent global `CpuPool` (zero per-op thread spawning overhead) with atomic work-stealing chunks (`4 × threads` chunks) and a `32,768` MAC single-thread gate for small projections.
- For `m > 1` (prefill & MTP verification), each thread streams each quantized weight row once from L1/L2 cache and reuses it across 4 input rows simultaneously.

### Native Quantized Storage & Direct CPU Quantized GEMV/GEMM
- `WeightMatrix` stores GGUF quantized tensors (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) natively as compact quantized bytes on CPU (`WeightStorage::Quantized`), reducing RAM footprint and decode memory bandwidth by **2×–8×**.
- `cpu::matmul_nt_quantized` computes dot products block-by-block directly from quantized blocks (`Q8_0`, `Q4_0`, `F16`, `BF16`, and K-quants) across all CPU cores without materializing full F32 weight matrices.

### Zero-Copy `mmap` Weight Loading
- `SafeTensors` maps shard files directly into virtual memory via POSIX `mmap(PROT_READ, MAP_PRIVATE)`, avoiding redundant file-read buffer copies during model startup.

---

## 2. GPU Backends: NVIDIA CUDA (`src/backend/cuda.rs`) & Vulkan (`src/backend/vulkan.rs`)

### NVIDIA CUDA + NVRTC (Google Colab & Discrete NVIDIA GPUs)
- Dynamically loads `libcuda.so.1` and `libnvrtc.so` at runtime—zero build-time `nvcc` requirement and zero external crates.
- Detects the GPU's exact compute capability (`sm_75` T4, `sm_80` A100, `sm_89` L4, `sm_90` H100) and JIT-compiles embedded CUDA C kernels via NVRTC at startup.
- **Full GPU-Resident Decoder (`forward_cuda_core`) & GPU KV Cache**: Executes all decoder layers, RoPE, GQA attention, PLE, MoE routing/experts, `lm_head`, and logit softcapping inside a single CUDA session with zero host syncs or PCIe round-trips per layer.
- **4-Byte On-GPU Greedy Decode (`forward_cuda_greedy`)**: Runs a two-stage on-GPU `argmax` after `lm_head` + softcap, copying only a single `u32` token ID back to host per decode step.
- **Vectorized & Fused Quantized Kernels**: Allocates compressed GGML weights directly in VRAM (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`), using vectorized `float4` loads + 2-row-per-warp `Q4_0`/`Q8_0` GEMV, fused `mlp_gate_up_geglu`, batched MoE expert dispatch, GPU `vision_attn_f32`, and GPU MTP drafting.

#### Measured Throughput (Google Colab NVIDIA L4 `sm_89`, `Q4_0`, 128 tokens)
| Model | Backend | Decode Throughput |
|---|---|---|
| `gemma-4-E2B-it-Q4_0.gguf` | CUDA (L4) | **71.0 tok/s** |
| `gemma-4-E4B-it-Q4_0.gguf` | CUDA (L4) | **38.9 tok/s** |
| `gemma-4-26B-A4B-it-Q4_0.gguf` | CUDA (L4) | **41.9 tok/s** |
| `gemma-4-E2B-it-Q4_0.gguf` | CPU (12t AVX2+FMA) | **10.5 tok/s** |

### Vulkan 1.1+ Compute (`src/backend/vulkan.rs`, `shaders/`)
- Loads `libvulkan.so.1` dynamically at runtime and automatically prefers discrete GPUs over integrated GPUs.
- **`DEVICE_LOCAL` VRAM Staging**: On discrete GPUs where `DEVICE_LOCAL` VRAM is not host-visible, `create_device_buffer_bytes` stages weights via a temporary `HOST_VISIBLE` buffer + `vkCmdCopyBuffer` into full-bandwidth `DEVICE_LOCAL` VRAM (avoiding the ~256 MB PCIe BAR1 limit). On unified-memory GPUs (e.g., AMD Radeon Renoir), it writes directly with zero copy.
- **Compressed Quantized VRAM Weights (`shaders/matvec_quant.comp`)**: Uploads packed GGML quantized bytes directly to GPU VRAM and computes dot products directly from 32-bit `uint` storage buffers (zero Vulkan extension requirements).
- **Power-of-two Scratch Pool**: Input/output activation buffers are lazily allocated and reused across dispatches.
- **Specialized Compute Shaders**: `matmul.comp` (`16×16` tiled F32 GEMM), `matvec.comp` (64-thread shared-memory F32 GEMV), `matvec_quant.comp` (64-thread shared-memory quantized GEMV/GEMM), `rmsnorm.comp`, and `geglu.comp`.

---

## 3. Architectural Efficiencies in Gemma 4

`gemma4-rs` takes direct advantage of Gemma 4's built-in efficiency features:
- **Zero-Copy Cross-Layer KV Sharing**: On `E2B` (20/35 layers) and `E4B` (18/42 layers), shared layers skip `k_proj`, `v_proj`, `k_norm`, `v_norm`, and KV-cache writes entirely, reading directly from the source layer's `LayerKvCache`. This cuts KV-cache memory by **~57% on E2B** and **~43% on E4B**.
- **Sparse MoE Execution (`26B-A4B`)**: Only the `top_k_experts` (8 out of 128) selected by `Gemma4TextRouter` are evaluated per token, keeping active FLOPs at ~6.25% of total expert parameters.
- **Last-Token-Only `lm_head`**: During prefill and decode (when `all_logits = false`), only the final token's hidden state is projected against the `262,144`-row vocabulary matrix, avoiding $O(\text{seq\_len} \times V \times d)$ wasted compute on prompt tokens.
- **`attention_k_eq_v` (`26B-A4B`)**: Eliminates `v_proj` compute and weights on full-attention layers.

- **Vision Padding-Patch Compaction**: Strips `(-1, -1)` padding patches before running the ViT encoder, cutting vision attention work by up to 2–3.5× on non-square images with bit-identical output.
- **Lossless MTP Speculative Decoding**: Verifies `K + 1` tokens in a single batched pass when `--mtp` is attached.

---

## 4. Roadmap for Further Speedups

1. **CUDA `__dp4a` Integer Dot-Product GEMV + CUDA Graphs**: Quantize decode activations on-GPU to `Q8_0` for `4×` fewer instructions in `Q4_0`/`Q8_0` GEMV, and capture the decode step into a CUDA Graph to eliminate host kernel-launch overhead (~10–20% decode gain on L4/A100).
2. **Lock-Free CPU Spin Barrier & AVX-512 VNNI**: Replace condvar wakeups in `CpuPool` with short adaptive spinning and add `vpdpbusd` kernels on AVX-512 VNNI CPUs.
3. **GPU-Resident Vulkan Activation Graph**: Batch multiple Vulkan dispatches into a single command buffer submission with subgroup reductions (`GL_KHR_shader_subgroup_arithmetic`).
4. **FlashDecoding / Split-KV Long-Context Attention**: Parallelize attention across KV-cache chunks for 32K–256K context lengths.
