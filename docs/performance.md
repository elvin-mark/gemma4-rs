# Performance Engineering

LLM inference has two distinct performance regimes:

- **Prefill (`M > 1`)**: Compute-bound matrix-matrix multiplications (`GEMM`) across all prompt and multimodal tokens.
- **Autoregressive Decode (`M == 1`)**: Memory-bandwidth-bound matrix-vector multiplications (`GEMV`) reading model weights once per generated token.

`gemma4-rs` is structured so both the **CPU** and **Vulkan GPU** backends specialize for these two regimes while minimizing overhead and memory traffic.

---

## 1. CPU Backend Optimizations (`src/backend/cpu.rs`)

### Runtime-Dispatched AVX2 + FMA 4-Row Unrolled Kernel
On `x86_64`, `cpu.rs` uses `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` to dispatch to `#[target_feature(enable = "avx2,fma")]` kernels without requiring non-portable compile-time `-C target-cpu=native` flags:
- **4-Row Unrolled GEMV (`matvec_nt_avx2`)**: Loads an 8-float input vector `x[i..i+8]` into a single YMM register once and executes 4 independent `_mm256_fmadd_ps` accumulations against 4 weight rows (`w0..w3`) in parallel.
  - Cuts input-vector loads by **4×**.
  - Hides the 4–5 cycle FMA latency by keeping 4 independent dependency chains in flight across dual FMA execution ports.
- **SIMD Attention Dot Product (`dot_f32_avx2`)**: Accelerates Q·Kᵀ inner products during both prefill and long-context decode.
- **Portable Scalar Fallback**: Automatically runs clean scalar Rust on architectures without AVX2/FMA.

### Adaptive Multi-Threading (`std::thread::scope`)
- Uses `std::thread::scope` with zero external thread-pool crates and zero heap-allocated `Arc` clones for slices.
- **Work-threshold gating**: Matrices with fewer than `32,768` MACs execute single-threaded to avoid thread-synchronization latency on small projections (e.g., routers or small vision/audio layers).
- **Prefill vs. Decode Partitioning**:
  - When `M >= num_threads` (prefill), threads split along the **token rows `M`** so each thread writes contiguous output rows with no false sharing.
  - When `M == 1` (decode), threads split along the **output feature rows `N`** so every core streams a disjoint slice of the weight matrix simultaneously, saturating memory bandwidth.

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
- Allocates weights directly in GPU VRAM (`cuMemAlloc_v2`) in compressed GGML quantized formats (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`), including all 128 MoE experts in `26B-A4B`, so `E2B` Q4 (~1.5 GB), `E4B` Q4 (~2.8 GB), and `26B-A4B` Q4 (~15 GB) fit on a single Colab T4 (16 GB) or L4 (24 GB).
- Uses 32-thread warp-shuffle (`__shfl_down_sync`) reductions in `matvec_quant`, `matvec_f32`, and `rmsnorm_f32`, plus `16×16` shared-memory tiled GEMM in `matmul_f32`.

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

---

## 4. Roadmap for Further Speedups

The current engine runs full `f32` compute to guarantee bit-accurate cross-validation against PyTorch `float32`. For running full-scale `E2B`, `E4B`, and `26B-A4B` weights at maximum tokens/sec, the architecture is cleanly decoupled at `Backend` / `WeightMatrix` to support:

1. **Native BF16 / F16 & Weight-Only Quantization (INT8 / Q4_K)** inside `WeightMatrix`: Cuts memory bandwidth (the primary decode bottleneck) by **2× (BF16/F16)** to **4–8× (INT8/INT4)** on both CPU (AVX2/AVX-512/NEON) and Vulkan (`VK_KHR_shader_float16_int8` / `GL_EXT_shader_16bit_storage`).
2. **GPU-Resident Activation Graph**: Keep layer-to-layer activations on GPU (`DeviceTensor`) and batch multiple dispatches into a single Vulkan command buffer submission per layer, eliminating per-op fence waits and host transfers.
3. **Fused FlashAttention / Paged KV-Cache Shader**: Move scaled dot-product attention, RoPE, and KV-cache updates onto Vulkan compute shaders for long-context (128K–256K) workloads.
4. **Subgroup Reductions (`GL_KHR_shader_subgroup_arithmetic`)**: Replace shared-memory tree reductions in `matvec.comp` and `rmsnorm.comp` with single-instruction warp/wavefront `subgroupAdd` reductions.
5. **Grouped Batched MoE GEMM**: Batch tokens routed to the same expert during prefill into a single tiled `matmul.comp` dispatch instead of per-token GEMVs.
