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

## 2. Vulkan GPU Backend Optimizations (`src/backend/vulkan.rs`, `shaders/`)

### Zero-Dependency Dynamic Vulkan Loading
- Loads `libvulkan.so.1` dynamically at runtime via `dlopen`/`dlsym`, so a single binary works across AMD (RADV), NVIDIA, Intel (ANV), and CPU-only machines (clean fallback when Vulkan is absent).
- Automatically scores physical devices (`DISCRETE_GPU > INTEGRATED_GPU > other`) and selects a compute-capable queue family.

### Resident Weight Buffers & Reusable Scratch Pool
- **`WeightMatrix`**: Every linear projection weight is uploaded into a persistent Vulkan storage buffer **once** at model load time (`WeightMatrix::new`). During inference, weights are never re-uploaded over PCIe/host memory.
- **Power-of-two Scratch Pool**: Input/output activation buffers (`a`, `b`, `c`) are lazily allocated and grown in powers of two inside `VulkanBackend`, avoiding per-op `vkAllocateMemory` / `vkFreeMemory` calls (which are slow and capped by driver `maxMemoryAllocationCount`).
- **Unified Memory / Host-Coherent Mapping**: Buffers are persistently mapped (`HOST_VISIBLE | HOST_COHERENT`), enabling zero-copy CPU/GPU sharing on integrated GPUs (such as AMD Radeon Renoir) and direct writes on resizable-BAR discrete GPUs.

### Specialized Compute Shaders (`shaders/*.comp`)
Compiled to optimized SPIR-V (`-O --target-env=vulkan1.1`) at build time via `glslc` or `glslangValidator`:
- **`matmul.comp` (Prefill, `M > 1`)**: `16×16` shared-memory tiled GEMM (`tileA[16][16]`, `tileB[16][16]`) using `fma()`. Reduces global memory reads by up to **16×** compared to naive matmul.
- **`matvec.comp` (Decode, `M == 1`)**: Launches 1 workgroup of 64 threads per output row; threads stride across `K` in coalesced reads and perform a tree reduction in `shared float sdata[64]`. Ideal for memory-bandwidth-bound token generation.
- **`rmsnorm.comp`**: Fused single-pass row-wise sum-of-squares reduction in shared memory + `inversesqrt` + optional scale multiplication.
- **`geglu.comp`**: Fused `gelu_pytorch_tanh(gate) * up` and `silu(gate) * up` elementwise kernel.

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
