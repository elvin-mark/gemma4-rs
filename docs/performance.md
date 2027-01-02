# Performance Engineering

LLM inference has two distinct performance regimes:

- **Prefill (`M > 1`)**: Compute-bound matrix-matrix multiplications (`GEMM`) across all prompt and multimodal tokens.
- **Autoregressive Decode (`M == 1`)**: Memory-bandwidth-bound matrix-vector multiplications (`GEMV`) reading model weights once per generated token.

`gemma4-rs` is structured so the **CPU**, **CUDA**, **Apple Metal**, and **Vulkan** backends each specialize for these two regimes while minimizing launch overhead and memory traffic.

---

## 1. CPU Backend Optimizations (`src/backend/cpu/`)

### Runtime-Dispatched AVX2 + FMA + F16C Integer Quantized Kernels
On `x86_64`, `cpu/` uses runtime CPUID detection (`avx2`, `fma`, `f16c`) without requiring non-portable `-C target-cpu=native` flags:
- **Pre-Quantized `Q8_0` Activations + `vpmaddubsw`/`vpmaddwd` (`Q4_0 × Q8_0` and `Q8_0 × Q8_0`)**: Quantizes input activation rows once into `Q8_0` blocks and runs 4-row unrolled integer dot-product kernels (`matvec_q4_0_q8_0_avx2_f16c`, `matmul_q4_0_q8_0_avx2_f16c`, `matvec_q8_0_q8_0_avx2_f16c`, `matmul_q8_0_q8_0_avx2_f16c`) with hardware `F16C` (`_mm_cvtph_ps`) scale conversion. On Ryzen 7 5825U DDR4, this achieves **31.0 GB/s** on `Q4_0` GEMV, **35.2 GB/s** on `Q8_0` GEMV (>90% memory bandwidth), and **273–289 GFLOP/s** on multi-token GEMM.
- **Inlined `F16C` `Q4_K` & 4-Row Unrolled F32 GEMV (`matvec_nt_avx2`)**: Loads an 8-float input vector once and keeps 4 independent FMA chains in flight across dual FMA ports.
- **Tiled Split-KV + GQA KV-Head-Grouped SIMD Attention (`causal_gqa_attention`) & `F16`/`Q8_0` CPU KV Cache**: Stores host CPU KV caches in **`F16` by default** (`--kv-type f16`, halving RAM & memory bandwidth vs `F32`) or optional **`Q8_0`** (`--kv-type q8_0`, 3.76× smaller than `F32` / 1.88× smaller than `F16`), with `F32` also available (`--kv-type f32`). For single-token decode, loads each K/V vector once per KV head and shares it across all `kv_groups` query heads (cutting RAM bandwidth by `kv_groups`×), processes 64-token L1-resident tiles, and splits long KV histories across all CPU threads using AVX2 (`dot_f32_avx2`/`axpy_f32_avx2`) or NEON (`dot_f32_neon`/`axpy_f32_neon`).
- **ARM64 NEON SIMD (`aarch64`)**: On Apple Silicon and ARM64 Linux servers, `cpu/neon.rs` compiles native `std::arch::aarch64` NEON kernels (`dot_f32_neon`, `axpy_f32_neon`, `matvec_q4_0_neon`, `matvec_q8_0_neon`, `matvec_bf16_neon`) using `vfmaq_f32` vector FMA chains and 4-wide register accumulators.
- **Portable Scalar Fallback**: Automatically runs clean scalar Rust on architectures without AVX2/FMA/F16C or NEON.

### Lock-Free Persistent Worker Pool (`CpuPool`), Physical-Core Topology, & CPU Fusions
- **Physical-Core Auto-Detection (`default_cpu_threads`)**: Reads Linux CPU topology (`/sys/devices/system/cpu/cpu*/topology/`) to default to physical cores (e.g., 8 cores on an 8C/16T Ryzen 7 5825U), avoiding SMT hyperthread cache/bandwidth thrashing on memory-bound GEMV. Can be overridden explicitly with `--threads` (`-t`) or `GEMMA4_THREADS`.
- **Lock-Free, Futex-Free `CpuPool`**: Uses cache-line-padded (`#[repr(align(64))]`) atomics and an adaptive 32K-iteration spin window before parking so back-to-back layer matmuls (~320 dispatches/token) incur zero mutex contention and zero futex syscalls, with `4 × threads` work-stealing chunks and a `32,768` MAC single-thread gate for small projections.
- **Fused CPU `gate + up + GeGLU` MLP (`mlp_gate_up_geglu_quantized`)**: Quantizes input `x` once and evaluates `gate`, `up`, and `GeGLU`/`SiLU` in a single `parallel_for` dispatch across all layers.
- **Fused L1-Tiled Greedy `lm_head` + `argmax` (`argmax_matvec_quantized`)**: Computes `lm_head` in 256-row L1-resident tiles and reduces `argmax` in registers without allocating/writing the 1 MB `[262144]` logits buffer or evaluating 262K `tanh()` softcap calls.
- **Shared Tied Embeddings (`Arc<[f32]>` / `SharedBytes`)**: Shares a single host-RAM / `mmap` buffer between `embed_tokens` and `lm_head` when `tie_word_embeddings` is enabled.
- For `m > 1` (prefill & MTP verification), each thread streams each quantized weight row once from L1/L2 cache and reuses it across 4 input rows simultaneously.

### Native Quantized Storage & Zero-Copy `mmap` Weight Loading
- `WeightMatrix` stores GGUF quantized tensors (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) natively as compact quantized bytes on CPU (`WeightStorage::Quantized`), reducing RAM footprint and decode memory bandwidth by **2×–8×**.
- `cpu::matmul_nt_quantized` computes dot products block-by-block directly from quantized blocks (`Q8_0`, `Q4_0`, `F16`, `BF16`, and K-quants) across all CPU cores without materializing full F32 weight matrices.
- Both `SafeTensors` and `GGUF` map weight files directly into virtual memory via POSIX `mmap(PROT_READ, MAP_PRIVATE)`; GGUF weights and embeddings use zero-copy `mmap`-backed `SharedBytes` slices on CPU, avoiding redundant file-read buffer copies and cutting startup latency and RSS.

---

## 2. GPU Backends: NVIDIA CUDA, Apple Metal, & Vulkan

### NVIDIA CUDA + NVRTC (`src/backend/cuda/`)
- Dynamically loads `libcuda.so.1` and `libnvrtc.so` at runtime—zero build-time `nvcc` requirement and zero external crates.
- Detects the GPU's exact compute capability (`sm_75` T4, `sm_80` A100, `sm_89` L4, `sm_90` H100) and JIT-compiles embedded CUDA C kernels via NVRTC at startup onto a dedicated non-blocking `CUstream`.
- **Full GPU-Resident Decoder (`forward_cuda_core`) & Linear-Growth `F16`/`Q8_0` GPU KV Cache**: Executes all decoder layers, RoPE, GQA attention, PLE, MoE routing/experts, `lm_head`, and logit softcapping inside a single CUDA session with zero host syncs or PCIe round-trips per layer. Sliding-window layers use O(1) circular ring buffers, full-attention KV-cache VRAM grows in **512-token linear steps** (`F16` default or optional `--kv-type q8_0` for 1.88× lower KV VRAM on long contexts), long text and multimodal prefills are automatically processed in **512-token chunks** (`forward_cuda_prefill_only`), and GPU scratch buffers are bounded and trimmed after large prefills.
- **FlashDecoding Split-KV & GQA KV-Head Grouped Attention (`gqa_attn_split_f32`, `gqa_attn_split_gqa_f32`, `gqa_attn_split_gqa_q8_0` + `gqa_attn_reduce_f32`)**: Splits single-token decode attention across up to 64 threadblocks per head (fixed 64 grouped full / 8 sliding splits during CUDA Graph replay) with 128-bit `uint4` (8× `f16`) vectorized F16 KV loads and dedicated `Q8_0` KV kernels. On GQA layers (`kv_groups >= 2`, `kv_len >= 256` or full-attention Graph capture), processes 2 query heads per warp in registers (`ki += 4`, zero `__syncthreads()` in the KV loop) to halve long-context KV VRAM reads while preserving full SM saturation across all GPUs.
- **CUDA Graph Capture & Replay (`cuStreamBeginCapture_v2` → `cuGraphLaunch`)**: Steady-state `m == 1` greedy decode steps are captured into a reusable CUDA Graph per KV capacity, collapsing hundreds of per-layer kernel launches into a single host submission.
- **128-Bit Coalesced SMEM Exact-`f32` Kernels**: Allocates compressed GGML weights directly in VRAM (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`), using 128-bit (`uint4`) coalesced global loads + shared-memory activation staging (`matvec_q4_0_smem`, `matvec_q8_0_smem`, `matvec_bf16_vec`), fused `mlp_gate_up_geglu_q4_0_smem`, fused `moe_gate_up_geglu_q4_0_smem` & `moe_down_reduce_q4_0_smem`, fused `rmsnorm_rope_kv_f32` (eliminating per-layer `DtoD` KV copies), and fused `rmsnorm_residual_add_f32`.
- **8-Token Tiled Weight-Reusing Prefill & MTP Verification (`m >= 2`)**: `matvec_q4_0_smem_batch`, `matvec_q8_0_smem_batch`, and `mlp_gate_up_geglu_q4_0_smem_batch` stream each quantized weight block from VRAM once and accumulate across up to 8 tokens simultaneously—delivering ~5–8× faster prompt prefill and batched MTP verification.
- **4-Byte On-GPU Greedy Decode & Batched MTP (`forward_cuda_greedy` / `forward_cuda_greedy_batch_with_hidden`)**: Runs a two-stage on-GPU `argmax` after `lm_head` + softcap, copying only a single `u32` token ID (or `K+1` IDs for MTP) back to host.

#### Measured Throughput (Google Colab NVIDIA L4 `sm_89`, `Q4_0`, 128 tokens)
| Model | Backend | Decode Throughput |
|---|---|---|
| `gemma-4-E2B-it-Q4_0.gguf` | CUDA (L4) | **71.2 tok/s** |
| `gemma-4-E4B-it-Q4_0.gguf` | CUDA (L4) | **39.6 tok/s** |
| `gemma-4-26B-A4B-it-Q4_0.gguf` | CUDA (L4) | **43.8 tok/s** |
| `gemma-4-E2B-it-Q4_0.gguf` | CPU (8C Ryzen 7 5825U AVX2+FMA) | **21.3 tok/s** |

*Note on MTP on sparse MoE (`26B-A4B`)*: Lossless MTP verification is verified bit-identical (`69.2%` acceptance / `2.35 tok/verify` at `--mtp-steps 2`, `49.4%` / `2.89 tok/verify` at `--mtp-steps 4`), though sparse 128-expert MoE routers activate distinct expert sets across drafted tokens until expert-grouped MoE batching is added (see Roadmap).

*Reproduce or sweep prefill (`-p`), decode (`-n`), KV depth (`-d`), `--kv-type`, `--threads`, and `--mtp` on your own hardware using `gemma4 bench --model <SPEC> --format md|json|csv`.*

### Apple Metal (`src/backend/metal/`)
- Dynamically loads macOS `Metal.framework` and `libobjc.A.dylib` via pure-Rust `extern "C"` Objective-C runtime FFI (`objc_msgSend`)—zero Xcode build dependency and zero external crates.
- JIT-compiles embedded Metal Shading Language (MSL) compute kernels via `newLibraryWithSource:options:error:` at startup.
- **Unified Memory (`MTLResourceStorageModeShared`)**: Maps quantized GGML weights (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) directly in Apple Silicon shared CPU/GPU memory with zero staging copies, using simdgroup-reduced GEMV (`simd_sum`), lane-parallel `Q4_K`/`Q5_K`/`Q6_K` super-blocks, 8-token tiled `Q4_0`/`Q8_0` batch prefill, fused `mlp_gate_up_geglu`, batched MoE, RMSNorm, GeGLU, and GPU vision attention.
- **Full GPU-Resident Decoder (`MetalSession`)**: Encodes all decoder layers, RMSNorms, RoPE + KV writes, FlashDecoding Split-KV attention, MLP/MoE, PLE, `lm_head`, and two-stage greedy `argmax` into a single `MTLCommandBuffer` and `MTLComputeCommandEncoder` with zero intermediate CPU–GPU syncs or copies.
- **Resident GPU `F16`/`Q8_0` KV Cache & GQA KV-Head Grouped FlashDecoding (`gqa_attn_f16`, `gqa_attn_split_f16`, `gqa_attn_split_gqa_{f16,q8_0}`, `gqa_attn_reduce_f32`)**: Stores per-layer KV caches in `F16` *(default)* or `Q8_0` (`--kv-type q8_0`, linear 512-token growth + sliding-window ring buffers) and executes `half4`-vectorized Split-KV decode attention with zero-barrier in-register 2-Q-head KV-head grouping (`kv_groups >= 2 && kv_len >= 256`) in a single command buffer.

### Vulkan 1.1+ Compute (`src/backend/vulkan/`, `shaders/`)
- Loads `libvulkan.so.1` (Linux) or MoltenVK `libvulkan.1.dylib`/`libMoltenVK.dylib` (macOS) dynamically at runtime and automatically prefers discrete GPUs over integrated GPUs.
- **`DEVICE_LOCAL` VRAM Staging**: On discrete GPUs where `DEVICE_LOCAL` VRAM is not host-visible, `create_device_buffer_bytes` stages weights via a temporary `HOST_VISIBLE` buffer + `vkCmdCopyBuffer` into full-bandwidth `DEVICE_LOCAL` VRAM (avoiding the ~256 MB PCIe BAR1 limit). On unified-memory GPUs (e.g., AMD Radeon Renoir), it writes directly with zero copy.
- **Compressed Quantized VRAM Weights (`shaders/matvec_quant.comp`)**: Uploads packed GGML quantized bytes directly to GPU VRAM and computes dot products directly from 32-bit `uint` storage buffers (zero Vulkan extension requirements).
- **Power-of-two Scratch Pool**: Input/output activation buffers are lazily allocated and reused across dispatches.
- **Full GPU-Resident Decoder (`VulkanSession`)**: Encodes all decoder layers, RMSNorms, RoPE + direct F16/Q8_0 interleaved KV writes (using exact IEEE-754 RTE `f32 -> f16`), FlashDecoding Split-KV attention (including vision bidirectional attention), dense MLP, packed-3D batched MoE, PLE, `lm_head`, and two-stage greedy `argmax` into a single `VkCommandBuffer` submitted with one `vkQueueSubmit` + `vkWaitForFences`.
- **Specialized Compute Shaders**: `matmul.comp` (`16×16` tiled F32 GEMM), `matvec.comp` (64-thread shared-memory F32 GEMV), `matvec_quant.comp` (64-thread shared-memory quantized GEMV/GEMM with lane-parallel `Q4_K`/`Q5_K`/`Q6_K` and 2D workgroup dispatch for >65,535 rows), `rmsnorm.comp`, `rmsnorm_residual.comp`, `rmsnorm_rope_kv.comp`, `geglu.comp`, `elementwise.comp`, `gqa_attn.comp`, `gqa_attn_gqa.comp` (4-Q-head KV-head grouped Split-KV decode cutting F16 KV traffic 4× and Q8_0 KV traffic 8×) + `gqa_attn_reduce.comp`, `moe_topk.comp`, `moe_gate_up.comp`, `moe_down_reduce.comp`, and `argmax.comp`.

---

## 3. Architectural Efficiencies in Gemma 4

`gemma4-rs` takes direct advantage of Gemma 4's built-in efficiency features:
- **Zero-Copy Cross-Layer KV Sharing**: On `E2B` (20/35 layers) and `E4B` (18/42 layers), shared layers skip `k_proj`, `v_proj`, `k_norm`, `v_norm`, and KV-cache writes entirely, reading directly from the source layer's `LayerKvCache`. This cuts KV-cache memory by **~57% on E2B** and **~43% on E4B**.
- **Sparse MoE Execution & Hybrid CPU Offload (`26B-A4B`)**: Only the `top_k_experts` (8 out of 128) selected by `Gemma4TextRouter` are evaluated per token, keeping active FLOPs at ~6.25% of total expert parameters. Because ~90% (~22.8B) of `26B-A4B`'s parameters live in the 128 MoE experts, `--cpu-moe` (or `--n-cpu-moe N`) lets discrete **CUDA** and **Vulkan** GPUs with **4–12 GB VRAM** keep attention, dense MLP, router, KV cache, and `lm_head` in VRAM (~2–2.6 GB for full `--cpu-moe` in `Q4_0`/`Q4_K_M`) while executing only the 8 active experts per token (~0.82 GB/tok) directly on CPU from zero-copy `mmap` RAM. Only activations (~22 KB/layer/tok) cross PCIe; multi-token prefills use **expert-grouped batched CPU GEMM** so each active expert is read from RAM once per batch, and `--threads` controls the CPU MoE worker pool. (On `CUDA`, single-token CUDA Graph capture is automatically bypassed when any MoE layer is CPU-offloaded; on `Vulkan`, `VulkanSession::flush_and_reset` syncs cleanly at offloaded layers. Without `--cpu-moe`, all GPU backends run the untouched zero-sync fast path.)
- **Last-Token-Only `lm_head`**: During prefill and decode (when `all_logits = false`), only the final token's hidden state is projected against the `262,144`-row vocabulary matrix, avoiding $O(\text{seq\textunderscore{}len} \times V \times d)$ wasted compute on prompt tokens.
- **`attention_k_eq_v` (`12B`, `26B-A4B`, `31B`)**: Eliminates `v_proj` compute and weights on full-attention layers.
- **Vision Padding-Patch Compaction**: Strips `(-1, -1)` padding patches before running the ViT encoder, cutting vision attention work by up to 2–3.5× on non-square images with bit-identical output.
- **Lossless MTP Speculative Decoding**: Verifies `K + 1` tokens in a single batched pass when `--mtp` is attached.
- **Server Prefix KV-Cache Reuse**: `gemma4 serve` retains the KV cache across consecutive chat/coding-agent turns and only prefills newly appended tokens when the prompt prefix matches.

---

## 4. Roadmap for Further Speedups

1. **Expert-Grouped MoE Batching**: Group tokens by selected expert ID during multi-token prefill and MTP verification on `26B-A4B` so shared experts are read from VRAM once per batch.
2. **AVX-512 VNNI**: Add `vpdpbusd` integer quantized GEMV/GEMM kernels on AVX-512 VNNI CPUs.
