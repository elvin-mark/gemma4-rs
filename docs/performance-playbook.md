# Inference Engine Performance Playbook (`gemma4-rs`)

This document is an exhaustive catalog of **every performance optimization, memory-layout trick, kernel design, and engineering lesson** implemented in `gemma4-rs` from its initial commit (`71c6fa3`) through `HEAD`, across **CPU (`x86_64` AVX2/FMA/F16C, `aarch64` NEON/`dotprod`)**, **NVIDIA CUDA (NVRTC)**, **Apple Metal**, **Vulkan 1.1+**, and the **runtime/serving layer**.

It is written as a **reusable reference playbook** so you can port these techniques directly when building an inference engine for any other transformer, MoE, or multimodal architecture (e.g., Llama, Qwen, DeepSeek, Mistral, Vision/Audio models).

---

## Table of Contents

1. [Core Mental Model & Chronological Evolution](#1-core-mental-model--chronological-evolution)
2. [Memory, Weight Loading & Tensor Layout Tricks](#2-memory-weight-loading--tensor-layout-tricks)
3. [CPU Backend Optimizations (SIMD, Threading & Fusions)](#3-cpu-backend-optimizations-simd-threading--fusions)
4. [NVIDIA CUDA Backend Optimizations](#4-nvidia-cuda-backend-optimizations)
5. [Apple Metal Backend Optimizations](#5-apple-metal-backend-optimizations)
6. [Vulkan 1.1 Compute Backend Optimizations](#6-vulkan-11-compute-backend-optimizations)
7. [KV Cache Architecture & Prefix Reuse](#7-kv-cache-architecture--prefix-reuse)
8. [Speculative Decoding (MTP) & Model-Level Efficiencies](#8-speculative-decoding-mtp--model-level-efficiencies)
9. [Preprocessing, Tokenizer, Sampling, Constrained Decoding & Server](#9-preprocessing-tokenizer-sampling-constrained-decoding--server)
10. [Cross-Backend Comparison & Reusable Implementation Checklist](#10-cross-backend-comparison--reusable-implementation-checklist)

---

## 1. Core Mental Model & Chronological Evolution

LLM inference splits into **two completely different hardware regimes** plus a **control-plane regime**:

1. **Autoregressive Decode (`M == 1`) — Memory-Bandwidth & Launch-Latency Bound**:
   - Every token reads the entire active model weight set once from RAM/VRAM (`GEMV`).
   - Throughput ceiling is `effective_memory_bandwidth / active_weight_bytes_per_token`.
   - Secondary bottlenecks: kernel launch / thread-pool barrier latency (~300+ ops/token), host-device synchronization, KV-cache bandwidth at long contexts, and `lm_head` (`[vocab, hidden]`) logits transfer.
2. **Prefill & Speculative Verification (`M > 1`) — Compute & Weight-Reuse Bound**:
   - Reading each weight block once and reusing it across multiple tokens (`GEMM`) converts bandwidth-bound ops into compute-bound ops (`4×–8×` fewer weight reads).
   - Secondary bottlenecks: peak activation scratch VRAM, quadratic attention cost, and unnecessary `lm_head` evaluations on non-final tokens.
3. **Runtime, Preprocessing & Serving**:
   - Model load time/RSS, BPE tokenization, top-k/constrained sampling, multimodal preprocessing, and multi-turn prefix KV reuse.

### Evolution & Key Lessons Learned (Git History)

Understanding *why* techniques evolved in `gemma4-rs` prevents repeating dead ends in a new engine:

| Milestone (Commit) | What Changed | Key Lesson for a New Engine |
|---|---|---|
| Initial engine (`71c6fa3` → `13d33a3`) | Zero-dep CPU/Vulkan/CUDA+NVRTC, Vulkan `DEVICE_LOCAL` staging, native quantized GPU kernels | Never dequantize weights to F32 on load; stage into `DEVICE_LOCAL` VRAM to avoid the 256 MB PCIe BAR1 limit. |
| VRAM & RAM OOM fixes (`0c6cef9`, `45005b9`) | Single contiguous VRAM buffer per 3D MoE tensor; keep token/PLE embeddings quantized in RAM; drop host weight copy after GPU upload | Allocating 128 separate CUDA buffers per layer wastes multi-GB due to 2 MB virtual-memory page alignment. |
| Persistent pool & multi-warp (`90f78f7` → `8acda0a`) | Persistent CPU thread pool + AVX2 `vpmaddubsw` Q4/Q8; full GPU-resident CUDA decoder + GPU KV cache | Per-layer host↔GPU round-trips kill decode speed; move the entire decoder loop + KV cache onto the GPU. |
| CUDA quant iteration (`8d65d44` → `5ff723d` → `352bc81` → `32b2ed4`) | Tried naive `dp4a` → replaced with 128-bit `uint4` SMEM exact-F32 → removed `__syncthreads()` + `float4`/`u16` → added `Q8_1` `dp4a` (4-row/warp + cached activation quant), F16 KV, 4-warp RMSNorm, pinned DMA | `Q8_1` `dp4a` wins when activation quantization is cached across Q/K/V and gate/up, and 4 rows/warp amortize activation loads. For exact-F32 fallback, per-warp SMEM with zero `__syncthreads()` beats cross-warp barriers. |
| Prefill & MTP batching (`d31a7e7`, `daeb2ca`, `16595d2`, `2ba95ec`) | 8-token tiled `Q4_0`/`Q8_0` prefill/MTP kernels, batched on-GPU greedy argmax, 512-tok linear KV growth, 512-tok chunked prefill | Always implement small-batch weight-reusing GEMM (`m >= 2`); never grow GPU KV caches geometrically (`2×`). |
| CPU +79% breakthrough (`e22baf0`) | Physical-core sysfs detection, lock-free/futex-free `CpuPool`, fused MLP, L1-tiled greedy `lm_head` argmax (`11.9 → 21.3 tok/s`) | On memory-bound CPU GEMV, SMT hyperthreads hurt, futex wakeups dominate 320 dispatches/tok, and skipping 262K `tanh` + 1 MB logits write is a huge win. |
| Long-context KV (`87fc7ce`, `08f0d54`, `a8c41fc`, `dc8a6d2`, `718b898`, `1b9630f`) | Sliding-window ring buffer, prefix LRU + disk persistence, FlashDecoding Split-KV (all 4 backends), F16/Q8_0 KV (all 4 backends), isolated Q8_0 CUDA kernels, scratch trimming | Split-KV is mandatory above ~2K tokens to keep SMs busy; isolate Q8_0 KV kernels so F16 kernels keep low SMEM/register pressure. |
| Zero-copy `mmap` (`930e111`) | `SharedBytes` over POSIX `mmap` for all GGUF weights & embeddings | Eliminates startup read copies and cuts host RSS dramatically. |
| Full GPU-resident Metal & Vulkan (`5c56c56`, `cf330cc`, `2d1fd3e`, `a10070f`) | Single-command-buffer `MetalSession` (with 16 KB page-aligned `newBufferWithBytesNoCopy:` mmap) + `VulkanSession` + GPU-resident MTP drafters | The exact same GPU-resident session architecture (1 command buffer / 1 sync per token) translates cleanly to CUDA, Metal, and Vulkan. |
| GQA KV-Head Grouped GPU Attention (`40c0e82`+) | Zero-barrier in-register `G_TILE = 2` (`ki += 4`, 128-bit `uint4`/`half4` loads, `num_splits = 64` in CUDA Graph) on CUDA & Metal; 4-Q-head SMEM staging on Vulkan (`gqa_attn_gqa.comp`) | Never put `__syncthreads()`/`threadgroup_barrier` inside a streaming KV decode loop (on L4 at 128K, 2 barriers/token caused a 3× slowdown vs zero-barrier `ki += 4`!). Keeping 2 Q heads in registers cuts KV traffic 2× with zero in-loop barriers and preserves identical CTA count (`64 × nh/2 == 32 × nh`) across all GPUs. |

---

## 2. Memory, Weight Loading & Tensor Layout Tricks

### 2.1 Zero-Copy POSIX `mmap` & `SharedBytes`
- **Where**: `src/formats/mmap.rs` (`MmapFile`, `SharedBytes`), `src/formats/gguf.rs` (`GgufFile::tensor_shared`), `src/formats/safetensors.rs`.
- **How**: Maps weight files read-only via POSIX `mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0)`. `SharedBytes` wraps `Arc<MmapFile>` (or `Arc<[u8]>`) with `(start, end)` bounds, making `slice()` and `clone()` **O(1) zero-copy** (atomic refcount bump + offset math).
- **Why**: Eliminates copying multi-GB GGUF files into heap `Vec<u8>`s on load, dramatically reducing startup latency and resident memory (OS pages in weight blocks on demand).

### 2.2 Keeping Token & Auxiliary Embeddings Quantized in RAM
- **Where**: `src/model/text/embedding.rs` (`EmbeddingTable::{F32, Quantized}`, `lookup_scaled`).
- **How**: Keeps `embed_tokens` and `per_layer_token_embd` in their native GGML quantized byte layout (`SharedBytes` over `mmap`) and supports packed multi-subrow layouts (`sub_rows = dim / cols`). `lookup_scaled` dequantizes **only the requested token row(s)** on the fly (`O(dim)` per token).
- **Why**: Saves **~9–14 GB RAM** on large-vocabulary models (e.g., `262,144` vocab × hidden + per-layer embeddings).

### 2.3 Zero Host Duplication of GPU-Uploaded Weights
- **Where**: `src/backend/mod.rs` (`WeightMatrix::from_shared_quantized`, `from_packed_slices_inner`).
- **How**: Once quantized weights are uploaded to CUDA VRAM or Metal, host `WeightStorage::Quantized { data }` is replaced with `SharedBytes::empty()` (0 bytes retained on host). For 3D packed MoE tensors, **CUDA, Metal, and Vulkan** all drop the host quantized copy.
- **Safety invariant**: Guard any CPU fallback paths so they return an error rather than dereferencing empty host buffers when weights live exclusively on GPU.

### 2.4 Tied `embed_tokens` / `lm_head` Buffer Sharing
- **Where**: `src/model/text/embedding.rs` (`to_shared_weight_matrix`), `src/model/mod.rs`.
- **How**: When `tie_word_embeddings` is enabled (or `output.weight` is absent in GGUF), `lm_head` clones the `Arc<[f32]>` or `SharedBytes` handle from `embed_tokens` instead of duplicating the `[vocab, hidden]` matrix.

### 2.5 Single Contiguous GPU Buffer for 3D MoE Expert Tensors
- **Where**: `src/backend/mod.rs` (`from_quantized_packed_slices`, `{cuda,metal,vulkan}_packed_moe_slices`), `src/model/text/loader.rs`.
- **How**: Uploads all `num_experts` slices of `gate_up_exps` and `down_exps` into **one** contiguous GPU buffer (`Arc<CudaBuffer>` / `Arc<MetalBuffer>` / `Arc<GpuBuffer>`), storing per-expert `byte_offset = s * slice_bytes`. On CPU, uses zero-copy `SharedBytes::slice`.
- **Why**:
  1. **Eliminates 2 MB CUDA page-alignment OOM**: Allocating 128 experts × 2 tensors × 30+ layers individually triggers 2 MB virtual-memory alignment padding per allocation, wasting gigabytes of VRAM.
  2. **Enables fused MoE kernels**: Kernels index any active expert via `base_ptr + expert_id * expert_stride`, running all `top_k` experts in 2 launches (`moe_gate_up_geglu` + `moe_down_reduce`).

### 2.6 Apple Silicon Unified-Memory Zero-Copy `mmap` (`NoCopy`)
- **Where**: `src/formats/mmap.rs` (`mmap_page_aligned_range`), `src/backend/metal/mod.rs` (`create_buffer_from_shared`).
- **How**: On unified-memory Macs (`hasUnifiedMemory == true`), rounds `[start, end)` to the OS page size (`sysconf(_SC_PAGESIZE)` = 16 KB on Apple Silicon) and passes the `mmap` pointer directly to `[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:]` with `MTLResourceStorageModeShared`, keeping `SharedBytes` alive in `MetalBuffer._backing` until after `[buf release]`.
- **Why**: **0 bytes copied** and half the memory footprint on 8–16 GB Macs—the GPU reads directly from the OS file page cache.

### 2.7 GPU-Resident 1D Vectors & Small-Op CPU Thresholds
- **Where**: `src/model/text/mod.rs` (`GpuNorm`), `src/backend/mod.rs` (`rmsnorm`, `geglu`).
- **How**: 1D RMSNorm weights, router scales, and RoPE `inv_freq` are uploaded once at model load. Standalone elementwise ops (`rmsnorm`, `geglu`) run on CPU below **`65,536` elements on CUDA** and **`4,096` elements on Metal/Vulkan** when called outside a GPU-resident session, avoiding launch/transfer overhead exceeding compute time.

---

## 3. CPU Backend Optimizations (SIMD, Threading & Fusions)

### 3.1 Runtime ISA Dispatch (Portable Single Binary)
- **Where**: `src/backend/cpu/{mod.rs, avx2.rs, neon.rs, quant.rs}`.
- **How**: Uses `std::arch::is_x86_feature_detected!` (`avx2`, `fma`, `f16c`) and `std::arch::is_aarch64_feature_detected!("dotprod")` with `#[target_feature(enable = "...")]` functions, falling back cleanly to baseline SIMD or portable scalar Rust. Avoids non-portable `-C target-cpu=native` builds while hitting full hardware speed.

### 3.2 `x86_64` AVX2 + FMA + F16C Integer Quantized Kernels (`src/backend/cpu/avx2.rs`)

1. **`Q8_0` Activation Pre-Quantization (`quantize_row_q8_0_avx2`)**:
   - Quantizes input activation row(s) once into `QuantizedInputQ8 { qs: Vec<i8>, ds: Vec<f32>, bias: Vec<i32>, nb }` (32 floats/block) before dispatching across output columns.
   - Branchless `abs` via `_mm256_andnot_ps(_mm256_set1_ps(-0.0), v)`, tree-reduces `amax`, guards `amax > 0.0` against `0/0 = NaN`, rounds via `_mm256_cvtps_epi32`, **clamps strictly to `[-127, 127]`**, and packs `4×i32x8 → 1×i8x32` with `_mm256_packs_epi32` + `_mm256_permute4x64_epi64(..., 0xD8)` (twice) + `_mm256_packs_epi16` + `0xD8` to fix AVX2's in-lane packing order.
2. **Precomputed `Q4_0` Offset Bias Trick**:
   - `vpmaddubsw` takes `(unsigned u8, signed i8)`. `Q4_0` nibbles are in `[0..15]` (unsigned), representing `q - 8`.
   - During activation quantization, precompute `bias[b*8 + l] = 8 * (q[4l] + q[4l+1] + q[4l+2] + q[4l+3])` using `_mm256_maddubs_epi16(8, q)` → `_mm256_madd_epi16(..., 1)`.
   - The weight inner loop then runs `_mm256_maddubs_epi16(unsigned_nibble, signed_x)` → `_mm256_madd_epi16(..., 1)` → `_mm256_sub_epi32(..., vbias)` — **eliminating 2× `vpsignb` per block** across every output row.
3. **`Q8_0 × Q8_0` Sign-Transfer Trick & Non-Saturation Proof**:
   - Both operands are signed `i8`, but `vpmaddubsw` requires `(u8, i8)`.
   - Compute `_mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(vx, qw))`:
     - `_mm256_sign_epi8(qw, qw)` produces `|qw|` as `u8` (for `-128`, wraps to `0x80 = 128u8`, exact!).
     - `_mm256_sign_epi8(vx, qw)` transfers the sign of `qw` onto `vx` (safe from `-(-128)` overflow because `vx` is clamped to `[-127, 127]`).
     - Max pairwise `i16` sum is `128 × 127 + 128 × 127 = 32,512 <= 32,767` — **guaranteed never to saturate**.
4. **4-Column Unrolling + 4-Way Packed F16C Scale Decode (`matvec_q4_0_q8_0_avx2_f16c`, `matvec_q8_0_q8_0_avx2_f16c`)**:
   - Evaluates 4 output rows (`w0..w3`) simultaneously per block, reusing `vx`, `vbias`, and `dx` in registers across 4 `__m256` accumulators.
   - Packs 4×16-bit F16 block scales into one `u64` (`h0 | h1<<16 | h2<<32 | h3<<48`) and converts all 4 in **one F16C instruction** `_mm_cvtph_ps(_mm_cvtsi64_si128(...))`, multiplies by `dx`, and broadcasts each lane.
   - Nibble unpack matches GGML's split-half layout in 3 ops: `_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask0f)`.
   - *Measured*: **31.0 GB/s** on `Q4_0` GEMV, **35.2 GB/s** on `Q8_0` GEMV (>90% DDR4 bandwidth) on Ryzen 7 5825U.
5. **4-Row Input Tiling for `m > 1` (`matmul_q4_0_q8_0_avx2_f16c`, `matmul_q8_0_q8_0_avx2_f16c`)**:
   - Iterates weight columns outer, input rows inner (`r += 4`), loading/unpacking each weight block (and `|qw|` for `Q8_0`) **once** across 4 tokens (`273–289 GFLOP/s` on DDR4 CPU).
   - For all other quantized formats on `m > 1` (`BF16`, `F16`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_1`, `Q5_0`, `Q5_1`), dequantizes each weight row **once** into a worker-local L1 buffer `w_f32[k]` and runs 4-row unrolled `dot4_f32_avx2`.
6. **Direct FP32-Activation & Utility SIMD Kernels**:
   - **`Q4_K` (`matvec_q4_k_avx2_f16c`)**: Packs `(d, dmin)` into one `u32` for a single `_mm_cvtph_ps`; uses **algebraic min-offset factoring** — accumulates `s1 = sum(q * x)` and `xsum1 = sum(x)` separately, then applies `fmadd(s1, d*sc)` and `fmadd(xsum1, -dmin*m)` once per 32-element sub-block.
   - **`BF16` (`matvec_bf16_avx2`)**: 2-column unrolled; converts 8×BF16 → 8×F32 in 2 instructions (`_mm256_cvtepu16_epi32` + `_mm256_slli_epi32(..., 16)`).
   - **`F16` (`matvec_f16_avx2_f16c`)**: 2-column unrolled `_mm256_cvtph_ps` + FMA.
   - **`F32` (`matvec_nt_avx2`)**: 4-row unrolled FMA keeping dual FMA ports saturated.
   - **Fast `hsum256_ps`**: Uses `_mm256_extractf128_ps` + `_mm_add_ps` + `_mm_movehdup_ps` + `_mm_movehl_ps` (avoiding slow `vhaddps`).
   - **KV-Cache SIMD**: 16-wide (2×8 unrolled) `dot_f32_f16_avx2_f16c` & `dequant_f16_slice_avx2_f16c`; 8-wide `axpy_f32_f16_avx2_f16c`; block-vectorized `dot_f32_q8_0_avx2_f16c`, `axpy_f32_q8_0_avx2_f16c`, and `dequant_q8_0_slice_avx2_f16c`.

### 3.3 ARM64 / Apple Silicon NEON & `dotprod` (`src/backend/cpu/neon.rs`)
- **`dotprod` (`vdotq_s32`) Integer Quantized GEMV/GEMM**:
  - Unlike AVX2 `vpmaddubsw`, ARM64 `sdot` is natively **signed × signed** (`i8 × i8 → i32`), so **no `bias` buffer and no `vpsignb` trick are needed**.
  - `matmul_q4_0_q8_0_neon_dotprod` subtracts `vdupq_n_s8(8)` in `i8` and executes a full 32-element dot product in **2 instructions** (`2× vdotq_s32` → `vaddvq_s32`). Same for `matmul_q8_0_q8_0_neon_dotprod`.
- **Baseline NEON**:
  - `dot_f32_neon`: 2×4 (8-wide) unrolled `vfmaq_f32` with 2 accumulators + `vaddvq_f32`.
  - `matvec_bf16_neon`: 2×4 unrolled, single widening shift `vreinterpretq_f32_u32(vshll_n_u16(u, 16))`.
  - `matvec_q4_0_neon` / `matvec_q8_0_neon` & `dot_f32_q8_0_neon` / `axpy_f32_q8_0_neon`: Widens `i8x16 → i16x8 → i32x4 → f32x4` with fused `scale * d` and 4× `vfmaq_f32`.

### 3.4 Lock-Free, Futex-Free Persistent Thread Pool (`src/backend/cpu/pool.rs`)
- **Physical / Performance Core Detection (`default_cpu_threads`)**:
  - **Linux**: Reads `/sys/devices/system/cpu/cpu<N>/topology/{physical_package_id,core_id}` into a `HashSet` to count physical cores only (avoiding SMT hyperthread cache/bandwidth thrashing on GEMV).
  - **macOS (Apple Silicon)**: Probes `sysctlbyname("hw.perflevel0.physicalcpu")` first (Performance cores only, preventing barrier stalls on slow Efficiency cores), falling back to `hw.physicalcpu`.
  - Always clamps to `available_parallelism()` to respect cgroups / `taskset`. Supports explicit `--threads N` via **on-demand pool growth** up to `256` threads.
- **64-Byte Cache-Line Padding (`#[repr(align(64))] struct CachePadded<T>`)**: Isolates `gen_and_active`, `next_task`, `remaining`, `parked_workers`, and `caller_parked` on separate cache lines to eliminate false sharing.
- **Packed Generation + Active Count**: `gen_and_active = (gen << 16) | active_workers`. Inactive workers (`id >= active_workers`) never touch task state.
- **Hybrid Spin-Then-Park (`32,768` iterations)**: Both workers and caller spin with `std::hint::spin_loop()` before parking on a `Condvar`. Across ~320 back-to-back dispatches/token, this achieves **zero mutex contention and zero futex syscalls**.
- **Dekker-Style `SeqCst` Invariant**: Caller stores `gen_and_active (SeqCst)` then loads `parked_workers (SeqCst)`; worker increments `parked_workers (SeqCst)` then loads `gen_and_active (SeqCst)` (same duality for `remaining` vs `caller_parked`). Never weaken to `Acquire`/`Release` or you risk lost-wakeup deadlocks.
- **Zero-Allocation Closure Erasure + Panic Safety**: Caller participates as worker 0; `PoolWaitGuard` (constructed *before* publishing `gen_and_active`) blocks in `Drop` until `remaining == 0` so a panic never causes a stack-closure UAF; worker panics are caught with `catch_unwind` and resumed on caller.
- **Work-Stealing Chunking & MAC Thresholds**:
  - Single-threaded below **`32,768` MACs** (`65,536` for prefill attention) to avoid barrier overhead on tiny projections.
  - `4×` oversubscribed dynamic work-stealing chunks: `(threads * 4).min(n.div_ceil(16)).max(threads).min(n)` (or `div_ceil(256)` for L1-tiled argmax).
  - For small `m > 1` (`1 < m < threads`, e.g., MTP `m = 5`), parallelizes across **columns `N`** rather than rows `M` so all cores stay busy.

### 3.5 Fused CPU Kernels & Attention (`src/backend/cpu/{quant.rs, ops.rs}`)
- **Fused `mlp_gate_up_geglu_quantized`**: On `m == 1` with matching quant types, quantizes `x` once and dispatches **one** `parallel_for` over `inter`. Each worker computes `gate` and `up` in L1/L2 chunk buffers and immediately writes `act(gate) * up` — saving 1 barrier, 1 quantization, 2 full-width heap allocs, and 1 activation pass.
- **Fused L1-Tiled Greedy `lm_head` + `argmax` (`argmax_matvec_quantized`)**:
  - **Monotonic Softcap Skip**: Because `tanh(x / cap) * cap` is strictly monotonic for `cap > 0`, greedy decode skips all 262K `tanh()` calls!
  - Computes 256 logits at a time into a **1 KB stack-allocated `tile_buf = [0.0f32; 256]`** (L1-resident) and reduces `(best_val, best_idx)` in registers — eliminating the 1 MB `[vocab]` logits allocation and second memory pass. Uses `v > best_val` (NaN-safe) with lowest-index tie-breaking.
- **GQA KV-Head-Grouped, 64-Token L1-Tiled, Split-KV CPU Attention (`causal_gqa_attention_kv`)**:
  - Partitions single-token decode by `(kvh, split)` instead of query head `h`: loads/dequantizes each K and V vector **once** into `kv_tmp[head_dim]` and shares it across all `kv_groups` query heads (`4×–8×` bandwidth & dequantization cut).
  - **64-token L1 tiles (`TILE = 64`)** with tile-level online softmax (rescales `o_acc` at most once per 64 tokens; skips rescale if `exp_old == 1.0`).
  - **Zero-weight V skip**: Skips loading/dequantizing V completely if all `kv_groups` attention weights for a token are `0.0`.
  - **Split-KV FlashDecoding**: For `kv_len >= 128`, splits KV across `num_splits = num_threads.div_ceil(num_kv_heads).min((kv_len / 64).clamp(1, 32))` tasks and merges via exact log-sum-exp.
  - **Prefill path**: Uses direct fused `dot_k` / `axpy_v` (`F32`, `F16`, `Q8_0`) without intermediate dequant buffers.

> **Minor gaps noted in `gemma4-rs` to close in a new engine**: Wire ARM64 `dotprod` into `mlp_gate_up_geglu_quantized` and `argmax_matvec_quantized` (currently only `matmul_nt_quantized` uses it), and add NEON `F16` KV SIMD (`dot_f32_f16` / `dequant_f16_slice`).

---

## 4. NVIDIA CUDA Backend Optimizations

### 4.1 Zero-Dependency FFI, Exact-Arch NVRTC JIT & Stream Architecture
- **Where**: `src/backend/cuda/{ffi.rs, mod.rs, session.rs, kernels.cu}`, `src/model/text/cuda_forward.rs`.
- **Dynamic `dlopen` + Runtime NVRTC JIT**: Loads `libcuda.so.1` and `libnvrtc.so` via `dlopen` (zero `nvcc` build dependency, zero crates). Queries exact compute capability (`sm_75`, `sm_80`, `sm_89`, `sm_90`) and JIT-compiles embedded `kernels.cu` with `--gpu-architecture=compute_{major}{minor}` and `--use_fast_math`, unlocking native PTX (`dp4a.s32.s32`, `dp4a.u32.s32`, `cvt.f32.f16`, `cvt.rn.f16.f32`) on `sm_61+`.
- **Full GPU-Resident `CudaSession`**: Acquires lock + calls `cuCtxSetCurrent` **once** per forward pass; chains all layers, PLE, norms, RoPE+KV, GQA, MLP/MoE, `lm_head`, and `argmax` asynchronously on one dedicated `CUstream` using **23 pre-indexed scratch slots** (`SCRATCH_H`..`SCRATCH_ATTN_SPLIT`) with zero intermediate host syncs.
- **RAII Context Lifetime**: Every `CudaBuffer`, `CudaGraphExec`, and `CudaPinnedStaging` holds an `Arc<CudaContextHandle>` so device frees always execute with the context bound before `cuCtxDestroy_v2`.

### 4.2 CUDA Graph Capture & Replay
- **Where**: `src/model/text/cuda_forward.rs` (`forward_cuda_greedy`), `src/backend/cuda/session.rs`.
- **What is captured**: Steady-state `m == 1` greedy decode (`forward_cuda_core_launch` + `lm_head` + two-stage `argmax`) via `cuStreamBeginCapture_v2(..., THREAD_LOCAL)` → `cuGraphInstantiate_v2`, collapsing ~300+ kernel launches into **1 `cuGraphLaunch`**.
- **Key tricks that make CUDA Graphs work for autoregressive decoding**:
  1. **Dynamic GPU Position Pointer (`*d_pos`)**: Before `cuGraphLaunch`, host uploads only `inputs_embeds`, optional `token_ple`, and a 4-byte `past_len: u32` to `SCRATCH_STEP_POS` via pinned async DMA. `rmsnorm_rope_kv_*` and `gqa_attn*` dereference `*d_pos` on GPU — **no re-capture per token**.
  2. **Fixed Split-KV Grid Dimensions**: During capture, `num_splits` is fixed at **`8`** (sliding window `<= 512`) or **`32`** (full attention), so grid sizes stay constant across replays while empty splits write `m = -1e30f, l = 0.0f` and return early.
  3. **Strict Pre-Allocation & Invalidation**: Pre-allocates all scratch and KV buffers before capture; sets `capturing = true` to error if any reallocation is attempted mid-capture; invalidates the cached graph whenever `any_kv_realloc` occurs (every 512 tokens on linear KV growth) or `scratch.generation` changes; calls `invalidate_xq8()` at capture/launch boundaries so cached activations never leak across replays.

### 4.3 Quantized & Dense GEMV / GEMM Kernel Hierarchy (`kernels.cu`)
1. **`Q8_1` Activation Quantizer + Hardware `__dp4a` (Primary `m == 1` Decode on `sm_61+`)**:
   - `quantize_q8_1_f32` (4 warps/CTA, 1 warp/32-float block) packs `struct __align__(8) BlockQ8_1 { float d; float s; int qs[8]; }` (40 B/block, `s = d * sum(q)` for zero-point correction).
   - **Cross-Projection Activation Caching (`ensure_xq8`)**: Caches `(xq8_src_ptr, xq8_src_k)` in `SCRATCH_XQ8` so back-to-back projections sharing the same input (Q/K/V from `SCRATCH_NORMED`, or gate/up) quantize **once**; auto-invalidated via `invalidate_xq8_if(dst)` on writes.
   - **Adaptive Multi-Row Dispatch**:
     - `N >= 1024`: `matvec_q8_1_dp4a_4row` — **4 rows/warp × 2 warps/CTA = 8 rows/CTA** (`dot_q8_1_dp4a_4`), reading `BlockQ8_1` once across 4 weight rows (`4×` less activation traffic, higher ILP).
     - `N < 1024`: `matvec_q8_1_dp4a_1row` — **1 row/warp × 2 warps/CTA** to keep all SMs saturated on narrow projections.
   - Uses `read_u32_2b` (2× `u16` loads) for 2-byte-aligned `Q4_0`/`Q8_0` blocks; supports `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` with warp-cooperative lane mappings (e.g., `Q4_0`: 4 lanes/block with `-2.0f * xq[b].s` since `-8 / 4 = -2`; `Q4_K`/`Q5_K`: 4 groups × 8 lanes; `Q6_K`: 2 halves × 2 pairs × 8 lanes).
2. **128-Bit Coalesced SMEM-Staged Exact-F32 GEMV (`matvec_q4_0_smem`, `matvec_q8_0_smem`)**:
   - Block `(32, 4, 1)` (4 independent warps/CTA, **zero `__syncthreads()`**, only `__syncwarp()`).
   - `load_tile_coalesced` cooperatively stages 32 blocks/warp into per-warp SMEM (`sm_w[4][36]` or `[4][68]` `uint4`) via 128-bit `__ldg(uint4*)`, turning strided 18 B / 34 B accesses into coalesced 128-bit global loads; each lane then owns 1 block in SMEM + `__ldg(float4*)` activations.
3. **8-Token Tiled Weight-Reusing Batch GEMM (`m >= 2` Prefill & MTP)**:
   - `matvec_q4_0_smem_batch`, `matvec_q8_0_smem_batch`, `mlp_gate_up_geglu_q4_0_smem_batch`: Grid `(N.div_ceil(4), M.div_ceil(8), 1)`, Block `(32, 4, 1)`. Stages 32 weight blocks once into SMEM and accumulates `float sum[8]` in registers across up to 8 tokens → **`8×` weight VRAM traffic reduction**.
4. **128-Bit `uint4` Vectorized `BF16`/`F16` GEMV (`matvec_bf16_vec`, `matvec_f16_vec`)**:
   - When `m == 1`, `K % 8 == 0`, and 16 B aligned: loads 1× `uint4` (8× BF16/F16) + 2× `float4` activations per iteration (critical for large BF16/F16 projection tensors).
5. **General Fallbacks**: `matvec_quant_2row` (2 rows/warp sharing `float4` X), `matvec_quant` (all 11 GGML formats with 32-lane parallel K-quants), `matvec_f32` (`float4`), `matmul_f32` (`16×16` SMEM tiles).

### 4.4 Fused CUDA Kernels & Attention
- **`rmsnorm_rope_kv_f32` / `rmsnorm_rope_kv_q8_0`** (1 warp per `(token, head)`): Fuses per-head RMSNorm + RoPE + direct write into F32, F16 (`cvt.rn.f16.f32`), or Q8_0 KV cache (with ring-buffer modulo `pos % kv_ring_cap` and `use_k_eq_v`) — **eliminating all per-layer `DtoD` KV copies**.
- **4-Warp `float4` `rmsnorm_f32` & `rmsnorm_residual_add_f32`** (Block `128`): Vectorized `float4` loads/stores; fuses `H = (H + rmsnorm(X, W)) * out_scale` (folding `layer_scalar`) into 1 launch instead of 3.
- **Fused Dense MLP**: `mlp_gate_up_geglu_dp4a` (2 output rows = 4 weight rows/warp reading `Xq` once), `mlp_gate_up_geglu_q4_0_smem`, `mlp_gate_up_geglu_q4_0_smem_batch` (8-token tiled).
- **Fused On-GPU MoE Pipeline**: `moe_router_scale_f32` → `moe_topk_softmax_f32` (1 warp, `sm_p[256]`, deterministic tie-break) → `moe_gate_up_geglu_{dp4a,q4_0_smem,quant}` → `moe_down_reduce_{dp4a,q4_0_smem,quant}` (quantizes `[top_k * moe_inter]` once into `SCRATCH_XQ8` for `dp4a`).
- **FlashDecoding Split-KV Attention (`gqa_attn_split_f32` + `gqa_attn_reduce_f32`)**:
  - 4 warps/CTA (`Block (32, 4, 1)`), register-resident `o_reg[16]` (`head_dim <= 512`).
  - **128-bit `uint4` (8×F16) vectorized KV loads** paired with 2× `float4` Q loads.
  - For `seq_len == 1 && kv_len >= 128`, splits KV across `num_splits = (kv_len / 64).clamp(2, 64)` threadblocks per head (fixed 8/32 in CUDA Graph) and log-sum-exp merges in `gqa_attn_reduce_f32` (~0.2 ms per 1K tokens at 10K context).
  - **GQA KV-Head Grouped Split-KV (`gqa_attn_split_gqa_f32`, `gqa_attn_split_gqa_q8_0`)**: When `kv_groups >= 2` and `kv_len >= 256` (or in CUDA Graph mode on full-attention / `sliding_window > 512` layers), dispatches `grid = (num_splits, num_kv_heads * ceil(kv_groups / 2), 1)` with `block = (32, 4, 1)` where all 4 warps run `ki += 4` independently with **zero `__syncthreads()` in the KV loop**, loading each 128-bit `uint4` K/V vector once into registers for 2 query heads (`q0/o0` + `q1/o1` = 64 floats/thread, zero spilling) and reusing `sm_o[4][512]` in 2 merge passes at kernel exit. Doubling `num_splits` from `32 → 64` in CUDA Graph mode preserves the exact same total CTA count (`64 × nh/2 == 32 × nh`) on every GPU.
  - **Isolated `Q8_0` KV Kernels (`rmsnorm_rope_kv_q8_0`, `gqa_attn_q8_0`, `gqa_attn_split_q8_0`, `gqa_attn_split_gqa_q8_0`)**: Separated into their own `__global__` functions so F16/F32 kernels don't pay for `sm_q8[512]` shared memory or extra registers.
- **FlashAttention-Style Vision Attention (`vision_attn_f32`)**: Register-resident `q_reg[8]`/`o_reg[8]`, online softmax, skips `pad_mask[ki]`, zero `O(N²)` attention matrix in VRAM.

### 4.5 Pinned DMA, 4-Byte Argmax & VRAM Management
- **128 KB Pinned Host Staging (`cuMemHostAlloc`)**: Partitioned into fixed offsets for `inputs_embeds`, `token_ple`, 4 B `step_pos`, and 4 B `argmax` output — enabling true async PCIe DMA without driver bounce copies.
- **4-Byte Two-Stage On-GPU Argmax (`argmax_stage1_f32` + `argmax_stage2_f32`)**: Transfers **4 bytes** (`u32`) over PCIe instead of `262,144 × 4` (~1 MB), and skips monotonic `softcap_inplace_f32`. For MTP verification (`m = K+1`), launches `K+1` argmax pairs asynchronously and reads back `(K+1) * 4` bytes in **one** `dtoh_u32_vec`.
- **VRAM Growth & Trimming**: Linear 512-token KV growth (`ensure_kv_buf`); scratch grows power-of-two up to `16 MB` then linear `16 MB` steps, **freeing the old buffer before allocating the larger one** (after sync) to prevent 2× peak VRAM; `trim_scratch(32 MB)` reclaims temporary prefill/vision scratch.

---

## 5. Apple Metal Backend Optimizations

- **Where**: `src/backend/metal/{ffi.rs, mod.rs, session.rs, shaders.metal}`, `src/model/text/metal_forward.rs`.
- **Zero-Dependency ObjC FFI + Selector Caching + MSL JIT**: Loads `libobjc.A.dylib` + `Metal.framework` via `dlopen`, pre-caches all Objective-C `Sel` selectors in `MetalBackend`, JIT-compiles embedded `shaders.metal` into 30 upfront `MTLComputePipelineState`s, and asserts `threadExecutionWidth == 32`.
- **RAII `AutoreleasePoolGuard`**: Wraps `objc_autoreleasePoolPush`/`Pop` around every dispatch/session — **mandatory** to prevent autoreleased `MTLCommandBuffer`/`MTLComputeCommandEncoder` memory leaks over long generations.
- **Unified Memory (`MTLResourceStorageModeShared`) + Zero-Copy `mmap`**: See [§2.6](#26-apple-silicon-unified-memory-zero-copy-mmap-nocopy). CPU reads/writes scratch & KV buffers directly via `[MTLBuffer contents]` with zero staging copies.
- **Full GPU-Resident `MetalSession`**: Encodes the entire decoder stack + `lm_head` + two-stage `argmax` into **one `MTLCommandBuffer` and one `MTLComputeCommandEncoder`** (Metal implicitly orders serial dispatches in a single compute encoder without manual barriers), calling `endEncoding` + `commit` + `waitUntilCompleted` **once** per token.
- **Metal Shader Tricks (`shaders.metal`)**:
  - **Simdgroup intrinsics**: Uses 32-lane hardware `simd_sum`, `simd_max`, `simd_shuffle_down` with zero threadgroup memory for single-simdgroup ops.
  - **Fast-Math `tanh` NaN Pitfall (Critical!)**: Metal's default fast-math `tanh(x)` overflows `exp(2x)` to `NaN` for `|x| > ~20`. Always `clamp(x, -15.0f, 15.0f)` before `tanh()` in GeGLU and logit softcapping, and short-circuit SiLU `if (g < -80.0f) return 0.0f;`.
  - **Zero-Branch Vectorized `Q4_0`/`Q8_0` Decode**: `matvec_q4_0_fast` / `matvec_q8_0_fast` (`TG (32, 4, 1)` = 4 rows/TG, `float4` loads + MSL `dot()`).
  - **8-Token Tiled Batch Prefill/MTP**: `matvec_q4_0_batch`, `matvec_q8_0_batch`, `mlp_gate_up_geglu_q4_0_batch` (`Grid (N/4, M/8, 1)`, dequantizes weights once into `float4` registers across `sum[8]`).
  - **32-Lane Parallel K-Quants**: `dot_quant_simd` parallelizes all 32 simdgroup lanes across 32-element sub-blocks of `Q4_K`/`Q5_K`/`Q6_K`.
  - **`half4` Vectorized FlashDecoding Split-KV & GQA KV-Head Grouping**: `gqa_attn_f16` / `gqa_attn_split_f16` (`num_splits = (kv_len / 64).clamp(2, 32)`) loads Q as `float4` and K/V as `half4`, plus isolated `gqa_attn_q8_0` / `gqa_attn_split_q8_0` kernels. For `kv_groups >= 2 && kv_len >= 256`, `gqa_attn_split_gqa_f16` and `gqa_attn_split_gqa_q8_0` process 2 query heads in registers per simdgroup (`ki += 4`, **zero `threadgroup_barrier` in the KV loop**, `simd_broadcast_first` for Q8_0 scales) to cut KV reads by **2×** with zero barrier overhead.
  - **Fused Kernels**: `rmsnorm_residual_add_f32` (4 simdgroups, `float4`), `rmsnorm_rope_kv_{f32,q8_0}` (`sincos`, native `half` / 34 B Q8_0), fused dense MLP, fused packed-3D MoE, two-stage `argmax`, and GPU-resident MTP drafter.

---

## 6. Vulkan 1.1 Compute Backend Optimizations

- **Where**: `src/backend/vulkan/{ffi.rs, mod.rs, session.rs}`, `shaders/*.comp`, `src/model/text/vulkan_forward.rs`, `build.rs`.
- **Zero-Extension Vulkan 1.1 Portability**: Dynamically loads `libvulkan.so.1` (Linux) or MoltenVK (`libvulkan.1.dylib`/`libMoltenVK.dylib` on macOS), compiles 14 GLSL `#version 450` shaders at build time with `glslc -O --target-env=vulkan1.1`, and scores `DISCRETE_GPU > INTEGRATED_GPU > OTHER`. Requires **zero Vulkan extensions** (no `VK_KHR_8bit_storage` or `VK_KHR_16bit_storage`).
- **`DEVICE_LOCAL` VRAM Staging vs. Unified Zero-Copy**:
  - On discrete GPUs (where `DEVICE_LOCAL` is not `HOST_VISIBLE`), stages weight uploads via a temporary `HOST_VISIBLE|HOST_COHERENT` buffer + `vkCmdCopyBuffer` into pure `DEVICE_LOCAL` VRAM — **avoiding the ~256 MB PCIe BAR1 limit** on GPUs without Resizable BAR.
  - On unified-memory GPUs (iGPUs / MoltenVK), writes directly with zero copy.
- **Compressed Quantized `uint` Storage Buffers**: Stores packed GGML bytes in standard 32-bit `uint` SSBOs and unpacks via bit-shifts, `unpackHalf2x16`, and `bitfieldExtract`.
- **Interleaved Single-Buffer KV Layout**: Packs K and V interleaved in one `GpuBuffer` per layer (F16 pairs or **9-`uint` 32-bit-aligned padded Q8_0** blocks: 1 `uint` F16 scale + 8 `uint` packed `i8x4` for fast `bitfieldExtract`) so every shader fits a single universal **4-SSBO descriptor layout**.
- **Descriptor Pool Batching**: Pre-allocates a `VkDescriptorPool` (`8193` sets), lazily allocates sets in **256-set batches** cached in `session_desc_sets`, and resets `desc_cursor = 0` per session (zero per-dispatch allocations/resets in steady state).
- **2D Workgroup Dispatch (>65,535 Rows)**: Vulkan only guarantees `maxComputeWorkGroupCount[0] >= 65535` (smaller than 262K vocab). Shaders fold `row = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x` (or `z * 65535u + x` when `y = m_idx`).
- **Full GPU-Resident `VulkanSession`**: Records the entire forward pass + `lm_head` + `argmax` into **one `VkCommandBuffer`** with **one `vkQueueSubmit` + one `vkWaitForFences`**, inserting a minimal compute-to-compute `VkMemoryBarrier` (`SHADER_WRITE → SHADER_READ | SHADER_WRITE`) between dispatches.
- **Key Shader Tricks (`shaders/*.comp`)**:
  - `matvec_quant.comp` (`local_size = 64`): **64-thread (`32 lanes × 2 halves`) lane-parallel `Q4_K`/`Q5_K`/`Q6_K`**.
  - `matmul.comp`: `16×16` shared-memory tiled F32 GEMM (`tileA`/`tileB` + `fma`).
  - `rmsnorm_rope_kv.comp`: Custom **exact IEEE-754 Round-to-Nearest-Even (`f32_to_f16_rte`)** software converter handling NaN/Inf/subnormals/ties-to-even (eliminating GPU driver differences in `packHalf2x16`).
  - `gqa_attn.comp`, `gqa_attn_gqa.comp` + `gqa_attn_reduce.comp`: Register-resident `vec2 q_reg[4], o_reg[4]`, `unpackHalf2x16` / `bitfieldExtract` Q8_0 decode, FlashDecoding Split-KV (up to 32 splits), vision bidirectional support, and **GQA KV-head grouped decode (`gqa_attn_gqa.comp`)** using a Vulkan 1.1 spec-compliant `(32, 4, 1)` (128-thread) workgroup that cooperatively loads F16 or word-level Q8_0 K/V into 4 KB `sm_k`/`sm_v` shared memory across 4 query heads (cutting F16 KV traffic **4×** and Q8_0 KV traffic **8×**).
  - `moe_topk.comp` + `moe_gate_up.comp` + `moe_down_reduce.comp`: Packed-3D batched MoE with shared metadata buffer (`IDs` + `floatBitsToUint(weights)`).
  - `elementwise.comp`: Multi-mode 1D uber-shader (5 ops in 1 pipeline) reducing pipeline count; clamps `tanh` input to `[-20, 20]`.
  - `argmax.comp` (`local_size = 256`): Unified two-stage shader supporting both 4-byte greedy decode and batched MTP verification.

---

## 7. KV Cache Architecture & Prefix Reuse

### 7.1 Architectural KV Reductions
- **Cross-Layer KV Sharing** (`src/model/text/loader.rs`, `kv_cache.rs`): Shared layers skip `k_proj`, `v_proj`, `k_norm`, `v_norm`, RoPE on K, and KV writes completely, reading directly from `source_layer`'s KV buffer (**~57% KV savings on E2B**, **~43% on E4B**).
- **`attention_k_eq_v`**: Eliminates `v_proj` weights and matmul on full-attention layers by reusing pre-norm `k_raw` directly as `v_raw` (still applying parameterless `v_norm`).

### 7.2 Memory-Bounded Growth & Compression
- **Sliding-Window O(1) Circular Ring Buffer (`ring_cap = sliding_window + 512`)**: Wraps writes via `slot = (seq_len + t) % ring_cap`, capping sliding-window KV memory to O(1) at 32K–256K context.
  - **Lossless Rollback Guard (`can_truncate(new_seq_len)`)**: Verifies `need_oldest + ring_cap >= self.seq_len` (where `need_oldest = new_seq_len.saturating_sub(sliding_window)`) so prefix truncation never exposes overwritten slots.
  - **Context Guardrail (`--ctx-size`)**: Rejects requests before allocation if `past_len + add_len > max_ctx_len`.
- **Linear 512-Token Capacity Growth**: Full-attention KV buffers grow in fixed `512`-token steps (`need.max(step).div_ceil(step) * step`), avoiding `2×` geometric doubling spikes across 30+ layers.
- **`F16` & `Q8_0` KV Compression** (CPU, CUDA, Metal, Vulkan):
  - `F16` (default): **2×** smaller RAM/VRAM and attention bandwidth vs F32.
  - `Q8_0`: **3.76×** smaller than F32 (**1.88×** smaller than F16) with automatic fallback to `F16` if `head_dim % 32 != 0`.

### 7.3 Prefix KV Reuse, Exact Token Preservation, Host-RAM LRU & Disk Persistence
- **Cross-Turn / Server Prefix Reuse**: Computes longest common prefix (`LCP`, capped at `prompt.len() - 1` so at least 1 token runs for logits), truncates live KV cache via `try_truncate(common)`, and prefills only the suffix.
- **Exact Token ID Preservation (100% Chat Prefix Hit Rate)**: `src/cli/chat.rs` stores `session_tokens: Vec<u32>` and appends only newly encoded turn deltas + exact generated token IDs — never re-tokenizing prior history where BPE boundaries could shift.
- **Multimodal Prefix Hashing (`src/model/multimodal.rs`)**: Hashes each `ProcessedImage`/`ProcessedAudio` with 64-bit FNV-1a into high-bit-tagged cache keys (`0x8000_0000 | hash` image, `0xC000_0000 | hash` audio), aligns prefix matches to media boundaries (`align_prefix_to_media_boundary`), and returns `(common, skip_imgs, skip_auds)` to skip re-encoding cached media.
- **Zero-Clone Host-RAM `PrefixCacheLru` (`src/model/text/kv_cache.rs`, `src/server/mod.rs`)**:
  - Stores compact `F16`/`Q8_0` `KvSnapshot`s in host RAM.
  - **In-place prefix upgrade**: Replaces an existing slot if it is an exact match or strict prefix of the new snapshot.
  - **Zero-clone move on hit**: Uses `prefix_lru.take(best_idx)` to move the winning snapshot out without cloning hundreds of MB of KV arrays; preserves diverging live caches (`seq_len >= 16` and `live_common < cached.len() / 2`) before truncating.
- **Atomic Disk Persistence (`--kv-cache`)**: Writes binary `G4KV` snapshot with a 64-bit FNV-1a fingerprint (architecture + backend + `kv_type` + embedding weight bits) to `.kvcache.tmp` and atomically renames.

---

## 8. Speculative Decoding (MTP) & Model-Level Efficiencies

### 8.1 Lossless Multi-Token Prediction (`src/model/mtp.rs`, `src/model/generate.rs`)
1. **`K+1` Single-Pass Verification**: Drafts `K` tokens with the lightweight MTP drafter and verifies `[cur_tok, d_1, ..., d_K]` in one batched target forward pass, leveraging the 8-token tiled weight-reusing GEMM (`m = K+1`). Accepts `0..=K` tokens + 1 bonus/correction token, then rolls back KV to `base_pos + accepted + 1`.
2. **Zero-KV-Write GPU-Resident Drafter**: `Gemma4MtpDrafter` reads directly from the target model's GPU KV caches (CUDA, Metal, and Vulkan — both `F16` and `Q8_0`) without allocating or writing its own KV cache, concatenating `[emb, h_in]` on GPU.
3. **4-Byte Draft Argmax & Single-Readback Batched Verification**: Draft steps transfer 4 bytes (`u32`) on GPU; greedy verification launches `K+1` async argmax kernels and reads back `(K+1) * 4` bytes in **one** DtoH transfer (~20 B instead of ~5.2 MB of logits).

### 8.2 Model-Architecture & Multimodal Compute Reductions
- **Last-Token-Only `lm_head` (`all_logits = false`) & Hidden-Only Prefill**: Evaluates `[vocab, hidden]` `lm_head` only on the final token of a prefill (`seq_len×` speedup on `lm_head`), and skips `lm_head` completely on intermediate prefill chunks (`prefill_hidden_only`).
- **Sparse MoE Top-K Routing**: Evaluates only the `top_k` active experts per token (e.g., 8 of 128 = `6.25%` active expert FLOPs).
- **Vision Padding-Patch Compaction (`src/model/vision.rs`)**: Strips `(-1, -1)` padding patches *before* patch projection, 2D RoPE, O(`N²`) ViT attention, and pooling — bit-identical output and **2–3.5× faster** on non-square images.
- **512-Token Chunked Text & Multimodal Prefill + Scratch Trimming**: Splits long prefills into `<= 512`-token chunks while never splitting contiguous bidirectional image/audio runs (`next_prefill_chunk_end_with_ids`), and calls `backend.trim_scratch(32 MB)` immediately after `encode_image` / `encode_audio` to reclaim vision/audio VRAM.
- **Encoder-Free Unified Multimodal (12B Unified)**: Eliminates the ViT tower (direct merged `48×48×3` patch linear projection) and eliminates STFT/Mel/Conformer (raw 16 kHz waveform chunked into 640-sample frames via `O(N)` memcpy).

---

## 9. Preprocessing, Tokenizer, Sampling, Constrained Decoding & Server

### 9.1 Media Preprocessing (`src/media/`)
- **Row-Major Separable Bicubic Resize (`src/media/image/mod.rs`)**: Separates 2D resize into 1D horizontal + vertical passes (`O(H·W·k)` vs `O(H·W·k²)`), precomputes normalized horizontal filters once for all columns, iterates row-major for sequential L1/L2 cache access, and early-returns on matching dimensions.
- **Sparse HTK Mel Filterbank & Precomputed FFT (`src/media/audio.rs`)**:
  - Stores only `(k_start, non_zero_weights)` per Mel bin (turning a `128 × 257` dense matvec per frame into a tiny sparse dot product).
  - Precomputes radix-2 `FftPlan` bit-reversal pairs and `(cos, sin)` twiddle tables once for `fft_length = 512` (zero trig calls per frame).
  - Skips padded frames (`if !is_valid { continue; }`) and reuses `re`/`im`/`mag` scratch across frames (0 per-frame heap allocs).
- **Pure-Rust JPEG Fast Paths (`src/media/jpeg.rs`)**: 256-entry **8-bit fast Huffman lookup table** (O(1) decode for common symbols), 64-bit register `BitReader` refilled in bulk (`bits <= 56`), and precomputed `8×8` separable IDCT cosine basis.

### 9.2 Tokenizer (`src/tokenizer.rs`)
- **O(1) Special-Token Pre-Filter**: `special_first_byte: [bool; 256]` avoids scanning special tokens unless the current byte can start one (special tokens sorted longest-first).
- **O(N log N) Zero-Alloc BPE Encoder**: Uses an ID-keyed `HashMap<(u32, u32), (usize, u32)>` (zero string allocations during merges), a flat `Vec<Node>` arena doubly-linked list, and a `BinaryHeap<Reverse<(rank, l, r)>>` with lazy staleness checks.

### 9.3 Sampling (`src/model/generate.rs`)
- **Zero-Cost Greedy Fast Path**: When `temperature <= 0 && !has_penalties()` (unconstrained), bypasses logits download and runs on-GPU `argmax` (4 bytes).
- **Sparse Penalties**: Counts only generated tokens in a `HashMap` and mutates only `<= |generated|` logit indices (`O(|generated|)` instead of `O(V)`).
- **O(V) `top_k` Selection**: Uses `select_nth_unstable_by(k - 1, ...)` (Introselect) + `truncate(k)` **before** sorting, reducing sort cost from `O(262K log 262K)` to `O(40 log 40)`, then applies `min_p` and `top_p` on the tiny sorted slice. Uses fast 64-bit `xorshift64*` PRNG.

### 9.4 JSON Schema Constrained Decoding (`src/model/constrained/`)
- **Flat Cache-Friendly `VocabIndex`**: Packs all decoded token bytes into one contiguous `blob: Vec<u8>` + `spans` + parallel `first_byte: Vec<u8>` built once at startup.
- **Top-64 Greedy Fast Path (`pick_greedy`)**: Finds the top-64 logits in a single linear pass on the stack (`[(u32, f32); 64]`) and returns the first schema-valid candidate — avoiding a full-vocab parser pass on >99% of decode steps.
- **O(1) First-Byte Pre-Filter**: Computes `allowed_first: [bool; 256]` once per step, skipping >90% of vocab tokens before calling the parser; prunes any token with `logit <= best_val`.
- **Single-Thread `SchemaNode::Enum` / `Frame::Enum`**: Tracks all active enum variants inside **one** `ParseThread` instead of spawning `N` threads (eliminating thread explosion on large enums).
- **64-Bit Property Bitmask**: `Frame::Object` tracks `< 64` seen keys in a `u64` bitmask (O(1) bit ops), spilling to a `Vec` only at `>= 64` keys.

### 9.5 HTTP Server (`src/server/`)
- **Deferred Mutex Locking**: Keeps immutable `config`, `max_ctx_len`, `tokenizer`, `vocab_index`, and `req_counter` outside `Mutex<ServerEngine>`. Health/models/props endpoints are completely lock-free, and all HTTP parsing, JSON/schema compilation, base64, image/audio preprocessing, tokenization, and multimodal hashing run **before** acquiring the engine mutex.
- **SSE Keep-Alive & Early Disconnect Detection**: Writes `: keep-alive\n\n` every **32 silent tokens** (e.g., while buffering large tool-call payloads) to prevent proxy timeouts and abort generation immediately if the client disconnects.
- **Bounded Concurrency & Resource Caps**: Atomic `MAX_CONCURRENT_CONNECTIONS = 64` (returns 503), `64 KiB` pre-alloc cap on `Content-Length` (prevents forged-header OOM), and poison-safe mutex recovery.

---

## 10. Cross-Backend Comparison & Reusable Implementation Checklist

### 10.1 Master Backend Matrix

| Dimension | CPU (`x86_64` / `aarch64`) | NVIDIA CUDA | Apple Metal | Vulkan 1.1 |
|---|---|---|---|---|
| **Weight Storage** | `mmap` `SharedBytes` native GGML | VRAM; 1 buf/3D MoE; host dropped | `StorageModeShared` 16 KB `NoCopy` `mmap`; 1 buf/3D MoE | `DEVICE_LOCAL` staged (or unified zero-copy); compressed `uint` SSBOs |
| **Control-Plane Overhead** | Lock-free `CpuPool` (32K spin, 64 B pad, physical/P-cores) | Single stream `CudaSession` + **CUDA Graph** (`*d_pos`) | Single `MTLCommandBuffer` + single encoder (`MetalSession`) | Single `VkCommandBuffer` + 1 submit/fence (`VulkanSession`) |
| **Decode (`m=1`) Quant GEMV** | `Q8_0` act + `vpmaddubsw` (4-col, F16C×4) / ARM `vdotq_s32` | `Q8_1` `dp4a` (4-row/warp + cached act) / 128b SMEM exact-F32 | Zero-branch `float4` + `simd_sum`; 32-lane K-quants | 64-thread SMEM; 64-thread (32×2) K-quants; 2D grid >65,535 |
| **Prefill / MTP (`m>=2`)** | 4-row weight-reuse int GEMM / dequant-once + `dot4` | **8-token tiled** SMEM weight-reuse `Q4_0`/`Q8_0` + MLP | **8-token tiled** register weight-reuse `Q4_0`/`Q8_0` + MLP | Per-token quant (`16×16` tiled F32 GEMM) |
| **KV Cache & Attention** | F16/Q8_0; KV-head grouped; 64-tok L1 tile; Split-KV | F16/Q8_0; 128b `uint4` loads; Split-KV (≤64); **0-barrier 2-Q-head GQA**; isolated Q8_0 | F16/Q8_0; `half4` loads; Split-KV (≤32); **0-barrier 2-Q-head GQA**; isolated Q8_0 | Interleaved F16/padded-Q8_0; IEEE-754 RTE; Split-KV (≤32); **4-Q-head GQA grouped** |
| **Greedy Readback** | L1-tiled `argmax_matvec` (0 logits alloc, skip softcap) | 4-byte 2-stage argmax via pinned DMA (skip softcap) | 4-byte 2-stage argmax in shared RAM (skip softcap) | 4-byte 2-stage argmax (skip softcap) |

### 10.2 Prioritized Checklist for Building a New Inference Engine

When implementing a new inference engine from scratch, apply these tricks in order of ROI:

#### Tier 1 — Foundational (10×+ Impact, Do First)
- [ ] **Native quantized weight storage + zero-copy `mmap` (`SharedBytes`)**: Never expand weights or embeddings to F32 in RAM/VRAM.
- [ ] **Full GPU-resident session** (1 stream / 1 command buffer / 1 sync per token) with GPU-resident KV cache and 4-byte on-GPU two-stage `argmax`.
- [ ] **Last-token-only `lm_head`** during prefill (`all_logits = false`) and hidden-only intermediate prefill chunks.
- [ ] **Single contiguous GPU buffer per 3D MoE expert tensor** (prevents multi-GB 2 MB page-alignment OOM on CUDA).
- [ ] **Vulkan `DEVICE_LOCAL` staging** on discrete GPUs (avoids 256 MB BAR1 cap) and **Metal `newBufferWithBytesNoCopy:`** on Apple Silicon.

#### Tier 2 — Kernel & Compute Throughput (2×–5× Impact)
- [ ] **CPU**: Physical/P-core auto-detection + lock-free, cache-line-padded, spin-then-park `CpuPool` + `Q8_0`-activation integer dot kernels (`vpmaddubsw`/`vpmaddwd` with Q4 bias & Q8 sign-transfer on x86; `vdotq_s32` on ARM64) + fused `gate+up+act` MLP + L1-tiled `argmax_matvec`.
- [ ] **CUDA**: `Q8_1` + `__dp4a` multi-row GEMV with cross-projection activation caching + **CUDA Graph capture/replay** with dynamic `*d_pos` + 128-bit coalesced SMEM exact-F32 fallback (zero `__syncthreads()`) + pinned DMA staging.
- [ ] **Prefill & Speculative Verification (`m >= 2`)**: **8-token tiled weight-reusing quantized GEMM** (CUDA/Metal) and 4-row weight-reusing GEMM (CPU).
- [ ] **Kernel Fusions (All GPUs)**: Fused `rmsnorm_rope_kv` (zero DtoD KV copies), fused `rmsnorm_residual_add` (folding layer scalars), fused `mlp_gate_up_act`, fused packed-3D MoE (`moe_topk` → `moe_gate_up` → `moe_down_reduce`), and lane-parallel K-quants (`Q4_K`/`Q5_K`/`Q6_K`).

#### Tier 3 — Long Context, Memory & Serving (2×–10× at Scale)
- [ ] **F16 (default) & Q8_0 KV cache** across CPU and all GPUs (with isolated Q8_0 GPU kernels so F16 stays lean).
- [ ] **FlashDecoding Split-KV + GQA KV-Head Grouped Attention** across CPU and all GPUs (zero-barrier in-register `G_TILE = 2` with `ki += 4` and 128-bit `uint4`/`half4` loads on CUDA & Metal; 4-head SMEM staging on Vulkan; 64-token L1 tiling on CPU).
- [ ] **Linear 512-token KV growth** + **O(1) sliding-window ring buffers** + **512-token chunked prefill** + post-prefill/media `trim_scratch`.
- [ ] **Prefix KV-cache reuse** with exact token ID preservation, multimodal content hashing, zero-clone host-RAM LRU, and atomic disk persistence.
- [ ] **Speculative decoding (MTP/draft)** with GPU-resident drafter reading target KV directly and single-readback batched greedy verification.

#### Tier 4 — Polish, Runtime & Pitfalls to Avoid
- [ ] **Tokenizer/Sampling/Constrained**: O(1) `special_first_byte` + O(N log N) ID-keyed heap BPE; O(V) `select_nth_unstable_by` `top_k`; top-64 greedy constrained fast path + O(1) `allowed_first[256]` + single-thread `Frame::Enum`.
- [ ] **Server**: Defer engine mutex until after HTTP/JSON/media/tokenization; SSE keep-alive heartbeats for silent tool-call/reasoning buffering.
- [ ] **Hard-won pitfalls**:
  - Clamp `[-15, 15]` before `tanh()` in Metal fast-math shaders to prevent `NaN` overflow.
  - Drain Objective-C autorelease pools per Metal dispatch/session (`AutoreleasePoolGuard`).
  - Clamp CPU `Q8_0` activations to `[-127, 127]` (not `-128`) so `vpmaddubsw` never saturates or overflows `-(-128)`.
  - Use Dekker `SeqCst` pairs in lock-free spin-then-park thread pools.
  - Fold Vulkan grids to 2D (`y * 65535 + x`) for vocabularies > 65,535, and avoid GLSL reserved keywords like `active` as variable names in compute shaders.
  - Never put `__syncthreads()`/`threadgroup_barrier` inside a streaming KV decode loop on CUDA/Metal (per-token barriers kill throughput at 32K–128K context); use in-register `G_TILE = 2` with `ki += 4` instead. On Vulkan (where `barrier()` is already required per token without subgroup ops), keep all barriers outside per-head `is_active` tail guards.
  - Skip monotonic logit softcapping on greedy `argmax` paths.

#### Tier 5 — Next-Step Ideas Not Yet Implemented in `gemma4-rs`
1. **Expert-Grouped MoE Batching**: During `m >= 2` prefill and MTP verification on sparse MoE models, group tokens by selected expert ID so shared experts are read from VRAM once per batch instead of once per token.
2. **AVX-512 VNNI (`vpdpbusd`) / AMX**: Native 4× `i8×u8 → i32` accumulation in 512-bit registers on modern x86 CPUs.
3. **Wire ARM64 `dotprod` into CPU fused MLP & `argmax_matvec`**, and add NEON `F16` KV SIMD primitives.
