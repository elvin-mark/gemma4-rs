# Architecture Deep Dive: Multi-Model & Multi-Hardware Design

`gemma4-rs` is a **zero-dependency** pure-Rust inference engine built to run six distinct Google Gemma 4–family architectures (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`, and `EmbeddingGemma 2`) plus optional **MTP speculative drafters** across four compute backends (**NVIDIA CUDA**, **Apple Metal**, **Vulkan 1.1+**, and **multi-threaded x86_64 AVX2 / ARM64 NEON CPU**)—all without a single external crate in `Cargo.toml`.

This document explains *how* the codebase stays unified and minimal while supporting that diversity of **model architectures**, **weight formats**, **modalities**, and **hardware backends**.

---

## 1. High-Level System Architecture

Every subsystem is implemented directly in `src/` on top of Rust's standard library and runtime dynamic linking (`dlopen` / `extern "C"` FFI) for GPU drivers.

```mermaid
flowchart TB
    subgraph Entry["Entrypoints"]
        CLI["src/cli/<br/>generate · embed · chat · serve · bench · pull · update · verify"]
        SRV["src/server/<br/>OpenAI / llama-server HTTP+SSE"]
        TOOLS["src/server/gemma4_tools.rs<br/>tool calls &lt;|think|&gt; parser"]
        SRV --- TOOLS
    end

    subgraph Pre["Input Preprocessing (Pure Rust)"]
        TOK["src/tokenizer.rs<br/>BPE / Unigram / SentencePiece"]
        IMG["src/media/image/ &amp; jpeg.rs<br/>JPEG · PNG (DEFLATE) · BMP · PPM → bicubic patchify"]
        AUD["src/media/audio.rs<br/>WAV → 512-pt FFT → 128-bin HTK Mel"]
    end

    subgraph Load["Format Loaders (Zero-Copy mmap / SharedBytes)"]
        JSON["src/formats/json.rs<br/>&amp; base64.rs"]
        ST["src/formats/safetensors.rs<br/>F32 · BF16 · F16 (single/sharded)"]
        GGUF["src/formats/gguf.rs<br/>v2/v3 · 11 GGML types · mmproj · MTP"]
    end

    subgraph Model["Unified Model Layer (src/model/)"]
        CFG["config.rs → Gemma4Config"]
        TOP["mod.rs → Gemma4Model"]
        TXT["text/ → Gemma4TextModel, KvCache, EmbeddingTable"]
        GEN["generate.rs &amp; constrained/<br/>Sampling · Penalties · JSON Schema"]
        VIS["vision.rs → Gemma4VisionModel"]
        AU["audio.rs → Gemma4AudioModel"]
        MM["multimodal.rs → Unified Vision/Audio (12B)"]
        MTP["mtp.rs → Gemma4MtpDrafter"]
        CFG --> TOP
        TOP --> TXT
        TOP --> GEN
        TOP --> VIS
        TOP --> AU
        TOP --> MM
        TOP --> MTP
    end

    subgraph HW["Hardware Abstraction Layer (src/backend/)"]
        BM["mod.rs → Backend &amp; WeightMatrix"]
        CU["cuda/<br/>NVRTC + CudaSession + CUDA Graphs"]
        MT["metal/<br/>Metal.framework + MSL + MetalSession"]
        VK["vulkan/<br/>GLSL → SPIR-V + VulkanSession"]
        CPU["cpu/<br/>AVX2+FMA / NEON pool"]
        BM --> CU
        BM --> MT
        BM --> VK
        BM --> CPU
    end

    Entry --> Pre
    Pre --> TOP
    Load --> CFG
    Load --> Model
    Model --> BM
```

### Design Principle: Normalize Early, Specialize Late
Instead of maintaining separate inference pipelines for each model variant or file format:
1. **Format differences** (Hugging Face `SafeTensors` vs. `llama.cpp` `GGUF` + companion `mmproj`) are normalized once during loading into a single `Gemma4Config` and a single `Gemma4Model`.
2. **Model architecture differences** (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`, `EmbeddingGemma 2`) are expressed as clean config flags and optional sub-blocks inside a single `DecoderLayer` struct in `src/model/text/mod.rs`.
3. **Hardware differences** (`CUDA`, `Metal`, `Vulkan`, `CPU`) are isolated behind `Backend` and `WeightMatrix` in `src/backend/mod.rs`, with dedicated GPU-resident single-stream / single-command-buffer fast paths across **CUDA (`CudaSession` + CUDA Graphs)**, **Apple Metal (`MetalSession`)**, and **Vulkan (`VulkanSession`)** for maximum decode throughput.

---

## 2. Unified Loading Pipeline (Formats & Companion Models)

`Gemma4Model::load_with_mmproj` (`src/model/mod.rs`) inspects the input path and dispatches to either SafeTensors or GGUF loading while keeping tensor weights quantized natively in RAM or GPU VRAM.

```mermaid
flowchart LR
    IN["--model &lt;PATH&gt;"] --> CHK{"Extension<br/>.gguf?"}

    CHK -- "No (HF dir)" --> ST_CFG["config.json →<br/>Gemma4Config::from_dir"]
    ST_CFG --> ST_MMAP["SafeTensors::load_dir<br/>(single or sharded index)"]
    ST_MMAP --> PREFIX["Detect tensor prefix:<br/>model.language_model.*<br/>language_model.*<br/>or model.*"]
    PREFIX --> BUILD["Build Gemma4Model"]

    CHK -- "Yes (GGUF file)" --> GG_OPEN["GgufFile::open<br/>(mmap v2/v3)"]
    GG_OPEN --> GG_CFG["Gemma4Config::from_gguf<br/>arch: gemma4 | gemma-embedding2"]
    GG_CFG --> GG_MMPROJ{"--mmproj<br/>provided?"}
    GG_MMPROJ -- "Yes" --> MM_LOAD["Load gemma4v / gemma4a<br/>or unified gemma4uv / gemma4ua (12B)<br/>(4D CHW → HWC patch transpose,<br/>pre-softplus per_dim_scale)"]
    GG_MMPROJ -- "No" --> BUILD
    MM_LOAD --> BUILD

    MTP_IN["--mtp &lt;PATH&gt;"] --> MTP_LOAD["Gemma4MtpDrafter::load<br/>(gemma4-assistant GGUF)"]
    MTP_LOAD --> BUILD
```

### How Format Quirks Are Normalized
| Quirk | Handling in Code |
|---|---|
| **Tensor naming prefixes** (SafeTensors) | `load_with_mmproj` probes `model.language_model.*` (Gemma 4), `language_model.*` (`EmbeddingGemma 2`), and `model.*` (standalone causal LM). |
| **GGUF architecture detection** | `Gemma4Config::from_gguf` checks `general.architecture` (`"gemma4"` vs `"gemma-embedding2"`) and maps metadata keys to the exact same `Gemma4TextConfig`. |
| **Symmetric sliding window** (`EmbeddingGemma 2`) | `llama.cpp` stores `2 * hf_sliding_window` (`1024`) for bidirectional encoders; `config.rs` divides by `2` to match HF (`512`). |
| **`attention_k_eq_v` detection** (GGUF) | Detected automatically by checking whether the first `full_attention` layer omits `blk.{idx}.attn_v.weight`. |
| **Vision `mmproj` patch weights** | `llama.cpp` stores `v.patch_embd.weight` in 4D `CHW` order; `vision.rs` transposes it to `HWC` at load time to match Hugging Face. |
| **Audio `per_dim_scale`** (`mmproj`) | Pre-softplus weights from GGUF are handled cleanly inside `audio.rs` so logits match PyTorch and `llama.cpp`. |
| **Encoder-free unified multimodal** (`12B`) | `multimodal.rs` loads `gemma4uv` (merged `48×48×3` pixel patches with 2D `mm_posemb`) and `gemma4ua` (raw 16 kHz waveform frames) from SafeTensors or `mmproj` GGUF without a separate ViT/Conformer tower. |
| **Compact embeddings & MoE experts** | `EmbeddingTable` keeps GGUF token/PLE tables quantized directly over zero-copy `mmap`-backed `SharedBytes` and dequantizes only requested rows. Packed 3D MoE expert tensors are uploaded into a **single contiguous GPU buffer** (`from_quantized_packed_slices`) with per-expert byte offsets. |

---

## 3. Supporting Diverse Model Architectures

All six supported models compile down to the same `Gemma4Model` + `DecoderLayer` abstractions.

### Structural Comparison Matrix

| Feature | `gemma-4-E2B-it` | `gemma-4-E4B-it` | `gemma-4-12B-it` | `gemma-4-26B-A4B-it` | `gemma-4-31B-it` | `embeddinggemma-2` |
|---|---|---|---|---|---|---|
| **Task / Head** | Causal LM (`lm_head`, softcap `30.0`) | Causal LM (`lm_head`, softcap `30.0`) | Causal LM (`lm_head`, softcap `30.0`) | Causal LM (`lm_head`, softcap `30.0`) | Causal LM (`lm_head`, softcap `30.0`) | Encoder (`embedding_projection` → 768-d) |
| **Attention Mask** | Causal | Causal | Causal (`"vision"` bidir on SWA) | Causal (`"vision"` bidir on SWA) | Causal (`"vision"` bidir on SWA) | Full Bidirectional (symmetric SWA) |
| **Layers (`SWA : Full`)** | `35` (`4 : 1`) | `42` (`5 : 1`) | `48` (`5 : 1`) | `30` (`5 : 1`) | `60` (`5 : 1`) | `24` (`5 : 1`) |
| **RoPE (Full layers)** | Proportional (`0.25`) | Proportional (`0.25`) | Proportional (`0.25`) | Proportional (`0.25`) | Proportional (`0.25`) | Standard (`1.0`) |
| **KV Sharing** | Layers `15–34` (`20` shared) | Layers `24–41` (`18` shared) | Disabled (`0`) | Disabled (`0`) | Disabled (`0`) | Disabled (`0`) |
| **Double-Wide MLP** | Yes (on shared layers) | No | No | No | No | No |
| **`attention_k_eq_v`** | No | No | Yes (full layers reuse `K` as `V`) | Yes (full layers reuse `K` as `V`) | Yes (full layers reuse `K` as `V`) | No |
| **PLE (`d_ple`)** | Token + Projection (`256`) | Token + Projection (`256`) | Disabled (`0`) | Disabled (`0`) | Disabled (`0`) | Projection-only (`512`) |
| **MoE Block** | None | None | None | Parallel Dense + `128` experts (Top-`8`) | None | None |
| **Modalities** | Text + Vision + Audio | Text + Vision + Audio | Text + Unified Vision (`gemma4uv`) + Raw Audio (`gemma4ua`) | Text + Vision (standardized) | Text + Vision (standardized) | Text + Vision + Audio |

### Inside a Single Unified `DecoderLayer` (`src/model/text/mod.rs`)

Rather than duplicating decoder loops for E2B, E4B, 12B, 26B-A4B, 31B, and EmbeddingGemma 2, every layer executes one configurable block graph:

```mermaid
flowchart TB
    IN["Hidden State h"] --> LN1["input_layernorm"]
    LN1 --> ATTN{"self_attn<br/>(is_sliding · kv_source_layer · use_k_eq_v)"}

    ATTN -- "kv_source_layer = None" --> NEWKV["Compute Q, K, (V or K-as-V)<br/>Q/K RMSNorm + RoPE · V RMSNorm<br/>Append K,V to KvCache[layer]"]
    ATTN -- "kv_source_layer = Some(src)" --> SHARED["Compute Q only<br/>Q RMSNorm + RoPE<br/>Read KvCache[src] (zero copy!)"]

    NEWKV --> MASK{"Attention Mask Mode"}
    SHARED --> MASK
    MASK -- "Causal" --> M1["SWA window or full causal"]
    MASK -- "Vision Bidir (12B / 26B / 31B)" --> M2["Bidirectional inside same<br/>vision_block_id on SWA layers"]
    MASK -- "Full Bidir (Embed2)" --> M3["Symmetric |q - k| ≤ sliding_window<br/>or full bidirectional"]

    M1 --> OPROJ["o_proj → post_attention_layernorm"]
    M2 --> OPROJ
    M3 --> OPROJ
    IN --> ADD1(("+"))
    OPROJ --> ADD1

    ADD1 --> LN2["pre_feedforward_layernorm"]
    LN2 --> MLP["Dense GeGLU MLP<br/>(2× width if double_wide)"]
    ADD1 --> MOECHK{"layer.moe<br/>is Some?"}
    MOECHK -- "Yes (26B-A4B)" --> MOE["Parallel Top-K MoE Router<br/>+ 8 active experts<br/>post_ff_norm_1/2 combine"]
    MOECHK -- "No" --> POSTFF["post_feedforward_layernorm"]
    MLP --> POSTFF
    MLP --> MOE
    MOE --> POSTFF
    ADD1 --> ADD2(("+"))
    POSTFF --> ADD2

    ADD2 --> PLECHK{"layer.ple<br/>is Some?"}
    PLECHK -- "Yes (E2B / E4B / Embed2)" --> PLE["Gated PLE Residual:<br/>proj(GeLU(gate(h)) ⊙ PLE[l]) → norm"]
    PLE --> ADD3(("+"))
    ADD2 --> ADD3
    PLECHK -- "No (12B / 26B-A4B / 31B)" --> SCALAR["h ← h × layer_scalar"]
    ADD3 --> SCALAR
```

### Cross-Layer KV Sharing & Memory Layout
In `KvCache::new` (`src/model/text/kv_cache.rs`):
- Layers with `config.is_kv_shared_layer(i) == true` store **`None`** in `cache.layers[i]`.
- At runtime, shared layers look up `kv_source_layer` (the last non-sharing layer of the same attention type: `sliding_attention` or `full_attention`) and read its KV cache **in-place with zero extra VRAM/RAM and zero copies**.
- All four backends support configurable KV storage precision via `--kv-type` / `GEMMA4_KV_TYPE`: `F16` *(default)* or `Q8_0` across CPU, CUDA, Metal, and Vulkan (plus `F32` on CPU). On CUDA, KV buffers grow in **linear 512-token chunks** (amortizing reallocations and keeping buffer addresses stable for CUDA Graphs) and support `KvCache::truncate(len)` for lossless **MTP speculative rollback** and **multi-turn prefix reuse**.

### Lossless MTP Speculative Decoding (`src/model/mtp.rs`)
```mermaid
sequenceDiagram
    participant T as Target Model (Gemma4TextModel)
    participant D as MTP Drafter (Gemma4MtpDrafter)
    participant K as Target KvCache

    Note over T,D: Standard prefill produces first token t_0 and post-norm h_0
    loop Each Decode Iteration
        D->>D: Feed (h_t, embed(t_i)) through mtp_proj + drafter block(s)
        D-->>T: Propose K draft tokens [d_1, ..., d_K] (--mtp-steps, default 4)
        T->>T: Verify [t_i, d_1, ..., d_K] in ONE parallel forward pass (m = K+1)
        Note over T: On CUDA: 8-token tiled GEMM + on-GPU greedy verify
        T-->>K: Keep matching prefix (accepted + 1), truncate() on first mismatch
    end
```
Because verification checks exact greedy equivalence against the target model's logits at every position, output is **100% lossless** (token-for-token identical to standard autoregressive decoding).

---

## 4. Supporting Diverse Hardware Backends

### Backend Selection & Dual-Storage `WeightMatrix`

`Backend::new(DevicePreference)` (`src/backend/mod.rs`) picks the best available runtime backend dynamically—no compile-time GPU SDK flags required:

```mermaid
flowchart LR
    AUTO["--device auto"] --> C{"CUDA?<br/>libcuda.so.1 + libnvrtc.so"}
    C -- "Yes" --> CU["Backend::Cuda<br/>(GPU VRAM resident)"]
    C -- "No" --> M{"Metal?<br/>Metal.framework + libobjc"}
    M -- "Yes" --> MT["Backend::Metal<br/>(Unified Memory Shared)"]
    M -- "No" --> V{"Vulkan 1.1+?<br/>libvulkan.so / MoltenVK"}
    V -- "Yes" --> VK["Backend::Vulkan<br/>(DEVICE_LOCAL VRAM)"]
    V -- "No" --> CPU["Backend::Cpu<br/>(AVX2+FMA / NEON / Scalar)"]
```

Every 2D linear layer is held in a `WeightMatrix`:
```rust
pub struct WeightMatrix {
    pub out_features: usize,
    pub in_features: usize,
    pub storage: WeightStorage,      // F32(Arc<[f32]>) or Quantized { ggml_type, data: SharedBytes }
    gpu_buf: Option<GpuWeightBuf>,   // Cuda | Metal | Vulkan (with byte_offset for packed MoE)
}
```
- **Zero-copy CPU mmap & zero host duplication on CUDA/Metal**: On CPU, GGUF weights and embeddings are backed directly by `mmap`-sliced `SharedBytes` without copying into heap `Vec<u8>` buffers. When a quantized GGUF weight is uploaded to CUDA VRAM or Metal shared memory, `storage.data` is left **empty (`SharedBytes::empty()`)** so the model doesn't waste host RAM storing two copies of compressed weights.
- **Zero-copy packed MoE slicing & hybrid CPU MoE offload (`--cpu-moe` / `--n-cpu-moe N`)**: `WeightMatrix::from_quantized_packed_slices` uploads all 128 experts of a layer into a **single contiguous GPU allocation**, returning lightweight `WeightMatrix` views with different `byte_offset` values. On discrete GPUs (`CUDA` and `Vulkan`), passing `--cpu-moe` (or `--n-cpu-moe N` for partial layer offload) keeps the selected layers' `gate_up_exps` and `down_exps` zero-copy `mmap`-backed in host RAM while keeping attention, dense MLP, router, norms, KV cache, and `lm_head` resident in VRAM. During forward passes, the GPU runs the router and transfers only the tiny activation vector (`~11 KB/tok`) plus top-K IDs/weights (`64 B/tok`) to the CPU `CpuPool` (never streaming expert weights over PCIe), then uploads the `~11 KB` expert output back to VRAM. On Apple Metal (Unified Memory), the flag is ignored since CPU and GPU already share RAM.

### Hardware Backend Comparison

| Dimension | NVIDIA CUDA (`cuda/`) | Apple Metal (`metal/`) | Vulkan (`vulkan/`) | CPU (`cpu/`) |
|---|---|---|---|---|
| **Discovery / Loading** | Dynamic `libcuda.so.1` + `libnvrtc.so` (no `nvcc` needed) | Dynamic `Metal.framework` + `libobjc.A.dylib` (no Xcode needed) | Dynamic `libvulkan.so.1` / MoltenVK + `build.rs` SPIR-V | Runtime CPU feature detection |
| **Shader / Kernel Compilation** | Embedded CUDA C++ JIT-compiled at startup via NVRTC | Embedded MSL JIT-compiled at startup | GLSL (`shaders/*.comp`) → SPIR-V via `glslc` / `glslangValidator` | Rust `std::arch` intrinsics |
| **Memory Model** | Dedicated GPU VRAM (`cuMemAlloc_v2`) | Unified Memory (`MTLResourceStorageModeShared`) | `DEVICE_LOCAL` VRAM staging | Zero-copy `mmap` (`SharedBytes`) |
| **Quantization Support** | Native compressed VRAM kernels (`Q4_0`/`Q8_0`/`BF16`/`F16`/`Q4_K`/`Q5_K`/`Q6_K`/etc.) | Native compressed kernels for all 11 GGML quant types | Quantized `matvec_quant` + `matmul` shaders | `Q8_0`-activation integer `vpmaddubsw`/`vpmaddwd` (AVX2) & NEON |
| **KV Cache Precision** | `F16` *(default)* or `Q8_0` | `F16` *(default)* or `Q8_0` | `F16` *(default)* or `Q8_0` | `F16` *(default)*, `Q8_0`, or `F32` |
| **Batch Prefill / MTP** | 8-token tiled weight-reusing GEMM + 512-token chunked text & multimodal prefill | 8-token tiled `Q4_0`/`Q8_0` batch prefill + batched MoE + 512-token chunked prefill | Single-command-buffer `VulkanSession` + 512-token chunked prefill + packed-3D batched MoE | Persistent worker thread pool (`--threads` / physical cores) |
| **Key Fusions / Fast Paths** | **CUDA Graphs** (`m == 1`), **FlashDecoding Split-KV** (`uint4` F16 / `Q8_0` KV), `rmsnorm_rope_kv`, `rmsnorm_residual_add`, 128-bit `uint4`/`float4` SMEM dots, bounded/trimmed scratch VRAM, 4-byte GPU `argmax` | **Full GPU-resident `MetalSession`** (single `MTLCommandBuffer`), fused MLP, lane-parallel K-quants, **GPU F16/Q8_0 KV + Split-KV GQA** (`half4`), `rmsnorm_rope_kv`, two-stage GPU `argmax`, vision attention | **Full GPU-resident `VulkanSession`** (single `VkCommandBuffer`), `rmsnorm_residual`, `rmsnorm_rope_kv`, `geglu`, **GPU F16/Q8_0 KV + Split-KV GQA**, `moe_topk`/`moe_gate_up`/`moe_down_reduce`, two-stage GPU `argmax`, lane-parallel K-quants, 2D dispatch | Physical-core lock-free `CpuPool`, fused `gate+up+GeGLU`, L1-tiled `argmax`, **tiled Split-KV + GQA-grouped** attention |

### Two Execution Paths: Generic `Backend::linear` vs. GPU-Resident Decoder Sessions

All four backends implement the op-level interface (`Backend::linear`, attention, norms, activations) used by CPU inference and the vision/audio towers. For the text decoder, **all three GPU backends** bypass per-op host↔device synchronization with dedicated **fully GPU-resident decoder sessions**:

- **CUDA (`cuda_forward.rs` / `CudaSession`)**: Executes all layers on a dedicated `CUstream`, with **CUDA Graph capture & replay** for `m == 1` greedy decode.
- **Apple Metal (`metal_forward.rs` / `MetalSession`)**: Encodes all decoder layers, RMSNorm, RoPE + direct `F16`/`Q8_0` KV writes, FlashDecoding Split-KV attention, MLP/MoE, PLE, `lm_head`, and two-stage `argmax` into a **single `MTLCommandBuffer`** with one `waitUntilCompleted` at the end.
- **Vulkan (`vulkan_forward.rs` / `VulkanSession`)**: Mirrors the same single-submission design into **one `VkCommandBuffer`** submitted via a single `vkQueueSubmit` + `vkWaitForFences`.

```mermaid
sequenceDiagram
    participant Host as Rust Host (CPU)
    participant Sess as GPU Session (CudaSession / MetalSession / VulkanSession)
    participant Graph as CUDA Graph (CUDA m == 1)
    participant GPU as GPU (VRAM / Unified Memory)

    alt Prefill / MTP Verify (m >= 2)
        Host->>Sess: Upload embeddings (chunked ≤ 512 tokens)
        Host->>GPU: Record & submit all layers in one stream / command buffer<br/>(tiled GEMM, rmsnorm_rope_kv, Split-KV attn, MLP/MoE, PLE)
        GPU-->>Host: Return hidden / logits (or 4-byte argmax)
    else Single-Token Greedy Decode (m == 1)
        Host->>Sess: Write token_id & step_pos
        alt CUDA (steady state)
            Host->>Graph: cuGraphLaunch (SINGLE driver call for entire model!)
        else Metal / Vulkan (single command buffer)
            Host->>GPU: Encode all layers + lm_head + argmax → 1 commit / vkQueueSubmit
        end
        GPU-->>Host: Read back 4-byte winning token ID
    end
```

---

## 5. End-to-End Request Flow (OpenAI / `llama-server` Server)

The HTTP/1.1 server (`src/server/mod.rs`) is built directly on `std::net::TcpListener` and tailored for coding agents (`pi`, `OpenCode`, Cline) as well as multimodal apps.

```mermaid
sequenceDiagram
    participant Client as Client / Coding Agent
    participant HTTP as src/server/mod.rs
    participant Tool as gemma4_tools.rs
    participant Tok as Tokenizer + Media
    participant Eng as Gemma4Model + KvCache

    Client->>HTTP: POST /v1/chat/completions<br/>(messages, tools, enable_thinking, stream: true)
    Note over HTTP: Decodes Content-Length or Transfer-Encoding: chunked
    HTTP->>Tool: Format tool declarations &amp; inject &lt;|think|&gt; if enabled
    HTTP->>Tok: Tokenize prompt + expand &lt;|image|&gt;/&lt;|audio|&gt; placeholders
    HTTP->>Eng: Compare prompt tokens against cached prefix
    Note over Eng: Reuse matching prefix in KvCache (only prefill new suffix!)
    loop Streaming Token Generation
        Eng-->>HTTP: Next token (greedy/sampled/MTP)
        opt Long prefill / tool-call buffering
            HTTP-->>Client: SSE ": keep-alive\n\n" heartbeat
        end
        HTTP->>Tool: Parse &lt;|channel&gt;thought vs content vs &lt;|tool_call&gt;
        Tool-->>Client: SSE delta (reasoning_content / content / tool_calls)
    end
    HTTP-->>Client: Final finish_reason ("stop" | "length" | "tool_calls")<br/>+ optional usage + "data: [DONE]"
```

### Summary of Module Responsibilities
| Directory / File | Responsibility |
|---|---|
| `src/formats/` | Zero-copy `mmap` (`MmapFile`, `SharedBytes`) SafeTensors & GGUF v2/v3 parsers, 11 GGML dequantizers, JSON, Base64 |
| `src/media/` | Pure-Rust JPEG (`jpeg.rs`), PNG (DEFLATE), BMP, PPM image decoding/bicubic resize (`image/`) + WAV/FFT/Mel audio (`audio.rs`) |
| `src/tokenizer.rs` | HF `tokenizer.json` (BPE/Unigram/SentencePiece) & embedded GGUF tokenizer + chat template |
| `src/model/config.rs` | Normalizes SafeTensors `config.json` and GGUF metadata into `Gemma4Config` |
| `src/model/text/` | Unified `Gemma4TextModel` & `DecoderLayer` (`mod.rs`), GPU-resident decoder sessions (`cuda_forward.rs`, `metal_forward.rs`, `vulkan_forward.rs`), `KvCache`/`KvCacheType`/`KvSnapshot`/`PrefixCacheLru` (`kv_cache.rs`), `EmbeddingTable` (`embedding.rs`), weight loaders (`loader.rs`) |
| `src/model/generate.rs` & `constrained/` | Autoregressive generation, multimodal chunked prefill, sampling (`temperature`, `top_p`, `top_k`, `min_p`, repetition/presence/frequency penalties), and JSON Schema constrained decoding |
| `src/model/vision.rs` | `Gemma4VisionModel` (2D axial RoPE, spatial pooling, `mmproj` CHW→HWC) & `MultimodalEmbedder` |
| `src/model/audio.rs` | `Gemma4AudioModel` (USM Conformer: Conv2d subsampling, chunked local attn, LightConv1d) |
| `src/model/multimodal.rs` | Encoder-free unified embedders for `gemma-4-12B-it` (`gemma4uv` merged pixel patches & `gemma4ua` raw-waveform audio) |
| `src/model/mtp.rs` | `Gemma4MtpDrafter` for lossless speculative decoding (`--mtp`) |
| `src/backend/` | `Backend` & `WeightMatrix` abstraction over `cuda/` (`mod.rs`, `ffi.rs`, `kernels.cu`, `session.rs`), `metal/` (`mod.rs`, `ffi.rs`, `shaders.metal`, `session.rs`), `vulkan/` (`mod.rs`, `ffi.rs`, `session.rs`), `cpu/` (`mod.rs`, `avx2.rs`, `neon.rs`, `ops.rs`, `pool.rs`, `quant.rs`) |
| `src/server/` | OpenAI & `llama-server` HTTP+SSE server (`mod.rs`, `http.rs`, `routes.rs`), prefix KV reuse, `gemma4_tools.rs` tool/think parser |
| `src/cli/` | `generate`, `embed`, `chat` REPL (`chat.rs`, `render.rs`, `term.rs`), `serve`, `bench` (`bench.rs`), `pull` (`hub.rs`), `update` (`update.rs`), and numerical `verify` subcommands |

---

## Related Docs
- [Gemma 4 & EmbeddingGemma 2 Architectures](models.md) — official config tables & exact math formulations
- [Inference Engine Internals](engine-internals.md) — subsystem walkthrough & cross-validation methodology
- [Performance Engineering](performance.md) — kernel-level optimizations & benchmarks
