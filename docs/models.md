# Gemma 4 & EmbeddingGemma 2 Architectures

`gemma4-rs` is specialized for Google's Gemma 4 model family and its multimodal embedding sibling:

- [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) — Edge-optimized 2B effective-parameter dense multimodal model (Text + Vision + Audio)
- [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) — Edge-optimized 4B effective-parameter dense multimodal model (Text + Vision + Audio)
- [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) — 12B dense encoder-free unified multimodal model (Text + Unified Vision + Raw-Waveform Audio)
- [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) — Sparse Mixture-of-Experts model (26B total / ~4B active parameters, Text + Vision)
- [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) — 31B flagship dense multimodal model (60 layers, Text + Standardized Vision)
- [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) — 740M bidirectional multimodal embedding model (Text + Vision + Audio → 768-d Matryoshka vector space)

`E2B`, `E4B`, `26B-A4B`, and `31B` share `Gemma4ForConditionalGeneration`, `12B` uses `Gemma4UnifiedForConditionalGeneration` (same text decoder with encoder-free unified vision and raw-waveform audio embedders), and `EmbeddingGemma2Model` reuses the exact same Gemma 4 vision/audio towers and transformer block structure with bidirectional attention, projection-only PLE, and a final `embedding_projection` head.

---

## 1. Official Configuration Comparison

### Text Decoder (`text_config`)

| Parameter | `gemma-4-E2B-it` | `gemma-4-E4B-it` | `gemma-4-12B-it` | `gemma-4-26B-A4B-it` | `gemma-4-31B-it` |
|---|---|---|---|---|---|
| `hidden_size` | `1536` | `2560` | `3840` | `2816` | `5376` |
| `intermediate_size` | `6144` | `10240` | `15360` | `2112` (dense branch) | `21504` |
| `num_hidden_layers` | `35` | `42` | `48` | `30` | `60` |
| Attention pattern (`sliding : full`) | `4 : 1` (7 full layers) | `5 : 1` (7 full layers) | `5 : 1` (8 full layers) | `5 : 1` (5 full layers) | `5 : 1` (10 full layers) |
| `num_attention_heads` | `8` | `8` | `16` | `16` | `32` |
| `num_key_value_heads` (sliding) | `1` (MQA) | `2` (GQA) | `8` (GQA) | `8` (GQA) | `16` (GQA) |
| `num_global_key_value_heads` (full) | `1` (inherited) | `2` (inherited) | `1` (MQA) | `2` | `4` |
| `head_dim` (sliding) / `global_head_dim` (full) | `256` / `512` | `256` / `512` | `256` / `512` | `256` / `512` | `256` / `512` |
| `sliding_window` | `512` | `512` | `1024` | `1024` | `1024` |
| `max_position_embeddings` | `131,072` | `131,072` | `262,144` | `262,144` | `262,144` |
| `attention_k_eq_v` (on full layers) | `false` | `false` | `true` | `true` | `true` |
| `num_kv_shared_layers` | `20` (layers 15–34) | `18` (layers 24–41) | `0` | `0` | `0` |
| `use_double_wide_mlp` (on KV-shared layers) | `true` (`12288`) | `false` | `false` | `false` | `false` |
| `hidden_size_per_layer_input` (PLE) | `256` | `256` | `0` (disabled) | `0` (disabled) | `0` (disabled) |
| `enable_moe_block` | `false` | `false` | `false` | `true` | `false` |
| `num_experts` / `top_k_experts` / `moe_intermediate_size` | `—` | `—` | `—` | `128` / `8` / `704` | `—` |
| `use_bidirectional_attention` | `null` (causal) | `null` (causal) | `"vision"` | `"vision"` | `"vision"` |
| `final_logit_softcapping` | `30.0` | `30.0` | `30.0` | `30.0` | `30.0` |
| `vocab_size` / `tie_word_embeddings` | `262,144` / `true` | `262,144` / `true` | `262,144` / `true` | `262,144` / `true` | `262,144` / `true` |

### Multimodal Towers & Special Tokens

| Component | `gemma-4-E2B-it` & `gemma-4-E4B-it` | `gemma-4-12B-it` (Unified) | `gemma-4-26B-A4B-it` & `gemma-4-31B-it` |
|---|---|---|---|
| Vision | Vision Tower (patch 16, pool 3×3, 280 default soft tokens) | Encoder-free `Gemma4UnifiedVisionEmbedder` (merged `48×48×3` patches, `mm_embed_dim=3840`, `mm_posemb_size=1120`, GGUF `gemma4uv`) | Vision Tower (`hidden=1152`, 27 layers, 16 heads, `head_dim=72`, `standardize=true`) |
| Audio | Conformer Audio Tower (`hidden=1024`, 12 layers, 8 heads, Mel 128) | Encoder-free `Gemma4UnifiedMultimodalEmbedder` (raw 16 kHz waveform frames, `640` samples = 40 ms/token, GGUF `gemma4ua`) | `null` (disabled) |
| Special Token IDs | `bos=2`, `eos=[1, 106]`, `pad=0`, `boi=255999`, `eoi=258882`, `image=258880`, `boa=256000`, `eoa=258883`, `audio=258881`, `video=258884` | Same | Same |

---

## 2. Text Decoder Innovations

### Scaled Word Embeddings & Gemma4RMSNorm
- Input token embeddings are scaled by $\sqrt{d_{\text{model}}}$:
  $$h_0 = \text{Embed}(x) \cdot \sqrt{d_{\text{model}}}$$
- Unlike Gemma 1/2/3 (which used `1 + weight`), **Gemma 4 RMSNorm** multiplies directly by `weight` (initialized to 1s):
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot w$$
  Some norms (V-norm, router norm, multimodal pre-projection norm) use `with_scale = false` (no `w`).

### Interleaved Sliding-Window & Full Attention + Proportional RoPE
Each layer is either `"sliding_attention"` or `"full_attention"` (the final layer is always `"full_attention"`):
- **Sliding layers**: `head_dim = 256`, standard RoPE ($\theta = 10{,}000$), causal window of `sliding_window` tokens.
- **Full layers**: `global_head_dim = 512`, **Proportional RoPE** (`partial_rotary_factor = 0.25`, $\theta = 1{,}000{,}000$). Only the first $25\%$ of rotary angles (`rope_angles = 0.25 * head_dim / 2`) have non-zero inverse frequencies; the remaining $75\%$ have $\text{inv\textunderscore{}freq} = 0$ ($\cos = 1, \sin = 0$), leaving those dimensions unrotated (NoPE) for long-context extrapolation.
- **Q/K/V Normalization & Unit Scaling**: Q and K are RMS-normalized with learned scale before RoPE; V is RMS-normalized without scale. Because Q and K are unit-RMS normalized, attention uses **unit scaling (`scaling = 1.0`)** instead of $1/\sqrt{d_k}$.
- **`attention_k_eq_v` (`26B-A4B`)**: On full-attention layers, `v_proj` is omitted; the raw `k_proj` output is reused as `v` (and normalized by `v_norm`), saving both parameters and KV-cache bandwidth.
- **Vision Bidirectional Attention (`26B-A4B`)**: When `use_bidirectional_attention == "vision"`, sliding-window layers allow tokens inside the same contiguous image/video block to attend bidirectionally within the sliding window, while full-attention layers remain strictly causal.

### Cross-Layer KV Sharing & Double-Wide MLP (`E2B`, `E4B`)
- The last `num_kv_shared_layers` decoder layers have **no** `k_proj`, `v_proj`, `k_norm`, or `v_norm`.
- Instead, each shared layer reuses the exact full-length `(K, V)` cache produced by the **last non-sharing layer of the same attention type** (`sliding_attention` or `full_attention`).
- On `E2B` (`use_double_wide_mlp = true`), KV-shared layers double their MLP `intermediate_size` ($6144 \rightarrow 12288$) to reallocate saved attention capacity into feed-forward capacity.

### Per-Layer Embeddings — PLE (`E2B`, `E4B`)
To boost effective parameter capacity at low active compute cost, `E2B` and `E4B` inject a per-layer residual signal of dimension $d_{\text{ple}} = 256$ into every decoder layer:
1. **Token-identity component**: Look up `llm_input_ids` (multimodal positions masked to `pad_token_id`) in `embed_tokens_per_layer` (`[V, L * d_ple]`) and scale by $\sqrt{d_{\text{ple}}}$.
2. **Context-aware component**: Project `inputs_embeds` (after multimodal scatter) through `per_layer_model_projection`, scale by $1/\sqrt{d_{\text{model}}}$, reshape to `[seq, L, d_ple]`, and apply `per_layer_projection_norm`.
3. **Combine**: $\text{PLE} = (\text{proj} + \text{token\textunderscore{}ple}) / \sqrt{2}$.
4. **Per-layer gated injection** (at the end of layer $\ell$, before `layer_scalar`):

   $$
   h \leftarrow h + \text{RMSNorm}\!\Big(W_{\text{proj}}^{(\ell)}\big(\text{GeLU}_{\tanh}(W_{\text{gate}}^{(\ell)} h) \odot \text{PLE}^{(\ell)}\big)\Big)
   $$

### Parallel Dense MLP + Sparse Top-K MoE (`26B-A4B`)
Every decoder layer in `26B-A4B` runs a **dense GeGLU MLP** and a **sparse 128-expert Top-8 MoE block in parallel** on the same post-attention residual $r$:
1. Dense branch: $h_1 = \text{PostFFNorm}_1(\text{MLP}(\text{PreFFNorm}(r)))$
2. Router: $z = \text{RMSNorm}_{\text{no\textunderscore{}scale}}(r) \odot s_{\text{router}} \cdot d_{\text{model}}^{-1/2}$, $p = \text{softmax}(W_{\text{router}} z)$, select top-$K$ experts, renormalize their probabilities to sum to 1, and multiply by `per_expert_scale[e]`.
3. Sparse branch: $h_2 = \text{PostFFNorm}_2\!\left(\sum_{e \in \text{TopK}} w_e \cdot \text{Expert}_e(\text{PreFFNorm}_2(r))\right)$
4. Combine: $h = r + \text{PostFFNorm}(h_1 + h_2)$

### Layer Scalar & Final Logit Softcapping
- Every decoder layer ends with $h \leftarrow h \cdot \alpha_{\ell}$ (`layer_scalar`).
- After the final RMSNorm and `lm_head` projection, logits are soft-capped at $c = 30.0$:
  $$\text{logits} \leftarrow c \cdot \tanh(\text{logits} / c)$$

---

## 3. Vision Tower (`Gemma4VisionModel`)

1. **Image Preprocessing**: Aspect-ratio-preserving bicubic resize so height and width are multiples of `pooling_kernel_size * patch_size` within the `max_patches` budget, rescaled to `[0, 1]`, split into non-overlapping `patch_size × patch_size × 3` patches with 2D `(x, y)` coordinates, and padded with `(-1, -1)` positions.
2. **Patch Embedder**: Scales pixels to `[-1, 1]` via $2(x - 0.5)$, projects via `input_proj`, and adds learned separable 2D position embeddings (`table[0][x] + table[1][y]`, zeroed on padding).
3. **Vision Encoder**: Bidirectional transformer layers with `Gemma4ClippableLinear` (optional input/output clamping), Q/K/V RMSNorm, **2D Axial RoPE** (interleaving frequencies as `[H, H, W, W]` and rotating the X and Y halves of `head_dim` independently), and GeGLU MLP.
4. **Spatial Pooler & Standardization**: Zeroes padding patches, performs 2D spatial average pooling over $k \times k$ patch grids ($k = \text{pooling\textunderscore{}kernel\textunderscore{}size}$), multiplies by $\sqrt{d_{\text{vision}}}$, strips padding tokens, and optionally standardizes via $(h - b_{\text{std}}) \odot s_{\text{std}}$ (`26B-A4B`).
5. **Multimodal Embedder (`embed_vision`)**: `RMSNorm(with_scale=false)` followed by linear projection into `text_config.hidden_size`.

---

## 4. Audio Tower (`Gemma4AudioModel` — `E2B` & `E4B`)

Based on the Universal Speech Model (USM) Conformer:
1. **Audio Feature Extraction**: 16 kHz mono waveform padded to a multiple of 128 samples, semicausal left-padded by `frame_length / 2` (160 samples), 20 ms frames / 10 ms hop, periodic Hann window, 512-point FFT, 128-bin HTK Mel filterbank, $\log(\text{mel} + 10^{-3})$, with frame-aware boolean mask.
2. **Subsampling Conv Projection**: Two stride-2 `3×3` Conv2d layers (`padding=1`) each followed by bias-free `LayerNorm` and `ReLU` (4× time and 4× frequency reduction, producing 1 token per 40 ms), flattened and linearly projected to `audio_config.hidden_size`.
3. **Conformer Layers** (each with `gradient_clipping` and `Gemma4ClippableLinear`):
   - **FFW1** with `residual_weight = 0.5` (half-step Macaron FFN)
   - **Chunked Local Relative-Position Self-Attention**: Splits sequence into non-overlapping chunks (`chunk_size = 12`) with overlapping key/value context windows (`context_left = 13`, `context_right = 0`), scales queries by $d_h^{-1/2} / \ln 2 \cdot \text{softplus}(\text{per\textunderscore{}dim\textunderscore{}scale})$, keys by $\ln(1 + e)/\ln 2$, adds relative position bias via `_rel_shift`, soft-caps logits at `50.0`, and masks invalid positions with `-1e9`.
   - **LightConv1d**: Pre-norm → `linear_start` → GLU → causal depthwise `Conv1d` (left-padded by `kernel_size - 1`) → `conv_norm` → `SiLU` → `linear_end` + residual.
   - **FFW2** with `residual_weight = 0.5` → final `norm_out`.
4. **Output Projection & `embed_audio`**: Linear projection with bias to `output_proj_dims`, strip padding frames, then `embed_audio` (`RMSNorm(no_scale)` → linear projection into text hidden space).

---

## 5. Multimodal Embedding Model (`google/embeddinggemma-2`)

`EmbeddingGemma2Model` (~740M total: 270M text encoder + 170M Gemma 4 Vision Tower + 300M Gemma 4 Audio Tower) maps text, images, audio, or combined multimodal inputs into a unified **768-dimensional** dense vector space:

| Parameter | `google/embeddinggemma-2` |
|---|---|
| `hidden_size` / `intermediate_size` | `512` / `2048` |
| `num_hidden_layers` | `24` (`5 : 1` sliding : full, 4 full layers) |
| `num_attention_heads` | `4` |
| `num_key_value_heads` (sliding / full) | `2` / `1` |
| `head_dim` (sliding / full) | `256` / `512` |
| Attention mask | **Bidirectional** (`causal = false`); sliding layers use inclusive symmetric radius `|q - k| <= 512` |
| RoPE | Standard full RoPE on all layers ($\theta_{\text{swa}} = 10{,}000$, $\theta_{\text{full}} = 1{,}000{,}000$) |
| PLE (`hidden_size_per_layer_input`) | **Projection-only** (`512`, no `embed_tokens_per_layer` lookup table) |
| Output projection (`embedding_dim`) | `768` (Matryoshka truncation supported: `768`, `512`, `256`, `128`) |
| GGUF architecture | `general.architecture = "gemma-embedding2"` (`sliding_window` stored as `2 × radius = 1024`) |

1. **Multimodal Towers**: Reuses `Gemma4VisionModel` + `embed_vision` and `Gemma4AudioModel` + `embed_audio` verbatim.
2. **Projection-Only PLE**: Computes $\text{PLE} = \text{RMSNorm}\!\big(W_{\text{ple}} h_0 / \sqrt{d_{\text{model}}}\big)$ directly from `inputs_embeds` without a token-ID table or $1/\sqrt{2}$ blend.
3. **Pooling & Matryoshka Normalization**: Applies `output_norm` → `embedding_projection` (`output.weight`) → mean pooling over non-padding tokens → optional prefix truncation (`--dim` / `dimensions`) → L2 normalization.

---

## 6. Gemma 4 MTP Speculative Drafter (`gemma4-assistant`)

Optional companion GGUF models (`--mtp <PATH>`) provide a lightweight Multi-Token Prediction (MTP) drafter that works across `E2B`, `E4B`, `12B`, `26B-A4B`, and `31B`:
- Takes the target model's post-norm hidden state $h_t$ concatenated with the next token's embedding $e_{t+1}$, projects them through `mtp_proj`, runs the lightweight drafter block(s), and projects via the shared `lm_head` to propose `K` draft tokens (`--mtp-steps`, default `4`).
- The target model verifies all `K + 1` tokens in a single parallel forward pass (`m = K + 1` GEMM), accepting the exact greedy-matching prefix and rolling back the KV cache on the first mismatch — guaranteeing **100% lossless** output identical to standard autoregressive decoding.
