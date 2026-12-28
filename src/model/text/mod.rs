//! Gemma 4 Text Decoder (`Gemma4TextModel`) with PLE, KV Sharing, Sliding Window, Proportional RoPE, and MoE.

mod cuda_forward;
pub mod embedding;
pub mod kv_cache;
mod loader;

pub use embedding::EmbeddingTable;
pub use kv_cache::{
    KvCache, KvCacheType, KvSnapshot, LayerKvCache, LayerKvSnapshot, PrefixCacheLru,
};

use crate::backend::cpu::{gelu_pytorch_tanh, silu, softmax_inplace};
use crate::backend::cuda::{CUdeviceptr, CudaBuffer};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::model::config::{Gemma4TextConfig, RopeParams};

/// Execution mode for `Gemma4TextModel` forward passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    /// Standard Gemma 4 causal (or EmbeddingGemma 2 bidirectional) forward pass.
    Standard,
    /// DiffusionGemma encoder mode: causal prefill with `encoder_layer_scalar`, commits KV to cache.
    DiffusionEncoder,
    /// DiffusionGemma decoder mode: bidirectional canvas over `[prefix_window | canvas]` with
    /// `layer_scalar`; does not permanently advance `cache.seq_len`.
    DiffusionDecoder,
}

/// 1D f32 parameter vector (RMSNorm weights, router scales, RoPE inv_freq) kept on host
/// and optionally uploaded once to CUDA VRAM for zero-PCIe-bounce GPU-resident decoding.
pub(crate) struct GpuNorm {
    host: Vec<f32>,
    cuda: Option<CudaBuffer>,
}

impl GpuNorm {
    pub(crate) fn new(host: Vec<f32>, backend: &Backend) -> Result<Self> {
        let cuda = match backend {
            Backend::Cuda(cu) => Some(cu.create_buffer_f32(&host)?),
            _ => None,
        };
        Ok(Self { host, cuda })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.host
    }

    #[inline]
    pub(crate) fn cuda_ptr(&self) -> Option<CUdeviceptr> {
        self.cuda.as_ref().map(|b| b.ptr())
    }
}

struct TextAttention {
    is_sliding: bool,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    use_k_eq_v: bool,
    kv_source_layer: Option<usize>, // Some(src) if this layer shares KV from `src`
    q_proj: WeightMatrix,
    q_norm: GpuNorm,
    k_proj: Option<WeightMatrix>,
    k_norm: Option<GpuNorm>,
    v_proj: Option<WeightMatrix>,
    o_proj: WeightMatrix,
}

struct TextMlp {
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
}

struct TextMoE {
    router_proj: WeightMatrix,
    router_scale: GpuNorm,
    per_expert_scale: GpuNorm,
    /// Per-expert fused `[2 * moe_inter, hidden_size]` weights (kept compressed in GPU VRAM / CPU RAM)
    gate_up_exps: Vec<WeightMatrix>,
    /// Per-expert `[hidden_size, moe_inter]` weights (kept compressed in GPU VRAM / CPU RAM)
    down_exps: Vec<WeightMatrix>,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    pre_ff_norm_2: GpuNorm,
    post_ff_norm_1: GpuNorm,
    post_ff_norm_2: GpuNorm,
}

struct PerLayerInputBlock {
    gate: WeightMatrix,
    proj: WeightMatrix,
    post_norm: GpuNorm,
}

/// Self-conditioning gated MLP for DiffusionGemma (`pre_norm -> GeGLU MLP -> residual + post_norm(no_scale)`).
struct SelfConditioningBlock {
    pre_norm: GpuNorm,
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
}

struct DecoderLayer {
    input_layernorm: GpuNorm,
    post_attention_layernorm: GpuNorm,
    pre_feedforward_layernorm: GpuNorm,
    post_feedforward_layernorm: GpuNorm,
    self_attn: TextAttention,
    mlp: TextMlp,
    moe: Option<TextMoE>,
    ple: Option<PerLayerInputBlock>,
    layer_scalar: f32,
    /// Separate per-layer scalar for DiffusionGemma encoder (causal prefill) mode.
    /// Equal to `layer_scalar` for standard Gemma 4 models.
    encoder_layer_scalar: f32,
}

/// Compact row-addressable embedding table that keeps GGUF embeddings quantized in RAM
/// and dequantizes only the requested token rows on the fly (saving ~9–14 GB RAM on E2B/E4B).
struct PleModelWeights {
    /// `Some` for Gemma 4 E2B/E4B; `None` for projection-only PLE (EmbeddingGemma 2).
    embed_tokens_per_layer: Option<EmbeddingTable>, // [vocab_ple, num_layers * ple_dim]
    per_layer_model_projection: WeightMatrix,
    per_layer_projection_norm: GpuNorm,
}

pub struct Gemma4TextModel {
    pub config: Gemma4TextConfig,
    pub embed_tokens: EmbeddingTable, // [vocab_size, hidden_size]
    ple_weights: Option<PleModelWeights>,
    self_conditioning: Option<SelfConditioningBlock>,
    layers: Vec<DecoderLayer>,
    norm: GpuNorm,
    sliding_inv_freq: GpuNorm,
    full_inv_freq: GpuNorm,
}

impl Gemma4TextModel {
    /// Look up scaled word embeddings: `embed_tokens[id] * sqrt(hidden_size)`.
    pub fn embed_ids(&self, input_ids: &[u32]) -> Vec<f32> {
        let hidden = self.config.hidden_size;
        let scale = (hidden as f32).sqrt();
        let mut out = vec![0.0f32; input_ids.len() * hidden];
        for (t, &id) in input_ids.iter().enumerate() {
            let idx = (id as usize).min(self.config.vocab_size - 1);
            let dst = &mut out[t * hidden..(t + 1) * hidden];
            self.embed_tokens.lookup_scaled(idx, scale, dst);
        }
        out
    }

    /// Compute token-identity PLE from `llm_input_ids` (where multimodal tokens are already replaced with `pad_token_id`).
    pub fn get_per_layer_inputs(&self, llm_input_ids: &[u32]) -> Option<Vec<f32>> {
        let ple_w = self.ple_weights.as_ref()?;
        let emb_tbl = ple_w.embed_tokens_per_layer.as_ref()?;
        let num_layers = self.config.num_hidden_layers;
        let ple_dim = self.config.hidden_size_per_layer_input;
        let packed_dim = num_layers * ple_dim;
        let scale = (ple_dim as f32).sqrt();

        let mut out = vec![0.0f32; llm_input_ids.len() * packed_dim];
        for (t, &id) in llm_input_ids.iter().enumerate() {
            let idx = (id as usize).min(self.config.vocab_size_per_layer_input - 1);
            let dst = &mut out[t * packed_dim..(t + 1) * packed_dim];
            emb_tbl.lookup_scaled(idx, scale, dst);
        }
        Some(out)
    }

    /// Apply DiffusionGemma self-conditioning to canvas token embeddings:
    /// `post_norm_no_scale(inputs_embeds + MLP(pre_norm(soft_embeddings)))`.
    /// When `soft_embeddings` is `None` (first denoising step, zero signal), the MLP output is zero
    /// and this simplifies to `post_norm_no_scale(inputs_embeds)`.
    pub fn apply_self_conditioning(
        &self,
        inputs_embeds: &[f32],
        soft_embeddings: Option<&[f32]>,
        seq_len: usize,
        backend: &Backend,
    ) -> Vec<f32> {
        let Some(sc) = &self.self_conditioning else {
            return inputs_embeds.to_vec();
        };
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let is_silu = self.config.hidden_activation == "silu";

        let combined = if let Some(soft) = soft_embeddings {
            let normed = backend.rmsnorm(soft, Some(sc.pre_norm.as_slice()), seq_len, hidden, eps);
            let sc_sig = backend.mlp_geglu(
                &normed,
                &sc.gate_proj,
                &sc.up_proj,
                &sc.down_proj,
                seq_len,
                is_silu,
            );
            inputs_embeds
                .iter()
                .zip(sc_sig.iter())
                .map(|(&a, &b)| a + b)
                .collect::<Vec<f32>>()
        } else {
            inputs_embeds.to_vec()
        };

        backend.rmsnorm(&combined, None, seq_len, hidden, eps)
    }

    /// Forward pass through the text decoder stack.
    ///
    /// - `inputs_embeds`: `[seq_len, hidden_size]`
    /// - `token_ple`: optional `[seq_len, num_layers * ple_dim]` from `get_per_layer_inputs`
    /// - `vision_block_ids`: optional `[seq_len]` where `>= 0` indicates contiguous vision block ID (for bidirectional vision attention in sliding layers)
    pub fn forward(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        backend: &Backend,
    ) -> Result<Vec<f32>> {
        self.forward_with_mode(
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
            backend,
            ForwardMode::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mode(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        backend: &Backend,
        mode: ForwardMode,
    ) -> Result<Vec<f32>> {
        if let Backend::Cuda(cu) = backend {
            match self.forward_cuda_hidden_with_mode(
                inputs_embeds,
                token_ple,
                vision_block_ids,
                seq_len,
                cache,
                cu,
                mode,
            ) {
                Ok(out) => return Ok(out),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(Error::Backend(format!(
                            "CUDA text_decoder failed with active GPU KV cache (seq_len={}): {e}",
                            cache.seq_len
                        )));
                    }
                    eprintln!("[CUDA fallback text_decoder]: {e}");
                }
            }
        }
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let past_len = cache.seq_len;
        let is_silu = cfg.hidden_activation == "silu";

        // Project and combine PLE if enabled
        let projected_ple: Option<Vec<f32>> = self.ple_weights.as_ref().map(|ple_w| {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let num_layers = cfg.num_hidden_layers;
            let mut proj = backend.linear(
                inputs_embeds,
                &ple_w.per_layer_model_projection,
                None,
                seq_len,
            );
            let proj_scale = (hidden as f32).powf(-0.5);
            for v in &mut proj {
                *v *= proj_scale;
            }
            let normed = backend.rmsnorm(
                &proj,
                Some(ple_w.per_layer_projection_norm.as_slice()),
                seq_len * num_layers,
                ple_dim,
                eps,
            );
            if let Some(t_ple) = token_ple {
                let comb_scale = 2.0f32.powf(-0.5);
                normed
                    .iter()
                    .zip(t_ple.iter())
                    .map(|(&a, &b)| (a + b) * comb_scale)
                    .collect()
            } else {
                normed
            }
        });

        // Precompute RoPE cos/sin for positions [past_len .. past_len + seq_len]
        let (sliding_cos, sliding_sin) = compute_rope_cos_sin(
            past_len,
            seq_len,
            cfg.head_dim,
            self.sliding_inv_freq.as_slice(),
        );
        let (full_cos, full_sin) = compute_rope_cos_sin(
            past_len,
            seq_len,
            cfg.global_head_dim,
            self.full_inv_freq.as_slice(),
        );

        let mut hidden_states = inputs_embeds.to_vec();
        let ple_dim = cfg.hidden_size_per_layer_input;
        let num_layers = cfg.num_hidden_layers;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(
                &hidden_states,
                Some(layer.input_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );

            let (cos, sin) = if layer.self_attn.is_sliding {
                (&sliding_cos, &sliding_sin)
            } else {
                (&full_cos, &full_sin)
            };

            let attn_out = self.run_attention(
                &layer.self_attn,
                layer_idx,
                &normed,
                cos,
                sin,
                seq_len,
                past_len,
                vision_block_ids,
                mode == ForwardMode::DiffusionDecoder,
                cache,
                backend,
            )?;
            let attn_normed = backend.rmsnorm(
                &attn_out,
                Some(layer.post_attention_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + attn_normed[i];
            }

            // MLP (+ optional MoE in parallel)
            let residual = hidden_states.clone();
            let mlp_in = backend.rmsnorm(
                &hidden_states,
                Some(layer.pre_feedforward_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            let mut ff_out = backend.mlp_geglu(
                &mlp_in,
                &layer.mlp.gate_proj,
                &layer.mlp.up_proj,
                &layer.mlp.down_proj,
                seq_len,
                is_silu,
            );

            if let Some(moe) = &layer.moe {
                let h1 = backend.rmsnorm(
                    &ff_out,
                    Some(moe.post_ff_norm_1.as_slice()),
                    seq_len,
                    hidden,
                    eps,
                );
                let h2_raw = self.run_moe(moe, &residual, seq_len, hidden, eps, is_silu, backend);
                let h2 = backend.rmsnorm(
                    &h2_raw,
                    Some(moe.post_ff_norm_2.as_slice()),
                    seq_len,
                    hidden,
                    eps,
                );
                ff_out = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            }

            let ff_normed = backend.rmsnorm(
                &ff_out,
                Some(layer.post_feedforward_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + ff_normed[i];
            }

            // Per-layer input residual
            if let (Some(ple_blk), Some(all_ple)) = (&layer.ple, &projected_ple) {
                let residual = hidden_states.clone();
                let mut g = backend.linear(&hidden_states, &ple_blk.gate, None, seq_len);
                for t in 0..seq_len {
                    let ple_off = (t * num_layers + layer_idx) * ple_dim;
                    let g_off = t * ple_dim;
                    for d in 0..ple_dim {
                        let act = if is_silu {
                            silu(g[g_off + d])
                        } else {
                            gelu_pytorch_tanh(g[g_off + d])
                        };
                        g[g_off + d] = act * all_ple[ple_off + d];
                    }
                }
                let p = backend.linear(&g, &ple_blk.proj, None, seq_len);
                let p_normed =
                    backend.rmsnorm(&p, Some(ple_blk.post_norm.as_slice()), seq_len, hidden, eps);
                for i in 0..hidden_states.len() {
                    hidden_states[i] = residual[i] + p_normed[i];
                }
            }

            // Layer scalar (DiffusionGemma encoder uses `encoder_layer_scalar`)
            let scalar = if mode == ForwardMode::DiffusionEncoder {
                layer.encoder_layer_scalar
            } else {
                layer.layer_scalar
            };
            if scalar != 1.0 {
                for v in &mut hidden_states {
                    *v *= scalar;
                }
            }
        }

        if mode == ForwardMode::DiffusionDecoder {
            // Canvas KV is ephemeral: restore each layer's seq_len back to `past_len`.
            for kv in cache.layers.iter_mut().flatten() {
                kv.truncate_to(past_len);
            }
        } else {
            cache.seq_len += seq_len;
        }
        Ok(backend.rmsnorm(
            &hidden_states,
            Some(self.norm.as_slice()),
            seq_len,
            hidden,
            eps,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention(
        &self,
        attn: &TextAttention,
        layer_idx: usize,
        x: &[f32],
        cos: &[f32],
        sin: &[f32],
        seq_len: usize,
        past_len: usize,
        vision_block_ids: Option<&[i32]>,
        is_diffusion_canvas: bool,
        cache: &mut KvCache,
        backend: &Backend,
    ) -> Result<Vec<f32>> {
        let eps = self.config.rms_norm_eps;
        let head_dim = attn.head_dim;
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;

        let mut q = backend.linear(x, &attn.q_proj, None, seq_len);
        q = backend.rmsnorm(
            &q,
            Some(attn.q_norm.as_slice()),
            seq_len * num_heads,
            head_dim,
            eps,
        );
        apply_rope_inplace(&mut q, cos, sin, seq_len, num_heads, head_dim);

        let kv_layer_idx = match attn.kv_source_layer {
            Some(src) => src,
            None => {
                let k_proj = attn.k_proj.as_ref().ok_or_else(|| {
                    Error::Model(format!("layer {layer_idx} missing k_proj weights"))
                })?;
                let k_raw = backend.linear(x, k_proj, None, seq_len);
                let v_raw = if attn.use_k_eq_v {
                    k_raw.clone()
                } else {
                    let v_proj = attn.v_proj.as_ref().ok_or_else(|| {
                        Error::Model(format!("layer {layer_idx} missing v_proj weights"))
                    })?;
                    backend.linear(x, v_proj, None, seq_len)
                };

                let mut k = backend.rmsnorm(
                    &k_raw,
                    attn.k_norm.as_ref().map(|n| n.as_slice()),
                    seq_len * num_kv_heads,
                    head_dim,
                    eps,
                );
                apply_rope_inplace(&mut k, cos, sin, seq_len, num_kv_heads, head_dim);
                let v = backend.rmsnorm(&v_raw, None, seq_len * num_kv_heads, head_dim, eps);

                let kv = cache.layers[layer_idx].as_mut().ok_or_else(|| {
                    Error::Model(format!("layer {layer_idx} missing KV cache slot"))
                })?;
                let kv_dim = num_kv_heads * head_dim;
                let gpu_is_q8 = kv.kv_type == KvCacheType::Q8_0 && head_dim.is_multiple_of(32);
                match backend {
                    Backend::Metal(mt) if head_dim <= 512 => {
                        if kv.ring_cap > 0
                            && kv.seq_len == 0
                            && seq_len > kv.ring_cap.saturating_sub(kv.sliding_window)
                        {
                            kv.ring_cap = kv.sliding_window + seq_len;
                        }
                        let tok_bytes = if gpu_is_q8 {
                            (kv_dim / 32) * 34
                        } else {
                            kv_dim * 2
                        };
                        let (old_bytes, need_bytes, min_bytes) = if kv.ring_cap > 0 {
                            let ring_bytes = kv.ring_cap * tok_bytes;
                            (0, ring_bytes, ring_bytes)
                        } else {
                            (
                                kv.seq_len * tok_bytes,
                                (kv.seq_len + seq_len) * tok_bytes,
                                512 * tok_bytes,
                            )
                        };
                        mt.ensure_kv_buf(&mut kv.metal_k, old_bytes, need_bytes, min_bytes)?;
                        mt.ensure_kv_buf(&mut kv.metal_v, old_bytes, need_bytes, min_bytes)?;
                        let (mk, mv) = match (kv.metal_k.as_ref(), kv.metal_v.as_ref()) {
                            (Some(mk), Some(mv)) => (mk, mv),
                            _ => {
                                return Err(Error::Backend(
                                    "Metal KV buffer missing after allocation".into(),
                                ))
                            }
                        };
                        if gpu_is_q8 {
                            mt.append_kv_q8_0(
                                mk,
                                mv,
                                &k,
                                &v,
                                kv.seq_len,
                                seq_len,
                                kv_dim,
                                kv.ring_cap,
                            );
                        } else {
                            mt.append_kv_f16(
                                mk,
                                mv,
                                &k,
                                &v,
                                kv.seq_len,
                                seq_len,
                                kv_dim,
                                kv.ring_cap,
                            );
                        }
                        kv.seq_len += seq_len;
                    }
                    Backend::Vulkan(vk) if head_dim <= 512 && head_dim.is_multiple_of(2) => {
                        if kv.ring_cap > 0
                            && kv.seq_len == 0
                            && seq_len > kv.ring_cap.saturating_sub(kv.sliding_window)
                        {
                            kv.ring_cap = kv.sliding_window + seq_len;
                        }
                        let tok_u32s = if gpu_is_q8 {
                            num_kv_heads * (head_dim / 32) * 18
                        } else {
                            kv_dim
                        };
                        let (old_u32s, need_u32s, min_u32s) = if kv.ring_cap > 0 {
                            let ring_u32s = kv.ring_cap * tok_u32s;
                            (0, ring_u32s, ring_u32s)
                        } else {
                            (
                                kv.seq_len * tok_u32s,
                                (kv.seq_len + seq_len) * tok_u32s,
                                512 * tok_u32s,
                            )
                        };
                        vk.ensure_kv_buf(&mut kv.vk_kv, old_u32s, need_u32s, min_u32s)?;
                        let vk_kv = kv.vk_kv.as_ref().ok_or_else(|| {
                            Error::Backend("Vulkan KV buffer missing after allocation".into())
                        })?;
                        if gpu_is_q8 {
                            vk.append_kv_q8_0(
                                vk_kv,
                                &k,
                                &v,
                                kv.seq_len,
                                seq_len,
                                num_kv_heads,
                                head_dim,
                                kv.ring_cap,
                            );
                        } else {
                            vk.append_kv_f16(
                                vk_kv,
                                &k,
                                &v,
                                kv.seq_len,
                                seq_len,
                                num_kv_heads,
                                head_dim,
                                kv.ring_cap,
                            );
                        }
                        kv.seq_len += seq_len;
                    }
                    _ => {
                        kv.append(&k, &v, seq_len);
                    }
                }
                layer_idx
            }
        };

        let kv = cache.layers[kv_layer_idx].as_ref().ok_or_else(|| {
            Error::Model(format!(
                "KV source layer {kv_layer_idx} missing KV cache slot"
            ))
        })?;
        let total_kv = kv.seq_len;
        let sliding_window = if attn.is_sliding {
            if self.config.is_bidirectional_encoder {
                Some(self.config.sliding_window + 1)
            } else {
                Some(self.config.sliding_window)
            }
        } else {
            None
        };
        let all_bidir_vec = if self.config.is_bidirectional_encoder {
            Some(vec![0i32; seq_len])
        } else {
            None
        };
        let use_vision_bidir = if self.config.is_bidirectional_encoder {
            true
        } else {
            attn.is_sliding
                && self.config.use_bidirectional_attention.as_deref() == Some("vision")
                && vision_block_ids.is_some()
        };
        let bidir_ids = if is_diffusion_canvas {
            None
        } else if self.config.is_bidirectional_encoder {
            all_bidir_vec.as_deref()
        } else if use_vision_bidir {
            vision_block_ids
        } else {
            None
        };

        let kv_is_q8 = kv.kv_type == KvCacheType::Q8_0 && head_dim.is_multiple_of(32);
        let attn_out = match (
            backend,
            kv.metal_k.as_ref(),
            kv.metal_v.as_ref(),
            kv.vk_kv.as_ref(),
        ) {
            (Backend::Metal(mt), Some(mk), Some(mv), _) if head_dim <= 512 => mt.gqa_attention(
                &q,
                mk,
                mv,
                seq_len,
                past_len,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                sliding_window,
                bidir_ids,
                is_diffusion_canvas,
                kv.ring_cap,
                kv_is_q8,
            )?,
            (Backend::Vulkan(vk), _, _, Some(vk_kv))
                if head_dim <= 512
                    && head_dim.is_multiple_of(2)
                    && bidir_ids.is_none()
                    && !is_diffusion_canvas =>
            {
                vk.gqa_attention(
                    &q,
                    vk_kv,
                    seq_len,
                    past_len,
                    total_kv,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    sliding_window,
                    kv.ring_cap,
                    kv_is_q8,
                )?
            }
            (Backend::Vulkan(vk), _, _, Some(vk_kv)) => {
                // Multimodal vision-bidirectional or diffusion-canvas on Vulkan: unpack F16/Q8_0 KV for CPU mask.
                let stored_slots = if kv.ring_cap > 0 {
                    total_kv.min(kv.ring_cap)
                } else {
                    total_kv
                };
                let num_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                if kv_is_q8 {
                    let (kb, vb) =
                        vk.read_kv_q8_0_bytes(vk_kv, stored_slots, num_kv_heads, head_dim);
                    let kv_ref = crate::backend::cpu::CpuKvRef::Q8_0(&kb, &vb);
                    if is_diffusion_canvas {
                        crate::backend::cpu::diffusion_canvas_gqa_attention_kv(
                            &q,
                            kv_ref,
                            seq_len,
                            past_len,
                            total_kv,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            sliding_window,
                            kv.ring_cap,
                            num_threads,
                        )
                    } else {
                        crate::backend::cpu::causal_gqa_attention_kv(
                            &q,
                            kv_ref,
                            seq_len,
                            past_len,
                            total_kv,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            sliding_window,
                            bidir_ids,
                            kv.ring_cap,
                            num_threads,
                        )
                    }
                } else {
                    let (kb, vb) =
                        vk.read_kv_f16_bytes(vk_kv, stored_slots, num_kv_heads, head_dim);
                    let k_u16: Vec<u16> = kb
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    let v_u16: Vec<u16> = vb
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    let kv_ref = crate::backend::cpu::CpuKvRef::F16(&k_u16, &v_u16);
                    if is_diffusion_canvas {
                        crate::backend::cpu::diffusion_canvas_gqa_attention_kv(
                            &q,
                            kv_ref,
                            seq_len,
                            past_len,
                            total_kv,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            sliding_window,
                            kv.ring_cap,
                            num_threads,
                        )
                    } else {
                        crate::backend::cpu::causal_gqa_attention_kv(
                            &q,
                            kv_ref,
                            seq_len,
                            past_len,
                            total_kv,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            sliding_window,
                            bidir_ids,
                            kv.ring_cap,
                            num_threads,
                        )
                    }
                }
            }
            _ => {
                let num_threads = match backend {
                    Backend::Cpu { num_threads } => *num_threads,
                    _ => std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4),
                };
                if is_diffusion_canvas {
                    crate::backend::cpu::diffusion_canvas_gqa_attention_kv(
                        &q,
                        kv.cpu_kv_ref(),
                        seq_len,
                        past_len,
                        total_kv,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        sliding_window,
                        kv.ring_cap,
                        num_threads,
                    )
                } else {
                    crate::backend::cpu::causal_gqa_attention_kv(
                        &q,
                        kv.cpu_kv_ref(),
                        seq_len,
                        past_len,
                        total_kv,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        sliding_window,
                        bidir_ids,
                        kv.ring_cap,
                        num_threads,
                    )
                }
            }
        };

        Ok(backend.linear(&attn_out, &attn.o_proj, None, seq_len))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe(
        &self,
        moe: &TextMoE,
        residual: &[f32],
        seq_len: usize,
        hidden: usize,
        eps: f32,
        is_silu: bool,
        backend: &Backend,
    ) -> Vec<f32> {
        // 1. Router
        let mut r_in = backend.rmsnorm(residual, None, seq_len, hidden, eps);
        let root_inv = (hidden as f32).powf(-0.5);
        let r_scale = moe.router_scale.as_slice();
        for t in 0..seq_len {
            let row = &mut r_in[t * hidden..(t + 1) * hidden];
            for d in 0..hidden {
                row[d] *= r_scale[d] * root_inv;
            }
        }
        let mut scores = backend.linear(&r_in, &moe.router_proj, None, seq_len);

        // 2. Pre-feedforward layernorm 2 on residual
        let x2 = backend.rmsnorm(
            residual,
            Some(moe.pre_ff_norm_2.as_slice()),
            seq_len,
            hidden,
            eps,
        );

        let mut out = vec![0.0f32; seq_len * hidden];
        let per_exp = moe.per_expert_scale.as_slice();

        for t in 0..seq_len {
            let probs = &mut scores[t * moe.num_experts..(t + 1) * moe.num_experts];
            softmax_inplace(probs);

            // Find top-k experts
            let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(moe.top_k);

            let weight_sum: f32 = indexed.iter().map(|(_, p)| *p).sum();
            let x_tok = &x2[t * hidden..(t + 1) * hidden];
            let exp_ids: Vec<u32> = indexed.iter().map(|&(idx, _)| idx as u32).collect();
            let exp_wts: Vec<f32> = indexed
                .iter()
                .map(|&(idx, p)| (p / weight_sum) * per_exp[idx])
                .collect();
            let tok_out = backend.moe_top_k(
                x_tok,
                &moe.gate_up_exps,
                &moe.down_exps,
                &exp_ids,
                &exp_wts,
                moe.moe_inter,
                is_silu,
            );
            out[t * hidden..(t + 1) * hidden].copy_from_slice(&tok_out);
        }

        out
    }
}

pub(crate) fn compute_inv_freq(head_dim: usize, rope: &RopeParams) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    if rope.rope_type == "proportional" {
        let rope_angles = ((rope.partial_rotary_factor * head_dim as f64) / 2.0) as usize;
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rope_angles.min(half)) {
            let v = 1.0 / rope.rope_theta.powf((2 * i) as f64 / head_dim as f64);
            *slot = (v / rope.factor) as f32;
        }
    } else {
        for (i, slot) in inv_freq.iter_mut().enumerate().take(half) {
            let v = 1.0 / rope.rope_theta.powf((2 * i) as f64 / head_dim as f64);
            *slot = (v / rope.factor) as f32;
        }
    }
    inv_freq
}

pub(crate) fn compute_rope_cos_sin(
    past_len: usize,
    seq_len: usize,
    head_dim: usize,
    inv_freq: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; seq_len * head_dim];
    let mut sin = vec![0.0f32; seq_len * head_dim];
    for t in 0..seq_len {
        let pos = (past_len + t) as f32;
        let base = t * head_dim;
        for i in 0..half {
            let angle = pos * inv_freq[i];
            let (s, c) = angle.sin_cos();
            cos[base + i] = c;
            cos[base + half + i] = c;
            sin[base + i] = s;
            sin[base + half + i] = s;
        }
    }
    (cos, sin)
}

pub(crate) fn apply_rope_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    for t in 0..seq_len {
        let c_base = t * head_dim;
        for h in 0..num_heads {
            let x_base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[x_base + i];
                let x2 = x[x_base + half + i];
                let c1 = cos[c_base + i];
                let s1 = sin[c_base + i];
                let c2 = cos[c_base + half + i];
                let s2 = sin[c_base + half + i];
                x[x_base + i] = x1 * c1 - x2 * s1;
                x[x_base + half + i] = x2 * c2 + x1 * s2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_inv_freq_default_and_proportional_rope() {
        let default_rope = RopeParams {
            rope_theta: 10_000.0,
            rope_type: "default".into(),
            partial_rotary_factor: 1.0,
            factor: 2.0,
        };
        let freqs = compute_inv_freq(8, &default_rope);
        assert_eq!(freqs.len(), 4);
        // i=0 -> 1.0 / 2.0 = 0.5, strictly decreasing
        assert!((freqs[0] - 0.5).abs() < 1e-6);
        assert!(freqs.windows(2).all(|w| w[0] > w[1] && w[1] > 0.0));

        let prop_rope = RopeParams {
            rope_theta: 10_000.0,
            rope_type: "proportional".into(),
            partial_rotary_factor: 0.5,
            factor: 1.0,
        };
        let pfreqs = compute_inv_freq(8, &prop_rope);
        assert_eq!(pfreqs.len(), 4);
        assert!(pfreqs[0] > 0.0 && pfreqs[1] > 0.0);
        assert_eq!(pfreqs[2], 0.0);
        assert_eq!(pfreqs[3], 0.0);
    }

    #[test]
    fn apply_rope_inplace_preserves_norm_and_rotates_accurately() {
        let rope = RopeParams {
            rope_theta: 10_000.0,
            rope_type: "default".into(),
            partial_rotary_factor: 1.0,
            factor: 1.0,
        };
        let inv = compute_inv_freq(8, &rope);
        let (cos, sin) = compute_rope_cos_sin(0, 2, 8, &inv);

        let orig = vec![
            1.0f32, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5, // pos 0
            0.25, 0.75, -1.25, 2.0, -0.5, 1.0, 0.5, -1.5, // pos 1
        ];
        let mut rotated = orig.clone();
        apply_rope_inplace(&mut rotated, &cos, &sin, 2, 1, 8);

        // Position 0 has angle = 0 -> exact identity
        for i in 0..8 {
            assert!((rotated[i] - orig[i]).abs() < 1e-6);
        }
        // Position 1 rotation is orthogonal -> preserves L2 norm
        let norm_orig: f32 = orig[8..16].iter().map(|v| v * v).sum();
        let norm_rot: f32 = rotated[8..16].iter().map(|v| v * v).sum();
        assert!((norm_orig - norm_rot).abs() < 1e-5);
        // Position 1 must actually change values
        assert!((rotated[8] - orig[8]).abs() > 1e-3);
    }
}
