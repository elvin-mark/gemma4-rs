//! Gemma 4 Text Decoder (`Gemma4TextModel`) with PLE, KV Sharing, Sliding Window, Proportional RoPE, and MoE.

use crate::backend::cpu::{dot_f32, gelu_pytorch_tanh, silu, softmax_inplace};
use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::gguf::{dequantize_row, GgmlType, GgufFile};
use crate::formats::safetensors::SafeTensors;
use crate::model::config::{Gemma4TextConfig, RopeParams};

/// Per-layer KV cache storing `[seq_len, num_kv_heads * head_dim]` contiguous f32 tensors.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
}

impl LayerKvCache {
    fn new(num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            num_kv_heads,
            head_dim,
            seq_len: 0,
        }
    }

    fn append(&mut self, new_k: &[f32], new_v: &[f32], add_tokens: usize) {
        self.k.extend_from_slice(new_k);
        self.v.extend_from_slice(new_v);
        self.seq_len += add_tokens;
    }

    fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.seq_len = 0;
    }

    fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            let keep = new_seq_len * self.num_kv_heads * self.head_dim;
            self.k.truncate(keep);
            self.v.truncate(keep);
            self.seq_len = new_seq_len;
        }
    }
}

/// Full KV cache across all non-shared decoder layers.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<Option<LayerKvCache>>,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(config: &Gemma4TextConfig) -> Self {
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                if config.is_kv_shared_layer(i) {
                    None
                } else {
                    Some(LayerKvCache::new(
                        config.layer_num_kv_heads(i),
                        config.layer_head_dim(i),
                    ))
                }
            })
            .collect();
        Self { layers, seq_len: 0 }
    }

    pub fn clear(&mut self) {
        for c in self.layers.iter_mut().flatten() {
            c.clear();
        }
        self.seq_len = 0;
    }

    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            for c in self.layers.iter_mut().flatten() {
                c.truncate(new_seq_len);
            }
            self.seq_len = new_seq_len;
        }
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
    q_norm: Vec<f32>,
    k_proj: Option<WeightMatrix>,
    k_norm: Option<Vec<f32>>,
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
    router_scale: Vec<f32>,
    per_expert_scale: Vec<f32>,
    /// Per-expert fused `[2 * moe_inter, hidden_size]` weights (kept compressed in GPU VRAM / CPU RAM)
    gate_up_exps: Vec<WeightMatrix>,
    /// Per-expert `[hidden_size, moe_inter]` weights (kept compressed in GPU VRAM / CPU RAM)
    down_exps: Vec<WeightMatrix>,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    pre_ff_norm_2: Vec<f32>,
    post_ff_norm_1: Vec<f32>,
    post_ff_norm_2: Vec<f32>,
}

struct PerLayerInputBlock {
    gate: WeightMatrix,
    proj: WeightMatrix,
    post_norm: Vec<f32>,
}

struct DecoderLayer {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    post_feedforward_layernorm: Vec<f32>,
    self_attn: TextAttention,
    mlp: TextMlp,
    moe: Option<TextMoE>,
    ple: Option<PerLayerInputBlock>,
    layer_scalar: f32,
}

/// Compact row-addressable embedding table that keeps GGUF embeddings quantized in RAM
/// and dequantizes only the requested token rows on the fly (saving ~9–14 GB RAM on E2B/E4B).
pub enum EmbeddingTable {
    F32 {
        data: Vec<f32>,
        dim: usize,
    },
    Quantized {
        ggml_type: GgmlType,
        data: Vec<u8>,
        cols: usize,
        sub_rows: usize,
        sub_row_bytes: usize,
        dim: usize,
    },
}

impl EmbeddingTable {
    pub fn from_f32(data: Vec<f32>, dim: usize) -> Self {
        Self::F32 { data, dim }
    }

    pub fn from_gguf(gguf: &GgufFile, name: &str, dim: usize) -> Result<Self> {
        let (info, raw) = gguf.tensor_raw(name)?;
        if info.ggml_type == GgmlType::F32 {
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            return Ok(Self::F32 { data, dim });
        }
        let cols = *info.dims.first().unwrap_or(&dim);
        let sub_rows = dim / cols;
        debug_assert_eq!(sub_rows * cols, dim);
        let sub_row_bytes = info.ggml_type.row_bytes(cols);
        Ok(Self::Quantized {
            ggml_type: info.ggml_type,
            data: raw.to_vec(),
            cols,
            sub_rows,
            sub_row_bytes,
            dim,
        })
    }

    pub fn lookup_scaled(&self, idx: usize, scale: f32, dst: &mut [f32]) {
        match self {
            Self::F32 { data, dim } => {
                let src = &data[idx * dim..(idx + 1) * dim];
                for (o, &v) in dst.iter_mut().zip(src.iter()) {
                    *o = v * scale;
                }
            }
            Self::Quantized {
                ggml_type,
                data,
                cols,
                sub_rows,
                sub_row_bytes,
                ..
            } => {
                let token_bytes = sub_rows * sub_row_bytes;
                let base = idx * token_bytes;
                for s in 0..*sub_rows {
                    let src = &data[base + s * sub_row_bytes..base + (s + 1) * sub_row_bytes];
                    let out = &mut dst[s * cols..(s + 1) * cols];
                    dequantize_row(src, *ggml_type, out);
                }
                for o in dst.iter_mut() {
                    *o *= scale;
                }
            }
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32 { data, .. } => data.clone(),
            Self::Quantized {
                data,
                sub_rows,
                sub_row_bytes,
                dim,
                ..
            } => {
                let token_bytes = sub_rows * sub_row_bytes;
                let vocab = data.len() / token_bytes;
                let mut out = vec![0.0f32; vocab * dim];
                for idx in 0..vocab {
                    self.lookup_scaled(idx, 1.0, &mut out[idx * dim..(idx + 1) * dim]);
                }
                out
            }
        }
    }
}

struct PleModelWeights {
    embed_tokens_per_layer: EmbeddingTable, // [vocab_ple, num_layers * ple_dim]
    per_layer_model_projection: WeightMatrix,
    per_layer_projection_norm: Vec<f32>,
}

pub struct Gemma4TextModel {
    pub config: Gemma4TextConfig,
    pub embed_tokens: EmbeddingTable, // [vocab_size, hidden_size]
    ple_weights: Option<PleModelWeights>,
    layers: Vec<DecoderLayer>,
    norm: Vec<f32>,
    sliding_inv_freq: Vec<f32>,
    full_inv_freq: Vec<f32>,
}

impl Gemma4TextModel {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4TextConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let (_, embed_tokens_f32) = st.load_f32(&format!("{prefix}.embed_tokens.weight"))?;
        let embed_tokens = EmbeddingTable::from_f32(embed_tokens_f32, config.hidden_size);

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let (_, embed_tokens_per_layer_f32) =
                st.load_f32(&format!("{prefix}.embed_tokens_per_layer.weight"))?;
            let embed_tokens_per_layer = EmbeddingTable::from_f32(
                embed_tokens_per_layer_f32,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
            );
            let (ps, pw) = st.load_f32(&format!("{prefix}.per_layer_model_projection.weight"))?;
            let per_layer_model_projection = WeightMatrix::new(ps[0], ps[1], pw, backend)?;
            let (_, per_layer_projection_norm) =
                st.load_f32(&format!("{prefix}.per_layer_projection_norm.weight"))?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
            })
        } else {
            None
        };

        // Determine the last non-sharing layer index for each layer_type
        let first_shared = config.first_kv_shared_layer_idx();
        let last_non_shared = |ltype: &str| -> Option<usize> {
            (0..first_shared)
                .rev()
                .find(|&idx| config.layer_types[idx] == ltype)
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            let is_sliding = config.layer_types[i] == "sliding_attention";
            let is_shared = config.is_kv_shared_layer(i);
            let head_dim = config.layer_head_dim(i);
            let num_kv_heads = config.layer_num_kv_heads(i);
            let use_k_eq_v = config.attention_k_eq_v && !is_sliding;

            let (qs, qw) = st.load_f32(&format!("{lp}.self_attn.q_proj.weight"))?;
            let q_proj = WeightMatrix::new(qs[0], qs[1], qw, backend)?;
            let q_norm = st.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?.1;
            let (os, ow) = st.load_f32(&format!("{lp}.self_attn.o_proj.weight"))?;
            let o_proj = WeightMatrix::new(os[0], os[1], ow, backend)?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let (ks, kw) = st.load_f32(&format!("{lp}.self_attn.k_proj.weight"))?;
                let kp = WeightMatrix::new(ks[0], ks[1], kw, backend)?;
                let kn = st.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?.1;
                let vp = if use_k_eq_v {
                    None
                } else {
                    let (vs, vw) = st.load_f32(&format!("{lp}.self_attn.v_proj.weight"))?;
                    Some(WeightMatrix::new(vs[0], vs[1], vw, backend)?)
                };
                (Some(kp), Some(kn), vp, None)
            };

            let self_attn = TextAttention {
                is_sliding,
                head_dim,
                num_heads: config.num_attention_heads,
                num_kv_heads,
                use_k_eq_v,
                kv_source_layer,
                q_proj,
                q_norm,
                k_proj,
                k_norm,
                v_proj,
                o_proj,
            };

            let (gs, gw) = st.load_f32(&format!("{lp}.mlp.gate_proj.weight"))?;
            let (us, uw) = st.load_f32(&format!("{lp}.mlp.up_proj.weight"))?;
            let (ds, dw) = st.load_f32(&format!("{lp}.mlp.down_proj.weight"))?;
            let mlp = TextMlp {
                gate_proj: WeightMatrix::new(gs[0], gs[1], gw, backend)?,
                up_proj: WeightMatrix::new(us[0], us[1], uw, backend)?,
                down_proj: WeightMatrix::new(ds[0], ds[1], dw, backend)?,
            };

            let moe = if config.enable_moe_block {
                let (rps, rpw) = st.load_f32(&format!("{lp}.router.proj.weight"))?;
                let router_proj = WeightMatrix::new(rps[0], rps[1], rpw, backend)?;
                let router_scale = st.load_f32(&format!("{lp}.router.scale"))?.1;
                let per_expert_scale = st.load_f32(&format!("{lp}.router.per_expert_scale"))?.1;
                let (_, gate_up_flat) = st.load_f32(&format!("{lp}.experts.gate_up_proj"))?;
                let (_, down_flat) = st.load_f32(&format!("{lp}.experts.down_proj"))?;
                let gu_stride = 2 * config.moe_intermediate_size * config.hidden_size;
                let d_stride = config.hidden_size * config.moe_intermediate_size;
                let mut gate_up_exps = Vec::with_capacity(config.num_experts);
                let mut down_exps = Vec::with_capacity(config.num_experts);
                for e in 0..config.num_experts {
                    gate_up_exps.push(WeightMatrix::new(
                        2 * config.moe_intermediate_size,
                        config.hidden_size,
                        gate_up_flat[e * gu_stride..(e + 1) * gu_stride].to_vec(),
                        backend,
                    )?);
                    down_exps.push(WeightMatrix::new(
                        config.hidden_size,
                        config.moe_intermediate_size,
                        down_flat[e * d_stride..(e + 1) * d_stride].to_vec(),
                        backend,
                    )?);
                }
                Some(TextMoE {
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    gate_up_exps,
                    down_exps,
                    num_experts: config.num_experts,
                    top_k: config.top_k_experts,
                    moe_inter: config.moe_intermediate_size,
                    pre_ff_norm_2: st
                        .load_f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"))?
                        .1,
                    post_ff_norm_1: st
                        .load_f32(&format!("{lp}.post_feedforward_layernorm_1.weight"))?
                        .1,
                    post_ff_norm_2: st
                        .load_f32(&format!("{lp}.post_feedforward_layernorm_2.weight"))?
                        .1,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                let (pgs, pgw) = st.load_f32(&format!("{lp}.per_layer_input_gate.weight"))?;
                let (pps, ppw) = st.load_f32(&format!("{lp}.per_layer_projection.weight"))?;
                let post_norm = st
                    .load_f32(&format!("{lp}.post_per_layer_input_norm.weight"))?
                    .1;
                Some(PerLayerInputBlock {
                    gate: WeightMatrix::new(pgs[0], pgs[1], pgw, backend)?,
                    proj: WeightMatrix::new(pps[0], pps[1], ppw, backend)?,
                    post_norm,
                })
            } else {
                None
            };

            let layer_scalar = st
                .load_scalar_f32(&format!("{lp}.layer_scalar"))
                .unwrap_or(1.0);

            layers.push(DecoderLayer {
                input_layernorm: st.load_f32(&format!("{lp}.input_layernorm.weight"))?.1,
                post_attention_layernorm: st
                    .load_f32(&format!("{lp}.post_attention_layernorm.weight"))?
                    .1,
                pre_feedforward_layernorm: st
                    .load_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?
                    .1,
                post_feedforward_layernorm: st
                    .load_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?
                    .1,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = st.load_f32(&format!("{prefix}.norm.weight"))?.1;
        let sliding_inv_freq = compute_inv_freq(config.head_dim, &config.sliding_rope);
        let full_inv_freq = compute_inv_freq(config.global_head_dim, &config.full_rope);

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
        })
    }

    pub fn load_gguf(gguf: &GgufFile, config: Gemma4TextConfig, backend: &Backend) -> Result<Self> {
        let load_wm = |name: &str| -> Result<WeightMatrix> {
            let (info, raw) = gguf.tensor_raw(name)?;
            let in_f = info.dims[0];
            let out_f = info.dims[1];
            WeightMatrix::from_quantized(out_f, in_f, info.ggml_type, raw.to_vec(), backend)
        };

        let embed_tokens =
            EmbeddingTable::from_gguf(gguf, "token_embd.weight", config.hidden_size)?;

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let packed_dim = config.num_hidden_layers * config.hidden_size_per_layer_input;
            let embed_tokens_per_layer =
                EmbeddingTable::from_gguf(gguf, "per_layer_token_embd.weight", packed_dim)?;
            let per_layer_model_projection = load_wm("per_layer_model_proj.weight")?;
            let (_, per_layer_projection_norm) = gguf.load_f32("per_layer_proj_norm.weight")?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
            })
        } else {
            None
        };

        let first_shared = config.first_kv_shared_layer_idx();
        let last_non_shared = |ltype: &str| -> Option<usize> {
            (0..first_shared)
                .rev()
                .find(|&idx| config.layer_types[idx] == ltype)
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let is_sliding = config.layer_types[i] == "sliding_attention";
            let is_shared = config.is_kv_shared_layer(i);
            let head_dim = config.layer_head_dim(i);
            let num_kv_heads = config.layer_num_kv_heads(i);
            let use_k_eq_v = config.attention_k_eq_v && !is_sliding;

            let q_proj = load_wm(&format!("blk.{i}.attn_q.weight"))?;
            let q_norm = gguf.load_f32(&format!("blk.{i}.attn_q_norm.weight"))?.1;
            let o_proj = load_wm(&format!("blk.{i}.attn_output.weight"))?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let kp = load_wm(&format!("blk.{i}.attn_k.weight"))?;
                let kn = gguf.load_f32(&format!("blk.{i}.attn_k_norm.weight"))?.1;
                let vp = if use_k_eq_v || !gguf.contains(&format!("blk.{i}.attn_v.weight")) {
                    None
                } else {
                    Some(load_wm(&format!("blk.{i}.attn_v.weight"))?)
                };
                (Some(kp), Some(kn), vp, None)
            };

            let self_attn = TextAttention {
                is_sliding,
                head_dim,
                num_heads: config.num_attention_heads,
                num_kv_heads,
                use_k_eq_v: k_proj.is_some() && v_proj.is_none(),
                kv_source_layer,
                q_proj,
                q_norm,
                k_proj,
                k_norm,
                v_proj,
                o_proj,
            };

            let mlp = TextMlp {
                gate_proj: load_wm(&format!("blk.{i}.ffn_gate.weight"))?,
                up_proj: load_wm(&format!("blk.{i}.ffn_up.weight"))?,
                down_proj: load_wm(&format!("blk.{i}.ffn_down.weight"))?,
            };

            let moe = if config.enable_moe_block {
                let router_proj = load_wm(&format!("blk.{i}.ffn_gate_inp.weight"))?;
                let router_scale = gguf.load_f32(&format!("blk.{i}.ffn_gate_inp.scale"))?.1;
                let per_expert_scale = if gguf.contains(&format!("blk.{i}.ffn_down_exps.scale")) {
                    gguf.load_f32(&format!("blk.{i}.ffn_down_exps.scale"))?.1
                } else {
                    vec![1.0f32; config.num_experts]
                };

                let gate_up_exps = if gguf.contains(&format!("blk.{i}.ffn_gate_up_exps.weight")) {
                    let (info, raw) =
                        gguf.tensor_raw(&format!("blk.{i}.ffn_gate_up_exps.weight"))?;
                    WeightMatrix::from_quantized_packed_slices(
                        config.num_experts,
                        info.dims[1],
                        info.dims[0],
                        info.ggml_type,
                        raw,
                        backend,
                    )?
                } else {
                    let (gi, graw) = gguf.tensor_raw(&format!("blk.{i}.ffn_gate_exps.weight"))?;
                    let (ui, uraw) = gguf.tensor_raw(&format!("blk.{i}.ffn_up_exps.weight"))?;
                    let rows = gi.dims[1];
                    let cols = gi.dims[0];
                    if gi.ggml_type == ui.ggml_type {
                        let exp_bytes = rows * gi.ggml_type.row_bytes(cols);
                        let mut packed = Vec::with_capacity(exp_bytes * 2 * config.num_experts);
                        for e in 0..config.num_experts {
                            packed.extend_from_slice(&graw[e * exp_bytes..(e + 1) * exp_bytes]);
                            packed.extend_from_slice(&uraw[e * exp_bytes..(e + 1) * exp_bytes]);
                        }
                        WeightMatrix::from_quantized_packed_slices(
                            config.num_experts,
                            rows * 2,
                            cols,
                            gi.ggml_type,
                            &packed,
                            backend,
                        )?
                    } else {
                        let g = gguf.load_f32(&format!("blk.{i}.ffn_gate_exps.weight"))?.1;
                        let u = gguf.load_f32(&format!("blk.{i}.ffn_up_exps.weight"))?.1;
                        let stride = rows * cols;
                        let mut exps = Vec::with_capacity(config.num_experts);
                        for e in 0..config.num_experts {
                            let mut combined = Vec::with_capacity(stride * 2);
                            combined.extend_from_slice(&g[e * stride..(e + 1) * stride]);
                            combined.extend_from_slice(&u[e * stride..(e + 1) * stride]);
                            exps.push(WeightMatrix::new(rows * 2, cols, combined, backend)?);
                        }
                        exps
                    }
                };

                let (di, draw) = gguf.tensor_raw(&format!("blk.{i}.ffn_down_exps.weight"))?;
                let down_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    di.dims[1],
                    di.dims[0],
                    di.ggml_type,
                    draw,
                    backend,
                )?;

                Some(TextMoE {
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    gate_up_exps,
                    down_exps,
                    num_experts: config.num_experts,
                    top_k: config.top_k_experts,
                    moe_inter: config.moe_intermediate_size,
                    pre_ff_norm_2: gguf.load_f32(&format!("blk.{i}.pre_ffw_norm_2.weight"))?.1,
                    post_ff_norm_1: gguf.load_f32(&format!("blk.{i}.post_ffw_norm_1.weight"))?.1,
                    post_ff_norm_2: gguf.load_f32(&format!("blk.{i}.post_ffw_norm_2.weight"))?.1,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                Some(PerLayerInputBlock {
                    gate: load_wm(&format!("blk.{i}.inp_gate.weight"))?,
                    proj: load_wm(&format!("blk.{i}.proj.weight"))?,
                    post_norm: gguf.load_f32(&format!("blk.{i}.post_norm.weight"))?.1,
                })
            } else {
                None
            };

            let layer_scalar = gguf
                .load_scalar_f32(&format!("blk.{i}.layer_output_scale.weight"))
                .unwrap_or(1.0);

            layers.push(DecoderLayer {
                input_layernorm: gguf.load_f32(&format!("blk.{i}.attn_norm.weight"))?.1,
                post_attention_layernorm: gguf
                    .load_f32(&format!("blk.{i}.post_attention_norm.weight"))?
                    .1,
                pre_feedforward_layernorm: gguf.load_f32(&format!("blk.{i}.ffn_norm.weight"))?.1,
                post_feedforward_layernorm: gguf
                    .load_f32(&format!("blk.{i}.post_ffw_norm.weight"))?
                    .1,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = gguf.load_f32("output_norm.weight")?.1;
        let sliding_inv_freq = compute_inv_freq(config.head_dim, &config.sliding_rope);

        // If GGUF stores `rope_freqs.weight`, apply its exact frequency divisors (matches llama.cpp)
        let full_inv_freq = if gguf.contains("rope_freqs.weight") {
            let (_, rf) = gguf.load_f32("rope_freqs.weight")?;
            let base = config.full_rope.rope_theta;
            let dim = config.global_head_dim;
            rf.iter()
                .enumerate()
                .map(|(i, &div)| {
                    if div > 1e10 || !div.is_finite() || div == 0.0 {
                        0.0
                    } else {
                        ((1.0 / base.powf((2 * i) as f64 / dim as f64)) / div as f64) as f32
                    }
                })
                .collect()
        } else {
            compute_inv_freq(config.global_head_dim, &config.full_rope)
        };

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
        })
    }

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
        let num_layers = self.config.num_hidden_layers;
        let ple_dim = self.config.hidden_size_per_layer_input;
        let packed_dim = num_layers * ple_dim;
        let scale = (ple_dim as f32).sqrt();

        let mut out = vec![0.0f32; llm_input_ids.len() * packed_dim];
        for (t, &id) in llm_input_ids.iter().enumerate() {
            let idx = (id as usize).min(self.config.vocab_size_per_layer_input - 1);
            let dst = &mut out[t * packed_dim..(t + 1) * packed_dim];
            ple_w.embed_tokens_per_layer.lookup_scaled(idx, scale, dst);
        }
        Some(out)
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
    ) -> Vec<f32> {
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
                Some(&ple_w.per_layer_projection_norm),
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
        let (sliding_cos, sliding_sin) =
            compute_rope_cos_sin(past_len, seq_len, cfg.head_dim, &self.sliding_inv_freq);
        let (full_cos, full_sin) =
            compute_rope_cos_sin(past_len, seq_len, cfg.global_head_dim, &self.full_inv_freq);

        let mut hidden_states = inputs_embeds.to_vec();
        let ple_dim = cfg.hidden_size_per_layer_input;
        let num_layers = cfg.num_hidden_layers;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(
                &hidden_states,
                Some(&layer.input_layernorm),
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
                cache,
                backend,
            );
            let attn_normed = backend.rmsnorm(
                &attn_out,
                Some(&layer.post_attention_layernorm),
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
                Some(&layer.pre_feedforward_layernorm),
                seq_len,
                hidden,
                eps,
            );
            let gate = backend.linear(&mlp_in, &layer.mlp.gate_proj, None, seq_len);
            let up = backend.linear(&mlp_in, &layer.mlp.up_proj, None, seq_len);
            let gated = backend.geglu(&gate, &up, is_silu);
            let mut ff_out = backend.linear(&gated, &layer.mlp.down_proj, None, seq_len);

            if let Some(moe) = &layer.moe {
                let h1 = backend.rmsnorm(&ff_out, Some(&moe.post_ff_norm_1), seq_len, hidden, eps);
                let h2_raw = self.run_moe(moe, &residual, seq_len, hidden, eps, is_silu, backend);
                let h2 = backend.rmsnorm(&h2_raw, Some(&moe.post_ff_norm_2), seq_len, hidden, eps);
                ff_out = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            }

            let ff_normed = backend.rmsnorm(
                &ff_out,
                Some(&layer.post_feedforward_layernorm),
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
                let p_normed = backend.rmsnorm(&p, Some(&ple_blk.post_norm), seq_len, hidden, eps);
                for i in 0..hidden_states.len() {
                    hidden_states[i] = residual[i] + p_normed[i];
                }
            }

            // Layer scalar
            if layer.layer_scalar != 1.0 {
                for v in &mut hidden_states {
                    *v *= layer.layer_scalar;
                }
            }
        }

        cache.seq_len += seq_len;
        backend.rmsnorm(&hidden_states, Some(&self.norm), seq_len, hidden, eps)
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
        cache: &mut KvCache,
        backend: &Backend,
    ) -> Vec<f32> {
        let eps = self.config.rms_norm_eps;
        let head_dim = attn.head_dim;
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;
        let kv_groups = num_heads / num_kv_heads;

        let mut q = backend.linear(x, &attn.q_proj, None, seq_len);
        q = backend.rmsnorm(&q, Some(&attn.q_norm), seq_len * num_heads, head_dim, eps);
        apply_rope_inplace(&mut q, cos, sin, seq_len, num_heads, head_dim);

        let kv_layer_idx = match attn.kv_source_layer {
            Some(src) => src,
            None => {
                let k_raw = backend.linear(x, attn.k_proj.as_ref().unwrap(), None, seq_len);
                let v_raw = if attn.use_k_eq_v {
                    k_raw.clone()
                } else {
                    backend.linear(x, attn.v_proj.as_ref().unwrap(), None, seq_len)
                };

                let mut k = backend.rmsnorm(
                    &k_raw,
                    attn.k_norm.as_deref(),
                    seq_len * num_kv_heads,
                    head_dim,
                    eps,
                );
                apply_rope_inplace(&mut k, cos, sin, seq_len, num_kv_heads, head_dim);
                let v = backend.rmsnorm(&v_raw, None, seq_len * num_kv_heads, head_dim, eps);

                cache.layers[layer_idx]
                    .as_mut()
                    .unwrap()
                    .append(&k, &v, seq_len);
                layer_idx
            }
        };

        let kv = cache.layers[kv_layer_idx].as_ref().unwrap();
        let total_kv = kv.seq_len;
        let sliding_window = if attn.is_sliding {
            Some(self.config.sliding_window)
        } else {
            None
        };
        let use_vision_bidir = attn.is_sliding
            && self.config.use_bidirectional_attention.as_deref() == Some("vision")
            && past_len == 0
            && vision_block_ids.is_some();

        let mut attn_out = vec![0.0f32; seq_len * num_heads * head_dim];
        let mut scores = vec![0.0f32; total_kv];

        for h in 0..num_heads {
            let kvh = h / kv_groups;
            for qi in 0..seq_len {
                let q_pos = past_len + qi;
                let q_vec =
                    &q[(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];

                for ki in 0..total_kv {
                    let allowed = if use_vision_bidir {
                        let bids = vision_block_ids.unwrap();
                        let causal = ki <= q_pos;
                        let same_block = bids[qi] >= 0 && bids[qi] == bids[ki];
                        let in_win = match sliding_window {
                            Some(w) => {
                                if q_pos >= ki {
                                    q_pos - ki < w
                                } else {
                                    ki - q_pos < w
                                }
                            }
                            None => true,
                        };
                        (causal || same_block) && in_win
                    } else {
                        let causal = ki <= q_pos;
                        let in_win = match sliding_window {
                            Some(w) => q_pos >= ki && (q_pos - ki) < w,
                            None => true,
                        };
                        causal && in_win
                    };

                    if allowed {
                        let k_vec = &kv.k[(ki * num_kv_heads + kvh) * head_dim
                            ..(ki * num_kv_heads + kvh + 1) * head_dim];
                        scores[ki] = dot_f32(q_vec, k_vec);
                    } else {
                        scores[ki] = f32::NEG_INFINITY;
                    }
                }

                softmax_inplace(&mut scores);
                let o_vec = &mut attn_out
                    [(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];
                for ki in 0..total_kv {
                    let w = scores[ki];
                    if w == 0.0 {
                        continue;
                    }
                    let v_vec = &kv.v[(ki * num_kv_heads + kvh) * head_dim
                        ..(ki * num_kv_heads + kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        o_vec[d] += w * v_vec[d];
                    }
                }
            }
        }

        backend.linear(&attn_out, &attn.o_proj, None, seq_len)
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
        for t in 0..seq_len {
            let row = &mut r_in[t * hidden..(t + 1) * hidden];
            for d in 0..hidden {
                row[d] *= moe.router_scale[d] * root_inv;
            }
        }
        let mut scores = backend.linear(&r_in, &moe.router_proj, None, seq_len);

        // 2. Pre-feedforward layernorm 2 on residual
        let x2 = backend.rmsnorm(residual, Some(&moe.pre_ff_norm_2), seq_len, hidden, eps);

        let mut out = vec![0.0f32; seq_len * hidden];

        for t in 0..seq_len {
            let probs = &mut scores[t * moe.num_experts..(t + 1) * moe.num_experts];
            softmax_inplace(probs);

            // Find top-k experts
            let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(moe.top_k);

            let weight_sum: f32 = indexed.iter().map(|(_, p)| *p).sum();
            let x_tok = &x2[t * hidden..(t + 1) * hidden];
            let dst = &mut out[t * hidden..(t + 1) * hidden];

            for (expert_idx, prob) in indexed {
                let w = (prob / weight_sum) * moe.per_expert_scale[expert_idx];
                let gu = backend.linear(x_tok, &moe.gate_up_exps[expert_idx], None, 1);
                let gate = &gu[..moe.moe_inter];
                let up = &gu[moe.moe_inter..];
                let act = backend.geglu(gate, up, is_silu);
                let exp_out = backend.linear(&act, &moe.down_exps[expert_idx], None, 1);
                for d in 0..hidden {
                    dst[d] += w * exp_out[d];
                }
            }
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
