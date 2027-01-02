//! Safetensors and GGUF weight loading for `Gemma4TextModel`.

use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::gguf::{GgmlType, GgufFile};
use crate::formats::safetensors::SafeTensors;
use crate::model::config::Gemma4TextConfig;
use crate::model::text::embedding::EmbeddingTable;

use super::{
    compute_inv_freq, DecoderLayer, Gemma4TextModel, GpuNorm, PerLayerInputBlock, PleModelWeights,
    TextAttention, TextMlp, TextMoE,
};

impl Gemma4TextModel {
    fn resolve_cpu_moe_config(
        config: &Gemma4TextConfig,
        backend: &Backend,
        n_cpu_moe: usize,
        cpu_threads: Option<usize>,
    ) -> (usize, usize) {
        let threads = match backend {
            Backend::Cpu { num_threads } => *num_threads,
            _ => cpu_threads
                .filter(|&n| n > 0)
                .unwrap_or_else(crate::backend::cpu::default_cpu_threads),
        };
        if n_cpu_moe == 0 || !config.enable_moe_block {
            return (0, threads);
        }
        match backend {
            Backend::Cuda(_) | Backend::Vulkan(_) => {
                (n_cpu_moe.min(config.num_hidden_layers), threads)
            }
            Backend::Metal(_) => {
                eprintln!(
                    "Note: --cpu-moe / --n-cpu-moe is ignored on Apple Metal (Unified Memory shares RAM with GPU)."
                );
                (0, threads)
            }
            Backend::Cpu { .. } => (0, threads),
        }
    }

    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4TextConfig,
        backend: &Backend,
    ) -> Result<Self> {
        Self::load_with_options(st, prefix, config, backend, 0, None)
    }

    pub fn load_with_options(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4TextConfig,
        backend: &Backend,
        n_cpu_moe: usize,
        cpu_threads: Option<usize>,
    ) -> Result<Self> {
        let (effective_cpu_moe, cpu_threads) =
            Self::resolve_cpu_moe_config(&config, backend, n_cpu_moe, cpu_threads);
        let cpu_exp_backend = Backend::Cpu {
            num_threads: cpu_threads,
        };
        let (_, embed_tokens_f32) = st.load_f32(&format!("{prefix}.embed_tokens.weight"))?;
        let embed_tokens = EmbeddingTable::from_f32(embed_tokens_f32, config.hidden_size);

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let tok_ple_key = format!("{prefix}.embed_tokens_per_layer.weight");
            let embed_tokens_per_layer = if st.contains(&tok_ple_key) {
                let (_, embed_tokens_per_layer_f32) = st.load_f32(&tok_ple_key)?;
                Some(EmbeddingTable::from_f32(
                    embed_tokens_per_layer_f32,
                    config.num_hidden_layers * config.hidden_size_per_layer_input,
                ))
            } else {
                None
            };
            // EmbeddingGemma 2 nests projection-only PLE under `{prefix}.ple.*`.
            let ple_prefix =
                if st.contains(&format!("{prefix}.ple.per_layer_model_projection.weight")) {
                    format!("{prefix}.ple")
                } else {
                    prefix.to_string()
                };
            let (ps, pw) =
                st.load_f32(&format!("{ple_prefix}.per_layer_model_projection.weight"))?;
            let per_layer_model_projection = WeightMatrix::new(ps[0], ps[1], pw, backend)?;
            let (_, per_layer_projection_norm) =
                st.load_f32(&format!("{ple_prefix}.per_layer_projection_norm.weight"))?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm: GpuNorm::new(per_layer_projection_norm, backend)?,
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
            let q_norm = GpuNorm::new(
                st.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?.1,
                backend,
            )?;
            let (os, ow) = st.load_f32(&format!("{lp}.self_attn.o_proj.weight"))?;
            let o_proj = WeightMatrix::new(os[0], os[1], ow, backend)?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let (ks, kw) = st.load_f32(&format!("{lp}.self_attn.k_proj.weight"))?;
                let kp = WeightMatrix::new(ks[0], ks[1], kw, backend)?;
                let kn = GpuNorm::new(
                    st.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?.1,
                    backend,
                )?;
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
                let moe_on_cpu = i < effective_cpu_moe;
                let exp_backend = if moe_on_cpu {
                    &cpu_exp_backend
                } else {
                    backend
                };
                let (rps, rpw) = st.load_f32(&format!("{lp}.router.proj.weight"))?;
                let router_proj = WeightMatrix::new(rps[0], rps[1], rpw, backend)?;
                let router_scale =
                    GpuNorm::new(st.load_f32(&format!("{lp}.router.scale"))?.1, backend)?;
                let per_expert_scale = GpuNorm::new(
                    st.load_f32(&format!("{lp}.router.per_expert_scale"))?.1,
                    backend,
                )?;
                let (_, gate_up_flat) = st.load_f32(&format!("{lp}.experts.gate_up_proj"))?;
                let (_, down_flat) = st.load_f32(&format!("{lp}.experts.down_proj"))?;
                let gu_bytes: Vec<u8> = gate_up_flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let dn_bytes: Vec<u8> = down_flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let gate_up_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    2 * config.moe_intermediate_size,
                    config.hidden_size,
                    GgmlType::F32,
                    &gu_bytes,
                    exp_backend,
                )?;
                let down_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    config.hidden_size,
                    config.moe_intermediate_size,
                    GgmlType::F32,
                    &dn_bytes,
                    exp_backend,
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
                    cpu_offloaded: moe_on_cpu,
                    pre_ff_norm_2: GpuNorm::new(
                        st.load_f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"))?
                            .1,
                        backend,
                    )?,
                    post_ff_norm_1: GpuNorm::new(
                        st.load_f32(&format!("{lp}.post_feedforward_layernorm_1.weight"))?
                            .1,
                        backend,
                    )?,
                    post_ff_norm_2: GpuNorm::new(
                        st.load_f32(&format!("{lp}.post_feedforward_layernorm_2.weight"))?
                            .1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                // EmbeddingGemma 2 nests layer PLE under `{lp}.ple_block.*`.
                let pb = if st.contains(&format!("{lp}.ple_block.per_layer_input_gate.weight")) {
                    format!("{lp}.ple_block")
                } else {
                    lp.clone()
                };
                let (pgs, pgw) = st.load_f32(&format!("{pb}.per_layer_input_gate.weight"))?;
                let (pps, ppw) = st.load_f32(&format!("{pb}.per_layer_projection.weight"))?;
                let post_norm = GpuNorm::new(
                    st.load_f32(&format!("{pb}.post_per_layer_input_norm.weight"))?
                        .1,
                    backend,
                )?;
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
                input_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.input_layernorm.weight"))?.1,
                    backend,
                )?,
                post_attention_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.post_attention_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                pre_feedforward_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                post_feedforward_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = GpuNorm::new(st.load_f32(&format!("{prefix}.norm.weight"))?.1, backend)?;
        let sliding_inv_freq = GpuNorm::new(
            compute_inv_freq(config.head_dim, &config.sliding_rope),
            backend,
        )?;
        let full_inv_freq = GpuNorm::new(
            compute_inv_freq(config.global_head_dim, &config.full_rope),
            backend,
        )?;

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
            cpu_moe_layers: effective_cpu_moe,
            cpu_threads,
        })
    }

    pub fn load_gguf(gguf: &GgufFile, config: Gemma4TextConfig, backend: &Backend) -> Result<Self> {
        Self::load_gguf_with_options(gguf, config, backend, 0, None)
    }

    pub fn load_gguf_with_options(
        gguf: &GgufFile,
        config: Gemma4TextConfig,
        backend: &Backend,
        n_cpu_moe: usize,
        cpu_threads: Option<usize>,
    ) -> Result<Self> {
        let (effective_cpu_moe, cpu_threads) =
            Self::resolve_cpu_moe_config(&config, backend, n_cpu_moe, cpu_threads);
        let cpu_exp_backend = Backend::Cpu {
            num_threads: cpu_threads,
        };
        let load_wm = |name: &str| -> Result<WeightMatrix> {
            let (info, raw) = gguf.tensor_shared(name)?;
            let in_f = info.dims[0];
            let out_f = info.dims[1];
            WeightMatrix::from_shared_quantized(out_f, in_f, info.ggml_type, raw, backend)
        };

        let embed_tokens =
            EmbeddingTable::from_gguf(gguf, "token_embd.weight", config.hidden_size)?;

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let packed_dim = config.num_hidden_layers * config.hidden_size_per_layer_input;
            let embed_tokens_per_layer = if gguf.contains("per_layer_token_embd.weight") {
                Some(EmbeddingTable::from_gguf(
                    gguf,
                    "per_layer_token_embd.weight",
                    packed_dim,
                )?)
            } else {
                None
            };
            let per_layer_model_projection = load_wm("per_layer_model_proj.weight")?;
            let (_, per_layer_projection_norm) = gguf.load_f32("per_layer_proj_norm.weight")?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm: GpuNorm::new(per_layer_projection_norm, backend)?,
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
            let q_norm = GpuNorm::new(
                gguf.load_f32(&format!("blk.{i}.attn_q_norm.weight"))?.1,
                backend,
            )?;
            let o_proj = load_wm(&format!("blk.{i}.attn_output.weight"))?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let kp = load_wm(&format!("blk.{i}.attn_k.weight"))?;
                let kn = GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_k_norm.weight"))?.1,
                    backend,
                )?;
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
                let moe_on_cpu = i < effective_cpu_moe;
                let exp_backend = if moe_on_cpu {
                    &cpu_exp_backend
                } else {
                    backend
                };
                let router_proj = load_wm(&format!("blk.{i}.ffn_gate_inp.weight"))?;
                let router_scale = GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.ffn_gate_inp.scale"))?.1,
                    backend,
                )?;
                let per_expert_scale = GpuNorm::new(
                    if gguf.contains(&format!("blk.{i}.ffn_down_exps.scale")) {
                        gguf.load_f32(&format!("blk.{i}.ffn_down_exps.scale"))?.1
                    } else {
                        vec![1.0f32; config.num_experts]
                    },
                    backend,
                )?;

                let gate_up_exps = if gguf.contains(&format!("blk.{i}.ffn_gate_up_exps.weight")) {
                    let (info, raw) =
                        gguf.tensor_shared(&format!("blk.{i}.ffn_gate_up_exps.weight"))?;
                    WeightMatrix::from_shared_quantized_packed_slices(
                        config.num_experts,
                        info.dims[1],
                        info.dims[0],
                        info.ggml_type,
                        raw,
                        exp_backend,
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
                        WeightMatrix::from_shared_quantized_packed_slices(
                            config.num_experts,
                            rows * 2,
                            cols,
                            gi.ggml_type,
                            crate::formats::SharedBytes::from_vec(packed),
                            exp_backend,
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
                            exps.push(WeightMatrix::new(rows * 2, cols, combined, exp_backend)?);
                        }
                        exps
                    }
                };

                let (di, draw) = gguf.tensor_shared(&format!("blk.{i}.ffn_down_exps.weight"))?;
                let down_exps = WeightMatrix::from_shared_quantized_packed_slices(
                    config.num_experts,
                    di.dims[1],
                    di.dims[0],
                    di.ggml_type,
                    draw,
                    exp_backend,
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
                    cpu_offloaded: moe_on_cpu,
                    pre_ff_norm_2: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.pre_ffw_norm_2.weight"))?.1,
                        backend,
                    )?,
                    post_ff_norm_1: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_ffw_norm_1.weight"))?.1,
                        backend,
                    )?,
                    post_ff_norm_2: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_ffw_norm_2.weight"))?.1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                Some(PerLayerInputBlock {
                    gate: load_wm(&format!("blk.{i}.inp_gate.weight"))?,
                    proj: load_wm(&format!("blk.{i}.proj.weight"))?,
                    post_norm: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_norm.weight"))?.1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = gguf
                .load_scalar_f32(&format!("blk.{i}.layer_output_scale.weight"))
                .unwrap_or(1.0);

            layers.push(DecoderLayer {
                input_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_norm.weight"))?.1,
                    backend,
                )?,
                post_attention_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_attention_norm.weight"))?
                        .1,
                    backend,
                )?,
                pre_feedforward_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.ffn_norm.weight"))?.1,
                    backend,
                )?,
                post_feedforward_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_ffw_norm.weight"))?.1,
                    backend,
                )?,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = GpuNorm::new(gguf.load_f32("output_norm.weight")?.1, backend)?;
        let sliding_inv_freq = GpuNorm::new(
            compute_inv_freq(config.head_dim, &config.sliding_rope),
            backend,
        )?;

        // If GGUF stores `rope_freqs.weight`, apply its exact frequency divisors (matches llama.cpp)
        let full_inv_freq_vec = if gguf.contains("rope_freqs.weight") {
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
        let full_inv_freq = GpuNorm::new(full_inv_freq_vec, backend)?;

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
            cpu_moe_layers: effective_cpu_moe,
            cpu_threads,
        })
    }
}
