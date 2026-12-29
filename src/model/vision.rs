//! Gemma 4 Vision Encoder (`Gemma4VisionModel`) and Multimodal Embedder (`Gemma4MultimodalEmbedder`).

use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::gguf::GgufFile;
use crate::formats::safetensors::SafeTensors;
use crate::model::config::Gemma4VisionConfig;

/// Linear layer with optional input/output clamping (`Gemma4ClippableLinear`).
pub struct ClippableLinear {
    pub weight: WeightMatrix,
    pub clip_bounds: Option<(f32, f32, f32, f32)>,
}

impl ClippableLinear {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        use_clipped: bool,
        backend: &Backend,
    ) -> Result<Self> {
        let (shape, data) = st.load_f32(&format!("{prefix}.linear.weight"))?;
        let weight = WeightMatrix::new(shape[0], shape[1], data, backend)?;
        let clip_bounds = if use_clipped {
            let in_min = st
                .load_scalar_f32(&format!("{prefix}.input_min"))
                .unwrap_or(f32::NEG_INFINITY);
            let in_max = st
                .load_scalar_f32(&format!("{prefix}.input_max"))
                .unwrap_or(f32::INFINITY);
            let out_min = st
                .load_scalar_f32(&format!("{prefix}.output_min"))
                .unwrap_or(f32::NEG_INFINITY);
            let out_max = st
                .load_scalar_f32(&format!("{prefix}.output_max"))
                .unwrap_or(f32::INFINITY);
            Some((in_min, in_max, out_min, out_max))
        } else {
            None
        };
        Ok(Self {
            weight,
            clip_bounds,
        })
    }

    /// Load a linear layer from a GGUF `mmproj` file (preserving native quantized storage),
    /// along with optional `.input_min/.input_max/.output_min/.output_max` clamp scalars.
    pub fn load_gguf(gguf: &GgufFile, weight_name: &str, backend: &Backend) -> Result<Self> {
        let (info, raw) = gguf.tensor_shared(weight_name)?;
        let in_f = info.dims[0];
        let out_f = info.dims[1];
        let weight =
            WeightMatrix::from_shared_quantized(out_f, in_f, info.ggml_type, raw, backend)?;

        let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        let in_min_k = format!("{stem}.input_min");
        let in_max_k = format!("{stem}.input_max");
        let out_min_k = format!("{stem}.output_min");
        let out_max_k = format!("{stem}.output_max");
        let clip_bounds = if gguf.contains(&in_min_k)
            || gguf.contains(&in_max_k)
            || gguf.contains(&out_min_k)
            || gguf.contains(&out_max_k)
        {
            Some((
                gguf.load_scalar_f32(&in_min_k).unwrap_or(f32::NEG_INFINITY),
                gguf.load_scalar_f32(&in_max_k).unwrap_or(f32::INFINITY),
                gguf.load_scalar_f32(&out_min_k)
                    .unwrap_or(f32::NEG_INFINITY),
                gguf.load_scalar_f32(&out_max_k).unwrap_or(f32::INFINITY),
            ))
        } else {
            None
        };
        Ok(Self {
            weight,
            clip_bounds,
        })
    }

    pub fn forward(&self, x: &[f32], m: usize, backend: &Backend) -> Vec<f32> {
        let mut out = if let Some((in_min, in_max, _, _)) = self.clip_bounds {
            if in_min.is_finite() || in_max.is_finite() {
                let clamped: Vec<f32> = x.iter().map(|&v| v.clamp(in_min, in_max)).collect();
                backend.linear(&clamped, &self.weight, None, m)
            } else {
                backend.linear(x, &self.weight, None, m)
            }
        } else {
            backend.linear(x, &self.weight, None, m)
        };

        if let Some((_, _, out_min, out_max)) = self.clip_bounds {
            if out_min.is_finite() || out_max.is_finite() {
                for v in &mut out {
                    *v = v.clamp(out_min, out_max);
                }
            }
        }
        out
    }
}

/// Projects soft tokens from vision or audio tower into language model space.
pub struct MultimodalEmbedder {
    pub eps: f32,
    pub proj: WeightMatrix,
}

impl MultimodalEmbedder {
    pub fn load(st: &SafeTensors, prefix: &str, eps: f32, backend: &Backend) -> Result<Self> {
        let (shape, data) = st.load_f32(&format!("{prefix}.embedding_projection.weight"))?;
        let proj = WeightMatrix::new(shape[0], shape[1], data, backend)?;
        Ok(Self { eps, proj })
    }

    pub fn load_gguf(
        gguf: &GgufFile,
        weight_name: &str,
        eps: f32,
        backend: &Backend,
    ) -> Result<Self> {
        let (info, raw) = gguf.tensor_shared(weight_name)?;
        let proj = WeightMatrix::from_shared_quantized(
            info.dims[1],
            info.dims[0],
            info.ggml_type,
            raw,
            backend,
        )?;
        Ok(Self { eps, proj })
    }

    pub fn forward(&self, x: &[f32], num_tokens: usize, backend: &Backend) -> Vec<f32> {
        let dim = self.proj.in_features;
        let normed = backend.rmsnorm(x, None, num_tokens, dim, self.eps);
        backend.linear(&normed, &self.proj, None, num_tokens)
    }
}

struct VisionLayer {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    post_feedforward_layernorm: Vec<f32>,
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    o_proj: ClippableLinear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: ClippableLinear,
    up_proj: ClippableLinear,
    down_proj: ClippableLinear,
}

pub struct Gemma4VisionModel {
    pub config: Gemma4VisionConfig,
    input_proj: WeightMatrix,
    position_embedding_table: Vec<f32>, // [2, pos_emb_size, hidden_size]
    layers: Vec<VisionLayer>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    inv_freq: Vec<f32>,
}

impl Gemma4VisionModel {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4VisionConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let (shape, data) = st.load_f32(&format!("{prefix}.patch_embedder.input_proj.weight"))?;
        let input_proj = WeightMatrix::new(shape[0], shape[1], data, backend)?;
        let (_, position_embedding_table) =
            st.load_f32(&format!("{prefix}.patch_embedder.position_embedding_table"))?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let clipped = config.use_clipped_linears;
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.encoder.layers.{i}");
            layers.push(VisionLayer {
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
                q_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.self_attn.q_proj"),
                    clipped,
                    backend,
                )?,
                k_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.self_attn.k_proj"),
                    clipped,
                    backend,
                )?,
                v_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.self_attn.v_proj"),
                    clipped,
                    backend,
                )?,
                o_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.self_attn.o_proj"),
                    clipped,
                    backend,
                )?,
                q_norm: st.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?.1,
                k_norm: st.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?.1,
                gate_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.mlp.gate_proj"),
                    clipped,
                    backend,
                )?,
                up_proj: ClippableLinear::load(st, &format!("{lp}.mlp.up_proj"), clipped, backend)?,
                down_proj: ClippableLinear::load(
                    st,
                    &format!("{lp}.mlp.down_proj"),
                    clipped,
                    backend,
                )?,
            });
        }

        let (std_bias, std_scale) = if config.standardize {
            (
                Some(st.load_f32(&format!("{prefix}.std_bias"))?.1),
                Some(st.load_f32(&format!("{prefix}.std_scale"))?.1),
            )
        } else {
            (None, None)
        };

        let spatial_dim = config.head_dim / 2;
        let inv_freq: Vec<f32> = (0..spatial_dim)
            .step_by(2)
            .map(|i| (1.0 / config.rope_theta.powf(i as f64 / spatial_dim as f64)) as f32)
            .collect();

        Ok(Self {
            config,
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            inv_freq,
        })
    }

    /// Load `Gemma4VisionModel` from a `llama.cpp` `mmproj-*.gguf` file (F32, F16, BF16, Q8, Q4, etc.).
    pub fn load_gguf(gguf: &GgufFile, backend: &Backend) -> Result<Self> {
        let hidden_size = gguf
            .get_meta("clip.vision.embedding_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(768);
        let intermediate_size = gguf
            .get_meta("clip.vision.feed_forward_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(3072);
        let num_hidden_layers = gguf
            .get_meta("clip.vision.block_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(16);
        let num_attention_heads = gguf
            .get_meta("clip.vision.attention.head_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(12);
        let num_key_value_heads = gguf
            .get_meta("clip.vision.attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(num_attention_heads);
        let head_dim = gguf
            .get_meta("clip.vision.attention.head_dim")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / num_attention_heads);
        let patch_size = gguf
            .get_meta("clip.vision.patch_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(16);
        let pooling_kernel_size = gguf
            .get_meta("clip.vision.projector.scale_factor")
            .and_then(|v| v.as_usize())
            .unwrap_or(3);
        let rms_norm_eps = gguf
            .get_meta("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let default_output_length = gguf
            .get_meta("clip.vision.default_output_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(280);

        let (pe_info, pe_raw) = gguf.tensor_shared("v.patch_embd.weight")?;
        let patch_in = 3 * patch_size * patch_size;
        let input_proj = if pe_info.dims.len() == 4 {
            // llama.cpp exports `patch_embedder.input_proj.weight` as a 4D Conv2D kernel
            // with GGML dims [patch_w, patch_h, channels=3, hidden_size] (row-major CHW
            // [hidden_size, 3, patch_h, patch_w]). Our preprocessor packs patches in
            // HuggingFace HWC order [patch_h, patch_w, 3], so transpose CHW -> HWC.
            let pw = pe_info.dims[0];
            let ph = pe_info.dims[1];
            let ch = pe_info.dims[2];
            let out_f = pe_info.dims[3];
            if pw != patch_size || ph != patch_size || ch != 3 || out_f != hidden_size {
                return Err(crate::error::Error::Model(format!(
                    "unexpected 4D v.patch_embd.weight dims {:?} (expected [{patch_size}, {patch_size}, 3, {hidden_size}])",
                    pe_info.dims
                )));
            }
            let (_, chw) = gguf.load_f32("v.patch_embd.weight")?;
            let hw = ph * pw;
            let mut hwc = vec![0.0f32; out_f * patch_in];
            for o in 0..out_f {
                let src_o = o * 3 * hw;
                let dst_o = o * patch_in;
                for y in 0..ph {
                    for x in 0..pw {
                        let yx = y * pw + x;
                        let dst = dst_o + yx * 3;
                        hwc[dst] = chw[src_o + yx];
                        hwc[dst + 1] = chw[src_o + hw + yx];
                        hwc[dst + 2] = chw[src_o + 2 * hw + yx];
                    }
                }
            }
            WeightMatrix::new(hidden_size, patch_in, hwc, backend)?
        } else {
            WeightMatrix::from_shared_quantized(
                hidden_size,
                patch_in,
                pe_info.ggml_type,
                pe_raw,
                backend,
            )?
        };

        let (pos_dims, position_embedding_table) = gguf.load_f32("v.position_embd.weight")?;
        let position_embedding_size = if pos_dims.len() >= 2 {
            pos_dims[1]
        } else {
            position_embedding_table.len() / (2 * hidden_size)
        };

        let mut layers = Vec::with_capacity(num_hidden_layers);
        for i in 0..num_hidden_layers {
            let lp = format!("v.blk.{i}");
            layers.push(VisionLayer {
                input_layernorm: gguf.load_f32(&format!("{lp}.ln1.weight"))?.1,
                post_attention_layernorm: gguf.load_f32(&format!("{lp}.attn_post_norm.weight"))?.1,
                pre_feedforward_layernorm: gguf.load_f32(&format!("{lp}.ln2.weight"))?.1,
                post_feedforward_layernorm: gguf.load_f32(&format!("{lp}.ffn_post_norm.weight"))?.1,
                q_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_q.weight"), backend)?,
                k_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_k.weight"), backend)?,
                v_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_v.weight"), backend)?,
                o_proj: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.attn_out.weight"),
                    backend,
                )?,
                q_norm: gguf.load_f32(&format!("{lp}.attn_q_norm.weight"))?.1,
                k_norm: gguf.load_f32(&format!("{lp}.attn_k_norm.weight"))?.1,
                gate_proj: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_gate.weight"),
                    backend,
                )?,
                up_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.ffn_up.weight"), backend)?,
                down_proj: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_down.weight"),
                    backend,
                )?,
            });
        }

        let standardize = gguf.contains("v.std_bias") && gguf.contains("v.std_scale");
        let (std_bias, std_scale) = if standardize {
            (
                Some(gguf.load_f32("v.std_bias")?.1),
                Some(gguf.load_f32("v.std_scale")?.1),
            )
        } else {
            (None, None)
        };

        let rope_theta = 100.0f64;
        let spatial_dim = head_dim / 2;
        let inv_freq: Vec<f32> = (0..spatial_dim)
            .step_by(2)
            .map(|i| (1.0 / rope_theta.powf(i as f64 / spatial_dim as f64)) as f32)
            .collect();

        let config = Gemma4VisionConfig {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            hidden_activation: "gelu_pytorch_tanh".to_string(),
            rms_norm_eps,
            rope_theta,
            pooling_kernel_size,
            patch_size,
            position_embedding_size,
            use_clipped_linears: false,
            standardize,
            default_output_length,
        };

        Ok(Self {
            config,
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            inv_freq,
        })
    }

    /// Encode a single image (`pixel_values`: `[num_patches, patch_dim]`, `position_ids`: `[num_patches, 2]`).
    /// Returns `(valid_soft_tokens_flat, num_valid_soft_tokens)`.
    pub fn forward(
        &self,
        pixel_values: &[f32],
        position_ids: &[i32],
        num_patches: usize,
        backend: &Backend,
    ) -> (Vec<f32>, usize) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        let patch_dim = self.input_proj.in_features;
        let real_indices: Vec<usize> = (0..num_patches)
            .filter(|&p| !(position_ids[p * 2] == -1 && position_ids[p * 2 + 1] == -1))
            .collect();
        if real_indices.is_empty() {
            return (Vec::new(), 0);
        }

        // Compact away padding patches (they are masked in attention and zeroed before pooling,
        // so running the ViT only on active patches is mathematically identical and much faster).
        let active_patches = real_indices.len();
        let padding_positions = vec![false; active_patches];
        let mut active_pos_ids = Vec::with_capacity(active_patches * 2);
        let mut scaled_pixels = Vec::with_capacity(active_patches * patch_dim);
        for &p in &real_indices {
            active_pos_ids.push(position_ids[p * 2]);
            active_pos_ids.push(position_ids[p * 2 + 1]);
            let src = &pixel_values[p * patch_dim..(p + 1) * patch_dim];
            for &v in src {
                scaled_pixels.push(2.0 * (v - 0.5));
            }
        }

        // 1. Patch embedder: 2 * (pixel_values - 0.5) -> input_proj + 2D pos emb
        let mut hidden_states =
            backend.linear(&scaled_pixels, &self.input_proj, None, active_patches);
        let pos_stride = cfg.position_embedding_size * hidden;
        for p in 0..active_patches {
            let x = active_pos_ids[p * 2].max(0) as usize;
            let y = active_pos_ids[p * 2 + 1].max(0) as usize;
            let x_off = x * hidden;
            let y_off = pos_stride + y * hidden;
            let h_off = p * hidden;
            for d in 0..hidden {
                hidden_states[h_off + d] += self.position_embedding_table[x_off + d]
                    + self.position_embedding_table[y_off + d];
            }
        }

        // 2. Precompute 2D axial RoPE cos/sin: layout [H_half, H_half, W_half, W_half] per patch
        let half_spatial = head_dim / 4; // inv_freq.len()
        let mut cos = vec![0.0f32; active_patches * head_dim];
        let mut sin = vec![0.0f32; active_patches * head_dim];
        for p in 0..active_patches {
            let px = active_pos_ids[p * 2] as f32;
            let py = active_pos_ids[p * 2 + 1] as f32;
            let base = p * head_dim;
            for i in 0..half_spatial {
                let ax = px * self.inv_freq[i];
                let ay = py * self.inv_freq[i];
                let (sx, cx) = ax.sin_cos();
                let (sy, cy) = ay.sin_cos();
                // freq_h = freq[:, :, 0] (x), freq_w = freq[:, :, 1] (y) -> [freq_h, freq_h, freq_w, freq_w]
                cos[base + i] = cx;
                cos[base + half_spatial + i] = cx;
                cos[base + 2 * half_spatial + i] = cy;
                cos[base + 3 * half_spatial + i] = cy;

                sin[base + i] = sx;
                sin[base + half_spatial + i] = sx;
                sin[base + 2 * half_spatial + i] = sy;
                sin[base + 3 * half_spatial + i] = sy;
            }
        }

        // 3. Vision encoder layers
        let is_silu = cfg.hidden_activation == "silu";
        for layer in &self.layers {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(
                &hidden_states,
                Some(&layer.input_layernorm),
                active_patches,
                hidden,
                eps,
            );

            let mut q = layer.q_proj.forward(&normed, active_patches, backend);
            let mut k = layer.k_proj.forward(&normed, active_patches, backend);
            let mut v = layer.v_proj.forward(&normed, active_patches, backend);

            // Q/K/V norms per head
            q = backend.rmsnorm(
                &q,
                Some(&layer.q_norm),
                active_patches * num_heads,
                head_dim,
                eps,
            );
            k = backend.rmsnorm(
                &k,
                Some(&layer.k_norm),
                active_patches * num_kv_heads,
                head_dim,
                eps,
            );
            v = backend.rmsnorm(&v, None, active_patches * num_kv_heads, head_dim, eps);

            // Apply 2D multidimensional RoPE to Q and K
            apply_2d_rope_inplace(&mut q, &cos, &sin, active_patches, num_heads, head_dim);
            apply_2d_rope_inplace(&mut k, &cos, &sin, active_patches, num_kv_heads, head_dim);

            // Bidirectional attention (scaling = 1.0)
            let attn_out = backend.vision_attention(
                &q,
                &k,
                &v,
                &padding_positions,
                active_patches,
                num_heads,
                num_kv_heads,
                head_dim,
            );

            let attn_proj = layer.o_proj.forward(&attn_out, active_patches, backend);
            let attn_normed = backend.rmsnorm(
                &attn_proj,
                Some(&layer.post_attention_layernorm),
                active_patches,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + attn_normed[i];
            }

            // MLP
            let residual = hidden_states.clone();
            let mlp_in = backend.rmsnorm(
                &hidden_states,
                Some(&layer.pre_feedforward_layernorm),
                active_patches,
                hidden,
                eps,
            );
            let gate = layer.gate_proj.forward(&mlp_in, active_patches, backend);
            let up = layer.up_proj.forward(&mlp_in, active_patches, backend);
            let gated = backend.geglu(&gate, &up, is_silu);
            let mlp_out = layer.down_proj.forward(&gated, active_patches, backend);
            let mlp_normed = backend.rmsnorm(
                &mlp_out,
                Some(&layer.post_feedforward_layernorm),
                active_patches,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + mlp_normed[i];
            }
        }

        // 4. Pooler: 2D spatial avg pool over active patches, multiply by sqrt(hidden_size)
        let k = cfg.pooling_kernel_size;
        let k_sq = k * k;
        let max_x = (0..active_patches)
            .map(|p| active_pos_ids[p * 2].max(0) as usize)
            .max()
            .unwrap_or(0)
            + 1;
        let max_y = (0..active_patches)
            .map(|p| active_pos_ids[p * 2 + 1].max(0) as usize)
            .max()
            .unwrap_or(0)
            + 1;
        let grid_w_out = (max_x / k).max(1);
        let grid_h_out = (max_y / k).max(1);
        let output_length = (num_patches / k_sq).max(grid_w_out * grid_h_out);

        let mut pooled = vec![0.0f32; output_length * hidden];
        let mut pool_valid = vec![false; output_length];
        let inv_k_sq = 1.0 / (k_sq as f32);

        for p in 0..active_patches {
            let cx = active_pos_ids[p * 2].max(0) as usize;
            let cy = active_pos_ids[p * 2 + 1].max(0) as usize;
            let kidx = (cx / k) + grid_w_out * (cy / k);
            if kidx < output_length {
                pool_valid[kidx] = true;
                let src = &hidden_states[p * hidden..(p + 1) * hidden];
                let dst = &mut pooled[kidx * hidden..(kidx + 1) * hidden];
                for d in 0..hidden {
                    dst[d] += src[d] * inv_k_sq;
                }
            }
        }

        let root_hidden = (hidden as f32).sqrt();
        let mut valid_out = Vec::new();
        let mut num_valid = 0usize;
        for i in 0..output_length {
            if pool_valid[i] {
                num_valid += 1;
                let row = &pooled[i * hidden..(i + 1) * hidden];
                for d in 0..hidden {
                    let mut v = row[d] * root_hidden;
                    if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
                        v = (v - bias[d]) * scale[d];
                    }
                    valid_out.push(v);
                }
            }
        }

        (valid_out, num_valid)
    }
}

/// Applies 2D multidimensional RoPE by splitting `head_dim` into 2 equal spatial halves
/// and applying `rotate_half` independently within each half.
fn apply_2d_rope_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let half_d = head_dim / 2;
    let quarter_d = head_dim / 4;
    for t in 0..seq_len {
        let c_base = t * head_dim;
        for h in 0..num_heads {
            let x_base = (t * num_heads + h) * head_dim;
            // Part 0 (x-coord): [0..half_d]
            for i in 0..quarter_d {
                let x1 = x[x_base + i];
                let x2 = x[x_base + quarter_d + i];
                let c1 = cos[c_base + i];
                let s1 = sin[c_base + i];
                let c2 = cos[c_base + quarter_d + i];
                let s2 = sin[c_base + quarter_d + i];
                x[x_base + i] = x1 * c1 - x2 * s1;
                x[x_base + quarter_d + i] = x2 * c2 + x1 * s2;
            }
            // Part 1 (y-coord): [half_d..head_dim]
            for i in 0..quarter_d {
                let o1 = half_d + i;
                let o2 = half_d + quarter_d + i;
                let x1 = x[x_base + o1];
                let x2 = x[x_base + o2];
                let c1 = cos[c_base + o1];
                let s1 = sin[c_base + o1];
                let c2 = cos[c_base + o2];
                let s2 = sin[c_base + o2];
                x[x_base + o1] = x1 * c1 - x2 * s1;
                x[x_base + o2] = x2 * c2 + x1 * s2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clippable_linear_clamps_inputs_and_outputs() {
        let backend = Backend::Cpu { num_threads: 1 };
        // 2x2 identity * 2.0
        let w = WeightMatrix::new(2, 2, vec![2.0, 0.0, 0.0, 2.0], &backend).unwrap();
        let layer = ClippableLinear {
            weight: w,
            clip_bounds: Some((-1.0, 1.0, -1.5, 1.5)),
        };
        // Input [5.0, -0.25] -> clamped to [1.0, -0.25] -> *2 = [2.0, -0.5] -> clamped to [1.5, -0.5]
        let out = layer.forward(&[5.0, -0.25], 1, &backend);
        assert!((out[0] - 1.5).abs() < 1e-6);
        assert!((out[1] - (-0.5)).abs() < 1e-6);
    }

    #[test]
    fn apply_2d_rope_inplace_preserves_each_spatial_half_norm() {
        // head_dim = 8 -> x-half [0..4] (quarter=2), y-half [4..8] (quarter=2)
        let theta_x = 0.7f32;
        let theta_y = 1.3f32;
        let (sx, cx) = theta_x.sin_cos();
        let (sy, cy) = theta_y.sin_cos();
        let cos = vec![cx, cx, cx, cx, cy, cy, cy, cy];
        let sin = vec![sx, sx, sx, sx, sy, sy, sy, sy];

        let orig = vec![1.0f32, 2.0, -0.5, 0.25, -1.5, 0.5, 2.0, -1.0];
        let mut x = orig.clone();
        apply_2d_rope_inplace(&mut x, &cos, &sin, 1, 1, 8);

        let norm_x_before: f32 = orig[0..4].iter().map(|v| v * v).sum();
        let norm_x_after: f32 = x[0..4].iter().map(|v| v * v).sum();
        let norm_y_before: f32 = orig[4..8].iter().map(|v| v * v).sum();
        let norm_y_after: f32 = x[4..8].iter().map(|v| v * v).sum();
        assert!((norm_x_before - norm_x_after).abs() < 1e-5);
        assert!((norm_y_before - norm_y_after).abs() < 1e-5);
    }
}
