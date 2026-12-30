//! Gemma 4 Audio Encoder (`Gemma4AudioModel`) based on Universal Speech Model (Conformer).

use crate::backend::cpu::{dot_f32, gelu_pytorch_tanh, layernorm_no_bias, silu, softmax_inplace};
use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::gguf::GgufFile;
use crate::formats::safetensors::SafeTensors;
use crate::model::config::Gemma4AudioConfig;
use crate::model::vision::ClippableLinear;

struct Conv2dLayer {
    weight: Vec<f32>, // [out_ch, in_ch, 3, 3]
    out_ch: usize,
    norm_weight: Vec<f32>,
}

struct AudioFeedForward {
    ffw_layer_1: ClippableLinear,
    ffw_layer_2: ClippableLinear,
    pre_layer_norm: Vec<f32>,
    post_layer_norm: Vec<f32>,
}

struct AudioAttention {
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    post: ClippableLinear,
    relative_k_proj: WeightMatrix,
    /// Post-softplus per-dimension Q scale (SafeTensors loader applies `softplus`;
    /// llama.cpp GGUF `per_dim_scale.weight` is already pre-softplussed).
    per_dim_scale: Vec<f32>,
}

struct AudioLightConv1d {
    linear_start: ClippableLinear,
    linear_end: ClippableLinear,
    depthwise_conv1d: Vec<f32>, // [hidden, kernel_size]
    pre_layer_norm: Vec<f32>,
    conv_norm: Vec<f32>,
}

struct AudioLayer {
    feed_forward1: AudioFeedForward,
    feed_forward2: AudioFeedForward,
    self_attn: AudioAttention,
    lconv1d: AudioLightConv1d,
    norm_pre_attn: Vec<f32>,
    norm_post_attn: Vec<f32>,
    norm_out: Vec<f32>,
}

pub struct Gemma4AudioModel {
    pub config: Gemma4AudioConfig,
    conv0: Conv2dLayer,
    conv1: Conv2dLayer,
    input_proj_linear: WeightMatrix,
    pos_embed: Vec<f32>, // [context_size/2 + 1, hidden_size]
    pos_len: usize,
    layers: Vec<AudioLayer>,
    output_proj: WeightMatrix,
    output_proj_bias: Vec<f32>,
}

impl Gemma4AudioModel {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4AudioConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let clipped = config.use_clipped_linears;

        let (s0, w0) = st.load_f32(&format!(
            "{prefix}.subsample_conv_projection.layer0.conv.weight"
        ))?;
        let n0 = st
            .load_f32(&format!(
                "{prefix}.subsample_conv_projection.layer0.norm.weight"
            ))?
            .1;
        let conv0 = Conv2dLayer {
            weight: w0,
            out_ch: s0[0],
            norm_weight: n0,
        };

        let (s1, w1) = st.load_f32(&format!(
            "{prefix}.subsample_conv_projection.layer1.conv.weight"
        ))?;
        let n1 = st
            .load_f32(&format!(
                "{prefix}.subsample_conv_projection.layer1.norm.weight"
            ))?
            .1;
        let conv1 = Conv2dLayer {
            weight: w1,
            out_ch: s1[0],
            norm_weight: n1,
        };

        let (sip, wip) = st.load_f32(&format!(
            "{prefix}.subsample_conv_projection.input_proj_linear.weight"
        ))?;
        let input_proj_linear = WeightMatrix::new(sip[0], sip[1], wip, backend)?;

        // Sinusoidal relative positional encoding: [context_size/2 + 1, hidden_size]
        let context_size = config.attention_chunk_size + config.attention_context_left - 1
            + config.attention_context_right;
        let pos_len = context_size / 2 + 1;
        let num_ts = config.hidden_size / 2;
        let log_inc = (10_000.0f64).ln() / (num_ts.saturating_sub(1).max(1) as f64);
        let inv_ts: Vec<f64> = (0..num_ts).map(|i| (-(i as f64) * log_inc).exp()).collect();
        let mut pos_embed = vec![0.0f32; pos_len * config.hidden_size];
        for idx in 0..pos_len {
            let p = (context_size / 2 - idx) as f64;
            let row = &mut pos_embed[idx * config.hidden_size..(idx + 1) * config.hidden_size];
            for i in 0..num_ts {
                let angle = p * inv_ts[i];
                row[i] = angle.sin() as f32;
                row[num_ts + i] = angle.cos() as f32;
            }
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            let load_ffw = |fp: &str| -> Result<AudioFeedForward> {
                Ok(AudioFeedForward {
                    ffw_layer_1: ClippableLinear::load(
                        st,
                        &format!("{fp}.ffw_layer_1"),
                        clipped,
                        backend,
                    )?,
                    ffw_layer_2: ClippableLinear::load(
                        st,
                        &format!("{fp}.ffw_layer_2"),
                        clipped,
                        backend,
                    )?,
                    pre_layer_norm: st.load_f32(&format!("{fp}.pre_layer_norm.weight"))?.1,
                    post_layer_norm: st.load_f32(&format!("{fp}.post_layer_norm.weight"))?.1,
                })
            };

            let (rk_s, rk_w) = st.load_f32(&format!("{lp}.self_attn.relative_k_proj.weight"))?;
            let self_attn = AudioAttention {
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
                post: ClippableLinear::load(st, &format!("{lp}.self_attn.post"), clipped, backend)?,
                relative_k_proj: WeightMatrix::new(rk_s[0], rk_s[1], rk_w, backend)?,
                per_dim_scale: st
                    .load_f32(&format!("{lp}.self_attn.per_dim_scale"))?
                    .1
                    .into_iter()
                    .map(softplus_f32)
                    .collect(),
            };

            let lconv1d = AudioLightConv1d {
                linear_start: ClippableLinear::load(
                    st,
                    &format!("{lp}.lconv1d.linear_start"),
                    clipped,
                    backend,
                )?,
                linear_end: ClippableLinear::load(
                    st,
                    &format!("{lp}.lconv1d.linear_end"),
                    clipped,
                    backend,
                )?,
                depthwise_conv1d: st
                    .load_f32(&format!("{lp}.lconv1d.depthwise_conv1d.weight"))?
                    .1,
                pre_layer_norm: st
                    .load_f32(&format!("{lp}.lconv1d.pre_layer_norm.weight"))?
                    .1,
                conv_norm: st.load_f32(&format!("{lp}.lconv1d.conv_norm.weight"))?.1,
            };

            layers.push(AudioLayer {
                feed_forward1: load_ffw(&format!("{lp}.feed_forward1"))?,
                feed_forward2: load_ffw(&format!("{lp}.feed_forward2"))?,
                self_attn,
                lconv1d,
                norm_pre_attn: st.load_f32(&format!("{lp}.norm_pre_attn.weight"))?.1,
                norm_post_attn: st.load_f32(&format!("{lp}.norm_post_attn.weight"))?.1,
                norm_out: st.load_f32(&format!("{lp}.norm_out.weight"))?.1,
            });
        }

        let (op_s, op_w) = st.load_f32(&format!("{prefix}.output_proj.weight"))?;
        let output_proj = WeightMatrix::new(op_s[0], op_s[1], op_w, backend)?;
        let output_proj_bias = st.load_f32(&format!("{prefix}.output_proj.bias"))?.1;

        Ok(Self {
            config,
            conv0,
            conv1,
            input_proj_linear,
            pos_embed,
            pos_len,
            layers,
            output_proj,
            output_proj_bias,
        })
    }

    /// Load `Gemma4AudioModel` from a `llama.cpp` `mmproj-*.gguf` file (F32, F16, BF16, Q8, Q4, etc.).
    pub fn load_gguf(gguf: &GgufFile, backend: &Backend) -> Result<Self> {
        let hidden_size = gguf
            .get_meta("clip.audio.embedding_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(1024);
        let num_hidden_layers = gguf
            .get_meta("clip.audio.block_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(12);
        let num_attention_heads = gguf
            .get_meta("clip.audio.attention.head_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(8);
        let conv_kernel_size = gguf
            .get_meta("clip.audio.conv_kernel_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(5);
        let attention_chunk_size = gguf
            .get_meta("clip.audio.chunk_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(12);
        let attention_context_left = gguf
            .get_meta("clip.audio.context_left")
            .and_then(|v| v.as_usize())
            .unwrap_or(13);

        let (s0, w0) = gguf.load_f32("a.conv1d.0.weight")?;
        let n0 = gguf.load_f32("a.conv1d.0.norm.weight")?.1;
        let out_ch0 = *s0.last().unwrap_or(&128);
        let conv0 = Conv2dLayer {
            weight: w0,
            out_ch: out_ch0,
            norm_weight: n0,
        };

        let (s1, w1) = gguf.load_f32("a.conv1d.1.weight")?;
        let n1 = gguf.load_f32("a.conv1d.1.norm.weight")?.1;
        let out_ch1 = *s1.last().unwrap_or(&32);
        let conv1 = Conv2dLayer {
            weight: w1,
            out_ch: out_ch1,
            norm_weight: n1,
        };

        let (ip_info, ip_raw) = gguf.tensor_shared("a.input_projection.weight")?;
        let input_proj_linear = WeightMatrix::from_shared_quantized(
            ip_info.dims[1],
            ip_info.dims[0],
            ip_info.ggml_type,
            ip_raw,
            backend,
        )?;

        let attention_context_right = 0usize;
        let context_size =
            attention_chunk_size + attention_context_left - 1 + attention_context_right;
        let pos_len = context_size / 2 + 1;
        let num_ts = hidden_size / 2;
        let log_inc = (10_000.0f64).ln() / (num_ts.saturating_sub(1).max(1) as f64);
        let inv_ts: Vec<f64> = (0..num_ts).map(|i| (-(i as f64) * log_inc).exp()).collect();
        let mut pos_embed = vec![0.0f32; pos_len * hidden_size];
        for idx in 0..pos_len {
            let p = (context_size / 2 - idx) as f64;
            let row = &mut pos_embed[idx * hidden_size..(idx + 1) * hidden_size];
            for i in 0..num_ts {
                let angle = p * inv_ts[i];
                row[i] = angle.sin() as f32;
                row[num_ts + i] = angle.cos() as f32;
            }
        }

        let mut layers = Vec::with_capacity(num_hidden_layers);
        for i in 0..num_hidden_layers {
            let lp = format!("a.blk.{i}");
            let feed_forward1 = AudioFeedForward {
                ffw_layer_1: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_up.weight"),
                    backend,
                )?,
                ffw_layer_2: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_down.weight"),
                    backend,
                )?,
                pre_layer_norm: gguf.load_f32(&format!("{lp}.ffn_norm.weight"))?.1,
                post_layer_norm: gguf.load_f32(&format!("{lp}.ffn_post_norm.weight"))?.1,
            };
            let feed_forward2 = AudioFeedForward {
                ffw_layer_1: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_up_1.weight"),
                    backend,
                )?,
                ffw_layer_2: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.ffn_down_1.weight"),
                    backend,
                )?,
                pre_layer_norm: gguf.load_f32(&format!("{lp}.ffn_norm_1.weight"))?.1,
                post_layer_norm: gguf.load_f32(&format!("{lp}.ffn_post_norm_1.weight"))?.1,
            };

            let (rk_info, rk_raw) = gguf.tensor_shared(&format!("{lp}.attn_k_rel.weight"))?;
            let relative_k_proj = WeightMatrix::from_shared_quantized(
                rk_info.dims[1],
                rk_info.dims[0],
                rk_info.ggml_type,
                rk_raw,
                backend,
            )?;
            let self_attn = AudioAttention {
                q_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_q.weight"), backend)?,
                k_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_k.weight"), backend)?,
                v_proj: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_v.weight"), backend)?,
                post: ClippableLinear::load_gguf(gguf, &format!("{lp}.attn_out.weight"), backend)?,
                relative_k_proj,
                // llama.cpp pre-applies softplus to per_dim_scale when exporting to GGUF.
                per_dim_scale: gguf.load_f32(&format!("{lp}.per_dim_scale.weight"))?.1,
            };

            // Matches llama.cpp's upstream conv_norm / norm_conv swap in GGUF
            let lconv1d = AudioLightConv1d {
                linear_start: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.conv_pw1.weight"),
                    backend,
                )?,
                linear_end: ClippableLinear::load_gguf(
                    gguf,
                    &format!("{lp}.conv_pw2.weight"),
                    backend,
                )?,
                depthwise_conv1d: gguf.load_f32(&format!("{lp}.conv_dw.weight"))?.1,
                pre_layer_norm: gguf.load_f32(&format!("{lp}.conv_norm.weight"))?.1,
                conv_norm: gguf.load_f32(&format!("{lp}.norm_conv.weight"))?.1,
            };

            layers.push(AudioLayer {
                feed_forward1,
                feed_forward2,
                self_attn,
                lconv1d,
                norm_pre_attn: gguf.load_f32(&format!("{lp}.attn_pre_norm.weight"))?.1,
                norm_post_attn: gguf.load_f32(&format!("{lp}.attn_post_norm.weight"))?.1,
                norm_out: gguf.load_f32(&format!("{lp}.ln2.weight"))?.1,
            });
        }

        let (op_info, op_raw) = gguf.tensor_shared("a.pre_encode.out.weight")?;
        let output_proj_dims = op_info.dims[1];
        let output_proj = WeightMatrix::from_shared_quantized(
            op_info.dims[1],
            op_info.dims[0],
            op_info.ggml_type,
            op_raw,
            backend,
        )?;
        let output_proj_bias = gguf.load_f32("a.pre_encode.out.bias")?.1;

        let config = Gemma4AudioConfig {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            hidden_act: "silu".to_string(),
            subsampling_conv_channels: [out_ch0, out_ch1],
            conv_kernel_size,
            residual_weight: 0.5,
            attention_chunk_size,
            attention_context_left,
            attention_context_right,
            attention_logit_cap: 50.0,
            attention_invalid_logits_value: -1.0e9,
            use_clipped_linears: false,
            rms_norm_eps: 1e-6,
            gradient_clipping: 1.0e10,
            output_proj_dims,
            is_unified: false,
            audio_samples_per_token: 640,
        };

        Ok(Self {
            config,
            conv0,
            conv1,
            input_proj_linear,
            pos_embed,
            pos_len,
            layers,
            output_proj,
            output_proj_bias,
        })
    }

    /// Encode mel spectrogram `[num_frames, num_mel_bins]` with boolean mask `[num_frames]`.
    /// Returns `(valid_audio_features_flat, num_valid_tokens)`.
    pub fn forward(
        &self,
        input_features: &[f32],
        input_mask: &[bool],
        num_frames: usize,
        num_mel_bins: usize,
        backend: &Backend,
    ) -> (Vec<f32>, usize) {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;

        // 1. Two stride-2 3x3 Conv2d + LayerNorm(no bias) + ReLU
        let (h0, t0, f0, m0) = run_subsample_conv2d(
            input_features,
            1,
            num_frames,
            num_mel_bins,
            input_mask,
            &self.conv0,
            eps,
        );
        let (h1, seq_len, f1, out_mask) =
            run_subsample_conv2d(&h0, self.conv0.out_ch, t0, f0, &m0, &self.conv1, eps);

        // Permute [C, T, F] -> [T, F, C] and flatten to [T, F * C]
        let c1 = self.conv1.out_ch;
        let flat_dim = f1 * c1;
        let mut proj_in = vec![0.0f32; seq_len * flat_dim];
        for t in 0..seq_len {
            for f in 0..f1 {
                for c in 0..c1 {
                    proj_in[t * flat_dim + f * c1 + c] = h1[(c * seq_len + t) * f1 + f];
                }
            }
        }
        let mut hidden_states = backend.linear(&proj_in, &self.input_proj_linear, None, seq_len);

        // 2. Build blocked 5D attention mask: [num_blocks, chunk_size, context_size]
        let chunk_size = cfg.attention_chunk_size;
        let max_past = cfg.attention_context_left - 1;
        let max_future = cfg.attention_context_right;
        let context_size = chunk_size + max_past + max_future;
        let num_blocks = seq_len.div_ceil(chunk_size);
        let mut blocked_mask = vec![false; num_blocks * chunk_size * context_size];
        for b in 0..num_blocks {
            for i in 0..chunk_size {
                let q_pos = b * chunk_size + i;
                if q_pos >= seq_len || !out_mask[q_pos] {
                    continue;
                }
                for j in 0..context_size {
                    let k_signed = (b * chunk_size) as isize + j as isize - max_past as isize;
                    if k_signed < 0 || k_signed >= seq_len as isize {
                        continue;
                    }
                    let k_pos = k_signed as usize;
                    if !out_mask[k_pos] {
                        continue;
                    }
                    let dist = q_pos as isize - k_pos as isize;
                    let left_ok = dist >= 0 && dist < max_past as isize;
                    let right_ok = dist < 0 && (-dist) < max_future as isize;
                    if left_ok || right_ok {
                        blocked_mask[(b * chunk_size + i) * context_size + j] = true;
                    }
                }
            }
        }

        // 3. Conformer layers
        let hidden = cfg.hidden_size;
        let grad_clip = cfg.gradient_clipping.min(f32::MAX);
        for layer in &self.layers {
            hidden_states = self.run_ffw(&layer.feed_forward1, &hidden_states, seq_len, backend);

            let residual = hidden_states.clone();
            let clamped = clamp_slice(&hidden_states, grad_clip);
            // Note: Gemma4AudioLayer uses default Gemma4RMSNorm(eps=1e-6)
            let normed =
                backend.rmsnorm(&clamped, Some(&layer.norm_pre_attn), seq_len, hidden, 1e-6);
            let attn_out =
                self.run_attention(&layer.self_attn, &normed, seq_len, &blocked_mask, backend);
            let clamped = clamp_slice(&attn_out, grad_clip);
            let post_norm =
                backend.rmsnorm(&clamped, Some(&layer.norm_post_attn), seq_len, hidden, 1e-6);
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + post_norm[i];
            }

            hidden_states = self.run_lconv1d(&layer.lconv1d, &hidden_states, seq_len, backend);
            hidden_states = self.run_ffw(&layer.feed_forward2, &hidden_states, seq_len, backend);

            let clamped = clamp_slice(&hidden_states, grad_clip);
            hidden_states = backend.rmsnorm(&clamped, Some(&layer.norm_out), seq_len, hidden, 1e-6);
        }

        // 4. Final output_proj (with bias) and strip padding frames
        let projected = backend.linear(
            &hidden_states,
            &self.output_proj,
            Some(&self.output_proj_bias),
            seq_len,
        );
        let out_dim = cfg.output_proj_dims;
        let mut valid_out = Vec::new();
        let mut num_valid = 0usize;
        for t in 0..seq_len {
            if out_mask[t] {
                num_valid += 1;
                valid_out.extend_from_slice(&projected[t * out_dim..(t + 1) * out_dim]);
            }
        }
        (valid_out, num_valid)
    }

    fn run_ffw(
        &self,
        ffw: &AudioFeedForward,
        x: &[f32],
        seq_len: usize,
        backend: &Backend,
    ) -> Vec<f32> {
        let hidden = self.config.hidden_size;
        let grad_clip = self.config.gradient_clipping.min(f32::MAX);
        let clamped = clamp_slice(x, grad_clip);
        let h = backend.rmsnorm(&clamped, Some(&ffw.pre_layer_norm), seq_len, hidden, 1e-6);
        let mut h = ffw.ffw_layer_1.forward(&h, seq_len, backend);
        apply_act_inplace(&mut h, &self.config.hidden_act);
        let h = ffw.ffw_layer_2.forward(&h, seq_len, backend);
        let clamped = clamp_slice(&h, grad_clip);
        let h = backend.rmsnorm(&clamped, Some(&ffw.post_layer_norm), seq_len, hidden, 1e-6);
        let scale = self.config.residual_weight;
        x.iter()
            .zip(h.iter())
            .map(|(&r, &v)| r + v * scale)
            .collect()
    }

    fn run_lconv1d(
        &self,
        lc: &AudioLightConv1d,
        x: &[f32],
        seq_len: usize,
        backend: &Backend,
    ) -> Vec<f32> {
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let ksize = self.config.conv_kernel_size;
        let left_pad = ksize - 1;
        let grad_clip = self.config.gradient_clipping.min(f32::MAX);

        let h = backend.rmsnorm(x, Some(&lc.pre_layer_norm), seq_len, hidden, eps);
        let started = lc.linear_start.forward(&h, seq_len, backend);

        // GLU along last dim: a * sigmoid(b)
        let mut glu = vec![0.0f32; seq_len * hidden];
        for t in 0..seq_len {
            let row = &started[t * 2 * hidden..(t + 1) * 2 * hidden];
            let dst = &mut glu[t * hidden..(t + 1) * hidden];
            for d in 0..hidden {
                let a = row[d];
                let b = row[hidden + d];
                dst[d] = a / (1.0 + (-b).exp());
            }
        }

        // Causal depthwise Conv1d (left_pad = ksize - 1, stride = 1)
        let mut conv_out = vec![0.0f32; seq_len * hidden];
        for t in 0..seq_len {
            for d in 0..hidden {
                let mut sum = 0.0f32;
                let w_off = d * ksize;
                for k in 0..ksize {
                    let src_t = t as isize + k as isize - left_pad as isize;
                    if src_t >= 0 && (src_t as usize) < seq_len {
                        sum += glu[(src_t as usize) * hidden + d] * lc.depthwise_conv1d[w_off + k];
                    }
                }
                conv_out[t * hidden + d] = sum;
            }
        }

        let clamped = clamp_slice(&conv_out, grad_clip);
        let mut h = backend.rmsnorm(&clamped, Some(&lc.conv_norm), seq_len, hidden, eps);
        apply_act_inplace(&mut h, &self.config.hidden_act);
        let end = lc.linear_end.forward(&h, seq_len, backend);
        x.iter().zip(end.iter()).map(|(&r, &v)| r + v).collect()
    }

    fn run_attention(
        &self,
        attn: &AudioAttention,
        x: &[f32],
        seq_len: usize,
        blocked_mask: &[bool],
        backend: &Backend,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.hidden_size / num_heads;
        let chunk_size = cfg.attention_chunk_size;
        let max_past = cfg.attention_context_left - 1;
        let max_future = cfg.attention_context_right;
        let context_size = chunk_size + max_past + max_future;
        let num_blocks = seq_len.div_ceil(chunk_size);

        let q_scale = (head_dim as f64).powf(-0.5) / 2.0f64.ln();
        let k_scale = (1.0 + std::f64::consts::E).ln() / 2.0f64.ln();
        let per_dim: Vec<f32> = attn
            .per_dim_scale
            .iter()
            .map(|&sp| (q_scale as f32) * sp)
            .collect();

        let mut q = attn.q_proj.forward(x, seq_len, backend);
        let mut k = attn.k_proj.forward(x, seq_len, backend);
        let v = attn.v_proj.forward(x, seq_len, backend);

        for t in 0..seq_len {
            for h in 0..num_heads {
                let off = (t * num_heads + h) * head_dim;
                for d in 0..head_dim {
                    q[off + d] *= per_dim[d];
                    k[off + d] *= k_scale as f32;
                }
            }
        }

        // Relative keys: [pos_len, num_heads, head_dim]
        let rel_k = backend.linear(&self.pos_embed, &attn.relative_k_proj, None, self.pos_len);

        let softcap = cfg.attention_logit_cap;
        let invalid_val = cfg.attention_invalid_logits_value;
        let mut out = vec![0.0f32; seq_len * num_heads * head_dim];

        // Precompute shifted BD indices:
        // raw matrix_bd has shape [chunk_size, pos_len], padded on right with (context_size + 1 - pos_len) zeros,
        // flattened to [chunk_size * (context_size + 1)], sliced to [chunk_size * context_size],
        // reshaped to [chunk_size, context_size].
        let mut raw_bd = vec![0.0f32; chunk_size * (context_size + 1)];
        let mut logits = vec![0.0f32; context_size];

        for h in 0..num_heads {
            for b in 0..num_blocks {
                // Compute raw_bd for this (head, block)
                raw_bd.fill(0.0);
                for i in 0..chunk_size {
                    let q_t = b * chunk_size + i;
                    if q_t < seq_len {
                        let q_vec = &q[(q_t * num_heads + h) * head_dim
                            ..(q_t * num_heads + h + 1) * head_dim];
                        for p in 0..self.pos_len {
                            let rk_vec = &rel_k[(p * num_heads + h) * head_dim
                                ..(p * num_heads + h + 1) * head_dim];
                            raw_bd[i * (context_size + 1) + p] = dot_f32(q_vec, rk_vec);
                        }
                    }
                }

                for i in 0..chunk_size {
                    let q_t = b * chunk_size + i;
                    if q_t >= seq_len {
                        break;
                    }
                    let q_vec =
                        &q[(q_t * num_heads + h) * head_dim..(q_t * num_heads + h + 1) * head_dim];
                    let mask_base = (b * chunk_size + i) * context_size;
                    for j in 0..context_size {
                        let k_signed = (b * chunk_size) as isize + j as isize - max_past as isize;
                        let ac = if k_signed >= 0 && (k_signed as usize) < seq_len {
                            let kt = k_signed as usize;
                            let k_vec = &k[(kt * num_heads + h) * head_dim
                                ..(kt * num_heads + h + 1) * head_dim];
                            dot_f32(q_vec, k_vec)
                        } else {
                            0.0
                        };
                        let bd = raw_bd[i * context_size + j];
                        let mut score = ((ac + bd) / softcap).tanh() * softcap;
                        if !blocked_mask[mask_base + j] {
                            score = invalid_val;
                        }
                        logits[j] = score;
                    }

                    softmax_inplace(&mut logits);
                    let o_vec = &mut out
                        [(q_t * num_heads + h) * head_dim..(q_t * num_heads + h + 1) * head_dim];
                    for (j, &w) in logits.iter().enumerate().take(context_size) {
                        if w == 0.0 {
                            continue;
                        }
                        let k_signed = (b * chunk_size) as isize + j as isize - max_past as isize;
                        if k_signed >= 0 && (k_signed as usize) < seq_len {
                            let vt = k_signed as usize;
                            let v_vec = &v[(vt * num_heads + h) * head_dim
                                ..(vt * num_heads + h + 1) * head_dim];
                            for d in 0..head_dim {
                                o_vec[d] += w * v_vec[d];
                            }
                        }
                    }
                }
            }
        }

        attn.post.forward(&out, seq_len, backend)
    }
}

fn run_subsample_conv2d(
    input: &[f32], // [in_ch, h, w]
    in_ch: usize,
    h: usize,
    w: usize,
    mask: &[bool],
    layer: &Conv2dLayer,
    eps: f32,
) -> (Vec<f32>, usize, usize, Vec<bool>) {
    // Mask input along H (time) dimension
    let mut masked = input.to_vec();
    for c in 0..in_ch {
        for (y, &valid) in mask.iter().enumerate().take(h) {
            if !valid {
                let off = (c * h + y) * w;
                for x in 0..w {
                    masked[off + x] = 0.0;
                }
            }
        }
    }

    // Conv2d 3x3, stride 2, padding 1
    let out_h = (h + 2 - 3) / 2 + 1;
    let out_w = (w + 2 - 3) / 2 + 1;
    let out_ch = layer.out_ch;
    let mut conv_out = vec![0.0f32; out_ch * out_h * out_w];

    for oc in 0..out_ch {
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut sum = 0.0f32;
                for ic in 0..in_ch {
                    let w_base = (oc * in_ch + ic) * 9;
                    let i_base = ic * h * w;
                    for ky in 0..3isize {
                        let iy = (oy * 2) as isize + ky - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = (ox * 2) as isize + kx - 1;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            sum += masked[i_base + (iy as usize) * w + (ix as usize)]
                                * layer.weight[w_base + (ky as usize) * 3 + (kx as usize)];
                        }
                    }
                }
                conv_out[(oc * out_h + oy) * out_w + ox] = sum;
            }
        }
    }

    // Permute to [out_h, out_w, out_ch], apply LayerNorm(no bias) + ReLU, permute back to [out_ch, out_h, out_w]
    let hw = out_h * out_w;
    let mut nhwc = vec![0.0f32; hw * out_ch];
    for oc in 0..out_ch {
        for p in 0..hw {
            nhwc[p * out_ch + oc] = conv_out[oc * hw + p];
        }
    }
    let normed = layernorm_no_bias(&nhwc, &layer.norm_weight, hw, out_ch, eps);
    let mut out = vec![0.0f32; out_ch * hw];
    for oc in 0..out_ch {
        for p in 0..hw {
            out[oc * hw + p] = normed[p * out_ch + oc].max(0.0);
        }
    }

    let out_mask: Vec<bool> = mask.iter().step_by(2).take(out_h).copied().collect();
    (out, out_h, out_w, out_mask)
}

fn softplus_f32(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        (1.0 + v.exp()).ln()
    }
}

fn clamp_slice(x: &[f32], bound: f32) -> Vec<f32> {
    x.iter().map(|&v| v.clamp(-bound, bound)).collect()
}

fn apply_act_inplace(x: &mut [f32], act: &str) {
    if act == "silu" {
        for v in x.iter_mut() {
            *v = silu(*v);
        }
    } else {
        for v in x.iter_mut() {
            *v = gelu_pytorch_tanh(*v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_math_helpers_and_subsample_conv2d_shapes_and_masking() {
        // softplus: linear asymptote for large values and exact ln(2) at 0
        assert!((softplus_f32(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus_f32(25.0), 25.0);
        assert!(softplus_f32(-10.0) > 0.0 && softplus_f32(-10.0) < 1e-4);

        // clamp_slice & apply_act_inplace
        assert_eq!(clamp_slice(&[-5.0, 0.5, 5.0], 2.0), vec![-2.0, 0.5, 2.0]);
        let mut a = vec![0.0f32, 1.0];
        apply_act_inplace(&mut a, "silu");
        assert!(a[0].abs() < 1e-6 && (a[1] - silu(1.0)).abs() < 1e-6);

        // run_subsample_conv2d: 1x6x8 -> stride-2 -> out_h=3, out_w=4, out_ch=2
        let layer = Conv2dLayer {
            out_ch: 2,
            weight: vec![0.1f32; 2 * 9],
            norm_weight: vec![1.0f32; 2],
        };
        let input = vec![1.0f32; 6 * 8];
        let mask = vec![true, true, true, true, false, false];
        let (out, out_h, out_w, out_mask) =
            run_subsample_conv2d(&input, 1, 6, 8, &mask, &layer, 1e-5);
        assert_eq!((out_h, out_w), (3, 4));
        assert_eq!(out.len(), 2 * 3 * 4);
        assert_eq!(out_mask, vec![true, true, false]);
        // ReLU guarantees non-negative outputs
        assert!(out.iter().all(|&v| v >= 0.0 && v.is_finite()));
    }
}
