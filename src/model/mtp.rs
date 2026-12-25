//! Gemma 4 Multi-Token Prediction (MTP) speculative drafter (`gemma4-assistant` GGUF).
//!
//! Architecture (matches `llama.cpp/src/models/gemma4-assistant.cpp`):
//! - Concatenates target model's scaled token embedding `x` and post-final-RMSNorm hidden state `h`
//!   (`[2 * d_target]`) and projects via `nextn.pre_projection.weight` into `d_draft`.
//! - Runs `n_layer_nextn` lightweight KV-shared decoder layers (Q-only attention reading directly
//!   from the target model's last non-shared sliding/full KV caches + GeGLU MLP + layer scalar).
//! - Applies `output_norm`, projects to draft `logits` via tied `token_embd.weight`, and projects
//!   the recurrent hidden state `h_next` (`[d_target]`) via `nextn.post_projection.weight`.

use std::path::Path;

use crate::backend::cpu::{dot_f32, softmax_inplace};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::model::config::{Gemma4TextConfig, RopeParams};
use crate::model::text::{apply_rope_inplace, compute_inv_freq, compute_rope_cos_sin, KvCache};

struct MtpLayer {
    is_sliding: bool,
    head_dim: usize,
    num_heads: usize,
    kv_source_layer: usize,
    attn_norm: Vec<f32>,
    q_proj: WeightMatrix,
    q_norm: Vec<f32>,
    o_proj: WeightMatrix,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
    post_ffw_norm: Vec<f32>,
    layer_scalar: f32,
}

/// Gemma 4 MTP speculative drafter loaded from a `gemma4-assistant` GGUF file.
pub struct Gemma4MtpDrafter {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub target_hidden_size: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pre_proj: WeightMatrix,
    post_proj: WeightMatrix,
    layers: Vec<MtpLayer>,
    output_norm: Vec<f32>,
    lm_head: WeightMatrix,
    sliding_inv_freq: Vec<f32>,
    full_inv_freq: Vec<f32>,
}

impl Gemma4MtpDrafter {
    /// Load a `gemma4-assistant` GGUF drafter (supports F32, F16, BF16, Q8_0, Q4_0, Q4_K, etc.)
    /// bound to the given target model configuration and compute backend.
    pub fn load_gguf(
        path: &Path,
        target_cfg: &Gemma4TextConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let arch = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4-assistant");
        if arch != "gemma4-assistant" {
            return Err(Error::Config(format!(
                "MTP GGUF architecture '{arch}' is not 'gemma4-assistant'"
            )));
        }

        let k = |suffix: &str| format!("{arch}.{suffix}");
        let meta_usize = |suffix: &str, default: usize| -> usize {
            gguf.get_meta(&k(suffix))
                .and_then(|v| v.as_usize())
                .unwrap_or(default)
        };
        let meta_f32 = |suffix: &str, default: f32| -> f32 {
            gguf.get_meta(&k(suffix))
                .and_then(|v| v.as_f32())
                .unwrap_or(default)
        };

        let num_layers = gguf
            .get_meta(&k("nextn_predict_layers"))
            .and_then(|v| v.as_usize())
            .unwrap_or_else(|| meta_usize("block_count", 2));
        let hidden_size = meta_usize("embedding_length", 512);
        let target_hidden_size = meta_usize("embedding_length_out", target_cfg.hidden_size);
        if target_hidden_size != target_cfg.hidden_size {
            return Err(Error::Config(format!(
                "MTP target hidden size mismatch: drafter expects {target_hidden_size}, target model has {}",
                target_cfg.hidden_size
            )));
        }

        let num_heads = meta_usize("attention.head_count", target_cfg.num_attention_heads);
        let global_head_dim = meta_usize("attention.key_length", target_cfg.global_head_dim);
        let head_dim = meta_usize("attention.key_length_swa", target_cfg.head_dim);
        let sliding_window = meta_usize("attention.sliding_window", target_cfg.sliding_window);
        let rms_norm_eps = meta_f32("attention.layer_norm_rms_epsilon", target_cfg.rms_norm_eps);

        let rope_freq_full = gguf
            .get_meta(&k("rope.freq_base"))
            .and_then(|v| v.as_f64())
            .unwrap_or(target_cfg.full_rope.rope_theta);
        let rope_freq_swa = gguf
            .get_meta(&k("rope.freq_base_swa"))
            .and_then(|v| v.as_f64())
            .unwrap_or(target_cfg.sliding_rope.rope_theta);

        let is_swa_pattern: Vec<bool> = match gguf
            .get_meta(&k("attention.sliding_window_pattern"))
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .take(num_layers)
                .map(|v| v.as_bool().unwrap_or(true))
                .collect(),
            None => (0..num_layers).map(|i| i + 1 < num_layers).collect(),
        };

        // Resolve target KV source layers (last non-shared SWA and full layers of target model)
        let first_shared = target_cfg.first_kv_shared_layer_idx();
        let last_swa_kv = (0..first_shared)
            .rev()
            .find(|&idx| target_cfg.layer_types[idx] == "sliding_attention")
            .unwrap_or(first_shared.saturating_sub(2));
        let last_full_kv = (0..first_shared)
            .rev()
            .find(|&idx| target_cfg.layer_types[idx] == "full_attention")
            .unwrap_or(first_shared.saturating_sub(1));

        let load_wm = |name: &str| -> Result<WeightMatrix> {
            let (info, raw) = gguf.tensor_raw(name)?;
            WeightMatrix::from_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                raw.to_vec(),
                backend,
            )
        };

        let pre_proj = load_wm("nextn.pre_projection.weight")?;
        let post_proj = load_wm("nextn.post_projection.weight")?;
        let output_norm = gguf.load_f32("output_norm.weight")?.1;
        let lm_head = if gguf.contains("output.weight") {
            load_wm("output.weight")?
        } else {
            load_wm("token_embd.weight")?
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let is_sliding = is_swa_pattern.get(i).copied().unwrap_or(true);
            let layer_head_dim = if is_sliding {
                head_dim
            } else {
                global_head_dim
            };
            let kv_source_layer = if is_sliding {
                last_swa_kv
            } else {
                last_full_kv
            };
            let layer_scalar = gguf
                .load_scalar_f32(&format!("blk.{i}.layer_output_scale.weight"))
                .unwrap_or(1.0);

            layers.push(MtpLayer {
                is_sliding,
                head_dim: layer_head_dim,
                num_heads,
                kv_source_layer,
                attn_norm: gguf.load_f32(&format!("blk.{i}.attn_norm.weight"))?.1,
                q_proj: load_wm(&format!("blk.{i}.attn_q.weight"))?,
                q_norm: gguf.load_f32(&format!("blk.{i}.attn_q_norm.weight"))?.1,
                o_proj: load_wm(&format!("blk.{i}.attn_output.weight"))?,
                post_attention_norm: gguf
                    .load_f32(&format!("blk.{i}.post_attention_norm.weight"))?
                    .1,
                ffn_norm: gguf.load_f32(&format!("blk.{i}.ffn_norm.weight"))?.1,
                gate_proj: load_wm(&format!("blk.{i}.ffn_gate.weight"))?,
                up_proj: load_wm(&format!("blk.{i}.ffn_up.weight"))?,
                down_proj: load_wm(&format!("blk.{i}.ffn_down.weight"))?,
                post_ffw_norm: gguf.load_f32(&format!("blk.{i}.post_ffw_norm.weight"))?.1,
                layer_scalar,
            });
        }

        let sliding_inv_freq = compute_inv_freq(
            head_dim,
            &RopeParams {
                rope_type: "default".to_string(),
                rope_theta: rope_freq_swa,
                partial_rotary_factor: 1.0,
                factor: 1.0,
            },
        );
        let full_inv_freq = compute_inv_freq(
            global_head_dim,
            &RopeParams {
                rope_type: "proportional".to_string(),
                rope_theta: rope_freq_full,
                partial_rotary_factor: target_cfg.full_rope.partial_rotary_factor,
                factor: target_cfg.full_rope.factor,
            },
        );

        Ok(Self {
            num_layers,
            hidden_size,
            target_hidden_size,
            head_dim,
            global_head_dim,
            sliding_window,
            rms_norm_eps,
            pre_proj,
            post_proj,
            layers,
            output_norm,
            lm_head,
            sliding_inv_freq,
            full_inv_freq,
        })
    }

    /// Run one drafter forward pass for `seq_len` positions starting at `pos_start`.
    ///
    /// - `target_embd_scaled`: `[seq_len, target_hidden_size]` (already scaled by `sqrt(d_target)`)
    /// - `h_in`: `[seq_len, target_hidden_size]` (target post-final-RMSNorm hidden state or previous `h_next`)
    /// - `target_cache`: target model's KV cache (read-only; drafter never writes to KV cache)
    ///
    /// Returns `(logits: [seq_len, vocab], h_next: [seq_len, target_hidden_size])`.
    pub fn forward(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        backend: &Backend,
    ) -> (Vec<f32>, Vec<f32>) {
        let d_t = self.target_hidden_size;
        let d = self.hidden_size;
        let eps = self.rms_norm_eps;
        debug_assert_eq!(target_embd_scaled.len(), seq_len * d_t);
        debug_assert_eq!(h_in.len(), seq_len * d_t);

        // 1. Concat [x, h] per token and project into drafter hidden space
        let mut xh = Vec::with_capacity(seq_len * 2 * d_t);
        for t in 0..seq_len {
            xh.extend_from_slice(&target_embd_scaled[t * d_t..(t + 1) * d_t]);
            xh.extend_from_slice(&h_in[t * d_t..(t + 1) * d_t]);
        }
        let mut hidden_states = backend.linear(&xh, &self.pre_proj, None, seq_len);

        // 2. Precompute RoPE cos/sin for positions [pos_start .. pos_start + seq_len]
        let (sliding_cos, sliding_sin) =
            compute_rope_cos_sin(pos_start, seq_len, self.head_dim, &self.sliding_inv_freq);
        let (full_cos, full_sin) = compute_rope_cos_sin(
            pos_start,
            seq_len,
            self.global_head_dim,
            &self.full_inv_freq,
        );

        // 3. Drafter decoder layers (KV-shared with target model)
        for layer in &self.layers {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(&hidden_states, Some(&layer.attn_norm), seq_len, d, eps);

            let (cos, sin) = if layer.is_sliding {
                (&sliding_cos, &sliding_sin)
            } else {
                (&full_cos, &full_sin)
            };

            let mut q = backend.linear(&normed, &layer.q_proj, None, seq_len);
            q = backend.rmsnorm(
                &q,
                Some(&layer.q_norm),
                seq_len * layer.num_heads,
                layer.head_dim,
                eps,
            );
            apply_rope_inplace(&mut q, cos, sin, seq_len, layer.num_heads, layer.head_dim);

            let kv = target_cache.layers[layer.kv_source_layer]
                .as_ref()
                .expect("MTP drafter KV source layer missing from target cache");
            let total_kv = kv.seq_len;
            let num_kv_heads = kv.num_kv_heads;
            let kv_groups = layer.num_heads / num_kv_heads;
            let hd = layer.head_dim;

            let mut attn_out = vec![0.0f32; seq_len * layer.num_heads * hd];
            let mut scores = vec![0.0f32; total_kv];

            for h in 0..layer.num_heads {
                let kvh = h / kv_groups;
                for qi in 0..seq_len {
                    let q_pos = pos_start + qi;
                    let q_vec =
                        &q[(qi * layer.num_heads + h) * hd..(qi * layer.num_heads + h + 1) * hd];
                    for ki in 0..total_kv {
                        let causal = ki <= q_pos;
                        let in_win = if layer.is_sliding {
                            q_pos >= ki && (q_pos - ki) < self.sliding_window
                        } else {
                            true
                        };
                        if causal && in_win {
                            let k_vec = &kv.k[(ki * num_kv_heads + kvh) * hd
                                ..(ki * num_kv_heads + kvh + 1) * hd];
                            scores[ki] = dot_f32(q_vec, k_vec);
                        } else {
                            scores[ki] = f32::NEG_INFINITY;
                        }
                    }
                    softmax_inplace(&mut scores);
                    let o_vec = &mut attn_out
                        [(qi * layer.num_heads + h) * hd..(qi * layer.num_heads + h + 1) * hd];
                    for ki in 0..total_kv {
                        let w = scores[ki];
                        if w == 0.0 {
                            continue;
                        }
                        let v_vec = &kv.v
                            [(ki * num_kv_heads + kvh) * hd..(ki * num_kv_heads + kvh + 1) * hd];
                        for j in 0..hd {
                            o_vec[j] += w * v_vec[j];
                        }
                    }
                }
            }

            let attn_proj = backend.linear(&attn_out, &layer.o_proj, None, seq_len);
            let attn_normed = backend.rmsnorm(
                &attn_proj,
                Some(&layer.post_attention_norm),
                seq_len,
                d,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + attn_normed[i];
            }

            // GeGLU MLP
            let residual = hidden_states.clone();
            let mlp_in = backend.rmsnorm(&hidden_states, Some(&layer.ffn_norm), seq_len, d, eps);
            let gate = backend.linear(&mlp_in, &layer.gate_proj, None, seq_len);
            let up = backend.linear(&mlp_in, &layer.up_proj, None, seq_len);
            let gated = backend.geglu(&gate, &up, false);
            let ff_out = backend.linear(&gated, &layer.down_proj, None, seq_len);
            let ff_normed = backend.rmsnorm(&ff_out, Some(&layer.post_ffw_norm), seq_len, d, eps);
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + ff_normed[i];
            }

            if layer.layer_scalar != 1.0 {
                for v in &mut hidden_states {
                    *v *= layer.layer_scalar;
                }
            }
        }

        // 4. Final output norm -> draft logits + recurrent h_next
        let normed = backend.rmsnorm(&hidden_states, Some(&self.output_norm), seq_len, d, eps);
        let logits = backend.linear(&normed, &self.lm_head, None, seq_len);
        let h_next = backend.linear(&normed, &self.post_proj, None, seq_len);
        (logits, h_next)
    }
}
