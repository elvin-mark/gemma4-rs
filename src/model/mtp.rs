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

use crate::backend::cpu::causal_gqa_attention_kv;
use crate::backend::cuda::{
    CudaBackend, SCRATCH_ATTN_OUT, SCRATCH_FF_OUT, SCRATCH_H, SCRATCH_K, SCRATCH_LOGITS,
    SCRATCH_MLP_ACT, SCRATCH_MLP_UP, SCRATCH_MOE_H1, SCRATCH_NORMED, SCRATCH_Q, SCRATCH_TMP,
    SCRATCH_V,
};
use crate::backend::metal::session::MetalBufRef;
use crate::backend::metal::{
    MetalBackend, MetalSession, METAL_SCRATCH_ARGMAX_OUT, METAL_SCRATCH_ARGMAX_TMP,
    METAL_SCRATCH_ATTN_OUT, METAL_SCRATCH_ATTN_SPLIT, METAL_SCRATCH_FF_OUT, METAL_SCRATCH_H,
    METAL_SCRATCH_LOGITS, METAL_SCRATCH_MLP_ACT, METAL_SCRATCH_MLP_UP, METAL_SCRATCH_MOE_H1,
    METAL_SCRATCH_NORMED, METAL_SCRATCH_Q, METAL_SCRATCH_TMP,
};
use crate::backend::vulkan::session::VulkanBufRef;
use crate::backend::vulkan::{
    VulkanBackend, VulkanSession, VK_SCRATCH_ARGMAX_OUT, VK_SCRATCH_ARGMAX_TMP,
    VK_SCRATCH_ATTN_OUT, VK_SCRATCH_ATTN_SPLIT, VK_SCRATCH_FF_OUT, VK_SCRATCH_H, VK_SCRATCH_LOGITS,
    VK_SCRATCH_MLP_ACT, VK_SCRATCH_MLP_UP, VK_SCRATCH_MOE_H1, VK_SCRATCH_NORMED, VK_SCRATCH_Q,
    VK_SCRATCH_TMP,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::model::config::{Gemma4TextConfig, RopeParams};
use crate::model::text::{
    apply_rope_inplace, compute_inv_freq, compute_rope_cos_sin, GpuNorm, KvCache, KvCacheType,
};

struct MtpLayer {
    is_sliding: bool,
    head_dim: usize,
    num_heads: usize,
    kv_source_layer: usize,
    attn_norm: GpuNorm,
    q_proj: WeightMatrix,
    q_norm: GpuNorm,
    o_proj: WeightMatrix,
    post_attention_norm: GpuNorm,
    ffn_norm: GpuNorm,
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
    post_ffw_norm: GpuNorm,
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
    output_norm: GpuNorm,
    lm_head: WeightMatrix,
    sliding_inv_freq: GpuNorm,
    full_inv_freq: GpuNorm,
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
            let (info, raw) = gguf.tensor_shared(name)?;
            WeightMatrix::from_shared_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                raw,
                backend,
            )
        };

        let pre_proj = load_wm("nextn.pre_projection.weight")?;
        let post_proj = load_wm("nextn.post_projection.weight")?;
        let output_norm = GpuNorm::new(gguf.load_f32("output_norm.weight")?.1, backend)?;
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
                attn_norm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_norm.weight"))?.1,
                    backend,
                )?,
                q_proj: load_wm(&format!("blk.{i}.attn_q.weight"))?,
                q_norm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_q_norm.weight"))?.1,
                    backend,
                )?,
                o_proj: load_wm(&format!("blk.{i}.attn_output.weight"))?,
                post_attention_norm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_attention_norm.weight"))?
                        .1,
                    backend,
                )?,
                ffn_norm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.ffn_norm.weight"))?.1,
                    backend,
                )?,
                gate_proj: load_wm(&format!("blk.{i}.ffn_gate.weight"))?,
                up_proj: load_wm(&format!("blk.{i}.ffn_up.weight"))?,
                down_proj: load_wm(&format!("blk.{i}.ffn_down.weight"))?,
                post_ffw_norm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_ffw_norm.weight"))?.1,
                    backend,
                )?,
                layer_scalar,
            });
        }

        let sliding_inv_freq = GpuNorm::new(
            compute_inv_freq(
                head_dim,
                &RopeParams {
                    rope_type: "default".to_string(),
                    rope_theta: rope_freq_swa,
                    partial_rotary_factor: 1.0,
                    factor: 1.0,
                },
            ),
            backend,
        )?;
        let full_inv_freq = GpuNorm::new(
            compute_inv_freq(
                global_head_dim,
                &RopeParams {
                    rope_type: "proportional".to_string(),
                    rope_theta: rope_freq_full,
                    partial_rotary_factor: target_cfg.full_rope.partial_rotary_factor,
                    factor: target_cfg.full_rope.factor,
                },
            ),
            backend,
        )?;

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
        let check_gpu_only_kv = |name: &str, e: &Error| {
            let gpu_only_kv = target_cache
                .layers
                .iter()
                .flatten()
                .any(|kv| kv.seq_len > 0 && !kv.has_cpu_data());
            if gpu_only_kv {
                panic!("{name} MTP drafter failed with GPU-resident target KV cache: {e}");
            }
            eprintln!("[{name} fallback mtp]: {e}");
        };

        match backend {
            Backend::Cuda(cu) => {
                match self.forward_cuda(
                    target_embd_scaled,
                    h_in,
                    pos_start,
                    seq_len,
                    target_cache,
                    cu,
                ) {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("CUDA", &e),
                }
            }
            Backend::Metal(mt) => {
                match self.forward_metal(
                    target_embd_scaled,
                    h_in,
                    pos_start,
                    seq_len,
                    target_cache,
                    mt,
                ) {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("Metal", &e),
                }
            }
            Backend::Vulkan(vk) => {
                match self.forward_vulkan(
                    target_embd_scaled,
                    h_in,
                    pos_start,
                    seq_len,
                    target_cache,
                    vk,
                ) {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("Vulkan", &e),
                }
            }
            Backend::Cpu { .. } => {}
        }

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
        let (sliding_cos, sliding_sin) = compute_rope_cos_sin(
            pos_start,
            seq_len,
            self.head_dim,
            self.sliding_inv_freq.as_slice(),
        );
        let (full_cos, full_sin) = compute_rope_cos_sin(
            pos_start,
            seq_len,
            self.global_head_dim,
            self.full_inv_freq.as_slice(),
        );
        let num_threads = match backend {
            Backend::Cpu { num_threads } => *num_threads,
            _ => std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        };

        // 3. Drafter decoder layers (KV-shared with target model)
        for layer in &self.layers {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(
                &hidden_states,
                Some(layer.attn_norm.as_slice()),
                seq_len,
                d,
                eps,
            );

            let (cos, sin) = if layer.is_sliding {
                (&sliding_cos, &sliding_sin)
            } else {
                (&full_cos, &full_sin)
            };

            let mut q = backend.linear(&normed, &layer.q_proj, None, seq_len);
            q = backend.rmsnorm(
                &q,
                Some(layer.q_norm.as_slice()),
                seq_len * layer.num_heads,
                layer.head_dim,
                eps,
            );
            apply_rope_inplace(&mut q, cos, sin, seq_len, layer.num_heads, layer.head_dim);

            let kv = target_cache.layers[layer.kv_source_layer]
                .as_ref()
                .expect("MTP drafter KV source layer missing from target cache");
            let attn_out = causal_gqa_attention_kv(
                &q,
                kv.cpu_kv_ref(),
                seq_len,
                pos_start,
                kv.seq_len,
                layer.num_heads,
                kv.num_kv_heads,
                layer.head_dim,
                if layer.is_sliding {
                    Some(self.sliding_window)
                } else {
                    None
                },
                None,
                kv.ring_cap,
                num_threads,
            );

            let attn_proj = backend.linear(&attn_out, &layer.o_proj, None, seq_len);
            let attn_normed = backend.rmsnorm(
                &attn_proj,
                Some(layer.post_attention_norm.as_slice()),
                seq_len,
                d,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + attn_normed[i];
            }

            // GeGLU MLP
            let residual = hidden_states.clone();
            let mlp_in = backend.rmsnorm(
                &hidden_states,
                Some(layer.ffn_norm.as_slice()),
                seq_len,
                d,
                eps,
            );
            let ff_out = backend.mlp_geglu(
                &mlp_in,
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
                seq_len,
                false,
            );
            let ff_normed = backend.rmsnorm(
                &ff_out,
                Some(layer.post_ffw_norm.as_slice()),
                seq_len,
                d,
                eps,
            );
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
        let normed = backend.rmsnorm(
            &hidden_states,
            Some(self.output_norm.as_slice()),
            seq_len,
            d,
            eps,
        );
        let logits = backend.linear(&normed, &self.lm_head, None, seq_len);
        let h_next = backend.linear(&normed, &self.post_proj, None, seq_len);
        (logits, h_next)
    }

    /// Greedy single-token draft pass: on CUDA runs on-GPU `argmax` (copying 4 bytes instead of
    /// `vocab * 4` bytes over PCIe), returning `(draft_token_id, h_next)`.
    pub fn forward_greedy(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        target_cache: &KvCache,
        backend: &Backend,
    ) -> (u32, Vec<f32>) {
        let check_gpu_only_kv = |name: &str, e: &Error| {
            let gpu_only_kv = target_cache
                .layers
                .iter()
                .flatten()
                .any(|kv| kv.seq_len > 0 && !kv.has_cpu_data());
            if gpu_only_kv {
                panic!("{name} MTP greedy drafter failed with GPU-resident target KV cache: {e}");
            }
            eprintln!("[{name} fallback mtp_greedy]: {e}");
        };

        match backend {
            Backend::Cuda(cu) => {
                let cuda_res = (|| -> Result<(u32, Vec<f32>)> {
                    let (mut sess, logits_ptr, hnext_ptr) = self.forward_cuda_core(
                        target_embd_scaled,
                        h_in,
                        pos_start,
                        1,
                        target_cache,
                        cu,
                    )?;
                    let vocab = self.lm_head.out_features;
                    let d_t = self.target_hidden_size;
                    let tok = sess.argmax_u32(logits_ptr, vocab)?;
                    let h_next = sess.dtoh_f32(hnext_ptr, d_t)?;
                    Ok((tok, h_next))
                })();
                match cuda_res {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("CUDA", &e),
                }
            }
            Backend::Metal(mt) => {
                let metal_res = (|| -> Result<(u32, Vec<f32>)> {
                    let vocab = self.lm_head.out_features;
                    let d_t = self.target_hidden_size;
                    let (mut sess, logits_buf, hnext_buf) = self.forward_metal_core(
                        target_embd_scaled,
                        h_in,
                        pos_start,
                        1,
                        target_cache,
                        mt,
                    )?;
                    let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
                    let argmax_tmp =
                        sess.ensure_slot(METAL_SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
                    let argmax_out = sess.ensure_slot(METAL_SCRATCH_ARGMAX_OUT, 16)?;
                    sess.argmax_launch(logits_buf, 0, vocab, argmax_tmp, argmax_out, 0);
                    let tok = sess.read_u32_scalar(argmax_out);
                    let h_next = sess.read_f32(hnext_buf, 0, d_t);
                    Ok((tok, h_next))
                })();
                match metal_res {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("Metal", &e),
                }
            }
            Backend::Vulkan(vk) => {
                let vk_res = (|| -> Result<(u32, Vec<f32>)> {
                    let vocab = self.lm_head.out_features;
                    let d_t = self.target_hidden_size;
                    let (mut sess, logits_buf, hnext_buf) = self.forward_vulkan_core(
                        target_embd_scaled,
                        h_in,
                        pos_start,
                        1,
                        target_cache,
                        vk,
                    )?;
                    let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
                    let argmax_tmp = sess.ensure_slot(VK_SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
                    let argmax_out = sess.ensure_slot(VK_SCRATCH_ARGMAX_OUT, 16)?;
                    sess.argmax_launch(logits_buf, 0, vocab, argmax_tmp, argmax_out, 0)?;
                    let tok = sess.read_u32_scalar(argmax_out)?;
                    let h_next = sess.read_f32(hnext_buf, 0, d_t)?;
                    Ok((tok, h_next))
                })();
                match vk_res {
                    Ok(out) => return out,
                    Err(e) => check_gpu_only_kv("Vulkan", &e),
                }
            }
            Backend::Cpu { .. } => {}
        }
        let cpu_fallback = Backend::Cpu { num_threads: 4 };
        let eff_backend = if backend.is_gpu() {
            &cpu_fallback
        } else {
            backend
        };
        let (logits, h_next) = self.forward(
            target_embd_scaled,
            h_in,
            pos_start,
            1,
            target_cache,
            eff_backend,
        );
        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as u32;
            }
        }
        (best_i, h_next)
    }

    /// Full GPU-resident MTP drafter pass reading directly from the target model's CUDA KV cache.
    fn forward_cuda(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        cu: &CudaBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_t = self.target_hidden_size;
        let vocab = self.lm_head.out_features;
        let (sess, logits_ptr, hnext_ptr) = self.forward_cuda_core(
            target_embd_scaled,
            h_in,
            pos_start,
            seq_len,
            target_cache,
            cu,
        )?;
        let logits = sess.dtoh_f32(logits_ptr, seq_len * vocab)?;
        let h_next = sess.dtoh_f32(hnext_ptr, seq_len * d_t)?;
        Ok((logits, h_next))
    }

    fn forward_cuda_core<'a>(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        cu: &'a CudaBackend,
    ) -> Result<(crate::backend::cuda::CudaSession<'a>, u64, u64)> {
        let d_t = self.target_hidden_size;
        let d = self.hidden_size;
        let eps = self.rms_norm_eps;
        let vocab = self.lm_head.out_features;
        let max_q = self
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(d);
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.gate_proj.out_features)
            .max()
            .unwrap_or(d);

        let mut sess = cu.begin_session()?;
        let emb_ptr = sess.ensure_slot(SCRATCH_K, seq_len * d_t * 4)?;
        let hin_ptr = sess.ensure_slot(SCRATCH_V, seq_len * d_t * 4)?;
        let tmp_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * (2 * d_t).max(d) * 4)?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * d * 4)?;
        let normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * d * 4)?;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * max_q * 4)?;
        let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * max_q * 4)?;
        let mlp_act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * max_inter * 4)?;
        let mlp_up_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * max_inter * 4)?;
        let ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * d * 4)?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        let hnext_ptr = sess.ensure_slot(SCRATCH_MOE_H1, seq_len * d_t * 4)?;

        sess.htod_f32(emb_ptr, target_embd_scaled)?;
        sess.htod_f32(hin_ptr, h_in)?;
        sess.concat_two(emb_ptr, hin_ptr, tmp_ptr, seq_len, d_t)?;

        let pre_desc = self
            .pre_proj
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA mtp pre_proj".into()))?;
        sess.linear(tmp_ptr, pre_desc, h_ptr, seq_len)?;

        let sliding_freq_ptr = self
            .sliding_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA mtp sliding_inv_freq".into()))?;
        let full_freq_ptr = self
            .full_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA mtp full_inv_freq".into()))?;

        for layer in &self.layers {
            sess.rmsnorm(
                h_ptr,
                layer.attn_norm.cuda_ptr(),
                normed_ptr,
                seq_len,
                d,
                eps,
            )?;

            let q_desc = layer
                .q_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mtp q_proj".into()))?;
            sess.linear(normed_ptr, q_desc, q_ptr, seq_len)?;
            sess.rmsnorm(
                q_ptr,
                layer.q_norm.cuda_ptr(),
                q_ptr,
                seq_len * layer.num_heads,
                layer.head_dim,
                eps,
            )?;
            let inv_freq_ptr = if layer.is_sliding {
                sliding_freq_ptr
            } else {
                full_freq_ptr
            };
            sess.rope_inplace(
                q_ptr,
                inv_freq_ptr,
                seq_len,
                pos_start,
                layer.num_heads,
                layer.head_dim,
            )?;

            let kv = target_cache.layers[layer.kv_source_layer]
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP KV source layer missing".into()))?;
            let src_k = kv
                .gpu_k
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP target CUDA KV cache K missing".into()))?
                .ptr();
            let src_v = kv
                .gpu_v
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP target CUDA KV cache V missing".into()))?
                .ptr();
            let mtp_kv_mode = match target_cache.kv_type.effective_for_head_dim(layer.head_dim) {
                crate::model::text::KvCacheType::Q8_0 => 2u32,
                _ => 1u32,
            };
            sess.gqa_attention(
                q_ptr,
                src_k,
                src_v,
                None,
                attn_out_ptr,
                seq_len,
                pos_start,
                kv.seq_len,
                layer.num_heads,
                kv.num_kv_heads,
                layer.head_dim,
                if layer.is_sliding {
                    Some(self.sliding_window)
                } else {
                    None
                },
                mtp_kv_mode,
                kv.ring_cap,
            )?;

            let o_desc = layer
                .o_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mtp o_proj".into()))?;
            sess.linear(attn_out_ptr, o_desc, tmp_ptr, seq_len)?;
            sess.rmsnorm(
                tmp_ptr,
                layer.post_attention_norm.cuda_ptr(),
                tmp_ptr,
                seq_len,
                d,
                eps,
            )?;
            sess.residual_add(h_ptr, h_ptr, tmp_ptr, seq_len * d)?;

            // GeGLU MLP
            sess.rmsnorm(
                h_ptr,
                layer.ffn_norm.cuda_ptr(),
                normed_ptr,
                seq_len,
                d,
                eps,
            )?;
            let gd = layer
                .gate_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mtp gate_proj".into()))?;
            let ud = layer
                .up_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mtp up_proj".into()))?;
            let dd = layer
                .down_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mtp down_proj".into()))?;
            if gd.quant == ud.quant {
                sess.mlp_gate_up_geglu(normed_ptr, gd, ud, mlp_act_ptr, seq_len, false)?;
            } else {
                sess.linear(normed_ptr, gd, mlp_act_ptr, seq_len)?;
                sess.linear(normed_ptr, ud, mlp_up_ptr, seq_len)?;
                sess.geglu(
                    mlp_act_ptr,
                    mlp_up_ptr,
                    mlp_act_ptr,
                    seq_len * gd.out_features,
                    false,
                )?;
            }
            sess.linear(mlp_act_ptr, dd, ff_out_ptr, seq_len)?;
            sess.rmsnorm(
                ff_out_ptr,
                layer.post_ffw_norm.cuda_ptr(),
                tmp_ptr,
                seq_len,
                d,
                eps,
            )?;
            sess.residual_add(h_ptr, h_ptr, tmp_ptr, seq_len * d)?;

            if layer.layer_scalar != 1.0 {
                sess.scale_inplace(h_ptr, layer.layer_scalar, seq_len * d)?;
            }
        }

        sess.rmsnorm(
            h_ptr,
            self.output_norm.cuda_ptr(),
            normed_ptr,
            seq_len,
            d,
            eps,
        )?;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA mtp lm_head".into()))?;
        let post_desc = self
            .post_proj
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA mtp post_proj".into()))?;
        sess.linear(normed_ptr, lm_desc, logits_ptr, seq_len)?;
        sess.linear(normed_ptr, post_desc, hnext_ptr, seq_len)?;

        Ok((sess, logits_ptr, hnext_ptr))
    }

    /// Full GPU-resident MTP drafter pass reading directly from the target model's Metal KV cache.
    fn forward_metal(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        mt: &MetalBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_t = self.target_hidden_size;
        let vocab = self.lm_head.out_features;
        let (mut sess, logits_buf, hnext_buf) = self.forward_metal_core(
            target_embd_scaled,
            h_in,
            pos_start,
            seq_len,
            target_cache,
            mt,
        )?;
        let logits = sess.read_f32(logits_buf, 0, seq_len * vocab);
        let h_next = sess.read_f32(hnext_buf, 0, seq_len * d_t);
        Ok((logits, h_next))
    }

    fn forward_metal_core<'a>(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        mt: &'a MetalBackend,
    ) -> Result<(MetalSession<'a>, MetalBufRef, MetalBufRef)> {
        let d_t = self.target_hidden_size;
        let d = self.hidden_size;
        let eps = self.rms_norm_eps;
        let vocab = self.lm_head.out_features;
        let max_hd = self.head_dim.max(self.global_head_dim);
        if max_hd > 512 {
            return Err(Error::Backend(format!(
                "Metal MTP drafter requires head_dim <= 512, got {max_hd}"
            )));
        }
        let max_nh = self.layers.iter().map(|l| l.num_heads).max().unwrap_or(1);
        let max_q = self
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(d);
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.gate_proj.out_features)
            .max()
            .unwrap_or(d);

        let mut xh = Vec::with_capacity(seq_len * 2 * d_t);
        for t in 0..seq_len {
            xh.extend_from_slice(&target_embd_scaled[t * d_t..(t + 1) * d_t]);
            xh.extend_from_slice(&h_in[t * d_t..(t + 1) * d_t]);
        }

        let mut sess = mt.begin_session()?;
        let tmp_buf = sess.ensure_slot(METAL_SCRATCH_TMP, seq_len * (2 * d_t).max(d) * 4)?;
        let h_buf = sess.ensure_slot(METAL_SCRATCH_H, seq_len * d * 4)?;
        let normed_buf = sess.ensure_slot(METAL_SCRATCH_NORMED, seq_len * d * 4)?;
        let q_buf = sess.ensure_slot(METAL_SCRATCH_Q, seq_len * max_q * 4)?;
        let attn_out_buf = sess.ensure_slot(METAL_SCRATCH_ATTN_OUT, seq_len * max_q * 4)?;
        let attn_split_buf =
            sess.ensure_slot(METAL_SCRATCH_ATTN_SPLIT, max_nh * 32 * (2 + max_hd) * 4)?;
        let mlp_act_buf = sess.ensure_slot(METAL_SCRATCH_MLP_ACT, seq_len * max_inter * 4)?;
        let mlp_up_buf = sess.ensure_slot(METAL_SCRATCH_MLP_UP, seq_len * max_inter * 4)?;
        let ff_out_buf = sess.ensure_slot(METAL_SCRATCH_FF_OUT, seq_len * d * 4)?;
        let logits_buf = sess.ensure_slot(METAL_SCRATCH_LOGITS, seq_len * vocab * 4)?;
        let hnext_buf = sess.ensure_slot(METAL_SCRATCH_MOE_H1, seq_len * d_t * 4)?;

        sess.write_f32(tmp_buf, &xh);

        let pre_desc = self
            .pre_proj
            .metal_desc()
            .ok_or_else(|| Error::Backend("missing Metal mtp pre_proj".into()))?;
        sess.linear(tmp_buf, 0, pre_desc, h_buf, seq_len)?;

        let sliding_freq = self
            .sliding_inv_freq
            .metal_buf()
            .ok_or_else(|| Error::Backend("missing Metal mtp sliding_inv_freq".into()))?;
        let full_freq = self
            .full_inv_freq
            .metal_buf()
            .ok_or_else(|| Error::Backend("missing Metal mtp full_inv_freq".into()))?;

        for layer in &self.layers {
            sess.rmsnorm(
                h_buf,
                layer.attn_norm.metal_buf(),
                normed_buf,
                seq_len,
                d,
                eps,
            );

            let q_desc = layer
                .q_proj
                .metal_desc()
                .ok_or_else(|| Error::Backend("missing Metal mtp q_proj".into()))?;
            sess.linear(normed_buf, 0, q_desc, q_buf, seq_len)?;
            let inv_freq = if layer.is_sliding {
                sliding_freq
            } else {
                full_freq
            };
            sess.rmsnorm_rope_kv(
                q_buf,
                layer.q_norm.metal_buf(),
                Some(inv_freq),
                q_buf.raw,
                seq_len,
                pos_start,
                layer.num_heads,
                layer.head_dim,
                eps,
                false,
                0,
                0,
            )?;

            let kv = target_cache.layers[layer.kv_source_layer]
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP KV source layer missing".into()))?;
            let src_k = kv
                .metal_k
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP target Metal KV cache K missing".into()))?;
            let src_v = kv
                .metal_v
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP target Metal KV cache V missing".into()))?;
            let attn_kv_mode = match target_cache.kv_type.effective_for_head_dim(layer.head_dim) {
                KvCacheType::Q8_0 => 2u32,
                _ => 1u32,
            };
            sess.gqa_attention(
                q_buf,
                src_k,
                src_v,
                None,
                attn_out_buf,
                attn_split_buf,
                seq_len,
                pos_start,
                kv.seq_len,
                layer.num_heads,
                kv.num_kv_heads,
                layer.head_dim,
                if layer.is_sliding {
                    Some(self.sliding_window)
                } else {
                    None
                },
                attn_kv_mode,
                kv.ring_cap,
            )?;

            let o_desc = layer
                .o_proj
                .metal_desc()
                .ok_or_else(|| Error::Backend("missing Metal mtp o_proj".into()))?;
            sess.linear(attn_out_buf, 0, o_desc, tmp_buf, seq_len)?;
            sess.rmsnorm_residual_add(
                tmp_buf,
                layer.post_attention_norm.metal_buf(),
                h_buf,
                seq_len,
                d,
                eps,
                1.0,
            );

            // GeGLU MLP
            sess.rmsnorm(
                h_buf,
                layer.ffn_norm.metal_buf(),
                normed_buf,
                seq_len,
                d,
                eps,
            );
            let gd = layer
                .gate_proj
                .metal_desc()
                .ok_or_else(|| Error::Backend("missing Metal mtp gate_proj".into()))?;
            let ud = layer
                .up_proj
                .metal_desc()
                .ok_or_else(|| Error::Backend("missing Metal mtp up_proj".into()))?;
            let dd = layer
                .down_proj
                .metal_desc()
                .ok_or_else(|| Error::Backend("missing Metal mtp down_proj".into()))?;
            if gd.quant == ud.quant {
                sess.mlp_gate_up_geglu(normed_buf, gd, ud, mlp_act_buf, seq_len, false)?;
            } else {
                sess.linear(normed_buf, 0, gd, mlp_act_buf, seq_len)?;
                sess.linear(normed_buf, 0, ud, mlp_up_buf, seq_len)?;
                sess.geglu(
                    mlp_act_buf,
                    mlp_up_buf,
                    mlp_act_buf,
                    seq_len * gd.out_features,
                    false,
                );
            }
            sess.linear(mlp_act_buf, 0, dd, ff_out_buf, seq_len)?;
            sess.rmsnorm_residual_add(
                ff_out_buf,
                layer.post_ffw_norm.metal_buf(),
                h_buf,
                seq_len,
                d,
                eps,
                1.0,
            );

            if layer.layer_scalar != 1.0 {
                sess.scale_inplace(h_buf, layer.layer_scalar, seq_len * d);
            }
        }

        sess.rmsnorm(
            h_buf,
            self.output_norm.metal_buf(),
            normed_buf,
            seq_len,
            d,
            eps,
        );
        let lm_desc = self
            .lm_head
            .metal_desc()
            .ok_or_else(|| Error::Backend("missing Metal mtp lm_head".into()))?;
        let post_desc = self
            .post_proj
            .metal_desc()
            .ok_or_else(|| Error::Backend("missing Metal mtp post_proj".into()))?;
        sess.linear(normed_buf, 0, lm_desc, logits_buf, seq_len)?;
        sess.linear(normed_buf, 0, post_desc, hnext_buf, seq_len)?;

        Ok((sess, logits_buf, hnext_buf))
    }

    /// Full GPU-resident MTP drafter pass reading directly from the target model's Vulkan KV cache.
    fn forward_vulkan(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        vk: &VulkanBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_t = self.target_hidden_size;
        let vocab = self.lm_head.out_features;
        let (mut sess, logits_buf, hnext_buf) = self.forward_vulkan_core(
            target_embd_scaled,
            h_in,
            pos_start,
            seq_len,
            target_cache,
            vk,
        )?;
        let logits = sess.read_f32(logits_buf, 0, seq_len * vocab)?;
        let h_next = sess.read_f32(hnext_buf, 0, seq_len * d_t)?;
        Ok((logits, h_next))
    }

    fn forward_vulkan_core<'a>(
        &self,
        target_embd_scaled: &[f32],
        h_in: &[f32],
        pos_start: usize,
        seq_len: usize,
        target_cache: &KvCache,
        vk: &'a VulkanBackend,
    ) -> Result<(VulkanSession<'a>, VulkanBufRef, VulkanBufRef)> {
        let d_t = self.target_hidden_size;
        let d = self.hidden_size;
        let eps = self.rms_norm_eps;
        let vocab = self.lm_head.out_features;
        let max_hd = self.head_dim.max(self.global_head_dim);
        if max_hd > 512 {
            return Err(Error::Backend(format!(
                "Vulkan MTP drafter requires head_dim <= 512, got {max_hd}"
            )));
        }
        let max_nh = self.layers.iter().map(|l| l.num_heads).max().unwrap_or(1);
        let max_q = self
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(d);
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.gate_proj.out_features)
            .max()
            .unwrap_or(d);

        let mut xh = Vec::with_capacity(seq_len * 2 * d_t);
        for t in 0..seq_len {
            xh.extend_from_slice(&target_embd_scaled[t * d_t..(t + 1) * d_t]);
            xh.extend_from_slice(&h_in[t * d_t..(t + 1) * d_t]);
        }

        let mut sess = vk.begin_session()?;
        let tmp_buf = sess.ensure_slot(VK_SCRATCH_TMP, seq_len * (2 * d_t).max(d) * 4)?;
        let h_buf = sess.ensure_slot(VK_SCRATCH_H, seq_len * d * 4)?;
        let normed_buf = sess.ensure_slot(VK_SCRATCH_NORMED, seq_len * d * 4)?;
        let q_buf = sess.ensure_slot(VK_SCRATCH_Q, seq_len * max_q * 4)?;
        let attn_out_buf = sess.ensure_slot(VK_SCRATCH_ATTN_OUT, seq_len * max_q * 4)?;
        let attn_split_buf =
            sess.ensure_slot(VK_SCRATCH_ATTN_SPLIT, max_nh * 32 * (2 + max_hd) * 4)?;
        let mlp_act_buf = sess.ensure_slot(VK_SCRATCH_MLP_ACT, seq_len * max_inter * 4)?;
        let mlp_up_buf = sess.ensure_slot(VK_SCRATCH_MLP_UP, seq_len * max_inter * 4)?;
        let ff_out_buf = sess.ensure_slot(VK_SCRATCH_FF_OUT, seq_len * d * 4)?;
        let logits_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, seq_len * vocab * 4)?;
        let hnext_buf = sess.ensure_slot(VK_SCRATCH_MOE_H1, seq_len * d_t * 4)?;

        sess.write_f32(tmp_buf, &xh);

        let pre_desc = self
            .pre_proj
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan mtp pre_proj".into()))?;
        sess.linear(tmp_buf, 0, pre_desc, h_buf, seq_len)?;

        let sliding_freq = self
            .sliding_inv_freq
            .vk_buf()
            .ok_or_else(|| Error::Backend("missing Vulkan mtp sliding_inv_freq".into()))?;
        let full_freq = self
            .full_inv_freq
            .vk_buf()
            .ok_or_else(|| Error::Backend("missing Vulkan mtp full_inv_freq".into()))?;

        for layer in &self.layers {
            sess.rmsnorm(h_buf, layer.attn_norm.vk_buf(), normed_buf, seq_len, d, eps)?;

            let q_desc = layer
                .q_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mtp q_proj".into()))?;
            sess.linear(normed_buf, 0, q_desc, q_buf, seq_len)?;
            let inv_freq = if layer.is_sliding {
                sliding_freq
            } else {
                full_freq
            };
            sess.rmsnorm_rope_kv(
                q_buf,
                layer.q_norm.vk_buf(),
                Some(inv_freq),
                q_buf.raw,
                seq_len,
                pos_start,
                layer.num_heads,
                layer.head_dim,
                eps,
                0,
                false,
                0,
            )?;

            let kv = target_cache.layers[layer.kv_source_layer]
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP KV source layer missing".into()))?;
            let src_kv = kv
                .vk_kv
                .as_ref()
                .ok_or_else(|| Error::Backend("MTP target Vulkan KV cache missing".into()))?;
            let kv_is_q8 = matches!(
                target_cache.kv_type.effective_for_head_dim(layer.head_dim),
                KvCacheType::Q8_0
            );
            sess.gqa_attention(
                q_buf,
                src_kv,
                None,
                attn_out_buf,
                attn_split_buf,
                seq_len,
                pos_start,
                kv.seq_len,
                layer.num_heads,
                kv.num_kv_heads,
                layer.head_dim,
                if layer.is_sliding {
                    Some(self.sliding_window)
                } else {
                    None
                },
                kv_is_q8,
                kv.ring_cap,
            )?;

            let o_desc = layer
                .o_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mtp o_proj".into()))?;
            sess.linear(attn_out_buf, 0, o_desc, tmp_buf, seq_len)?;
            sess.rmsnorm_residual_add(
                tmp_buf,
                layer.post_attention_norm.vk_buf(),
                h_buf,
                seq_len,
                d,
                eps,
                1.0,
            )?;

            // GeGLU MLP
            sess.rmsnorm(h_buf, layer.ffn_norm.vk_buf(), normed_buf, seq_len, d, eps)?;
            let gd = layer
                .gate_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mtp gate_proj".into()))?;
            let ud = layer
                .up_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mtp up_proj".into()))?;
            let dd = layer
                .down_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mtp down_proj".into()))?;
            sess.linear(normed_buf, 0, gd, mlp_act_buf, seq_len)?;
            sess.linear(normed_buf, 0, ud, mlp_up_buf, seq_len)?;
            sess.geglu(
                mlp_act_buf,
                mlp_up_buf,
                mlp_act_buf,
                seq_len * gd.out_features,
                false,
            )?;
            sess.linear(mlp_act_buf, 0, dd, ff_out_buf, seq_len)?;
            sess.rmsnorm_residual_add(
                ff_out_buf,
                layer.post_ffw_norm.vk_buf(),
                h_buf,
                seq_len,
                d,
                eps,
                1.0,
            )?;

            if layer.layer_scalar != 1.0 {
                sess.scale_inplace(h_buf, layer.layer_scalar, seq_len * d)?;
            }
        }

        sess.rmsnorm(
            h_buf,
            self.output_norm.vk_buf(),
            normed_buf,
            seq_len,
            d,
            eps,
        )?;
        let lm_desc = self
            .lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan mtp lm_head".into()))?;
        let post_desc = self
            .post_proj
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan mtp post_proj".into()))?;
        sess.linear(normed_buf, 0, lm_desc, logits_buf, seq_len)?;
        sess.linear(normed_buf, 0, post_desc, hnext_buf, seq_len)?;

        Ok((sess, logits_buf, hnext_buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::text::LayerKvCache;

    #[test]
    fn mtp_drafter_forward_and_greedy_match_on_synthetic_weights() {
        let backend = Backend::Cpu { num_threads: 1 };
        let d = 4usize;
        let vocab = 8usize;
        let head_dim = 4usize;
        let w = |r: usize, c: usize, seed: usize| -> WeightMatrix {
            let data: Vec<f32> = (0..r * c)
                .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.05)
                .collect();
            WeightMatrix::new(r, c, data, &backend).unwrap()
        };
        let norm = || GpuNorm::new(vec![1.0f32; d], &backend).unwrap();
        let rope = RopeParams {
            rope_theta: 10_000.0,
            rope_type: "default".into(),
            partial_rotary_factor: 1.0,
            factor: 1.0,
        };
        let inv = compute_inv_freq(head_dim, &rope);

        let drafter = Gemma4MtpDrafter {
            num_layers: 1,
            hidden_size: d,
            target_hidden_size: d,
            head_dim,
            global_head_dim: head_dim,
            sliding_window: 16,
            rms_norm_eps: 1e-6,
            pre_proj: w(d, 2 * d, 1),
            post_proj: w(d, d, 2),
            layers: vec![MtpLayer {
                is_sliding: true,
                head_dim,
                num_heads: 1,
                kv_source_layer: 0,
                attn_norm: norm(),
                q_proj: w(head_dim, d, 3),
                q_norm: GpuNorm::new(vec![1.0f32; head_dim], &backend).unwrap(),
                o_proj: w(d, head_dim, 4),
                post_attention_norm: norm(),
                ffn_norm: norm(),
                gate_proj: w(8, d, 5),
                up_proj: w(8, d, 6),
                down_proj: w(d, 8, 7),
                post_ffw_norm: norm(),
                layer_scalar: 1.0,
            }],
            output_norm: norm(),
            lm_head: w(vocab, d, 8),
            sliding_inv_freq: GpuNorm::new(inv.clone(), &backend).unwrap(),
            full_inv_freq: GpuNorm::new(inv, &backend).unwrap(),
        };

        let mut kv0 = LayerKvCache::new(1, head_dim, 0, 0);
        kv0.append(&[0.1, -0.2, 0.3, 0.4], &[0.5, 0.2, -0.1, 0.3], 1);
        let cache = KvCache {
            kv_type: crate::model::text::KvCacheType::F32,
            layers: vec![Some(kv0)],
            seq_len: 1,
            cuda_graph: None,
        };

        let emb = vec![0.2f32, -0.1, 0.4, 0.3];
        let h = vec![-0.3f32, 0.5, 0.1, -0.2];
        let (logits, h_next) = drafter.forward(&emb, &h, 1, 1, &cache, &backend);
        assert_eq!(logits.len(), vocab);
        assert_eq!(h_next.len(), d);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(h_next.iter().all(|v| v.is_finite()));

        let expected_argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let (greedy_tok, h_next_greedy) = drafter.forward_greedy(&emb, &h, 1, &cache, &backend);
        assert_eq!(greedy_tok, expected_argmax);
        for (a, b) in h_next.iter().zip(h_next_greedy.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn mtp_drafter_vulkan_matches_cpu_on_synthetic_weights() {
        let Ok(vk) = VulkanBackend::new() else {
            return; // No Vulkan GPU available
        };
        let cpu_backend = Backend::Cpu { num_threads: 1 };
        let vk_backend = Backend::Vulkan(std::sync::Arc::new(vk));

        let d = 16usize;
        let vocab = 32usize;
        let head_dim = 16usize;
        let build_drafter = |backend: &Backend| -> Gemma4MtpDrafter {
            let w = |r: usize, c: usize, seed: usize| -> WeightMatrix {
                let data: Vec<f32> = (0..r * c)
                    .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.05)
                    .collect();
                WeightMatrix::new(r, c, data, backend).unwrap()
            };
            let norm = || GpuNorm::new(vec![1.0f32; d], backend).unwrap();
            let rope = RopeParams {
                rope_theta: 10_000.0,
                rope_type: "default".into(),
                partial_rotary_factor: 1.0,
                factor: 1.0,
            };
            let inv = compute_inv_freq(head_dim, &rope);
            Gemma4MtpDrafter {
                num_layers: 1,
                hidden_size: d,
                target_hidden_size: d,
                head_dim,
                global_head_dim: head_dim,
                sliding_window: 16,
                rms_norm_eps: 1e-6,
                pre_proj: w(d, 2 * d, 1),
                post_proj: w(d, d, 2),
                layers: vec![MtpLayer {
                    is_sliding: true,
                    head_dim,
                    num_heads: 1,
                    kv_source_layer: 0,
                    attn_norm: norm(),
                    q_proj: w(head_dim, d, 3),
                    q_norm: GpuNorm::new(vec![1.0f32; head_dim], backend).unwrap(),
                    o_proj: w(d, head_dim, 4),
                    post_attention_norm: norm(),
                    ffn_norm: norm(),
                    gate_proj: w(32, d, 5),
                    up_proj: w(32, d, 6),
                    down_proj: w(d, 32, 7),
                    post_ffw_norm: norm(),
                    layer_scalar: 1.0,
                }],
                output_norm: norm(),
                lm_head: w(vocab, d, 8),
                sliding_inv_freq: GpuNorm::new(inv.clone(), backend).unwrap(),
                full_inv_freq: GpuNorm::new(inv, backend).unwrap(),
            }
        };

        let cpu_drafter = build_drafter(&cpu_backend);
        let vk_drafter = build_drafter(&vk_backend);

        let k_vals: Vec<f32> = (0..head_dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.3)
            .collect();
        let v_vals: Vec<f32> = (0..head_dim)
            .map(|i| ((i as f32) * 0.19).cos() * 0.4)
            .collect();
        let k_f16_ref: Vec<f32> = k_vals
            .iter()
            .map(|&x| {
                crate::formats::safetensors::f16_to_f32(crate::formats::safetensors::f32_to_f16(x))
            })
            .collect();
        let v_f16_ref: Vec<f32> = v_vals
            .iter()
            .map(|&x| {
                crate::formats::safetensors::f16_to_f32(crate::formats::safetensors::f32_to_f16(x))
            })
            .collect();

        let mut cpu_kv = LayerKvCache::new(1, head_dim, 0, 0);
        cpu_kv.append(&k_f16_ref, &v_f16_ref, 1);
        let cpu_cache = KvCache {
            kv_type: KvCacheType::F32,
            layers: vec![Some(cpu_kv)],
            seq_len: 1,
            cuda_graph: None,
        };

        // GPU-only Vulkan KV cache (empty CPU vectors, seq_len == 1)
        let mut vk_kv = LayerKvCache::new_with_type(1, head_dim, 0, 0, KvCacheType::F16);
        if let Backend::Vulkan(vk_ref) = &vk_backend {
            vk_ref
                .ensure_kv_buf(&mut vk_kv.vk_kv, 0, head_dim, head_dim)
                .unwrap();
            vk_ref.append_kv_f16(
                vk_kv.vk_kv.as_ref().unwrap(),
                &k_vals,
                &v_vals,
                0,
                1,
                1,
                head_dim,
                0,
            );
        }
        vk_kv.seq_len = 1;
        assert!(!vk_kv.has_cpu_data());
        let vk_cache = KvCache {
            kv_type: KvCacheType::F16,
            layers: vec![Some(vk_kv)],
            seq_len: 1,
            cuda_graph: None,
        };

        let emb: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.21).sin() * 0.3).collect();
        let h: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect();

        let (cpu_logits, cpu_h) = cpu_drafter.forward(&emb, &h, 1, 1, &cpu_cache, &cpu_backend);
        let (vk_logits, vk_h) = vk_drafter.forward(&emb, &h, 1, 1, &vk_cache, &vk_backend);

        assert_eq!(vk_logits.len(), cpu_logits.len());
        assert_eq!(vk_h.len(), cpu_h.len());
        for (a, b) in cpu_logits.iter().zip(vk_logits.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "Vulkan MTP logits mismatch: cpu={a} vk={b}"
            );
        }
        for (a, b) in cpu_h.iter().zip(vk_h.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "Vulkan MTP h_next mismatch: cpu={a} vk={b}"
            );
        }

        let (cpu_tok, cpu_gh) = cpu_drafter.forward_greedy(&emb, &h, 1, &cpu_cache, &cpu_backend);
        let (vk_tok, vk_gh) = vk_drafter.forward_greedy(&emb, &h, 1, &vk_cache, &vk_backend);
        assert_eq!(vk_tok, cpu_tok);
        for (a, b) in cpu_gh.iter().zip(vk_gh.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "Vulkan MTP greedy h_next mismatch: cpu={a} vk={b}"
            );
        }
    }
}
