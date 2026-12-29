//! GPU-resident CUDA forward pass and CUDA Graph capture/replay for `Gemma4TextModel`.

use crate::backend::cuda::{
    CUdeviceptr, CudaBackend, CudaSession, SCRATCH_ARGMAX_OUT, SCRATCH_ARGMAX_TMP,
    SCRATCH_ATTN_OUT, SCRATCH_ATTN_SPLIT, SCRATCH_FF_OUT, SCRATCH_H, SCRATCH_K, SCRATCH_LOGITS,
    SCRATCH_MLP_ACT, SCRATCH_MLP_UP, SCRATCH_MOE_H1, SCRATCH_MOE_META, SCRATCH_MOE_SCORES,
    SCRATCH_MOE_X2, SCRATCH_NORMED, SCRATCH_PLE_ALL, SCRATCH_PLE_TOK, SCRATCH_Q, SCRATCH_STEP_POS,
    SCRATCH_TMP, SCRATCH_V, SCRATCH_VIS_BIDS, SCRATCH_XQ8,
};
use crate::backend::WeightMatrix;
use crate::error::{Error, Result};
use crate::model::text::kv_cache::{KvCache, KvCacheType};

use super::{ForwardMode, Gemma4TextModel};

struct CudaCorePtrs {
    h_ptr: CUdeviceptr,
    normed_ptr: CUdeviceptr,
    tmp_ptr: CUdeviceptr,
    q_ptr: CUdeviceptr,
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    attn_out_ptr: CUdeviceptr,
    mlp_act_ptr: CUdeviceptr,
    mlp_up_ptr: CUdeviceptr,
    ff_out_ptr: CUdeviceptr,
    moe_h1_ptr: CUdeviceptr,
    moe_x2_ptr: CUdeviceptr,
    moe_scores_ptr: CUdeviceptr,
    moe_ids_ptr: CUdeviceptr,
    moe_wts_ptr: CUdeviceptr,
    ple_all_ptr: Option<CUdeviceptr>,
    ple_tok_ptr: Option<CUdeviceptr>,
    vis_bids_ptr: Option<CUdeviceptr>,
}

impl Gemma4TextModel {
    fn prepare_cuda_core_ptrs(
        &self,
        sess: &mut CudaSession<'_>,
        seq_len: usize,
        past_len: usize,
        has_token_ple: bool,
        vis_bids_len: Option<usize>,
        cache: &mut KvCache,
    ) -> Result<(CudaCorePtrs, bool)> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q_dim = self
            .layers
            .iter()
            .map(|l| l.self_attn.q_proj.out_features)
            .max()
            .unwrap_or(cfg.num_attention_heads * max_hd);
        let max_kv_dim = self
            .layers
            .iter()
            .filter_map(|l| l.self_attn.k_proj.as_ref().map(|k| k.out_features))
            .max()
            .unwrap_or(
                cfg.num_key_value_heads.max(
                    cfg.num_global_key_value_heads
                        .unwrap_or(cfg.num_key_value_heads),
                ) * max_hd,
            );
        // E2B uses double-wide MLPs (2 * intermediate_size) on KV-shared layers,
        // so always size MLP scratch buffers from the actual maximum layer width.
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.mlp.gate_proj.out_features.max(l.mlp.up_proj.out_features))
            .max()
            .unwrap_or(cfg.intermediate_size);
        let moe_act_len = if cfg.enable_moe_block {
            cfg.top_k_experts * cfg.moe_intermediate_size
        } else {
            0
        };
        let max_act = max_inter.max(moe_act_len).max(ple_dim);

        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * hidden * 4)?;
        let normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * hidden * 4)?;
        let tmp_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * hidden.max(max_inter) * 4)?;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * max_q_dim * 4)?;
        let k_ptr = sess.ensure_slot(SCRATCH_K, seq_len * max_kv_dim * 4)?;
        let v_ptr = sess.ensure_slot(SCRATCH_V, seq_len * max_kv_dim * 4)?;
        let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * max_q_dim * 4)?;
        let mlp_act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * max_act * 4)?;
        let mlp_up_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * max_inter.max(1) * 4)?;
        let ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * hidden * 4)?;
        // Pre-allocate Q8_1 activation scratch & Split-KV FlashDecoding scratch for zero-allocation CUDA Graph capture/replay
        let max_q8_k = hidden
            .max(max_inter)
            .max(max_q_dim)
            .max(moe_act_len)
            .max(ple_dim);
        let _ = sess.ensure_slot(SCRATCH_XQ8, max_q8_k.div_ceil(32) * 40)?;
        let _ = sess.ensure_slot(
            SCRATCH_ATTN_SPLIT,
            cfg.num_attention_heads * 64 * (2 + max_hd) * 4,
        )?;

        let (moe_h1_ptr, moe_x2_ptr, moe_scores_ptr, moe_ids_ptr, moe_wts_ptr) =
            if cfg.enable_moe_block {
                let h1 = sess.ensure_slot(SCRATCH_MOE_H1, seq_len * hidden * 4)?;
                let x2 = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * hidden * 4)?;
                let sc = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * cfg.num_experts * 4)?;
                let ids_bytes = seq_len * cfg.top_k_experts * 4;
                let meta = sess.ensure_slot(SCRATCH_MOE_META, (ids_bytes * 2).max(64))?;
                (h1, x2, sc, meta, meta + ids_bytes as u64)
            } else {
                (0, 0, 0, 0, 0)
            };

        let (ple_all_ptr, ple_tok_ptr) = if self.ple_weights.is_some() {
            let ple_len = seq_len * num_layers * ple_dim;
            let all_p = sess.ensure_slot(SCRATCH_PLE_ALL, ple_len * 4)?;
            let tok_p = if has_token_ple {
                Some(sess.ensure_slot(SCRATCH_PLE_TOK, ple_len * 4)?)
            } else {
                None
            };
            (Some(all_p), tok_p)
        } else {
            (None, None)
        };

        let vis_bids_ptr = if let Some(n) = vis_bids_len {
            Some(sess.ensure_slot(SCRATCH_VIS_BIDS, n * 4)?)
        } else {
            None
        };

        // Pre-allocate all non-shared F16 KV buffers:
        // - Sliding-window layers: fixed-size circular ring buffer (`ring_cap` slots, O(1) VRAM!)
        // - Full-attention layers: linear growth in 512-token steps
        let mut any_kv_realloc = false;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.self_attn.kv_source_layer.is_none() {
                let kv = cache.layers[layer_idx].as_mut().ok_or_else(|| {
                    Error::Model(format!("layer {layer_idx} missing KV cache slot"))
                })?;
                let kv_dim = layer.self_attn.num_kv_heads * layer.self_attn.head_dim;
                let eff_kv = match cache.kv_type {
                    KvCacheType::Q8_0 => {
                        KvCacheType::Q8_0.effective_for_head_dim(layer.self_attn.head_dim)
                    }
                    _ => KvCacheType::F16,
                };
                let tok_bytes = eff_kv.token_bytes(kv_dim);
                let (old_bytes, need_bytes, min_bytes) = if kv.ring_cap > 0 {
                    if past_len == 0 && seq_len > kv.ring_cap.saturating_sub(kv.sliding_window) {
                        kv.ring_cap = kv.sliding_window + seq_len;
                    }
                    let ring_bytes = kv.ring_cap * tok_bytes;
                    (0, ring_bytes, ring_bytes)
                } else {
                    (
                        past_len * tok_bytes,
                        (past_len + seq_len) * tok_bytes,
                        512 * tok_bytes,
                    )
                };
                let (_, rk) =
                    sess.ensure_kv_buf(&mut kv.gpu_k, old_bytes, need_bytes, min_bytes)?;
                let (_, rv) =
                    sess.ensure_kv_buf(&mut kv.gpu_v, old_bytes, need_bytes, min_bytes)?;
                any_kv_realloc |= rk || rv;
            }
        }

        Ok((
            CudaCorePtrs {
                h_ptr,
                normed_ptr,
                tmp_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                attn_out_ptr,
                mlp_act_ptr,
                mlp_up_ptr,
                ff_out_ptr,
                moe_h1_ptr,
                moe_x2_ptr,
                moe_scores_ptr,
                moe_ids_ptr,
                moe_wts_ptr,
                ple_all_ptr,
                ple_tok_ptr,
                vis_bids_ptr,
            },
            any_kv_realloc,
        ))
    }

    /// Launch only GPU kernels for the full text decoder stack (zero allocations, zero HtoD/DtoH,
    /// zero host syncs) — safe for both direct execution and CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_core_launch(
        &self,
        sess: &mut CudaSession<'_>,
        ptrs: &CudaCorePtrs,
        seq_len: usize,
        past_len: usize,
        d_pos_ptr: Option<CUdeviceptr>,
        cache: &KvCache,
        mode: ForwardMode,
    ) -> Result<CUdeviceptr> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let is_silu = cfg.hidden_activation == "silu";
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let total_kv = past_len + seq_len;

        // Optional PLE projection completely on GPU
        if let (Some(ple_w), Some(all_p)) = (&self.ple_weights, ptrs.ple_all_ptr) {
            let ple_len = seq_len * num_layers * ple_dim;
            let proj_desc = ple_w
                .per_layer_model_projection
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA PLE proj weight".into()))?;
            sess.linear(ptrs.h_ptr, proj_desc, all_p, seq_len)?;
            sess.scale_inplace(all_p, (hidden as f32).powf(-0.5), ple_len)?;
            sess.rmsnorm(
                all_p,
                ple_w.per_layer_projection_norm.cuda_ptr(),
                all_p,
                seq_len * num_layers,
                ple_dim,
                eps,
            )?;
            if let Some(tok_p) = ptrs.ple_tok_ptr {
                sess.ple_combine(all_p, tok_p, all_p, ple_len, 2.0f32.powf(-0.5))?;
            }
        }

        let sliding_freq_ptr = self
            .sliding_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA sliding_inv_freq".into()))?;
        let full_freq_ptr = self
            .full_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA full_inv_freq".into()))?;

        let prof_l0 = mode == ForwardMode::DiffusionDecoder
            && std::env::var_os("GEMMA4_PROFILE")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let t_l0 = if prof_l0 && layer_idx == 0 {
                let _ = sess.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            // 1. Pre-attention RMSNorm
            sess.rmsnorm(
                ptrs.h_ptr,
                layer.input_layernorm.cuda_ptr(),
                ptrs.normed_ptr,
                seq_len,
                hidden,
                eps,
            )?;

            // 2. Self-Attention
            let attn = &layer.self_attn;
            let hd = attn.head_dim;
            let nh = attn.num_heads;
            let nkvh = attn.num_kv_heads;
            let inv_freq_ptr = if attn.is_sliding {
                sliding_freq_ptr
            } else {
                full_freq_ptr
            };

            let q_desc = attn
                .q_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA q_proj".into()))?;
            sess.linear(ptrs.normed_ptr, q_desc, ptrs.q_ptr, seq_len)?;
            // Fused Q RMSNorm + RoPE (in-place on q_ptr, F32)
            sess.rmsnorm_rope_kv(
                ptrs.q_ptr,
                attn.q_norm.cuda_ptr(),
                Some(inv_freq_ptr),
                ptrs.q_ptr,
                seq_len,
                past_len,
                d_pos_ptr,
                nh,
                hd,
                eps,
                false,
                0,
                0,
            )?;

            let kv_layer_idx = match attn.kv_source_layer {
                Some(src) => src,
                None => {
                    let kv = cache.layers[layer_idx].as_ref().ok_or_else(|| {
                        Error::Model(format!("layer {layer_idx} missing KV cache slot"))
                    })?;
                    let kv_ring_cap = kv.ring_cap;
                    let dst_k = kv
                        .gpu_k
                        .as_ref()
                        .ok_or_else(|| Error::Backend("missing CUDA KV cache K buffer".into()))?
                        .ptr();
                    let dst_v = kv
                        .gpu_v
                        .as_ref()
                        .ok_or_else(|| Error::Backend("missing CUDA KV cache V buffer".into()))?
                        .ptr();

                    let k_desc = attn
                        .k_proj
                        .as_ref()
                        .and_then(|w| w.cuda_desc())
                        .ok_or_else(|| Error::Backend("missing CUDA k_proj".into()))?;
                    sess.linear(ptrs.normed_ptr, k_desc, ptrs.k_ptr, seq_len)?;

                    let gpu_kv_mode = match cache.kv_type.effective_for_head_dim(hd) {
                        KvCacheType::Q8_0 => 2u32,
                        _ => 1u32,
                    };
                    if attn.use_k_eq_v {
                        // Fused V RMSNorm written directly to F16/Q8_0 KV cache at position (reads raw k_ptr)
                        sess.rmsnorm_rope_kv(
                            ptrs.k_ptr,
                            None,
                            None,
                            dst_v,
                            seq_len,
                            past_len,
                            d_pos_ptr,
                            nkvh,
                            hd,
                            eps,
                            true,
                            gpu_kv_mode,
                            kv_ring_cap,
                        )?;
                    } else {
                        let v_desc = attn
                            .v_proj
                            .as_ref()
                            .and_then(|w| w.cuda_desc())
                            .ok_or_else(|| Error::Backend("missing CUDA v_proj".into()))?;
                        sess.linear(ptrs.normed_ptr, v_desc, ptrs.v_ptr, seq_len)?;
                        sess.rmsnorm_rope_kv(
                            ptrs.v_ptr,
                            None,
                            None,
                            dst_v,
                            seq_len,
                            past_len,
                            d_pos_ptr,
                            nkvh,
                            hd,
                            eps,
                            true,
                            gpu_kv_mode,
                            kv_ring_cap,
                        )?;
                    }

                    // Fused K RMSNorm + RoPE written directly to F16/Q8_0 KV cache at position (zero DtoD!)
                    let kn_ptr = attn.k_norm.as_ref().and_then(|n| n.cuda_ptr());
                    sess.rmsnorm_rope_kv(
                        ptrs.k_ptr,
                        kn_ptr,
                        Some(inv_freq_ptr),
                        dst_k,
                        seq_len,
                        past_len,
                        d_pos_ptr,
                        nkvh,
                        hd,
                        eps,
                        true,
                        gpu_kv_mode,
                        kv_ring_cap,
                    )?;
                    layer_idx
                }
            };

            let kv_src = cache.layers[kv_layer_idx].as_ref().ok_or_else(|| {
                Error::Model(format!(
                    "KV source layer {kv_layer_idx} missing KV cache slot"
                ))
            })?;
            let src_k_ptr = kv_src
                .gpu_k
                .as_ref()
                .ok_or_else(|| Error::Backend("missing CUDA KV cache K buffer".into()))?
                .ptr();
            let src_v_ptr = kv_src
                .gpu_v
                .as_ref()
                .ok_or_else(|| Error::Backend("missing CUDA KV cache V buffer".into()))?
                .ptr();
            let sliding_win = if attn.is_sliding {
                // EmbeddingGemma 2 uses an inclusive symmetric radius `|q - k| <= sliding_window`,
                // whereas our attention kernel checks `|q - k| < sliding_win`.
                if cfg.is_bidirectional_encoder {
                    Some(cfg.sliding_window + 1)
                } else {
                    Some(cfg.sliding_window)
                }
            } else {
                None
            };
            let is_diffusion_canvas = mode == ForwardMode::DiffusionDecoder;
            let use_vis_bidir = if is_diffusion_canvas {
                false
            } else if cfg.is_bidirectional_encoder {
                ptrs.vis_bids_ptr.is_some()
            } else {
                attn.is_sliding
                    && cfg.use_bidirectional_attention.as_deref() == Some("vision")
                    && ptrs.vis_bids_ptr.is_some()
            };

            let attn_kv_mode = match cache.kv_type.effective_for_head_dim(hd) {
                KvCacheType::Q8_0 => 2u32,
                _ => 1u32,
            };
            sess.gqa_attention_pos(
                ptrs.q_ptr,
                src_k_ptr,
                src_v_ptr,
                if use_vis_bidir {
                    ptrs.vis_bids_ptr
                } else {
                    None
                },
                is_diffusion_canvas,
                ptrs.attn_out_ptr,
                seq_len,
                past_len,
                total_kv,
                d_pos_ptr,
                nh,
                nkvh,
                hd,
                sliding_win,
                attn_kv_mode,
                kv_src.ring_cap,
            )?;

            let o_desc = attn
                .o_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA o_proj".into()))?;
            sess.linear(ptrs.attn_out_ptr, o_desc, ptrs.tmp_ptr, seq_len)?;
            // Fused post-attention RMSNorm + residual add
            sess.rmsnorm_residual_add(
                ptrs.tmp_ptr,
                layer.post_attention_layernorm.cuda_ptr(),
                ptrs.h_ptr,
                seq_len,
                hidden,
                eps,
                1.0,
            )?;

            // 3. Dense MLP (+ Optional Parallel MoE)
            let attn_l0_ms = if let Some(t0) = t_l0 {
                let _ = sess.sync();
                t0.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };
            let t_mlp_l0 = if t_l0.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            sess.rmsnorm(
                ptrs.h_ptr,
                layer.pre_feedforward_layernorm.cuda_ptr(),
                ptrs.normed_ptr,
                seq_len,
                hidden,
                eps,
            )?;
            let gd = layer
                .mlp
                .gate_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.gate_proj".into()))?;
            let ud = layer
                .mlp
                .up_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.up_proj".into()))?;
            let dd = layer
                .mlp
                .down_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.down_proj".into()))?;
            let use_batched_kquant_mlp = seq_len >= 2 && matches!(gd.quant, Some((12..=14, _)));
            if gd.quant == ud.quant && !use_batched_kquant_mlp {
                sess.mlp_gate_up_geglu(
                    ptrs.normed_ptr,
                    gd,
                    ud,
                    ptrs.mlp_act_ptr,
                    seq_len,
                    is_silu,
                )?;
            } else {
                sess.linear(ptrs.normed_ptr, gd, ptrs.mlp_act_ptr, seq_len)?;
                sess.linear(ptrs.normed_ptr, ud, ptrs.mlp_up_ptr, seq_len)?;
                sess.geglu(
                    ptrs.mlp_act_ptr,
                    ptrs.mlp_up_ptr,
                    ptrs.mlp_act_ptr,
                    seq_len * gd.out_features,
                    is_silu,
                )?;
            }
            sess.linear(ptrs.mlp_act_ptr, dd, ptrs.ff_out_ptr, seq_len)?;
            let mlp_l0_ms = if let Some(t0) = t_mlp_l0 {
                let _ = sess.sync();
                t0.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };
            let t_moe_l0 = if t_l0.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };

            let ff_src_ptr = if let Some(moe) = &layer.moe {
                // Branch 1: post-norm dense MLP
                sess.rmsnorm(
                    ptrs.ff_out_ptr,
                    moe.post_ff_norm_1.cuda_ptr(),
                    ptrs.moe_h1_ptr,
                    seq_len,
                    hidden,
                    eps,
                )?;

                // Branch 2: MoE router + top-K experts completely on GPU
                sess.rmsnorm(ptrs.h_ptr, None, ptrs.normed_ptr, seq_len, hidden, eps)?;
                let rs_ptr = moe
                    .router_scale
                    .cuda_ptr()
                    .ok_or_else(|| Error::Backend("missing CUDA router_scale".into()))?;
                sess.moe_router_scale(
                    ptrs.normed_ptr,
                    rs_ptr,
                    ptrs.normed_ptr,
                    seq_len,
                    hidden,
                    (hidden as f32).powf(-0.5),
                )?;
                let rp_desc = moe
                    .router_proj
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA router_proj".into()))?;
                sess.linear(ptrs.normed_ptr, rp_desc, ptrs.moe_scores_ptr, seq_len)?;
                let pes_ptr = moe
                    .per_expert_scale
                    .cuda_ptr()
                    .ok_or_else(|| Error::Backend("missing CUDA per_expert_scale".into()))?;
                sess.moe_topk_softmax(
                    ptrs.moe_scores_ptr,
                    pes_ptr,
                    ptrs.moe_ids_ptr,
                    ptrs.moe_wts_ptr,
                    seq_len,
                    moe.num_experts,
                    moe.top_k,
                )?;

                sess.rmsnorm(
                    ptrs.h_ptr,
                    moe.pre_ff_norm_2.cuda_ptr(),
                    ptrs.moe_x2_ptr,
                    seq_len,
                    hidden,
                    eps,
                )?;
                let (gu_buf, gu_qt, gu_rb, gu_stride) =
                    WeightMatrix::cuda_packed_moe_slices(&moe.gate_up_exps)
                        .ok_or_else(|| Error::Backend("missing CUDA packed gate_up_exps".into()))?;
                let (dn_buf, dn_qt, dn_rb, dn_stride) =
                    WeightMatrix::cuda_packed_moe_slices(&moe.down_exps)
                        .ok_or_else(|| Error::Backend("missing CUDA packed down_exps".into()))?;
                sess.moe_experts_batched(
                    ptrs.moe_x2_ptr,
                    gu_buf,
                    gu_qt,
                    gu_rb,
                    gu_stride,
                    dn_buf,
                    dn_qt,
                    dn_rb,
                    dn_stride,
                    ptrs.moe_ids_ptr,
                    ptrs.moe_wts_ptr,
                    ptrs.mlp_act_ptr,
                    ptrs.tmp_ptr,
                    seq_len,
                    moe.num_experts,
                    moe.top_k,
                    hidden,
                    moe.moe_inter,
                    is_silu,
                )?;
                // Fused post_ff_norm_2 + add into moe_h1_ptr
                sess.rmsnorm_residual_add(
                    ptrs.tmp_ptr,
                    moe.post_ff_norm_2.cuda_ptr(),
                    ptrs.moe_h1_ptr,
                    seq_len,
                    hidden,
                    eps,
                    1.0,
                )?;
                ptrs.moe_h1_ptr
            } else {
                ptrs.ff_out_ptr
            };

            // Fused post-FFN RMSNorm + residual add (+ layer_scalar when no PLE block)
            let eff_layer_scalar = if mode == ForwardMode::DiffusionEncoder {
                layer.encoder_layer_scalar
            } else {
                layer.layer_scalar
            };
            let ff_scale = if layer.ple.is_none() {
                eff_layer_scalar
            } else {
                1.0
            };
            sess.rmsnorm_residual_add(
                ff_src_ptr,
                layer.post_feedforward_layernorm.cuda_ptr(),
                ptrs.h_ptr,
                seq_len,
                hidden,
                eps,
                ff_scale,
            )?;

            // 4. Per-layer input residual (E2B / E4B) + fused layer_scalar
            if let (Some(ple_blk), Some(all_p)) = (&layer.ple, ptrs.ple_all_ptr) {
                let pg_desc = ple_blk
                    .gate
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA ple.gate".into()))?;
                let pp_desc = ple_blk
                    .proj
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA ple.proj".into()))?;
                sess.linear(ptrs.h_ptr, pg_desc, ptrs.mlp_act_ptr, seq_len)?;
                sess.ple_gate_act_mul(
                    ptrs.mlp_act_ptr,
                    all_p,
                    ptrs.mlp_act_ptr,
                    seq_len,
                    num_layers,
                    layer_idx,
                    ple_dim,
                    is_silu,
                )?;
                sess.linear(ptrs.mlp_act_ptr, pp_desc, ptrs.tmp_ptr, seq_len)?;
                sess.rmsnorm_residual_add(
                    ptrs.tmp_ptr,
                    ple_blk.post_norm.cuda_ptr(),
                    ptrs.h_ptr,
                    seq_len,
                    hidden,
                    eps,
                    eff_layer_scalar,
                )?;
            }
            if let Some(t0) = t_moe_l0 {
                let _ = sess.sync();
                let moe_l0_ms = t0.elapsed().as_secs_f64() * 1e3;
                let q_qt = layer
                    .self_attn
                    .q_proj
                    .cuda_desc()
                    .and_then(|d| d.quant.map(|q| q.0))
                    .unwrap_or(0);
                let o_qt = layer
                    .self_attn
                    .o_proj
                    .cuda_desc()
                    .and_then(|d| d.quant.map(|q| q.0))
                    .unwrap_or(0);
                let g_qt = layer
                    .mlp
                    .gate_proj
                    .cuda_desc()
                    .and_then(|d| d.quant.map(|q| q.0))
                    .unwrap_or(0);
                let r_qt = layer
                    .moe
                    .as_ref()
                    .and_then(|m| m.router_proj.cuda_desc().and_then(|d| d.quant.map(|q| q.0)))
                    .unwrap_or(0);
                eprintln!(
                    "[diffusion-prof-L0] attn={attn_l0_ms:.1}ms mlp={mlp_l0_ms:.1}ms moe={moe_l0_ms:.1}ms (q={q_qt} o={o_qt} gate={g_qt} router={r_qt})"
                );
            }
        }

        sess.rmsnorm(
            ptrs.h_ptr,
            self.norm.cuda_ptr(),
            ptrs.h_ptr,
            seq_len,
            hidden,
            eps,
        )?;
        Ok(ptrs.h_ptr)
    }

    /// Execute the entire text decoder stack (PLE, all layers, GPU KV cache, MoE, final RMSNorm)
    /// completely inside a single CUDA session with zero host syncs or PCIe bounces.
    /// Returns the device pointer (`SCRATCH_H`) holding `[seq_len, hidden]` post-final-norm states.
    pub(super) fn forward_cuda_core(
        &self,
        sess: &mut CudaSession<'_>,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<CUdeviceptr> {
        self.forward_cuda_core_with_mode(
            sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
            ForwardMode::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_cuda_core_with_mode(
        &self,
        sess: &mut CudaSession<'_>,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        mode: ForwardMode,
    ) -> Result<CUdeviceptr> {
        let past_len = cache.seq_len;
        let all_bidir_vec = if self.config.is_bidirectional_encoder && mode == ForwardMode::Standard
        {
            Some(vec![0i32; seq_len])
        } else {
            None
        };
        let eff_vis_bids = if mode == ForwardMode::DiffusionDecoder {
            None
        } else if self.config.is_bidirectional_encoder {
            all_bidir_vec.as_deref()
        } else {
            vision_block_ids
        };

        let (ptrs, any_kv_realloc) = self.prepare_cuda_core_ptrs(
            sess,
            seq_len,
            past_len,
            token_ple.is_some(),
            eff_vis_bids.map(|b| b.len()),
            cache,
        )?;
        if any_kv_realloc {
            cache.cuda_graph = None;
        }

        sess.htod_f32_pinned(ptrs.h_ptr, inputs_embeds, 0)?;
        if let (Some(t_ple), Some(tok_p)) = (token_ple, ptrs.ple_tok_ptr) {
            sess.htod_f32_pinned(tok_p, t_ple, 1)?;
        }
        if let (Some(bids), Some(vp)) = (eff_vis_bids, ptrs.vis_bids_ptr) {
            sess.htod_i32(vp, bids)?;
        }

        let out_ptr =
            self.forward_cuda_core_launch(sess, &ptrs, seq_len, past_len, None, cache, mode)?;
        if mode != ForwardMode::DiffusionDecoder {
            for kv in cache.layers.iter_mut().flatten() {
                kv.seq_len = past_len + seq_len;
            }
            cache.seq_len = past_len + seq_len;
        }
        Ok(out_ptr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_cuda_hidden_with_mode(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        cu: &CudaBackend,
        mode: ForwardMode,
    ) -> Result<Vec<f32>> {
        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core_with_mode(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
            mode,
        )?;
        sess.dtoh_f32(h_ptr, seq_len * self.config.hidden_size)
    }

    /// Prefill-only CUDA pass for intermediate chunks (populates GPU KV cache with zero DtoH copy).
    pub(crate) fn forward_cuda_prefill_only(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        cu: &CudaBackend,
    ) -> Result<()> {
        self.forward_cuda_prefill_only_with_mode(
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
            cu,
            ForwardMode::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_prefill_only_with_mode(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        cu: &CudaBackend,
        mode: ForwardMode,
    ) -> Result<()> {
        let mut sess = cu.begin_session()?;
        let _ = self.forward_cuda_core_with_mode(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
            mode,
        )?;
        Ok(())
    }

    /// DiffusionGemma GPU-resident decoder pass + `lm_head` + `softcap` for all `seq_len` canvas tokens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_diffusion_logits(
        &self,
        inputs_embeds: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        cu: &CudaBackend,
    ) -> Result<Vec<f32>> {
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;
        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core_with_mode(
            &mut sess,
            inputs_embeds,
            None,
            None,
            seq_len,
            cache,
            ForwardMode::DiffusionDecoder,
        )?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, seq_len)?;
        if let Some(cap) = softcap {
            sess.softcap_inplace(logits_ptr, seq_len * vocab, cap)?;
        }
        sess.dtoh_f32(logits_ptr, seq_len * vocab)
    }

    /// DiffusionGemma GPU-resident decoder pass + `lm_head` + `softcap` + on-GPU softmax/entropy/sampling.
    /// Avoids copying `[seq_len, vocab]` (268 MB) logits over PCIe on every denoising step.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn forward_cuda_diffusion_step(
        &self,
        inputs_embeds: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        u_rand: &[f32],
        inv_temp: f32,
        cu: &CudaBackend,
        profile: bool,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<Vec<(u32, f32)>>)> {
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;
        let mut sess = cu.begin_session()?;
        let t0 = std::time::Instant::now();
        let h_ptr = self.forward_cuda_core_with_mode(
            &mut sess,
            inputs_embeds,
            None,
            None,
            seq_len,
            cache,
            ForwardMode::DiffusionDecoder,
        )?;
        let layers_ms = if profile {
            sess.sync()?;
            t0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t1 = std::time::Instant::now();
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, seq_len)?;
        if let Some(cap) = softcap {
            sess.softcap_inplace(logits_ptr, seq_len * vocab, cap)?;
        }
        let lm_ms = if profile {
            sess.sync()?;
            t1.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t2 = std::time::Instant::now();
        let res = sess.diffusion_step_sample(logits_ptr, u_rand, seq_len, vocab, inv_temp)?;
        if profile {
            let samp_ms = t2.elapsed().as_secs_f64() * 1e3;
            let (gu_qt, dn_qt) = self
                .layers
                .first()
                .and_then(|l| l.moe.as_ref())
                .map(|m| {
                    (
                        m.gate_up_exps
                            .first()
                            .and_then(|w| w.cuda_desc().and_then(|d| d.quant.map(|q| q.0)))
                            .unwrap_or(0),
                        m.down_exps
                            .first()
                            .and_then(|w| w.cuda_desc().and_then(|d| d.quant.map(|q| q.0)))
                            .unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let lm_qt = lm_desc.quant.map(|q| q.0).unwrap_or(0);
            let mlp_dn_qt = self
                .layers
                .first()
                .and_then(|l| {
                    l.mlp
                        .down_proj
                        .cuda_desc()
                        .and_then(|d| d.quant.map(|q| q.0))
                })
                .unwrap_or(0);
            eprintln!(
                "[diffusion-prof] layers={layers_ms:.1}ms lm_head={lm_ms:.1}ms sample={samp_ms:.1}ms (qtypes: lm={lm_qt} gu_exp={gu_qt} dn_exp={dn_qt} mlp_dn={mlp_dn_qt})"
            );
        }
        Ok(res)
    }

    /// Full GPU-resident forward pass + `lm_head` + `softcap`, copying only the final
    /// `(logits, hidden)` back to host in a single sync.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_with_lm_head(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        all_logits: bool,
        cu: &CudaBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let out_rows = if all_logits { seq_len } else { 1 };
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let h_slice_ptr = if all_logits {
            h_ptr
        } else {
            h_ptr + ((seq_len - 1) * hidden * 4) as u64
        };
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, out_rows * vocab * 4)?;
        sess.linear(h_slice_ptr, lm_desc, logits_ptr, out_rows)?;
        if let Some(cap) = softcap {
            sess.softcap_inplace(logits_ptr, out_rows * vocab, cap)?;
        }
        let logits = sess.dtoh_f32(logits_ptr, out_rows * vocab)?;
        let h_ret = sess.dtoh_f32(h_slice_ptr, out_rows * hidden)?;
        Ok((logits, h_ret))
    }

    /// Batched greedy verification pass for MTP speculative decoding: runs the decoder, `lm_head`,
    /// and on-GPU `argmax` for all `seq_len` positions, copying back only `seq_len` token IDs
    /// (`seq_len * 4` bytes instead of `seq_len * vocab * 4` bytes) and `[seq_len, hidden]` states.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_greedy_batch_with_hidden(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        cu: &CudaBackend,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, seq_len)?;

        // `tanh(x / cap) * cap` is strictly monotonic for cap > 0, so argmax is identical without softcap.
        // Launch all `seq_len` argmax kernels asynchronously on the stream, then read back in one batch.
        let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let argmax_tmp_ptr = sess.ensure_slot(SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
        let argmax_out_ptr = sess.ensure_slot(SCRATCH_ARGMAX_OUT, (seq_len * 4).max(16))?;
        for t in 0..seq_len {
            let row_ptr = logits_ptr + (t * vocab * 4) as u64;
            let out_ptr = argmax_out_ptr + (t * 4) as u64;
            sess.argmax_launch_only(row_ptr, vocab, argmax_tmp_ptr, out_ptr)?;
        }
        let tokens = sess.dtoh_u32_vec(argmax_out_ptr, seq_len)?;
        let h_ret = sess.dtoh_f32(h_ptr, seq_len * hidden)?;
        Ok((tokens, h_ret))
    }

    /// Full GPU-resident greedy forward pass: executes all layers, GPU KV cache, `lm_head`,
    /// `softcap`, and two-stage on-GPU `argmax` — copying only **4 bytes** (`u32`) back to host!
    /// For steady-state `seq_len == 1` decoding, captures the entire decode step into a reusable
    /// CUDA Graph (`cuGraphLaunch`) to eliminate CPU kernel-launch latency.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_greedy(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        cu: &CudaBackend,
    ) -> Result<u32> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;

        // Steady-state single-token decode: capture & replay the entire step as a CUDA Graph!
        if seq_len == 1
            && vision_block_ids.is_none()
            && !self.config.is_bidirectional_encoder
            && cu.supports_graphs()
        {
            let past_len = cache.seq_len;
            let (ptrs, any_kv_realloc) = self.prepare_cuda_core_ptrs(
                &mut sess,
                1,
                past_len,
                token_ple.is_some(),
                None,
                cache,
            )?;
            let step_pos_ptr = sess.ensure_slot(SCRATCH_STEP_POS, 16)?;
            let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
            let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
            let argmax_tmp_ptr = sess.ensure_slot(SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
            let argmax_out_ptr = sess.ensure_slot(SCRATCH_ARGMAX_OUT, 16)?;
            // Ensure SCRATCH_XQ8 also covers lm_head's input dimension before stream capture.
            let _ = sess.ensure_slot(SCRATCH_XQ8, lm_desc.in_features.div_ceil(32) * 40)?;

            let scratch_gen = sess.scratch_generation();
            if any_kv_realloc
                || cache
                    .cuda_graph
                    .as_ref()
                    .is_some_and(|(_, gen)| *gen != scratch_gen)
            {
                cache.cuda_graph = None;
            }

            // Upload only this token's embedding, optional PLE, and 4-byte position scalar via pinned DMA
            sess.htod_f32_pinned(ptrs.h_ptr, inputs_embeds, 0)?;
            if let (Some(t_ple), Some(tok_p)) = (token_ple, ptrs.ple_tok_ptr) {
                sess.htod_f32_pinned(tok_p, t_ple, 1)?;
            }
            sess.htod_u32_scalar(step_pos_ptr, past_len as u32)?;

            if cache.cuda_graph.is_none() {
                sess.begin_capture()?;
                let cap_res: Result<()> = (|| {
                    let h_ptr = self.forward_cuda_core_launch(
                        &mut sess,
                        &ptrs,
                        1,
                        past_len,
                        Some(step_pos_ptr),
                        cache,
                        ForwardMode::Standard,
                    )?;
                    sess.linear(h_ptr, lm_desc, logits_ptr, 1)?;
                    // `tanh(x / cap) * cap` is strictly monotonic for cap > 0, so argmax is identical without softcap.
                    let _ = softcap;
                    sess.argmax_launch_only(logits_ptr, vocab, argmax_tmp_ptr, argmax_out_ptr)
                })();
                match cap_res {
                    Ok(()) => {
                        let graph = sess.end_capture_and_instantiate()?;
                        cache.cuda_graph = Some((graph, sess.scratch_generation()));
                    }
                    Err(e) => {
                        let _ = sess.end_capture_and_instantiate();
                        return Err(e);
                    }
                }
            }

            let (graph, _) = cache
                .cuda_graph
                .as_ref()
                .ok_or_else(|| Error::Backend("CUDA graph missing after capture".into()))?;
            sess.launch_graph(graph)?;
            for kv in cache.layers.iter_mut().flatten() {
                kv.seq_len = past_len + 1;
            }
            cache.seq_len = past_len + 1;
            return sess.dtoh_u32_scalar(argmax_out_ptr);
        }

        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let last_h_ptr = h_ptr + ((seq_len - 1) * hidden * 4) as u64;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(last_h_ptr, lm_desc, logits_ptr, 1)?;
        let _ = softcap;
        sess.argmax_u32(logits_ptr, vocab)
    }
}
