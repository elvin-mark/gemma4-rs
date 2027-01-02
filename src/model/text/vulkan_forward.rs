//! Full GPU-resident single-command-buffer Vulkan forward pass for `Gemma4TextModel`.
//!
//! Mirrors `cuda_forward.rs` and `metal_forward.rs` on Vulkan 1.1+ GPUs (AMD, Intel,
//! NVIDIA, MoltenVK): encodes all decoder layers, RMSNorm, RoPE + direct F16/Q8_0
//! interleaved KV writes, FlashDecoding Split-KV GQA attention, dense MLP, sparse MoE,
//! PLE, `lm_head`, and two-stage `argmax` into **one** `VkCommandBuffer` with a single
//! `vkQueueSubmit` + `vkWaitForFences` at the end.

use crate::backend::vulkan::session::VulkanBufRef;
use crate::backend::vulkan::{
    VulkanBackend, VulkanSession, VK_SCRATCH_ARGMAX_OUT, VK_SCRATCH_ARGMAX_TMP,
    VK_SCRATCH_ATTN_OUT, VK_SCRATCH_ATTN_SPLIT, VK_SCRATCH_FF_OUT, VK_SCRATCH_H, VK_SCRATCH_K,
    VK_SCRATCH_LOGITS, VK_SCRATCH_MLP_ACT, VK_SCRATCH_MLP_UP, VK_SCRATCH_MOE_H1,
    VK_SCRATCH_MOE_META, VK_SCRATCH_MOE_SCORES, VK_SCRATCH_MOE_X2, VK_SCRATCH_NORMED,
    VK_SCRATCH_PLE_ALL, VK_SCRATCH_PLE_TOK, VK_SCRATCH_Q, VK_SCRATCH_TMP, VK_SCRATCH_V,
    VK_SCRATCH_VIS_BIDS,
};
use crate::backend::WeightMatrix;
use crate::error::{Error, Result};
use crate::model::text::kv_cache::{KvCache, KvCacheType};

use super::Gemma4TextModel;

struct VulkanCoreBufs {
    h: VulkanBufRef,
    normed: VulkanBufRef,
    tmp: VulkanBufRef,
    q: VulkanBufRef,
    k: VulkanBufRef,
    v: VulkanBufRef,
    attn_out: VulkanBufRef,
    attn_split: VulkanBufRef,
    mlp_act: VulkanBufRef,
    mlp_up: VulkanBufRef,
    ff_out: VulkanBufRef,
    moe_h1: Option<VulkanBufRef>,
    moe_x2: Option<VulkanBufRef>,
    moe_scores: Option<VulkanBufRef>,
    moe_meta: Option<VulkanBufRef>,
    moe_wts_offset: usize,
    ple_all: Option<VulkanBufRef>,
    ple_tok: Option<VulkanBufRef>,
    vis_bids: Option<VulkanBufRef>,
}

impl Gemma4TextModel {
    fn prepare_vulkan_core_bufs(
        &self,
        sess: &mut VulkanSession<'_>,
        seq_len: usize,
        past_len: usize,
        has_token_ple: bool,
        vis_bids_len: Option<usize>,
        cache: &mut KvCache,
    ) -> Result<VulkanCoreBufs> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        if max_hd > 512 {
            return Err(Error::Backend(format!(
                "Vulkan GPU-resident decoder requires head_dim <= 512, got {max_hd}"
            )));
        }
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

        let h = sess.ensure_slot(VK_SCRATCH_H, seq_len * hidden * 4)?;
        let normed = sess.ensure_slot(VK_SCRATCH_NORMED, seq_len * hidden * 4)?;
        let tmp = sess.ensure_slot(VK_SCRATCH_TMP, seq_len * hidden.max(max_inter) * 4)?;
        let q = sess.ensure_slot(VK_SCRATCH_Q, seq_len * max_q_dim * 4)?;
        let k = sess.ensure_slot(VK_SCRATCH_K, seq_len * max_kv_dim * 4)?;
        let v = sess.ensure_slot(VK_SCRATCH_V, seq_len * max_kv_dim * 4)?;
        let attn_out = sess.ensure_slot(VK_SCRATCH_ATTN_OUT, seq_len * max_q_dim * 4)?;
        let attn_split = sess.ensure_slot(
            VK_SCRATCH_ATTN_SPLIT,
            cfg.num_attention_heads * 32 * (2 + max_hd) * 4,
        )?;
        let mlp_act = sess.ensure_slot(VK_SCRATCH_MLP_ACT, seq_len * max_act * 4)?;
        let mlp_up = sess.ensure_slot(VK_SCRATCH_MLP_UP, seq_len * max_inter.max(1) * 4)?;
        let ff_out = sess.ensure_slot(VK_SCRATCH_FF_OUT, seq_len * hidden * 4)?;

        let (moe_h1, moe_x2, moe_scores, moe_meta, moe_wts_offset) = if cfg.enable_moe_block {
            if cfg.num_experts > 256 {
                return Err(Error::Backend(format!(
                    "Vulkan MoE top-k requires num_experts <= 256, got {}",
                    cfg.num_experts
                )));
            }
            let h1 = sess.ensure_slot(VK_SCRATCH_MOE_H1, seq_len * hidden * 4)?;
            let x2 = sess.ensure_slot(VK_SCRATCH_MOE_X2, seq_len * hidden * 4)?;
            let sc = sess.ensure_slot(VK_SCRATCH_MOE_SCORES, seq_len * cfg.num_experts * 4)?;
            let ids_bytes = (seq_len * cfg.top_k_experts * 4).div_ceil(16) * 16;
            let meta = sess.ensure_slot(VK_SCRATCH_MOE_META, (ids_bytes * 2).max(64))?;
            (Some(h1), Some(x2), Some(sc), Some(meta), ids_bytes)
        } else {
            (None, None, None, None, 0)
        };

        let (ple_all, ple_tok) = if self.ple_weights.is_some() {
            let ple_len = seq_len * num_layers * ple_dim;
            let all_b = sess.ensure_slot(VK_SCRATCH_PLE_ALL, ple_len * 4)?;
            let tok_b = if has_token_ple {
                Some(sess.ensure_slot(VK_SCRATCH_PLE_TOK, ple_len * 4)?)
            } else {
                None
            };
            (Some(all_b), tok_b)
        } else {
            (None, None)
        };

        let vis_bids = if let Some(n) = vis_bids_len {
            Some(sess.ensure_slot(VK_SCRATCH_VIS_BIDS, (n * 4).max(16))?)
        } else {
            None
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.self_attn.kv_source_layer.is_none() {
                let kv = cache.layers[layer_idx].as_mut().ok_or_else(|| {
                    Error::Model(format!("layer {layer_idx} missing KV cache slot"))
                })?;
                let hd = layer.self_attn.head_dim;
                let nkvh = layer.self_attn.num_kv_heads;
                let kv_is_q8 =
                    matches!(cache.kv_type.effective_for_head_dim(hd), KvCacheType::Q8_0);
                let tok_u32s = if kv_is_q8 {
                    nkvh * (hd / 32) * 18
                } else {
                    nkvh * hd
                };
                let (old_u32s, need_u32s, min_u32s) = if kv.ring_cap > 0 {
                    if past_len == 0 && seq_len > kv.ring_cap.saturating_sub(kv.sliding_window) {
                        kv.ring_cap = kv.sliding_window + seq_len;
                    }
                    let ring_u32s = kv.ring_cap * tok_u32s;
                    (0, ring_u32s, ring_u32s)
                } else {
                    (
                        past_len * tok_u32s,
                        (past_len + seq_len) * tok_u32s,
                        512 * tok_u32s,
                    )
                };
                sess.ensure_kv_buf(&mut kv.vk_kv, old_u32s, need_u32s, min_u32s)?;
            }
        }

        Ok(VulkanCoreBufs {
            h,
            normed,
            tmp,
            q,
            k,
            v,
            attn_out,
            attn_split,
            mlp_act,
            mlp_up,
            ff_out,
            moe_h1,
            moe_x2,
            moe_scores,
            moe_meta,
            moe_wts_offset,
            ple_all,
            ple_tok,
            vis_bids,
        })
    }

    fn forward_vulkan_core_encode(
        &self,
        sess: &mut VulkanSession<'_>,
        bufs: &VulkanCoreBufs,
        seq_len: usize,
        past_len: usize,
        cache: &KvCache,
    ) -> Result<VulkanBufRef> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let is_silu = cfg.hidden_activation == "silu";
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let total_kv = past_len + seq_len;

        if let (Some(ple_w), Some(all_b)) = (&self.ple_weights, bufs.ple_all) {
            let ple_len = seq_len * num_layers * ple_dim;
            let proj_desc = ple_w
                .per_layer_model_projection
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan PLE proj weight".into()))?;
            sess.linear(bufs.h, 0, proj_desc, all_b, seq_len)?;
            sess.scale_inplace(all_b, (hidden as f32).powf(-0.5), ple_len)?;
            sess.rmsnorm(
                all_b,
                ple_w.per_layer_projection_norm.vk_buf(),
                all_b,
                seq_len * num_layers,
                ple_dim,
                eps,
            )?;
            if let Some(tok_b) = bufs.ple_tok {
                sess.ple_combine(all_b, tok_b, all_b, ple_len, 2.0f32.powf(-0.5))?;
            }
        }

        let sliding_freq = self
            .sliding_inv_freq
            .vk_buf()
            .ok_or_else(|| Error::Backend("missing Vulkan sliding_inv_freq".into()))?;
        let full_freq = self
            .full_inv_freq
            .vk_buf()
            .ok_or_else(|| Error::Backend("missing Vulkan full_inv_freq".into()))?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            sess.rmsnorm(
                bufs.h,
                layer.input_layernorm.vk_buf(),
                bufs.normed,
                seq_len,
                hidden,
                eps,
            )?;

            // 2. Self-Attention
            let attn = &layer.self_attn;
            let hd = attn.head_dim;
            let nh = attn.num_heads;
            let nkvh = attn.num_kv_heads;
            let inv_freq = if attn.is_sliding {
                sliding_freq
            } else {
                full_freq
            };

            let q_desc = attn
                .q_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan q_proj".into()))?;
            sess.linear(bufs.normed, 0, q_desc, bufs.q, seq_len)?;
            sess.rmsnorm_rope_kv(
                bufs.q,
                attn.q_norm.vk_buf(),
                Some(inv_freq),
                bufs.q.raw,
                seq_len,
                past_len,
                nh,
                hd,
                eps,
                0,
                false,
                0,
            )?;

            let kv_layer_idx = match attn.kv_source_layer {
                Some(src) => src,
                None => {
                    let kv = cache.layers[layer_idx].as_ref().ok_or_else(|| {
                        Error::Model(format!("layer {layer_idx} missing KV cache slot"))
                    })?;
                    let kv_ring_cap = kv.ring_cap;
                    let dst_kv = kv
                        .vk_kv
                        .as_ref()
                        .ok_or_else(|| Error::Backend("missing Vulkan KV cache buffer".into()))?
                        .raw();

                    let k_desc = attn
                        .k_proj
                        .as_ref()
                        .and_then(|w| w.vulkan_desc())
                        .ok_or_else(|| Error::Backend("missing Vulkan k_proj".into()))?;
                    sess.linear(bufs.normed, 0, k_desc, bufs.k, seq_len)?;

                    let gpu_kv_mode = match cache.kv_type.effective_for_head_dim(hd) {
                        KvCacheType::Q8_0 => 2u32,
                        _ => 1u32,
                    };
                    if attn.use_k_eq_v {
                        sess.rmsnorm_rope_kv(
                            bufs.k,
                            None,
                            None,
                            dst_kv,
                            seq_len,
                            past_len,
                            nkvh,
                            hd,
                            eps,
                            gpu_kv_mode,
                            true,
                            kv_ring_cap,
                        )?;
                    } else {
                        let v_desc = attn
                            .v_proj
                            .as_ref()
                            .and_then(|w| w.vulkan_desc())
                            .ok_or_else(|| Error::Backend("missing Vulkan v_proj".into()))?;
                        sess.linear(bufs.normed, 0, v_desc, bufs.v, seq_len)?;
                        sess.rmsnorm_rope_kv(
                            bufs.v,
                            None,
                            None,
                            dst_kv,
                            seq_len,
                            past_len,
                            nkvh,
                            hd,
                            eps,
                            gpu_kv_mode,
                            true,
                            kv_ring_cap,
                        )?;
                    }

                    let kn_buf = attn.k_norm.as_ref().and_then(|n| n.vk_buf());
                    sess.rmsnorm_rope_kv(
                        bufs.k,
                        kn_buf,
                        Some(inv_freq),
                        dst_kv,
                        seq_len,
                        past_len,
                        nkvh,
                        hd,
                        eps,
                        gpu_kv_mode,
                        false,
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
            let src_kv = kv_src
                .vk_kv
                .as_ref()
                .ok_or_else(|| Error::Backend("missing Vulkan KV cache buffer".into()))?;
            let sliding_win = if attn.is_sliding {
                if cfg.is_bidirectional_encoder {
                    Some(cfg.sliding_window + 1)
                } else {
                    Some(cfg.sliding_window)
                }
            } else {
                None
            };
            let use_vis_bidir = if cfg.is_bidirectional_encoder {
                bufs.vis_bids.is_some()
            } else {
                attn.is_sliding
                    && cfg.use_bidirectional_attention.as_deref() == Some("vision")
                    && bufs.vis_bids.is_some()
            };
            let kv_is_q8 = matches!(cache.kv_type.effective_for_head_dim(hd), KvCacheType::Q8_0);
            sess.gqa_attention(
                bufs.q,
                src_kv,
                if use_vis_bidir { bufs.vis_bids } else { None },
                bufs.attn_out,
                bufs.attn_split,
                seq_len,
                past_len,
                total_kv,
                nh,
                nkvh,
                hd,
                sliding_win,
                kv_is_q8,
                kv_src.ring_cap,
            )?;

            let o_desc = attn
                .o_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan o_proj".into()))?;
            sess.linear(bufs.attn_out, 0, o_desc, bufs.tmp, seq_len)?;
            sess.rmsnorm_residual_add(
                bufs.tmp,
                layer.post_attention_layernorm.vk_buf(),
                bufs.h,
                seq_len,
                hidden,
                eps,
                1.0,
            )?;

            // 3. Dense MLP (+ Optional Parallel MoE)
            sess.rmsnorm(
                bufs.h,
                layer.pre_feedforward_layernorm.vk_buf(),
                bufs.normed,
                seq_len,
                hidden,
                eps,
            )?;
            let gd = layer
                .mlp
                .gate_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mlp.gate_proj".into()))?;
            let ud = layer
                .mlp
                .up_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mlp.up_proj".into()))?;
            let dd = layer
                .mlp
                .down_proj
                .vulkan_desc()
                .ok_or_else(|| Error::Backend("missing Vulkan mlp.down_proj".into()))?;
            sess.linear(bufs.normed, 0, gd, bufs.mlp_act, seq_len)?;
            sess.linear(bufs.normed, 0, ud, bufs.mlp_up, seq_len)?;
            sess.geglu(
                bufs.mlp_act,
                bufs.mlp_up,
                bufs.mlp_act,
                seq_len * gd.out_features,
                is_silu,
            )?;
            sess.linear(bufs.mlp_act, 0, dd, bufs.ff_out, seq_len)?;

            let ff_src = if let Some(moe) = &layer.moe {
                let moe_h1 = bufs
                    .moe_h1
                    .ok_or_else(|| Error::Backend("missing Vulkan moe_h1 scratch".into()))?;
                let moe_x2 = bufs
                    .moe_x2
                    .ok_or_else(|| Error::Backend("missing Vulkan moe_x2 scratch".into()))?;
                let moe_scores = bufs
                    .moe_scores
                    .ok_or_else(|| Error::Backend("missing Vulkan moe_scores scratch".into()))?;
                let moe_meta = bufs
                    .moe_meta
                    .ok_or_else(|| Error::Backend("missing Vulkan moe_meta scratch".into()))?;

                sess.rmsnorm(
                    bufs.ff_out,
                    moe.post_ff_norm_1.vk_buf(),
                    moe_h1,
                    seq_len,
                    hidden,
                    eps,
                )?;

                sess.rmsnorm(bufs.h, None, bufs.normed, seq_len, hidden, eps)?;
                let rs_buf = moe
                    .router_scale
                    .vk_buf()
                    .ok_or_else(|| Error::Backend("missing Vulkan router_scale".into()))?;
                sess.moe_router_scale(
                    bufs.normed,
                    rs_buf,
                    bufs.normed,
                    seq_len,
                    hidden,
                    (hidden as f32).powf(-0.5),
                )?;
                let rp_desc = moe
                    .router_proj
                    .vulkan_desc()
                    .ok_or_else(|| Error::Backend("missing Vulkan router_proj".into()))?;
                sess.linear(bufs.normed, 0, rp_desc, moe_scores, seq_len)?;
                let pes_buf = moe
                    .per_expert_scale
                    .vk_buf()
                    .ok_or_else(|| Error::Backend("missing Vulkan per_expert_scale".into()))?;
                sess.moe_topk_softmax(
                    moe_scores,
                    pes_buf,
                    moe_meta,
                    bufs.moe_wts_offset,
                    seq_len,
                    moe.num_experts,
                    moe.top_k,
                )?;

                sess.rmsnorm(
                    bufs.h,
                    moe.pre_ff_norm_2.vk_buf(),
                    moe_x2,
                    seq_len,
                    hidden,
                    eps,
                )?;
                if moe.cpu_offloaded {
                    sess.flush_and_reset()?;
                    let x2_host = sess.read_f32_synced(moe_x2, 0, seq_len * hidden);
                    let ids_host = sess.read_u32_synced(moe_meta, 0, seq_len * moe.top_k);
                    let wts_host = sess.read_f32_synced(
                        moe_meta,
                        bufs.moe_wts_offset / 4,
                        seq_len * moe.top_k,
                    );
                    let moe_out = self.run_moe_experts_cpu(
                        moe, &x2_host, &ids_host, &wts_host, seq_len, hidden, is_silu,
                    );
                    sess.write_f32(bufs.tmp, &moe_out);
                } else {
                    let (gu_buf, gu_off, gu_qt, gu_rb, gu_stride) =
                        WeightMatrix::vulkan_packed_moe_slices(&moe.gate_up_exps).ok_or_else(
                            || Error::Backend("missing Vulkan packed gate_up_exps".into()),
                        )?;
                    let (dn_buf, dn_off, dn_qt, dn_rb, dn_stride) =
                        WeightMatrix::vulkan_packed_moe_slices(&moe.down_exps).ok_or_else(
                            || Error::Backend("missing Vulkan packed down_exps".into()),
                        )?;
                    sess.moe_experts_batched(
                        moe_x2,
                        gu_buf,
                        gu_off,
                        gu_qt,
                        gu_rb,
                        gu_stride,
                        dn_buf,
                        dn_off,
                        dn_qt,
                        dn_rb,
                        dn_stride,
                        moe_meta,
                        bufs.moe_wts_offset,
                        bufs.mlp_act,
                        bufs.tmp,
                        seq_len,
                        moe.top_k,
                        hidden,
                        moe.moe_inter,
                        is_silu,
                    )?;
                }
                sess.rmsnorm_residual_add(
                    bufs.tmp,
                    moe.post_ff_norm_2.vk_buf(),
                    moe_h1,
                    seq_len,
                    hidden,
                    eps,
                    1.0,
                )?;
                moe_h1
            } else {
                bufs.ff_out
            };

            let ff_scale = if layer.ple.is_none() {
                layer.layer_scalar
            } else {
                1.0
            };
            sess.rmsnorm_residual_add(
                ff_src,
                layer.post_feedforward_layernorm.vk_buf(),
                bufs.h,
                seq_len,
                hidden,
                eps,
                ff_scale,
            )?;

            // 4. Per-layer input residual (E2B / E4B) + fused layer_scalar
            if let (Some(ple_blk), Some(all_b)) = (&layer.ple, bufs.ple_all) {
                let pg_desc = ple_blk
                    .gate
                    .vulkan_desc()
                    .ok_or_else(|| Error::Backend("missing Vulkan ple.gate".into()))?;
                let pp_desc = ple_blk
                    .proj
                    .vulkan_desc()
                    .ok_or_else(|| Error::Backend("missing Vulkan ple.proj".into()))?;
                sess.linear(bufs.h, 0, pg_desc, bufs.mlp_act, seq_len)?;
                sess.ple_gate_act_mul(
                    bufs.mlp_act,
                    all_b,
                    bufs.mlp_act,
                    seq_len,
                    num_layers,
                    layer_idx,
                    ple_dim,
                    is_silu,
                )?;
                sess.linear(bufs.mlp_act, 0, pp_desc, bufs.tmp, seq_len)?;
                sess.rmsnorm_residual_add(
                    bufs.tmp,
                    ple_blk.post_norm.vk_buf(),
                    bufs.h,
                    seq_len,
                    hidden,
                    eps,
                    layer.layer_scalar,
                )?;
            }
        }

        sess.rmsnorm(bufs.h, self.norm.vk_buf(), bufs.h, seq_len, hidden, eps)?;
        Ok(bufs.h)
    }

    fn forward_vulkan_core(
        &self,
        sess: &mut VulkanSession<'_>,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<VulkanBufRef> {
        let past_len = cache.seq_len;
        let all_bidir_vec = if self.config.is_bidirectional_encoder {
            Some(vec![0i32; seq_len])
        } else {
            None
        };
        let eff_vis_bids = if self.config.is_bidirectional_encoder {
            all_bidir_vec.as_deref()
        } else {
            vision_block_ids
        };

        let bufs = self.prepare_vulkan_core_bufs(
            sess,
            seq_len,
            past_len,
            token_ple.is_some(),
            eff_vis_bids.map(|b| b.len()),
            cache,
        )?;

        sess.write_f32(bufs.h, inputs_embeds);
        if let (Some(t_ple), Some(tok_b)) = (token_ple, bufs.ple_tok) {
            sess.write_f32(tok_b, t_ple);
        }
        if let (Some(bids), Some(vb)) = (eff_vis_bids, bufs.vis_bids) {
            sess.write_i32(vb, bids);
        }

        self.forward_vulkan_core_encode(sess, &bufs, seq_len, past_len, cache)
    }

    fn advance_vulkan_cache_seq_len(cache: &mut KvCache, seq_len: usize) {
        let new_len = cache.seq_len + seq_len;
        for kv in cache.layers.iter_mut().flatten() {
            kv.seq_len = new_len;
        }
        cache.seq_len = new_len;
    }

    pub(super) fn forward_vulkan_hidden(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        vk: &VulkanBackend,
    ) -> Result<Vec<f32>> {
        let mut sess = vk.begin_session()?;
        let h_buf = self.forward_vulkan_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let out = sess.read_f32(h_buf, 0, seq_len * self.config.hidden_size)?;
        Self::advance_vulkan_cache_seq_len(cache, seq_len);
        Ok(out)
    }

    /// Prefill-only Vulkan pass for intermediate chunks (populates GPU KV cache with zero host readback).
    pub(crate) fn forward_vulkan_prefill_only(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        vk: &VulkanBackend,
    ) -> Result<()> {
        let mut sess = vk.begin_session()?;
        let _ = self.forward_vulkan_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        sess.finish()?;
        Self::advance_vulkan_cache_seq_len(cache, seq_len);
        Ok(())
    }

    /// Full GPU-resident Vulkan forward pass + `lm_head` + `softcap` in a single command buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_vulkan_with_lm_head(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        all_logits: bool,
        vk: &VulkanBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let out_rows = if all_logits { seq_len } else { 1 };
        let lm_desc = lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan lm_head".into()))?;

        let mut sess = vk.begin_session()?;
        let logits_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, out_rows * vocab * 4)?;
        let h_buf = self.forward_vulkan_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let h_elem_off = if all_logits {
            0
        } else {
            (seq_len - 1) * hidden
        };
        sess.linear(h_buf, h_elem_off, lm_desc, logits_buf, out_rows)?;
        if let Some(cap) = softcap {
            sess.softcap_inplace(logits_buf, out_rows * vocab, cap)?;
        }
        let logits = sess.read_f32(logits_buf, 0, out_rows * vocab)?;
        let h_ret = sess.read_f32(h_buf, h_elem_off, out_rows * hidden)?;
        Self::advance_vulkan_cache_seq_len(cache, seq_len);
        Ok((logits, h_ret))
    }

    /// Batched greedy Vulkan verification pass for MTP speculative decoding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_vulkan_greedy_batch_with_hidden(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        vk: &VulkanBackend,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan lm_head".into()))?;

        let mut sess = vk.begin_session()?;
        let logits_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, seq_len * vocab * 4)?;
        let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let argmax_tmp = sess.ensure_slot(VK_SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
        let argmax_out = sess.ensure_slot(VK_SCRATCH_ARGMAX_OUT, (seq_len * 4).max(16))?;

        let h_buf = self.forward_vulkan_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        sess.linear(h_buf, 0, lm_desc, logits_buf, seq_len)?;
        for t in 0..seq_len {
            sess.argmax_launch(logits_buf, t * vocab, vocab, argmax_tmp, argmax_out, t)?;
        }
        let tokens = sess.read_u32_vec(argmax_out, seq_len)?;
        let h_ret = sess.read_f32(h_buf, 0, seq_len * hidden)?;
        Self::advance_vulkan_cache_seq_len(cache, seq_len);
        Ok((tokens, h_ret))
    }

    /// Full GPU-resident greedy Vulkan forward pass: executes all layers, KV cache, `lm_head`,
    /// and two-stage on-GPU `argmax` in a single command buffer, reading only 4 bytes (`u32`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_vulkan_greedy(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        vk: &VulkanBackend,
    ) -> Result<u32> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("missing Vulkan lm_head".into()))?;

        let mut sess = vk.begin_session()?;
        let logits_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, vocab * 4)?;
        let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let argmax_tmp = sess.ensure_slot(VK_SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
        let argmax_out = sess.ensure_slot(VK_SCRATCH_ARGMAX_OUT, 16)?;

        let h_buf = self.forward_vulkan_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let last_h_elem_off = (seq_len - 1) * hidden;
        sess.linear(h_buf, last_h_elem_off, lm_desc, logits_buf, 1)?;
        let _ = softcap;
        sess.argmax_launch(logits_buf, 0, vocab, argmax_tmp, argmax_out, 0)?;
        let tok = sess.read_u32_scalar(argmax_out)?;
        Self::advance_vulkan_cache_seq_len(cache, seq_len);
        Ok(tok)
    }
}
