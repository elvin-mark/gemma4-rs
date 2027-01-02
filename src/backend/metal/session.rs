//! Single-command-buffer GPU-resident Metal execution session for `Gemma4TextModel`.
//!
//! Encodes all decoder layers, norms, RoPE+KV writes, GQA FlashDecoding attention,
//! MLP/MoE, PLE, `lm_head`, and two-stage `argmax` into a **single** `MTLCommandBuffer`
//! and `MTLComputeCommandEncoder` with zero intermediate CPU–GPU syncs or copies.

use std::ffi::c_void;
use std::ptr;
use std::sync::MutexGuard;

use crate::error::{Error, Result};

use super::ffi::{AutoreleasePoolGuard, Id, MTLSize, MetalBuffer};
use super::{validate_metal_qtype, MetalBackend, MetalScratch, MetalWeightDesc};

pub(crate) const METAL_SCRATCH_H: usize = 0;
pub(crate) const METAL_SCRATCH_NORMED: usize = 1;
pub(crate) const METAL_SCRATCH_TMP: usize = 2;
pub(crate) const METAL_SCRATCH_Q: usize = 3;
pub(crate) const METAL_SCRATCH_K: usize = 4;
pub(crate) const METAL_SCRATCH_V: usize = 5;
pub(crate) const METAL_SCRATCH_ATTN_OUT: usize = 6;
pub(crate) const METAL_SCRATCH_ATTN_SPLIT: usize = 7;
pub(crate) const METAL_SCRATCH_MLP_ACT: usize = 8;
pub(crate) const METAL_SCRATCH_MLP_UP: usize = 9;
pub(crate) const METAL_SCRATCH_FF_OUT: usize = 10;
pub(crate) const METAL_SCRATCH_MOE_H1: usize = 11;
pub(crate) const METAL_SCRATCH_MOE_X2: usize = 12;
pub(crate) const METAL_SCRATCH_MOE_SCORES: usize = 13;
pub(crate) const METAL_SCRATCH_MOE_META: usize = 14;
pub(crate) const METAL_SCRATCH_PLE_ALL: usize = 15;
pub(crate) const METAL_SCRATCH_PLE_TOK: usize = 16;
pub(crate) const METAL_SCRATCH_VIS_BIDS: usize = 17;
pub(crate) const METAL_SCRATCH_LOGITS: usize = 18;
pub(crate) const METAL_SCRATCH_ARGMAX_TMP: usize = 19;
pub(crate) const METAL_SCRATCH_ARGMAX_OUT: usize = 20;

/// Copyable handle to a Metal scratch buffer owned by `MetalSession`'s locked scratch pool.
/// Valid for the lifetime of the session once all `ensure_slot` calls complete.
#[derive(Clone, Copy)]
pub(crate) struct MetalBufRef {
    pub(crate) raw: Id,
    pub(crate) contents: *mut u8,
    pub(crate) capacity_bytes: usize,
}

/// Active single-command-buffer Metal compute session.
pub(crate) struct MetalSession<'a> {
    mt: &'a MetalBackend,
    sc: MutexGuard<'a, MetalScratch>,
    _pool: AutoreleasePoolGuard<'a>,
    cmd: Id,
    enc: Id,
    finished: bool,
}

impl<'a> MetalSession<'a> {
    pub(super) fn new(mt: &'a MetalBackend) -> Result<Self> {
        let sc = mt
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let (pool, cmd, enc) = unsafe { mt.begin_cmd()? };
        Ok(Self {
            mt,
            sc,
            _pool: pool,
            cmd,
            enc,
            finished: false,
        })
    }

    pub(crate) fn ensure_slot(&mut self, slot: usize, need_bytes: usize) -> Result<MetalBufRef> {
        let b = self
            .mt
            .ensure_scratch(&mut self.sc.slots[slot], need_bytes)?;
        Ok(MetalBufRef {
            raw: b.raw(),
            contents: b.contents_mut(),
            capacity_bytes: b.capacity_bytes(),
        })
    }

    pub(crate) fn ensure_kv_buf(
        &self,
        slot: &mut Option<MetalBuffer>,
        old_bytes: usize,
        need_bytes: usize,
        min_bytes: usize,
    ) -> Result<()> {
        self.mt
            .ensure_kv_buf(slot, old_bytes, need_bytes, min_bytes)
    }

    #[inline]
    pub(crate) fn write_f32(&self, dst: MetalBufRef, src: &[f32]) {
        let nbytes = src.len() * 4;
        debug_assert!(nbytes <= dst.capacity_bytes);
        if nbytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.contents, nbytes);
            }
        }
    }

    #[inline]
    pub(crate) fn write_i32(&self, dst: MetalBufRef, src: &[i32]) {
        let nbytes = src.len() * 4;
        debug_assert!(nbytes <= dst.capacity_bytes);
        if nbytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.contents, nbytes);
            }
        }
    }

    #[inline]
    unsafe fn set_pso(&self, pso: Id) {
        self.mt
            .handle
            .fns
            .msg1_void(self.enc, self.mt.sel_set_pso, pso);
    }

    #[inline]
    unsafe fn set_buf(&self, buf: Id, offset: usize, idx: usize) {
        self.mt
            .handle
            .fns
            .set_buffer(self.enc, self.mt.sel_set_buf, buf, offset, idx);
    }

    #[inline]
    unsafe fn set_bytes<T>(&self, val: &T, idx: usize) {
        self.mt.handle.fns.set_bytes(
            self.enc,
            self.mt.sel_set_bytes,
            val as *const T as *const c_void,
            std::mem::size_of::<T>(),
            idx,
        );
    }

    #[inline]
    unsafe fn dispatch(&self, grid: MTLSize, tg: MTLSize) {
        self.mt
            .handle
            .fns
            .dispatch_threadgroups(self.enc, self.mt.sel_dispatch, grid, tg);
    }

    /// Commit the encoded command buffer and wait once for completion.
    pub(crate) fn finish(&mut self) {
        if !self.finished {
            unsafe {
                self.mt.finish_cmd(self.cmd, self.enc);
            }
            self.finished = true;
        }
    }

    pub(crate) fn read_f32(
        &mut self,
        src: MetalBufRef,
        offset_elems: usize,
        len: usize,
    ) -> Vec<f32> {
        self.finish();
        let mut out = vec![0.0f32; len];
        if len > 0 {
            unsafe {
                let p = (src.contents as *const f32).add(offset_elems);
                ptr::copy_nonoverlapping(p, out.as_mut_ptr(), len);
            }
        }
        out
    }

    pub(crate) fn read_u32_vec(&mut self, src: MetalBufRef, len: usize) -> Vec<u32> {
        self.finish();
        let mut out = vec![0u32; len];
        if len > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.contents as *const u32, out.as_mut_ptr(), len);
            }
        }
        out
    }

    pub(crate) fn read_u32_scalar(&mut self, src: MetalBufRef) -> u32 {
        self.finish();
        unsafe { *(src.contents as *const u32) }
    }

    pub(crate) fn linear(
        &mut self,
        x: MetalBufRef,
        x_byte_offset: usize,
        w: MetalWeightDesc<'_>,
        y: MetalBufRef,
        m: usize,
    ) -> Result<()> {
        let n = w.out_features;
        let k = w.in_features;
        unsafe {
            match w.quant {
                None => {
                    let dims = [m as u32, n as u32, k as u32, 0u32];
                    if m == 1 {
                        self.set_pso(self.mt.pso_matvec_f32);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&dims, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    } else {
                        self.set_pso(self.mt.pso_matmul_f32);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&dims, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(16),
                                height: m.div_ceil(16),
                                depth: 1,
                            },
                            MTLSize {
                                width: 16,
                                height: 16,
                                depth: 1,
                            },
                        );
                    }
                }
                Some((qtype_id, row_bytes)) => {
                    validate_metal_qtype(qtype_id)?;
                    #[repr(C)]
                    struct QuantParams {
                        m: u32,
                        n: u32,
                        k: u32,
                        qtype: u32,
                        row_bytes: u32,
                        mode: u32,
                    }
                    let qp = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        qtype: qtype_id,
                        row_bytes: row_bytes as u32,
                        mode: 0,
                    };
                    if m == 1 && qtype_id == 2 && k.is_multiple_of(32) {
                        self.set_pso(self.mt.pso_matvec_q4_0_fast);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&qp, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    } else if m == 1 && qtype_id == 8 && k.is_multiple_of(32) {
                        self.set_pso(self.mt.pso_matvec_q8_0_fast);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&qp, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    } else if m >= 2 && qtype_id == 2 && k.is_multiple_of(32) {
                        self.set_pso(self.mt.pso_matvec_q4_0_batch);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&qp, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: m.div_ceil(8),
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    } else if m >= 2 && qtype_id == 8 && k.is_multiple_of(32) {
                        self.set_pso(self.mt.pso_matvec_q8_0_batch);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&qp, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: m.div_ceil(8),
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    } else {
                        self.set_pso(self.mt.pso_matvec_quant);
                        self.set_buf(x.raw, x_byte_offset, 0);
                        self.set_buf(w.buf.raw(), w.byte_offset, 1);
                        self.set_buf(y.raw, 0, 2);
                        self.set_bytes(&qp, 3);
                        self.dispatch(
                            MTLSize {
                                width: n.div_ceil(4),
                                height: m,
                                depth: 1,
                            },
                            MTLSize {
                                width: 32,
                                height: 4,
                                depth: 1,
                            },
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn mlp_gate_up_geglu(
        &mut self,
        x: MetalBufRef,
        gate_w: MetalWeightDesc<'_>,
        up_w: MetalWeightDesc<'_>,
        out: MetalBufRef,
        m: usize,
        is_silu: bool,
    ) -> Result<()> {
        let (qtype_id, row_bytes) = match gate_w.quant {
            None => (0u32, gate_w.in_features * 4),
            Some((qt, rb)) => {
                validate_metal_qtype(qt)?;
                (qt, rb)
            }
        };
        let n = gate_w.out_features;
        let k = gate_w.in_features;
        #[repr(C)]
        struct QuantParams {
            m: u32,
            n: u32,
            k: u32,
            qtype: u32,
            row_bytes: u32,
            mode: u32,
        }
        let qp = QuantParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            qtype: qtype_id,
            row_bytes: row_bytes as u32,
            mode: if is_silu { 1 } else { 0 },
        };
        unsafe {
            if m >= 2 && qtype_id == 2 && k.is_multiple_of(32) {
                self.set_pso(self.mt.pso_mlp_gate_up_geglu_q4_0_batch);
                self.set_buf(x.raw, 0, 0);
                self.set_buf(gate_w.buf.raw(), gate_w.byte_offset, 1);
                self.set_buf(up_w.buf.raw(), up_w.byte_offset, 2);
                self.set_buf(out.raw, 0, 3);
                self.set_bytes(&qp, 4);
                self.dispatch(
                    MTLSize {
                        width: n.div_ceil(4),
                        height: m.div_ceil(8),
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 4,
                        depth: 1,
                    },
                );
            } else {
                self.set_pso(self.mt.pso_mlp_gate_up_geglu);
                self.set_buf(x.raw, 0, 0);
                self.set_buf(gate_w.buf.raw(), gate_w.byte_offset, 1);
                self.set_buf(up_w.buf.raw(), up_w.byte_offset, 2);
                self.set_buf(out.raw, 0, 3);
                self.set_bytes(&qp, 4);
                self.dispatch(
                    MTLSize {
                        width: n.div_ceil(4),
                        height: m,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 4,
                        depth: 1,
                    },
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_experts_batched(
        &mut self,
        x: MetalBufRef,
        gu_buf: &MetalBuffer,
        gu_byte_offset: usize,
        gu_qtype: u32,
        gu_row_bytes: usize,
        gu_stride: usize,
        dn_buf: &MetalBuffer,
        dn_byte_offset: usize,
        dn_qtype: u32,
        dn_row_bytes: usize,
        dn_stride: usize,
        ids_buf: MetalBufRef,
        wts_buf: MetalBufRef,
        wts_byte_offset: usize,
        act_buf: MetalBufRef,
        out_buf: MetalBufRef,
        seq_len: usize,
        top_k: usize,
        hidden: usize,
        moe_inter: usize,
        is_silu: bool,
    ) -> Result<()> {
        validate_metal_qtype(gu_qtype)?;
        validate_metal_qtype(dn_qtype)?;
        #[repr(C)]
        struct MoeParams {
            seq_len: u32,
            top_k: u32,
            moe_inter: u32,
            hidden: u32,
            qtype: u32,
            row_bytes: u32,
            mode: u32,
            _pad: u32,
            expert_stride: u64,
        }
        let gu_p = MoeParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            moe_inter: moe_inter as u32,
            hidden: hidden as u32,
            qtype: gu_qtype,
            row_bytes: gu_row_bytes as u32,
            mode: if is_silu { 1 } else { 0 },
            _pad: 0,
            expert_stride: gu_stride as u64,
        };
        let dn_p = MoeParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            moe_inter: moe_inter as u32,
            hidden: hidden as u32,
            qtype: dn_qtype,
            row_bytes: dn_row_bytes as u32,
            mode: 0,
            _pad: 0,
            expert_stride: dn_stride as u64,
        };
        unsafe {
            self.set_pso(self.mt.pso_moe_gate_up_geglu);
            self.set_buf(x.raw, 0, 0);
            self.set_buf(gu_buf.raw(), gu_byte_offset, 1);
            self.set_buf(ids_buf.raw, 0, 2);
            self.set_buf(act_buf.raw, 0, 3);
            self.set_bytes(&gu_p, 4);
            self.dispatch(
                MTLSize {
                    width: moe_inter.div_ceil(4),
                    height: top_k,
                    depth: seq_len,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );

            self.set_pso(self.mt.pso_moe_down_reduce);
            self.set_buf(act_buf.raw, 0, 0);
            self.set_buf(dn_buf.raw(), dn_byte_offset, 1);
            self.set_buf(ids_buf.raw, 0, 2);
            self.set_buf(wts_buf.raw, wts_byte_offset, 3);
            self.set_buf(out_buf.raw, 0, 4);
            self.set_bytes(&dn_p, 5);
            self.dispatch(
                MTLSize {
                    width: hidden.div_ceil(4),
                    height: seq_len,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
        }
        Ok(())
    }

    pub(crate) fn rmsnorm(
        &mut self,
        x: MetalBufRef,
        w: Option<&MetalBuffer>,
        y: MetalBufRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        struct RmsParams {
            rows: u32,
            dim: u32,
            eps: f32,
            with_scale: u32,
        }
        let p = RmsParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            with_scale: if w.is_some() { 1 } else { 0 },
        };
        let w_raw = w.map_or(x.raw, |b| b.raw());
        unsafe {
            self.set_pso(self.mt.pso_rmsnorm);
            self.set_buf(x.raw, 0, 0);
            self.set_buf(w_raw, 0, 1);
            self.set_buf(y.raw, 0, 2);
            self.set_bytes(&p, 3);
            self.dispatch(
                MTLSize {
                    width: rows,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_residual_add(
        &mut self,
        x: MetalBufRef,
        w: Option<&MetalBuffer>,
        h: MetalBufRef,
        rows: usize,
        dim: usize,
        eps: f32,
        out_scale: f32,
    ) {
        #[repr(C)]
        struct RmsResAddParams {
            rows: u32,
            dim: u32,
            eps: f32,
            with_scale: u32,
            out_scale: f32,
        }
        let p = RmsResAddParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            with_scale: if w.is_some() { 1 } else { 0 },
            out_scale,
        };
        let w_raw = w.map_or(x.raw, |b| b.raw());
        unsafe {
            self.set_pso(self.mt.pso_rmsnorm_residual_add);
            self.set_buf(x.raw, 0, 0);
            self.set_buf(w_raw, 0, 1);
            self.set_buf(h.raw, 0, 2);
            self.set_bytes(&p, 3);
            self.dispatch(
                MTLSize {
                    width: rows,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_rope_kv(
        &mut self,
        x: MetalBufRef,
        w: Option<&MetalBuffer>,
        inv_freq: Option<&MetalBuffer>,
        out_raw: Id,
        seq_len: usize,
        past_len: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        write_at_pos: bool,
        kv_mode: u32,
        kv_ring_cap: usize,
    ) -> Result<()> {
        #[repr(C)]
        struct RmsRopeKvParams {
            seq_len: u32,
            past_len: u32,
            num_heads: u32,
            head_dim: u32,
            eps: f32,
            with_scale: u32,
            has_rope: u32,
            write_at_pos: u32,
            out_is_f16: u32,
            kv_ring_cap: u32,
        }
        let p = RmsRopeKvParams {
            seq_len: seq_len as u32,
            past_len: past_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            eps,
            with_scale: if w.is_some() { 1 } else { 0 },
            has_rope: if inv_freq.is_some() { 1 } else { 0 },
            write_at_pos: if write_at_pos { 1 } else { 0 },
            out_is_f16: if kv_mode == 1 { 1 } else { 0 },
            kv_ring_cap: kv_ring_cap as u32,
        };
        let pso = if kv_mode == 2 {
            if head_dim > 512 || !head_dim.is_multiple_of(32) {
                return Err(Error::Backend(format!(
                    "Metal Q8_0 KV requires head_dim <= 512 and % 32 == 0, got {head_dim}"
                )));
            }
            self.mt.pso_rmsnorm_rope_kv_q8_0
        } else {
            self.mt.pso_rmsnorm_rope_kv
        };
        let w_raw = w.map_or(x.raw, |b| b.raw());
        let f_raw = inv_freq.map_or(x.raw, |b| b.raw());
        unsafe {
            self.set_pso(pso);
            self.set_buf(x.raw, 0, 0);
            self.set_buf(w_raw, 0, 1);
            self.set_buf(f_raw, 0, 2);
            self.set_buf(out_raw, 0, 3);
            self.set_bytes(&p, 4);
            self.dispatch(
                MTLSize {
                    width: seq_len * num_heads,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention(
        &mut self,
        q: MetalBufRef,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        vis_bids: Option<MetalBufRef>,
        out: MetalBufRef,
        split_buf: MetalBufRef,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        kv_mode: u32,
        kv_ring_cap: usize,
    ) -> Result<()> {
        if head_dim > 512 {
            return Err(Error::Backend(format!(
                "Metal gqa_attn requires head_dim <= 512, got {head_dim}"
            )));
        }
        let sw_u = sliding_window.unwrap_or(0) as u32;
        let ring_u = kv_ring_cap as u32;
        let kv_is_q8 = kv_mode == 2;

        unsafe {
            if seq_len == 1 && vis_bids.is_none() {
                let kv_len = match sliding_window {
                    Some(w) => (past_len + 1).min(total_kv).min(w),
                    None => (past_len + 1).min(total_kv),
                };
                if kv_len >= 128 {
                    let kv_groups = num_heads / num_kv_heads.max(1);
                    let use_gqa_group = kv_groups >= 4 && kv_len >= 256;
                    let num_splits = if use_gqa_group {
                        (kv_len / 32).clamp(4, 32)
                    } else {
                        (kv_len / 64).clamp(2, 32)
                    };
                    #[repr(C)]
                    struct SplitParams {
                        past_len: u32,
                        total_kv: u32,
                        num_heads: u32,
                        num_kv_heads: u32,
                        head_dim: u32,
                        sliding_window: u32,
                        kv_ring_cap: u32,
                        num_splits: u32,
                    }
                    let sp = SplitParams {
                        past_len: past_len as u32,
                        total_kv: total_kv as u32,
                        num_heads: num_heads as u32,
                        num_kv_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        sliding_window: sw_u,
                        kv_ring_cap: ring_u,
                        num_splits: num_splits as u32,
                    };
                    let rp = [num_heads as u32, head_dim as u32, num_splits as u32, 0u32];
                    let (pso_split, grid_y) = if use_gqa_group {
                        let gy = num_kv_heads * kv_groups.div_ceil(4);
                        let pso = if kv_is_q8 {
                            self.mt.pso_gqa_attn_split_gqa_q8_0
                        } else {
                            self.mt.pso_gqa_attn_split_gqa
                        };
                        (pso, gy)
                    } else {
                        let pso = if kv_is_q8 {
                            self.mt.pso_gqa_attn_split_q8_0
                        } else {
                            self.mt.pso_gqa_attn_split
                        };
                        (pso, num_heads)
                    };
                    self.set_pso(pso_split);
                    self.set_buf(q.raw, 0, 0);
                    self.set_buf(k_buf.raw(), 0, 1);
                    self.set_buf(v_buf.raw(), 0, 2);
                    self.set_buf(split_buf.raw, 0, 3);
                    self.set_bytes(&sp, 4);
                    self.dispatch(
                        MTLSize {
                            width: num_splits,
                            height: grid_y,
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 4,
                            depth: 1,
                        },
                    );

                    self.set_pso(self.mt.pso_gqa_attn_reduce);
                    self.set_buf(split_buf.raw, 0, 0);
                    self.set_buf(out.raw, 0, 1);
                    self.set_bytes(&rp, 2);
                    self.dispatch(
                        MTLSize {
                            width: num_heads,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    return Ok(());
                }
            }

            #[repr(C)]
            struct GqaParams {
                seq_len: u32,
                past_len: u32,
                total_kv: u32,
                num_heads: u32,
                num_kv_heads: u32,
                head_dim: u32,
                sliding_window: u32,
                has_vis_bidir: u32,
                kv_ring_cap: u32,
                _pad: u32,
            }
            let gp = GqaParams {
                seq_len: seq_len as u32,
                past_len: past_len as u32,
                total_kv: total_kv as u32,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                sliding_window: sw_u,
                has_vis_bidir: if vis_bids.is_some() { 1 } else { 0 },
                kv_ring_cap: ring_u,
                _pad: 0,
            };
            let b_raw = vis_bids.map_or(q.raw, |b| b.raw);
            let pso_main = if kv_is_q8 {
                self.mt.pso_gqa_attn_q8_0
            } else {
                self.mt.pso_gqa_attn
            };
            self.set_pso(pso_main);
            self.set_buf(q.raw, 0, 0);
            self.set_buf(k_buf.raw(), 0, 1);
            self.set_buf(v_buf.raw(), 0, 2);
            self.set_buf(b_raw, 0, 3);
            self.set_buf(out.raw, 0, 4);
            self.set_bytes(&gp, 5);
            self.dispatch(
                MTLSize {
                    width: seq_len,
                    height: num_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
        }
        Ok(())
    }

    pub(crate) fn geglu(
        &mut self,
        gate: MetalBufRef,
        up: MetalBufRef,
        out: MetalBufRef,
        len: usize,
        is_silu: bool,
    ) {
        let params = [len as u32, if is_silu { 1u32 } else { 0u32 }];
        unsafe {
            self.set_pso(self.mt.pso_geglu);
            self.set_buf(gate.raw, 0, 0);
            self.set_buf(up.raw, 0, 1);
            self.set_buf(out.raw, 0, 2);
            self.set_bytes(&params, 3);
            self.dispatch(
                MTLSize {
                    width: len.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    pub(crate) fn scale_inplace(&mut self, x: MetalBufRef, scale: f32, len: usize) {
        #[repr(C)]
        struct ScaleParams {
            len: u32,
            scale: f32,
        }
        let p = ScaleParams {
            len: len as u32,
            scale,
        };
        unsafe {
            self.set_pso(self.mt.pso_scale_inplace);
            self.set_buf(x.raw, 0, 0);
            self.set_bytes(&p, 1);
            self.dispatch(
                MTLSize {
                    width: len.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    pub(crate) fn ple_combine(
        &mut self,
        normed: MetalBufRef,
        tok_ple: MetalBufRef,
        out: MetalBufRef,
        len: usize,
        scale: f32,
    ) {
        #[repr(C)]
        struct ScaleParams {
            len: u32,
            scale: f32,
        }
        let p = ScaleParams {
            len: len as u32,
            scale,
        };
        unsafe {
            self.set_pso(self.mt.pso_ple_combine);
            self.set_buf(normed.raw, 0, 0);
            self.set_buf(tok_ple.raw, 0, 1);
            self.set_buf(out.raw, 0, 2);
            self.set_bytes(&p, 3);
            self.dispatch(
                MTLSize {
                    width: len.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_gate_act_mul(
        &mut self,
        gate: MetalBufRef,
        all_ple: MetalBufRef,
        out: MetalBufRef,
        seq_len: usize,
        num_layers: usize,
        layer_idx: usize,
        ple_dim: usize,
        is_silu: bool,
    ) {
        #[repr(C)]
        struct PleGateParams {
            seq_len: u32,
            num_layers: u32,
            layer_idx: u32,
            ple_dim: u32,
            mode: u32,
        }
        let p = PleGateParams {
            seq_len: seq_len as u32,
            num_layers: num_layers as u32,
            layer_idx: layer_idx as u32,
            ple_dim: ple_dim as u32,
            mode: if is_silu { 1 } else { 0 },
        };
        let total = seq_len * ple_dim;
        unsafe {
            self.set_pso(self.mt.pso_ple_gate_act_mul);
            self.set_buf(gate.raw, 0, 0);
            self.set_buf(all_ple.raw, 0, 1);
            self.set_buf(out.raw, 0, 2);
            self.set_bytes(&p, 3);
            self.dispatch(
                MTLSize {
                    width: total.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    pub(crate) fn moe_router_scale(
        &mut self,
        x: MetalBufRef,
        router_scale: &MetalBuffer,
        out: MetalBufRef,
        seq_len: usize,
        hidden: usize,
        root_inv: f32,
    ) {
        #[repr(C)]
        struct MoeRouterScaleParams {
            seq_len: u32,
            hidden: u32,
            root_inv: f32,
        }
        let p = MoeRouterScaleParams {
            seq_len: seq_len as u32,
            hidden: hidden as u32,
            root_inv,
        };
        let total = seq_len * hidden;
        unsafe {
            self.set_pso(self.mt.pso_moe_router_scale);
            self.set_buf(x.raw, 0, 0);
            self.set_buf(router_scale.raw(), 0, 1);
            self.set_buf(out.raw, 0, 2);
            self.set_bytes(&p, 3);
            self.dispatch(
                MTLSize {
                    width: total.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_topk_softmax(
        &mut self,
        scores: MetalBufRef,
        per_expert_scale: &MetalBuffer,
        out_ids: MetalBufRef,
        out_wts: MetalBufRef,
        out_wts_byte_offset: usize,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
    ) {
        #[repr(C)]
        struct MoeTopkParams {
            seq_len: u32,
            num_experts: u32,
            top_k: u32,
        }
        let p = MoeTopkParams {
            seq_len: seq_len as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
        };
        unsafe {
            self.set_pso(self.mt.pso_moe_topk_softmax);
            self.set_buf(scores.raw, 0, 0);
            self.set_buf(per_expert_scale.raw(), 0, 1);
            self.set_buf(out_ids.raw, 0, 2);
            self.set_buf(out_wts.raw, out_wts_byte_offset, 3);
            self.set_bytes(&p, 4);
            self.dispatch(
                MTLSize {
                    width: seq_len,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    pub(crate) fn softcap_inplace(&mut self, logits: MetalBufRef, len: usize, cap: f32) {
        #[repr(C)]
        struct ScaleParams {
            len: u32,
            scale: f32,
        }
        let p = ScaleParams {
            len: len as u32,
            scale: cap,
        };
        unsafe {
            self.set_pso(self.mt.pso_softcap_inplace);
            self.set_buf(logits.raw, 0, 0);
            self.set_bytes(&p, 1);
            self.dispatch(
                MTLSize {
                    width: len.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    pub(crate) fn argmax_launch(
        &mut self,
        logits: MetalBufRef,
        logits_byte_offset: usize,
        len: usize,
        tmp: MetalBufRef,
        out: MetalBufRef,
        out_byte_offset: usize,
    ) {
        let num_blocks = len.div_ceil(1024).clamp(1, 128);
        let idxs_offset = num_blocks * 4;
        #[repr(C)]
        struct ArgmaxParams {
            len: u32,
            num_blocks: u32,
        }
        let p1 = ArgmaxParams {
            len: len as u32,
            num_blocks: num_blocks as u32,
        };
        let n_blocks_u32 = num_blocks as u32;
        unsafe {
            self.set_pso(self.mt.pso_argmax_stage1);
            self.set_buf(logits.raw, logits_byte_offset, 0);
            self.set_buf(tmp.raw, 0, 1);
            self.set_buf(tmp.raw, idxs_offset, 2);
            self.set_bytes(&p1, 3);
            self.dispatch(
                MTLSize {
                    width: num_blocks,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );

            self.set_pso(self.mt.pso_argmax_stage2);
            self.set_buf(tmp.raw, 0, 0);
            self.set_buf(tmp.raw, idxs_offset, 1);
            self.set_buf(out.raw, out_byte_offset, 2);
            self.set_bytes(&n_blocks_u32, 3);
            self.dispatch(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }
}

impl Drop for MetalSession<'_> {
    fn drop(&mut self) {
        if !self.finished {
            unsafe {
                self.mt.handle.fns.msg0_void(self.enc, self.mt.sel_end_enc);
            }
            self.finished = true;
        }
    }
}
