//! Exclusive GPU-resident CUDA stream session for zero-sync decoder execution and CUDA Graph capture.

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, MutexGuard};

use crate::backend::cuda::ffi::*;
use crate::backend::cuda::{
    CudaBackend, CudaScratch, SCRATCH_ARGMAX_OUT, SCRATCH_ARGMAX_TMP, SCRATCH_ATTN_SPLIT,
    SCRATCH_DIFF_IO, SCRATCH_MOE_GROUP, SCRATCH_XQ8,
};
use crate::error::{Error, Result};

/// Exclusive GPU execution session holding the scratch workspace lock with the CUDA context
/// already bound once — enables chaining hundreds of zero-sync device-to-device kernels.
pub(crate) struct CudaSession<'a> {
    pub(super) cu: &'a CudaBackend,
    pub(super) scratch: MutexGuard<'a, CudaScratch>,
    /// Tracks the device pointer & length currently quantized into `SCRATCH_XQ8`
    /// so back-to-back projections sharing the same input (e.g. Q/K/V) skip re-quantization.
    pub(super) xq8_src_ptr: CUdeviceptr,
    pub(super) xq8_src_k: usize,
    /// True while stream capture is active; prevents illegal `cuMemAlloc_v2` calls during capture.
    pub(super) capturing: bool,
}

impl<'a> CudaSession<'a> {
    #[inline]
    fn stream(&self) -> CUstream {
        self.cu.handle.stream
    }

    pub(crate) fn sync(&self) -> Result<()> {
        unsafe {
            check_cu(
                (self.cu.fns.cuStreamSynchronize)(self.stream()),
                "cuStreamSynchronize",
            )
        }
    }

    #[inline]
    fn invalidate_xq8(&mut self) {
        self.xq8_src_ptr = 0;
        self.xq8_src_k = 0;
    }

    #[inline]
    fn invalidate_xq8_if(&mut self, dst: CUdeviceptr) {
        if dst == self.xq8_src_ptr {
            self.xq8_src_ptr = 0;
            self.xq8_src_k = 0;
        }
    }

    /// Quantize `[k]` f32 activation vector into `SCRATCH_XQ8` (`BlockQ8_1`, 40 bytes / 32 floats).
    /// Skips re-quantization when the exact same `(x_ptr, k)` is already valid in `SCRATCH_XQ8`.
    fn ensure_xq8(&mut self, x_ptr: CUdeviceptr, k: usize) -> Result<CUdeviceptr> {
        let nb = k / 32;
        let need_bytes = nb * 40;
        let xq_ptr = self.ensure_slot(SCRATCH_XQ8, need_bytes)?;
        if self.xq8_src_ptr == x_ptr && self.xq8_src_k == k {
            return Ok(xq_ptr);
        }
        let mut xa = x_ptr;
        let mut ya = xq_ptr;
        let mut nb_u = nb as u32;
        let mut params: [*mut c_void; 3] = [
            &mut xa as *mut _ as *mut c_void,
            &mut ya as *mut _ as *mut c_void,
            &mut nb_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_quantize_q8_1,
                    nb_u.div_ceil(4),
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(quantize_q8_1_f32)",
            )?;
        }
        self.xq8_src_ptr = x_ptr;
        self.xq8_src_k = k;
        Ok(xq_ptr)
    }

    #[inline]
    fn supports_dp4a_qtype(&self, qtype_id: u32, k: usize) -> bool {
        if !self.cu.has_dp4a {
            return false;
        }
        match qtype_id {
            2 | 8 => k.is_multiple_of(32),
            12..=14 => k.is_multiple_of(256),
            _ => false,
        }
    }

    pub(crate) fn scratch_generation(&self) -> u64 {
        self.scratch.generation
    }

    pub(crate) fn ensure_slot(
        &mut self,
        slot_idx: usize,
        need_bytes: usize,
    ) -> Result<CUdeviceptr> {
        let needs_realloc = match &self.scratch.slots[slot_idx] {
            Some(b) => b.capacity_bytes < need_bytes,
            None => true,
        };
        if needs_realloc && self.capturing {
            return Err(Error::Backend(format!(
                "CUDA scratch slot {slot_idx} needs reallocation ({need_bytes} bytes) during stream capture"
            )));
        }
        let (ptr, reallocated) = self
            .cu
            .ensure_scratch(&mut self.scratch.slots[slot_idx], need_bytes)?;
        if reallocated {
            self.scratch.generation = self.scratch.generation.wrapping_add(1);
        }
        Ok(ptr)
    }

    pub(crate) fn slot_ptr(&self, slot_idx: usize) -> Option<CUdeviceptr> {
        self.scratch.slots[slot_idx].as_ref().map(|b| b.ptr)
    }

    /// Ensures a GPU KV buffer can hold `need_bytes`. Returns `(device_ptr, reallocated)`.
    pub(crate) fn ensure_kv_buf(
        &self,
        slot: &mut Option<CudaBuffer>,
        old_bytes: usize,
        need_bytes: usize,
        min_bytes: usize,
    ) -> Result<(CUdeviceptr, bool)> {
        let realloc = match slot {
            Some(b) => b.capacity_bytes < need_bytes,
            None => true,
        };
        if realloc {
            // Grow linearly in `min_bytes` (e.g. 512-token) steps instead of doubling via
            // `next_power_of_two()`, avoiding 32 MB -> 64 MB VRAM spikes across 30+ layers on 22 GB GPUs.
            let step = min_bytes.max(4096);
            let cap = need_bytes.max(step).div_ceil(step) * step;
            unsafe {
                let mut dptr: CUdeviceptr = 0;
                check_cu(
                    (self.cu.fns.cuMemAlloc_v2)(&mut dptr, cap),
                    &format!("cuMemAlloc_v2(kv {:.2} MB)", cap as f64 / (1024.0 * 1024.0)),
                )?;
                let new_buf = CudaBuffer {
                    handle: Arc::clone(&self.cu.handle),
                    ptr: dptr,
                    capacity_bytes: cap,
                };
                if let Some(old_buf) = slot.as_ref() {
                    if old_bytes > 0 {
                        check_cu(
                            (self.cu.fns.cuStreamSynchronize)(self.stream()),
                            "cuStreamSynchronize(kv_grow)",
                        )?;
                        check_cu(
                            (self.cu.fns.cuMemcpyDtoD_v2)(new_buf.ptr, old_buf.ptr, old_bytes),
                            "cuMemcpyDtoD_v2(kv_grow)",
                        )?;
                    }
                }
                *slot = Some(new_buf);
            }
        }
        let ptr = slot
            .as_ref()
            .ok_or_else(|| Error::Backend("CUDA scratch slot missing after allocation".into()))?
            .ptr;
        Ok((ptr, realloc))
    }

    pub(crate) fn htod_f32(&mut self, dst: CUdeviceptr, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.invalidate_xq8_if(dst);
        let bytes = src.len() * 4;
        unsafe {
            check_cu(
                (self.cu.fns.cuMemcpyHtoDAsync_v2)(
                    dst,
                    src.as_ptr() as *const c_void,
                    bytes,
                    self.stream(),
                ),
                "cuMemcpyHtoDAsync_v2(f32)",
            )
        }
    }

    /// Fast true-async HtoD via pre-allocated pinned host staging (`slot`: 0 = hidden, 1 = PLE).
    /// Falls back cleanly to standard `htod_f32` if the slice exceeds the staging slot or pinned
    /// memory is unavailable.
    pub(crate) fn htod_f32_pinned(
        &mut self,
        dst: CUdeviceptr,
        src: &[f32],
        slot: usize,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.invalidate_xq8_if(dst);
        let bytes = src.len() * 4;
        let (off, max_bytes) = if slot == 0 {
            (PINNED_OFF_H, PINNED_MAX_H)
        } else {
            (PINNED_OFF_PLE, PINNED_MAX_PLE)
        };
        if bytes <= max_bytes {
            if let Some(pinned) = &self.scratch.pinned {
                unsafe {
                    let stage = pinned.ptr.add(off);
                    ptr::copy_nonoverlapping(src.as_ptr() as *const u8, stage, bytes);
                    return check_cu(
                        (self.cu.fns.cuMemcpyHtoDAsync_v2)(
                            dst,
                            stage as *const c_void,
                            bytes,
                            self.stream(),
                        ),
                        "cuMemcpyHtoDAsync_v2(f32_pinned)",
                    );
                }
            }
        }
        self.htod_f32(dst, src)
    }

    pub(crate) fn htod_i32(&mut self, dst: CUdeviceptr, src: &[i32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.invalidate_xq8_if(dst);
        unsafe {
            check_cu(
                (self.cu.fns.cuMemcpyHtoDAsync_v2)(
                    dst,
                    src.as_ptr() as *const c_void,
                    src.len() * 4,
                    self.stream(),
                ),
                "cuMemcpyHtoDAsync_v2(i32)",
            )
        }
    }

    pub(crate) fn htod_u32_scalar(&mut self, dst: CUdeviceptr, val: u32) -> Result<()> {
        self.invalidate_xq8_if(dst);
        if let Some(pinned) = &self.scratch.pinned {
            unsafe {
                let stage = pinned.ptr.add(PINNED_OFF_STEP_POS) as *mut u32;
                *stage = val;
                return check_cu(
                    (self.cu.fns.cuMemcpyHtoDAsync_v2)(
                        dst,
                        stage as *const c_void,
                        4,
                        self.stream(),
                    ),
                    "cuMemcpyHtoDAsync_v2(u32_pinned)",
                );
            }
        }
        // Non-pinned fallback: use synchronous copy so `&val` on the stack cannot be read after return.
        unsafe {
            check_cu(
                (self.cu.fns.cuStreamSynchronize)(self.stream()),
                "cuStreamSynchronize(u32)",
            )?;
            check_cu(
                (self.cu.fns.cuMemcpyHtoD_v2)(dst, &val as *const u32 as *const c_void, 4),
                "cuMemcpyHtoD_v2(u32)",
            )
        }
    }

    pub(crate) fn dtod_bytes(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.cu.fns.cuStreamSynchronize)(self.stream()),
                "cuStreamSynchronize(dtod)",
            )?;
            check_cu(
                (self.cu.fns.cuMemcpyDtoD_v2)(dst, src, bytes),
                "cuMemcpyDtoD_v2",
            )
        }
    }

    pub(crate) fn htod_bytes(&mut self, dst: CUdeviceptr, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.invalidate_xq8_if(dst);
        unsafe {
            check_cu(
                (self.cu.fns.cuMemcpyHtoDAsync_v2)(
                    dst,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    self.stream(),
                ),
                "cuMemcpyHtoDAsync_v2(bytes)",
            )
        }
    }

    pub(crate) fn dtoh_bytes(&self, src: CUdeviceptr, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        if len > 0 {
            unsafe {
                check_cu(
                    (self.cu.fns.cuMemcpyDtoHAsync_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        src,
                        len,
                        self.stream(),
                    ),
                    "cuMemcpyDtoHAsync_v2(bytes)",
                )?;
                check_cu(
                    (self.cu.fns.cuStreamSynchronize)(self.stream()),
                    "cuStreamSynchronize(dtoh_bytes)",
                )?;
            }
        }
        Ok(out)
    }

    pub(crate) fn dtoh_f32(&self, src: CUdeviceptr, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; len];
        if len > 0 {
            unsafe {
                check_cu(
                    (self.cu.fns.cuMemcpyDtoHAsync_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        src,
                        len * 4,
                        self.stream(),
                    ),
                    "cuMemcpyDtoHAsync_v2(f32)",
                )?;
                check_cu(
                    (self.cu.fns.cuStreamSynchronize)(self.stream()),
                    "cuStreamSynchronize(dtoh_f32)",
                )?;
            }
        }
        Ok(out)
    }

    pub(crate) fn dtoh_u32_vec(&self, src: CUdeviceptr, len: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; len];
        if len > 0 {
            unsafe {
                check_cu(
                    (self.cu.fns.cuMemcpyDtoHAsync_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        src,
                        len * 4,
                        self.stream(),
                    ),
                    "cuMemcpyDtoHAsync_v2(u32_vec)",
                )?;
                check_cu(
                    (self.cu.fns.cuStreamSynchronize)(self.stream()),
                    "cuStreamSynchronize(dtoh_u32_vec)",
                )?;
            }
        }
        Ok(out)
    }

    pub(crate) fn dtoh_u32_scalar(&self, src: CUdeviceptr) -> Result<u32> {
        if let Some(pinned) = &self.scratch.pinned {
            unsafe {
                let stage = pinned.ptr.add(PINNED_OFF_ARGMAX) as *mut u32;
                check_cu(
                    (self.cu.fns.cuMemcpyDtoHAsync_v2)(stage as *mut c_void, src, 4, self.stream()),
                    "cuMemcpyDtoHAsync_v2(u32_pinned)",
                )?;
                check_cu(
                    (self.cu.fns.cuStreamSynchronize)(self.stream()),
                    "cuStreamSynchronize(dtoh_u32)",
                )?;
                return Ok(*stage);
            }
        }
        let mut val = 0u32;
        unsafe {
            check_cu(
                (self.cu.fns.cuMemcpyDtoHAsync_v2)(
                    &mut val as *mut u32 as *mut c_void,
                    src,
                    4,
                    self.stream(),
                ),
                "cuMemcpyDtoHAsync_v2(u32)",
            )?;
            check_cu(
                (self.cu.fns.cuStreamSynchronize)(self.stream()),
                "cuStreamSynchronize(dtoh_u32)",
            )?;
        }
        Ok(val)
    }

    pub(crate) fn linear(
        &mut self,
        x_ptr: CUdeviceptr,
        w: CudaWeightDesc<'_>,
        y_ptr: CUdeviceptr,
        m: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(y_ptr);
        if m == 1 {
            if let Some((qtype_id, row_bytes)) = w.quant {
                if self.supports_dp4a_qtype(qtype_id, w.in_features) {
                    let xq_ptr = self.ensure_xq8(x_ptr, w.in_features)?;
                    let mut xq_arg = xq_ptr;
                    let mut w_arg = w.buf.ptr + w.byte_offset as u64;
                    let mut y_arg = y_ptr;
                    let mut n_u = w.out_features as u32;
                    let mut k_u = w.in_features as u32;
                    let mut qt_u = qtype_id;
                    let mut rb_u = row_bytes as u32;
                    let mut params: [*mut c_void; 7] = [
                        &mut xq_arg as *mut _ as *mut c_void,
                        &mut w_arg as *mut _ as *mut c_void,
                        &mut y_arg as *mut _ as *mut c_void,
                        &mut n_u as *mut _ as *mut c_void,
                        &mut k_u as *mut _ as *mut c_void,
                        &mut qt_u as *mut _ as *mut c_void,
                        &mut rb_u as *mut _ as *mut c_void,
                    ];
                    let (func, grid_x) = if n_u >= 1024 {
                        // 4 rows/warp * 2 warps/CTA = 8 rows/CTA (high X_q8 reuse + ILP)
                        (self.cu.fn_matvec_q8_1_dp4a_4row, n_u.div_ceil(8))
                    } else {
                        // 1 row/warp * 2 warps/CTA = 2 rows/CTA (saturates SMs on small N=256)
                        (self.cu.fn_matvec_q8_1_dp4a_1row, n_u.div_ceil(2))
                    };
                    unsafe {
                        return check_cu(
                            (self.cu.fns.cuLaunchKernel)(
                                func,
                                grid_x,
                                1,
                                1,
                                32,
                                2,
                                1,
                                0,
                                self.stream(),
                                params.as_mut_ptr(),
                                ptr::null_mut(),
                            ),
                            "cuLaunchKernel(matvec_q8_1_dp4a)",
                        );
                    }
                }
            }
        } else if m >= 2 {
            if let Some((qtype_id, row_bytes)) = w.quant {
                if matches!(qtype_id, 12..=14) && self.supports_dp4a_qtype(qtype_id, w.in_features)
                {
                    let xq_ptr = self.ensure_xq8(x_ptr, m * w.in_features)?;
                    let mut xq_arg = xq_ptr;
                    let mut w_arg = w.buf.ptr + w.byte_offset as u64;
                    let mut y_arg = y_ptr;
                    let mut m_u = m as u32;
                    let mut n_u = w.out_features as u32;
                    let mut k_u = w.in_features as u32;
                    let mut qt_u = qtype_id;
                    let mut rb_u = row_bytes as u32;
                    let mut params: [*mut c_void; 8] = [
                        &mut xq_arg as *mut _ as *mut c_void,
                        &mut w_arg as *mut _ as *mut c_void,
                        &mut y_arg as *mut _ as *mut c_void,
                        &mut m_u as *mut _ as *mut c_void,
                        &mut n_u as *mut _ as *mut c_void,
                        &mut k_u as *mut _ as *mut c_void,
                        &mut qt_u as *mut _ as *mut c_void,
                        &mut rb_u as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        return check_cu(
                            (self.cu.fns.cuLaunchKernel)(
                                self.cu.fn_matvec_q8_1_dp4a_batch,
                                n_u.div_ceil(8),
                                m_u.div_ceil(16),
                                1,
                                32,
                                8,
                                1,
                                0,
                                self.stream(),
                                params.as_mut_ptr(),
                                ptr::null_mut(),
                            ),
                            "cuLaunchKernel(matvec_q8_1_dp4a_batch)",
                        );
                    }
                }
            }
        }
        unsafe { self.cu.launch_linear_dev(x_ptr, w, y_ptr, m) }
    }

    /// Fused `act(gate(x)) * up(x)` in a single kernel launch (reads `x` once; exact `f32`
    /// with 128-bit coalesced SMEM weight staging for `m == 1` `Q4_0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mlp_gate_up_geglu(
        &mut self,
        x_ptr: CUdeviceptr,
        gate_w: CudaWeightDesc<'_>,
        up_w: CudaWeightDesc<'_>,
        out_ptr: CUdeviceptr,
        m: usize,
        is_silu: bool,
    ) -> Result<()> {
        debug_assert_eq!(gate_w.out_features, up_w.out_features);
        debug_assert_eq!(gate_w.in_features, up_w.in_features);
        self.invalidate_xq8_if(out_ptr);
        if gate_w.quant == up_w.quant {
            let (qtype_id, row_bytes) = gate_w.quant.unwrap_or((0u32, gate_w.in_features * 4));
            if m == 1 && self.supports_dp4a_qtype(qtype_id, gate_w.in_features) {
                let xq_ptr = self.ensure_xq8(x_ptr, gate_w.in_features)?;
                let mut xq_arg = xq_ptr;
                let mut wg_arg = gate_w.buf.ptr + gate_w.byte_offset as u64;
                let mut wu_arg = up_w.buf.ptr + up_w.byte_offset as u64;
                let mut o_arg = out_ptr;
                let mut n_u = gate_w.out_features as u32;
                let mut k_u = gate_w.in_features as u32;
                let mut qt_u = qtype_id;
                let mut rb_u = row_bytes as u32;
                let mut mode_u = if is_silu { 1u32 } else { 0u32 };
                let mut params: [*mut c_void; 9] = [
                    &mut xq_arg as *mut _ as *mut c_void,
                    &mut wg_arg as *mut _ as *mut c_void,
                    &mut wu_arg as *mut _ as *mut c_void,
                    &mut o_arg as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut qt_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                    &mut mode_u as *mut _ as *mut c_void,
                ];
                unsafe {
                    return check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            self.cu.fn_mlp_gate_up_geglu_dp4a,
                            n_u.div_ceil(4),
                            1,
                            1,
                            32,
                            2,
                            1,
                            0,
                            self.stream(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel(mlp_gate_up_geglu_dp4a)",
                    );
                }
            }
            if m == 1 && qtype_id == 2 && gate_w.in_features.is_multiple_of(32) {
                let mut x_arg = x_ptr;
                let mut wg_arg = gate_w.buf.ptr + gate_w.byte_offset as u64;
                let mut wu_arg = up_w.buf.ptr + up_w.byte_offset as u64;
                let mut o_arg = out_ptr;
                let mut n_u = gate_w.out_features as u32;
                let mut k_u = gate_w.in_features as u32;
                let mut rb_u = row_bytes as u32;
                let mut mode_u = if is_silu { 1u32 } else { 0u32 };
                let mut params: [*mut c_void; 8] = [
                    &mut x_arg as *mut _ as *mut c_void,
                    &mut wg_arg as *mut _ as *mut c_void,
                    &mut wu_arg as *mut _ as *mut c_void,
                    &mut o_arg as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                    &mut mode_u as *mut _ as *mut c_void,
                ];
                unsafe {
                    return check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            self.cu.fn_mlp_gate_up_geglu_q4_0_smem,
                            n_u.div_ceil(4),
                            1,
                            1,
                            32,
                            4,
                            1,
                            0,
                            self.stream(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel(mlp_gate_up_geglu_q4_0_smem)",
                    );
                }
            }
            if m >= 2 && qtype_id == 2 && gate_w.in_features.is_multiple_of(32) {
                let mut x_arg = x_ptr;
                let mut wg_arg = gate_w.buf.ptr + gate_w.byte_offset as u64;
                let mut wu_arg = up_w.buf.ptr + up_w.byte_offset as u64;
                let mut o_arg = out_ptr;
                let mut m_u = m as u32;
                let mut n_u = gate_w.out_features as u32;
                let mut k_u = gate_w.in_features as u32;
                let mut rb_u = row_bytes as u32;
                let mut mode_u = if is_silu { 1u32 } else { 0u32 };
                let mut params: [*mut c_void; 9] = [
                    &mut x_arg as *mut _ as *mut c_void,
                    &mut wg_arg as *mut _ as *mut c_void,
                    &mut wu_arg as *mut _ as *mut c_void,
                    &mut o_arg as *mut _ as *mut c_void,
                    &mut m_u as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                    &mut mode_u as *mut _ as *mut c_void,
                ];
                unsafe {
                    return check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            self.cu.fn_mlp_gate_up_geglu_q4_0_smem_batch,
                            n_u.div_ceil(4),
                            m_u.div_ceil(8),
                            1,
                            32,
                            4,
                            1,
                            0,
                            self.stream(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel(mlp_gate_up_geglu_q4_0_smem_batch)",
                    );
                }
            }
            let mut x_arg = x_ptr;
            let mut wg_arg = gate_w.buf.ptr + gate_w.byte_offset as u64;
            let mut wu_arg = up_w.buf.ptr + up_w.byte_offset as u64;
            let mut o_arg = out_ptr;
            let mut m_u = m as u32;
            let mut n_u = gate_w.out_features as u32;
            let mut k_u = gate_w.in_features as u32;
            let mut qt_u = qtype_id;
            let mut rb_u = row_bytes as u32;
            let mut mode_u = if is_silu { 1u32 } else { 0u32 };
            let mut params: [*mut c_void; 10] = [
                &mut x_arg as *mut _ as *mut c_void,
                &mut wg_arg as *mut _ as *mut c_void,
                &mut wu_arg as *mut _ as *mut c_void,
                &mut o_arg as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
                &mut qt_u as *mut _ as *mut c_void,
                &mut rb_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            unsafe {
                return check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_mlp_gate_up_geglu,
                        n_u.div_ceil(4),
                        m_u,
                        1,
                        32,
                        4,
                        1,
                        0,
                        self.stream(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(mlp_gate_up_geglu)",
                );
            }
        }
        Err(Error::Backend(
            "mlp_gate_up_geglu requires matching gate/up quant types".into(),
        ))
    }

    /// Fused `H[i] = (H[i] + rmsnorm(X, W)[i]) * out_scale` in a single launch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_residual_add(
        &mut self,
        x_ptr: CUdeviceptr,
        w_ptr: Option<CUdeviceptr>,
        h_ptr: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
        out_scale: f32,
    ) -> Result<()> {
        self.invalidate_xq8_if(h_ptr);
        let mut xa = x_ptr;
        let mut wa = w_ptr.unwrap_or(0);
        let mut ha = h_ptr;
        let mut r_u = rows as u32;
        let mut d_u = dim as u32;
        let mut eps_f = eps;
        let mut ws_u = if w_ptr.is_some() { 1u32 } else { 0u32 };
        let mut sc_f = out_scale;
        let mut params: [*mut c_void; 8] = [
            &mut xa as *mut _ as *mut c_void,
            &mut wa as *mut _ as *mut c_void,
            &mut ha as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
            &mut ws_u as *mut _ as *mut c_void,
            &mut sc_f as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_rmsnorm_residual_add,
                    r_u,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rmsnorm_residual_add_f32)",
            )
        }
    }

    /// Fused per-head `RMSNorm + optional RoPE + optional KV-cache append at position`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_rope_kv(
        &mut self,
        x_ptr: CUdeviceptr,
        w_ptr: Option<CUdeviceptr>,
        inv_freq_ptr: Option<CUdeviceptr>,
        out_ptr: CUdeviceptr,
        seq_len: usize,
        past_len: usize,
        d_pos_ptr: Option<CUdeviceptr>,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        write_at_pos: bool,
        out_kv_mode: u32,
        kv_ring_cap: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(out_ptr);
        let mut xa = x_ptr;
        let mut wa = w_ptr.unwrap_or(0);
        let mut fa = inv_freq_ptr.unwrap_or(0);
        let mut oa = out_ptr;
        let mut sl_u = seq_len as u32;
        let mut pl_u = past_len as u32;
        let mut dpos_a = d_pos_ptr.unwrap_or(0);
        let mut nh_u = num_heads as u32;
        let mut hd_u = head_dim as u32;
        let mut eps_f = eps;
        let mut ws_u = if w_ptr.is_some() { 1u32 } else { 0u32 };
        let mut wap_u = if write_at_pos { 1u32 } else { 0u32 };
        let mut f16_u = out_kv_mode;
        let mut ring_u = kv_ring_cap as u32;
        let mut params: [*mut c_void; 14] = [
            &mut xa as *mut _ as *mut c_void,
            &mut wa as *mut _ as *mut c_void,
            &mut fa as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut pl_u as *mut _ as *mut c_void,
            &mut dpos_a as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut hd_u as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
            &mut ws_u as *mut _ as *mut c_void,
            &mut wap_u as *mut _ as *mut c_void,
            &mut f16_u as *mut _ as *mut c_void,
            &mut ring_u as *mut _ as *mut c_void,
        ];
        let (kernel_fn, kernel_name) = if out_kv_mode == 2 {
            (
                self.cu.fn_rmsnorm_rope_kv_q8_0,
                "cuLaunchKernel(rmsnorm_rope_kv_q8_0)",
            )
        } else {
            (
                self.cu.fn_rmsnorm_rope_kv,
                "cuLaunchKernel(rmsnorm_rope_kv_f32)",
            )
        };
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    kernel_fn,
                    (seq_len * num_heads) as u32,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                kernel_name,
            )
        }
    }

    pub(crate) fn begin_capture(&mut self) -> Result<()> {
        self.invalidate_xq8();
        let f = self
            .cu
            .fns
            .cuStreamBeginCapture_v2
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        unsafe {
            check_cu(
                f(self.stream(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture_v2",
            )?;
        }
        self.capturing = true;
        Ok(())
    }

    pub(crate) fn end_capture_and_instantiate(&mut self) -> Result<CudaGraphExec> {
        self.capturing = false;
        let f_end = self
            .cu
            .fns
            .cuStreamEndCapture
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        let f_inst = self
            .cu
            .fns
            .cuGraphInstantiate_v2
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        let f_gdestroy = self
            .cu
            .fns
            .cuGraphDestroy
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        let f_edestroy = self
            .cu
            .fns
            .cuGraphExecDestroy
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        unsafe {
            let mut graph: CUgraph = ptr::null_mut();
            check_cu(f_end(self.stream(), &mut graph), "cuStreamEndCapture")?;
            let mut exec: CUgraphExec = ptr::null_mut();
            let res = f_inst(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0);
            let _ = f_gdestroy(graph);
            check_cu(res, "cuGraphInstantiate_v2")?;
            Ok(CudaGraphExec {
                handle: Arc::clone(&self.cu.handle),
                exec,
                destroy_fn: f_edestroy,
            })
        }
    }

    pub(crate) fn launch_graph(&mut self, graph: &CudaGraphExec) -> Result<()> {
        self.invalidate_xq8();
        let f = self
            .cu
            .fns
            .cuGraphLaunch
            .ok_or_else(|| Error::Backend("CUDA graphs unavailable".into()))?;
        unsafe { check_cu(f(graph.exec, self.stream()), "cuGraphLaunch") }
    }

    pub(crate) fn geglu(
        &mut self,
        g_ptr: CUdeviceptr,
        u_ptr: CUdeviceptr,
        o_ptr: CUdeviceptr,
        len: usize,
        is_silu: bool,
    ) -> Result<()> {
        self.invalidate_xq8_if(o_ptr);
        let mut ga = g_ptr;
        let mut ua = u_ptr;
        let mut oa = o_ptr;
        let mut len_u = len as u32;
        let mut mode_u = if is_silu { 1u32 } else { 0u32 };
        let mut params: [*mut c_void; 5] = [
            &mut ga as *mut _ as *mut c_void,
            &mut ua as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
            &mut mode_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_geglu,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(geglu_f32)",
            )
        }
    }

    /// RMSNorm on device buffers (`x_ptr == y_ptr` is safe in-place).
    pub(crate) fn rmsnorm(
        &mut self,
        x_ptr: CUdeviceptr,
        w_ptr: Option<CUdeviceptr>,
        y_ptr: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.invalidate_xq8_if(y_ptr);
        let mut xa = x_ptr;
        let mut wa = w_ptr.unwrap_or(0);
        let mut ya = y_ptr;
        let mut r_u = rows as u32;
        let mut d_u = dim as u32;
        let mut eps_f = eps;
        let mut ws_u = if w_ptr.is_some() { 1u32 } else { 0u32 };
        let mut params: [*mut c_void; 7] = [
            &mut xa as *mut _ as *mut c_void,
            &mut wa as *mut _ as *mut c_void,
            &mut ya as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
            &mut ws_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_rmsnorm,
                    r_u,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rmsnorm_f32)",
            )
        }
    }

    pub(crate) fn rope_inplace(
        &self,
        x_ptr: CUdeviceptr,
        inv_freq_ptr: CUdeviceptr,
        seq_len: usize,
        past_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let half = head_dim / 2;
        let total = (seq_len * num_heads * half) as u32;
        let mut xa = x_ptr;
        let mut fa = inv_freq_ptr;
        let mut sl_u = seq_len as u32;
        let mut pl_u = past_len as u32;
        let mut nh_u = num_heads as u32;
        let mut hd_u = head_dim as u32;
        let mut params: [*mut c_void; 6] = [
            &mut xa as *mut _ as *mut c_void,
            &mut fa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut pl_u as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut hd_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_rope_inplace,
                    total.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rope_inplace_f32)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention(
        &mut self,
        q_ptr: CUdeviceptr,
        k_cache_ptr: CUdeviceptr,
        v_cache_ptr: CUdeviceptr,
        vis_bids_ptr: Option<CUdeviceptr>,
        o_ptr: CUdeviceptr,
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
        self.gqa_attention_pos(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            vis_bids_ptr,
            false,
            o_ptr,
            seq_len,
            past_len,
            total_kv,
            None,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            kv_mode,
            kv_ring_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention_pos(
        &mut self,
        q_ptr: CUdeviceptr,
        k_cache_ptr: CUdeviceptr,
        v_cache_ptr: CUdeviceptr,
        vis_bids_ptr: Option<CUdeviceptr>,
        is_diffusion_canvas: bool,
        o_ptr: CUdeviceptr,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        d_pos_ptr: Option<CUdeviceptr>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        kv_mode: u32,
        kv_ring_cap: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(o_ptr);
        if head_dim > 512 {
            return Err(Error::Backend(format!(
                "gqa_attn_f32 requires head_dim <= 512, got {head_dim}"
            )));
        }
        // FlashDecoding Split-KV fast path for single-token causal/sliding decode.
        if seq_len == 1 && vis_bids_ptr.is_none() && !is_diffusion_canvas {
            let num_splits: usize = if d_pos_ptr.is_some() {
                // Fixed split count for CUDA Graph capture/replay (dynamic d_pos on GPU).
                if sliding_window.is_some_and(|w| w <= 512) {
                    8
                } else {
                    32
                }
            } else {
                let kv_len = match sliding_window {
                    Some(w) => (past_len + 1).min(total_kv).min(w),
                    None => (past_len + 1).min(total_kv),
                };
                if kv_len >= 128 {
                    (kv_len / 64).clamp(2, 64)
                } else {
                    1
                }
            };

            if num_splits > 1 {
                let split_bytes = num_heads * num_splits * (2 + head_dim) * 4;
                let mut sp_ptr = self.ensure_slot(SCRATCH_ATTN_SPLIT, split_bytes)?;
                let mut qa = q_ptr;
                let mut ka = k_cache_ptr;
                let mut va = v_cache_ptr;
                let mut pl_u = past_len as u32;
                let mut tkv_u = total_kv as u32;
                let mut dpos_a = d_pos_ptr.unwrap_or(0);
                let mut nh_u = num_heads as u32;
                let mut nkvh_u = num_kv_heads as u32;
                let mut hd_u = head_dim as u32;
                let mut sw_u = sliding_window.unwrap_or(0) as u32;
                let mut f16_u = kv_mode;
                let mut ring_u = kv_ring_cap as u32;
                let mut ns_u = num_splits as u32;
                let mut params1: [*mut c_void; 14] = [
                    &mut qa as *mut _ as *mut c_void,
                    &mut ka as *mut _ as *mut c_void,
                    &mut va as *mut _ as *mut c_void,
                    &mut sp_ptr as *mut _ as *mut c_void,
                    &mut pl_u as *mut _ as *mut c_void,
                    &mut tkv_u as *mut _ as *mut c_void,
                    &mut dpos_a as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut sw_u as *mut _ as *mut c_void,
                    &mut f16_u as *mut _ as *mut c_void,
                    &mut ring_u as *mut _ as *mut c_void,
                    &mut ns_u as *mut _ as *mut c_void,
                ];
                let (split_fn, split_name) = if kv_mode == 2 {
                    (
                        self.cu.fn_gqa_attn_split_q8_0,
                        "cuLaunchKernel(gqa_attn_split_q8_0)",
                    )
                } else {
                    (
                        self.cu.fn_gqa_attn_split,
                        "cuLaunchKernel(gqa_attn_split_f32)",
                    )
                };
                unsafe {
                    check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            split_fn,
                            ns_u,
                            nh_u,
                            1,
                            32,
                            4,
                            1,
                            0,
                            self.stream(),
                            params1.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        split_name,
                    )?;
                }
                let mut oa = o_ptr;
                let mut params2: [*mut c_void; 5] = [
                    &mut sp_ptr as *mut _ as *mut c_void,
                    &mut oa as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut ns_u as *mut _ as *mut c_void,
                ];
                return unsafe {
                    check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            self.cu.fn_gqa_attn_reduce,
                            nh_u,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            self.stream(),
                            params2.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel(gqa_attn_reduce_f32)",
                    )
                };
            }
        }

        let mut qa = q_ptr;
        let mut ka = k_cache_ptr;
        let mut va = v_cache_ptr;
        let mut ba = vis_bids_ptr.unwrap_or(0);
        let mut oa = o_ptr;
        let mut sl_u = seq_len as u32;
        let mut pl_u = past_len as u32;
        let mut tkv_u = total_kv as u32;
        let mut dpos_a = d_pos_ptr.unwrap_or(0);
        let mut nh_u = num_heads as u32;
        let mut nkvh_u = num_kv_heads as u32;
        let mut hd_u = head_dim as u32;
        let mut sw_u = sliding_window.unwrap_or(0) as u32;
        let mut hvb_u = if is_diffusion_canvas {
            2u32
        } else if vis_bids_ptr.is_some() {
            1u32
        } else {
            0u32
        };
        let mut f16_u = kv_mode;
        let mut ring_u = kv_ring_cap as u32;
        let mut params: [*mut c_void; 16] = [
            &mut qa as *mut _ as *mut c_void,
            &mut ka as *mut _ as *mut c_void,
            &mut va as *mut _ as *mut c_void,
            &mut ba as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut pl_u as *mut _ as *mut c_void,
            &mut tkv_u as *mut _ as *mut c_void,
            &mut dpos_a as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut nkvh_u as *mut _ as *mut c_void,
            &mut hd_u as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut hvb_u as *mut _ as *mut c_void,
            &mut f16_u as *mut _ as *mut c_void,
            &mut ring_u as *mut _ as *mut c_void,
        ];
        let (attn_fn, attn_name) = if kv_mode == 2 {
            (self.cu.fn_gqa_attn_q8_0, "cuLaunchKernel(gqa_attn_q8_0)")
        } else {
            (self.cu.fn_gqa_attn, "cuLaunchKernel(gqa_attn_f32)")
        };
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    attn_fn,
                    sl_u,
                    nh_u,
                    1,
                    32,
                    4,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                attn_name,
            )
        }
    }

    pub(crate) fn residual_add(
        &mut self,
        dst_ptr: CUdeviceptr,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        len: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(dst_ptr);
        let mut da = dst_ptr;
        let mut aa = a_ptr;
        let mut ba = b_ptr;
        let mut len_u = len as u32;
        let mut params: [*mut c_void; 4] = [
            &mut da as *mut _ as *mut c_void,
            &mut aa as *mut _ as *mut c_void,
            &mut ba as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_residual_add,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(residual_add_f32)",
            )
        }
    }

    pub(crate) fn scale_inplace(
        &mut self,
        x_ptr: CUdeviceptr,
        scale: f32,
        len: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(x_ptr);
        let mut xa = x_ptr;
        let mut s_f = scale;
        let mut len_u = len as u32;
        let mut params: [*mut c_void; 3] = [
            &mut xa as *mut _ as *mut c_void,
            &mut s_f as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_scale_inplace,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scale_inplace_f32)",
            )
        }
    }

    pub(crate) fn ple_combine(
        &mut self,
        normed_ptr: CUdeviceptr,
        token_ple_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        len: usize,
        scale: f32,
    ) -> Result<()> {
        self.invalidate_xq8_if(out_ptr);
        let mut na = normed_ptr;
        let mut ta = token_ple_ptr;
        let mut oa = out_ptr;
        let mut len_u = len as u32;
        let mut s_f = scale;
        let mut params: [*mut c_void; 5] = [
            &mut na as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
            &mut s_f as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_ple_combine,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(ple_combine_f32)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_gate_act_mul(
        &mut self,
        gate_ptr: CUdeviceptr,
        all_ple_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        seq_len: usize,
        num_layers: usize,
        layer_idx: usize,
        ple_dim: usize,
        is_silu: bool,
    ) -> Result<()> {
        self.invalidate_xq8_if(out_ptr);
        let total = (seq_len * ple_dim) as u32;
        let mut ga = gate_ptr;
        let mut pa = all_ple_ptr;
        let mut oa = out_ptr;
        let mut sl_u = seq_len as u32;
        let mut nl_u = num_layers as u32;
        let mut li_u = layer_idx as u32;
        let mut pd_u = ple_dim as u32;
        let mut mode_u = if is_silu { 1u32 } else { 0u32 };
        let mut params: [*mut c_void; 8] = [
            &mut ga as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut nl_u as *mut _ as *mut c_void,
            &mut li_u as *mut _ as *mut c_void,
            &mut pd_u as *mut _ as *mut c_void,
            &mut mode_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_ple_gate_act_mul,
                    total.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(ple_gate_act_mul_f32)",
            )
        }
    }

    pub(crate) fn moe_router_scale(
        &mut self,
        x_ptr: CUdeviceptr,
        scale_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        seq_len: usize,
        hidden: usize,
        root_inv: f32,
    ) -> Result<()> {
        self.invalidate_xq8_if(out_ptr);
        let total = (seq_len * hidden) as u32;
        let mut xa = x_ptr;
        let mut sa = scale_ptr;
        let mut oa = out_ptr;
        let mut sl_u = seq_len as u32;
        let mut h_u = hidden as u32;
        let mut ri_f = root_inv;
        let mut params: [*mut c_void; 6] = [
            &mut xa as *mut _ as *mut c_void,
            &mut sa as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut ri_f as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_moe_router_scale,
                    total.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(moe_router_scale_f32)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_topk_softmax(
        &self,
        scores_ptr: CUdeviceptr,
        per_expert_scale_ptr: CUdeviceptr,
        out_ids_ptr: CUdeviceptr,
        out_wts_ptr: CUdeviceptr,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<()> {
        if num_experts > 256 || top_k > 16 {
            return Err(Error::Backend(format!(
                "moe_topk_softmax_f32 supports num_experts<=256 & top_k<=16, got {num_experts}/{top_k}"
            )));
        }
        let mut sa = scores_ptr;
        let mut pes_a = per_expert_scale_ptr;
        let mut ia = out_ids_ptr;
        let mut wa = out_wts_ptr;
        let mut sl_u = seq_len as u32;
        let mut ne_u = num_experts as u32;
        let mut tk_u = top_k as u32;
        let mut params: [*mut c_void; 7] = [
            &mut sa as *mut _ as *mut c_void,
            &mut pes_a as *mut _ as *mut c_void,
            &mut ia as *mut _ as *mut c_void,
            &mut wa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut ne_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_moe_topk_softmax,
                    sl_u,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(moe_topk_softmax_f32)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_experts_batched(
        &mut self,
        x_ptr: CUdeviceptr,
        gu_buf: &CudaBuffer,
        gu_qtype: u32,
        gu_row_bytes: usize,
        gu_expert_stride: usize,
        dn_buf: &CudaBuffer,
        dn_qtype: u32,
        dn_row_bytes: usize,
        dn_expert_stride: usize,
        ids_ptr: CUdeviceptr,
        wts_ptr: CUdeviceptr,
        act_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
        hidden: usize,
        moe_inter: usize,
        is_silu: bool,
    ) -> Result<()> {
        let mut x_arg = x_ptr;
        let mut wgu_arg = gu_buf.ptr;
        let mut ids_arg = ids_ptr;
        let mut act_arg = act_ptr;
        let mut sl_u = seq_len as u32;
        let mut tk_u = top_k as u32;
        let mut mi_u = moe_inter as u32;
        let mut hid_u = hidden as u32;
        let mut gqt_u = gu_qtype;
        let mut grb_u = gu_row_bytes as u32;
        let mut gstride_u = gu_expert_stride as u64;
        let mut mode_u = if is_silu { 1u32 } else { 0u32 };
        self.invalidate_xq8_if(act_ptr);
        self.invalidate_xq8_if(out_ptr);

        // Grouped 8-token-per-tile dp4a fast path for `seq_len >= 2` (DiffusionGemma & long prefills):
        // groups `(token, slot)` pairs by expert ID on GPU so each expert's weights are loaded once
        // per 8 tokens instead of once per token (~8x less MoE VRAM bandwidth).
        let use_grouped_gu =
            seq_len >= 2 && num_experts <= 256 && self.supports_dp4a_qtype(gu_qtype, hidden);
        let use_grouped_dn =
            seq_len >= 2 && num_experts <= 256 && self.supports_dp4a_qtype(dn_qtype, moe_inter);
        let grouped_ptrs = if use_grouped_gu || use_grouped_dn {
            let total_pairs = seq_len * top_k;
            let max_tiles = num_experts + total_pairs / 8;
            let te_off = 0usize;
            let ts_off = te_off + max_tiles * 4;
            let tl_off = ts_off + max_tiles * 4;
            let st_off = tl_off + max_tiles * 4;
            let ss_off = st_off + total_pairs * 4;
            let sw_off = ss_off + total_pairs * 4;
            let nt_off = sw_off + total_pairs * 4;
            let total_bytes = nt_off + 16;
            let base = self.ensure_slot(SCRATCH_MOE_GROUP, total_bytes)?;
            let mut te_a = base + te_off as u64;
            let mut ts_a = base + ts_off as u64;
            let mut tl_a = base + tl_off as u64;
            let mut st_a = base + st_off as u64;
            let mut ss_a = base + ss_off as u64;
            let mut sw_a = base + sw_off as u64;
            let mut nt_a = base + nt_off as u64;
            let mut wts_g = wts_ptr;
            let mut ne_u = num_experts as u32;
            let mut pg: [*mut c_void; 12] = [
                &mut ids_arg as *mut _ as *mut c_void,
                &mut wts_g as *mut _ as *mut c_void,
                &mut te_a as *mut _ as *mut c_void,
                &mut ts_a as *mut _ as *mut c_void,
                &mut tl_a as *mut _ as *mut c_void,
                &mut st_a as *mut _ as *mut c_void,
                &mut ss_a as *mut _ as *mut c_void,
                &mut sw_a as *mut _ as *mut c_void,
                &mut nt_a as *mut _ as *mut c_void,
                &mut sl_u as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut ne_u as *mut _ as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_moe_group_tokens,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        self.stream(),
                        pg.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_group_tokens_by_expert)",
                )?;
            }
            Some((te_a, ts_a, tl_a, st_a, ss_a, sw_a, nt_a, max_tiles as u32))
        } else {
            None
        };

        if use_grouped_gu {
            let (mut te_a, mut ts_a, mut tl_a, mut st_a, mut ss_a, _, mut nt_a, max_tiles_u) =
                grouped_ptrs.unwrap();
            let mut xq_arg = self.ensure_xq8(x_ptr, seq_len * hidden)?;
            let mut p1: [*mut c_void; 16] = [
                &mut xq_arg as *mut _ as *mut c_void,
                &mut wgu_arg as *mut _ as *mut c_void,
                &mut te_a as *mut _ as *mut c_void,
                &mut ts_a as *mut _ as *mut c_void,
                &mut tl_a as *mut _ as *mut c_void,
                &mut st_a as *mut _ as *mut c_void,
                &mut ss_a as *mut _ as *mut c_void,
                &mut nt_a as *mut _ as *mut c_void,
                &mut act_arg as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut mi_u as *mut _ as *mut c_void,
                &mut hid_u as *mut _ as *mut c_void,
                &mut gqt_u as *mut _ as *mut c_void,
                &mut grb_u as *mut _ as *mut c_void,
                &mut gstride_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_moe_gate_up_geglu_dp4a_grouped,
                        mi_u.div_ceil(8),
                        max_tiles_u,
                        1,
                        32,
                        8,
                        1,
                        0,
                        self.stream(),
                        p1.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_gate_up_geglu_dp4a_grouped)",
                )?;
            }
        } else if seq_len == 1 && self.supports_dp4a_qtype(gu_qtype, hidden) {
            let mut xq_arg = self.ensure_xq8(x_ptr, hidden)?;
            let mut p1: [*mut c_void; 11] = [
                &mut xq_arg as *mut _ as *mut c_void,
                &mut wgu_arg as *mut _ as *mut c_void,
                &mut ids_arg as *mut _ as *mut c_void,
                &mut act_arg as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut mi_u as *mut _ as *mut c_void,
                &mut hid_u as *mut _ as *mut c_void,
                &mut gqt_u as *mut _ as *mut c_void,
                &mut grb_u as *mut _ as *mut c_void,
                &mut gstride_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_moe_gate_up_geglu_dp4a,
                        mi_u.div_ceil(4),
                        tk_u,
                        1,
                        32,
                        2,
                        1,
                        0,
                        self.stream(),
                        p1.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_gate_up_geglu_dp4a)",
                )?;
            }
        } else {
            let mut p1: [*mut c_void; 12] = [
                &mut x_arg as *mut _ as *mut c_void,
                &mut wgu_arg as *mut _ as *mut c_void,
                &mut ids_arg as *mut _ as *mut c_void,
                &mut act_arg as *mut _ as *mut c_void,
                &mut sl_u as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut mi_u as *mut _ as *mut c_void,
                &mut hid_u as *mut _ as *mut c_void,
                &mut gqt_u as *mut _ as *mut c_void,
                &mut grb_u as *mut _ as *mut c_void,
                &mut gstride_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            let gu_fn = if gu_qtype == 2 && hidden.is_multiple_of(32) {
                self.cu.fn_moe_gate_up_geglu_q4_0_smem
            } else {
                self.cu.fn_moe_gate_up_geglu
            };
            unsafe {
                check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        gu_fn,
                        mi_u.div_ceil(4),
                        tk_u,
                        sl_u,
                        32,
                        4,
                        1,
                        0,
                        self.stream(),
                        p1.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_gate_up_geglu)",
                )?;
            }
        }

        let mut act_in_arg = act_ptr;
        let mut wdn_arg = dn_buf.ptr;
        let mut wts_arg = wts_ptr;
        let mut out_arg = out_ptr;
        let mut dqt_u = dn_qtype;
        let mut drb_u = dn_row_bytes as u32;
        let mut dstride_u = dn_expert_stride as u64;

        if use_grouped_dn {
            let (mut te_a, mut ts_a, mut tl_a, mut st_a, mut ss_a, mut sw_a, mut nt_a, max_tiles_u) =
                grouped_ptrs.unwrap();
            let mut n_out_u = (seq_len * hidden) as u32;
            let mut pz: [*mut c_void; 2] = [
                &mut out_arg as *mut _ as *mut c_void,
                &mut n_out_u as *mut _ as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_zero_f32,
                        n_out_u.div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        self.stream(),
                        pz.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(zero_f32)",
                )?;
            }
            let mut act_q_arg = self.ensure_xq8(act_ptr, seq_len * top_k * moe_inter)?;
            let mut p2: [*mut c_void; 16] = [
                &mut act_q_arg as *mut _ as *mut c_void,
                &mut wdn_arg as *mut _ as *mut c_void,
                &mut te_a as *mut _ as *mut c_void,
                &mut ts_a as *mut _ as *mut c_void,
                &mut tl_a as *mut _ as *mut c_void,
                &mut st_a as *mut _ as *mut c_void,
                &mut ss_a as *mut _ as *mut c_void,
                &mut sw_a as *mut _ as *mut c_void,
                &mut nt_a as *mut _ as *mut c_void,
                &mut out_arg as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut mi_u as *mut _ as *mut c_void,
                &mut hid_u as *mut _ as *mut c_void,
                &mut dqt_u as *mut _ as *mut c_void,
                &mut drb_u as *mut _ as *mut c_void,
                &mut dstride_u as *mut _ as *mut c_void,
            ];
            unsafe {
                return check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_moe_down_reduce_dp4a_grouped,
                        hid_u.div_ceil(8),
                        max_tiles_u,
                        1,
                        32,
                        8,
                        1,
                        0,
                        self.stream(),
                        p2.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_down_reduce_dp4a_grouped)",
                );
            }
        }

        if seq_len == 1 && self.supports_dp4a_qtype(dn_qtype, moe_inter) {
            let mut act_q_arg = self.ensure_xq8(act_ptr, top_k * moe_inter)?;
            let mut p2: [*mut c_void; 11] = [
                &mut act_q_arg as *mut _ as *mut c_void,
                &mut wdn_arg as *mut _ as *mut c_void,
                &mut ids_arg as *mut _ as *mut c_void,
                &mut wts_arg as *mut _ as *mut c_void,
                &mut out_arg as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut hid_u as *mut _ as *mut c_void,
                &mut mi_u as *mut _ as *mut c_void,
                &mut dqt_u as *mut _ as *mut c_void,
                &mut drb_u as *mut _ as *mut c_void,
                &mut dstride_u as *mut _ as *mut c_void,
            ];
            unsafe {
                return check_cu(
                    (self.cu.fns.cuLaunchKernel)(
                        self.cu.fn_moe_down_reduce_dp4a,
                        hid_u.div_ceil(8),
                        1,
                        1,
                        32,
                        2,
                        1,
                        0,
                        self.stream(),
                        p2.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(moe_down_reduce_dp4a)",
                );
            }
        }

        let mut p2: [*mut c_void; 12] = [
            &mut act_in_arg as *mut _ as *mut c_void,
            &mut wdn_arg as *mut _ as *mut c_void,
            &mut ids_arg as *mut _ as *mut c_void,
            &mut wts_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
            &mut hid_u as *mut _ as *mut c_void,
            &mut mi_u as *mut _ as *mut c_void,
            &mut dqt_u as *mut _ as *mut c_void,
            &mut drb_u as *mut _ as *mut c_void,
            &mut dstride_u as *mut _ as *mut c_void,
        ];
        let dn_fn = if dn_qtype == 2 && moe_inter.is_multiple_of(32) {
            self.cu.fn_moe_down_reduce_q4_0_smem
        } else {
            self.cu.fn_moe_down_reduce
        };
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    dn_fn,
                    hid_u.div_ceil(4),
                    sl_u,
                    1,
                    32,
                    4,
                    1,
                    0,
                    self.stream(),
                    p2.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(moe_down_reduce)",
            )
        }
    }

    pub(crate) fn softcap_inplace(
        &self,
        logits_ptr: CUdeviceptr,
        len: usize,
        cap: f32,
    ) -> Result<()> {
        let mut la = logits_ptr;
        let mut len_u = len as u32;
        let mut cap_f = cap;
        let mut params: [*mut c_void; 3] = [
            &mut la as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
            &mut cap_f as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_softcap_inplace,
                    len_u.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(softcap_inplace_f32)",
            )
        }
    }

    pub(crate) fn argmax_u32(&mut self, logits_ptr: CUdeviceptr, len: usize) -> Result<u32> {
        let n_blocks = len.div_ceil(1024).clamp(1, 128);
        let tmp_ptr = self.ensure_slot(SCRATCH_ARGMAX_TMP, n_blocks * 8)?;
        let out_ptr = self.ensure_slot(SCRATCH_ARGMAX_OUT, 16)?;
        self.argmax_launch_only(logits_ptr, len, tmp_ptr, out_ptr)?;
        self.dtoh_u32_scalar(out_ptr)
    }

    pub(crate) fn argmax_launch_only(
        &self,
        logits_ptr: CUdeviceptr,
        len: usize,
        tmp_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
    ) -> Result<()> {
        let n_blocks = (len.div_ceil(1024)).clamp(1, 128) as u32;
        let vals_ptr = tmp_ptr;
        let idxs_ptr = tmp_ptr + (n_blocks as u64) * 4;
        let mut la = logits_ptr;
        let mut va = vals_ptr;
        let mut ia = idxs_ptr;
        let mut len_u = len as u32;
        let mut p1: [*mut c_void; 4] = [
            &mut la as *mut _ as *mut c_void,
            &mut va as *mut _ as *mut c_void,
            &mut ia as *mut _ as *mut c_void,
            &mut len_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_argmax_stage1,
                    n_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream(),
                    p1.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(argmax_stage1_f32)",
            )?;

            let mut oa = out_ptr;
            let mut nb_u = n_blocks;
            let mut p2: [*mut c_void; 4] = [
                &mut va as *mut _ as *mut c_void,
                &mut ia as *mut _ as *mut c_void,
                &mut oa as *mut _ as *mut c_void,
                &mut nb_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_argmax_stage2,
                    1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    p2.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(argmax_stage2_f32)",
            )
        }
    }

    pub(crate) fn concat_two(
        &mut self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        seq_len: usize,
        dim: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(out_ptr);
        let total = (seq_len * dim) as u32;
        let mut aa = a_ptr;
        let mut ba = b_ptr;
        let mut oa = out_ptr;
        let mut sl_u = seq_len as u32;
        let mut d_u = dim as u32;
        let mut params: [*mut c_void; 5] = [
            &mut aa as *mut _ as *mut c_void,
            &mut ba as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut sl_u as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_concat_two,
                    total.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(concat_two_f32)",
            )
        }
    }

    /// GPU-resident DiffusionGemma step sampler over `[canvas_len, vocab]` logits in VRAM.
    /// Returns `(argmax, sampled, entropies, sparse_top_probs)` with ~135 KB total PCIe transfer
    /// instead of copying 268 MB of raw logits back to host.
    #[allow(clippy::type_complexity)]
    pub(crate) fn diffusion_step_sample(
        &mut self,
        logits_ptr: CUdeviceptr,
        u_rand: &[f32],
        canvas_len: usize,
        vocab: usize,
        inv_temp: f32,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<Vec<(u32, f32)>>)> {
        const TOP_K: usize = 64;
        let u_bytes = canvas_len * 4;
        let argmax_off = u_bytes;
        let sampled_off = argmax_off + canvas_len * 4;
        let entropy_off = sampled_off + canvas_len * 4;
        let counts_off = entropy_off + canvas_len * 4;
        let top_ids_off = counts_off + canvas_len * 4;
        let top_probs_off = top_ids_off + canvas_len * TOP_K * 4;
        let total_bytes = top_probs_off + canvas_len * TOP_K * 4;

        let base_ptr = self.ensure_slot(SCRATCH_DIFF_IO, total_bytes)?;
        self.htod_f32(base_ptr, u_rand)?;

        let mut logits_a = logits_ptr;
        let mut urand_a = base_ptr;
        let mut argmax_a = base_ptr + argmax_off as u64;
        let mut sampled_a = base_ptr + sampled_off as u64;
        let mut entropy_a = base_ptr + entropy_off as u64;
        let mut top_ids_a = base_ptr + top_ids_off as u64;
        let mut top_probs_a = base_ptr + top_probs_off as u64;
        let mut counts_a = base_ptr + counts_off as u64;
        let mut vocab_u = vocab as u32;
        let mut inv_t = inv_temp;

        let mut params: [*mut c_void; 10] = [
            &mut logits_a as *mut _ as *mut c_void,
            &mut urand_a as *mut _ as *mut c_void,
            &mut argmax_a as *mut _ as *mut c_void,
            &mut sampled_a as *mut _ as *mut c_void,
            &mut entropy_a as *mut _ as *mut c_void,
            &mut top_ids_a as *mut _ as *mut c_void,
            &mut top_probs_a as *mut _ as *mut c_void,
            &mut counts_a as *mut _ as *mut c_void,
            &mut vocab_u as *mut _ as *mut c_void,
            &mut inv_t as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_diffusion_step_sample,
                    canvas_len as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(diffusion_step_sample_f32)",
            )?;
        }

        // Single synchronous DtoH of all output arrays (135 KB for canvas_len=256)
        let out_words = (total_bytes - argmax_off) / 4;
        let mut raw = vec![0u32; out_words];
        unsafe {
            check_cu(
                (self.cu.fns.cuStreamSynchronize)(self.stream()),
                "cuStreamSynchronize(diffusion_step_sample)",
            )?;
            check_cu(
                (self.cu.fns.cuMemcpyDtoH_v2)(
                    raw.as_mut_ptr() as *mut c_void,
                    argmax_a,
                    out_words * 4,
                ),
                "cuMemcpyDtoH_v2(diffusion_step_sample)",
            )?;
        }

        let argmax = raw[0..canvas_len].to_vec();
        let sampled = raw[canvas_len..2 * canvas_len].to_vec();
        let entropies: Vec<f32> = raw[2 * canvas_len..3 * canvas_len]
            .iter()
            .map(|&bits| f32::from_bits(bits))
            .collect();
        let counts = &raw[3 * canvas_len..4 * canvas_len];
        let ids_base = 4 * canvas_len;
        let probs_base = ids_base + canvas_len * TOP_K;
        let mut sparse_probs = Vec::with_capacity(canvas_len);
        for pos in 0..canvas_len {
            let cnt = (counts[pos] as usize).min(TOP_K);
            let mut v = Vec::with_capacity(cnt);
            for k in 0..cnt {
                let id = raw[ids_base + pos * TOP_K + k];
                let p = f32::from_bits(raw[probs_base + pos * TOP_K + k]);
                v.push((id, p));
            }
            sparse_probs.push(v);
        }
        Ok((argmax, sampled, entropies, sparse_probs))
    }
}
