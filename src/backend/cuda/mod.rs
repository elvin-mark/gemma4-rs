//! Zero-dependency NVIDIA CUDA compute backend via dynamic `libcuda.so.1` + `libnvrtc.so` loading.
//!
//! Works out of the box on Google Colab (T4, L4, A100, H100) and any Linux NVIDIA GPU with
//! zero build-time `nvcc` requirement and zero external crates:
//! - Compiles embedded CUDA C kernels at startup for the GPU's exact `compute_XX` architecture via NVRTC.
//! - Stores weights directly in GPU VRAM (`cuMemAlloc_v2`) in compressed GGML quantized formats
//!   (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`).
//! - Vectorized `float4` + 2-row-per-warp `Q4_0`/`Q8_0` GEMV, fused `gate+up+GeGLU` dense MLP,
//!   batched on-GPU MoE routing + expert execution, FlashDecoding 4-warp split-KV GQA attention,
//!   on-GPU RoPE/RMSNorm/PLE/softcap/argmax, and GPU-resident KV cache for zero-PCIe-bounce decode.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::error::{Error, Result};

mod ffi;

pub(crate) use ffi::CUdeviceptr;
use ffi::*;
pub use ffi::{CudaBuffer, CudaGraphExec, CudaWeightDesc};

struct CudaScratch {
    slots: [Option<CudaBuffer>; NUM_SCRATCH_SLOTS],
    pinned: Option<CudaPinnedStaging>,
    /// Monotonically incremented whenever any scratch slot is allocated or reallocated,
    /// so cached CUDA Graphs can detect stale device pointers and re-capture safely.
    generation: u64,
}

impl CudaScratch {
    fn new(pinned: Option<CudaPinnedStaging>) -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            pinned,
            generation: 0,
        }
    }
}

/// Scratch slot indices for zero-allocation GPU-resident decoder & MTP forward passes.
pub(crate) const SCRATCH_H: usize = 0;
pub(crate) const SCRATCH_NORMED: usize = 1;
pub(crate) const SCRATCH_TMP: usize = 2;
pub(crate) const SCRATCH_Q: usize = 3;
pub(crate) const SCRATCH_K: usize = 4;
pub(crate) const SCRATCH_V: usize = 5;
pub(crate) const SCRATCH_ATTN_OUT: usize = 6;
pub(crate) const SCRATCH_MLP_ACT: usize = 7;
pub(crate) const SCRATCH_MLP_UP: usize = 8;
pub(crate) const SCRATCH_FF_OUT: usize = 9;
pub(crate) const SCRATCH_MOE_H1: usize = 10;
pub(crate) const SCRATCH_MOE_X2: usize = 11;
pub(crate) const SCRATCH_MOE_SCORES: usize = 12;
pub(crate) const SCRATCH_MOE_META: usize = 13;
pub(crate) const SCRATCH_PLE_ALL: usize = 14;
pub(crate) const SCRATCH_PLE_TOK: usize = 15;
pub(crate) const SCRATCH_VIS_BIDS: usize = 16;
pub(crate) const SCRATCH_LOGITS: usize = 17;
pub(crate) const SCRATCH_ARGMAX_TMP: usize = 18;
pub(crate) const SCRATCH_ARGMAX_OUT: usize = 19;
pub(crate) const SCRATCH_XQ8: usize = 20;
pub(crate) const SCRATCH_STEP_POS: usize = 21;
pub(crate) const SCRATCH_ATTN_SPLIT: usize = 22;

pub struct CudaBackend {
    fns: CudaFns,
    handle: Arc<CudaContextHandle>,
    device_name: String,
    has_dp4a: bool,
    fn_matmul: CUfunction,
    fn_matvec: CUfunction,
    fn_matvec_quant: CUfunction,
    fn_matvec_quant_2row: CUfunction,
    fn_matvec_q4_0_smem: CUfunction,
    fn_matvec_q8_0_smem: CUfunction,
    fn_matvec_q4_0_smem_batch: CUfunction,
    fn_matvec_q8_0_smem_batch: CUfunction,
    fn_matvec_bf16_vec: CUfunction,
    fn_matvec_f16_vec: CUfunction,
    fn_quantize_q8_1: CUfunction,
    fn_matvec_q8_1_dp4a_1row: CUfunction,
    fn_matvec_q8_1_dp4a_4row: CUfunction,
    fn_mlp_gate_up_geglu: CUfunction,
    fn_mlp_gate_up_geglu_q4_0_smem: CUfunction,
    fn_mlp_gate_up_geglu_q4_0_smem_batch: CUfunction,
    fn_mlp_gate_up_geglu_dp4a: CUfunction,
    fn_rmsnorm: CUfunction,
    fn_rmsnorm_residual_add: CUfunction,
    fn_rmsnorm_rope_kv: CUfunction,
    fn_geglu: CUfunction,
    fn_vision_attn: CUfunction,
    fn_moe_gate_up_geglu: CUfunction,
    fn_moe_gate_up_geglu_q4_0_smem: CUfunction,
    fn_moe_gate_up_geglu_dp4a: CUfunction,
    fn_moe_down_reduce: CUfunction,
    fn_moe_down_reduce_q4_0_smem: CUfunction,
    fn_moe_down_reduce_dp4a: CUfunction,
    fn_rope_inplace: CUfunction,
    fn_gqa_attn: CUfunction,
    fn_gqa_attn_split: CUfunction,
    fn_gqa_attn_reduce: CUfunction,
    fn_residual_add: CUfunction,
    fn_scale_inplace: CUfunction,
    fn_ple_combine: CUfunction,
    fn_ple_gate_act_mul: CUfunction,
    fn_moe_router_scale: CUfunction,
    fn_moe_topk_softmax: CUfunction,
    fn_softcap_inplace: CUfunction,
    fn_argmax_stage1: CUfunction,
    fn_argmax_stage2: CUfunction,
    fn_concat_two: CUfunction,
    lock: Mutex<CudaScratch>,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

/// Exclusive GPU execution session holding the scratch workspace lock with the CUDA context
/// already bound once — enables chaining hundreds of zero-sync device-to-device kernels.
pub(crate) struct CudaSession<'a> {
    cu: &'a CudaBackend,
    scratch: MutexGuard<'a, CudaScratch>,
    /// Tracks the device pointer & length currently quantized into `SCRATCH_XQ8`
    /// so back-to-back projections sharing the same input (e.g. Q/K/V) skip re-quantization.
    xq8_src_ptr: CUdeviceptr,
    xq8_src_k: usize,
    /// True while stream capture is active; prevents illegal `cuMemAlloc_v2` calls during capture.
    capturing: bool,
}

impl<'a> CudaSession<'a> {
    #[inline]
    fn stream(&self) -> CUstream {
        self.cu.handle.stream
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
        Ok((slot.as_ref().unwrap().ptr, realloc))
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
        out_is_f16: bool,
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
        let mut f16_u = if out_is_f16 { 1u32 } else { 0u32 };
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
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_rmsnorm_rope_kv,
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
                "cuLaunchKernel(rmsnorm_rope_kv_f32)",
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
        kv_is_f16: bool,
        kv_ring_cap: usize,
    ) -> Result<()> {
        self.gqa_attention_pos(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            vis_bids_ptr,
            o_ptr,
            seq_len,
            past_len,
            total_kv,
            None,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            kv_is_f16,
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
        o_ptr: CUdeviceptr,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        d_pos_ptr: Option<CUdeviceptr>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        kv_is_f16: bool,
        kv_ring_cap: usize,
    ) -> Result<()> {
        self.invalidate_xq8_if(o_ptr);
        if head_dim > 512 {
            return Err(Error::Backend(format!(
                "gqa_attn_f32 requires head_dim <= 512, got {head_dim}"
            )));
        }
        // FlashDecoding Split-KV fast path for single-token causal/sliding decode.
        if seq_len == 1 && vis_bids_ptr.is_none() {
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
                let mut f16_u = if kv_is_f16 { 1u32 } else { 0u32 };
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
                unsafe {
                    check_cu(
                        (self.cu.fns.cuLaunchKernel)(
                            self.cu.fn_gqa_attn_split,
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
                        "cuLaunchKernel(gqa_attn_split_f32)",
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
        let mut hvb_u = if vis_bids_ptr.is_some() { 1u32 } else { 0u32 };
        let mut f16_u = if kv_is_f16 { 1u32 } else { 0u32 };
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
        unsafe {
            check_cu(
                (self.cu.fns.cuLaunchKernel)(
                    self.cu.fn_gqa_attn,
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
                "cuLaunchKernel(gqa_attn_f32)",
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

        if seq_len == 1 && self.supports_dp4a_qtype(gu_qtype, hidden) {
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
}

impl CudaBackend {
    pub fn new() -> Result<Self> {
        unsafe {
            let fns = CudaFns::load()?;
            let nvrtc = NvrtcFns::load()?;

            check_cu((fns.cuInit)(0), "cuInit")?;
            let mut count: c_int = 0;
            check_cu((fns.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            if count <= 0 {
                return Err(Error::Backend("no CUDA devices found".into()));
            }

            let mut dev: CUdevice = 0;
            check_cu((fns.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;

            let mut name_buf = [0 as c_char; 256];
            check_cu(
                (fns.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, dev),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut cc_major: c_int = 7;
            let mut cc_minor: c_int = 5;
            let _ = (fns.cuDeviceGetAttribute)(
                &mut cc_major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            );
            let _ = (fns.cuDeviceGetAttribute)(
                &mut cc_minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            );

            let mut ctx: CUcontext = ptr::null_mut();
            check_cu((fns.cuCtxCreate_v2)(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            let mut stream: CUstream = ptr::null_mut();
            check_cu((fns.cuStreamCreate)(&mut stream, 0), "cuStreamCreate")?;

            let ptx = compile_cuda_ptx(&nvrtc, cc_major, cc_minor)?;
            let mut module: CUmodule = ptr::null_mut();
            check_cu(
                (fns.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;

            let get_fn = |name: &str| -> Result<CUfunction> {
                let cs = CString::new(name).unwrap();
                let mut f: CUfunction = ptr::null_mut();
                check_cu((fns.cuModuleGetFunction)(&mut f, module, cs.as_ptr()), name)?;
                Ok(f)
            };

            let fn_matmul = get_fn("matmul_f32")?;
            let fn_matvec = get_fn("matvec_f32")?;
            let fn_matvec_quant = get_fn("matvec_quant")?;
            let fn_matvec_quant_2row = get_fn("matvec_quant_2row")?;
            let fn_matvec_q4_0_smem = get_fn("matvec_q4_0_smem")?;
            let fn_matvec_q8_0_smem = get_fn("matvec_q8_0_smem")?;
            let fn_matvec_q4_0_smem_batch = get_fn("matvec_q4_0_smem_batch")?;
            let fn_matvec_q8_0_smem_batch = get_fn("matvec_q8_0_smem_batch")?;
            let fn_matvec_bf16_vec = get_fn("matvec_bf16_vec")?;
            let fn_matvec_f16_vec = get_fn("matvec_f16_vec")?;
            let fn_quantize_q8_1 = get_fn("quantize_q8_1_f32")?;
            let fn_matvec_q8_1_dp4a_1row = get_fn("matvec_q8_1_dp4a_1row")?;
            let fn_matvec_q8_1_dp4a_4row = get_fn("matvec_q8_1_dp4a_4row")?;
            let fn_mlp_gate_up_geglu = get_fn("mlp_gate_up_geglu")?;
            let fn_mlp_gate_up_geglu_q4_0_smem = get_fn("mlp_gate_up_geglu_q4_0_smem")?;
            let fn_mlp_gate_up_geglu_q4_0_smem_batch = get_fn("mlp_gate_up_geglu_q4_0_smem_batch")?;
            let fn_mlp_gate_up_geglu_dp4a = get_fn("mlp_gate_up_geglu_dp4a")?;
            let fn_rmsnorm = get_fn("rmsnorm_f32")?;
            let fn_rmsnorm_residual_add = get_fn("rmsnorm_residual_add_f32")?;
            let fn_rmsnorm_rope_kv = get_fn("rmsnorm_rope_kv_f32")?;
            let fn_geglu = get_fn("geglu_f32")?;
            let fn_vision_attn = get_fn("vision_attn_f32")?;
            let fn_moe_gate_up_geglu = get_fn("moe_gate_up_geglu_quant")?;
            let fn_moe_gate_up_geglu_q4_0_smem = get_fn("moe_gate_up_geglu_q4_0_smem")?;
            let fn_moe_gate_up_geglu_dp4a = get_fn("moe_gate_up_geglu_dp4a")?;
            let fn_moe_down_reduce = get_fn("moe_down_reduce_quant")?;
            let fn_moe_down_reduce_q4_0_smem = get_fn("moe_down_reduce_q4_0_smem")?;
            let fn_moe_down_reduce_dp4a = get_fn("moe_down_reduce_dp4a")?;
            let fn_rope_inplace = get_fn("rope_inplace_f32")?;
            let fn_gqa_attn = get_fn("gqa_attn_f32")?;
            let fn_gqa_attn_split = get_fn("gqa_attn_split_f32")?;
            let fn_gqa_attn_reduce = get_fn("gqa_attn_reduce_f32")?;
            let fn_residual_add = get_fn("residual_add_f32")?;
            let fn_scale_inplace = get_fn("scale_inplace_f32")?;
            let fn_ple_combine = get_fn("ple_combine_f32")?;
            let fn_ple_gate_act_mul = get_fn("ple_gate_act_mul_f32")?;
            let fn_moe_router_scale = get_fn("moe_router_scale_f32")?;
            let fn_moe_topk_softmax = get_fn("moe_topk_softmax_f32")?;
            let fn_softcap_inplace = get_fn("softcap_inplace_f32")?;
            let fn_argmax_stage1 = get_fn("argmax_stage1_f32")?;
            let fn_argmax_stage2 = get_fn("argmax_stage2_f32")?;
            let fn_concat_two = get_fn("concat_two_f32")?;

            let handle = Arc::new(CudaContextHandle {
                ctx,
                module,
                stream,
                set_ctx_fn: fns.cuCtxSetCurrent,
                free_fn: fns.cuMemFree_v2,
                destroy_stream_fn: fns.cuStreamDestroy_v2,
                unload_module_fn: fns.cuModuleUnload,
                destroy_ctx_fn: fns.cuCtxDestroy_v2,
            });

            let pinned = if let (Some(alloc_fn), Some(free_fn)) =
                (fns.cuMemHostAlloc, fns.cuMemFreeHost)
            {
                let mut hptr: *mut c_void = ptr::null_mut();
                if (alloc_fn)(&mut hptr, PINNED_STAGING_BYTES, 0) == CUDA_SUCCESS && !hptr.is_null()
                {
                    Some(CudaPinnedStaging {
                        handle: Arc::clone(&handle),
                        ptr: hptr as *mut u8,
                        free_fn,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            Ok(Self {
                fns,
                handle,
                device_name: format!("{device_name} sm_{cc_major}{cc_minor}"),
                has_dp4a: cc_major > 6 || (cc_major == 6 && cc_minor >= 1),
                fn_matmul,
                fn_matvec,
                fn_matvec_quant,
                fn_matvec_quant_2row,
                fn_matvec_q4_0_smem,
                fn_matvec_q8_0_smem,
                fn_matvec_q4_0_smem_batch,
                fn_matvec_q8_0_smem_batch,
                fn_matvec_bf16_vec,
                fn_matvec_f16_vec,
                fn_quantize_q8_1,
                fn_matvec_q8_1_dp4a_1row,
                fn_matvec_q8_1_dp4a_4row,
                fn_mlp_gate_up_geglu,
                fn_mlp_gate_up_geglu_q4_0_smem,
                fn_mlp_gate_up_geglu_q4_0_smem_batch,
                fn_mlp_gate_up_geglu_dp4a,
                fn_rmsnorm,
                fn_rmsnorm_residual_add,
                fn_rmsnorm_rope_kv,
                fn_geglu,
                fn_vision_attn,
                fn_moe_gate_up_geglu,
                fn_moe_gate_up_geglu_q4_0_smem,
                fn_moe_gate_up_geglu_dp4a,
                fn_moe_down_reduce,
                fn_moe_down_reduce_q4_0_smem,
                fn_moe_down_reduce_dp4a,
                fn_rope_inplace,
                fn_gqa_attn,
                fn_gqa_attn_split,
                fn_gqa_attn_reduce,
                fn_residual_add,
                fn_scale_inplace,
                fn_ple_combine,
                fn_ple_gate_act_mul,
                fn_moe_router_scale,
                fn_moe_topk_softmax,
                fn_softcap_inplace,
                fn_argmax_stage1,
                fn_argmax_stage2,
                fn_concat_two,
                lock: Mutex::new(CudaScratch::new(pinned)),
            })
        }
    }

    pub fn supports_graphs(&self) -> bool {
        self.fns.cuStreamBeginCapture_v2.is_some()
            && self.fns.cuStreamEndCapture.is_some()
            && self.fns.cuGraphInstantiate_v2.is_some()
            && self.fns.cuGraphLaunch.is_some()
            && self.fns.cuGraphDestroy.is_some()
            && self.fns.cuGraphExecDestroy.is_some()
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub(crate) fn begin_session(&self) -> Result<CudaSession<'_>> {
        let scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu(
                (self.fns.cuCtxSetCurrent)(self.handle.ctx),
                "cuCtxSetCurrent",
            )?;
        }
        Ok(CudaSession {
            cu: self,
            scratch,
            xq8_src_ptr: 0,
            xq8_src_k: 0,
            capturing: false,
        })
    }

    pub fn create_buffer_bytes(&self, raw: &[u8]) -> Result<CudaBuffer> {
        let bytes = raw.len().max(64).div_ceil(4) * 4;
        unsafe {
            check_cu(
                (self.fns.cuCtxSetCurrent)(self.handle.ctx),
                "cuCtxSetCurrent",
            )?;
            let mut dptr: CUdeviceptr = 0;
            check_cu(
                (self.fns.cuMemAlloc_v2)(&mut dptr, bytes),
                &format!("cuMemAlloc_v2({:.2} MB)", bytes as f64 / (1024.0 * 1024.0)),
            )?;
            let buf = CudaBuffer {
                handle: Arc::clone(&self.handle),
                ptr: dptr,
                capacity_bytes: bytes,
            };
            if !raw.is_empty() {
                check_cu(
                    (self.fns.cuMemcpyHtoD_v2)(buf.ptr, raw.as_ptr() as *const c_void, raw.len()),
                    "cuMemcpyHtoD_v2",
                )?;
            }
            Ok(buf)
        }
    }

    pub fn create_buffer_f32(&self, data: &[f32]) -> Result<CudaBuffer> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.create_buffer_bytes(bytes)
    }

    fn ensure_scratch(
        &self,
        slot: &mut Option<CudaBuffer>,
        need_bytes: usize,
    ) -> Result<(CUdeviceptr, bool)> {
        let realloc = match slot {
            Some(b) => b.capacity_bytes < need_bytes,
            None => true,
        };
        if realloc {
            let cap = need_bytes.max(256).next_power_of_two();
            unsafe {
                let mut dptr: CUdeviceptr = 0;
                check_cu((self.fns.cuMemAlloc_v2)(&mut dptr, cap), "cuMemAlloc_v2")?;
                *slot = Some(CudaBuffer {
                    handle: Arc::clone(&self.handle),
                    ptr: dptr,
                    capacity_bytes: cap,
                });
            }
        }
        Ok((slot.as_ref().unwrap().ptr, realloc))
    }

    /// Internal device-to-device linear launch (no host sync/copy).
    unsafe fn launch_linear_dev(
        &self,
        x_ptr: CUdeviceptr,
        w: CudaWeightDesc<'_>,
        y_ptr: CUdeviceptr,
        m: usize,
    ) -> Result<()> {
        let mut a_arg = x_ptr;
        let mut w_arg = w.buf.ptr + w.byte_offset as u64;
        let mut c_arg = y_ptr;
        let mut m_u = m as u32;
        let mut n_u = w.out_features as u32;
        let mut k_u = w.in_features as u32;

        if let Some((qtype_id, row_bytes)) = w.quant {
            validate_cuda_qtype(qtype_id)?;
            let mut qt_u = qtype_id;
            let mut rb_u = row_bytes as u32;
            // 128-bit coalesced SMEM-staged exact-f32 GEMV for single-token Q4_0 / Q8_0
            if m == 1 && (qtype_id == 2 || qtype_id == 8) && w.in_features.is_multiple_of(32) {
                let mut params: [*mut c_void; 6] = [
                    &mut a_arg as *mut _ as *mut c_void,
                    &mut w_arg as *mut _ as *mut c_void,
                    &mut c_arg as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                ];
                let func = if qtype_id == 2 {
                    self.fn_matvec_q4_0_smem
                } else {
                    self.fn_matvec_q8_0_smem
                };
                return check_cu(
                    (self.fns.cuLaunchKernel)(
                        func,
                        n_u.div_ceil(4),
                        1,
                        1,
                        32,
                        4,
                        1,
                        0,
                        self.handle.stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(matvec_smem)",
                );
            }
            // Tiled weight-reusing GEMM for any batch `m >= 2` (8x less VRAM traffic on prefill & MTP!):
            // processes 8 tokens per blockIdx.y tile, loading each Q4_0/Q8_0 weight row ONCE per tile.
            if m >= 2 && (qtype_id == 2 || qtype_id == 8) && w.in_features.is_multiple_of(32) {
                let mut params: [*mut c_void; 7] = [
                    &mut a_arg as *mut _ as *mut c_void,
                    &mut w_arg as *mut _ as *mut c_void,
                    &mut c_arg as *mut _ as *mut c_void,
                    &mut m_u as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                ];
                let func = if qtype_id == 2 {
                    self.fn_matvec_q4_0_smem_batch
                } else {
                    self.fn_matvec_q8_0_smem_batch
                };
                return check_cu(
                    (self.fns.cuLaunchKernel)(
                        func,
                        n_u.div_ceil(4),
                        m_u.div_ceil(8),
                        1,
                        32,
                        4,
                        1,
                        0,
                        self.handle.stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(matvec_smem_batch)",
                );
            }
            // 128-bit coalesced uint4 BF16 / F16 GEMV (e.g. 55 MB per_layer_model_proj on E4B, F16 GGUFs)
            if m == 1
                && (qtype_id == 30 || qtype_id == 1)
                && w.in_features.is_multiple_of(8)
                && (w_arg & 15) == 0
                && (a_arg & 15) == 0
            {
                let mut params: [*mut c_void; 5] = [
                    &mut a_arg as *mut _ as *mut c_void,
                    &mut w_arg as *mut _ as *mut c_void,
                    &mut c_arg as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                ];
                let func = if qtype_id == 30 {
                    self.fn_matvec_bf16_vec
                } else {
                    self.fn_matvec_f16_vec
                };
                return check_cu(
                    (self.fns.cuLaunchKernel)(
                        func,
                        n_u.div_ceil(4),
                        1,
                        1,
                        32,
                        4,
                        1,
                        0,
                        self.handle.stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(matvec_f16_bf16_vec)",
                );
            }
            // 2-row-per-warp fallback for unaligned Q4_0 / Q8_0
            if m == 1 && n_u >= 1024 && (qtype_id == 2 || qtype_id == 8) {
                let mut params: [*mut c_void; 7] = [
                    &mut a_arg as *mut _ as *mut c_void,
                    &mut w_arg as *mut _ as *mut c_void,
                    &mut c_arg as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                    &mut k_u as *mut _ as *mut c_void,
                    &mut qt_u as *mut _ as *mut c_void,
                    &mut rb_u as *mut _ as *mut c_void,
                ];
                return check_cu(
                    (self.fns.cuLaunchKernel)(
                        self.fn_matvec_quant_2row,
                        n_u.div_ceil(8),
                        1,
                        1,
                        32,
                        4,
                        1,
                        0,
                        self.handle.stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(matvec_quant_2row)",
                );
            }
            let mut params: [*mut c_void; 8] = [
                &mut a_arg as *mut _ as *mut c_void,
                &mut w_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
                &mut qt_u as *mut _ as *mut c_void,
                &mut rb_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_matvec_quant,
                    n_u.div_ceil(4),
                    m_u,
                    1,
                    32,
                    4,
                    1,
                    0,
                    self.handle.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(matvec_quant)",
            )
        } else if m == 1 {
            let mut params: [*mut c_void; 5] = [
                &mut a_arg as *mut _ as *mut c_void,
                &mut w_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_matvec,
                    n_u.div_ceil(4),
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    self.handle.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(matvec_f32)",
            )
        } else {
            let mut params: [*mut c_void; 6] = [
                &mut a_arg as *mut _ as *mut c_void,
                &mut w_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_matmul,
                    n_u.div_ceil(16),
                    m_u.div_ceil(16),
                    1,
                    16,
                    16,
                    1,
                    0,
                    self.handle.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(matmul_f32)",
            )
        }
    }

    pub fn matmul_nt_resident(
        &self,
        x: &[f32],
        w_gpu: &CudaBuffer,
        w_byte_offset: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut sess = self.begin_session()?;
        let a_ptr = sess.ensure_slot(SCRATCH_H, x.len() * 4)?;
        let c_ptr = sess.ensure_slot(SCRATCH_TMP, m * n * 4)?;
        sess.htod_f32(a_ptr, x)?;
        sess.linear(
            a_ptr,
            CudaWeightDesc {
                buf: w_gpu,
                byte_offset: w_byte_offset,
                quant: None,
                out_features: n,
                in_features: k,
            },
            c_ptr,
            m,
        )?;
        sess.dtoh_f32(c_ptr, m * n)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nt_quantized_resident(
        &self,
        x: &[f32],
        w_gpu: &CudaBuffer,
        w_byte_offset: usize,
        qtype_id: u32,
        row_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut sess = self.begin_session()?;
        let a_ptr = sess.ensure_slot(SCRATCH_H, x.len() * 4)?;
        let c_ptr = sess.ensure_slot(SCRATCH_TMP, m * n * 4)?;
        sess.htod_f32(a_ptr, x)?;
        sess.linear(
            a_ptr,
            CudaWeightDesc {
                buf: w_gpu,
                byte_offset: w_byte_offset,
                quant: Some((qtype_id, row_bytes)),
                out_features: n,
                in_features: k,
            },
            c_ptr,
            m,
        )?;
        sess.dtoh_f32(c_ptr, m * n)
    }

    /// Fused on-GPU dense MLP: `down(act(gate(x)) * up(x))` in 1 HtoD + 2 chained launches + 1 DtoH.
    pub fn mlp_geglu_resident(
        &self,
        x: &[f32],
        gate_w: CudaWeightDesc<'_>,
        up_w: CudaWeightDesc<'_>,
        down_w: CudaWeightDesc<'_>,
        m: usize,
        is_silu: bool,
    ) -> Result<Vec<f32>> {
        let inter = gate_w.out_features;
        let out_dim = down_w.out_features;
        let mut sess = self.begin_session()?;
        let x_ptr = sess.ensure_slot(SCRATCH_H, x.len() * 4)?;
        let act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, m * inter * 4)?;
        let out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, m * out_dim * 4)?;
        sess.htod_f32(x_ptr, x)?;

        if gate_w.quant == up_w.quant {
            sess.mlp_gate_up_geglu(x_ptr, gate_w, up_w, act_ptr, m, is_silu)?;
        } else {
            let g_ptr = sess.ensure_slot(SCRATCH_MLP_UP, m * inter * 4)?;
            let u_ptr = sess.ensure_slot(SCRATCH_TMP, m * inter * 4)?;
            sess.linear(x_ptr, gate_w, g_ptr, m)?;
            sess.linear(x_ptr, up_w, u_ptr, m)?;
            sess.geglu(g_ptr, u_ptr, act_ptr, m * inter, is_silu)?;
        }
        sess.linear(act_ptr, down_w, out_ptr, m)?;
        sess.dtoh_f32(out_ptr, m * out_dim)
    }

    /// Fused on-GPU MoE top-K execution for a single token.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_top_k_quantized_resident(
        &self,
        x_tok: &[f32],
        gu_buf: &CudaBuffer,
        gu_qtype: u32,
        gu_row_bytes: usize,
        gu_expert_stride: usize,
        dn_buf: &CudaBuffer,
        dn_qtype: u32,
        dn_row_bytes: usize,
        dn_expert_stride: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        hidden: usize,
        moe_inter: usize,
        is_silu: bool,
    ) -> Result<Vec<f32>> {
        let top_k = expert_ids.len();
        let mut sess = self.begin_session()?;
        let x_ptr = sess.ensure_slot(SCRATCH_H, hidden * 4)?;
        let meta_ptr = sess.ensure_slot(SCRATCH_MOE_META, (top_k * 8).max(64))?;
        let act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, top_k * moe_inter * 4)?;
        let out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, hidden * 4)?;

        let ids_ptr = meta_ptr;
        let wts_ptr = meta_ptr + (top_k * 4) as u64;
        sess.htod_f32(x_ptr, x_tok)?;
        unsafe {
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(
                    ids_ptr,
                    expert_ids.as_ptr() as *const c_void,
                    top_k * 4,
                ),
                "cuMemcpyHtoD_v2(moe_ids)",
            )?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(
                    wts_ptr,
                    expert_weights.as_ptr() as *const c_void,
                    top_k * 4,
                ),
                "cuMemcpyHtoD_v2(moe_wts)",
            )?;
        }
        sess.moe_experts_batched(
            x_ptr,
            gu_buf,
            gu_qtype,
            gu_row_bytes,
            gu_expert_stride,
            dn_buf,
            dn_qtype,
            dn_row_bytes,
            dn_expert_stride,
            ids_ptr,
            wts_ptr,
            act_ptr,
            out_ptr,
            1,
            top_k,
            hidden,
            moe_inter,
            is_silu,
        )?;
        sess.dtoh_f32(out_ptr, hidden)
    }

    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut sess = self.begin_session()?;
        let a_ptr = sess.ensure_slot(SCRATCH_H, x.len() * 4)?;
        let b_ptr = sess.ensure_slot(SCRATCH_NORMED, dim.max(4) * 4)?;
        let c_ptr = sess.ensure_slot(SCRATCH_TMP, x.len() * 4)?;
        sess.htod_f32(a_ptr, x)?;
        if let Some(w) = weight {
            sess.htod_f32(b_ptr, w)?;
        }
        sess.rmsnorm(a_ptr, weight.map(|_| b_ptr), c_ptr, rows, dim, eps)?;
        sess.dtoh_f32(c_ptr, x.len())
    }

    pub fn geglu(&self, gate: &[f32], up: &[f32], is_silu: bool) -> Result<Vec<f32>> {
        let len = gate.len();
        let mut sess = self.begin_session()?;
        let a_ptr = sess.ensure_slot(SCRATCH_H, len * 4)?;
        let b_ptr = sess.ensure_slot(SCRATCH_NORMED, len * 4)?;
        let c_ptr = sess.ensure_slot(SCRATCH_TMP, len * 4)?;
        sess.htod_f32(a_ptr, gate)?;
        sess.htod_f32(b_ptr, up)?;
        sess.geglu(a_ptr, b_ptr, c_ptr, len, is_silu)?;
        sess.dtoh_f32(c_ptr, len)
    }

    /// Standalone test/helper wrapper for `gqa_attn_f32` (causal / sliding / vision-bidir).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_host(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        vision_block_ids: Option<&[i32]>,
    ) -> Result<Vec<f32>> {
        let mut sess = self.begin_session()?;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, q.len() * 4)?;
        let k_ptr = sess.ensure_slot(SCRATCH_K, k_cache.len() * 4)?;
        let v_ptr = sess.ensure_slot(SCRATCH_V, v_cache.len() * 4)?;
        let o_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, q.len() * 4)?;
        sess.htod_f32(q_ptr, q)?;
        sess.htod_f32(k_ptr, k_cache)?;
        sess.htod_f32(v_ptr, v_cache)?;
        let vb_ptr = if let Some(bids) = vision_block_ids {
            let p = sess.ensure_slot(SCRATCH_VIS_BIDS, bids.len() * 4)?;
            sess.htod_i32(p, bids)?;
            Some(p)
        } else {
            None
        };
        sess.gqa_attention(
            q_ptr,
            k_ptr,
            v_ptr,
            vb_ptr,
            o_ptr,
            seq_len,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            false,
            0,
        )?;
        sess.dtoh_f32(o_ptr, q.len())
    }

    /// Standalone test/helper wrapper for `argmax_f32` + `softcap_inplace_f32`.
    pub fn softcap_argmax_host(&self, logits: &[f32], cap: Option<f32>) -> Result<u32> {
        let mut sess = self.begin_session()?;
        let l_ptr = sess.ensure_slot(SCRATCH_LOGITS, logits.len() * 4)?;
        sess.htod_f32(l_ptr, logits)?;
        if let Some(c) = cap {
            sess.softcap_inplace(l_ptr, logits.len(), c)?;
        }
        sess.argmax_u32(l_ptr, logits.len())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        padding_positions: &[bool],
        num_patches: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>> {
        if head_dim > 256 {
            return Err(Error::Backend(format!(
                "vision_attn_f32 requires head_dim <= 256, got {head_dim}"
            )));
        }
        let q_bytes = q.len() * 4;
        let k_bytes = k.len() * 4;
        let v_bytes = v.len() * 4;
        let pad_u8: Vec<u8> = padding_positions
            .iter()
            .map(|&p| if p { 1u8 } else { 0u8 })
            .collect();

        let mut sess = self.begin_session()?;
        let qkv_ptr = sess.ensure_slot(SCRATCH_H, q_bytes + k_bytes + v_bytes)?;
        let pad_ptr = sess.ensure_slot(SCRATCH_NORMED, pad_u8.len().max(4))?;
        let o_ptr = sess.ensure_slot(SCRATCH_TMP, q_bytes)?;

        let q_ptr = qkv_ptr;
        let k_ptr = qkv_ptr + q_bytes as u64;
        let v_ptr = k_ptr + k_bytes as u64;

        sess.htod_f32(q_ptr, q)?;
        sess.htod_f32(k_ptr, k)?;
        sess.htod_f32(v_ptr, v)?;
        unsafe {
            check_cu(
                (self.fns.cuMemcpyHtoDAsync_v2)(
                    pad_ptr,
                    pad_u8.as_ptr() as *const c_void,
                    pad_u8.len(),
                    self.handle.stream,
                ),
                "cuMemcpyHtoDAsync_v2(pad)",
            )?;

            let mut q_arg = q_ptr;
            let mut k_arg = k_ptr;
            let mut v_arg = v_ptr;
            let mut p_arg = pad_ptr;
            let mut o_arg = o_ptr;
            let mut np_u = num_patches as u32;
            let mut nh_u = num_heads as u32;
            let mut nkvh_u = num_kv_heads as u32;
            let mut hd_u = head_dim as u32;

            let mut params: [*mut c_void; 9] = [
                &mut q_arg as *mut _ as *mut c_void,
                &mut k_arg as *mut _ as *mut c_void,
                &mut v_arg as *mut _ as *mut c_void,
                &mut p_arg as *mut _ as *mut c_void,
                &mut o_arg as *mut _ as *mut c_void,
                &mut np_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nkvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
            ];

            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_vision_attn,
                    np_u,
                    nh_u,
                    1,
                    32,
                    1,
                    1,
                    0,
                    self.handle.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(vision_attn_f32)",
            )?;
        }
        sess.dtoh_f32(o_ptr, q.len())
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if let Ok(mut s) = self.lock.lock() {
            for slot in &mut s.slots {
                *slot = None;
            }
            s.pinned = None;
        }
        // `self.handle: Arc<CudaContextHandle>` drops automatically once every CudaBuffer
        // (weights, scratch, and any live KvCache) has been freed.
    }
}
