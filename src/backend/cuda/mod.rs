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
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

mod ffi;
mod session;

pub(crate) use session::CudaSession;

pub(crate) use ffi::CUdeviceptr;
use ffi::*;
pub use ffi::{CudaBuffer, CudaGraphExec, CudaWeightDesc};

pub(super) struct CudaScratch {
    pub(super) slots: [Option<CudaBuffer>; NUM_SCRATCH_SLOTS],
    pinned: Option<CudaPinnedStaging>,
    /// Monotonically incremented whenever any scratch slot is allocated or reallocated,
    /// so cached CUDA Graphs can detect stale device pointers and re-capture safely.
    pub(super) generation: u64,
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
    pub(super) device_name: String,
    pub(super) has_dp4a: bool,
    pub(super) fn_matmul: CUfunction,
    pub(super) fn_matvec: CUfunction,
    pub(super) fn_matvec_quant: CUfunction,
    pub(super) fn_matvec_quant_2row: CUfunction,
    pub(super) fn_matvec_q4_0_smem: CUfunction,
    pub(super) fn_matvec_q8_0_smem: CUfunction,
    pub(super) fn_matvec_q4_0_smem_batch: CUfunction,
    pub(super) fn_matvec_q8_0_smem_batch: CUfunction,
    pub(super) fn_matvec_bf16_vec: CUfunction,
    pub(super) fn_matvec_f16_vec: CUfunction,
    pub(super) fn_quantize_q8_1: CUfunction,
    pub(super) fn_matvec_q8_1_dp4a_1row: CUfunction,
    pub(super) fn_matvec_q8_1_dp4a_4row: CUfunction,
    pub(super) fn_matvec_q4_0_dp4a_4row: CUfunction,
    pub(super) fn_matvec_q8_0_dp4a_4row: CUfunction,
    pub(super) fn_matvec_q4_0_dp4a_batch: CUfunction,
    pub(super) fn_matvec_q8_0_dp4a_batch: CUfunction,
    pub(super) fn_mlp_gate_up_geglu: CUfunction,
    pub(super) fn_mlp_gate_up_geglu_q4_0_smem: CUfunction,
    pub(super) fn_mlp_gate_up_geglu_q4_0_smem_batch: CUfunction,
    pub(super) fn_mlp_gate_up_geglu_dp4a: CUfunction,
    pub(super) fn_mlp_gate_up_geglu_q4_0_dp4a: CUfunction,
    pub(super) fn_mlp_gate_up_geglu_q4_0_dp4a_batch: CUfunction,
    pub(super) fn_rmsnorm: CUfunction,
    pub(super) fn_rmsnorm_residual_add: CUfunction,
    pub(super) fn_rmsnorm_rope_kv: CUfunction,
    pub(super) fn_rmsnorm_rope_kv_q8_0: CUfunction,
    pub(super) fn_geglu: CUfunction,
    pub(super) fn_vision_attn: CUfunction,
    pub(super) fn_moe_gate_up_geglu: CUfunction,
    pub(super) fn_moe_gate_up_geglu_q4_0_smem: CUfunction,
    pub(super) fn_moe_gate_up_geglu_dp4a: CUfunction,
    pub(super) fn_moe_gate_up_geglu_q4_0_dp4a: CUfunction,
    pub(super) fn_moe_down_reduce: CUfunction,
    pub(super) fn_moe_down_reduce_q4_0_smem: CUfunction,
    pub(super) fn_moe_down_reduce_dp4a: CUfunction,
    pub(super) fn_moe_down_reduce_q4_0_dp4a: CUfunction,
    pub(super) fn_rope_inplace: CUfunction,
    pub(super) fn_gqa_attn: CUfunction,
    pub(super) fn_gqa_attn_q8_0: CUfunction,
    pub(super) fn_gqa_attn_prefill_f16: CUfunction,
    pub(super) fn_gqa_attn_prefill_q8_0: CUfunction,
    pub(super) fn_gqa_attn_split: CUfunction,
    pub(super) fn_gqa_attn_split_q8_0: CUfunction,
    pub(super) fn_gqa_attn_split_q8_0_dp4a: CUfunction,
    pub(super) fn_gqa_attn_reduce: CUfunction,
    pub(super) fn_residual_add: CUfunction,
    pub(super) fn_scale_inplace: CUfunction,
    pub(super) fn_ple_combine: CUfunction,
    pub(super) fn_ple_gate_act_mul: CUfunction,
    pub(super) fn_moe_router_scale: CUfunction,
    pub(super) fn_moe_topk_softmax: CUfunction,
    pub(super) fn_softcap_inplace: CUfunction,
    pub(super) fn_argmax_stage1: CUfunction,
    pub(super) fn_argmax_stage2: CUfunction,
    pub(super) fn_concat_two: CUfunction,
    pub(super) lock: Mutex<CudaScratch>,
}

// SAFETY: All mutable stream/scratch operations are serialized by `CudaBackend::lock`, and
// `CUmodule`/`CUfunction` handles are immutable after initialization.
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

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
                let cs = CString::new(name).map_err(|e| {
                    Error::Backend(format!("invalid CUDA kernel name '{name}': {e}"))
                })?;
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
            let fn_matvec_q4_0_dp4a_4row = get_fn("matvec_q4_0_dp4a_4row")?;
            let fn_matvec_q8_0_dp4a_4row = get_fn("matvec_q8_0_dp4a_4row")?;
            let fn_matvec_q4_0_dp4a_batch = get_fn("matvec_q4_0_dp4a_batch")?;
            let fn_matvec_q8_0_dp4a_batch = get_fn("matvec_q8_0_dp4a_batch")?;
            let fn_mlp_gate_up_geglu = get_fn("mlp_gate_up_geglu")?;
            let fn_mlp_gate_up_geglu_q4_0_smem = get_fn("mlp_gate_up_geglu_q4_0_smem")?;
            let fn_mlp_gate_up_geglu_q4_0_smem_batch = get_fn("mlp_gate_up_geglu_q4_0_smem_batch")?;
            let fn_mlp_gate_up_geglu_dp4a = get_fn("mlp_gate_up_geglu_dp4a")?;
            let fn_mlp_gate_up_geglu_q4_0_dp4a = get_fn("mlp_gate_up_geglu_q4_0_dp4a")?;
            let fn_mlp_gate_up_geglu_q4_0_dp4a_batch = get_fn("mlp_gate_up_geglu_q4_0_dp4a_batch")?;
            let fn_rmsnorm = get_fn("rmsnorm_f32")?;
            let fn_rmsnorm_residual_add = get_fn("rmsnorm_residual_add_f32")?;
            let fn_rmsnorm_rope_kv = get_fn("rmsnorm_rope_kv_f32")?;
            let fn_rmsnorm_rope_kv_q8_0 = get_fn("rmsnorm_rope_kv_q8_0")?;
            let fn_geglu = get_fn("geglu_f32")?;
            let fn_vision_attn = get_fn("vision_attn_f32")?;
            let fn_moe_gate_up_geglu = get_fn("moe_gate_up_geglu_quant")?;
            let fn_moe_gate_up_geglu_q4_0_smem = get_fn("moe_gate_up_geglu_q4_0_smem")?;
            let fn_moe_gate_up_geglu_dp4a = get_fn("moe_gate_up_geglu_dp4a")?;
            let fn_moe_gate_up_geglu_q4_0_dp4a = get_fn("moe_gate_up_geglu_q4_0_dp4a")?;
            let fn_moe_down_reduce = get_fn("moe_down_reduce_quant")?;
            let fn_moe_down_reduce_q4_0_smem = get_fn("moe_down_reduce_q4_0_smem")?;
            let fn_moe_down_reduce_dp4a = get_fn("moe_down_reduce_dp4a")?;
            let fn_moe_down_reduce_q4_0_dp4a = get_fn("moe_down_reduce_q4_0_dp4a")?;
            let fn_rope_inplace = get_fn("rope_inplace_f32")?;
            let fn_gqa_attn = get_fn("gqa_attn_f32")?;
            let fn_gqa_attn_q8_0 = get_fn("gqa_attn_q8_0")?;
            let fn_gqa_attn_prefill_f16 = get_fn("gqa_attn_prefill_f16")?;
            let fn_gqa_attn_prefill_q8_0 = get_fn("gqa_attn_prefill_q8_0")?;
            let fn_gqa_attn_split = get_fn("gqa_attn_split_f32")?;
            let fn_gqa_attn_split_q8_0 = get_fn("gqa_attn_split_q8_0")?;
            let fn_gqa_attn_split_q8_0_dp4a = get_fn("gqa_attn_split_q8_0_dp4a")?;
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
                fn_matvec_q4_0_dp4a_4row,
                fn_matvec_q8_0_dp4a_4row,
                fn_matvec_q4_0_dp4a_batch,
                fn_matvec_q8_0_dp4a_batch,
                fn_mlp_gate_up_geglu,
                fn_mlp_gate_up_geglu_q4_0_smem,
                fn_mlp_gate_up_geglu_q4_0_smem_batch,
                fn_mlp_gate_up_geglu_dp4a,
                fn_mlp_gate_up_geglu_q4_0_dp4a,
                fn_mlp_gate_up_geglu_q4_0_dp4a_batch,
                fn_rmsnorm,
                fn_rmsnorm_residual_add,
                fn_rmsnorm_rope_kv,
                fn_rmsnorm_rope_kv_q8_0,
                fn_geglu,
                fn_vision_attn,
                fn_moe_gate_up_geglu,
                fn_moe_gate_up_geglu_q4_0_smem,
                fn_moe_gate_up_geglu_dp4a,
                fn_moe_gate_up_geglu_q4_0_dp4a,
                fn_moe_down_reduce,
                fn_moe_down_reduce_q4_0_smem,
                fn_moe_down_reduce_dp4a,
                fn_moe_down_reduce_q4_0_dp4a,
                fn_rope_inplace,
                fn_gqa_attn,
                fn_gqa_attn_q8_0,
                fn_gqa_attn_prefill_f16,
                fn_gqa_attn_prefill_q8_0,
                fn_gqa_attn_split,
                fn_gqa_attn_split_q8_0,
                fn_gqa_attn_split_q8_0_dp4a,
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
        let scratch = self
            .lock
            .lock()
            .map_err(|_| Error::Backend("CUDA dispatch mutex poisoned".into()))?;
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
            const LINEAR_STEP: usize = 16 * 1024 * 1024;
            let need = need_bytes.max(256);
            let cap = if need <= LINEAR_STEP {
                need.next_power_of_two()
            } else {
                need.div_ceil(LINEAR_STEP) * LINEAR_STEP
            };
            unsafe {
                // Free old scratch buffer before allocating the larger one so we don't hold
                // 2x peak VRAM during growth; sync stream first so no in-flight kernel reads it.
                if slot.is_some() {
                    check_cu(
                        (self.fns.cuStreamSynchronize)(self.handle.stream),
                        "cuStreamSynchronize(scratch_realloc)",
                    )?;
                    *slot = None;
                }
                let mut dptr: CUdeviceptr = 0;
                check_cu((self.fns.cuMemAlloc_v2)(&mut dptr, cap), "cuMemAlloc_v2")?;
                *slot = Some(CudaBuffer {
                    handle: Arc::clone(&self.handle),
                    ptr: dptr,
                    capacity_bytes: cap,
                });
            }
        }
        let ptr = slot
            .as_ref()
            .ok_or_else(|| Error::Backend("CUDA scratch slot missing after allocation".into()))?
            .ptr;
        Ok((ptr, realloc))
    }

    /// Free any cached CUDA scratch buffers larger than `max_keep_bytes` (e.g. after vision encoding).
    pub fn trim_scratch(&self, max_keep_bytes: usize) {
        if let Ok(mut s) = self.lock.lock() {
            let has_oversized = s.slots.iter().any(|slot| {
                slot.as_ref()
                    .is_some_and(|b| b.capacity_bytes > max_keep_bytes)
            });
            if has_oversized {
                let sync_ok = unsafe {
                    (self.fns.cuCtxSetCurrent)(self.handle.ctx) == CUDA_SUCCESS
                        && (self.fns.cuStreamSynchronize)(self.handle.stream) == CUDA_SUCCESS
                };
                if !sync_ok {
                    return;
                }
                for slot in &mut s.slots {
                    if slot
                        .as_ref()
                        .is_some_and(|b| b.capacity_bytes > max_keep_bytes)
                    {
                        *slot = None;
                    }
                }
                s.generation = s.generation.wrapping_add(1);
            }
        }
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
                        n_u.div_ceil(16),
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
            0,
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
