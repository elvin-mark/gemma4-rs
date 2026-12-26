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

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::error::{Error, Result};

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUgraph = *mut c_void;
type CUgraphExec = *mut c_void;
pub(crate) type CUdeviceptr = u64;

type nvrtcResult = c_int;
type nvrtcProgram = *mut c_void;

const CUDA_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

struct CudaFns {
    cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    // Optional CUDA 10+ Graph APIs (gracefully absent on older drivers)
    cuStreamBeginCapture_v2: Option<unsafe extern "C" fn(CUstream, c_int) -> CUresult>,
    cuStreamEndCapture: Option<unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult>,
    cuGraphInstantiate_v2: Option<
        unsafe extern "C" fn(
            *mut CUgraphExec,
            CUgraph,
            *mut *mut c_void,
            *mut c_char,
            usize,
        ) -> CUresult,
    >,
    cuGraphLaunch: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult>,
    cuGraphDestroy: Option<unsafe extern "C" fn(CUgraph) -> CUresult>,
    cuGraphExecDestroy: Option<unsafe extern "C" fn(CUgraphExec) -> CUresult>,
    // Optional pinned host memory APIs for true async DMA HtoD/DtoH
    cuMemHostAlloc: Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult>,
    cuMemFreeHost: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
}

struct NvrtcFns {
    nvrtcCreateProgram: unsafe extern "C" fn(
        *mut nvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> nvrtcResult,
    nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult,
    nvrtcCompileProgram:
        unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult,
    nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    nvrtcGetProgramLogSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing CUDA/NVRTC symbol {name}")));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn try_load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

unsafe fn open_first(names: &[&str]) -> Option<*mut c_void> {
    for &name in names {
        let cs = CString::new(name).unwrap();
        let h = dlopen(cs.as_ptr(), RTLD_NOW);
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

impl CudaFns {
    unsafe fn load() -> Result<Self> {
        let lib = open_first(&["libcuda.so.1", "libcuda.so"])
            .ok_or_else(|| Error::Backend("libcuda.so.1 not found".into()))?;
        Ok(Self {
            cuInit: load_sym(lib, "cuInit")?,
            cuDeviceGetCount: load_sym(lib, "cuDeviceGetCount")?,
            cuDeviceGet: load_sym(lib, "cuDeviceGet")?,
            cuDeviceGetName: load_sym(lib, "cuDeviceGetName")?,
            cuDeviceGetAttribute: load_sym(lib, "cuDeviceGetAttribute")?,
            cuCtxCreate_v2: load_sym(lib, "cuCtxCreate_v2")?,
            cuCtxDestroy_v2: load_sym(lib, "cuCtxDestroy_v2")?,
            cuCtxSetCurrent: load_sym(lib, "cuCtxSetCurrent")?,
            cuMemAlloc_v2: load_sym(lib, "cuMemAlloc_v2")?,
            cuMemFree_v2: load_sym(lib, "cuMemFree_v2")?,
            cuMemcpyHtoD_v2: load_sym(lib, "cuMemcpyHtoD_v2")?,
            cuMemcpyDtoH_v2: load_sym(lib, "cuMemcpyDtoH_v2")?,
            cuMemcpyDtoD_v2: load_sym(lib, "cuMemcpyDtoD_v2")?,
            cuMemcpyHtoDAsync_v2: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
            cuMemcpyDtoHAsync_v2: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
            cuStreamCreate: load_sym(lib, "cuStreamCreate")?,
            cuStreamDestroy_v2: load_sym(lib, "cuStreamDestroy_v2")?,
            cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize")?,
            cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
            cuModuleUnload: load_sym(lib, "cuModuleUnload")?,
            cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
            cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
            cuCtxSynchronize: load_sym(lib, "cuCtxSynchronize")?,
            cuStreamBeginCapture_v2: try_load_sym(lib, "cuStreamBeginCapture_v2"),
            cuStreamEndCapture: try_load_sym(lib, "cuStreamEndCapture"),
            cuGraphInstantiate_v2: try_load_sym(lib, "cuGraphInstantiate_v2"),
            cuGraphLaunch: try_load_sym(lib, "cuGraphLaunch"),
            cuGraphDestroy: try_load_sym(lib, "cuGraphDestroy"),
            cuGraphExecDestroy: try_load_sym(lib, "cuGraphExecDestroy"),
            cuMemHostAlloc: try_load_sym(lib, "cuMemHostAlloc"),
            cuMemFreeHost: try_load_sym(lib, "cuMemFreeHost"),
        })
    }
}

impl NvrtcFns {
    unsafe fn load() -> Result<Self> {
        let lib = open_first(&[
            "libnvrtc.so",
            "libnvrtc.so.12",
            "libnvrtc.so.12.0",
            "libnvrtc.so.11.2",
        ])
        .ok_or_else(|| Error::Backend("libnvrtc.so not found".into()))?;
        Ok(Self {
            nvrtcCreateProgram: load_sym(lib, "nvrtcCreateProgram")?,
            nvrtcDestroyProgram: load_sym(lib, "nvrtcDestroyProgram")?,
            nvrtcCompileProgram: load_sym(lib, "nvrtcCompileProgram")?,
            nvrtcGetPTXSize: load_sym(lib, "nvrtcGetPTXSize")?,
            nvrtcGetPTX: load_sym(lib, "nvrtcGetPTX")?,
            nvrtcGetProgramLogSize: load_sym(lib, "nvrtcGetProgramLogSize")?,
            nvrtcGetProgramLog: load_sym(lib, "nvrtcGetProgramLog")?,
        })
    }
}

/// Shared lifetime guard ensuring the CUDA context and module stay alive until every
/// `CudaBuffer` (including weights and external `KvCache` buffers) has been freed.
struct CudaContextHandle {
    ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    set_ctx_fn: unsafe extern "C" fn(CUcontext) -> CUresult,
    free_fn: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    destroy_stream_fn: unsafe extern "C" fn(CUstream) -> CUresult,
    unload_module_fn: unsafe extern "C" fn(CUmodule) -> CUresult,
    destroy_ctx_fn: unsafe extern "C" fn(CUcontext) -> CUresult,
}

unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.set_ctx_fn)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.destroy_stream_fn)(self.stream);
            }
            let _ = (self.unload_module_fn)(self.module);
            let _ = (self.destroy_ctx_fn)(self.ctx);
        }
    }
}

/// Captured CUDA Graph executable for single-launch steady-state `m == 1` decoding.
pub struct CudaGraphExec {
    handle: Arc<CudaContextHandle>,
    exec: CUgraphExec,
    destroy_fn: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaGraphExec").finish()
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.handle.set_ctx_fn)(self.handle.ctx);
            let _ = (self.destroy_fn)(self.exec);
        }
    }
}

/// Persistent GPU VRAM allocation managed by CUDA Driver API.
pub struct CudaBuffer {
    handle: Arc<CudaContextHandle>,
    ptr: CUdeviceptr,
    capacity_bytes: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("ptr", &self.ptr)
            .field("capacity_bytes", &self.capacity_bytes)
            .finish()
    }
}

impl CudaBuffer {
    #[inline]
    pub(crate) fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.handle.set_ctx_fn)(self.handle.ctx);
            let _ = (self.handle.free_fn)(self.ptr);
        }
    }
}

/// Descriptor for a CUDA-resident linear projection weight (F32 or GGML quantized).
#[derive(Clone, Copy)]
pub struct CudaWeightDesc<'a> {
    pub buf: &'a CudaBuffer,
    pub byte_offset: usize,
    /// `None` for F32, `Some((ggml_type_id, row_bytes))` for quantized.
    pub quant: Option<(u32, usize)>,
    pub out_features: usize,
    pub in_features: usize,
}

const NUM_SCRATCH_SLOTS: usize = 22;
const PINNED_STAGING_BYTES: usize = 128 * 1024;
const PINNED_OFF_H: usize = 0; // [0 .. 32 KB) for single-token inputs_embeds
const PINNED_MAX_H: usize = 32 * 1024;
const PINNED_OFF_PLE: usize = 32 * 1024; // [32 KB .. 124 KB) for single-token token_ple
const PINNED_MAX_PLE: usize = 92 * 1024;
const PINNED_OFF_STEP_POS: usize = 124 * 1024; // 4 bytes
const PINNED_OFF_ARGMAX: usize = 124 * 1024 + 8; // 4 bytes

struct CudaPinnedStaging {
    handle: Arc<CudaContextHandle>,
    ptr: *mut u8,
    free_fn: unsafe extern "C" fn(*mut c_void) -> CUresult,
}

unsafe impl Send for CudaPinnedStaging {}

impl Drop for CudaPinnedStaging {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.handle.set_ctx_fn)(self.handle.ctx);
            let _ = (self.free_fn)(self.ptr as *mut c_void);
        }
    }
}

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

fn validate_cuda_qtype(qtype_id: u32) -> Result<()> {
    match qtype_id {
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30 => Ok(()),
        _ => Err(Error::Backend(format!(
            "unsupported GGML quantization type id {qtype_id} for CUDA backend"
        ))),
    }
}

fn check_cu(res: CUresult, name: &str) -> Result<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else if res == 2 {
        Err(Error::Backend(format!(
            "CUDA {name} failed with code 2 (CUDA_ERROR_OUT_OF_MEMORY — model exceeds available GPU VRAM; try a smaller quantization like Q4_K_M or Q4_0)"
        )))
    } else {
        Err(Error::Backend(format!(
            "CUDA {name} failed with code {res}"
        )))
    }
}

unsafe fn compile_cuda_ptx(nvrtc: &NvrtcFns, cc_major: c_int, cc_minor: c_int) -> Result<Vec<u8>> {
    let src = CString::new(CUDA_KERNELS_SRC).unwrap();
    let name = CString::new("gemma4_kernels.cu").unwrap();
    let mut prog: nvrtcProgram = ptr::null_mut();
    let res = (nvrtc.nvrtcCreateProgram)(
        &mut prog,
        src.as_ptr(),
        name.as_ptr(),
        0,
        ptr::null(),
        ptr::null(),
    );
    if res != NVRTC_SUCCESS {
        return Err(Error::Backend(format!("nvrtcCreateProgram failed: {res}")));
    }

    let arch_flag =
        CString::new(format!("--gpu-architecture=compute_{cc_major}{cc_minor}")).unwrap();
    let fast_math = CString::new("--use_fast_math").unwrap();
    let opts = [arch_flag.as_ptr(), fast_math.as_ptr()];
    let cres = (nvrtc.nvrtcCompileProgram)(prog, opts.len() as c_int, opts.as_ptr());
    if cres != NVRTC_SUCCESS {
        let mut log_sz = 0usize;
        let _ = (nvrtc.nvrtcGetProgramLogSize)(prog, &mut log_sz);
        let mut log = vec![0u8; log_sz.max(1)];
        let _ = (nvrtc.nvrtcGetProgramLog)(prog, log.as_mut_ptr() as *mut c_char);
        let _ = (nvrtc.nvrtcDestroyProgram)(&mut prog);
        return Err(Error::Backend(format!(
            "NVRTC compile failed ({cres}): {}",
            String::from_utf8_lossy(&log)
        )));
    }

    let mut ptx_sz = 0usize;
    let _ = (nvrtc.nvrtcGetPTXSize)(prog, &mut ptx_sz);
    let mut ptx = vec![0u8; ptx_sz];
    let _ = (nvrtc.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut c_char);
    let _ = (nvrtc.nvrtcDestroyProgram)(&mut prog);
    Ok(ptx)
}

const CUDA_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    s += (int)(signed char)(a & 0xFF) * (int)(signed char)(b & 0xFF);
    s += (int)(signed char)((a >> 8) & 0xFF) * (int)(signed char)((b >> 8) & 0xFF);
    s += (int)(signed char)((a >> 16) & 0xFF) * (int)(signed char)((b >> 16) & 0xFF);
    s += (int)(signed char)((a >> 24) & 0xFF) * (int)(signed char)((b >> 24) & 0xFF);
    return s;
#endif
}

__device__ __forceinline__ int dp4a_u32_s32(unsigned int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    s += (int)(a & 0xFFu) * (int)(signed char)(b & 0xFF);
    s += (int)((a >> 8) & 0xFFu) * (int)(signed char)((b >> 8) & 0xFF);
    s += (int)((a >> 16) & 0xFFu) * (int)(signed char)((b >> 16) & 0xFF);
    s += (int)((a >> 24) & 0xFFu) * (int)(signed char)((b >> 24) & 0xFF);
    return s;
#endif
}

__device__ __forceinline__ unsigned int read_u32_2b(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
}

struct __align__(8) BlockQ8_1 {
    float d;
    float s;
    int qs[8];
};

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short read_u16(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ unsigned int read_u32(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char* sc, unsigned char* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float apply_act(float g, unsigned int mode) {
    if (mode == 0u) {
        const float c = 0.7978845608028654f;
        return 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + expf(-g));
}

// Vectorized coalesced warp-level dot product between `xrow[K]` and `wrow[row_bytes]`.
// Supports F32 (qtype==0), F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
__device__ __forceinline__ float dot_quant_warp(
    const float* __restrict__ xrow,
    const unsigned char* __restrict__ wrow,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid
) {
    float sum = 0.0f;

    if (qtype == 2u) {
        // Q4_0: 4 lanes per 32-weight block (8 blocks/iter), 2x u16 aligned loads + 2x float4 loads
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float d = f16_to_f32(*(const unsigned short*)blk);
            unsigned short u0 = *(const unsigned short*)(blk + 2u + lane4);
            unsigned short u1 = *(const unsigned short*)(blk + 4u + lane4);
            unsigned int q4 = (unsigned int)u0 | ((unsigned int)u1 << 16);
            const float* xb = xrow + b * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);
            float bsum = 0.0f;
            bsum = fmaf(xlo.x, (float)((int)((q4      ) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.y, (float)((int)((q4 >>  8) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.z, (float)((int)((q4 >> 16) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.w, (float)((int)((q4 >> 24) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.x, (float)((int)((q4 >>  4) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.y, (float)((int)((q4 >> 12) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.z, (float)((int)((q4 >> 20) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.w, (float)((int)((q4 >> 28) & 0xFu) - 8), bsum);
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 8u) {
        // Q8_0: 8 lanes per 32-weight block (4 blocks/iter), 2x u16 aligned loads + float4, zero shuffles!
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 3;
        unsigned int lane4 = (tid & 7u) * 4u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            const unsigned char* blk = wrow + (size_t)b * 34u;
            float d = f16_to_f32(*(const unsigned short*)blk);
            unsigned short u0 = *(const unsigned short*)(blk + 2u + lane4);
            unsigned short u1 = *(const unsigned short*)(blk + 4u + lane4);
            float4 xv = *(const float4*)(xrow + b * 32u + lane4);
            float q0 = (float)(signed char)(u0 & 0xFFu);
            float q1 = (float)(signed char)(u0 >> 8);
            float q2 = (float)(signed char)(u1 & 0xFFu);
            float q3 = (float)(signed char)(u1 >> 8);
            float bsum = fmaf(xv.x, q0, fmaf(xv.y, q1, fmaf(xv.z, q2, xv.w * q3)));
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 0u) {
        // F32: float4 vectorized when K % 4 == 0 and pointers are 16-byte aligned
        const float* wp = (const float*)wrow;
        if ((K & 3u) == 0u && (((size_t)xrow & 15u) == 0u) && (((size_t)wp & 15u) == 0u)) {
            unsigned int k4 = K >> 2;
            const float4* xp4 = (const float4*)xrow;
            const float4* wp4 = (const float4*)wp;
            for (unsigned int i = tid; i < k4; i += 32u) {
                float4 xv = xp4[i];
                float4 wv = wp4[i];
                sum = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, sum))));
            }
        } else {
            for (unsigned int k = tid; k < K; k += 32u) {
                sum = fmaf(xrow[k], wp[k], sum);
            }
        }
    } else if (qtype == 1u) {
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], f16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 30u) {
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], bf16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 3u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 20u;
            float d = f16_to_f32(read_u16(blk));
            float m = f16_to_f32(read_u16(blk + 2u));
            unsigned char q = blk[4u + l16];
            const float* xb = xrow + b * 32u;
            sum = fmaf(xb[l16], (float)(q & 0xFu) * d + m, sum);
            sum = fmaf(xb[l16 + 16u], (float)(q >> 4) * d + m, sum);
        }
    } else if (qtype == 6u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 22u;
            float d = f16_to_f32(read_u16(blk));
            unsigned int qh = read_u32(blk + 2u);
            unsigned char q = blk[6u + l16];
            const float* xb = xrow + b * 32u;
            unsigned int xh0 = ((qh >> l16) & 1u) << 4;
            unsigned int xh1 = ((qh >> (l16 + 16u)) & 1u) << 4;
            float bsum = fmaf(
                xb[l16],
                (float)((int)((q & 0xFu) | xh0) - 16),
                xb[l16 + 16u] * (float)((int)((q >> 4) | xh1) - 16)
            );
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 7u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 24u;
            float d = f16_to_f32(read_u16(blk));
            float m = f16_to_f32(read_u16(blk + 2u));
            unsigned int qh = read_u32(blk + 4u);
            unsigned char q = blk[8u + l16];
            const float* xb = xrow + b * 32u;
            unsigned int xh0 = ((qh >> l16) & 1u) << 4;
            unsigned int xh1 = ((qh >> (l16 + 16u)) & 1u) << 4;
            sum = fmaf(xb[l16], (float)((q & 0xFu) | xh0) * d + m, sum);
            sum = fmaf(xb[l16 + 16u], (float)((q >> 4) | xh1) * d + m, sum);
        }
    } else if (qtype == 12u) {
        unsigned int nb = K / 256u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 144u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            const unsigned char* scales = blk + 4u;
            const unsigned char* qs = blk + 16u;
            const float* xb = xrow + b * 256u;
            for (int g = 0; g < 4; ++g) {
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2, scales, &sc1, &m1);
                get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
                float d1 = d * sc1, min1 = dmin * m1;
                float d2 = d * sc2, min2 = dmin * m2;
                unsigned char q = qs[g * 32 + tid];
                int j = g * 64;
                sum = fmaf(xb[j + tid], d1 * (q & 0xFu) - min1, sum);
                sum = fmaf(xb[j + 32 + tid], d2 * (q >> 4) - min2, sum);
            }
        }
    } else if (qtype == 13u) {
        unsigned int nb = K / 256u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 176u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            const unsigned char* scales = blk + 4u;
            const unsigned char* qh = blk + 16u;
            const unsigned char* qs = blk + 48u;
            const float* xb = xrow + b * 256u;
            unsigned char qhb = qh[tid];
            unsigned char u1 = 1u, u2 = 2u;
            for (int g = 0; g < 4; ++g) {
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2, scales, &sc1, &m1);
                get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
                float d1 = d * sc1, min1 = dmin * m1;
                float d2 = d * sc2, min2 = dmin * m2;
                unsigned char q = qs[g * 32 + tid];
                unsigned char h1 = (qhb & u1) ? 16u : 0u;
                unsigned char h2 = (qhb & u2) ? 16u : 0u;
                int j = g * 64;
                sum = fmaf(xb[j + tid], d1 * ((q & 0xFu) + h1) - min1, sum);
                sum = fmaf(xb[j + 32 + tid], d2 * ((q >> 4) + h2) - min2, sum);
                u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (qtype == 14u) {
        unsigned int nb = K / 256u;
        int is = (int)(tid >> 4);
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 210u;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128u;
            const signed char* sc = (const signed char*)(blk + 192u);
            float d = f16_to_f32(read_u16(blk + 208u));
            const float* xb = xrow + b * 256u;
            for (int n = 0; n < 256; n += 128) {
                unsigned char qhb = qh[tid];
                unsigned char ql0 = ql[tid];
                unsigned char ql1 = ql[tid + 32u];
                int q1 = (int)((ql0 & 0xFu) | ((qhb & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0xFu) | (((qhb >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;
                sum = fmaf(xb[n + tid],       d * sc[is]     * q1, sum);
                sum = fmaf(xb[n + tid + 32u], d * sc[is + 2] * q2, sum);
                sum = fmaf(xb[n + tid + 64u], d * sc[is + 4] * q3, sum);
                sum = fmaf(xb[n + tid + 96u], d * sc[is + 6] * q4, sum);
                ql += 64; qh += 32; sc += 8;
            }
        }
    }

    return warp_sum(sum);
}

// Compute TWO dot products sharing the same `xrow` load (halves X traffic & loop overhead!).
__device__ __forceinline__ void dot_quant_warp_pair(
    const float* __restrict__ xrow,
    const unsigned char* __restrict__ wrow0,
    const unsigned char* __restrict__ wrow1,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid,
    float* out0,
    float* out1
) {
    if (qtype == 2u) {
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int b = grp; b < nb; b += 8u) {
            const float* xb = xrow + b * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);

            const unsigned char* blk0 = wrow0 + (size_t)b * 18u;
            float d0 = f16_to_f32(*(const unsigned short*)blk0);
            unsigned int q0 = (unsigned int)(*(const unsigned short*)(blk0 + 2u + lane4))
                            | ((unsigned int)(*(const unsigned short*)(blk0 + 4u + lane4)) << 16);
            float b0 = 0.0f;
            b0 = fmaf(xlo.x, (float)((int)((q0      ) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.y, (float)((int)((q0 >>  8) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.z, (float)((int)((q0 >> 16) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.w, (float)((int)((q0 >> 24) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.x, (float)((int)((q0 >>  4) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.y, (float)((int)((q0 >> 12) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.z, (float)((int)((q0 >> 20) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.w, (float)((int)((q0 >> 28) & 0xFu) - 8), b0);
            sum0 = fmaf(b0, d0, sum0);

            const unsigned char* blk1 = wrow1 + (size_t)b * 18u;
            float d1 = f16_to_f32(*(const unsigned short*)blk1);
            unsigned int q1 = (unsigned int)(*(const unsigned short*)(blk1 + 2u + lane4))
                            | ((unsigned int)(*(const unsigned short*)(blk1 + 4u + lane4)) << 16);
            float b1 = 0.0f;
            b1 = fmaf(xlo.x, (float)((int)((q1      ) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.y, (float)((int)((q1 >>  8) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.z, (float)((int)((q1 >> 16) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.w, (float)((int)((q1 >> 24) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.x, (float)((int)((q1 >>  4) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.y, (float)((int)((q1 >> 12) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.z, (float)((int)((q1 >> 20) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.w, (float)((int)((q1 >> 28) & 0xFu) - 8), b1);
            sum1 = fmaf(b1, d1, sum1);
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    if (qtype == 8u) {
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 3;
        unsigned int lane4 = (tid & 7u) * 4u;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int b = grp; b < nb; b += 4u) {
            float4 xv = *(const float4*)(xrow + b * 32u + lane4);

            const unsigned char* blk0 = wrow0 + (size_t)b * 34u;
            float d0 = f16_to_f32(*(const unsigned short*)blk0);
            unsigned short a0 = *(const unsigned short*)(blk0 + 2u + lane4);
            unsigned short a1 = *(const unsigned short*)(blk0 + 4u + lane4);
            float b0 = fmaf(xv.x, (float)(signed char)(a0 & 0xFFu),
                       fmaf(xv.y, (float)(signed char)(a0 >> 8),
                       fmaf(xv.z, (float)(signed char)(a1 & 0xFFu),
                            xv.w * (float)(signed char)(a1 >> 8))));
            sum0 = fmaf(b0, d0, sum0);

            const unsigned char* blk1 = wrow1 + (size_t)b * 34u;
            float d1 = f16_to_f32(*(const unsigned short*)blk1);
            unsigned short c0 = *(const unsigned short*)(blk1 + 2u + lane4);
            unsigned short c1 = *(const unsigned short*)(blk1 + 4u + lane4);
            float b1 = fmaf(xv.x, (float)(signed char)(c0 & 0xFFu),
                       fmaf(xv.y, (float)(signed char)(c0 >> 8),
                       fmaf(xv.z, (float)(signed char)(c1 & 0xFFu),
                            xv.w * (float)(signed char)(c1 >> 8))));
            sum1 = fmaf(b1, d1, sum1);
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    if (qtype == 0u && (K & 3u) == 0u
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)wrow0 & 15u) == 0u)
        && (((size_t)wrow1 & 15u) == 0u)) {
        unsigned int k4 = K >> 2;
        const float4* xp4 = (const float4*)xrow;
        const float4* w0p4 = (const float4*)wrow0;
        const float4* w1p4 = (const float4*)wrow1;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int i = tid; i < k4; i += 32u) {
            float4 xv = xp4[i];
            float4 w0 = w0p4[i];
            float4 w1 = w1p4[i];
            sum0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, sum0))));
            sum1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, sum1))));
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    *out0 = dot_quant_warp(xrow, wrow0, K, qtype, tid);
    *out1 = dot_quant_warp(xrow, wrow1, K, qtype, tid);
}

__global__ void matmul_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];
    unsigned int row = blockIdx.y * 16u + threadIdx.y;
    unsigned int col = blockIdx.x * 16u + threadIdx.x;
    float acc = 0.0f;
    unsigned int tiles = (K + 15u) / 16u;
    for (unsigned int t = 0u; t < tiles; ++t) {
        unsigned int kA = t * 16u + threadIdx.x;
        tileA[threadIdx.y][threadIdx.x] = (row < M && kA < K) ? A[row * K + kA] : 0.0f;
        unsigned int b_row = blockIdx.x * 16u + threadIdx.y;
        unsigned int kB = t * 16u + threadIdx.x;
        tileB[threadIdx.y][threadIdx.x] = (b_row < N && kB < K) ? B[b_row * K + kB] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(tileA[threadIdx.y][k], tileB[threadIdx.x][k], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

__global__ void matvec_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    const float* wrow = W + (size_t)row * K;
    float sum = 0.0f;
    if ((K & 3u) == 0u && (((size_t)X & 15u) == 0u) && (((size_t)wrow & 15u) == 0u)) {
        unsigned int k4 = K >> 2;
        const float4* xp4 = (const float4*)X;
        const float4* wp4 = (const float4*)wrow;
        for (unsigned int i = tid; i < k4; i += 32u) {
            float4 xv = xp4[i];
            float4 wv = wp4[i];
            sum = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, sum))));
        }
    } else {
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(X[k], wrow[k], sum);
        }
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

__global__ void matvec_quant(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int m_idx = blockIdx.y;
    if (row >= N || m_idx >= M) return;

    unsigned int tid = threadIdx.x;
    const float* xrow = X + (size_t)m_idx * K;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = dot_quant_warp(xrow, wrow, K, qtype, tid);
    if (tid == 0u) Y[(size_t)m_idx * N + row] = sum;
}

// 2-row-per-warp single-token GEMV for Q4_0 / Q8_0 (halves X traffic and loop overhead).
__global__ void matvec_quant_2row(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* w0 = W + (size_t)row0 * row_bytes;
    if (row0 + 1u < N) {
        const unsigned char* w1 = w0 + (size_t)row_bytes;
        float s0, s1;
        dot_quant_warp_pair(X, w0, w1, K, qtype, tid, &s0, &s1);
        if (tid == 0u) {
            Y[row0] = s0;
            Y[row0 + 1u] = s1;
        }
    } else {
        float s0 = dot_quant_warp(X, w0, K, qtype, tid);
        if (tid == 0u) Y[row0] = s0;
    }
}

// ============================================================================
// 128-bit Coalesced SMEM-Staged Exact-F32 GEMV / MLP / MoE Kernels
// ============================================================================

__device__ __forceinline__ void load_tile_coalesced(
    const unsigned char* __restrict__ src,
    uint4* __restrict__ dst_smem,
    unsigned int nbytes,
    unsigned int tid
) {
    if ((((size_t)src & 15u) == 0u) && ((nbytes & 15u) == 0u)) {
        const uint4* s4 = (const uint4*)src;
        unsigned int n4 = nbytes >> 4;
        for (unsigned int i = tid; i < n4; i += 32u) {
            dst_smem[i] = __ldg(s4 + i);
        }
    } else if ((((size_t)src & 3u) == 0u) && ((nbytes & 3u) == 0u)) {
        const unsigned int* s32 = (const unsigned int*)src;
        unsigned int* d32 = (unsigned int*)dst_smem;
        unsigned int n32 = nbytes >> 2;
        for (unsigned int i = tid; i < n32; i += 32u) {
            d32[i] = __ldg(s32 + i);
        }
    } else {
        const unsigned short* s16 = (const unsigned short*)src;
        unsigned short* d16 = (unsigned short*)dst_smem;
        unsigned int n16 = nbytes >> 1;
        for (unsigned int i = tid; i < n16; i += 32u) {
            d16[i] = __ldg(s16 + i);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ float dot_q4_0_smem_block(
    const unsigned char* blk,
    const float* __restrict__ xb
) {
    float d = f16_to_f32(*(const unsigned short*)blk);
    const unsigned short* qs16 = (const unsigned short*)(blk + 2u);
    const float4* x4 = (const float4*)xb;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned short p0 = qs16[2 * j];
        unsigned short p1 = qs16[2 * j + 1];
        float4 xlo = __ldg(x4 + j);
        float4 xhi = __ldg(x4 + j + 4);
        bsum = fmaf(xlo.x, (float)((int)(p0 & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.x, (float)((int)((p0 >> 4) & 0xFu) - 8), bsum);
        bsum = fmaf(xlo.y, (float)((int)((p0 >> 8) & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.y, (float)((int)(p0 >> 12) - 8), bsum);
        bsum = fmaf(xlo.z, (float)((int)(p1 & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.z, (float)((int)((p1 >> 4) & 0xFu) - 8), bsum);
        bsum = fmaf(xlo.w, (float)((int)((p1 >> 8) & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.w, (float)((int)(p1 >> 12) - 8), bsum);
    }
    return bsum * d;
}

__device__ __forceinline__ float dot_q8_0_smem_block(
    const unsigned char* blk,
    const float* __restrict__ xb
) {
    float d = f16_to_f32(*(const unsigned short*)blk);
    const unsigned short* qs16 = (const unsigned short*)(blk + 2u);
    const float4* x4 = (const float4*)xb;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned short p0 = qs16[2 * j];
        unsigned short p1 = qs16[2 * j + 1];
        float4 xv = __ldg(x4 + j);
        bsum = fmaf(xv.x, (float)(signed char)(p0 & 0xFFu), bsum);
        bsum = fmaf(xv.y, (float)(signed char)(p0 >> 8), bsum);
        bsum = fmaf(xv.z, (float)(signed char)(p1 & 0xFFu), bsum);
        bsum = fmaf(xv.w, (float)(signed char)(p1 >> 8), bsum);
    }
    return bsum * d;
}

// Coalesced 128-bit SMEM-staged exact-f32 Q4_0 GEMV (4 independent warps/CTA, zero __syncthreads).
__global__ void matvec_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][36]; // 4 warps * 576 bytes = 2304 bytes

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            sum += dot_q4_0_smem_block(blk, X + (size_t)(b0 + tid) * 32u);
        }
        __syncwarp();
    }

    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// Coalesced 128-bit SMEM-staged exact-f32 Q8_0 GEMV (4 independent warps/CTA, zero __syncthreads).
__global__ void matvec_q8_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][68]; // 4 warps * 1088 bytes = 4352 bytes

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 34u, sm_w[wid], nblk * 34u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 34u;
            sum += dot_q8_0_smem_block(blk, X + (size_t)(b0 + tid) * 32u);
        }
        __syncwarp();
    }

    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// Tiled weight-reusing Q4_0 GEMM for any M >= 2: processes 8 tokens per blockIdx.y tile (8x less VRAM traffic!).
__global__ void matvec_q4_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][36];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) sum[t] = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            size_t xoff = (size_t)(b0 + tid) * 32u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float s = warp_sum(sum[t]);
        if (tid == 0u) Y[(size_t)(m0 + t) * N + row] = s;
    }
}

// Tiled weight-reusing Q8_0 GEMM for any M >= 2: processes 8 tokens per blockIdx.y tile (8x less VRAM traffic!).
__global__ void matvec_q8_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][68];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) sum[t] = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 34u, sm_w[wid], nblk * 34u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 34u;
            size_t xoff = (size_t)(b0 + tid) * 32u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                sum[t] += dot_q8_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float s = warp_sum(sum[t]);
        if (tid == 0u) Y[(size_t)(m0 + t) * N + row] = s;
    }
}

// Tiled weight-reusing fused MLP gate+up+GeGLU for Q4_0 (any M >= 2, 8 tokens per tile!).
__global__ void mlp_gate_up_geglu_q4_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes, unsigned int mode
) {
    __shared__ uint4 sm_w[4][36];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up   + (size_t)row * row_bytes;
    float g_sum[8], u_sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        size_t xoff = (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                g_sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                u_sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float gs = warp_sum(g_sum[t]);
        float us = warp_sum(u_sum[t]);
        if (tid == 0u) Out[(size_t)(m0 + t) * N + row] = apply_act(gs, mode) * us;
    }
}

// 128-bit coalesced uint4 BF16 GEMV (8 BF16 elements per thread per load).
__global__ void matvec_bf16_vec(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    unsigned int k8 = K >> 3;
    const uint4* w4 = (const uint4*)(W + (size_t)row * K * 2u);
    const float4* x4 = (const float4*)X;
    float sum = 0.0f;
    for (unsigned int j = tid; j < k8; j += 32u) {
        uint4 wv = __ldg(w4 + j);
        float4 xa = __ldg(x4 + j * 2u);
        float4 xb = __ldg(x4 + j * 2u + 1u);
        sum = fmaf(xa.x, bf16_to_f32((unsigned short)(wv.x & 0xFFFFu)), sum);
        sum = fmaf(xa.y, bf16_to_f32((unsigned short)(wv.x >> 16)),      sum);
        sum = fmaf(xa.z, bf16_to_f32((unsigned short)(wv.y & 0xFFFFu)), sum);
        sum = fmaf(xa.w, bf16_to_f32((unsigned short)(wv.y >> 16)),      sum);
        sum = fmaf(xb.x, bf16_to_f32((unsigned short)(wv.z & 0xFFFFu)), sum);
        sum = fmaf(xb.y, bf16_to_f32((unsigned short)(wv.z >> 16)),      sum);
        sum = fmaf(xb.z, bf16_to_f32((unsigned short)(wv.w & 0xFFFFu)), sum);
        sum = fmaf(xb.w, bf16_to_f32((unsigned short)(wv.w >> 16)),      sum);
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// 128-bit coalesced uint4 F16 GEMV (8 F16 elements per thread per load).
__global__ void matvec_f16_vec(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    unsigned int k8 = K >> 3;
    const uint4* w4 = (const uint4*)(W + (size_t)row * K * 2u);
    const float4* x4 = (const float4*)X;
    float sum = 0.0f;
    for (unsigned int j = tid; j < k8; j += 32u) {
        uint4 wv = __ldg(w4 + j);
        float4 xa = __ldg(x4 + j * 2u);
        float4 xb = __ldg(x4 + j * 2u + 1u);
        sum = fmaf(xa.x, f16_to_f32((unsigned short)(wv.x & 0xFFFFu)), sum);
        sum = fmaf(xa.y, f16_to_f32((unsigned short)(wv.x >> 16)),      sum);
        sum = fmaf(xa.z, f16_to_f32((unsigned short)(wv.y & 0xFFFFu)), sum);
        sum = fmaf(xa.w, f16_to_f32((unsigned short)(wv.y >> 16)),      sum);
        sum = fmaf(xb.x, f16_to_f32((unsigned short)(wv.z & 0xFFFFu)), sum);
        sum = fmaf(xb.y, f16_to_f32((unsigned short)(wv.z >> 16)),      sum);
        sum = fmaf(xb.z, f16_to_f32((unsigned short)(wv.w & 0xFFFFu)), sum);
        sum = fmaf(xb.w, f16_to_f32((unsigned short)(wv.w >> 16)),      sum);
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// ============================================================================
// Q8_1 Activation Quantization + Multi-Row dp4a GEMV / MLP / MoE Kernels
// ============================================================================

__global__ void quantize_q8_1_f32(
    const float* __restrict__ X,
    BlockQ8_1* __restrict__ Y,
    unsigned int nb
) {
    unsigned int b = blockIdx.x * 4u + threadIdx.y;
    if (b >= nb) return;
    unsigned int tid = threadIdx.x;
    float v = X[(size_t)b * 32u + tid];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sumi = q;
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_down_sync(0xFFFFFFFFu, sumi, off);
    }
    unsigned int qb = (unsigned int)(q & 0xFF);
    unsigned int base = tid & ~3u;
    unsigned int q0 = __shfl_sync(0xFFFFFFFFu, qb, base);
    unsigned int q1 = __shfl_sync(0xFFFFFFFFu, qb, base + 1u);
    unsigned int q2 = __shfl_sync(0xFFFFFFFFu, qb, base + 2u);
    unsigned int q3 = __shfl_sync(0xFFFFFFFFu, qb, base + 3u);
    if ((tid & 3u) == 0u) {
        Y[b].qs[tid >> 2] = (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (tid == 0u) {
        Y[b].d = d;
        Y[b].s = d * (float)sumi;
    }
}

// Compute 1-row warp dot product against Q8_1 activations using hardware dp4a.
__device__ __forceinline__ float dot_q8_1_dp4a_1(
    const BlockQ8_1* __restrict__ xq,
    const unsigned char* __restrict__ wrow,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid
) {
    float sum = 0.0f;
    if (qtype == 2u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            float sx2 = -2.0f * xq[b].s;
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float dw = f16_to_f32(*(const unsigned short*)blk);
            unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
            int sumi = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx_lo, 0);
            sumi = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx_hi, sumi);
            sum = fmaf(dw, fmaf(dx, (float)sumi, sx2), sum);
        }
    } else if (qtype == 8u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 3;
        unsigned int lane8 = tid & 7u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            int qx = xq[b].qs[lane8];
            float dx = xq[b].d;
            const unsigned char* blk = wrow + (size_t)b * 34u;
            float dw = f16_to_f32(*(const unsigned short*)blk);
            int vw = (int)read_u32_2b(blk + 2u + lane8 * 4u);
            int sumi = dp4a_s32(vw, qx, 0);
            sum = fmaf(dw * dx, (float)sumi, sum);
        }
    } else if (qtype == 12u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            const unsigned char* blk = wrow + (size_t)b * 144u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
            get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
            unsigned int v = read_u32_2b(blk + 16u + g * 32u + l8 * 4u);
            int s1 = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx1, 0);
            int s2 = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx2, 0);
            sum += d * ((float)sc1 * dx1 * (float)s1 + (float)sc2 * dx2 * (float)s2)
                 - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
        }
    } else if (qtype == 13u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        unsigned int sh1 = g * 2u;
        unsigned int sh2 = g * 2u + 1u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            const unsigned char* blk = wrow + (size_t)b * 176u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
            get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
            unsigned int qh4 = read_u32_2b(blk + 16u + l8 * 4u);
            unsigned int v = read_u32_2b(blk + 48u + g * 32u + l8 * 4u);
            unsigned int h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
            unsigned int h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
            int s1 = dp4a_u32_s32((v & 0x0F0F0F0Fu) | h1, qx1, 0);
            int s2 = dp4a_u32_s32(((v >> 4) & 0x0F0F0F0Fu) | h2, qx2, 0);
            sum += d * ((float)sc1 * dx1 * (float)s1 + (float)sc2 * dx2 * (float)s2)
                 - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
        }
    } else if (qtype == 14u) {
        unsigned int nb = K >> 8;
        unsigned int h = tid >> 4;
        unsigned int q_pair = (tid >> 3) & 1u;
        unsigned int l8 = tid & 7u;
        unsigned int is = l8 >> 2;
        unsigned int qh_sh_a = q_pair * 2u;
        unsigned int qh_sh_b = 4u + q_pair * 2u;
        unsigned int sc_off_a = h * 8u + q_pair * 2u + is;
        unsigned int sc_off_b = sc_off_a + 4u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int blk_a = b * 8u + h * 4u + q_pair;
            unsigned int blk_b = blk_a + 2u;
            int qxa = xq[blk_a].qs[l8];
            float dxa = xq[blk_a].d;
            int sum_qxa = 32 * dp4a_s32(0x01010101, qxa, 0);
            int qxb = xq[blk_b].qs[l8];
            float dxb = xq[blk_b].d;
            int sum_qxb = 32 * dp4a_s32(0x01010101, qxb, 0);
            const unsigned char* blk = wrow + (size_t)b * 210u;
            unsigned int ql4 = read_u32_2b(blk + h * 64u + q_pair * 32u + l8 * 4u);
            unsigned int qh4 = read_u32_2b(blk + 128u + h * 32u + l8 * 4u);
            const signed char* sc = (const signed char*)(blk + 192u);
            float d = f16_to_f32(read_u16(blk + 208u));
            unsigned int va = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_a) & 0x03030303u) << 4);
            unsigned int vb = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_b) & 0x03030303u) << 4);
            int sa = dp4a_u32_s32(va, qxa, 0) - sum_qxa;
            int sb = dp4a_u32_s32(vb, qxb, 0) - sum_qxb;
            sum += d * ((float)sc[sc_off_a] * dxa * (float)sa
                      + (float)sc[sc_off_b] * dxb * (float)sb);
        }
    }
    return warp_sum(sum);
}

// Compute 4-row warp dot product sharing Q8_1 activation loads (4x less X traffic + 4x ILP).
__device__ __forceinline__ void dot_q8_1_dp4a_4(
    const BlockQ8_1* __restrict__ xq,
    const unsigned char* __restrict__ w0,
    const unsigned char* __restrict__ w1,
    const unsigned char* __restrict__ w2,
    const unsigned char* __restrict__ w3,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid,
    float* out0, float* out1, float* out2, float* out3
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const unsigned char* ws[4] = { w0, w1, w2, w3 };
    if (qtype == 2u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            float sx2 = -2.0f * xq[b].s;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 18u;
                float dw = f16_to_f32(*(const unsigned short*)blk);
                unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
                int sumi = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx_lo, 0);
                sumi = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx_hi, sumi);
                vals[r] = dw * fmaf(dx, (float)sumi, sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 8u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 3;
        unsigned int lane8 = tid & 7u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            int qx = xq[b].qs[lane8];
            float dx = xq[b].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 34u;
                float dw = f16_to_f32(*(const unsigned short*)blk);
                int vw = (int)read_u32_2b(blk + 2u + lane8 * 4u);
                int sumi = dp4a_s32(vw, qx, 0);
                vals[r] = dw * dx * (float)sumi;
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 12u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 144u;
                float d = f16_to_f32(read_u16(blk));
                float dmin = f16_to_f32(read_u16(blk + 2u));
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
                get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
                unsigned int v = read_u32_2b(blk + 16u + g * 32u + l8 * 4u);
                int p1 = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx1, 0);
                int p2 = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx2, 0);
                vals[r] = d * ((float)sc1 * dx1 * (float)p1 + (float)sc2 * dx2 * (float)p2)
                        - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 13u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        unsigned int sh1 = g * 2u;
        unsigned int sh2 = g * 2u + 1u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 176u;
                float d = f16_to_f32(read_u16(blk));
                float dmin = f16_to_f32(read_u16(blk + 2u));
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
                get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
                unsigned int qh4 = read_u32_2b(blk + 16u + l8 * 4u);
                unsigned int v = read_u32_2b(blk + 48u + g * 32u + l8 * 4u);
                unsigned int h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
                unsigned int h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
                int p1 = dp4a_u32_s32((v & 0x0F0F0F0Fu) | h1, qx1, 0);
                int p2 = dp4a_u32_s32(((v >> 4) & 0x0F0F0F0Fu) | h2, qx2, 0);
                vals[r] = d * ((float)sc1 * dx1 * (float)p1 + (float)sc2 * dx2 * (float)p2)
                        - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 14u) {
        unsigned int nb = K >> 8;
        unsigned int h = tid >> 4;
        unsigned int q_pair = (tid >> 3) & 1u;
        unsigned int l8 = tid & 7u;
        unsigned int is = l8 >> 2;
        unsigned int qh_sh_a = q_pair * 2u;
        unsigned int qh_sh_b = 4u + q_pair * 2u;
        unsigned int sc_off_a = h * 8u + q_pair * 2u + is;
        unsigned int sc_off_b = sc_off_a + 4u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int blk_a = b * 8u + h * 4u + q_pair;
            unsigned int blk_b = blk_a + 2u;
            int qxa = xq[blk_a].qs[l8];
            float dxa = xq[blk_a].d;
            int sum_qxa = 32 * dp4a_s32(0x01010101, qxa, 0);
            int qxb = xq[blk_b].qs[l8];
            float dxb = xq[blk_b].d;
            int sum_qxb = 32 * dp4a_s32(0x01010101, qxb, 0);
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 210u;
                unsigned int ql4 = read_u32_2b(blk + h * 64u + q_pair * 32u + l8 * 4u);
                unsigned int qh4 = read_u32_2b(blk + 128u + h * 32u + l8 * 4u);
                const signed char* sc = (const signed char*)(blk + 192u);
                float d = f16_to_f32(read_u16(blk + 208u));
                unsigned int va = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_a) & 0x03030303u) << 4);
                unsigned int vb = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_b) & 0x03030303u) << 4);
                int sa = dp4a_u32_s32(va, qxa, 0) - sum_qxa;
                int sb = dp4a_u32_s32(vb, qxb, 0) - sum_qxb;
                vals[r] = d * ((float)sc[sc_off_a] * dxa * (float)sa
                             + (float)sc[sc_off_b] * dxb * (float)sb);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    }
    *out0 = warp_sum(s0);
    *out1 = warp_sum(s1);
    *out2 = warp_sum(s2);
    *out3 = warp_sum(s3);
}

__global__ void matvec_q8_1_dp4a_1row(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row = blockIdx.x * 2u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    float s = dot_q8_1_dp4a_1(Xq, W + (size_t)row * row_bytes, K, qtype, tid);
    if (tid == 0u) Y[row] = s;
}

__global__ void matvec_q8_1_dp4a_4row(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 4u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* w0 = W + (size_t)row0 * row_bytes;
    const unsigned char* w1 = (row0 + 1u < N) ? (w0 + (size_t)row_bytes) : w0;
    const unsigned char* w2 = (row0 + 2u < N) ? (w1 + (size_t)row_bytes) : w0;
    const unsigned char* w3 = (row0 + 3u < N) ? (w2 + (size_t)row_bytes) : w0;
    float s0, s1, s2, s3;
    dot_q8_1_dp4a_4(Xq, w0, w1, w2, w3, K, qtype, tid, &s0, &s1, &s2, &s3);
    if (tid == 0u) {
        Y[row0] = s0;
        if (row0 + 1u < N) Y[row0 + 1u] = s1;
        if (row0 + 2u < N) Y[row0 + 2u] = s2;
        if (row0 + 3u < N) Y[row0 + 3u] = s3;
    }
}

// Fused MLP gate+up+GeGLU/SwiGLU using Q8_1 + dp4a (2 output rows = 4 weight rows per warp).
__global__ void mlp_gate_up_geglu_dp4a(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes, unsigned int mode
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 2u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* wg0 = W_gate + (size_t)row0 * row_bytes;
    const unsigned char* wu0 = W_up   + (size_t)row0 * row_bytes;
    const unsigned char* wg1 = (row0 + 1u < N) ? (wg0 + (size_t)row_bytes) : wg0;
    const unsigned char* wu1 = (row0 + 1u < N) ? (wu0 + (size_t)row_bytes) : wu0;
    float g0, u0, g1, u1;
    dot_q8_1_dp4a_4(Xq, wg0, wu0, wg1, wu1, K, qtype, tid, &g0, &u0, &g1, &u1);
    if (tid == 0u) {
        Out[row0] = apply_act(g0, mode) * u0;
        if (row0 + 1u < N) Out[row0 + 1u] = apply_act(g1, mode) * u1;
    }
}

// Fused MoE gate+up+GeGLU using Q8_1 + dp4a for seq_len == 1 (2 rows = 4 weight rows per warp).
__global__ void moe_gate_up_geglu_dp4a(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    unsigned int r0 = (blockIdx.x * 2u + threadIdx.y) * 2u;
    unsigned int k_idx = blockIdx.y;
    if (r0 >= moe_inter || k_idx >= top_k) return;
    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[k_idx];
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    const unsigned char* wg0 = w_exp + (size_t)r0 * row_bytes;
    const unsigned char* wu0 = w_exp + (size_t)(r0 + moe_inter) * row_bytes;
    const unsigned char* wg1 = (r0 + 1u < moe_inter) ? (wg0 + (size_t)row_bytes) : wg0;
    const unsigned char* wu1 = (r0 + 1u < moe_inter) ? (wu0 + (size_t)row_bytes) : wu0;
    float g0, u0, g1, u1;
    dot_q8_1_dp4a_4(Xq, wg0, wu0, wg1, wu1, hidden, qtype, tid, &g0, &u0, &g1, &u1);
    if (tid == 0u) {
        Out_act[(size_t)k_idx * moe_inter + r0] = apply_act(g0, mode) * u0;
        if (r0 + 1u < moe_inter) {
            Out_act[(size_t)k_idx * moe_inter + r0 + 1u] = apply_act(g1, mode) * u1;
        }
    }
}

// Fused MoE down-projection + weighted reduction using Q8_1 + dp4a for seq_len == 1 (4 rows per warp).
__global__ void moe_down_reduce_dp4a(
    const BlockQ8_1* __restrict__ Act_q,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 4u;
    if (row0 >= hidden) return;
    unsigned int tid = threadIdx.x;
    unsigned int nb_inter = moe_inter >> 5;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[k_idx];
        const BlockQ8_1* aq = Act_q + (size_t)k_idx * nb_inter;
        const unsigned char* w0 = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row0 * row_bytes;
        const unsigned char* w1 = (row0 + 1u < hidden) ? (w0 + (size_t)row_bytes) : w0;
        const unsigned char* w2 = (row0 + 2u < hidden) ? (w1 + (size_t)row_bytes) : w0;
        const unsigned char* w3 = (row0 + 3u < hidden) ? (w2 + (size_t)row_bytes) : w0;
        float s0, s1, s2, s3;
        dot_q8_1_dp4a_4(aq, w0, w1, w2, w3, moe_inter, qtype, tid, &s0, &s1, &s2, &s3);
        if (tid == 0u) {
            float wt = exp_weights[k_idx];
            tot0 = fmaf(s0, wt, tot0);
            tot1 = fmaf(s1, wt, tot1);
            tot2 = fmaf(s2, wt, tot2);
            tot3 = fmaf(s3, wt, tot3);
        }
    }
    if (tid == 0u) {
        Out[row0] = tot0;
        if (row0 + 1u < hidden) Out[row0 + 1u] = tot1;
        if (row0 + 2u < hidden) Out[row0 + 2u] = tot2;
        if (row0 + 3u < hidden) Out[row0 + 3u] = tot3;
    }
}

// Coalesced 128-bit SMEM-staged exact-f32 fused MLP gate+up+GeGLU for Q4_0 (m == 1, zero __syncthreads).
__global__ void mlp_gate_up_geglu_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int N, unsigned int K, unsigned int row_bytes, unsigned int mode
) {
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up   + (size_t)row * row_bytes;
    float g_sum = 0.0f, u_sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        const float* xb = X + (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            g_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            u_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
    }

    g_sum = warp_sum(g_sum);
    u_sum = warp_sum(u_sum);
    if (tid == 0u) Out[row] = apply_act(g_sum, mode) * u_sum;
}

// Coalesced 128-bit SMEM-staged exact-f32 MoE gate+up+GeGLU for Q4_0 (zero __syncthreads).
__global__ void moe_gate_up_geglu_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    (void)qtype;
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int r = blockIdx.x * 4u + wid;
    unsigned int k_idx = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= moe_inter || k_idx >= top_k || t >= seq_len) return;

    unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
    const float* x_tok = X + (size_t)t * hidden;
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    const unsigned char* wg = w_exp + (size_t)r * row_bytes;
    const unsigned char* wu = w_exp + (size_t)(r + moe_inter) * row_bytes;
    unsigned int nb = hidden >> 5;
    float g_sum = 0.0f, u_sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        const float* xb = x_tok + (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            g_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            u_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
    }

    g_sum = warp_sum(g_sum);
    u_sum = warp_sum(u_sum);
    if (tid == 0u) {
        Out_act[((size_t)t * top_k + k_idx) * moe_inter + r] = apply_act(g_sum, mode) * u_sum;
    }
}

// Coalesced 128-bit SMEM-staged exact-f32 MoE down-projection + weighted reduction for Q4_0 (zero __syncthreads).
__global__ void moe_down_reduce_q4_0_smem(
    const float* __restrict__ Act,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    (void)qtype;
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int t = blockIdx.y;
    if (row >= hidden || t >= seq_len) return;

    unsigned int nb = moe_inter >> 5;
    float total = 0.0f;

    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
        const float* act_row = Act + ((size_t)t * top_k + k_idx) * moe_inter;
        const unsigned char* wrow = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row * row_bytes;
        float sum = 0.0f;

        for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
            unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
            load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
            if (tid < nblk) {
                const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
                sum += dot_q4_0_smem_block(blk, act_row + (size_t)(b0 + tid) * 32u);
            }
            __syncwarp();
        }

        sum = warp_sum(sum);
        if (tid == 0u) {
            total = fmaf(sum, exp_weights[(size_t)t * top_k + k_idx], total);
        }
    }

    if (tid == 0u) {
        Out[(size_t)t * hidden + row] = total;
    }
}

// Fused dense MLP gate + up + GeGLU/SwiGLU in 1 launch (reads X once, zero intermediate VRAM).
__global__ void mlp_gate_up_geglu(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes, unsigned int mode
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int m_idx = blockIdx.y;
    if (row >= N || m_idx >= M) return;

    unsigned int tid = threadIdx.x;
    const float* xrow = X + (size_t)m_idx * K;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up + (size_t)row * row_bytes;
    float g, u;
    dot_quant_warp_pair(xrow, wg, wu, K, qtype, tid, &g, &u);
    if (tid == 0u) {
        Out[(size_t)m_idx * N + row] = apply_act(g, mode) * u;
    }
}

// Batched fused MoE gate+up+GeGLU for all tokens `seq_len` and all `top_k` selected experts.
__global__ void moe_gate_up_geglu_quant(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    unsigned int r = blockIdx.x * 4u + threadIdx.y;
    unsigned int k_idx = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= moe_inter || k_idx >= top_k || t >= seq_len) return;

    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
    const float* x_tok = X + (size_t)t * hidden;
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    float g, u;
    dot_quant_warp_pair(
        x_tok,
        w_exp + (size_t)r * row_bytes,
        w_exp + (size_t)(r + moe_inter) * row_bytes,
        hidden,
        qtype,
        tid,
        &g,
        &u
    );
    if (tid == 0u) {
        Out_act[((size_t)t * top_k + k_idx) * moe_inter + r] = apply_act(g, mode) * u;
    }
}

// Batched fused MoE down-projection + weighted sum across all `top_k` selected experts.
__global__ void moe_down_reduce_quant(
    const float* __restrict__ Act,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int t = blockIdx.y;
    if (row >= hidden || t >= seq_len) return;

    unsigned int tid = threadIdx.x;
    float total = 0.0f;
    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
        const unsigned char* wrow = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row * row_bytes;
        const float* xrow = Act + ((size_t)t * top_k + k_idx) * moe_inter;
        float val = dot_quant_warp(xrow, wrow, moe_inter, qtype, tid);
        if (tid == 0u) {
            total = fmaf(val, exp_weights[(size_t)t * top_k + k_idx], total);
        }
    }
    if (tid == 0u) {
        Out[(size_t)t * hidden + row] = total;
    }
}

// Safe for in-place (X == Y): 4-warp (128-thread) vectorized float4 RMSNorm.
__global__ void rmsnorm_f32(
    const float* X,
    const float* __restrict__ W,
    float* Y,
    unsigned int rows, unsigned int D, float eps, unsigned int with_scale
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    const float* xrow = X + (size_t)row * D;
    float* yrow = Y + (size_t)row * D;
    bool aligned4 = ((D & 3u) == 0u)
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)yrow & 15u) == 0u)
        && (!with_scale || (((size_t)W & 15u) == 0u));

    float ss = 0.0f;
    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        for (unsigned int i = tid; i < d4; i += 128u) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_sum(ss);
    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
        sm_ss[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_ss[0];

    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        float4* y4 = (float4*)yrow;
        if (with_scale) {
            const float4* w4 = (const float4*)W;
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 wv = w4[i];
                y4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y,
                                    v.z * inv * wv.z, v.w * inv * wv.w);
            }
        } else {
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i] * inv;
            if (with_scale) v *= W[i];
            yrow[i] = v;
        }
    }
}

// Fused `H[i] = (H[i] + rmsnorm(X, W)[i]) * out_scale` in 1 launch (4-warp float4 vectorized).
__global__ void rmsnorm_residual_add_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ H,
    unsigned int rows, unsigned int D, float eps, unsigned int with_scale, float out_scale
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    const float* xrow = X + (size_t)row * D;
    float* hrow = H + (size_t)row * D;
    bool aligned4 = ((D & 3u) == 0u)
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)hrow & 15u) == 0u)
        && (!with_scale || (((size_t)W & 15u) == 0u));

    float ss = 0.0f;
    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        for (unsigned int i = tid; i < d4; i += 128u) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_sum(ss);
    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
        sm_ss[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_ss[0];

    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        float4* h4 = (float4*)hrow;
        if (with_scale) {
            const float4* w4 = (const float4*)W;
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 wv = w4[i];
                float4 hv = h4[i];
                h4[i] = make_float4(
                    (hv.x + v.x * inv * wv.x) * out_scale,
                    (hv.y + v.y * inv * wv.y) * out_scale,
                    (hv.z + v.z * inv * wv.z) * out_scale,
                    (hv.w + v.w * inv * wv.w) * out_scale
                );
            }
        } else {
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 hv = h4[i];
                h4[i] = make_float4(
                    (hv.x + v.x * inv) * out_scale,
                    (hv.y + v.y * inv) * out_scale,
                    (hv.z + v.z * inv) * out_scale,
                    (hv.w + v.w * inv) * out_scale
                );
            }
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i] * inv;
            if (with_scale) v *= W[i];
            hrow[i] = (hrow[i] + v) * out_scale;
        }
    }
}

// Fused per-head RMSNorm + optional RoPE + optional direct write to KV cache at position (F32 or F16).
// Safe for in-place (X == Out when write_at_pos == 0 && out_is_f16 == 0).
__global__ void rmsnorm_rope_kv_f32(
    const float* X,
    const float* __restrict__ W,
    const float* __restrict__ inv_freq,
    void* Out,
    unsigned int seq_len,
    unsigned int past_len,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int head_dim,
    float eps,
    unsigned int with_scale,
    unsigned int write_at_pos,
    unsigned int out_is_f16,
    unsigned int kv_ring_cap
) {
    unsigned int blk = blockIdx.x;
    if (blk >= seq_len * num_heads) return;
    unsigned int t = blk / num_heads;
    unsigned int h = blk % num_heads;
    unsigned int tid = threadIdx.x;
    unsigned int base_pos = (d_pos != nullptr) ? *d_pos : past_len;
    unsigned int pos = base_pos + t;

    const float* xrow = X + ((size_t)t * num_heads + h) * head_dim;
    unsigned int dst_t = write_at_pos ? ((kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos) : t;
    size_t dst_off = ((size_t)dst_t * num_heads + h) * head_dim;

    float ss = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += 32u) {
        float v = xrow[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
    float inv = rsqrtf(ss / (float)head_dim + eps);

    if (out_is_f16) {
        unsigned short* orow16 = (unsigned short*)Out + dst_off;
        if (inv_freq != nullptr) {
            unsigned int half = head_dim >> 1;
            for (unsigned int i = tid; i < half; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half + i] * inv;
                if (with_scale) {
                    v1 *= W[i];
                    v2 *= W[half + i];
                }
                float angle = (float)pos * inv_freq[i];
                float s, c;
                sincosf(angle, &s, &c);
                orow16[i]        = f32_to_f16(fmaf(v1, c, -v2 * s));
                orow16[half + i] = f32_to_f16(fmaf(v2, c,  v1 * s));
            }
        } else {
            for (unsigned int i = tid; i < head_dim; i += 32u) {
                float v = xrow[i] * inv;
                if (with_scale) v *= W[i];
                orow16[i] = f32_to_f16(v);
            }
        }
    } else {
        float* orow = (float*)Out + dst_off;
        if (inv_freq != nullptr) {
            unsigned int half = head_dim >> 1;
            for (unsigned int i = tid; i < half; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half + i] * inv;
                if (with_scale) {
                    v1 *= W[i];
                    v2 *= W[half + i];
                }
                float angle = (float)pos * inv_freq[i];
                float s, c;
                sincosf(angle, &s, &c);
                orow[i]        = fmaf(v1, c, -v2 * s);
                orow[half + i] = fmaf(v2, c,  v1 * s);
            }
        } else {
            for (unsigned int i = tid; i < head_dim; i += 32u) {
                float v = xrow[i] * inv;
                if (with_scale) v *= W[i];
                orow[i] = v;
            }
        }
    }
}

__global__ void geglu_f32(
    const float* G,
    const float* __restrict__ U,
    float* O,
    unsigned int len, unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    O[idx] = apply_act(G[idx], mode) * U[idx];
}

__global__ void rope_inplace_f32(
    float* __restrict__ X,
    const float* __restrict__ inv_freq,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int num_heads,
    unsigned int head_dim
) {
    unsigned int half = head_dim >> 1;
    unsigned int total = seq_len * num_heads * half;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int i = idx % half;
    unsigned int th = idx / half;
    unsigned int h = th % num_heads;
    unsigned int t = th / num_heads;

    float angle = (float)(past_len + t) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);
    size_t base = ((size_t)t * num_heads + h) * head_dim;
    float x1 = X[base + i];
    float x2 = X[base + half + i];
    X[base + i]        = fmaf(x1, c, -x2 * s);
    X[base + half + i] = fmaf(x2, c,  x1 * s);
}

// 4-warp FlashDecoding split-KV GQA attention (supports head_dim <= 512, F32 or F16 KV, causal, sliding, vision-bidir).
__global__ void gqa_attn_f32(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const int* __restrict__ vis_bids,
    float* __restrict__ O,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int total_kv,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int sliding_window,
    unsigned int has_vis_bidir,
    unsigned int kv_is_f16,
    unsigned int kv_ring_cap
) {
    unsigned int qi = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (qi >= seq_len || h >= num_heads) return;

    if (d_pos != nullptr) {
        past_len = *d_pos;
        total_kv = past_len + seq_len;
    }

    unsigned int tid = threadIdx.x;
    unsigned int w   = threadIdx.y; // 0..3
    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    unsigned int q_pos = past_len + qi;

    const float* q_vec = Q + ((size_t)qi * num_heads + h) * head_dim;
    float q_reg[16];
    float o_reg[16];
    unsigned int n_elems = (head_dim + 31u) / 32u;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const float* K_f32 = (const float*)K_cache;
    const float* V_f32 = (const float*)V_cache;
    const unsigned short* K_f16 = (const unsigned short*)K_cache;
    const unsigned short* V_f16 = (const unsigned short*)V_cache;

    if (has_vis_bidir) {
        int qb = vis_bids[qi];
        for (unsigned int ki = w; ki < total_kv; ki += 4u) {
            bool causal = (ki <= q_pos);
            bool same_block = (qb >= 0 && qb == vis_bids[ki]);
            unsigned int dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
            bool in_win = (sliding_window == 0u) || (dist < sliding_window);
            if (!((causal || same_block) && in_win)) continue;

            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            if (kv_is_f16) {
                const unsigned short* k_vec = K_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], f16_to_f32(k_vec[d]), dot);
                }
            } else {
                const float* k_vec = K_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
                }
            }
            dot = warp_sum(dot);
            float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float new_m = fmaxf(m_max, s);
            float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            float exp_s   = expf(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            if (kv_is_f16) {
                const unsigned short* v_vec = V_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, f16_to_f32(v_vec[d]), o_reg[i] * exp_old);
                }
            } else {
                const float* v_vec = V_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
                }
            }
        }
    } else {
        unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
        unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                              ? (q_pos + 1u - sliding_window) : 0u;
        if (kv_is_f16) {
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
                const unsigned short* k_vec = K_f16 + kv_off;
                float dot = 0.0f;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], f16_to_f32(k_vec[d]), dot);
                }
                dot = warp_sum(dot);
                float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_max, s);
                float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
                float exp_s   = expf(s - new_m);
                l_sum = l_sum * exp_old + exp_s;
                m_max = new_m;

                const unsigned short* v_vec = V_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, f16_to_f32(v_vec[d]), o_reg[i] * exp_old);
                }
            }
        } else {
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
                const float* k_vec = K_f32 + kv_off;
                float dot = 0.0f;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
                }
                dot = warp_sum(dot);
                float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_max, s);
                float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
                float exp_s   = expf(s - new_m);
                l_sum = l_sum * exp_old + exp_s;
                m_max = new_m;

                const float* v_vec = V_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
                }
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        if (d < head_dim) sm_o[w][d] = o_reg[i];
    }
    __syncthreads();

    if (w == 0u) {
        float g_m = -1e30f;
        for (unsigned int j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) {
                float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                          + a2 * sm_o[2][d] + a3 * sm_o[3][d];
                o_vec[d] = acc * inv_l;
            }
        }
    }
}

__global__ void residual_add_f32(
    float* dst, const float* a, const float* b, unsigned int len
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) dst[idx] = a[idx] + b[idx];
}

__global__ void scale_inplace_f32(float* x, float scale, unsigned int len) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) x[idx] *= scale;
}

__global__ void ple_combine_f32(
    const float* normed, const float* token_ple, float* out, unsigned int len, float scale
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) out[idx] = (normed[idx] + token_ple[idx]) * scale;
}

__global__ void ple_gate_act_mul_f32(
    const float* gate,
    const float* __restrict__ all_ple,
    float* out,
    unsigned int seq_len,
    unsigned int num_layers,
    unsigned int layer_idx,
    unsigned int ple_dim,
    unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * ple_dim) return;
    unsigned int t = idx / ple_dim;
    unsigned int d = idx % ple_dim;
    float p = all_ple[((size_t)t * num_layers + layer_idx) * ple_dim + d];
    out[idx] = apply_act(gate[idx], mode) * p;
}

__global__ void moe_router_scale_f32(
    const float* x,
    const float* __restrict__ router_scale,
    float* out,
    unsigned int seq_len,
    unsigned int hidden,
    float root_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * hidden) return;
    unsigned int d = idx % hidden;
    out[idx] = x[idx] * router_scale[d] * root_inv;
}

// On-GPU MoE softmax + deterministic top-K expert selection + renormalization + per_expert_scale.
__global__ void moe_topk_softmax_f32(
    const float* __restrict__ scores,
    const float* __restrict__ per_expert_scale,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_wts,
    unsigned int seq_len,
    unsigned int num_experts,
    unsigned int top_k
) {
    unsigned int t = blockIdx.x;
    if (t >= seq_len) return;
    unsigned int tid = threadIdx.x;
    const float* srow = scores + (size_t)t * num_experts;

    __shared__ float sm_p[256];

    // 1. Warp max
    float local_max = -1e30f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        local_max = fmaxf(local_max, srow[e]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    float max_val = __shfl_sync(0xFFFFFFFFu, local_max, 0);

    // 2. Exp + warp sum
    float local_sum = 0.0f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        float ev = expf(srow[e] - max_val);
        sm_p[e] = ev;
        local_sum += ev;
    }
    float sum_val = __shfl_sync(0xFFFFFFFFu, warp_sum(local_sum), 0);
    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        sm_p[e] *= inv_sum;
    }
    __syncwarp();

    // 3. Deterministic top-K selection (tie-breaks toward smaller expert index)
    unsigned int sel_ids[16];
    float sel_p[16];
    float w_sum = 0.0f;

    for (unsigned int k = 0u; k < top_k; ++k) {
        float best_v = -1.0f;
        unsigned int best_i = 0xFFFFFFFFu;
        for (unsigned int e = tid; e < num_experts; e += 32u) {
            float v = sm_p[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (tid == 0u) {
            if (best_i >= num_experts) {
                best_i = 0u;
                best_v = 0.0f;
            }
            sel_ids[k] = best_i;
            sel_p[k] = best_v;
            w_sum += best_v;
            sm_p[best_i] = -2.0f;
        }
        __syncwarp();
    }

    if (tid == 0u) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (unsigned int k = 0u; k < top_k; ++k) {
            unsigned int id = sel_ids[k];
            out_ids[(size_t)t * top_k + k] = id;
            out_wts[(size_t)t * top_k + k] = (sel_p[k] * inv_w) * per_expert_scale[id];
        }
    }
}

__global__ void softcap_inplace_f32(float* logits, unsigned int len, float cap) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        logits[idx] = tanhf(logits[idx] / cap) * cap;
    }
}

__global__ void argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    unsigned int* __restrict__ out_idxs,
    unsigned int len
) {
    unsigned int tid = threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xFFFFFFFFu;

    for (unsigned int i = blockIdx.x * blockDim.x + tid; i < len; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ unsigned int sm_i[8];
    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = sm_v[0];
        unsigned int bi = sm_i[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_vals[blockIdx.x] = bv;
        out_idxs[blockIdx.x] = bi;
    }
}

__global__ void argmax_stage2_f32(
    const float* __restrict__ in_vals,
    const unsigned int* __restrict__ in_idxs,
    unsigned int* __restrict__ out_idx,
    unsigned int n_blocks
) {
    unsigned int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xFFFFFFFFu;
    for (unsigned int i = tid; i < n_blocks; i += blockDim.x) {
        float v = in_vals[i];
        unsigned int idx = in_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[4];
    __shared__ unsigned int sm_i[4];
    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = sm_v[0];
        unsigned int bi = sm_i[0];
        for (unsigned int w = 1u; w < 4u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_idx[0] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

__global__ void concat_two_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * dim) return;
    unsigned int t = idx / dim;
    unsigned int d = idx % dim;
    size_t obase = (size_t)t * (2u * dim);
    Out[obase + d]       = A[idx];
    Out[obase + dim + d] = B[idx];
}

__global__ void vision_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned char* __restrict__ pad_mask,
    float* __restrict__ O,
    unsigned int num_patches,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim
) {
    unsigned int qi = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (qi >= num_patches || h >= num_heads) return;

    unsigned int tid = threadIdx.x;
    float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
    if (pad_mask[qi]) {
        for (unsigned int d = tid; d < head_dim; d += 32u) o_vec[d] = 0.0f;
        return;
    }

    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    const float* q_vec = Q + ((size_t)qi * num_heads + h) * head_dim;

    float q_reg[8];
    float o_reg[8];
    unsigned int n_elems = (head_dim + 31u) / 32u;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (unsigned int ki = 0u; ki < num_patches; ++ki) {
        if (pad_mask[ki]) continue;
        const float* k_vec = K + ((size_t)ki * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
        }
        dot = warp_sum(dot);
        float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_m = fmaxf(m_max, s);
        float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        float exp_s   = expf(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        const float* v_vec = V + ((size_t)ki * num_kv_heads + kvh) * head_dim;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        if (d < head_dim) o_vec[d] = o_reg[i] * inv_l;
    }
}

}
"#;
