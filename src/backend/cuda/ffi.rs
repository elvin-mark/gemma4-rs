//! Dynamic `libcuda.so.1` + `libnvrtc.so` FFI bindings, RAII handles, and NVRTC PTX compilation.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::ptr;
use std::sync::Arc;

use crate::error::{Error, Result};

const CUDA_KERNELS_SRC: &str = include_str!("kernels.cu");

pub(super) type CUresult = c_int;
pub(super) type CUdevice = c_int;
pub(super) type CUcontext = *mut c_void;
pub(super) type CUmodule = *mut c_void;
pub(super) type CUfunction = *mut c_void;
pub(super) type CUstream = *mut c_void;
pub(super) type CUgraph = *mut c_void;
pub(super) type CUgraphExec = *mut c_void;
pub(crate) type CUdeviceptr = u64;

pub(super) type nvrtcResult = c_int;
pub(super) type nvrtcProgram = *mut c_void;

pub(super) const CUDA_SUCCESS: CUresult = 0;
pub(super) const NVRTC_SUCCESS: nvrtcResult = 0;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(super) const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
pub(super) const RTLD_NOW: c_int = 2;

pub(super) struct CudaFns {
    pub(super) cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub(super) cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub(super) cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub(super) cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub(super) cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub(super) cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub(super) cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub(super) cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub(super) cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub(super) cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub(super) cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub(super) cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub(super) cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub(super) cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub(super) cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub(super) cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub(super) cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub(super) cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub(super) cuLaunchKernel: unsafe extern "C" fn(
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
    pub(super) cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    // Optional CUDA 10+ Graph APIs (gracefully absent on older drivers)
    pub(super) cuStreamBeginCapture_v2: Option<unsafe extern "C" fn(CUstream, c_int) -> CUresult>,
    pub(super) cuStreamEndCapture: Option<unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult>,
    pub(super) cuGraphInstantiate_v2: Option<
        unsafe extern "C" fn(
            *mut CUgraphExec,
            CUgraph,
            *mut *mut c_void,
            *mut c_char,
            usize,
        ) -> CUresult,
    >,
    pub(super) cuGraphLaunch: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult>,
    pub(super) cuGraphDestroy: Option<unsafe extern "C" fn(CUgraph) -> CUresult>,
    pub(super) cuGraphExecDestroy: Option<unsafe extern "C" fn(CUgraphExec) -> CUresult>,
    // Optional pinned host memory APIs for true async DMA HtoD/DtoH
    pub(super) cuMemHostAlloc:
        Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult>,
    pub(super) cuMemFreeHost: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
}

pub(super) struct NvrtcFns {
    pub(super) nvrtcCreateProgram: unsafe extern "C" fn(
        *mut nvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> nvrtcResult,
    pub(super) nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult,
    pub(super) nvrtcCompileProgram:
        unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult,
    pub(super) nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub(super) nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    pub(super) nvrtcGetProgramLogSize:
        unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub(super) nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)
        .map_err(|e| Error::Backend(format!("invalid CUDA/NVRTC symbol name '{name}': {e}")))?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing CUDA/NVRTC symbol {name}")));
    }
    // SAFETY: `dlsym` returned a non-null symbol pointer matching the C ABI function pointer type `T`.
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn try_load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `dlsym` returned a non-null symbol pointer matching the C ABI function pointer type `T`.
        Some(std::mem::transmute_copy(&ptr))
    }
}

unsafe fn open_first(names: &[&str]) -> Option<*mut c_void> {
    for &name in names {
        let Ok(cs) = CString::new(name) else {
            continue;
        };
        let h = dlopen(cs.as_ptr(), RTLD_NOW);
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

impl CudaFns {
    pub(super) unsafe fn load() -> Result<Self> {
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
    pub(super) unsafe fn load() -> Result<Self> {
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
pub(super) struct CudaContextHandle {
    pub(super) ctx: CUcontext,
    pub(super) module: CUmodule,
    pub(super) stream: CUstream,
    pub(super) set_ctx_fn: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub(super) free_fn: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub(super) destroy_stream_fn: unsafe extern "C" fn(CUstream) -> CUresult,
    pub(super) unload_module_fn: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub(super) destroy_ctx_fn: unsafe extern "C" fn(CUcontext) -> CUresult,
}

// SAFETY: CUDA primary contexts and streams are thread-safe handles; all stream submissions
// on `CudaContextHandle::stream` are serialized by `CudaBackend::lock`.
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
    pub(super) handle: Arc<CudaContextHandle>,
    pub(super) exec: CUgraphExec,
    pub(super) destroy_fn: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

// SAFETY: `CUgraphExec` is an immutable instantiated graph launched only under `CudaBackend::lock`.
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
    pub(super) handle: Arc<CudaContextHandle>,
    pub(super) ptr: CUdeviceptr,
    pub(super) capacity_bytes: usize,
}

// SAFETY: `CudaBuffer` holds an Arc to the owning `CudaContextHandle`; mutations are serialized
// by `CudaBackend::lock` and reads of immutable weight buffers are thread-safe.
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

pub(super) const NUM_SCRATCH_SLOTS: usize = 25;
pub(super) const PINNED_STAGING_BYTES: usize = 128 * 1024;
pub(super) const PINNED_OFF_H: usize = 0; // [0 .. 32 KB) for single-token inputs_embeds
pub(super) const PINNED_MAX_H: usize = 32 * 1024;
pub(super) const PINNED_OFF_PLE: usize = 32 * 1024; // [32 KB .. 124 KB) for single-token token_ple
pub(super) const PINNED_MAX_PLE: usize = 92 * 1024;
pub(super) const PINNED_OFF_STEP_POS: usize = 124 * 1024; // 4 bytes
pub(super) const PINNED_OFF_ARGMAX: usize = 124 * 1024 + 8; // 4 bytes

pub(super) struct CudaPinnedStaging {
    pub(super) handle: Arc<CudaContextHandle>,
    pub(super) ptr: *mut u8,
    pub(super) free_fn: unsafe extern "C" fn(*mut c_void) -> CUresult,
}

// SAFETY: `CudaPinnedStaging` is owned inside `CudaScratch` and accessed exclusively while holding `CudaBackend::lock`.
unsafe impl Send for CudaPinnedStaging {}

impl Drop for CudaPinnedStaging {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.handle.set_ctx_fn)(self.handle.ctx);
            let _ = (self.free_fn)(self.ptr as *mut c_void);
        }
    }
}

pub(super) fn validate_cuda_qtype(qtype_id: u32) -> Result<()> {
    match qtype_id {
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30 => Ok(()),
        _ => Err(Error::Backend(format!(
            "unsupported GGML quantization type id {qtype_id} for CUDA backend"
        ))),
    }
}

pub(super) fn check_cu(res: CUresult, name: &str) -> Result<()> {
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

pub(super) unsafe fn compile_cuda_ptx(
    nvrtc: &NvrtcFns,
    cc_major: c_int,
    cc_minor: c_int,
) -> Result<Vec<u8>> {
    let src = CString::new(CUDA_KERNELS_SRC)
        .map_err(|e| Error::Backend(format!("CUDA kernel source contains NUL byte: {e}")))?;
    let name = c"gemma4_kernels.cu";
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

    let arch_flag = CString::new(format!("--gpu-architecture=compute_{cc_major}{cc_minor}"))
        .map_err(|e| Error::Backend(format!("invalid CUDA arch flag: {e}")))?;
    let fast_math = c"--use_fast_math";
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
