//! Zero-dependency NVIDIA CUDA compute backend via dynamic `libcuda.so.1` + `libnvrtc.so` loading.
//!
//! Works out of the box on Google Colab (T4, L4, A100, H100) and any Linux NVIDIA GPU with
//! zero build-time `nvcc` requirement and zero external crates:
//! - Compiles embedded CUDA C kernels at startup for the GPU's exact `compute_XX` architecture via NVRTC.
//! - Stores weights directly in GPU VRAM (`cuMemAlloc_v2`) in compressed GGML quantized formats
//!   (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`).
//! - Uses hardware PTX `cvt.f32.f16`, 4-warp-per-block coalesced quantized GEMV/GEMM kernels,
//!   fused on-GPU dense GeGLU MLP, fused on-GPU MoE top-K execution, and FlashAttention-style
//!   warp-level vision attention.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::Mutex;

use crate::error::{Error, Result};

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUdeviceptr = u64;

type nvrtcResult = c_int;
type nvrtcProgram = *mut c_void;

const CUDA_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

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
            cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
            cuModuleUnload: load_sym(lib, "cuModuleUnload")?,
            cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
            cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
            cuCtxSynchronize: load_sym(lib, "cuCtxSynchronize")?,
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

/// Persistent GPU VRAM allocation managed by CUDA Driver API.
pub struct CudaBuffer {
    free_fn: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    set_ctx_fn: unsafe extern "C" fn(CUcontext) -> CUresult,
    ctx: CUcontext,
    ptr: CUdeviceptr,
    capacity_bytes: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.set_ctx_fn)(self.ctx);
            let _ = (self.free_fn)(self.ptr);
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

struct CudaScratch {
    a: Option<CudaBuffer>,
    b: Option<CudaBuffer>,
    c: Option<CudaBuffer>,
    d: Option<CudaBuffer>,
    e: Option<CudaBuffer>,
}

pub struct CudaBackend {
    fns: CudaFns,
    ctx: CUcontext,
    module: CUmodule,
    device_name: String,
    fn_matmul: CUfunction,
    fn_matvec: CUfunction,
    fn_matvec_quant: CUfunction,
    fn_rmsnorm: CUfunction,
    fn_geglu: CUfunction,
    fn_vision_attn: CUfunction,
    fn_moe_gate_up_geglu: CUfunction,
    fn_moe_down_reduce: CUfunction,
    lock: Mutex<CudaScratch>,
}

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
            let fn_rmsnorm = get_fn("rmsnorm_f32")?;
            let fn_geglu = get_fn("geglu_f32")?;
            let fn_vision_attn = get_fn("vision_attn_f32")?;
            let fn_moe_gate_up_geglu = get_fn("moe_gate_up_geglu_quant")?;
            let fn_moe_down_reduce = get_fn("moe_down_reduce_quant")?;

            Ok(Self {
                fns,
                ctx,
                module,
                device_name: format!("{device_name} sm_{cc_major}{cc_minor}"),
                fn_matmul,
                fn_matvec,
                fn_matvec_quant,
                fn_rmsnorm,
                fn_geglu,
                fn_vision_attn,
                fn_moe_gate_up_geglu,
                fn_moe_down_reduce,
                lock: Mutex::new(CudaScratch {
                    a: None,
                    b: None,
                    c: None,
                    d: None,
                    e: None,
                }),
            })
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn create_buffer_bytes(&self, raw: &[u8]) -> Result<CudaBuffer> {
        let bytes = raw.len().max(64).div_ceil(4) * 4;
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let mut dptr: CUdeviceptr = 0;
            check_cu(
                (self.fns.cuMemAlloc_v2)(&mut dptr, bytes),
                &format!("cuMemAlloc_v2({:.2} MB)", bytes as f64 / (1024.0 * 1024.0)),
            )?;
            if !raw.is_empty() {
                check_cu(
                    (self.fns.cuMemcpyHtoD_v2)(dptr, raw.as_ptr() as *const c_void, raw.len()),
                    "cuMemcpyHtoD_v2",
                )?;
            }
            Ok(CudaBuffer {
                free_fn: self.fns.cuMemFree_v2,
                set_ctx_fn: self.fns.cuCtxSetCurrent,
                ctx: self.ctx,
                ptr: dptr,
                capacity_bytes: bytes,
            })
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
    ) -> Result<CUdeviceptr> {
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
                    free_fn: self.fns.cuMemFree_v2,
                    set_ctx_fn: self.fns.cuCtxSetCurrent,
                    ctx: self.ctx,
                    ptr: dptr,
                    capacity_bytes: cap,
                });
            }
        }
        Ok(slot.as_ref().unwrap().ptr)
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
            let mut qt_u = qtype_id;
            let mut rb_u = row_bytes as u32;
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
                    ptr::null_mut(),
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
                    ptr::null_mut(),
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
                    ptr::null_mut(),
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
        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let a_ptr = self.ensure_scratch(&mut scratch.a, x.len() * 4)?;
            let c_ptr = self.ensure_scratch(&mut scratch.c, m * n * 4)?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(a_ptr, x.as_ptr() as *const c_void, x.len() * 4),
                "cuMemcpyHtoD_v2",
            )?;

            self.launch_linear_dev(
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

            let mut out = vec![0.0f32; m * n];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, c_ptr, m * n * 4),
                "cuMemcpyDtoH_v2",
            )?;
            Ok(out)
        }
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
        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let a_ptr = self.ensure_scratch(&mut scratch.a, x.len() * 4)?;
            let c_ptr = self.ensure_scratch(&mut scratch.c, m * n * 4)?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(a_ptr, x.as_ptr() as *const c_void, x.len() * 4),
                "cuMemcpyHtoD_v2",
            )?;

            self.launch_linear_dev(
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

            let mut out = vec![0.0f32; m * n];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, c_ptr, m * n * 4),
                "cuMemcpyDtoH_v2",
            )?;
            Ok(out)
        }
    }

    /// Fused on-GPU dense MLP: `down(act(gate(x)) * up(x))` in 1 HtoD + 4 chained launches + 1 DtoH.
    /// Eliminates 3 PCIe round-trips and intermediate `intermediate_size` host transfers per layer!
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
        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let x_ptr = self.ensure_scratch(&mut scratch.a, x.len() * 4)?;
            let g_ptr = self.ensure_scratch(&mut scratch.b, m * inter * 4)?;
            let u_ptr = self.ensure_scratch(&mut scratch.c, m * inter * 4)?;
            let act_ptr = self.ensure_scratch(&mut scratch.d, m * inter * 4)?;
            let out_ptr = self.ensure_scratch(&mut scratch.e, m * out_dim * 4)?;

            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(x_ptr, x.as_ptr() as *const c_void, x.len() * 4),
                "cuMemcpyHtoD_v2(mlp_x)",
            )?;

            self.launch_linear_dev(x_ptr, gate_w, g_ptr, m)?;
            self.launch_linear_dev(x_ptr, up_w, u_ptr, m)?;

            let mut ga = g_ptr;
            let mut ua = u_ptr;
            let mut aa = act_ptr;
            let mut len_u = (m * inter) as u32;
            let mut mode_u = if is_silu { 1u32 } else { 0u32 };
            let mut gparams: [*mut c_void; 5] = [
                &mut ga as *mut _ as *mut c_void,
                &mut ua as *mut _ as *mut c_void,
                &mut aa as *mut _ as *mut c_void,
                &mut len_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_geglu,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    gparams.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(geglu_f32)",
            )?;

            self.launch_linear_dev(act_ptr, down_w, out_ptr, m)?;

            let mut out = vec![0.0f32; m * out_dim];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr() as *mut c_void,
                    out_ptr,
                    m * out_dim * 4,
                ),
                "cuMemcpyDtoH_v2(mlp_out)",
            )?;
            Ok(out)
        }
    }

    /// Fused on-GPU MoE top-K execution for a single token: runs ALL `top_k` selected experts
    /// in just 2 GPU kernel launches (`moe_gate_up_geglu_quant` + `moe_down_reduce_quant`)
    /// with 1 HtoD (`x`) and 1 DtoH (`out`), reducing 16 PCIe round-trips per layer to 1!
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
        debug_assert_eq!(expert_weights.len(), top_k);
        debug_assert_eq!(x_tok.len(), hidden);

        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let x_ptr = self.ensure_scratch(&mut scratch.a, hidden * 4)?;
            let meta_bytes = top_k * 4 * 2; // ids[top_k] + weights[top_k]
            let meta_ptr = self.ensure_scratch(&mut scratch.b, meta_bytes.max(64))?;
            let act_ptr = self.ensure_scratch(&mut scratch.c, top_k * moe_inter * 4)?;
            let out_ptr = self.ensure_scratch(&mut scratch.d, hidden * 4)?;

            let ids_ptr = meta_ptr;
            let wts_ptr = meta_ptr + (top_k * 4) as u64;

            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(x_ptr, x_tok.as_ptr() as *const c_void, hidden * 4),
                "cuMemcpyHtoD_v2(moe_x)",
            )?;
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

            // Kernel 1: fused gate+up+GeGLU for all top_k experts in parallel
            let mut x_arg = x_ptr;
            let mut wgu_arg = gu_buf.ptr;
            let mut ids_arg = ids_ptr;
            let mut act_arg = act_ptr;
            let mut tk_u = top_k as u32;
            let mut mi_u = moe_inter as u32;
            let mut hid_u = hidden as u32;
            let mut gqt_u = gu_qtype;
            let mut grb_u = gu_row_bytes as u32;
            let mut gstride_u = gu_expert_stride as u64;
            let mut mode_u = if is_silu { 1u32 } else { 0u32 };

            let mut p1: [*mut c_void; 11] = [
                &mut x_arg as *mut _ as *mut c_void,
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
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_moe_gate_up_geglu,
                    mi_u.div_ceil(4),
                    tk_u,
                    1,
                    32,
                    4,
                    1,
                    0,
                    ptr::null_mut(),
                    p1.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(moe_gate_up_geglu_quant)",
            )?;

            // Kernel 2: fused down-projection + weighted sum across all top_k experts
            let mut wdn_arg = dn_buf.ptr;
            let mut wts_arg = wts_ptr;
            let mut out_arg = out_ptr;
            let mut dqt_u = dn_qtype;
            let mut drb_u = dn_row_bytes as u32;
            let mut dstride_u = dn_expert_stride as u64;

            let mut p2: [*mut c_void; 11] = [
                &mut act_arg as *mut _ as *mut c_void,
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
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_moe_down_reduce,
                    hid_u.div_ceil(4),
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    ptr::null_mut(),
                    p2.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(moe_down_reduce_quant)",
            )?;

            let mut out = vec![0.0f32; hidden];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, out_ptr, hidden * 4),
                "cuMemcpyDtoH_v2(moe_out)",
            )?;
            Ok(out)
        }
    }

    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let a_ptr = self.ensure_scratch(&mut scratch.a, x.len() * 4)?;
            let b_ptr = self.ensure_scratch(&mut scratch.b, dim.max(4) * 4)?;
            let c_ptr = self.ensure_scratch(&mut scratch.c, x.len() * 4)?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(a_ptr, x.as_ptr() as *const c_void, x.len() * 4),
                "cuMemcpyHtoD_v2",
            )?;
            if let Some(w) = weight {
                check_cu(
                    (self.fns.cuMemcpyHtoD_v2)(b_ptr, w.as_ptr() as *const c_void, w.len() * 4),
                    "cuMemcpyHtoD_v2",
                )?;
            }

            let mut a_arg = a_ptr;
            let mut b_arg = b_ptr;
            let mut c_arg = c_ptr;
            let mut r_u = rows as u32;
            let mut d_u = dim as u32;
            let mut eps_f = eps;
            let mut ws_u = if weight.is_some() { 1u32 } else { 0u32 };

            let mut params: [*mut c_void; 7] = [
                &mut a_arg as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut ws_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_rmsnorm,
                    r_u,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rmsnorm_f32)",
            )?;
            let mut out = vec![0.0f32; x.len()];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, c_ptr, x.len() * 4),
                "cuMemcpyDtoH_v2",
            )?;
            Ok(out)
        }
    }

    pub fn geglu(&self, gate: &[f32], up: &[f32], is_silu: bool) -> Result<Vec<f32>> {
        let len = gate.len();
        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let a_ptr = self.ensure_scratch(&mut scratch.a, len * 4)?;
            let b_ptr = self.ensure_scratch(&mut scratch.b, len * 4)?;
            let c_ptr = self.ensure_scratch(&mut scratch.c, len * 4)?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(a_ptr, gate.as_ptr() as *const c_void, len * 4),
                "cuMemcpyHtoD_v2",
            )?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(b_ptr, up.as_ptr() as *const c_void, len * 4),
                "cuMemcpyHtoD_v2",
            )?;

            let mut a_arg = a_ptr;
            let mut b_arg = b_ptr;
            let mut c_arg = c_ptr;
            let mut len_u = len as u32;
            let mut mode_u = if is_silu { 1u32 } else { 0u32 };

            let mut params: [*mut c_void; 5] = [
                &mut a_arg as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut len_u as *mut _ as *mut c_void,
                &mut mode_u as *mut _ as *mut c_void,
            ];
            check_cu(
                (self.fns.cuLaunchKernel)(
                    self.fn_geglu,
                    len_u.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(geglu_f32)",
            )?;
            let mut out = vec![0.0f32; len];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, c_ptr, len * 4),
                "cuMemcpyDtoH_v2",
            )?;
            Ok(out)
        }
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

        let mut scratch = self.lock.lock().unwrap();
        unsafe {
            check_cu((self.fns.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            let qkv_ptr = self.ensure_scratch(&mut scratch.a, q_bytes + k_bytes + v_bytes)?;
            let pad_ptr = self.ensure_scratch(&mut scratch.b, pad_u8.len().max(4))?;
            let o_ptr = self.ensure_scratch(&mut scratch.c, q_bytes)?;

            let q_ptr = qkv_ptr;
            let k_ptr = qkv_ptr + q_bytes as u64;
            let v_ptr = k_ptr + k_bytes as u64;

            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(q_ptr, q.as_ptr() as *const c_void, q_bytes),
                "cuMemcpyHtoD_v2(q)",
            )?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(k_ptr, k.as_ptr() as *const c_void, k_bytes),
                "cuMemcpyHtoD_v2(k)",
            )?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(v_ptr, v.as_ptr() as *const c_void, v_bytes),
                "cuMemcpyHtoD_v2(v)",
            )?;
            check_cu(
                (self.fns.cuMemcpyHtoD_v2)(pad_ptr, pad_u8.as_ptr() as *const c_void, pad_u8.len()),
                "cuMemcpyHtoD_v2(pad)",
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
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(vision_attn_f32)",
            )?;
            let mut out = vec![0.0f32; q.len()];
            check_cu(
                (self.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, o_ptr, q_bytes),
                "cuMemcpyDtoH_v2(o)",
            )?;
            Ok(out)
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.cuCtxSetCurrent)(self.ctx);
            if let Ok(mut s) = self.lock.lock() {
                s.a = None;
                s.b = None;
                s.c = None;
                s.d = None;
                s.e = None;
            }
            let _ = (self.fns.cuModuleUnload)(self.module);
            let _ = (self.fns.cuCtxDestroy_v2)(self.ctx);
        }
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

// Coalesced warp-level quantized dot product between `xrow[K]` and `wrow[row_bytes]`.
// All 32 lanes in a warp cooperate on the same row for 100% coalesced global memory reads.
__device__ __forceinline__ float dot_quant_warp(
    const float* __restrict__ xrow,
    const unsigned char* __restrict__ wrow,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid
) {
    float sum = 0.0f;

    if (qtype == 2u) {
        // Q4_0: 16 lanes per 32-weight block -> 2 consecutive blocks per warp iteration (100% coalesced)
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float d = f16_to_f32(read_u16(blk));
            unsigned char q = blk[2u + l16];
            const float* xb = xrow + b * 32u;
            float v0 = (float)((int)(q & 0xFu) - 8);
            float v1 = (float)((int)(q >> 4) - 8);
            float bsum = fmaf(xb[l16], v0, xb[l16 + 16u] * v1);
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 8u) {
        // Q8_0: all 32 lanes cooperate on 1 32-weight block (32 contiguous bytes + 32 contiguous floats)
        unsigned int nb = K / 32u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 34u;
            float d = (tid == 0u) ? f16_to_f32(read_u16(blk)) : 0.0f;
            d = __shfl_sync(0xFFFFFFFFu, d, 0);
            signed char q = (signed char)blk[2u + tid];
            sum = fmaf(xrow[b * 32u + tid] * (float)q, d, sum);
        }
    } else if (qtype == 1u) {
        // F16: 32 lanes stride by 32 (64 contiguous bytes per transaction)
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], f16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 30u) {
        // BF16: 32 lanes stride by 32
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], bf16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 3u) {
        // Q4_1: 16 lanes per block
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
        // Q5_0: 16 lanes per block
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
        // Q5_1: 16 lanes per block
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
        // Q4_K: 32 lanes cooperate on each 256-weight super-block (32 contiguous bytes per group)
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
        // Q5_K: 32 lanes cooperate on each 256-weight super-block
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
        // Q6_K: 32 lanes cooperate on each 256-weight super-block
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
    for (unsigned int k = tid; k < K; k += 32u) {
        sum = fmaf(X[k], wrow[k], sum);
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

// Fused MoE gate+up+GeGLU for all top_k selected experts in a single launch.
__global__ void moe_gate_up_geglu_quant(
    const float* __restrict__ X,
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
    unsigned int r = blockIdx.x * 4u + threadIdx.y;
    unsigned int k_idx = blockIdx.y;
    if (r >= moe_inter || k_idx >= top_k) return;

    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[k_idx];
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    float g = dot_quant_warp(X, w_exp + (size_t)r * row_bytes, hidden, qtype, tid);
    float u = dot_quant_warp(X, w_exp + (size_t)(r + moe_inter) * row_bytes, hidden, qtype, tid);
    if (tid == 0u) {
        float act;
        if (mode == 0u) {
            const float c = 0.7978845608028654f;
            act = 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
        } else {
            act = g / (1.0f + expf(-g));
        }
        Out_act[(size_t)k_idx * moe_inter + r] = act * u;
    }
}

// Fused MoE down-projection + weighted sum across all top_k selected experts.
__global__ void moe_down_reduce_quant(
    const float* __restrict__ Act,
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
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= hidden) return;

    unsigned int tid = threadIdx.x;
    float total = 0.0f;
    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[k_idx];
        const unsigned char* wrow = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row * row_bytes;
        const float* xrow = Act + (size_t)k_idx * moe_inter;
        float val = dot_quant_warp(xrow, wrow, moe_inter, qtype, tid);
        if (tid == 0u) {
            total = fmaf(val, exp_weights[k_idx], total);
        }
    }
    if (tid == 0u) {
        Out[row] = total;
    }
}

__global__ void rmsnorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    unsigned int rows, unsigned int D, float eps, unsigned int with_scale
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* xrow = X + (size_t)row * D;
    float* yrow = Y + (size_t)row * D;
    float ss = 0.0f;
    for (unsigned int i = tid; i < D; i += 32u) {
        float v = xrow[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
    float inv = rsqrtf(ss / (float)D + eps);
    for (unsigned int i = tid; i < D; i += 32u) {
        float v = xrow[i] * inv;
        if (with_scale) v *= W[i];
        yrow[i] = v;
    }
}

__global__ void geglu_f32(
    const float* __restrict__ G,
    const float* __restrict__ U,
    float* __restrict__ O,
    unsigned int len, unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    float g = G[idx];
    float act;
    if (mode == 0u) {
        const float k = 0.7978845608028654f;
        act = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
    } else {
        act = g / (1.0f + expf(-g));
    }
    O[idx] = act * U[idx];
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
        float exp_old = expf(m_max - new_m);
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
