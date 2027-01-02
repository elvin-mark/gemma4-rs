//! Zero-dependency Apple Metal GPU compute backend via dynamic `Metal.framework`
//! and `libobjc.A.dylib` loading (Apple Silicon unified memory).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

mod ffi;
pub(crate) mod session;

pub use ffi::MetalBuffer;
use ffi::{
    AutoreleasePoolGuard, Id, MTLSize, MetalContextHandle, ObjcFns, Sel,
    MTL_RESOURCE_STORAGE_MODE_SHARED,
};
pub(crate) use session::{
    MetalSession, METAL_SCRATCH_ARGMAX_OUT, METAL_SCRATCH_ARGMAX_TMP, METAL_SCRATCH_ATTN_OUT,
    METAL_SCRATCH_ATTN_SPLIT, METAL_SCRATCH_FF_OUT, METAL_SCRATCH_H, METAL_SCRATCH_K,
    METAL_SCRATCH_LOGITS, METAL_SCRATCH_MLP_ACT, METAL_SCRATCH_MLP_UP, METAL_SCRATCH_MOE_H1,
    METAL_SCRATCH_MOE_META, METAL_SCRATCH_MOE_SCORES, METAL_SCRATCH_MOE_X2, METAL_SCRATCH_NORMED,
    METAL_SCRATCH_PLE_ALL, METAL_SCRATCH_PLE_TOK, METAL_SCRATCH_Q, METAL_SCRATCH_TMP,
    METAL_SCRATCH_V, METAL_SCRATCH_VIS_BIDS,
};

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::formats::SharedBytes;

const MSL_KERNELS_SRC: &str = include_str!("shaders.metal");

const NUM_METAL_SCRATCH: usize = 24;

/// Lightweight descriptor for a Metal-resident weight matrix.
#[derive(Clone, Copy)]
pub struct MetalWeightDesc<'a> {
    pub buf: &'a MetalBuffer,
    pub byte_offset: usize,
    pub quant: Option<(u32, usize)>, // (qtype_id, row_bytes)
    pub out_features: usize,
    pub in_features: usize,
}

struct MetalScratch {
    slots: [Option<MetalBuffer>; NUM_METAL_SCRATCH],
}

impl MetalScratch {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
        }
    }
}

pub struct MetalBackend {
    handle: Arc<MetalContextHandle>,
    device_name: String,
    page_size: usize,
    max_buffer_length: usize,
    recommended_max_working_set_size: usize,
    has_unified_memory: bool,
    sel_cmd_buf: Sel,
    sel_comp_enc: Sel,
    sel_set_pso: Sel,
    sel_set_buf: Sel,
    sel_set_bytes: Sel,
    sel_dispatch: Sel,
    sel_end_enc: Sel,
    sel_commit: Sel,
    sel_wait: Sel,
    sel_new_buf_len: Sel,
    sel_new_buf_bytes: Sel,
    sel_new_buf_no_copy: Sel,
    pso_matmul_f32: Id,
    pso_matvec_f32: Id,
    pso_matvec_quant: Id,
    pso_matvec_q4_0_fast: Id,
    pso_matvec_q8_0_fast: Id,
    pso_matvec_q4_0_batch: Id,
    pso_matvec_q8_0_batch: Id,
    pso_mlp_gate_up_geglu: Id,
    pso_mlp_gate_up_geglu_q4_0_batch: Id,
    pso_moe_gate_up_geglu: Id,
    pso_moe_down_reduce: Id,
    pso_rmsnorm: Id,
    pso_rmsnorm_residual_add: Id,
    pso_rmsnorm_rope_kv: Id,
    pso_rmsnorm_rope_kv_q8_0: Id,
    pso_geglu: Id,
    pso_vision_attn: Id,
    pso_gqa_attn: Id,
    pso_gqa_attn_split: Id,
    pso_gqa_attn_split_gqa: Id,
    pso_gqa_attn_q8_0: Id,
    pso_gqa_attn_split_q8_0: Id,
    pso_gqa_attn_split_gqa_q8_0: Id,
    pso_gqa_attn_reduce: Id,
    pso_scale_inplace: Id,
    pso_ple_combine: Id,
    pso_ple_gate_act_mul: Id,
    pso_moe_router_scale: Id,
    pso_moe_topk_softmax: Id,
    pso_softcap_inplace: Id,
    pso_argmax_stage1: Id,
    pso_argmax_stage2: Id,
    scratch: Mutex<MetalScratch>,
}

// SAFETY: All pipeline states are immutable after init and scratch buffer access is serialized by `scratch`.
unsafe impl Send for MetalBackend {}
unsafe impl Sync for MetalBackend {}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        if let Ok(mut s) = self.scratch.lock() {
            for slot in &mut s.slots {
                *slot = None;
            }
        }
        unsafe {
            for pso in [
                self.pso_matmul_f32,
                self.pso_matvec_f32,
                self.pso_matvec_quant,
                self.pso_matvec_q4_0_fast,
                self.pso_matvec_q8_0_fast,
                self.pso_matvec_q4_0_batch,
                self.pso_matvec_q8_0_batch,
                self.pso_mlp_gate_up_geglu,
                self.pso_mlp_gate_up_geglu_q4_0_batch,
                self.pso_moe_gate_up_geglu,
                self.pso_moe_down_reduce,
                self.pso_rmsnorm,
                self.pso_rmsnorm_residual_add,
                self.pso_rmsnorm_rope_kv,
                self.pso_rmsnorm_rope_kv_q8_0,
                self.pso_geglu,
                self.pso_vision_attn,
                self.pso_gqa_attn,
                self.pso_gqa_attn_split,
                self.pso_gqa_attn_split_gqa,
                self.pso_gqa_attn_q8_0,
                self.pso_gqa_attn_split_q8_0,
                self.pso_gqa_attn_split_gqa_q8_0,
                self.pso_gqa_attn_reduce,
                self.pso_scale_inplace,
                self.pso_ple_combine,
                self.pso_ple_gate_act_mul,
                self.pso_moe_router_scale,
                self.pso_moe_topk_softmax,
                self.pso_softcap_inplace,
                self.pso_argmax_stage1,
                self.pso_argmax_stage2,
            ] {
                self.handle.fns.release(pso);
            }
        }
    }
}

impl MetalBackend {
    pub fn new() -> Result<Self> {
        unsafe {
            let fns = ObjcFns::load()?;

            // Create an autorelease pool for startup NSString / NSError temporaries
            let pool_cls = fns.class("NSAutoreleasePool");
            let pool = fns.msg0(fns.msg0(pool_cls, fns.sel("alloc")), fns.sel("init"));

            let device = (fns.mtl_create_default_device)();
            if device.is_null() {
                fns.msg0_void(pool, fns.sel("drain"));
                return Err(Error::Backend("no Metal GPU device available".into()));
            }

            let name_ns = fns.msg0(device, fns.sel("name"));
            let device_name = fns.nsstring_to_rust(name_ns);

            let queue = fns.msg0(device, fns.sel("newCommandQueue"));
            if queue.is_null() {
                fns.release(device);
                fns.msg0_void(pool, fns.sel("drain"));
                return Err(Error::Backend("MTLDevice newCommandQueue failed".into()));
            }

            // Compile embedded MSL shaders at startup
            let src_ns = fns.nsstring(MSL_KERNELS_SRC);
            let mut err_ns: Id = ptr::null_mut();
            let library = fns.msg3_lib(
                device,
                fns.sel("newLibraryWithSource:options:error:"),
                src_ns,
                ptr::null_mut(),
                &mut err_ns,
            );
            if library.is_null() {
                let err_desc = if !err_ns.is_null() {
                    let desc = fns.msg0(err_ns, fns.sel("localizedDescription"));
                    fns.nsstring_to_rust(desc)
                } else {
                    "unknown MSL compilation error".into()
                };
                fns.release(queue);
                fns.release(device);
                fns.msg0_void(pool, fns.sel("drain"));
                return Err(Error::Backend(format!(
                    "Metal shader compile failed: {err_desc}"
                )));
            }

            let make_pso = |fn_name: &str| -> Result<Id> {
                let fn_ns = fns.nsstring(fn_name);
                let func = fns.msg1_ptr(
                    library,
                    fns.sel("newFunctionWithName:"),
                    fn_ns as *const c_void,
                );
                if func.is_null() {
                    return Err(Error::Backend(format!(
                        "Metal kernel function '{fn_name}' not found"
                    )));
                }
                let mut e: Id = ptr::null_mut();
                let pso = fns.msg2_id(
                    device,
                    fns.sel("newComputePipelineStateWithFunction:error:"),
                    func,
                    &mut e,
                );
                fns.release(func);
                if pso.is_null() {
                    let msg = if !e.is_null() {
                        fns.nsstring_to_rust(fns.msg0(e, fns.sel("localizedDescription")))
                    } else {
                        "unknown pipeline error".into()
                    };
                    return Err(Error::Backend(format!(
                        "Metal pipeline '{fn_name}' failed: {msg}"
                    )));
                }
                Ok(pso)
            };

            let pso_matmul_f32 = make_pso("matmul_f32")?;
            let pso_matvec_f32 = make_pso("matvec_f32")?;
            let simd_width = fns.msg0_usize(pso_matvec_f32, fns.sel("threadExecutionWidth"));
            if simd_width != 32 {
                fns.release(pso_matvec_f32);
                fns.release(pso_matmul_f32);
                fns.release(library);
                fns.release(queue);
                fns.release(device);
                fns.msg0_void(pool, fns.sel("drain"));
                return Err(Error::Backend(format!(
                    "Metal GPU threadExecutionWidth={simd_width} != 32 is not supported by simdgroup_sum kernels"
                )));
            }
            let pso_matvec_quant = make_pso("matvec_quant")?;
            let pso_matvec_q4_0_fast = make_pso("matvec_q4_0_fast")?;
            let pso_matvec_q8_0_fast = make_pso("matvec_q8_0_fast")?;
            let pso_matvec_q4_0_batch = make_pso("matvec_q4_0_batch")?;
            let pso_matvec_q8_0_batch = make_pso("matvec_q8_0_batch")?;
            let pso_mlp_gate_up_geglu = make_pso("mlp_gate_up_geglu")?;
            let pso_mlp_gate_up_geglu_q4_0_batch = make_pso("mlp_gate_up_geglu_q4_0_batch")?;
            let pso_moe_gate_up_geglu = make_pso("moe_gate_up_geglu_quant")?;
            let pso_moe_down_reduce = make_pso("moe_down_reduce_quant")?;
            let pso_rmsnorm = make_pso("rmsnorm_f32")?;
            let pso_rmsnorm_residual_add = make_pso("rmsnorm_residual_add_f32")?;
            let pso_rmsnorm_rope_kv = make_pso("rmsnorm_rope_kv_f32")?;
            let pso_rmsnorm_rope_kv_q8_0 = make_pso("rmsnorm_rope_kv_q8_0")?;
            let pso_geglu = make_pso("geglu_f32")?;
            let pso_vision_attn = make_pso("vision_attn_f32")?;
            let pso_gqa_attn = make_pso("gqa_attn_f16")?;
            let pso_gqa_attn_split = make_pso("gqa_attn_split_f16")?;
            let pso_gqa_attn_split_gqa = make_pso("gqa_attn_split_gqa_f16")?;
            let pso_gqa_attn_q8_0 = make_pso("gqa_attn_q8_0")?;
            let pso_gqa_attn_split_q8_0 = make_pso("gqa_attn_split_q8_0")?;
            let pso_gqa_attn_split_gqa_q8_0 = make_pso("gqa_attn_split_gqa_q8_0")?;
            let pso_gqa_attn_reduce = make_pso("gqa_attn_reduce_f32")?;
            let pso_scale_inplace = make_pso("scale_inplace_f32")?;
            let pso_ple_combine = make_pso("ple_combine_f32")?;
            let pso_ple_gate_act_mul = make_pso("ple_gate_act_mul_f32")?;
            let pso_moe_router_scale = make_pso("moe_router_scale_f32")?;
            let pso_moe_topk_softmax = make_pso("moe_topk_softmax_f32")?;
            let pso_softcap_inplace = make_pso("softcap_inplace_f32")?;
            let pso_argmax_stage1 = make_pso("argmax_stage1_f32")?;
            let pso_argmax_stage2 = make_pso("argmax_stage2_f32")?;

            let max_buffer_length = fns.msg0_usize(device, fns.sel("maxBufferLength"));
            let recommended_max_working_set_size =
                fns.msg0_u64(device, fns.sel("recommendedMaxWorkingSetSize")) as usize;
            let has_unified_memory = fns.msg0_bool(device, fns.sel("hasUnifiedMemory"));
            let page_size = query_os_page_size();

            let sel_release = fns.sel("release");
            let sel_contents = fns.sel("contents");
            let sel_cmd_buf = fns.sel("commandBuffer");
            let sel_comp_enc = fns.sel("computeCommandEncoder");
            let sel_set_pso = fns.sel("setComputePipelineState:");
            let sel_set_buf = fns.sel("setBuffer:offset:atIndex:");
            let sel_set_bytes = fns.sel("setBytes:length:atIndex:");
            let sel_dispatch = fns.sel("dispatchThreadgroups:threadsPerThreadgroup:");
            let sel_end_enc = fns.sel("endEncoding");
            let sel_commit = fns.sel("commit");
            let sel_wait = fns.sel("waitUntilCompleted");
            let sel_new_buf_len = fns.sel("newBufferWithLength:options:");
            let sel_new_buf_bytes = fns.sel("newBufferWithBytes:length:options:");
            let sel_new_buf_no_copy =
                fns.sel("newBufferWithBytesNoCopy:length:options:deallocator:");

            fns.msg0_void(pool, fns.sel("drain"));

            let handle = Arc::new(MetalContextHandle {
                fns,
                device,
                queue,
                library,
                sel_release,
                sel_contents,
            });

            Ok(Self {
                handle,
                device_name,
                page_size,
                max_buffer_length,
                recommended_max_working_set_size,
                has_unified_memory,
                sel_cmd_buf,
                sel_comp_enc,
                sel_set_pso,
                sel_set_buf,
                sel_set_bytes,
                sel_dispatch,
                sel_end_enc,
                sel_commit,
                sel_wait,
                sel_new_buf_len,
                sel_new_buf_bytes,
                sel_new_buf_no_copy,
                pso_matmul_f32,
                pso_matvec_f32,
                pso_matvec_quant,
                pso_matvec_q4_0_fast,
                pso_matvec_q8_0_fast,
                pso_matvec_q4_0_batch,
                pso_matvec_q8_0_batch,
                pso_mlp_gate_up_geglu,
                pso_mlp_gate_up_geglu_q4_0_batch,
                pso_moe_gate_up_geglu,
                pso_moe_down_reduce,
                pso_rmsnorm,
                pso_rmsnorm_residual_add,
                pso_rmsnorm_rope_kv,
                pso_rmsnorm_rope_kv_q8_0,
                pso_geglu,
                pso_vision_attn,
                pso_gqa_attn,
                pso_gqa_attn_split,
                pso_gqa_attn_split_gqa,
                pso_gqa_attn_q8_0,
                pso_gqa_attn_split_q8_0,
                pso_gqa_attn_split_gqa_q8_0,
                pso_gqa_attn_reduce,
                pso_scale_inplace,
                pso_ple_combine,
                pso_ple_gate_act_mul,
                pso_moe_router_scale,
                pso_moe_topk_softmax,
                pso_softcap_inplace,
                pso_argmax_stage1,
                pso_argmax_stage2,
                scratch: Mutex::new(MetalScratch::new()),
            })
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn recommended_max_working_set_size(&self) -> usize {
        self.recommended_max_working_set_size
    }

    pub fn has_unified_memory(&self) -> bool {
        self.has_unified_memory
    }

    /// Begin a single-command-buffer GPU-resident Metal session.
    pub(crate) fn begin_session(&self) -> Result<MetalSession<'_>> {
        MetalSession::new(self)
    }

    /// Create a Metal buffer from `SharedBytes`, using zero-copy `newBufferWithBytesNoCopy`
    /// when backed by a page-aligned `mmap` region on unified memory (saving RAM and load time
    /// on 8 GB Macs like MacBook Neo), with transparent copy fallback otherwise.
    /// Returns `(buffer, byte_offset)` where `byte_offset` is the tensor's start inside `buffer`.
    pub fn create_buffer_from_shared(&self, raw: &SharedBytes) -> Result<(MetalBuffer, usize)> {
        if self.has_unified_memory {
            if let Some((aligned_ptr, aligned_len, offset)) =
                raw.mmap_page_aligned_range(self.page_size)
            {
                if aligned_len <= self.max_buffer_length {
                    let buf = unsafe {
                        self.handle.fns.new_buf_bytes_no_copy(
                            self.handle.device,
                            self.sel_new_buf_no_copy,
                            aligned_ptr as *mut c_void,
                            aligned_len,
                            MTL_RESOURCE_STORAGE_MODE_SHARED,
                            ptr::null(),
                        )
                    };
                    if !buf.is_null() {
                        return Ok((
                            MetalBuffer {
                                handle: Arc::clone(&self.handle),
                                buf,
                                capacity_bytes: aligned_len,
                                _backing: Some(raw.clone()),
                            },
                            offset,
                        ));
                    }
                }
            }
        }
        Ok((self.create_buffer_bytes(raw.as_slice())?, 0))
    }

    pub fn create_buffer_bytes(&self, data: &[u8]) -> Result<MetalBuffer> {
        let actual_len = if data.is_empty() { 16 } else { data.len() };
        unsafe {
            let buf = if data.is_empty() {
                self.handle.fns.new_buf_len(
                    self.handle.device,
                    self.sel_new_buf_len,
                    actual_len,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            } else {
                self.handle.fns.new_buf_bytes(
                    self.handle.device,
                    self.sel_new_buf_bytes,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            };
            if buf.is_null() {
                return Err(Error::Backend(format!(
                    "Metal buffer allocation failed ({:.2} MB)",
                    actual_len as f64 / (1024.0 * 1024.0)
                )));
            }
            Ok(MetalBuffer {
                handle: Arc::clone(&self.handle),
                buf,
                capacity_bytes: actual_len,
                _backing: None,
            })
        }
    }

    pub fn create_buffer_f32(&self, data: &[f32]) -> Result<MetalBuffer> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.create_buffer_bytes(bytes)
    }

    fn ensure_scratch<'a>(
        &self,
        slot: &'a mut Option<MetalBuffer>,
        need_bytes: usize,
    ) -> Result<&'a MetalBuffer> {
        let realloc = match slot {
            Some(b) => b.capacity_bytes < need_bytes,
            None => true,
        };
        if realloc {
            const LINEAR_STEP: usize = 16 * 1024 * 1024;
            let need = need_bytes.max(4096);
            let cap = if need <= LINEAR_STEP {
                need.next_power_of_two()
            } else {
                need.div_ceil(LINEAR_STEP) * LINEAR_STEP
            };
            *slot = None;
            let buf = unsafe {
                self.handle.fns.new_buf_len(
                    self.handle.device,
                    self.sel_new_buf_len,
                    cap,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            };
            if buf.is_null() {
                return Err(Error::Backend(format!(
                    "Metal scratch allocation failed ({:.2} MB)",
                    cap as f64 / (1024.0 * 1024.0)
                )));
            }
            *slot = Some(MetalBuffer {
                handle: Arc::clone(&self.handle),
                buf,
                capacity_bytes: cap,
                _backing: None,
            });
        }
        slot.as_ref()
            .ok_or_else(|| Error::Backend("Metal scratch buffer missing".into()))
    }

    /// Free any cached Metal scratch buffers larger than `max_keep_bytes`.
    pub fn trim_scratch(&self, max_keep_bytes: usize) {
        if let Ok(mut sc) = self.scratch.lock() {
            for slot in &mut sc.slots {
                if slot
                    .as_ref()
                    .is_some_and(|b| b.capacity_bytes > max_keep_bytes)
                {
                    *slot = None;
                }
            }
        }
    }

    unsafe fn begin_cmd(&self) -> Result<(AutoreleasePoolGuard<'_>, Id, Id)> {
        let pool = (self.handle.fns.objc_autoreleasePoolPush)();
        let guard = AutoreleasePoolGuard {
            fns: &self.handle.fns,
            pool,
        };
        let cmd = self.handle.fns.msg0(self.handle.queue, self.sel_cmd_buf);
        if cmd.is_null() {
            return Err(Error::Backend("Metal commandBuffer failed".into()));
        }
        let enc = self.handle.fns.msg0(cmd, self.sel_comp_enc);
        if enc.is_null() {
            return Err(Error::Backend("Metal computeCommandEncoder failed".into()));
        }
        Ok((guard, cmd, enc))
    }

    unsafe fn finish_cmd(&self, cmd: Id, enc: Id) {
        self.handle.fns.msg0_void(enc, self.sel_end_enc);
        self.handle.fns.msg0_void(cmd, self.sel_commit);
        self.handle.fns.msg0_void(cmd, self.sel_wait);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nt_resident(
        &self,
        x: &[f32],
        w_gpu: &MetalBuffer,
        w_byte_offset: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, ..] = &mut sc.slots;
        let x_buf = self.ensure_scratch(s0, x.len() * 4)?;
        let y_buf = self.ensure_scratch(s1, m * n * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.contents_mut(), x.len() * 4);
            let (_pool, cmd, enc) = self.begin_cmd()?;
            let dims = [m as u32, n as u32, k as u32, 0u32];
            if m == 1 {
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matvec_f32);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    dims.as_ptr() as *const c_void,
                    std::mem::size_of_val(&dims),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matmul_f32);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    dims.as_ptr() as *const c_void,
                    std::mem::size_of_val(&dims),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; m * n];
            ptr::copy_nonoverlapping(y_buf.contents_mut() as *const f32, out.as_mut_ptr(), m * n);
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nt_quantized_resident(
        &self,
        x: &[f32],
        w_gpu: &MetalBuffer,
        w_byte_offset: usize,
        m: usize,
        n: usize,
        k: usize,
        qtype_id: u32,
        row_bytes: usize,
    ) -> Result<Vec<f32>> {
        validate_metal_qtype(qtype_id)?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, ..] = &mut sc.slots;
        let x_buf = self.ensure_scratch(s0, x.len() * 4)?;
        let y_buf = self.ensure_scratch(s1, m * n * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.contents_mut(), x.len() * 4);
            let (_pool, cmd, enc) = self.begin_cmd()?;
            let params = [
                m as u32,
                n as u32,
                k as u32,
                qtype_id,
                row_bytes as u32,
                0u32,
            ];
            if m >= 2 && (qtype_id == 2 || qtype_id == 8) && k.is_multiple_of(32) {
                let pso = if qtype_id == 2 {
                    self.pso_matvec_q4_0_batch
                } else {
                    self.pso_matvec_q8_0_batch
                };
                self.handle.fns.msg1_void(enc, self.sel_set_pso, pso);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    params.as_ptr() as *const c_void,
                    std::mem::size_of_val(&params),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
            } else if m == 1 && qtype_id == 2 && k.is_multiple_of(32) {
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matvec_q4_0_fast);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    params.as_ptr() as *const c_void,
                    std::mem::size_of_val(&params),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matvec_q8_0_fast);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    params.as_ptr() as *const c_void,
                    std::mem::size_of_val(&params),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matvec_quant);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, w_gpu.raw(), w_byte_offset, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    params.as_ptr() as *const c_void,
                    std::mem::size_of_val(&params),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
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
            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; m * n];
            ptr::copy_nonoverlapping(y_buf.contents_mut() as *const f32, out.as_mut_ptr(), m * n);
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mlp_geglu_resident(
        &self,
        x: &[f32],
        gate_buf: &MetalBuffer,
        gate_off: usize,
        gate_qtype: u32,
        gate_rb: usize,
        up_buf: &MetalBuffer,
        up_off: usize,
        down_buf: &MetalBuffer,
        down_off: usize,
        down_qtype: u32,
        down_rb: usize,
        m: usize,
        inter: usize,
        hidden: usize,
        is_silu: bool,
    ) -> Result<Vec<f32>> {
        validate_metal_qtype(gate_qtype)?;
        validate_metal_qtype(down_qtype)?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, ..] = &mut sc.slots;
        let x_buf = self.ensure_scratch(s0, x.len() * 4)?;
        let act_buf = self.ensure_scratch(s1, m * inter * 4)?;
        let out_buf = self.ensure_scratch(s2, m * hidden * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.contents_mut(), x.len() * 4);
            let (_pool, cmd, enc) = self.begin_cmd()?;

            // 1. Fused gate + up + GeGLU/SwiGLU
            let p1 = [
                m as u32,
                inter as u32,
                hidden as u32,
                gate_qtype,
                gate_rb as u32,
                if is_silu { 1u32 } else { 0u32 },
            ];
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_mlp_gate_up_geglu);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, gate_buf.raw(), gate_off, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, up_buf.raw(), up_off, 2);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 3);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                p1.as_ptr() as *const c_void,
                std::mem::size_of_val(&p1),
                4,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
                MTLSize {
                    width: inter.div_ceil(4),
                    height: m,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );

            // 2. Down projection in the same command buffer (zero sync in between!)
            let p2 = [
                m as u32,
                hidden as u32,
                inter as u32,
                down_qtype,
                down_rb as u32,
                0u32,
            ];
            if down_qtype == 0 {
                let d2 = [m as u32, hidden as u32, inter as u32, 0u32];
                if m == 1 {
                    self.handle
                        .fns
                        .msg1_void(enc, self.sel_set_pso, self.pso_matvec_f32);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 0);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, down_buf.raw(), down_off, 1);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, out_buf.raw(), 0, 2);
                    self.handle.fns.set_bytes(
                        enc,
                        self.sel_set_bytes,
                        d2.as_ptr() as *const c_void,
                        std::mem::size_of_val(&d2),
                        3,
                    );
                    self.handle.fns.dispatch_threadgroups(
                        enc,
                        self.sel_dispatch,
                        MTLSize {
                            width: hidden.div_ceil(4),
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
                    self.handle
                        .fns
                        .msg1_void(enc, self.sel_set_pso, self.pso_matmul_f32);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 0);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, down_buf.raw(), down_off, 1);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, out_buf.raw(), 0, 2);
                    self.handle.fns.set_bytes(
                        enc,
                        self.sel_set_bytes,
                        d2.as_ptr() as *const c_void,
                        std::mem::size_of_val(&d2),
                        3,
                    );
                    self.handle.fns.dispatch_threadgroups(
                        enc,
                        self.sel_dispatch,
                        MTLSize {
                            width: hidden.div_ceil(16),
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
            } else {
                self.handle
                    .fns
                    .msg1_void(enc, self.sel_set_pso, self.pso_matvec_quant);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 0);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, down_buf.raw(), down_off, 1);
                self.handle
                    .fns
                    .set_buffer(enc, self.sel_set_buf, out_buf.raw(), 0, 2);
                self.handle.fns.set_bytes(
                    enc,
                    self.sel_set_bytes,
                    p2.as_ptr() as *const c_void,
                    std::mem::size_of_val(&p2),
                    3,
                );
                self.handle.fns.dispatch_threadgroups(
                    enc,
                    self.sel_dispatch,
                    MTLSize {
                        width: hidden.div_ceil(4),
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

            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; m * hidden];
            ptr::copy_nonoverlapping(
                out_buf.contents_mut() as *const f32,
                out.as_mut_ptr(),
                m * hidden,
            );
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_top_k_quantized_resident(
        &self,
        x_tok: &[f32],
        gu_buf: &MetalBuffer,
        gu_byte_offset: usize,
        gu_qtype: u32,
        gu_row_bytes: usize,
        gu_expert_stride: usize,
        dn_buf: &MetalBuffer,
        dn_byte_offset: usize,
        dn_qtype: u32,
        dn_row_bytes: usize,
        dn_expert_stride: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        hidden: usize,
        moe_inter: usize,
        is_silu: bool,
    ) -> Result<Vec<f32>> {
        validate_metal_qtype(gu_qtype)?;
        validate_metal_qtype(dn_qtype)?;
        let top_k = expert_ids.len();
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, s3, s4, ..] = &mut sc.slots;
        let x_buf = self.ensure_scratch(s0, hidden * 4)?;
        let ids_buf = self.ensure_scratch(s1, (top_k * 4).max(16))?;
        let wts_buf = self.ensure_scratch(s2, (top_k * 4).max(16))?;
        let act_buf = self.ensure_scratch(s3, top_k * moe_inter * 4)?;
        let out_buf = self.ensure_scratch(s4, hidden * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(
                x_tok.as_ptr() as *const u8,
                x_buf.contents_mut(),
                hidden * 4,
            );
            ptr::copy_nonoverlapping(
                expert_ids.as_ptr() as *const u8,
                ids_buf.contents_mut(),
                top_k * 4,
            );
            ptr::copy_nonoverlapping(
                expert_weights.as_ptr() as *const u8,
                wts_buf.contents_mut(),
                top_k * 4,
            );

            let (_pool, cmd, enc) = self.begin_cmd()?;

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

            let p1 = MoeParams {
                seq_len: 1,
                top_k: top_k as u32,
                moe_inter: moe_inter as u32,
                hidden: hidden as u32,
                qtype: gu_qtype,
                row_bytes: gu_row_bytes as u32,
                mode: if is_silu { 1 } else { 0 },
                _pad: 0,
                expert_stride: gu_expert_stride as u64,
            };
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_moe_gate_up_geglu);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, gu_buf.raw(), gu_byte_offset, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, ids_buf.raw(), 0, 2);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 3);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                &p1 as *const MoeParams as *const c_void,
                std::mem::size_of::<MoeParams>(),
                4,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
                MTLSize {
                    width: moe_inter.div_ceil(4),
                    height: top_k,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );

            let p2 = MoeParams {
                seq_len: 1,
                top_k: top_k as u32,
                moe_inter: moe_inter as u32,
                hidden: hidden as u32,
                qtype: dn_qtype,
                row_bytes: dn_row_bytes as u32,
                mode: 0,
                _pad: 0,
                expert_stride: dn_expert_stride as u64,
            };
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_moe_down_reduce);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, act_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, dn_buf.raw(), dn_byte_offset, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, ids_buf.raw(), 0, 2);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, wts_buf.raw(), 0, 3);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, out_buf.raw(), 0, 4);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                &p2 as *const MoeParams as *const c_void,
                std::mem::size_of::<MoeParams>(),
                5,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
                MTLSize {
                    width: hidden.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );

            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; hidden];
            ptr::copy_nonoverlapping(
                out_buf.contents_mut() as *const f32,
                out.as_mut_ptr(),
                hidden,
            );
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
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, ..] = &mut sc.slots;
        let x_buf = self.ensure_scratch(s0, x.len() * 4)?;
        let w_buf = self.ensure_scratch(s1, dim.max(4) * 4)?;
        let y_buf = self.ensure_scratch(s2, x.len() * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.contents_mut(), x.len() * 4);
            if let Some(w) = weight {
                ptr::copy_nonoverlapping(
                    w.as_ptr() as *const u8,
                    w_buf.contents_mut(),
                    w.len() * 4,
                );
            }
            let (_pool, cmd, enc) = self.begin_cmd()?;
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
                with_scale: if weight.is_some() { 1 } else { 0 },
            };
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_rmsnorm);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, x_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, w_buf.raw(), 0, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, y_buf.raw(), 0, 2);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                &p as *const RmsParams as *const c_void,
                std::mem::size_of::<RmsParams>(),
                3,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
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
            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; x.len()];
            ptr::copy_nonoverlapping(
                y_buf.contents_mut() as *const f32,
                out.as_mut_ptr(),
                x.len(),
            );
            Ok(out)
        }
    }

    pub fn geglu(&self, gate: &[f32], up: &[f32], is_silu: bool) -> Result<Vec<f32>> {
        let len = gate.len();
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, ..] = &mut sc.slots;
        let g_buf = self.ensure_scratch(s0, len * 4)?;
        let u_buf = self.ensure_scratch(s1, len * 4)?;
        let o_buf = self.ensure_scratch(s2, len * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(gate.as_ptr() as *const u8, g_buf.contents_mut(), len * 4);
            ptr::copy_nonoverlapping(up.as_ptr() as *const u8, u_buf.contents_mut(), len * 4);
            let (_pool, cmd, enc) = self.begin_cmd()?;
            let p = [len as u32, if is_silu { 1u32 } else { 0u32 }];
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_geglu);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, g_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, u_buf.raw(), 0, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, o_buf.raw(), 0, 2);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                p.as_ptr() as *const c_void,
                std::mem::size_of_val(&p),
                3,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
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
            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; len];
            ptr::copy_nonoverlapping(o_buf.contents_mut() as *const f32, out.as_mut_ptr(), len);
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
                "Metal vision_attn requires head_dim <= 256, got {head_dim}"
            )));
        }
        let pad_u8: Vec<u8> = padding_positions
            .iter()
            .map(|&p| if p { 1u8 } else { 0u8 })
            .collect();
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, s3, s4, ..] = &mut sc.slots;
        let q_buf = self.ensure_scratch(s0, q.len() * 4)?;
        let k_buf = self.ensure_scratch(s1, k.len() * 4)?;
        let v_buf = self.ensure_scratch(s2, v.len() * 4)?;
        let p_buf = self.ensure_scratch(s3, pad_u8.len().max(16))?;
        let o_buf = self.ensure_scratch(s4, q.len() * 4)?;
        unsafe {
            ptr::copy_nonoverlapping(q.as_ptr() as *const u8, q_buf.contents_mut(), q.len() * 4);
            ptr::copy_nonoverlapping(k.as_ptr() as *const u8, k_buf.contents_mut(), k.len() * 4);
            ptr::copy_nonoverlapping(v.as_ptr() as *const u8, v_buf.contents_mut(), v.len() * 4);
            ptr::copy_nonoverlapping(pad_u8.as_ptr(), p_buf.contents_mut(), pad_u8.len());
            let (_pool, cmd, enc) = self.begin_cmd()?;
            let params = [
                num_patches as u32,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
            ];
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_vision_attn);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, q_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, k_buf.raw(), 0, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, v_buf.raw(), 0, 2);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, p_buf.raw(), 0, 3);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, o_buf.raw(), 0, 4);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                params.as_ptr() as *const c_void,
                std::mem::size_of_val(&params),
                5,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
                MTLSize {
                    width: num_patches,
                    height: num_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            self.finish_cmd(cmd, enc);
            let mut out = vec![0.0f32; q.len()];
            ptr::copy_nonoverlapping(
                o_buf.contents_mut() as *const f32,
                out.as_mut_ptr(),
                q.len(),
            );
            Ok(out)
        }
    }

    /// Ensure a persistent F16 KV buffer has at least `need_bytes`, growing in `min_bytes` steps
    /// and preserving `old_bytes` of existing data.
    pub(crate) fn ensure_kv_buf(
        &self,
        slot: &mut Option<MetalBuffer>,
        old_bytes: usize,
        need_bytes: usize,
        min_bytes: usize,
    ) -> Result<()> {
        if slot
            .as_ref()
            .is_some_and(|b| b.capacity_bytes() >= need_bytes)
        {
            return Ok(());
        }
        let step = min_bytes.max(16);
        let new_cap = need_bytes.max(step).div_ceil(step) * step;
        let raw_buf = unsafe {
            self.handle.fns.new_buf_len(
                self.handle.device,
                self.sel_new_buf_len,
                new_cap,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if raw_buf.is_null() {
            return Err(Error::Backend(format!(
                "Metal KV buffer allocation failed ({:.2} MB)",
                new_cap as f64 / (1024.0 * 1024.0)
            )));
        }
        let new_buf = MetalBuffer {
            handle: Arc::clone(&self.handle),
            buf: raw_buf,
            capacity_bytes: new_cap,
            _backing: None,
        };
        if old_bytes > 0 {
            if let Some(old_buf) = slot.as_ref() {
                let copy_n = old_bytes.min(old_buf.capacity_bytes()).min(new_cap);
                unsafe {
                    ptr::copy_nonoverlapping(
                        old_buf.contents_mut(),
                        new_buf.contents_mut(),
                        copy_n,
                    );
                }
            }
        }
        *slot = Some(new_buf);
        Ok(())
    }

    /// Convert newly computed F32 K/V slices to F16 and write directly into persistent Metal KV buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_kv_f16(
        &self,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        new_k: &[f32],
        new_v: &[f32],
        past_len: usize,
        add_tokens: usize,
        kv_dim: usize,
        ring_cap: usize,
    ) {
        let k_ptr = k_buf.contents_mut() as *mut u16;
        let v_ptr = v_buf.contents_mut() as *mut u16;
        for t in 0..add_tokens {
            let slot = if ring_cap > 0 {
                (past_len + t) % ring_cap
            } else {
                past_len + t
            };
            let src_off = t * kv_dim;
            let dst_off = slot * kv_dim;
            unsafe {
                let kd = std::slice::from_raw_parts_mut(k_ptr.add(dst_off), kv_dim);
                let vd = std::slice::from_raw_parts_mut(v_ptr.add(dst_off), kv_dim);
                for i in 0..kv_dim {
                    kd[i] = crate::formats::safetensors::f32_to_f16(new_k[src_off + i]);
                    vd[i] = crate::formats::safetensors::f32_to_f16(new_v[src_off + i]);
                }
            }
        }
    }

    /// Quantize newly computed F32 K/V slices into GGML Q8_0 (34 bytes / 32 floats) directly in unified Metal memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_kv_q8_0(
        &self,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        new_k: &[f32],
        new_v: &[f32],
        past_len: usize,
        add_tokens: usize,
        kv_dim: usize,
        ring_cap: usize,
    ) {
        let tok_bytes = (kv_dim / 32) * 34;
        let k_ptr = k_buf.contents_mut();
        let v_ptr = v_buf.contents_mut();
        for t in 0..add_tokens {
            let slot = if ring_cap > 0 {
                (past_len + t) % ring_cap
            } else {
                past_len + t
            };
            let src_off = t * kv_dim;
            let dst_off = slot * tok_bytes;
            unsafe {
                let kd = std::slice::from_raw_parts_mut(k_ptr.add(dst_off), tok_bytes);
                let vd = std::slice::from_raw_parts_mut(v_ptr.add(dst_off), tok_bytes);
                crate::backend::cpu::quantize_row_q8_0_bytes(&new_k[src_off..src_off + kv_dim], kd);
                crate::backend::cpu::quantize_row_q8_0_bytes(&new_v[src_off..src_off + kv_dim], vd);
            }
        }
    }

    pub(crate) fn read_kv_bytes(&self, buf: &MetalBuffer, nbytes: usize) -> Vec<u8> {
        let n = nbytes.min(buf.capacity_bytes());
        let mut out = vec![0u8; n];
        if n > 0 {
            unsafe {
                ptr::copy_nonoverlapping(buf.contents_mut(), out.as_mut_ptr(), n);
            }
        }
        out
    }

    pub(crate) fn write_kv_bytes(&self, buf: &MetalBuffer, data: &[u8]) {
        let n = data.len().min(buf.capacity_bytes());
        if n > 0 {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), buf.contents_mut(), n);
            }
        }
    }

    /// GPU-accelerated causal / sliding-window / vision-bidirectional GQA attention over resident F16 KV cache.
    /// Uses FlashDecoding Split-KV for single-token decode (`seq_len == 1`) with `kv_len >= 128`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention(
        &self,
        q: &[f32],
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        vision_block_ids: Option<&[i32]>,
        kv_ring_cap: usize,
        kv_is_q8: bool,
    ) -> Result<Vec<f32>> {
        if head_dim > 512 {
            return Err(Error::Backend(format!(
                "Metal gqa_attn requires head_dim <= 512, got {head_dim}"
            )));
        }
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Error::Backend("Metal scratch mutex poisoned".into()))?;
        let [s0, s1, s2, s3, ..] = &mut sc.slots;
        let q_buf = self.ensure_scratch(s0, (q.len() * 4).max(16))?;
        let o_buf = self.ensure_scratch(s1, (q.len() * 4).max(16))?;

        let sw_u = sliding_window.unwrap_or(0) as u32;
        let ring_u = kv_ring_cap as u32;

        unsafe {
            ptr::copy_nonoverlapping(q.as_ptr() as *const u8, q_buf.contents_mut(), q.len() * 4);

            // FlashDecoding Split-KV fast path for single-token decode.
            if seq_len == 1 && vision_block_ids.is_none() {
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
                    let split_bytes = num_heads * num_splits * (2 + head_dim) * 4;
                    let sp_buf = self.ensure_scratch(s2, split_bytes)?;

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

                    let (_pool, cmd, enc) = self.begin_cmd()?;
                    // Stage 1: Split-KV attention
                    let (pso_split, grid_y) = if use_gqa_group {
                        let gy = num_kv_heads * kv_groups.div_ceil(4);
                        let pso = if kv_is_q8 {
                            self.pso_gqa_attn_split_gqa_q8_0
                        } else {
                            self.pso_gqa_attn_split_gqa
                        };
                        (pso, gy)
                    } else {
                        let pso = if kv_is_q8 {
                            self.pso_gqa_attn_split_q8_0
                        } else {
                            self.pso_gqa_attn_split
                        };
                        (pso, num_heads)
                    };
                    self.handle.fns.msg1_void(enc, self.sel_set_pso, pso_split);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, q_buf.raw(), 0, 0);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, k_buf.raw(), 0, 1);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, v_buf.raw(), 0, 2);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, sp_buf.raw(), 0, 3);
                    self.handle.fns.set_bytes(
                        enc,
                        self.sel_set_bytes,
                        &sp as *const SplitParams as *const c_void,
                        std::mem::size_of::<SplitParams>(),
                        4,
                    );
                    self.handle.fns.dispatch_threadgroups(
                        enc,
                        self.sel_dispatch,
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
                    // Stage 2: Log-sum-exp reduction across splits (same command encoder)
                    self.handle
                        .fns
                        .msg1_void(enc, self.sel_set_pso, self.pso_gqa_attn_reduce);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, sp_buf.raw(), 0, 0);
                    self.handle
                        .fns
                        .set_buffer(enc, self.sel_set_buf, o_buf.raw(), 0, 1);
                    self.handle.fns.set_bytes(
                        enc,
                        self.sel_set_bytes,
                        rp.as_ptr() as *const c_void,
                        std::mem::size_of_val(&rp),
                        2,
                    );
                    self.handle.fns.dispatch_threadgroups(
                        enc,
                        self.sel_dispatch,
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
                    self.finish_cmd(cmd, enc);

                    let mut out = vec![0.0f32; q.len()];
                    ptr::copy_nonoverlapping(
                        o_buf.contents_mut() as *const f32,
                        out.as_mut_ptr(),
                        q.len(),
                    );
                    return Ok(out);
                }
            }

            // General path (prefill, short decode, or vision-bidirectional)
            let bids_bytes = vision_block_ids.map_or(16, |b| (b.len() * 4).max(16));
            let b_buf = self.ensure_scratch(s3, bids_bytes)?;
            if let Some(bids) = vision_block_ids {
                ptr::copy_nonoverlapping(
                    bids.as_ptr() as *const u8,
                    b_buf.contents_mut(),
                    bids.len() * 4,
                );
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
                has_vis_bidir: if vision_block_ids.is_some() { 1 } else { 0 },
                kv_ring_cap: ring_u,
                _pad: 0,
            };

            let (_pool, cmd, enc) = self.begin_cmd()?;
            let pso_main = if kv_is_q8 {
                self.pso_gqa_attn_q8_0
            } else {
                self.pso_gqa_attn
            };
            self.handle.fns.msg1_void(enc, self.sel_set_pso, pso_main);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, q_buf.raw(), 0, 0);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, k_buf.raw(), 0, 1);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, v_buf.raw(), 0, 2);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, b_buf.raw(), 0, 3);
            self.handle
                .fns
                .set_buffer(enc, self.sel_set_buf, o_buf.raw(), 0, 4);
            self.handle.fns.set_bytes(
                enc,
                self.sel_set_bytes,
                &gp as *const GqaParams as *const c_void,
                std::mem::size_of::<GqaParams>(),
                5,
            );
            self.handle.fns.dispatch_threadgroups(
                enc,
                self.sel_dispatch,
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
            self.finish_cmd(cmd, enc);

            let mut out = vec![0.0f32; q.len()];
            ptr::copy_nonoverlapping(
                o_buf.contents_mut() as *const f32,
                out.as_mut_ptr(),
                q.len(),
            );
            Ok(out)
        }
    }
}

fn query_os_page_size() -> usize {
    #[cfg(unix)]
    {
        extern "C" {
            fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
        }
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: std::ffi::c_int = 29;
        #[cfg(not(target_os = "macos"))]
        const SC_PAGESIZE: std::ffi::c_int = 30;
        let ps = unsafe { sysconf(SC_PAGESIZE) };
        if ps > 0 && (ps as usize).is_power_of_two() {
            return ps as usize;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        16384
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        4096
    }
}

fn validate_metal_qtype(qtype_id: u32) -> Result<()> {
    match qtype_id {
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30 => Ok(()),
        _ => Err(Error::Backend(format!(
            "unsupported GGML quantization type id {qtype_id} for Metal backend"
        ))),
    }
}
