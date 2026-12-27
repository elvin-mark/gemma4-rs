//! Zero-dependency Apple Metal GPU compute backend via dynamic `Metal.framework` + `libobjc.A.dylib`.
//!
//! Works out of the box on macOS (Apple Silicon M1/M2/M3/M4 and Intel Macs with Metal) with
//! zero build-time Xcode requirement and zero external Rust crates:
//! - Loads `Metal.framework` and `libobjc.A.dylib` via `dlopen`/`dlsym` at runtime.
//! - JIT-compiles embedded Metal Shading Language (MSL) compute kernels at startup via
//!   `[MTLDevice newLibraryWithSource:options:error:]`.
//! - Stores all model weights in unified-memory `MTLBuffer`s (`MTLResourceStorageModeShared`)
//!   in compressed GGML quantized formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//!   `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) with zero PCIe upload overhead on Apple Silicon.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

type Id = *mut c_void;
type Sel = *mut c_void;
type Class = *mut c_void;

const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: usize,
    height: usize,
    depth: usize,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

struct ObjcFns {
    objc_getClass: unsafe extern "C" fn(*const c_char) -> Class,
    sel_registerName: unsafe extern "C" fn(*const c_char) -> Sel,
    objc_msgSend: *const c_void,
    objc_autoreleasePoolPush: unsafe extern "C" fn() -> *mut c_void,
    objc_autoreleasePoolPop: unsafe extern "C" fn(*mut c_void),
    mtl_create_default_device: unsafe extern "C" fn() -> Id,
}

/// RAII Objective-C autorelease pool guard so autoreleased `MTLCommandBuffer` /
/// `MTLComputeCommandEncoder` objects are drained after every Metal dispatch.
struct AutoreleasePoolGuard<'a> {
    fns: &'a ObjcFns,
    pool: *mut c_void,
}

impl Drop for AutoreleasePoolGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.fns.objc_autoreleasePoolPop)(self.pool);
        }
    }
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing Metal/ObjC symbol {name}")));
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

impl ObjcFns {
    unsafe fn load() -> Result<Self> {
        let objc = open_first(&["/usr/lib/libobjc.A.dylib", "libobjc.A.dylib"])
            .ok_or_else(|| Error::Backend("libobjc.A.dylib not found (macOS only)".into()))?;
        let metal = open_first(&[
            "/System/Library/Frameworks/Metal.framework/Metal",
            "Metal.framework/Metal",
        ])
        .ok_or_else(|| Error::Backend("Metal.framework not found".into()))?;
        let _foundation = open_first(&[
            "/System/Library/Frameworks/Foundation.framework/Foundation",
            "Foundation.framework/Foundation",
        ]);
        let msg_send_name = CString::new("objc_msgSend").unwrap();
        let msg_send_ptr = dlsym(objc, msg_send_name.as_ptr());
        if msg_send_ptr.is_null() {
            return Err(Error::Backend("missing objc_msgSend".into()));
        }
        Ok(Self {
            objc_getClass: load_sym(objc, "objc_getClass")?,
            sel_registerName: load_sym(objc, "sel_registerName")?,
            objc_msgSend: msg_send_ptr,
            objc_autoreleasePoolPush: load_sym(objc, "objc_autoreleasePoolPush")?,
            objc_autoreleasePoolPop: load_sym(objc, "objc_autoreleasePoolPop")?,
            mtl_create_default_device: load_sym(metal, "MTLCreateSystemDefaultDevice")?,
        })
    }

    #[inline]
    unsafe fn sel(&self, name: &str) -> Sel {
        let cs = CString::new(name).unwrap();
        (self.sel_registerName)(cs.as_ptr())
    }

    #[inline]
    unsafe fn class(&self, name: &str) -> Class {
        let cs = CString::new(name).unwrap();
        (self.objc_getClass)(cs.as_ptr())
    }

    #[inline]
    unsafe fn msg0(&self, obj: Id, sel: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.objc_msgSend);
        f(obj, sel)
    }

    #[inline]
    unsafe fn msg0_usize(&self, obj: Id, sel: Sel) -> usize {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.objc_msgSend);
        f(obj, sel)
    }

    #[inline]
    unsafe fn msg0_void(&self, obj: Id, sel: Sel) {
        let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.objc_msgSend);
        f(obj, sel);
    }

    #[inline]
    unsafe fn msg1_ptr(&self, obj: Id, sel: Sel, a1: *const c_void) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1)
    }

    #[inline]
    unsafe fn msg1_void(&self, obj: Id, sel: Sel, a1: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1);
    }

    #[inline]
    unsafe fn msg2_id(&self, obj: Id, sel: Sel, a1: Id, a2: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1, a2)
    }

    #[inline]
    unsafe fn msg3_lib(&self, obj: Id, sel: Sel, a1: Id, a2: Id, a3: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1, a2, a3)
    }

    #[inline]
    unsafe fn new_buf_len(&self, dev: Id, sel: Sel, len: usize, opts: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(dev, sel, len, opts)
    }

    #[inline]
    unsafe fn new_buf_bytes(
        &self,
        dev: Id,
        sel: Sel,
        bytes: *const c_void,
        len: usize,
        opts: usize,
    ) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(dev, sel, bytes, len, opts)
    }

    #[inline]
    unsafe fn set_buffer(&self, enc: Id, sel: Sel, buf: Id, offset: usize, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, buf, offset, index);
    }

    #[inline]
    unsafe fn set_bytes(&self, enc: Id, sel: Sel, ptr: *const c_void, len: usize, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, ptr, len, index);
    }

    #[inline]
    unsafe fn dispatch_threadgroups(&self, enc: Id, sel: Sel, grid: MTLSize, tg: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, grid, tg);
    }

    unsafe fn nsstring(&self, s: &str) -> Id {
        let cls = self.class("NSString");
        let sel = self.sel("stringWithUTF8String:");
        let cs = CString::new(s).unwrap();
        self.msg1_ptr(cls, sel, cs.as_ptr() as *const c_void)
    }

    unsafe fn nsstring_to_rust(&self, ns: Id) -> String {
        if ns.is_null() {
            return String::new();
        }
        let sel = self.sel("UTF8String");
        let p = self.msg0(ns, sel) as *const c_char;
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    unsafe fn release(&self, obj: Id) {
        if !obj.is_null() {
            let sel = self.sel("release");
            self.msg0_void(obj, sel);
        }
    }
}

struct MetalContextHandle {
    fns: ObjcFns,
    device: Id,
    queue: Id,
    library: Id,
    sel_release: Sel,
    sel_contents: Sel,
}

unsafe impl Send for MetalContextHandle {}
unsafe impl Sync for MetalContextHandle {}

impl Drop for MetalContextHandle {
    fn drop(&mut self) {
        unsafe {
            self.fns.release(self.library);
            self.fns.release(self.queue);
            self.fns.release(self.device);
        }
    }
}

/// Persistent Apple Metal `MTLBuffer` in unified shared memory (`MTLResourceStorageModeShared`).
pub struct MetalBuffer {
    handle: Arc<MetalContextHandle>,
    buf: Id,
    capacity_bytes: usize,
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("capacity_bytes", &self.capacity_bytes)
            .finish()
    }
}

impl MetalBuffer {
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    #[inline]
    pub(crate) fn raw(&self) -> Id {
        self.buf
    }

    #[inline]
    pub(crate) fn contents_mut(&self) -> *mut u8 {
        unsafe { self.handle.fns.msg0(self.buf, self.handle.sel_contents) as *mut u8 }
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.buf.is_null() {
                self.handle.fns.msg0_void(self.buf, self.handle.sel_release);
            }
        }
    }
}

const NUM_METAL_SCRATCH: usize = 6;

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
    pso_matmul_f32: Id,
    pso_matvec_f32: Id,
    pso_matvec_quant: Id,
    pso_matvec_q4_0_batch: Id,
    pso_matvec_q8_0_batch: Id,
    pso_mlp_gate_up_geglu: Id,
    pso_moe_gate_up_geglu: Id,
    pso_moe_down_reduce: Id,
    pso_rmsnorm: Id,
    pso_geglu: Id,
    pso_vision_attn: Id,
    pso_gqa_attn: Id,
    pso_gqa_attn_split: Id,
    pso_gqa_attn_reduce: Id,
    scratch: Mutex<MetalScratch>,
}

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
                self.pso_matvec_q4_0_batch,
                self.pso_matvec_q8_0_batch,
                self.pso_mlp_gate_up_geglu,
                self.pso_moe_gate_up_geglu,
                self.pso_moe_down_reduce,
                self.pso_rmsnorm,
                self.pso_geglu,
                self.pso_vision_attn,
                self.pso_gqa_attn,
                self.pso_gqa_attn_split,
                self.pso_gqa_attn_reduce,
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
            let pso_matvec_q4_0_batch = make_pso("matvec_q4_0_batch")?;
            let pso_matvec_q8_0_batch = make_pso("matvec_q8_0_batch")?;
            let pso_mlp_gate_up_geglu = make_pso("mlp_gate_up_geglu")?;
            let pso_moe_gate_up_geglu = make_pso("moe_gate_up_geglu_quant")?;
            let pso_moe_down_reduce = make_pso("moe_down_reduce_quant")?;
            let pso_rmsnorm = make_pso("rmsnorm_f32")?;
            let pso_geglu = make_pso("geglu_f32")?;
            let pso_vision_attn = make_pso("vision_attn_f32")?;
            let pso_gqa_attn = make_pso("gqa_attn_f16")?;
            let pso_gqa_attn_split = make_pso("gqa_attn_split_f16")?;
            let pso_gqa_attn_reduce = make_pso("gqa_attn_reduce_f32")?;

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
                pso_matmul_f32,
                pso_matvec_f32,
                pso_matvec_quant,
                pso_matvec_q4_0_batch,
                pso_matvec_q8_0_batch,
                pso_mlp_gate_up_geglu,
                pso_moe_gate_up_geglu,
                pso_moe_down_reduce,
                pso_rmsnorm,
                pso_geglu,
                pso_vision_attn,
                pso_gqa_attn,
                pso_gqa_attn_split,
                pso_gqa_attn_reduce,
                scratch: Mutex::new(MetalScratch::new()),
            })
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn create_buffer_bytes(&self, data: &[u8]) -> Result<MetalBuffer> {
        let len = data.len().max(16);
        unsafe {
            let buf = if data.is_empty() {
                self.handle.fns.new_buf_len(
                    self.handle.device,
                    self.sel_new_buf_len,
                    len,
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
                    len as f64 / (1024.0 * 1024.0)
                )));
            }
            Ok(MetalBuffer {
                handle: Arc::clone(&self.handle),
                buf,
                capacity_bytes: len,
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
            let cap = need_bytes.max(4096).next_power_of_two();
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
            });
        }
        Ok(slot.as_ref().unwrap())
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
        let mut sc = self.scratch.lock().unwrap();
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
        let mut sc = self.scratch.lock().unwrap();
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
        let mut sc = self.scratch.lock().unwrap();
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
        gu_qtype: u32,
        gu_row_bytes: usize,
        gu_expert_stride: usize,
        dn_buf: &MetalBuffer,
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
        let mut sc = self.scratch.lock().unwrap();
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
                .set_buffer(enc, self.sel_set_buf, gu_buf.raw(), 0, 1);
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
                .set_buffer(enc, self.sel_set_buf, dn_buf.raw(), 0, 1);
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
        let mut sc = self.scratch.lock().unwrap();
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
        let mut sc = self.scratch.lock().unwrap();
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
        let mut sc = self.scratch.lock().unwrap();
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
    ) -> Result<Vec<f32>> {
        if head_dim > 512 {
            return Err(Error::Backend(format!(
                "Metal gqa_attn requires head_dim <= 512, got {head_dim}"
            )));
        }
        let mut sc = self.scratch.lock().unwrap();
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
                    let num_splits = (kv_len / 64).clamp(2, 32);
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
                    self.handle
                        .fns
                        .msg1_void(enc, self.sel_set_pso, self.pso_gqa_attn_split);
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
                            height: num_heads,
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
            self.handle
                .fns
                .msg1_void(enc, self.sel_set_pso, self.pso_gqa_attn);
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

fn validate_metal_qtype(qtype_id: u32) -> Result<()> {
    match qtype_id {
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30 => Ok(()),
        _ => Err(Error::Backend(format!(
            "unsupported GGML quantization type id {qtype_id} for Metal backend"
        ))),
    }
}

const MSL_KERNELS_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float f16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline float bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline ushort read_u16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint read_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline void get_scale_min_k4(int j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float apply_act(float g, uint mode) {
    if (mode == 0u) {
        const float c = 0.7978845608028654f;
        return 0.5f * g * (1.0f + tanh(c * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + exp(-g));
}

inline float dot_quant_simd(
    device const float* xrow,
    device const uchar* wrow,
    uint K,
    uint qtype,
    uint tid
) {
    float sum = 0.0f;
    if (qtype == 0u) {
        device const float* wf = (device const float*)wrow;
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], wf[j], sum);
        }
    } else if (qtype == 1u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], f16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 30u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], bf16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 2u) {
        uint nb = K >> 5;
        uint grp = tid >> 2;
        uint lane4 = (tid & 3u) * 4u;
        for (uint b = grp; b < nb; b += 8u) {
            device const uchar* blk = wrow + size_t(b) * 18u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar q = blk[2u + lane4 + j];
                bs = fma(xb[lane4 + j],       float(int(q & 0xFu) - 8), bs);
                bs = fma(xb[16u + lane4 + j], float(int(q >> 4)   - 8), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 8u) {
        uint nb = K >> 5;
        uint grp = tid >> 3;
        uint lane4 = (tid & 7u) * 4u;
        for (uint b = grp; b < nb; b += 4u) {
            device const uchar* blk = wrow + size_t(b) * 34u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            device const char* qs = (device const char*)(blk + 2u + lane4);
            float bs = fma(xb[lane4 + 0u], float(qs[0]),
                       fma(xb[lane4 + 1u], float(qs[1]),
                       fma(xb[lane4 + 2u], float(qs[2]),
                           xb[lane4 + 3u] * float(qs[3]))));
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 3u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 20u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[4u + j];
                bs = fma(xb[j],       float(q & 0xFu), bs);
                bs = fma(xb[16u + j], float(q >> 4),   bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 6u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 22u;
            float d = f16_bits_to_f32(read_u16(blk));
            uint qh = read_u32(blk + 2u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[6u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo - 16), bs);
                bs = fma(xb[16u + j], float(hi - 16), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 7u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 24u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            uint qh = read_u32(blk + 4u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[8u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo), bs);
                bs = fma(xb[16u + j], float(hi), bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 12u) {
        // Parallelize all 32 simdgroup lanes across the 32-element inner sub-block (`l = tid`).
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 144u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qs = blk + 16u;
            device const float* xb = xrow + size_t(b) * 256u;
            int is = 0;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(q & 0xFu) - min1, sum);
                sum = fma(xl2, d2 * float(q >> 4)   - min2, sum);
                is += 2;
            }
        }
    } else if (qtype == 13u) {
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 176u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qh = blk + 16u;
            device const uchar* qs = blk + 48u;
            device const float* xb = xrow + size_t(b) * 256u;
            uchar h = qh[l];
            int is = 0;
            uchar u1 = 1u, u2 = 2u;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                int v1 = int(q & 0xFu) + ((h & u1) ? 16 : 0);
                int v2 = int(q >> 4)   + ((h & u2) ? 16 : 0);
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(v1) - min1, sum);
                sum = fma(xl2, d2 * float(v2) - min2, sum);
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (qtype == 14u) {
        uint nb = K >> 8;
        uint l = tid;
        uint is = l >> 4;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 210u;
            device const uchar* ql = blk;
            device const uchar* qh = blk + 128u;
            device const char* sc = (device const char*)(blk + 192u);
            float d = f16_bits_to_f32(read_u16(blk + 208u));
            device const float* xb = xrow + size_t(b) * 256u;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint ql_off = half_i * 64u;
                uint qh_off = half_i * 32u;
                uint sc_off = half_i * 8u;
                uint y_off  = half_i * 128u;
                uchar qh_v = qh[qh_off + l];
                int q1 = int((ql[ql_off + l]       & 0xFu) | (((qh_v >> 0) & 3u) << 4)) - 32;
                int q2 = int((ql[ql_off + 32u + l] & 0xFu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                int q3 = int((ql[ql_off + l]       >> 4)   | (((qh_v >> 4) & 3u) << 4)) - 32;
                int q4 = int((ql[ql_off + 32u + l] >> 4)   | (((qh_v >> 6) & 3u) << 4)) - 32;
                sum += d * (float(sc[sc_off + is + 0u]) * float(q1) * xb[y_off + l]
                          + float(sc[sc_off + is + 2u]) * float(q2) * xb[y_off + 32u + l]
                          + float(sc[sc_off + is + 4u]) * float(q3) * xb[y_off + 64u + l]
                          + float(sc[sc_off + is + 6u]) * float(q4) * xb[y_off + 96u + l]);
            }
        }
    }
    return simd_sum(sum);
}

kernel void matvec_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint N = dims.y, K = dims.z;
    uint row = tgid.x * 4u + tid.y;
    if (row >= N) return;
    device const float* wrow = W + size_t(row) * K;
    float sum = 0.0f;
    for (uint j = tid.x; j < K; j += 32u) {
        sum = fma(X[j], wrow[j], sum);
    }
    sum = simd_sum(sum);
    if (tid.x == 0u) Y[row] = sum;
}

kernel void matmul_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint M = dims.x, N = dims.y, K = dims.z;
    uint col = gid.x, row = gid.y;
    if (row >= M || col >= N) return;
    device const float* xrow = X + size_t(row) * K;
    device const float* wrow = W + size_t(col) * K;
    float sum = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        sum = fma(xrow[j], wrow[j], sum);
    }
    Y[size_t(row) * N + col] = sum;
}

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint qtype;
    uint row_bytes;
    uint mode;
};

kernel void matvec_quant(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    float sum = dot_quant_simd(
        X + size_t(m_idx) * p.K,
        W + size_t(row) * p.row_bytes,
        p.K, p.qtype, tid.x
    );
    if (tid.x == 0u) Y[size_t(m_idx) * p.N + row] = sum;
}

// 8-token tiled weight-reusing Q4_0 GEMM for fast Metal prefill
kernel void matvec_q4_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 2;
    uint lane4 = (tid.x & 3u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 8u) {
        device const uchar* blk = wrow + size_t(b) * 18u;
        float d = f16_bits_to_f32(read_u16(blk));
        uchar q0 = blk[2u + lane4 + 0u];
        uchar q1 = blk[2u + lane4 + 1u];
        uchar q2 = blk[2u + lane4 + 2u];
        uchar q3 = blk[2u + lane4 + 3u];
        float l0 = float(int(q0 & 0xFu) - 8), h0 = float(int(q0 >> 4) - 8);
        float l1 = float(int(q1 & 0xFu) - 8), h1 = float(int(q1 >> 4) - 8);
        float l2 = float(int(q2 & 0xFu) - 8), h2 = float(int(q2 >> 4) - 8);
        float l3 = float(int(q3 & 0xFu) - 8), h3 = float(int(q3 >> 4) - 8);
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float bs = fma(xb[0], l0, fma(xb[1], l1, fma(xb[2], l2, fma(xb[3], l3,
                       fma(xb[16], h0, fma(xb[17], h1, fma(xb[18], h2, xb[19] * h3)))))));
            sum[t] = fma(bs, d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

// 8-token tiled weight-reusing Q8_0 GEMM for fast Metal prefill
kernel void matvec_q8_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 3;
    uint lane4 = (tid.x & 7u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 4u) {
        device const uchar* blk = wrow + size_t(b) * 34u;
        float d = f16_bits_to_f32(read_u16(blk));
        device const char* qs = (device const char*)(blk + 2u + lane4);
        float w0 = float(qs[0]), w1 = float(qs[1]), w2 = float(qs[2]), w3 = float(qs[3]);
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float bs = fma(xb[0], w0, fma(xb[1], w1, fma(xb[2], w2, xb[3] * w3)));
            sum[t] = fma(bs, d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

kernel void mlp_gate_up_geglu(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gate [[buffer(1)]],
    device const uchar* W_up   [[buffer(2)]],
    device float* Out          [[buffer(3)]],
    constant QuantParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    device const float* xrow = X + size_t(m_idx) * p.K;
    float g = dot_quant_simd(xrow, W_gate + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, W_up   + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out[size_t(m_idx) * p.N + row] = apply_act(g, p.mode) * u;
    }
}

struct MoeParams {
    uint seq_len;
    uint top_k;
    uint moe_inter;
    uint hidden;
    uint qtype;
    uint row_bytes;
    uint mode;
    uint _pad;
    ulong expert_stride;
};

kernel void moe_gate_up_geglu_quant(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gu   [[buffer(1)]],
    device const uint* exp_ids [[buffer(2)]],
    device float* Out_act      [[buffer(3)]],
    constant MoeParams& p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint r = tgid.x * 4u + tid.y;
    uint k_idx = tgid.y;
    uint t = tgid.z;
    if (r >= p.moe_inter || k_idx >= p.top_k || t >= p.seq_len) return;
    uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
    device const float* xrow = X + size_t(t) * p.hidden;
    device const uchar* w_exp = W_gu + size_t(exp_id) * size_t(p.expert_stride);
    float g = dot_quant_simd(xrow, w_exp + size_t(r) * p.row_bytes, p.hidden, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, w_exp + size_t(r + p.moe_inter) * p.row_bytes, p.hidden, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out_act[(size_t(t) * p.top_k + k_idx) * p.moe_inter + r] = apply_act(g, p.mode) * u;
    }
}

kernel void moe_down_reduce_quant(
    device const float* Act         [[buffer(0)]],
    device const uchar* W_dn        [[buffer(1)]],
    device const uint* exp_ids      [[buffer(2)]],
    device const float* exp_weights [[buffer(3)]],
    device float* Out               [[buffer(4)]],
    constant MoeParams& p           [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.seq_len) return;
    float total = 0.0f;
    for (uint k_idx = 0u; k_idx < p.top_k; ++k_idx) {
        uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
        device const uchar* wrow = W_dn + size_t(exp_id) * size_t(p.expert_stride) + size_t(row) * p.row_bytes;
        device const float* arow = Act + (size_t(t) * p.top_k + k_idx) * p.moe_inter;
        float val = dot_quant_simd(arow, wrow, p.moe_inter, p.qtype, tid.x);
        if (tid.x == 0u) {
            total = fma(val, exp_weights[size_t(t) * p.top_k + k_idx], total);
        }
    }
    if (tid.x == 0u) {
        Out[size_t(t) * p.hidden + row] = total;
    }
}

struct RmsParams {
    uint rows;
    uint dim;
    float eps;
    uint with_scale;
};

kernel void rmsnorm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device const float* xrow = X + size_t(tgid) * p.dim;
    device float* yrow = Y + size_t(tgid) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i] * inv;
        if (p.with_scale != 0u) v *= W[i];
        yrow[i] = v;
    }
}

kernel void geglu_f32(
    device const float* G [[buffer(0)]],
    device const float* U [[buffer(1)]],
    device float* O       [[buffer(2)]],
    constant uint2& p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.x) return;
    O[gid] = apply_act(G[gid], p.y) * U[gid];
}

kernel void vision_attn_f32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const float* V      [[buffer(2)]],
    device const uchar* pad    [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant uint4& p          [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint num_patches = p.x, num_heads = p.y, num_kv_heads = p.z, head_dim = p.w;
    uint qi = tgid.x;
    uint h = tgid.y;
    if (qi >= num_patches || h >= num_heads) return;
    uint kvh = h / (num_heads / num_kv_heads);

    device float* o_vec = O + (size_t(qi) * num_heads + h) * head_dim;
    if (pad[qi] != 0u) {
        for (uint d = tid; d < head_dim; d += 32u) o_vec[d] = 0.0f;
        return;
    }

    device const float* q_vec = Q + (size_t(qi) * num_heads + h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    uint n_elems = (head_dim + 31u) / 32u;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < num_patches; ++ki) {
        if (pad[ki] != 0u) continue;
        device const float* k_vec = K + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) dot = fma(q_reg[i], k_vec[d], dot);
        }
        float s = simd_sum(dot);
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float exp_s = exp(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        device const float* v_vec = V + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) o_reg[i] = fma(exp_s, v_vec[d], o_reg[i] * exp_old);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        if (d < head_dim) o_vec[d] = o_reg[i] * inv_l;
    }
}

struct GqaParams {
    uint seq_len;
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint has_vis_bidir;
    uint kv_ring_cap;
    uint _pad;
};

struct GqaSplitParams {
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint kv_ring_cap;
    uint num_splits;
};

kernel void gqa_attn_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* vis_bids [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant GqaParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint h  = tgid.y;
    if (qi >= p.seq_len || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint kvh = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.past_len + qi;
    uint hd = p.head_dim;

    device const float* q_vec = Q + (size_t(qi) * p.num_heads + h) * hd;
    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if (p.has_vis_bidir == 0u && ((hd & 3u) == 0u)) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        uint ki_end = min(q_pos + 1u, p.total_kv);
        uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                      ? (q_pos + 1u - p.sliding_window) : 0u;
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        int qb = (p.has_vis_bidir != 0u) ? vis_bids[qi] : -1;
        uint ki_end = (p.has_vis_bidir != 0u) ? p.total_kv : min(q_pos + 1u, p.total_kv);
        uint ki_start = (p.has_vis_bidir == 0u && p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                      ? (q_pos + 1u - p.sliding_window) : 0u;
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            if (p.has_vis_bidir != 0u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= p.past_len && qb == vis_bids[ki - p.past_len]);
                uint dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (p.sliding_window == 0u) || (dist < p.sliding_window);
                if (!((causal || same_block) && in_win)) continue;
            }
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float* o_vec = O + (size_t(qi) * p.num_heads + h) * hd;
        for (uint d = tid; d < hd; d += 32u) {
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

kernel void gqa_attn_split_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* split_out    [[buffer(3)]],
    constant GqaSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint h  = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint q_pos = p.past_len;
    uint ki_end = min(q_pos + 1u, p.total_kv);
    uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                  ? (q_pos + 1u - p.sliding_window) : 0u;
    uint kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint s_start = ki_start + sp * chunk;
    uint s_end = min(s_start + chunk, ki_end);

    size_t out_stride = size_t(2u + hd);
    device float* sp_dst = split_out + (size_t(h) * p.num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    uint kvh = h / (p.num_heads / p.num_kv_heads);
    device const float* q_vec = Q + size_t(h) * hd;

    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if ((hd & 3u) == 0u) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (uint d = tid; d < hd; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

kernel void gqa_attn_reduce_f32(
    device const float* split_out [[buffer(0)]],
    device float* O               [[buffer(1)]],
    constant uint4& p             [[buffer(2)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint num_heads = p.x, hd = p.y, num_splits = p.z;
    if (h >= num_heads) return;

    size_t stride = size_t(2u + hd);
    device const float* base = split_out + size_t(h) * num_splits * stride;

    threadgroup float sm_alpha[64];
    threadgroup float sm_inv_l;

    if (tid == 0u) {
        float g_m = -1e30f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            if (sp_p[1] > 0.0f) g_m = max(g_m, sp_p[0]);
        }
        float g_l = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            float sl = sp_p[1];
            float a = (sl > 0.0f) ? exp(sp_p[0] - g_m) : 0.0f;
            sm_alpha[sp] = a;
            g_l += sl * a;
        }
        sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = sm_inv_l;
    device float* o_vec = O + size_t(h) * hd;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            float a = sm_alpha[sp];
            if (a != 0.0f) {
                acc = fma(a, base[size_t(sp) * stride + 2u + d], acc);
            }
        }
        o_vec[d] = acc * inv_l;
    }
}
"#;
