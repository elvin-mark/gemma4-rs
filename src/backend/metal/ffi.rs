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
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::formats::SharedBytes;

pub(super) type Id = *mut c_void;
pub(super) type Sel = *mut c_void;
pub(super) type Class = *mut c_void;

pub(super) const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MTLSize {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) depth: usize,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

pub(super) struct ObjcFns {
    pub(super) objc_getClass: unsafe extern "C" fn(*const c_char) -> Class,
    pub(super) sel_registerName: unsafe extern "C" fn(*const c_char) -> Sel,
    pub(super) objc_msgSend: *const c_void,
    pub(super) objc_autoreleasePoolPush: unsafe extern "C" fn() -> *mut c_void,
    pub(super) objc_autoreleasePoolPop: unsafe extern "C" fn(*mut c_void),
    pub(super) mtl_create_default_device: unsafe extern "C" fn() -> Id,
}

/// RAII Objective-C autorelease pool guard so autoreleased `MTLCommandBuffer` /
/// `MTLComputeCommandEncoder` objects are drained after every Metal dispatch.
pub(super) struct AutoreleasePoolGuard<'a> {
    pub(super) fns: &'a ObjcFns,
    pub(super) pool: *mut c_void,
}

impl Drop for AutoreleasePoolGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.fns.objc_autoreleasePoolPop)(self.pool);
        }
    }
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)
        .map_err(|e| Error::Backend(format!("invalid Metal/ObjC symbol name '{name}': {e}")))?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing Metal/ObjC symbol {name}")));
    }
    // SAFETY: `dlsym` returned a non-null symbol pointer matching the C ABI function pointer type `T`.
    Ok(std::mem::transmute_copy(&ptr))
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

impl ObjcFns {
    pub(super) unsafe fn load() -> Result<Self> {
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
        let msg_send_ptr = dlsym(objc, c"objc_msgSend".as_ptr());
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
    pub(super) unsafe fn sel(&self, name: &str) -> Sel {
        let Ok(cs) = CString::new(name) else {
            return std::ptr::null_mut();
        };
        (self.sel_registerName)(cs.as_ptr())
    }

    #[inline]
    pub(super) unsafe fn class(&self, name: &str) -> Class {
        let Ok(cs) = CString::new(name) else {
            return std::ptr::null_mut();
        };
        (self.objc_getClass)(cs.as_ptr())
    }

    #[inline]
    pub(super) unsafe fn msg0(&self, obj: Id, sel: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.objc_msgSend);
        f(obj, sel)
    }

    #[inline]
    pub(super) unsafe fn msg0_usize(&self, obj: Id, sel: Sel) -> usize {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.objc_msgSend);
        f(obj, sel)
    }

    #[inline]
    pub(super) unsafe fn msg0_u64(&self, obj: Id, sel: Sel) -> u64 {
        let f: unsafe extern "C" fn(Id, Sel) -> u64 = std::mem::transmute(self.objc_msgSend);
        f(obj, sel)
    }

    #[inline]
    pub(super) unsafe fn msg0_bool(&self, obj: Id, sel: Sel) -> bool {
        let f: unsafe extern "C" fn(Id, Sel) -> u8 = std::mem::transmute(self.objc_msgSend);
        f(obj, sel) != 0
    }

    #[inline]
    pub(super) unsafe fn msg0_void(&self, obj: Id, sel: Sel) {
        let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.objc_msgSend);
        f(obj, sel);
    }

    #[inline]
    pub(super) unsafe fn msg1_ptr(&self, obj: Id, sel: Sel, a1: *const c_void) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1)
    }

    #[inline]
    pub(super) unsafe fn msg1_void(&self, obj: Id, sel: Sel, a1: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1);
    }

    #[inline]
    pub(super) unsafe fn msg2_id(&self, obj: Id, sel: Sel, a1: Id, a2: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1, a2)
    }

    #[inline]
    pub(super) unsafe fn msg3_lib(&self, obj: Id, sel: Sel, a1: Id, a2: Id, a3: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(obj, sel, a1, a2, a3)
    }

    #[inline]
    pub(super) unsafe fn new_buf_len(&self, dev: Id, sel: Sel, len: usize, opts: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(dev, sel, len, opts)
    }

    #[inline]
    pub(super) unsafe fn new_buf_bytes(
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
    pub(super) unsafe fn new_buf_bytes_no_copy(
        &self,
        dev: Id,
        sel: Sel,
        bytes: *mut c_void,
        len: usize,
        opts: usize,
        deallocator: *const c_void,
    ) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *mut c_void, usize, usize, *const c_void) -> Id =
            std::mem::transmute(self.objc_msgSend);
        f(dev, sel, bytes, len, opts, deallocator)
    }

    #[inline]
    pub(super) unsafe fn set_buffer(
        &self,
        enc: Id,
        sel: Sel,
        buf: Id,
        offset: usize,
        index: usize,
    ) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, buf, offset, index);
    }

    #[inline]
    pub(super) unsafe fn set_bytes(
        &self,
        enc: Id,
        sel: Sel,
        ptr: *const c_void,
        len: usize,
        index: usize,
    ) {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, ptr, len, index);
    }

    #[inline]
    pub(super) unsafe fn dispatch_threadgroups(
        &self,
        enc: Id,
        sel: Sel,
        grid: MTLSize,
        tg: MTLSize,
    ) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            std::mem::transmute(self.objc_msgSend);
        f(enc, sel, grid, tg);
    }

    pub(super) unsafe fn nsstring(&self, s: &str) -> Id {
        let cls = self.class("NSString");
        let sel = self.sel("stringWithUTF8String:");
        let Ok(cs) = CString::new(s) else {
            return std::ptr::null_mut();
        };
        self.msg1_ptr(cls, sel, cs.as_ptr() as *const c_void)
    }

    pub(super) unsafe fn nsstring_to_rust(&self, ns: Id) -> String {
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

    pub(super) unsafe fn release(&self, obj: Id) {
        if !obj.is_null() {
            let sel = self.sel("release");
            self.msg0_void(obj, sel);
        }
    }
}

pub(super) struct MetalContextHandle {
    pub(super) fns: ObjcFns,
    pub(super) device: Id,
    pub(super) queue: Id,
    pub(super) library: Id,
    pub(super) sel_release: Sel,
    pub(super) sel_contents: Sel,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe Objective-C objects retained by this handle.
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
    pub(super) handle: Arc<MetalContextHandle>,
    pub(super) buf: Id,
    pub(super) capacity_bytes: usize,
    /// Optional mmap-backed `SharedBytes` kept alive for the lifetime of a `NoCopy` `MTLBuffer`.
    /// Released only after `Drop::drop` releases `self.buf`.
    pub(super) _backing: Option<SharedBytes>,
}

// SAFETY: `MetalBuffer` retains its `MTLBuffer` and owning `MetalContextHandle`; mutable scratch
// buffers are guarded by `MetalBackend::scratch` and weight buffers are immutable after upload.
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
