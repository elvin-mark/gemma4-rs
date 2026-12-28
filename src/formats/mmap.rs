//! Zero-dependency read-only POSIX `mmap` wrapper shared by SafeTensors and GGUF loaders.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use crate::error::{Error, Result};

/// Zero-copy memory-mapped read-only file.
///
/// # Safety invariant
/// Callers assume the backing file is not truncated or modified externally while mapped
/// (standard invariant for read-only weight archives).
pub(crate) struct MmapFile {
    ptr: *const u8,
    len: usize,
    _file: File,
}

// SAFETY: The mapped region is read-only (`PROT_READ | MAP_PRIVATE`) and backed by an open `File`
// owned by `MmapFile`.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let raw_len = file.metadata()?.len();
        let len = usize::try_from(raw_len).map_err(|_| {
            Error::Io(io::Error::other(format!(
                "file too large to mmap: {}",
                path.display()
            )))
        })?;
        if len == 0 {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("cannot mmap empty file: {}", path.display()),
            )));
        }

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;

        extern "C" {
            fn mmap(
                addr: *mut u8,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut u8;
        }

        // SAFETY: `file.as_raw_fd()` is a valid open descriptor and `len > 0`.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            let os_err = io::Error::last_os_error();
            return Err(Error::Io(io::Error::new(
                os_err.kind(),
                format!("mmap failed for {}: {os_err}", path.display()),
            )));
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            _file: file,
        })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid and immutable for `self.len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut u8, length: usize) -> i32;
        }
        // SAFETY: `self.ptr` and `self.len` came directly from a successful `mmap` call.
        unsafe {
            munmap(self.ptr as *mut u8, self.len);
        }
    }
}
