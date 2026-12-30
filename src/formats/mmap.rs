//! Zero-dependency read-only POSIX `mmap` wrapper shared by SafeTensors and GGUF loaders.

use std::fmt;
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;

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

#[derive(Clone)]
enum SharedBytesInner {
    Owned {
        data: Arc<[u8]>,
        start: usize,
        end: usize,
    },
    Mapped {
        mmap: Arc<MmapFile>,
        start: usize,
        end: usize,
    },
}

/// Shared, cheaply cloneable and zero-copy sliceable immutable byte buffer backed either
/// by an owned `Arc<[u8]>` or directly by a read-only `MmapFile` range.
#[derive(Clone)]
pub struct SharedBytes(SharedBytesInner);

impl SharedBytes {
    /// Create an empty byte buffer without allocating.
    pub fn empty() -> Self {
        Self(SharedBytesInner::Owned {
            data: Arc::from([]),
            start: 0,
            end: 0,
        })
    }

    /// Wrap an owned `Vec<u8>`.
    pub fn from_vec(data: Vec<u8>) -> Self {
        let len = data.len();
        Self(SharedBytesInner::Owned {
            data: Arc::from(data),
            start: 0,
            end: len,
        })
    }

    /// Wrap a shared `Arc<[u8]>`.
    pub fn from_arc(data: Arc<[u8]>) -> Self {
        let len = data.len();
        Self(SharedBytesInner::Owned {
            data,
            start: 0,
            end: len,
        })
    }

    /// Create a zero-copy view over `start..end` inside a memory-mapped file.
    pub(crate) fn from_mmap_range(mmap: Arc<MmapFile>, start: usize, end: usize) -> Self {
        assert!(
            start <= end && end <= mmap.as_slice().len(),
            "mmap slice {start}..{end} out of bounds for len {}",
            mmap.as_slice().len()
        );
        Self(SharedBytesInner::Mapped { mmap, start, end })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            SharedBytesInner::Owned { data, start, end } => &data[*start..*end],
            SharedBytesInner::Mapped { mmap, start, end } => &mmap.as_slice()[*start..*end],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.0 {
            SharedBytesInner::Owned { start, end, .. }
            | SharedBytesInner::Mapped { start, end, .. } => end - start,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when backed directly by a read-only `mmap` region (zero heap copy).
    #[inline]
    pub fn is_mapped(&self) -> bool {
        matches!(self.0, SharedBytesInner::Mapped { .. })
    }

    /// If backed by a read-only `mmap` file, returns `(aligned_ptr, aligned_len, offset_in_buf)`
    /// where `aligned_ptr` is aligned down to `page_size` (must be a power of two),
    /// `aligned_len` is a multiple of `page_size` within the kernel's page-rounded mapping,
    /// and `aligned_ptr + offset_in_buf` points to the start of this slice.
    pub(crate) fn mmap_page_aligned_range(
        &self,
        page_size: usize,
    ) -> Option<(*const u8, usize, usize)> {
        if page_size == 0 || !page_size.is_power_of_two() {
            return None;
        }
        let SharedBytesInner::Mapped { mmap, start, end } = &self.0 else {
            return None;
        };
        if start == end {
            return None;
        }
        let base_addr = mmap.ptr as usize;
        if (base_addr & (page_size - 1)) != 0 {
            return None;
        }
        let mask = page_size - 1;
        let aligned_start = *start & !mask;
        let aligned_end = (*end + mask) & !mask;
        let mapped_cap = (mmap.len + mask) & !mask;
        if aligned_end > mapped_cap {
            return None;
        }
        let aligned_len = aligned_end - aligned_start;
        let offset_in_buf = *start - aligned_start;
        // SAFETY: `aligned_start <= *start < *end <= aligned_end <= mapped_cap` within `mmap`.
        let aligned_ptr = unsafe { mmap.ptr.add(aligned_start) };
        Some((aligned_ptr, aligned_len, offset_in_buf))
    }

    /// Return a zero-copy sub-slice of this buffer.
    pub fn slice(&self, range: Range<usize>) -> Self {
        assert!(
            range.start <= range.end && range.end <= self.len(),
            "SharedBytes::slice {:?} out of bounds for len {}",
            range,
            self.len()
        );
        match &self.0 {
            SharedBytesInner::Owned { data, start, .. } => Self(SharedBytesInner::Owned {
                data: Arc::clone(data),
                start: start + range.start,
                end: start + range.end,
            }),
            SharedBytesInner::Mapped { mmap, start, .. } => Self(SharedBytesInner::Mapped {
                mmap: Arc::clone(mmap),
                start: start + range.start,
                end: start + range.end,
            }),
        }
    }
}

impl Deref for SharedBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for SharedBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Vec<u8>> for SharedBytes {
    fn from(v: Vec<u8>) -> Self {
        Self::from_vec(v)
    }
}

impl From<Arc<[u8]>> for SharedBytes {
    fn from(a: Arc<[u8]>) -> Self {
        Self::from_arc(a)
    }
}

impl From<&[u8]> for SharedBytes {
    fn from(s: &[u8]) -> Self {
        Self::from_arc(Arc::from(s))
    }
}

impl fmt::Debug for SharedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedBytes")
            .field("len", &self.len())
            .field("mapped", &self.is_mapped())
            .finish()
    }
}

impl PartialEq for SharedBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SharedBytes {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn shared_bytes_owned_and_mapped_zero_copy_slicing() {
        let owned = SharedBytes::from_vec((0..64u8).collect());
        assert!(!owned.is_mapped());
        assert_eq!(owned.len(), 64);
        let sub = owned.slice(10..26);
        assert_eq!(sub.as_slice(), &(10..26u8).collect::<Vec<_>>()[..]);
        assert!(!sub.is_mapped());

        let mut path = std::env::temp_dir();
        path.push(format!(
            "gemma4_mmap_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut f = File::create(&path).unwrap();
            let payload: Vec<u8> = (0..128u8).collect();
            f.write_all(&payload).unwrap();
        }
        let mmap = Arc::new(MmapFile::open(&path).unwrap());
        let base_ptr = mmap.as_slice().as_ptr();
        let view = SharedBytes::from_mmap_range(Arc::clone(&mmap), 16, 80);
        let sub_view = view.slice(8..24);
        assert!(view.is_mapped());
        assert!(sub_view.is_mapped());
        assert_eq!(sub_view.as_slice(), &(24..40u8).collect::<Vec<_>>()[..]);
        // Confirm pointer points directly into the mmap region with zero copy
        assert_eq!(sub_view.as_slice().as_ptr(), unsafe { base_ptr.add(24) });
        // Confirm page-aligned Metal NoCopy helper returns valid aligned range & offset
        let (aligned_ptr, aligned_len, offset_in_buf) =
            sub_view.mmap_page_aligned_range(4096).unwrap();
        assert_eq!(aligned_ptr, base_ptr);
        assert_eq!(aligned_len, 4096);
        assert_eq!(offset_in_buf, 24);
        assert_eq!(
            unsafe { aligned_ptr.add(offset_in_buf) },
            sub_view.as_slice().as_ptr()
        );
        assert!(owned.mmap_page_aligned_range(4096).is_none());
        drop(mmap);
        // Sub-view keeps the mapping alive independently
        assert_eq!(sub_view.as_slice(), &(24..40u8).collect::<Vec<_>>()[..]);
        let _ = std::fs::remove_file(&path);
    }
}
