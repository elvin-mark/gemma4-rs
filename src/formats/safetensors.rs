use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::formats::json::JsonValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    I32,
    I64,
    U8,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(DType::F32),
            "BF16" => Ok(DType::BF16),
            "F16" => Ok(DType::F16),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            "U8" => Ok(DType::U8),
            other => Err(Error::Safetensors(format!("unsupported dtype: {other}"))),
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::I64 => 8,
            DType::U8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

/// Zero-copy memory-mapped read-only file.
struct MmapFile {
    ptr: *const u8,
    len: usize,
    _file: File,
}

// SAFETY: The mapped region is read-only and backed by an open File owned by this struct.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(Error::Safetensors(format!(
                "empty safetensors file: {}",
                path.display()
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
            fn munmap(addr: *mut u8, length: usize) -> i32;
        }

        // SAFETY: fd is a valid open file descriptor and len > 0.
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
            return Err(Error::Safetensors(format!(
                "mmap failed for {}",
                path.display()
            )));
        }
        let _ = munmap; // referenced in Drop
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            _file: file,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for self.len bytes for the lifetime of self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut u8, length: usize) -> i32;
        }
        // SAFETY: ptr and len came directly from a successful mmap call.
        unsafe {
            munmap(self.ptr as *mut u8, self.len);
        }
    }
}

struct Shard {
    mmap: MmapFile,
    data_start: usize,
}

/// Multi-shard safetensors archive with zero-copy mmap access.
pub struct SafeTensors {
    shards: Vec<Shard>,
    tensors: HashMap<String, (usize, TensorInfo)>,
}

impl SafeTensors {
    /// Load either a single `model.safetensors` file or a sharded `model.safetensors.index.json`
    /// from a model directory.
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)?;
            let json = JsonValue::parse(&text)?;
            let weight_map = json
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| Error::Safetensors("missing weight_map in index.json".into()))?;
            let mut shard_files: Vec<PathBuf> = Vec::new();
            for v in weight_map.values() {
                if let Some(s) = v.as_str() {
                    let rel = Path::new(s);
                    if rel.components().any(|c| {
                        matches!(
                            c,
                            std::path::Component::ParentDir
                                | std::path::Component::RootDir
                                | std::path::Component::Prefix(_)
                        )
                    }) {
                        return Err(Error::Safetensors(format!(
                            "unsafe shard path in index.json: {s}"
                        )));
                    }
                    shard_files.push(dir.join(rel));
                }
            }
            shard_files.sort();
            shard_files.dedup();
            return Self::load_files(&shard_files);
        }

        let single = dir.join("model.safetensors");
        if single.exists() {
            return Self::load_files(&[single]);
        }

        // Fall back to any *.safetensors in the directory.
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(Error::Safetensors(format!(
                "no safetensors files found in {}",
                dir.display()
            )));
        }
        Self::load_files(&files)
    }

    pub fn load_files(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();

        for (shard_idx, path) in paths.iter().enumerate() {
            let mmap = MmapFile::open(path)?;
            let bytes = mmap.as_slice();
            if bytes.len() < 8 {
                return Err(Error::Safetensors(
                    "file too small for header length".into(),
                ));
            }
            let header_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
                .map_err(|_| Error::Safetensors("header_len overflow".into()))?;
            let data_start = 8usize
                .checked_add(header_len)
                .ok_or_else(|| Error::Safetensors("header_len exceeds file size".into()))?;
            if data_start > bytes.len() {
                return Err(Error::Safetensors("header_len exceeds file size".into()));
            }
            let header_str = std::str::from_utf8(&bytes[8..data_start])
                .map_err(|_| Error::Safetensors("invalid UTF-8 in safetensors header".into()))?;
            let header = JsonValue::parse(header_str)?;
            let obj = header
                .as_object()
                .ok_or_else(|| Error::Safetensors("header is not a JSON object".into()))?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = DType::parse(
                    val.get("dtype")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| Error::Safetensors(format!("missing dtype for {name}")))?,
                )?;
                let shape: Vec<usize> = val
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| Error::Safetensors(format!("missing shape for {name}")))?
                    .iter()
                    .map(|v| {
                        v.as_usize().ok_or_else(|| {
                            Error::Safetensors(format!("invalid shape dim for {name}"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let offsets = val
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        Error::Safetensors(format!("missing data_offsets for {name}"))
                    })?;
                if offsets.len() != 2 {
                    return Err(Error::Safetensors(format!(
                        "invalid data_offsets length for {name}"
                    )));
                }
                let start = offsets[0].as_usize().ok_or_else(|| {
                    Error::Safetensors(format!("invalid start offset for {name}"))
                })?;
                let end = offsets[1]
                    .as_usize()
                    .ok_or_else(|| Error::Safetensors(format!("invalid end offset for {name}")))?;
                let end_abs = data_start.checked_add(end).ok_or_else(|| {
                    Error::Safetensors(format!("data_offsets overflow for {name}"))
                })?;
                if end_abs > bytes.len() || start > end {
                    return Err(Error::Safetensors(format!(
                        "out-of-bounds data_offsets for {name}"
                    )));
                }
                let expected_bytes = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .and_then(|numel| numel.checked_mul(dtype.byte_size()))
                    .ok_or_else(|| Error::Safetensors(format!("shape byte_size overflow for {name}")))?;
                if end - start != expected_bytes {
                    return Err(Error::Safetensors(format!(
                        "tensor {name} byte size {} does not match shape*dtype {expected_bytes}",
                        end - start
                    )));
                }
                tensors.insert(
                    name.clone(),
                    (
                        shard_idx,
                        TensorInfo {
                            dtype,
                            shape,
                            data_offsets: (start, end),
                        },
                    ),
                );
            }

            shards.push(Shard { mmap, data_start });
        }

        Ok(Self { shards, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|(_, info)| info)
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let (shard_idx, info) = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Safetensors(format!("missing tensor: {name}")))?;
        let shard = &self.shards[*shard_idx];
        let slice = &shard.mmap.as_slice()
            [shard.data_start + info.data_offsets.0..shard.data_start + info.data_offsets.1];
        Ok((info, slice))
    }

    /// Load a tensor and convert it to contiguous `Vec<f32>` along with its shape.
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (info, bytes) = self.raw_bytes(name)?;
        let numel: usize = info.shape.iter().product();
        let mut out = Vec::with_capacity(numel);
        match info.dtype {
            DType::F32 => {
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
            DType::BF16 => {
                for &chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    out.push(f32::from_bits((bits as u32) << 16));
                }
            }
            DType::F16 => {
                for &chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    out.push(f16_to_f32(bits));
                }
            }
            other => {
                return Err(Error::Safetensors(format!(
                    "cannot convert tensor {name} of dtype {other:?} to f32"
                )));
            }
        }
        Ok((info.shape.clone(), out))
    }

    /// Load a scalar (0D or 1-element) tensor as f32.
    pub fn load_scalar_f32(&self, name: &str) -> Result<f32> {
        let (_, data) = self.load_f32(name)?;
        data.first()
            .copied()
            .ok_or_else(|| Error::Safetensors(format!("empty scalar tensor {name}")))
    }
}

/// Exact IEEE 754 half-precision (binary16) to f32 conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
            f32::from_bits(bits)
        }
    } else if exp == 31 {
        let bits = sign | 0x7F80_0000 | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = sign | ((exp + 112) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}
