use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::formats::json::JsonValue;
use crate::formats::mmap::MmapFile;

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
                    .ok_or_else(|| {
                        Error::Safetensors(format!("shape byte_size overflow for {name}"))
                    })?;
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

/// IEEE 754 f32 to half-precision (binary16) conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to Inf
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        // Subnormal or underflow to zero
        if unbiased < -25 {
            return sign;
        }
        let full_mant = 0x0080_0000 | mant;
        let shift = (-14 - unbiased) + 13;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant + 1
    } else {
        h_mant
    };
    sign | ((h_exp + rounded) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_handles_special_and_subnormal_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
        assert!(f16_to_f32(0x7E00).is_nan());
        // Smallest positive subnormal: 2^-24
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);

        // Round-trip f32_to_f16
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!((f16_to_f32(f32_to_f16(std::f32::consts::PI)) - 3.140625).abs() < 1e-5);
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
    }

    #[test]
    fn rejects_malformed_safetensors_and_path_traversal() {
        let dir = std::env::temp_dir().join(format!("gemma4_st_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Header length overflow (u64::MAX)
        let bad_hdr = dir.join("bad_hdr.safetensors");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(b"{}");
        std::fs::write(&bad_hdr, &bytes).unwrap();
        assert!(SafeTensors::load_files(&[bad_hdr]).is_err());

        // 2. Shape * dtype mismatch with data_offsets
        let bad_shape = dir.join("bad_shape.safetensors");
        let hdr = br#"{"w":{"dtype":"F32","shape":[4,4],"data_offsets":[0,4]}}"#;
        let mut sbytes = Vec::new();
        sbytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        sbytes.extend_from_slice(hdr);
        sbytes.extend_from_slice(&[0u8; 4]);
        std::fs::write(&bad_shape, &sbytes).unwrap();
        assert!(SafeTensors::load_files(&[bad_shape]).is_err());

        // 3. Path traversal in model.safetensors.index.json
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(SafeTensors::load_dir(&dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_bad_utf8_and_oob_offsets_safetensors() {
        let dir = std::env::temp_dir().join(format!("gemma4_st_neg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Truncated file (< 8 bytes)
        let f_trunc = dir.join("trunc.safetensors");
        std::fs::write(&f_trunc, b"\x01\x02\x03").unwrap();
        assert!(SafeTensors::load_files(&[f_trunc]).is_err());

        // 2. Invalid UTF-8 header bytes
        let f_utf8 = dir.join("utf8.safetensors");
        let mut b = Vec::new();
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        std::fs::write(&f_utf8, &b).unwrap();
        assert!(SafeTensors::load_files(&[f_utf8]).is_err());

        // 3. Inverted data_offsets [8, 4]
        let f_inv = dir.join("inv.safetensors");
        let hdr = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#;
        let mut b = Vec::new();
        b.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        b.extend_from_slice(hdr);
        b.extend_from_slice(&[0u8; 16]);
        std::fs::write(&f_inv, &b).unwrap();
        assert!(SafeTensors::load_files(&[f_inv]).is_err());

        // 4. Out-of-bounds data_offsets beyond file end
        let f_oob = dir.join("oob.safetensors");
        let hdr = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut b = Vec::new();
        b.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        b.extend_from_slice(hdr);
        b.extend_from_slice(&[0u8; 4]);
        std::fs::write(&f_oob, &b).unwrap();
        assert!(SafeTensors::load_files(&[f_oob]).is_err());

        // 5. Unknown dtype
        let f_dtype = dir.join("dtype.safetensors");
        let hdr = br#"{"w":{"dtype":"FP99","shape":[1],"data_offsets":[0,4]}}"#;
        let mut b = Vec::new();
        b.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        b.extend_from_slice(hdr);
        b.extend_from_slice(&[0u8; 4]);
        std::fs::write(&f_dtype, &b).unwrap();
        assert!(SafeTensors::load_files(&[f_dtype]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
