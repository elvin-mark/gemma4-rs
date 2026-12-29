//! Zero-dependency GGUF v2/v3 parser with POSIX `mmap` and GGML dequantization
//! supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::formats::mmap::{MmapFile, SharedBytes};
use crate::formats::safetensors::f16_to_f32;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization / storage types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::BF16),
            other => Err(Error::Gguf(format!(
                "unsupported GGML tensor type id: {other}"
            ))),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18, // f16 scale (2) + 16 bytes (32 nibbles)
            Self::Q4_1 => 20, // f16 scale (2) + f16 min (2) + 16 bytes
            Self::Q5_0 => 22, // f16 scale (2) + qh (4) + 16 bytes
            Self::Q5_1 => 24, // f16 scale (2) + f16 min (2) + qh (4) + 16 bytes
            Self::Q8_0 => 34, // f16 scale (2) + 32 i8 quants
            Self::Q4K => 144, // f16 d (2) + f16 dmin (2) + scales (12) + qs (128)
            Self::Q5K => 176, // f16 d (2) + f16 dmin (2) + scales (12) + qh (32) + qs (128)
            Self::Q6K => 210, // ql (128) + qh (64) + scales (16) + f16 d (2)
        }
    }

    pub fn checked_row_bytes(self, cols: usize) -> Result<usize> {
        let bs = self.block_size();
        if !cols.is_multiple_of(bs) {
            return Err(Error::Gguf(format!(
                "GGUF row width {cols} is not divisible by block size {bs} for {self:?}"
            )));
        }
        (cols / bs)
            .checked_mul(self.type_size())
            .ok_or_else(|| Error::Gguf("GGUF row_bytes overflow".into()))
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        assert!(
            cols.is_multiple_of(bs),
            "row width {cols} is not divisible by block size {bs} for {self:?}"
        );
        (cols / bs) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::U32(v) => Some(v as f64),
            Self::I32(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::U8(v) => Some(v != 0),
            Self::I8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions in GGML order: `dims[0]` is the innermost (contiguous) dimension.
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn checked_byte_size(&self) -> Result<usize> {
        let cols = *self.dims.first().unwrap_or(&1);
        let rows = self
            .dims
            .iter()
            .skip(1)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {} shape overflow", self.name)))?;
        let rb = self.ggml_type.checked_row_bytes(cols)?;
        rows.checked_mul(rb)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {} byte_size overflow", self.name)))
    }

    pub fn byte_size(&self) -> usize {
        let cols = *self.dims.first().unwrap_or(&1);
        let rows: usize = self.dims.iter().skip(1).product();
        rows * self.ggml_type.row_bytes(cols)
    }
}

/// Memory-mapped GGUF v2/v3 file.
pub struct GgufFile {
    mmap: Arc<MmapFile>,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    data_offset: usize,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = Arc::new(MmapFile::open(path)?);
        let bytes = mmap.as_slice();
        if bytes.len() < 24 {
            return Err(Error::Gguf("GGUF file too small".into()));
        }
        let mut r = BinReader::new(bytes);

        let magic = r.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(Error::Gguf("invalid GGUF magic header".into()));
        }
        let version = r.read_u32()?;
        if version != 2 && version != 3 {
            return Err(Error::Gguf(format!("unsupported GGUF version: {version}")));
        }
        let tensor_count = usize::try_from(r.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(r.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF kv_count overflow".into()))?;

        let mut metadata = HashMap::with_capacity(kv_count.min(65_536));
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let val_type = r.read_u32()?;
            let val = r.read_value(val_type, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Gguf(format!(
                "invalid GGUF general.alignment: {alignment}"
            )));
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(65_536));
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            if n_dims > 16 {
                return Err(Error::Gguf(format!(
                    "GGUF tensor {name} has too many dimensions: {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(r.read_u64()?)
                    .map_err(|_| Error::Gguf("GGUF tensor dim overflow".into()))?;
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(r.read_u32()?)?;
            let offset = usize::try_from(r.read_u64()?)
                .map_err(|_| Error::Gguf("GGUF tensor offset overflow".into()))?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let data_offset = r
            .pos
            .checked_add(alignment - 1)
            .map(|v| (v / alignment) * alignment)
            .ok_or_else(|| Error::Gguf("GGUF data_offset overflow".into()))?;
        if data_offset > bytes.len() {
            return Err(Error::Gguf("GGUF data_offset out of bounds".into()));
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    fn tensor_range(&self, name: &str) -> Result<(&GgufTensorInfo, usize, usize)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Gguf(format!("missing GGUF tensor: {name}")))?;
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} offset overflow")))?;
        let size = info.checked_byte_size()?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} end offset overflow")))?;
        let bytes = self.mmap.as_slice();
        if end > bytes.len() {
            return Err(Error::Gguf(format!(
                "GGUF tensor {name} exceeds file bounds"
            )));
        }
        Ok((info, start, end))
    }

    pub fn tensor_raw(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8])> {
        let (info, start, end) = self.tensor_range(name)?;
        Ok((info, &self.mmap.as_slice()[start..end]))
    }

    /// Return a zero-copy `SharedBytes` view backed directly by this file's `mmap` region.
    pub fn tensor_shared(&self, name: &str) -> Result<(&GgufTensorInfo, SharedBytes)> {
        let (info, start, end) = self.tensor_range(name)?;
        Ok((
            info,
            SharedBytes::from_mmap_range(Arc::clone(&self.mmap), start, end),
        ))
    }

    /// Dequantize a tensor to contiguous `Vec<f32>` along with its GGML dimensions.
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (info, raw) = self.tensor_raw(name)?;
        let cols = *info.dims.first().unwrap_or(&1);
        let rows = info
            .dims
            .iter()
            .skip(1)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} rows overflow")))?;
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} numel overflow")))?;
        let mut out = vec![0.0f32; numel];
        dequantize_matrix(raw, info.ggml_type, rows, cols, &mut out);
        Ok((info.dims.clone(), out))
    }

    pub fn load_scalar_f32(&self, name: &str) -> Result<f32> {
        let (_, data) = self.load_f32(name)?;
        data.first()
            .copied()
            .ok_or_else(|| Error::Gguf(format!("empty scalar GGUF tensor {name}")))
    }
}

// ============================================================================
// Binary Reader
// ============================================================================

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.bytes.len().saturating_sub(self.pos) {
            return Err(Error::Gguf("unexpected EOF in GGUF header".into()));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF string length overflow".into()))?;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn read_value(&mut self, val_type: u32, depth: usize) -> Result<GgufValue> {
        const MAX_GGUF_ARRAY_DEPTH: usize = 16;
        match val_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_GGUF_ARRAY_DEPTH {
                    return Err(Error::Gguf("GGUF metadata array nesting too deep".into()));
                }
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| Error::Gguf("GGUF array length overflow".into()))?;
                let mut arr = Vec::with_capacity(len.min(65_536));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(Error::Gguf(format!(
                "unsupported GGUF metadata type {other}"
            ))),
        }
    }
}

// ============================================================================
// GGML Row Dequantizers (exact match to llama.cpp ggml-quants.c)
// ============================================================================

pub fn dequantize_matrix(
    raw: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let row_bytes = ggml_type.row_bytes(cols);
    for r in 0..rows {
        let src = &raw[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut out[r * cols..(r + 1) * cols];
        dequantize_row(src, ggml_type, dst);
    }
}

pub fn dequantize_row(src: &[u8], ggml_type: GgmlType, dst: &mut [f32]) {
    match ggml_type {
        GgmlType::F32 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
                *o = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *o = f16_to_f32(u16::from_le_bytes(chunk));
            }
        }
        GgmlType::BF16 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *o = f32::from_bits((u16::from_le_bytes(chunk) as u32) << 16);
            }
        }
        GgmlType::Q8_0 => dequantize_row_q8_0(src, dst),
        GgmlType::Q4_0 => dequantize_row_q4_0(src, dst),
        GgmlType::Q4_1 => dequantize_row_q4_1(src, dst),
        GgmlType::Q5_0 => dequantize_row_q5_0(src, dst),
        GgmlType::Q5_1 => dequantize_row_q5_1(src, dst),
        GgmlType::Q4K => dequantize_row_q4_k(src, dst),
        GgmlType::Q5K => dequantize_row_q5_k(src, dst),
        GgmlType::Q6K => dequantize_row_q6_k(src, dst),
    }
}

pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = (qs[i] as i8) as f32 * d;
        }
    }
}

pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v0 = (qs[i] & 0x0F) as i32 - 8;
            let v1 = (qs[i] >> 4) as i32 - 8;
            out[i] = v0 as f32 * d;
            out[i + 16] = v1 as f32 * d;
        }
    }
}

pub fn dequantize_row_q4_1(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v0 = (qs[i] & 0x0F) as f32;
            let v1 = (qs[i] >> 4) as f32;
            out[i] = v0 * d + m;
            out[i + 16] = v1 * d + m;
        }
    }
}

pub fn dequantize_row_q5_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let xh0 = ((qh >> i) & 1) << 4;
            let xh1 = ((qh >> (i + 16)) & 1) << 4;
            let v0 = ((qs[i] & 0x0F) as u32 | xh0) as i32 - 16;
            let v1 = ((qs[i] >> 4) as u32 | xh1) as i32 - 16;
            out[i] = v0 as f32 * d;
            out[i + 16] = v1 as f32 * d;
        }
    }
}

pub fn dequantize_row_q5_1(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 24..(b + 1) * 24];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let xh0 = ((qh >> i) & 1) << 4;
            let xh1 = ((qh >> (i + 16)) & 1) << 4;
            let v0 = ((qs[i] & 0x0F) as u32 | xh0) as f32;
            let v1 = ((qs[i] >> 4) as u32 | xh1) as f32;
            out[i] = v0 * d + m;
            out[i + 16] = v1 * d + m;
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                out[j + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - min1;
                out[j + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - min2;
            }
            q_off += 32;
            is += 2;
        }
    }
}

pub fn dequantize_row_q5_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[j + l] = d1 * ((qs[q_off + l] & 0x0F) + h1) as f32 - min1;
                out[j + 32 + l] = d2 * ((qs[q_off + l] >> 4) + h2) as f32 - min2;
            }
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let out = &mut dst[b * 256..(b + 1) * 256];

        for n in (0..256).step_by(128) {
            let ql_s = &ql[n / 2..n / 2 + 64];
            let qh_s = &qh[n / 4..n / 4 + 32];
            let sc_s = &sc[n / 16..n / 16 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_s[l] & 0xF) | ((qh_s[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql_s[l + 32] & 0xF) | (((qh_s[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 3) << 4)) as i8 - 32;
                out[n + l] = d * (sc_s[is] as i8) as f32 * q1 as f32;
                out[n + l + 32] = d * (sc_s[is + 2] as i8) as f32 * q2 as f32;
                out[n + l + 64] = d * (sc_s[is + 4] as i8) as f32 * q3 as f32;
                out[n + l + 96] = d * (sc_s[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequantizers_match_reference_values() {
        // F16 (0x3C00 = 1.0, 0xC000 = -2.0)
        let f16_bytes = [0x00u8, 0x3C, 0x00, 0xC0];
        let mut out2 = [0.0f32; 2];
        dequantize_row(&f16_bytes, GgmlType::F16, &mut out2);
        assert_eq!(out2, [1.0, -2.0]);

        // BF16 (0x3F80 = 1.0, 0x4040 = 3.0)
        let bf16_bytes = [0x80u8, 0x3F, 0x40, 0x40];
        dequantize_row(&bf16_bytes, GgmlType::BF16, &mut out2);
        assert_eq!(out2, [1.0, 3.0]);

        // Q8_0: 2B f16 scale (1.0 = 0x3C00) + 32 i8 values
        let mut q8_blk = [0u8; 34];
        q8_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..32 {
            q8_blk[2 + i] = ((i as i8) - 16) as u8;
        }
        let mut out32 = [0.0f32; 32];
        dequantize_row(&q8_blk, GgmlType::Q8_0, &mut out32);
        for (i, &v) in out32.iter().enumerate() {
            assert!((v - ((i as f32) - 16.0)).abs() < 1e-5);
        }

        // Q4_0: 2B f16 scale (0.5 = 0x3800) + 16B nibbles (all 0x97 => lo=7 -> -1, hi=9 -> +1)
        let mut q4_blk = [0x97u8; 18];
        q4_blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        dequantize_row(&q4_blk, GgmlType::Q4_0, &mut out32);
        for &v in &out32[..16] {
            assert!((v - (-0.5)).abs() < 1e-5);
        }
        for &v in &out32[16..] {
            assert!((v - 0.5).abs() < 1e-5);
        }

        // Q4_1: d=1.0, m=2.0, nibbles all 0x31 => lo=1 (val 3.0), hi=3 (val 5.0)
        let mut q4_1_blk = [0x31u8; 20];
        q4_1_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4_1_blk[2..4].copy_from_slice(&0x4000u16.to_le_bytes());
        dequantize_row(&q4_1_blk, GgmlType::Q4_1, &mut out32);
        assert!((out32[0] - 3.0).abs() < 1e-5);
        assert!((out32[16] - 5.0).abs() < 1e-5);

        // Q5_0, Q5_1, Q4_K, Q5_K, Q6_K zero-block sanity (no panics, exact zeros)
        let z_q5_0 = [0u8; 22];
        dequantize_row(&z_q5_0, GgmlType::Q5_0, &mut out32);
        assert!(out32.iter().all(|&v| v == 0.0));

        let z_q5_1 = [0u8; 24];
        dequantize_row(&z_q5_1, GgmlType::Q5_1, &mut out32);
        assert!(out32.iter().all(|&v| v == 0.0));

        let mut out256 = [1.0f32; 256];
        dequantize_row(&[0u8; 144], GgmlType::Q4K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 176], GgmlType::Q5K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 210], GgmlType::Q6K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_malformed_gguf_headers_and_zero_alignment() {
        let tmp = std::env::temp_dir().join(format!("gemma4_bad_gguf_{}.gguf", std::process::id()));

        // Bad magic
        std::fs::write(
            &tmp,
            b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // Valid v3 header with general.alignment = 0 -> must return Err, not div-by-zero panic
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let key = b"general.alignment";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // U32
        buf.extend_from_slice(&0u32.to_le_bytes()); // alignment = 0
        std::fs::write(&tmp, &buf).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rejects_truncated_overflow_and_bad_utf8_gguf() {
        let tmp =
            std::env::temp_dir().join(format!("gemma4_fuzz_gguf_{}.gguf", std::process::id()));

        // 1. Truncated header (< 24 bytes)
        std::fs::write(&tmp, b"GGUF\x03\x00\x00").unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 2. Unsupported version (v99)
        let mut v99 = Vec::new();
        v99.extend_from_slice(b"GGUF");
        v99.extend_from_slice(&99u32.to_le_bytes());
        v99.extend_from_slice(&0u64.to_le_bytes());
        v99.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&tmp, &v99).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 3. Huge kv_count with truncated body (must not OOM or panic)
        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(b"GGUF");
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&0u64.to_le_bytes());
        huge_kv.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&tmp, &huge_kv).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 4. Invalid UTF-8 metadata key
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(b"GGUF");
        bad_utf8.extend_from_slice(&3u32.to_le_bytes());
        bad_utf8.extend_from_slice(&0u64.to_le_bytes());
        bad_utf8.extend_from_slice(&1u64.to_le_bytes());
        bad_utf8.extend_from_slice(&2u64.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8.extend_from_slice(&4u32.to_le_bytes());
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        std::fs::write(&tmp, &bad_utf8).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 5. Tensor with overflowing element count
        let info = GgufTensorInfo {
            name: "overflow".into(),
            dims: vec![usize::MAX, 2],
            ggml_type: GgmlType::F32,
            offset: 0,
        };
        assert!(info.checked_byte_size().is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn gguf_tensor_shared_keeps_cpu_weights_and_embeddings_zero_copy_mapped() {
        use crate::backend::{Backend, DevicePreference, WeightMatrix, WeightStorage};
        use crate::model::text::EmbeddingTable;

        let tmp = std::env::temp_dir().join(format!(
            "gemma4_zero_copy_gguf_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        // Build a minimal valid GGUF v3 file containing one [32, 2] Q4_0 tensor (2 rows × 18 bytes).
        // Row 0: scale=0.5 (0x3800), nibbles=0x97 => first 16 = -0.5, last 16 = +0.5
        // Row 1: scale=1.0 (0x3C00), nibbles=0x99 => all 32 = +1.0
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        let name = b"w.weight";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&32u64.to_le_bytes()); // cols = 32
        buf.extend_from_slice(&2u64.to_le_bytes()); // rows = 2
        buf.extend_from_slice(&(GgmlType::Q4_0 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        while buf.len() % DEFAULT_ALIGNMENT != 0 {
            buf.push(0);
        }
        let mut row0 = [0x97u8; 18];
        row0[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        let mut row1 = [0x99u8; 18];
        row1[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        buf.extend_from_slice(&row0);
        buf.extend_from_slice(&row1);
        std::fs::write(&tmp, &buf).unwrap();

        let cpu = Backend::new(DevicePreference::Cpu).unwrap();
        let (wm, emb) = {
            let gguf = GgufFile::open(&tmp).unwrap();
            let (info, shared) = gguf.tensor_shared("w.weight").unwrap();
            assert!(shared.is_mapped());
            let wm = WeightMatrix::from_shared_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                shared,
                &cpu,
            )
            .unwrap();
            let emb = EmbeddingTable::from_gguf(&gguf, "w.weight", 32).unwrap();
            (wm, emb)
        }; // `gguf` dropped here; `wm` and `emb` must retain the mmap cleanly.

        match &wm.storage {
            WeightStorage::Quantized { data, .. } => assert!(data.is_mapped()),
            _ => panic!("expected Quantized storage"),
        }
        match &emb {
            EmbeddingTable::Quantized { data, .. } => assert!(data.is_mapped()),
            _ => panic!("expected Quantized embedding table"),
        }

        let x = vec![1.0f32; 32];
        let y = cpu.linear(&x, &wm, None, 1);
        assert!((y[0] - 0.0).abs() < 1e-4, "row 0 dot = {}", y[0]);
        assert!((y[1] - 32.0).abs() < 1e-3, "row 1 dot = {}", y[1]);

        let mut emb_row = [0.0f32; 32];
        emb.lookup_scaled(1, 2.0, &mut emb_row);
        assert!(emb_row.iter().all(|&v| (v - 2.0).abs() < 1e-5));

        let _ = std::fs::remove_file(&tmp);
    }
}
