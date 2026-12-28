//! Token & per-layer embedding tables (`F32` or native GGML quantized) with shared `Arc` storage.

use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::gguf::{dequantize_row, GgmlType, GgufFile};

pub enum EmbeddingTable {
    F32 {
        data: std::sync::Arc<[f32]>,
        dim: usize,
    },
    Quantized {
        ggml_type: GgmlType,
        data: std::sync::Arc<[u8]>,
        cols: usize,
        sub_rows: usize,
        sub_row_bytes: usize,
        dim: usize,
    },
}

impl EmbeddingTable {
    pub fn from_f32(data: Vec<f32>, dim: usize) -> Self {
        Self::F32 {
            data: std::sync::Arc::from(data),
            dim,
        }
    }

    /// Share the underlying embedding weights with a tied `lm_head` `WeightMatrix` without
    /// duplicating hundreds of MB / GB of host RAM.
    pub fn to_shared_weight_matrix(
        &self,
        out_features: usize,
        in_features: usize,
        backend: &Backend,
    ) -> Result<WeightMatrix> {
        match self {
            Self::F32 { data, .. } => WeightMatrix::from_shared_f32(
                out_features,
                in_features,
                std::sync::Arc::clone(data),
                backend,
            ),
            Self::Quantized {
                ggml_type, data, ..
            } => WeightMatrix::from_shared_quantized(
                out_features,
                in_features,
                *ggml_type,
                std::sync::Arc::clone(data),
                backend,
            ),
        }
    }

    pub fn from_gguf(gguf: &GgufFile, name: &str, dim: usize) -> Result<Self> {
        let (info, raw) = gguf.tensor_raw(name)?;
        if info.ggml_type == GgmlType::F32 {
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            return Ok(Self::F32 {
                data: std::sync::Arc::from(data),
                dim,
            });
        }
        let cols = *info.dims.first().unwrap_or(&dim);
        let sub_rows = dim / cols;
        debug_assert_eq!(sub_rows * cols, dim);
        let sub_row_bytes = info.ggml_type.row_bytes(cols);
        Ok(Self::Quantized {
            ggml_type: info.ggml_type,
            data: std::sync::Arc::from(raw),
            cols,
            sub_rows,
            sub_row_bytes,
            dim,
        })
    }

    pub fn lookup_scaled(&self, idx: usize, scale: f32, dst: &mut [f32]) {
        match self {
            Self::F32 { data, dim } => {
                let src = &data[idx * dim..(idx + 1) * dim];
                for (o, &v) in dst.iter_mut().zip(src.iter()) {
                    *o = v * scale;
                }
            }
            Self::Quantized {
                ggml_type,
                data,
                cols,
                sub_rows,
                sub_row_bytes,
                ..
            } => {
                let token_bytes = sub_rows * sub_row_bytes;
                let base = idx * token_bytes;
                for s in 0..*sub_rows {
                    let src = &data[base + s * sub_row_bytes..base + (s + 1) * sub_row_bytes];
                    let out = &mut dst[s * cols..(s + 1) * cols];
                    dequantize_row(src, *ggml_type, out);
                }
                for o in dst.iter_mut() {
                    *o *= scale;
                }
            }
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32 { data, .. } => data.to_vec(),
            Self::Quantized {
                data,
                sub_rows,
                sub_row_bytes,
                dim,
                ..
            } => {
                let token_bytes = sub_rows * sub_row_bytes;
                let vocab = data.len() / token_bytes;
                let mut out = vec![0.0f32; vocab * dim];
                for idx in 0..vocab {
                    self.lookup_scaled(idx, 1.0, &mut out[idx * dim..(idx + 1) * dim]);
                }
                out
            }
        }
    }
}
