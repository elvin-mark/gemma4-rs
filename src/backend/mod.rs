pub mod cpu;
pub mod cuda;
pub mod metal;
pub mod vulkan;

use std::sync::Arc;

use crate::backend::cuda::{CudaBackend, CudaBuffer, CudaWeightDesc};
use crate::backend::metal::{MetalBackend, MetalBuffer, MetalWeightDesc};
use crate::backend::vulkan::{GpuBuffer, VulkanBackend, VulkanWeightDesc};
use crate::error::Result;
use crate::formats::gguf::GgmlType;
use crate::formats::SharedBytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Cpu,
    Gpu,
    Cuda,
    Metal,
    Vulkan,
    Auto,
}

/// Compute backend: multi-threaded AVX2/NEON CPU, NVIDIA CUDA, Apple Metal, or Vulkan GPU compute.
#[derive(Clone)]
pub enum Backend {
    Cpu { num_threads: usize },
    Cuda(Arc<CudaBackend>),
    Metal(Arc<MetalBackend>),
    Vulkan(Arc<VulkanBackend>),
}

/// Backing storage for a 2D weight matrix `[out_features, in_features]`.
pub enum WeightStorage {
    F32(Arc<[f32]>),
    Quantized {
        ggml_type: GgmlType,
        data: SharedBytes,
    },
}

enum GpuWeightBuf {
    Cuda {
        buf: Arc<CudaBuffer>,
        byte_offset: usize,
    },
    Metal {
        buf: Arc<MetalBuffer>,
        byte_offset: usize,
    },
    Vulkan {
        buf: Arc<GpuBuffer>,
        byte_offset: usize,
    },
}

/// A 2D weight matrix `[out_features, in_features]` stored compactly (F32 or GGML quantized)
/// on CPU and/or resident in GPU VRAM.
pub struct WeightMatrix {
    pub out_features: usize,
    pub in_features: usize,
    pub storage: WeightStorage,
    gpu_buf: Option<GpuWeightBuf>,
}

impl WeightMatrix {
    pub(crate) fn cuda_desc(&self) -> Option<CudaWeightDesc<'_>> {
        let GpuWeightBuf::Cuda { buf, byte_offset } = self.gpu_buf.as_ref()? else {
            return None;
        };
        let quant = match &self.storage {
            WeightStorage::F32(_) => None,
            WeightStorage::Quantized { ggml_type, .. } => {
                Some((*ggml_type as u32, ggml_type.row_bytes(self.in_features)))
            }
        };
        Some(CudaWeightDesc {
            buf,
            byte_offset: *byte_offset,
            quant,
            out_features: self.out_features,
            in_features: self.in_features,
        })
    }

    /// If `exps` share a single contiguous CUDA allocation (packed 3D MoE experts, either
    /// F32 or GGML quantized), returns `(buf, qtype_id, row_bytes, expert_stride)`.
    pub(crate) fn cuda_packed_moe_slices(
        exps: &[WeightMatrix],
    ) -> Option<(&CudaBuffer, u32, usize, usize)> {
        let first = exps.first()?;
        let GpuWeightBuf::Cuda {
            buf: buf0,
            byte_offset: off0,
        } = first.gpu_buf.as_ref()?
        else {
            return None;
        };
        if *off0 != 0 {
            return None;
        }
        let (qtype_id, row_bytes) = match &first.storage {
            WeightStorage::F32(_) => (0u32, first.in_features * 4),
            WeightStorage::Quantized { ggml_type, .. } => {
                (*ggml_type as u32, ggml_type.row_bytes(first.in_features))
            }
        };
        let stride = if exps.len() >= 2 {
            let GpuWeightBuf::Cuda {
                buf: buf1,
                byte_offset: off1,
            } = exps[1].gpu_buf.as_ref()?
            else {
                return None;
            };
            if !Arc::ptr_eq(buf0, buf1) || *off1 == 0 {
                return None;
            }
            *off1
        } else {
            first.out_features * row_bytes
        };
        Some((buf0, qtype_id, row_bytes, stride))
    }

    pub(crate) fn metal_desc(&self) -> Option<MetalWeightDesc<'_>> {
        let GpuWeightBuf::Metal { buf, byte_offset } = self.gpu_buf.as_ref()? else {
            return None;
        };
        let quant = match &self.storage {
            WeightStorage::F32(_) => None,
            WeightStorage::Quantized { ggml_type, .. } => {
                Some((*ggml_type as u32, ggml_type.row_bytes(self.in_features)))
            }
        };
        Some(MetalWeightDesc {
            buf,
            byte_offset: *byte_offset,
            quant,
            out_features: self.out_features,
            in_features: self.in_features,
        })
    }

    pub(crate) fn metal_packed_moe_slices(
        exps: &[WeightMatrix],
    ) -> Option<(&MetalBuffer, usize, u32, usize, usize)> {
        let first = exps.first()?;
        let GpuWeightBuf::Metal {
            buf: buf0,
            byte_offset: off0,
        } = first.gpu_buf.as_ref()?
        else {
            return None;
        };
        let (qtype_id, row_bytes) = match &first.storage {
            WeightStorage::F32(_) => (0u32, first.in_features * 4),
            WeightStorage::Quantized { ggml_type, .. } => {
                (*ggml_type as u32, ggml_type.row_bytes(first.in_features))
            }
        };
        let stride = if exps.len() >= 2 {
            let GpuWeightBuf::Metal {
                buf: buf1,
                byte_offset: off1,
            } = exps[1].gpu_buf.as_ref()?
            else {
                return None;
            };
            if !Arc::ptr_eq(buf0, buf1) || *off1 <= *off0 {
                return None;
            }
            *off1 - *off0
        } else {
            first.out_features * row_bytes
        };
        Some((buf0, *off0, qtype_id, row_bytes, stride))
    }

    pub(crate) fn vulkan_desc(&self) -> Option<VulkanWeightDesc<'_>> {
        let GpuWeightBuf::Vulkan { buf, byte_offset } = self.gpu_buf.as_ref()? else {
            return None;
        };
        let quant = match &self.storage {
            WeightStorage::F32(_) => None,
            WeightStorage::Quantized { ggml_type, .. } => {
                Some((*ggml_type as u32, ggml_type.row_bytes(self.in_features)))
            }
        };
        Some(VulkanWeightDesc {
            buf,
            byte_offset: *byte_offset,
            quant,
            out_features: self.out_features,
            in_features: self.in_features,
        })
    }

    pub(crate) fn vulkan_packed_moe_slices(
        exps: &[WeightMatrix],
    ) -> Option<(&GpuBuffer, usize, u32, usize, usize)> {
        let first = exps.first()?;
        let GpuWeightBuf::Vulkan {
            buf: buf0,
            byte_offset: off0,
        } = first.gpu_buf.as_ref()?
        else {
            return None;
        };
        let (qtype_id, row_bytes) = match &first.storage {
            WeightStorage::F32(_) => (0u32, first.in_features * 4),
            WeightStorage::Quantized { ggml_type, .. } => {
                (*ggml_type as u32, ggml_type.row_bytes(first.in_features))
            }
        };
        let stride = if exps.len() >= 2 {
            let GpuWeightBuf::Vulkan {
                buf: buf1,
                byte_offset: off1,
            } = exps[1].gpu_buf.as_ref()?
            else {
                return None;
            };
            if !Arc::ptr_eq(buf0, buf1) || *off1 <= *off0 {
                return None;
            }
            *off1 - *off0
        } else {
            first.out_features * row_bytes
        };
        Some((buf0, *off0, qtype_id, row_bytes, stride))
    }

    pub fn new(
        out_features: usize,
        in_features: usize,
        data: Vec<f32>,
        backend: &Backend,
    ) -> Result<Self> {
        Self::from_shared_f32(out_features, in_features, Arc::from(data), backend)
    }

    /// Construct a weight matrix backed by a shared `Arc<[f32]>` (e.g. tied `embed_tokens`/`lm_head`).
    pub fn from_shared_f32(
        out_features: usize,
        in_features: usize,
        data: Arc<[f32]>,
        backend: &Backend,
    ) -> Result<Self> {
        debug_assert_eq!(data.len(), out_features * in_features);
        let gpu_buf = match backend {
            Backend::Cuda(cu) => Some(GpuWeightBuf::Cuda {
                buf: Arc::new(cu.create_buffer_f32(&data)?),
                byte_offset: 0,
            }),
            Backend::Metal(mt) => Some(GpuWeightBuf::Metal {
                buf: Arc::new(mt.create_buffer_f32(&data)?),
                byte_offset: 0,
            }),
            Backend::Vulkan(vk) => Some(GpuWeightBuf::Vulkan {
                buf: Arc::new(vk.create_buffer_with_data(&data)?),
                byte_offset: 0,
            }),
            Backend::Cpu { .. } => None,
        };
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::F32(data),
            gpu_buf,
        })
    }

    /// Store a GGML quantized matrix natively (compressed bytes in CPU RAM and/or GPU VRAM).
    pub fn from_quantized(
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: Vec<u8>,
        backend: &Backend,
    ) -> Result<Self> {
        Self::from_shared_quantized(
            out_features,
            in_features,
            ggml_type,
            SharedBytes::from_vec(raw),
            backend,
        )
    }

    /// Construct a quantized weight matrix backed by a shared `SharedBytes` view
    /// (zero-copy `mmap` slice or shared `Arc<[u8]>`, e.g. tied `token_embd`/`lm_head`).
    pub fn from_shared_quantized(
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: impl Into<SharedBytes>,
        backend: &Backend,
    ) -> Result<Self> {
        let raw = raw.into();
        if ggml_type == GgmlType::F32 {
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            return Self::new(out_features, in_features, data, backend);
        }
        let gpu_buf = match backend {
            Backend::Cuda(cu) => Some(GpuWeightBuf::Cuda {
                buf: Arc::new(cu.create_buffer_bytes(&raw)?),
                byte_offset: 0,
            }),
            Backend::Metal(mt) => {
                let (buf, byte_offset) = mt.create_buffer_from_shared(&raw)?;
                Some(GpuWeightBuf::Metal {
                    buf: Arc::new(buf),
                    byte_offset,
                })
            }
            Backend::Vulkan(vk) => Some(GpuWeightBuf::Vulkan {
                buf: Arc::new(vk.create_device_buffer_bytes(&raw)?),
                byte_offset: 0,
            }),
            Backend::Cpu { .. } => None,
        };
        let host_data = if matches!(backend, Backend::Cuda(_) | Backend::Metal(_)) {
            SharedBytes::empty()
        } else {
            raw
        };
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::Quantized {
                ggml_type,
                data: host_data,
            },
            gpu_buf,
        })
    }

    /// Upload a packed 3D tensor `[num_slices, out_features, in_features]` (e.g. MoE experts)
    /// into a **single** contiguous GPU allocation and return one `WeightMatrix` per slice.
    pub fn from_quantized_packed_slices(
        num_slices: usize,
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: &[u8],
        backend: &Backend,
    ) -> Result<Vec<Self>> {
        if matches!(
            backend,
            Backend::Cuda(_) | Backend::Metal(_) | Backend::Vulkan(_)
        ) {
            Self::from_packed_slices_inner(
                num_slices,
                out_features,
                in_features,
                ggml_type,
                raw,
                None,
                backend,
            )
        } else {
            Self::from_shared_quantized_packed_slices(
                num_slices,
                out_features,
                in_features,
                ggml_type,
                SharedBytes::from(raw),
                backend,
            )
        }
    }

    /// Zero-copy `SharedBytes` variant of [`Self::from_quantized_packed_slices`]: slices
    /// `raw` directly without copying per-expert buffers on CPU/Vulkan.
    pub fn from_shared_quantized_packed_slices(
        num_slices: usize,
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: SharedBytes,
        backend: &Backend,
    ) -> Result<Vec<Self>> {
        let slice = raw.as_slice();
        Self::from_packed_slices_inner(
            num_slices,
            out_features,
            in_features,
            ggml_type,
            slice,
            Some(&raw),
            backend,
        )
    }

    fn from_packed_slices_inner(
        num_slices: usize,
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: &[u8],
        shared_raw: Option<&SharedBytes>,
        backend: &Backend,
    ) -> Result<Vec<Self>> {
        let slice_bytes = out_features * ggml_type.row_bytes(in_features);
        let shared_cuda = match backend {
            Backend::Cuda(cu) => Some(Arc::new(cu.create_buffer_bytes(raw)?)),
            _ => None,
        };
        let shared_metal = match backend {
            Backend::Metal(mt) => {
                let (buf, base_off) = if let Some(shared) = shared_raw {
                    mt.create_buffer_from_shared(shared)?
                } else {
                    (mt.create_buffer_bytes(raw)?, 0)
                };
                Some((Arc::new(buf), base_off))
            }
            _ => None,
        };
        let shared_vulkan = match backend {
            Backend::Vulkan(vk) => Some(Arc::new(vk.create_device_buffer_bytes(raw)?)),
            _ => None,
        };

        let mut out = Vec::with_capacity(num_slices);
        for s in 0..num_slices {
            let offset = s * slice_bytes;
            let slice_raw = &raw[offset..offset + slice_bytes];
            if let Some(cu_buf) = &shared_cuda {
                let storage = if ggml_type == GgmlType::F32 {
                    let data: Vec<f32> = slice_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    WeightStorage::F32(Arc::from(data))
                } else {
                    WeightStorage::Quantized {
                        ggml_type,
                        data: SharedBytes::empty(),
                    }
                };
                out.push(Self {
                    out_features,
                    in_features,
                    storage,
                    gpu_buf: Some(GpuWeightBuf::Cuda {
                        buf: Arc::clone(cu_buf),
                        byte_offset: offset,
                    }),
                });
            } else if let Some((mt_buf, base_off)) = &shared_metal {
                let storage = if ggml_type == GgmlType::F32 {
                    let data: Vec<f32> = slice_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    WeightStorage::F32(Arc::from(data))
                } else {
                    WeightStorage::Quantized {
                        ggml_type,
                        data: SharedBytes::empty(),
                    }
                };
                out.push(Self {
                    out_features,
                    in_features,
                    storage,
                    gpu_buf: Some(GpuWeightBuf::Metal {
                        buf: Arc::clone(mt_buf),
                        byte_offset: base_off + offset,
                    }),
                });
            } else if let Some(vk_buf) = &shared_vulkan {
                let storage = if ggml_type == GgmlType::F32 {
                    let data: Vec<f32> = slice_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    WeightStorage::F32(Arc::from(data))
                } else {
                    WeightStorage::Quantized {
                        ggml_type,
                        data: SharedBytes::empty(),
                    }
                };
                out.push(Self {
                    out_features,
                    in_features,
                    storage,
                    gpu_buf: Some(GpuWeightBuf::Vulkan {
                        buf: Arc::clone(vk_buf),
                        byte_offset: offset,
                    }),
                });
            } else if let Some(shared) = shared_raw {
                out.push(Self::from_shared_quantized(
                    out_features,
                    in_features,
                    ggml_type,
                    shared.slice(offset..offset + slice_bytes),
                    backend,
                )?);
            } else {
                out.push(Self::from_quantized(
                    out_features,
                    in_features,
                    ggml_type,
                    slice_raw.to_vec(),
                    backend,
                )?);
            }
        }
        Ok(out)
    }
}

impl Backend {
    pub fn new(pref: DevicePreference) -> Result<Self> {
        Self::new_with_threads(pref, None)
    }

    /// Initialize a compute backend, optionally overriding the CPU worker thread count.
    pub fn new_with_threads(pref: DevicePreference, threads: Option<usize>) -> Result<Self> {
        let num_threads = match threads {
            Some(0) => {
                return Err(crate::error::Error::InvalidArg(
                    "--threads must be >= 1".into(),
                ));
            }
            Some(n) => n,
            None => cpu::default_cpu_threads(),
        };
        match pref {
            DevicePreference::Cpu => Ok(Backend::Cpu { num_threads }),
            DevicePreference::Cuda => Ok(Backend::Cuda(Arc::new(CudaBackend::new()?))),
            DevicePreference::Metal => Ok(Backend::Metal(Arc::new(MetalBackend::new()?))),
            DevicePreference::Vulkan => Ok(Backend::Vulkan(Arc::new(VulkanBackend::new()?))),
            DevicePreference::Gpu => {
                if let Ok(cu) = CudaBackend::new() {
                    Ok(Backend::Cuda(Arc::new(cu)))
                } else if let Ok(mt) = MetalBackend::new() {
                    Ok(Backend::Metal(Arc::new(mt)))
                } else {
                    Ok(Backend::Vulkan(Arc::new(VulkanBackend::new()?)))
                }
            }
            DevicePreference::Auto => {
                if let Ok(cu) = CudaBackend::new() {
                    Ok(Backend::Cuda(Arc::new(cu)))
                } else if let Ok(mt) = MetalBackend::new() {
                    Ok(Backend::Metal(Arc::new(mt)))
                } else if let Ok(vk) = VulkanBackend::new() {
                    Ok(Backend::Vulkan(Arc::new(vk)))
                } else {
                    Ok(Backend::Cpu { num_threads })
                }
            }
        }
    }

    /// Release oversized temporary GPU scratch buffers (e.g. after vision/audio encoding).
    pub fn trim_scratch(&self, max_keep_bytes: usize) {
        match self {
            Backend::Cuda(cu) => cu.trim_scratch(max_keep_bytes),
            Backend::Metal(mt) => mt.trim_scratch(max_keep_bytes),
            Backend::Vulkan(vk) => vk.trim_scratch(max_keep_bytes),
            Backend::Cpu { .. } => {}
        }
    }

    pub fn name(&self) -> String {
        match self {
            Backend::Cpu { num_threads } => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    "AVX2+FMA"
                } else {
                    "scalar"
                };
                #[cfg(target_arch = "aarch64")]
                let simd = "NEON";
                #[cfg(not(any(
                    target_arch = "x86",
                    target_arch = "x86_64",
                    target_arch = "aarch64"
                )))]
                let simd = "scalar";
                format!("CPU ({num_threads} threads, {simd})")
            }
            Backend::Cuda(cu) => format!("CUDA GPU ({})", cu.device_name()),
            Backend::Metal(mt) => format!("Metal GPU ({})", mt.device_name()),
            Backend::Vulkan(vk) => format!("Vulkan GPU ({})", vk.device_name()),
        }
    }

    pub fn is_gpu(&self) -> bool {
        !matches!(self, Backend::Cpu { .. })
    }

    /// Computes `out[m, n] = x[m, k] @ w[n, k]^T (+ bias)`.
    pub fn linear(&self, x: &[f32], w: &WeightMatrix, bias: Option<&[f32]>, m: usize) -> Vec<f32> {
        let n = w.out_features;
        let k = w.in_features;
        debug_assert_eq!(x.len(), m * k);

        let fallback_cpu = |threads: usize| match &w.storage {
            WeightStorage::F32(data) => cpu::matmul_nt(x, data, m, n, k, threads),
            WeightStorage::Quantized { ggml_type, data } => {
                assert!(
                    !data.is_empty(),
                    "quantized linear ({ggml_type:?} {m}x{n}x{k}) cannot fall back to CPU (host copy was released)"
                );
                cpu::matmul_nt_quantized(x, data, *ggml_type, m, n, k, threads)
            }
        };

        let mut out = match self {
            Backend::Cpu { num_threads } => fallback_cpu(*num_threads),
            Backend::Cuda(cu) => match (&w.gpu_buf, &w.storage) {
                (Some(GpuWeightBuf::Cuda { buf, byte_offset }), WeightStorage::F32(_)) => cu
                    .matmul_nt_resident(x, buf, *byte_offset, m, n, k)
                    .unwrap_or_else(|e| {
                        eprintln!("[CUDA fallback f32 {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                (
                    Some(GpuWeightBuf::Cuda { buf, byte_offset }),
                    WeightStorage::Quantized { ggml_type, data },
                ) => cu
                    .matmul_nt_quantized_resident(
                        x,
                        buf,
                        *byte_offset,
                        *ggml_type as u32,
                        ggml_type.row_bytes(k),
                        m,
                        n,
                        k,
                    )
                    .unwrap_or_else(|e| {
                        if data.is_empty() {
                            panic!(
                                "CUDA quantized linear ({ggml_type:?} {m}x{n}x{k}) failed: {e} (host copy was released, cannot fall back to CPU)"
                            );
                        }
                        eprintln!("[CUDA fallback {ggml_type:?} {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                _ => fallback_cpu(4),
            },
            Backend::Metal(mt) => match (&w.gpu_buf, &w.storage) {
                (Some(GpuWeightBuf::Metal { buf, byte_offset }), WeightStorage::F32(_)) => mt
                    .matmul_nt_resident(x, buf, *byte_offset, m, n, k)
                    .unwrap_or_else(|e| {
                        eprintln!("[Metal fallback f32 {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                (
                    Some(GpuWeightBuf::Metal { buf, byte_offset }),
                    WeightStorage::Quantized { ggml_type, data },
                ) => mt
                    .matmul_nt_quantized_resident(
                        x,
                        buf,
                        *byte_offset,
                        m,
                        n,
                        k,
                        *ggml_type as u32,
                        ggml_type.row_bytes(k),
                    )
                    .unwrap_or_else(|e| {
                        if data.is_empty() {
                            panic!(
                                "Metal quantized linear ({ggml_type:?} {m}x{n}x{k}) failed: {e} (host copy was released, cannot fall back to CPU)"
                            );
                        }
                        eprintln!("[Metal fallback {ggml_type:?} {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                _ => fallback_cpu(4),
            },
            Backend::Vulkan(vk) => match (&w.gpu_buf, &w.storage) {
                (Some(GpuWeightBuf::Vulkan { buf, byte_offset }), WeightStorage::F32(_)) => vk
                    .matmul_nt_resident(x, buf, *byte_offset, m, n, k)
                    .unwrap_or_else(|_| fallback_cpu(4)),
                (
                    Some(GpuWeightBuf::Vulkan { buf, byte_offset }),
                    WeightStorage::Quantized { ggml_type, data },
                ) => vk
                    .matmul_nt_quantized_resident(
                        x,
                        buf,
                        *byte_offset,
                        *ggml_type as u32,
                        ggml_type.row_bytes(k),
                        m,
                        n,
                        k,
                    )
                    .unwrap_or_else(|e| {
                        if data.is_empty() {
                            panic!(
                                "Vulkan quantized linear ({ggml_type:?} {m}x{n}x{k}) failed: {e} (host copy was released, cannot fall back to CPU)"
                            );
                        }
                        eprintln!("[Vulkan fallback {ggml_type:?} {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                _ => fallback_cpu(4),
            },
        };

        if let Some(b) = bias {
            debug_assert_eq!(b.len(), n);
            for row in out.chunks_exact_mut(n) {
                for (o, &bv) in row.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
        }
        out
    }

    /// Computes RMSNorm over `rows` rows of width `dim`.
    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        match self {
            Backend::Cpu { .. } => cpu::rmsnorm(x, weight, rows, dim, eps),
            Backend::Cuda(cu) => {
                if rows * dim >= 65_536 {
                    cu.rmsnorm(x, weight, rows, dim, eps).unwrap_or_else(|e| {
                        eprintln!("[CUDA fallback rmsnorm {rows}x{dim}]: {e}");
                        cpu::rmsnorm(x, weight, rows, dim, eps)
                    })
                } else {
                    cpu::rmsnorm(x, weight, rows, dim, eps)
                }
            }
            Backend::Metal(mt) => {
                if rows * dim >= 4096 {
                    mt.rmsnorm(x, weight, rows, dim, eps).unwrap_or_else(|e| {
                        eprintln!("[Metal fallback rmsnorm {rows}x{dim}]: {e}");
                        cpu::rmsnorm(x, weight, rows, dim, eps)
                    })
                } else {
                    cpu::rmsnorm(x, weight, rows, dim, eps)
                }
            }
            Backend::Vulkan(vk) => {
                if rows * dim >= 4096 {
                    vk.rmsnorm(x, weight, rows, dim, eps)
                        .unwrap_or_else(|_| cpu::rmsnorm(x, weight, rows, dim, eps))
                } else {
                    cpu::rmsnorm(x, weight, rows, dim, eps)
                }
            }
        }
    }

    /// Computes fused `act(gate) * up` (`is_silu = false` -> `gelu_pytorch_tanh`, `true` -> `silu`).
    pub fn geglu(&self, gate: &[f32], up: &[f32], is_silu: bool) -> Vec<f32> {
        debug_assert_eq!(gate.len(), up.len());
        match self {
            Backend::Cpu { .. } => cpu::geglu(gate, up, is_silu),
            Backend::Cuda(cu) => {
                if gate.len() >= 65_536 {
                    cu.geglu(gate, up, is_silu).unwrap_or_else(|e| {
                        eprintln!("[CUDA fallback geglu len={}]: {e}", gate.len());
                        cpu::geglu(gate, up, is_silu)
                    })
                } else {
                    cpu::geglu(gate, up, is_silu)
                }
            }
            Backend::Metal(mt) => {
                if gate.len() >= 4096 {
                    mt.geglu(gate, up, is_silu).unwrap_or_else(|e| {
                        eprintln!("[Metal fallback geglu len={}]: {e}", gate.len());
                        cpu::geglu(gate, up, is_silu)
                    })
                } else {
                    cpu::geglu(gate, up, is_silu)
                }
            }
            Backend::Vulkan(vk) => {
                if gate.len() >= 4096 {
                    vk.geglu(gate, up, is_silu)
                        .unwrap_or_else(|_| cpu::geglu(gate, up, is_silu))
                } else {
                    cpu::geglu(gate, up, is_silu)
                }
            }
        }
    }

    /// Fused dense GeGLU MLP: `down(act(gate(x)) * up(x))`.
    /// On CUDA, runs all 4 ops completely in VRAM with a single HtoD and DtoH transfer.
    pub fn mlp_geglu(
        &self,
        x: &[f32],
        gate_w: &WeightMatrix,
        up_w: &WeightMatrix,
        down_w: &WeightMatrix,
        m: usize,
        is_silu: bool,
    ) -> Vec<f32> {
        if let Backend::Cuda(cu) = self {
            if let (Some(gd), Some(ud), Some(dd)) =
                (gate_w.cuda_desc(), up_w.cuda_desc(), down_w.cuda_desc())
            {
                match cu.mlp_geglu_resident(x, gd, ud, dd, m, is_silu) {
                    Ok(out) => return out,
                    Err(e) => eprintln!("[CUDA fallback mlp_geglu m={m}]: {e}"),
                }
            }
        }
        if let Backend::Metal(mt) = self {
            if let (
                Some(GpuWeightBuf::Metal {
                    buf: gb,
                    byte_offset: go,
                }),
                Some(GpuWeightBuf::Metal {
                    buf: ub,
                    byte_offset: uo,
                }),
                Some(GpuWeightBuf::Metal {
                    buf: db,
                    byte_offset: doff,
                }),
            ) = (&gate_w.gpu_buf, &up_w.gpu_buf, &down_w.gpu_buf)
            {
                let (gqt, grb) = match &gate_w.storage {
                    WeightStorage::F32(_) => (0u32, gate_w.in_features * 4),
                    WeightStorage::Quantized { ggml_type, .. } => {
                        (*ggml_type as u32, ggml_type.row_bytes(gate_w.in_features))
                    }
                };
                let uqt = match &up_w.storage {
                    WeightStorage::F32(_) => 0u32,
                    WeightStorage::Quantized { ggml_type, .. } => *ggml_type as u32,
                };
                let (dqt, drb) = match &down_w.storage {
                    WeightStorage::F32(_) => (0u32, down_w.in_features * 4),
                    WeightStorage::Quantized { ggml_type, .. } => {
                        (*ggml_type as u32, ggml_type.row_bytes(down_w.in_features))
                    }
                };
                if gqt == uqt {
                    match mt.mlp_geglu_resident(
                        x,
                        gb,
                        *go,
                        gqt,
                        grb,
                        ub,
                        *uo,
                        db,
                        *doff,
                        dqt,
                        drb,
                        m,
                        gate_w.out_features,
                        gate_w.in_features,
                        is_silu,
                    ) {
                        Ok(out) => return out,
                        Err(e) => eprintln!("[Metal fallback mlp_geglu m={m}]: {e}"),
                    }
                }
            }
        }
        if let Backend::Cpu { num_threads } = self {
            if m == 1 {
                if let (
                    WeightStorage::Quantized {
                        ggml_type: gqt,
                        data: gd,
                    },
                    WeightStorage::Quantized {
                        ggml_type: uqt,
                        data: ud,
                    },
                ) = (&gate_w.storage, &up_w.storage)
                {
                    if gqt == uqt {
                        let gated = cpu::mlp_gate_up_geglu_quantized(
                            x,
                            gd,
                            ud,
                            *gqt,
                            gate_w.out_features,
                            gate_w.in_features,
                            is_silu,
                            *num_threads,
                        );
                        return self.linear(&gated, down_w, None, 1);
                    }
                }
            }
        }
        let gate = self.linear(x, gate_w, None, m);
        let up = self.linear(x, up_w, None, m);
        let gated = self.geglu(&gate, &up, is_silu);
        self.linear(&gated, down_w, None, m)
    }

    /// Fused `argmax(x * w^T)` for single-token greedy decode (`m == 1`).
    /// On quantized CPU weights, avoids allocating and scanning the full `[vocab]` logits buffer.
    pub fn argmax_linear(&self, x: &[f32], w: &WeightMatrix) -> u32 {
        if let Backend::Cpu { num_threads } = self {
            if let WeightStorage::Quantized { ggml_type, data } = &w.storage {
                return cpu::argmax_matvec_quantized(
                    x,
                    data,
                    *ggml_type,
                    w.out_features,
                    w.in_features,
                    *num_threads,
                );
            }
        }
        let logits = self.linear(x, w, None, 1);
        let mut best_idx = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i as u32;
            }
        }
        best_idx
    }

    /// Fused MoE top-K expert block for a single token (`x_tok: [hidden]`).
    /// On CUDA with contiguous quantized expert buffers, runs ALL `top_k` experts in just
    /// 2 GPU launches (`moe_gate_up_geglu_quant` + `moe_down_reduce_quant`) with 1 round-trip!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_top_k(
        &self,
        x_tok: &[f32],
        gate_up_exps: &[WeightMatrix],
        down_exps: &[WeightMatrix],
        expert_ids: &[u32],
        expert_weights: &[f32],
        moe_inter: usize,
        is_silu: bool,
    ) -> Vec<f32> {
        let hidden = x_tok.len();
        if let Backend::Cuda(cu) = self {
            if let (
                Some((gu_buf, gu_qt, gu_rb, gu_stride)),
                Some((dn_buf, dn_qt, dn_rb, dn_stride)),
            ) = (
                WeightMatrix::cuda_packed_moe_slices(gate_up_exps),
                WeightMatrix::cuda_packed_moe_slices(down_exps),
            ) {
                match cu.moe_top_k_quantized_resident(
                    x_tok,
                    gu_buf,
                    gu_qt,
                    gu_rb,
                    gu_stride,
                    dn_buf,
                    dn_qt,
                    dn_rb,
                    dn_stride,
                    expert_ids,
                    expert_weights,
                    hidden,
                    moe_inter,
                    is_silu,
                ) {
                    Ok(out) => return out,
                    Err(e) => eprintln!("[CUDA fallback moe_top_k]: {e}"),
                }
            }
        }

        if let Backend::Metal(mt) = self {
            if let (
                Some((gu_buf, gu_off, gu_qt, gu_rb, gu_stride)),
                Some((dn_buf, dn_off, dn_qt, dn_rb, dn_stride)),
            ) = (
                WeightMatrix::metal_packed_moe_slices(gate_up_exps),
                WeightMatrix::metal_packed_moe_slices(down_exps),
            ) {
                match mt.moe_top_k_quantized_resident(
                    x_tok,
                    gu_buf,
                    gu_off,
                    gu_qt,
                    gu_rb,
                    gu_stride,
                    dn_buf,
                    dn_off,
                    dn_qt,
                    dn_rb,
                    dn_stride,
                    expert_ids,
                    expert_weights,
                    hidden,
                    moe_inter,
                    is_silu,
                ) {
                    Ok(out) => return out,
                    Err(e) => eprintln!("[Metal fallback moe_top_k]: {e}"),
                }
            }
        }

        let mut dst = vec![0.0f32; hidden];
        for (&exp_id, &w) in expert_ids.iter().zip(expert_weights.iter()) {
            let e = exp_id as usize;
            let gu = self.linear(x_tok, &gate_up_exps[e], None, 1);
            let gate = &gu[..moe_inter];
            let up = &gu[moe_inter..];
            let act = self.geglu(gate, up, is_silu);
            let exp_out = self.linear(&act, &down_exps[e], None, 1);
            cpu::axpy_f32(&mut dst, &exp_out, w);
        }
        dst
    }

    /// Bidirectional vision self-attention (`scaling = 1.0`) with padding mask.
    /// Runs as a FlashAttention-style warp kernel on CUDA and multi-threaded on CPU.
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
    ) -> Vec<f32> {
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        match self {
            Backend::Cpu { num_threads } => cpu::vision_attention(
                q,
                k,
                v,
                padding_positions,
                num_patches,
                num_heads,
                num_kv_heads,
                head_dim,
                *num_threads,
            ),
            Backend::Cuda(cu) => cu
                .vision_attention(
                    q,
                    k,
                    v,
                    padding_positions,
                    num_patches,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                )
                .unwrap_or_else(|e| {
                    eprintln!("[CUDA fallback vision_attn]: {e}");
                    cpu::vision_attention(
                        q,
                        k,
                        v,
                        padding_positions,
                        num_patches,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        cpu_threads,
                    )
                }),
            Backend::Metal(mt) => mt
                .vision_attention(
                    q,
                    k,
                    v,
                    padding_positions,
                    num_patches,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                )
                .unwrap_or_else(|e| {
                    eprintln!("[Metal fallback vision_attn]: {e}");
                    cpu::vision_attention(
                        q,
                        k,
                        v,
                        padding_positions,
                        num_patches,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        cpu_threads,
                    )
                }),
            Backend::Vulkan(_) => cpu::vision_attention(
                q,
                k,
                v,
                padding_positions,
                num_patches,
                num_heads,
                num_kv_heads,
                head_dim,
                cpu_threads,
            ),
        }
    }
}
