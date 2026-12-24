pub mod cpu;
pub mod vulkan;

use std::sync::Arc;

use crate::backend::vulkan::{GpuBuffer, VulkanBackend};
use crate::error::Result;
use crate::formats::gguf::{dequantize_matrix, GgmlType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Cpu,
    Gpu,
    Auto,
}

/// Compute backend: either multi-threaded AVX2/FMA CPU or Vulkan GPU compute.
#[derive(Clone)]
pub enum Backend {
    Cpu { num_threads: usize },
    Vulkan(Arc<VulkanBackend>),
}

/// Backing storage for a 2D weight matrix `[out_features, in_features]`.
pub enum WeightStorage {
    F32(Vec<f32>),
    Quantized { ggml_type: GgmlType, data: Vec<u8> },
}

/// A 2D weight matrix `[out_features, in_features]` stored compactly on CPU (F32 or quantized)
/// and optionally resident on GPU.
pub struct WeightMatrix {
    pub out_features: usize,
    pub in_features: usize,
    pub storage: WeightStorage,
    gpu_buf: Option<Arc<GpuBuffer>>,
}

impl WeightMatrix {
    pub fn new(
        out_features: usize,
        in_features: usize,
        data: Vec<f32>,
        backend: &Backend,
    ) -> Result<Self> {
        debug_assert_eq!(data.len(), out_features * in_features);
        let gpu_buf = match backend {
            Backend::Vulkan(vk) => Some(Arc::new(vk.create_buffer_with_data(&data)?)),
            Backend::Cpu { .. } => None,
        };
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::F32(data),
            gpu_buf,
        })
    }

    pub fn from_quantized(
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: Vec<u8>,
        backend: &Backend,
    ) -> Result<Self> {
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
            Backend::Vulkan(vk) => {
                let mut deq = vec![0.0f32; out_features * in_features];
                dequantize_matrix(&raw, ggml_type, out_features, in_features, &mut deq);
                Some(Arc::new(vk.create_buffer_with_data(&deq)?))
            }
            Backend::Cpu { .. } => None,
        };
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::Quantized {
                ggml_type,
                data: raw,
            },
            gpu_buf,
        })
    }
}

impl Backend {
    pub fn new(pref: DevicePreference) -> Result<Self> {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        match pref {
            DevicePreference::Cpu => Ok(Backend::Cpu { num_threads }),
            DevicePreference::Gpu => {
                let vk = VulkanBackend::new()?;
                Ok(Backend::Vulkan(Arc::new(vk)))
            }
            DevicePreference::Auto => match VulkanBackend::new() {
                Ok(vk) => Ok(Backend::Vulkan(Arc::new(vk))),
                Err(_) => Ok(Backend::Cpu { num_threads }),
            },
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
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                let simd = "scalar";
                format!("CPU ({num_threads} threads, {simd})")
            }
            Backend::Vulkan(vk) => format!("Vulkan GPU ({})", vk.device_name()),
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Backend::Vulkan(_))
    }

    /// Computes `out[m, n] = x[m, k] @ w[n, k]^T (+ bias)`.
    pub fn linear(&self, x: &[f32], w: &WeightMatrix, bias: Option<&[f32]>, m: usize) -> Vec<f32> {
        let n = w.out_features;
        let k = w.in_features;
        debug_assert_eq!(x.len(), m * k);

        let mut out = match self {
            Backend::Cpu { num_threads } => match &w.storage {
                WeightStorage::F32(data) => cpu::matmul_nt(x, data, m, n, k, *num_threads),
                WeightStorage::Quantized { ggml_type, data } => {
                    cpu::matmul_nt_quantized(x, data, *ggml_type, m, n, k, *num_threads)
                }
            },
            Backend::Vulkan(vk) => {
                if let Some(gpu_w) = &w.gpu_buf {
                    vk.matmul_nt_resident(x, gpu_w, m, n, k)
                        .unwrap_or_else(|_| match &w.storage {
                            WeightStorage::F32(data) => cpu::matmul_nt(x, data, m, n, k, 4),
                            WeightStorage::Quantized { ggml_type, data } => {
                                cpu::matmul_nt_quantized(x, data, *ggml_type, m, n, k, 4)
                            }
                        })
                } else {
                    match &w.storage {
                        WeightStorage::F32(data) => cpu::matmul_nt(x, data, m, n, k, 4),
                        WeightStorage::Quantized { ggml_type, data } => {
                            cpu::matmul_nt_quantized(x, data, *ggml_type, m, n, k, 4)
                        }
                    }
                }
            }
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

    /// Computes `out[m, n] = x[m, k] @ w_slice[n, k]^T` for an arbitrary weight slice (e.g. MoE experts).
    pub fn linear_raw(&self, x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        match self {
            Backend::Cpu { num_threads } => cpu::matmul_nt(x, w, m, n, k, *num_threads),
            Backend::Vulkan(vk) => vk
                .matmul_nt_host(x, w, m, n, k)
                .unwrap_or_else(|_| cpu::matmul_nt(x, w, m, n, k, 4)),
        }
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
}
