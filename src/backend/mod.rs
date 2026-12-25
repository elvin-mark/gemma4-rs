pub mod cpu;
pub mod cuda;
pub mod vulkan;

use std::sync::Arc;

use crate::backend::cuda::{CudaBackend, CudaBuffer, CudaWeightDesc};
use crate::backend::vulkan::{GpuBuffer, VulkanBackend};
use crate::error::Result;
use crate::formats::gguf::GgmlType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Cpu,
    Gpu,
    Cuda,
    Vulkan,
    Auto,
}

/// Compute backend: multi-threaded AVX2/FMA CPU, NVIDIA CUDA (NVRTC), or Vulkan GPU compute.
#[derive(Clone)]
pub enum Backend {
    Cpu { num_threads: usize },
    Cuda(Arc<CudaBackend>),
    Vulkan(Arc<VulkanBackend>),
}

/// Backing storage for a 2D weight matrix `[out_features, in_features]`.
pub enum WeightStorage {
    F32(Vec<f32>),
    Quantized { ggml_type: GgmlType, data: Vec<u8> },
}

enum GpuWeightBuf {
    Cuda {
        buf: Arc<CudaBuffer>,
        byte_offset: usize,
    },
    Vulkan(Arc<GpuBuffer>),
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
    fn cuda_desc(&self) -> Option<CudaWeightDesc<'_>> {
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

    pub fn new(
        out_features: usize,
        in_features: usize,
        data: Vec<f32>,
        backend: &Backend,
    ) -> Result<Self> {
        debug_assert_eq!(data.len(), out_features * in_features);
        let gpu_buf = match backend {
            Backend::Cuda(cu) => Some(GpuWeightBuf::Cuda {
                buf: Arc::new(cu.create_buffer_f32(&data)?),
                byte_offset: 0,
            }),
            Backend::Vulkan(vk) => Some(GpuWeightBuf::Vulkan(Arc::new(
                vk.create_buffer_with_data(&data)?,
            ))),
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
            Backend::Vulkan(vk) => Some(GpuWeightBuf::Vulkan(Arc::new(
                vk.create_device_buffer_bytes(&raw)?,
            ))),
            Backend::Cpu { .. } => None,
        };
        let host_data = if matches!(backend, Backend::Cuda(_)) {
            Vec::new() // resident on CUDA VRAM; avoid duplicating in host RAM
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
    /// into a **single** contiguous CUDA VRAM allocation (eliminating 2 MB per-allocation page
    /// alignment waste across 128 experts × 30 layers) and return one `WeightMatrix` per slice.
    pub fn from_quantized_packed_slices(
        num_slices: usize,
        out_features: usize,
        in_features: usize,
        ggml_type: GgmlType,
        raw: &[u8],
        backend: &Backend,
    ) -> Result<Vec<Self>> {
        let slice_bytes = out_features * ggml_type.row_bytes(in_features);
        let shared_cuda = match backend {
            Backend::Cuda(cu) => Some(Arc::new(cu.create_buffer_bytes(raw)?)),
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
                    WeightStorage::F32(data)
                } else {
                    WeightStorage::Quantized {
                        ggml_type,
                        data: Vec::new(), // resident on CUDA VRAM; avoid duplicating in host RAM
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
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        match pref {
            DevicePreference::Cpu => Ok(Backend::Cpu { num_threads }),
            DevicePreference::Cuda => Ok(Backend::Cuda(Arc::new(CudaBackend::new()?))),
            DevicePreference::Vulkan => Ok(Backend::Vulkan(Arc::new(VulkanBackend::new()?))),
            DevicePreference::Gpu => match CudaBackend::new() {
                Ok(cu) => Ok(Backend::Cuda(Arc::new(cu))),
                Err(_) => Ok(Backend::Vulkan(Arc::new(VulkanBackend::new()?))),
            },
            DevicePreference::Auto => {
                if let Ok(cu) = CudaBackend::new() {
                    Ok(Backend::Cuda(Arc::new(cu)))
                } else if let Ok(vk) = VulkanBackend::new() {
                    Ok(Backend::Vulkan(Arc::new(vk)))
                } else {
                    Ok(Backend::Cpu { num_threads })
                }
            }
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
            Backend::Cuda(cu) => format!("CUDA GPU ({})", cu.device_name()),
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
                    WeightStorage::Quantized { ggml_type, .. },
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
                        eprintln!("[CUDA fallback {ggml_type:?} {m}x{n}x{k}]: {e}");
                        fallback_cpu(4)
                    }),
                _ => fallback_cpu(4),
            },
            Backend::Vulkan(vk) => match (&w.gpu_buf, &w.storage) {
                (Some(GpuWeightBuf::Vulkan(buf)), WeightStorage::F32(_)) => vk
                    .matmul_nt_resident(x, buf, m, n, k)
                    .unwrap_or_else(|_| fallback_cpu(4)),
                (Some(GpuWeightBuf::Vulkan(buf)), WeightStorage::Quantized { ggml_type, .. }) => vk
                    .matmul_nt_quantized_resident(
                        x,
                        buf,
                        *ggml_type as u32,
                        ggml_type.row_bytes(k),
                        m,
                        n,
                        k,
                    )
                    .unwrap_or_else(|_| fallback_cpu(4)),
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
        let gate = self.linear(x, gate_w, None, m);
        let up = self.linear(x, up_w, None, m);
        let gated = self.geglu(&gate, &up, is_silu);
        self.linear(&gated, down_w, None, m)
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
            if gate_up_exps.len() >= 2 && down_exps.len() >= 2 {
                if let (
                    Some(GpuWeightBuf::Cuda {
                        buf: gu_buf0,
                        byte_offset: gu_off0,
                    }),
                    Some(GpuWeightBuf::Cuda {
                        buf: gu_buf1,
                        byte_offset: gu_off1,
                    }),
                    Some(GpuWeightBuf::Cuda {
                        buf: dn_buf0,
                        byte_offset: dn_off0,
                    }),
                    Some(GpuWeightBuf::Cuda {
                        buf: dn_buf1,
                        byte_offset: dn_off1,
                    }),
                    WeightStorage::Quantized {
                        ggml_type: gu_qt, ..
                    },
                    WeightStorage::Quantized {
                        ggml_type: dn_qt, ..
                    },
                ) = (
                    &gate_up_exps[0].gpu_buf,
                    &gate_up_exps[1].gpu_buf,
                    &down_exps[0].gpu_buf,
                    &down_exps[1].gpu_buf,
                    &gate_up_exps[0].storage,
                    &down_exps[0].storage,
                ) {
                    if Arc::ptr_eq(gu_buf0, gu_buf1)
                        && Arc::ptr_eq(dn_buf0, dn_buf1)
                        && *gu_off0 == 0
                        && *dn_off0 == 0
                        && *gu_off1 > 0
                        && *dn_off1 > 0
                    {
                        match cu.moe_top_k_quantized_resident(
                            x_tok,
                            gu_buf0,
                            *gu_qt as u32,
                            gu_qt.row_bytes(hidden),
                            *gu_off1,
                            dn_buf0,
                            *dn_qt as u32,
                            dn_qt.row_bytes(moe_inter),
                            *dn_off1,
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
