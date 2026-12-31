//! KV cache (linear & sliding-window ring buffer), binary disk snapshots, and host-RAM prefix LRU.

use std::io::{Read, Write};
use std::path::Path;

use crate::backend::cpu::{quantize_row_q8_0_bytes, CpuKvRef};
use crate::backend::cuda::{CudaBuffer, CudaGraphExec};
use crate::backend::metal::MetalBuffer;
use crate::backend::vulkan::GpuBuffer;
use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::formats::safetensors::f32_to_f16;
use crate::model::config::Gemma4TextConfig;

/// Storage precision for K/V cache tensors.
///
/// - `F16` *(default)*: 2 bytes/element on CPU and GPU (halves CPU RAM & bandwidth vs F32).
/// - `Q8_0`: 34 bytes per 32 elements (~1.0625 bytes/element; 3.76× smaller than F32, 1.88× smaller than F16).
/// - `F32`: 4 bytes/element on CPU (highest precision; GPU backends use F16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    F32,
    #[default]
    F16,
    Q8_0,
}

impl KvCacheType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" | "int8" => Ok(Self::Q8_0),
            other => Err(Error::InvalidArg(format!(
                "invalid --kv-type '{other}' (expected f32, f16, or q8_0)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 2,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q8_0),
            other => Err(Error::InvalidArg(format!(
                "unsupported KV cache storage type tag {other}"
            ))),
        }
    }

    /// Resolve effective per-layer storage type: `Q8_0` requires `head_dim % 32 == 0`
    /// (always true for Gemma 4 256/512 heads; falls back to `F16` on tiny synthetic heads).
    #[inline]
    pub fn effective_for_head_dim(self, head_dim: usize) -> Self {
        if self == Self::Q8_0 && !head_dim.is_multiple_of(32) {
            Self::F16
        } else {
            self
        }
    }

    /// Bytes required per token for `kv_dim = num_kv_heads * head_dim`.
    #[inline]
    pub fn token_bytes(self, kv_dim: usize) -> usize {
        match self {
            Self::F32 => kv_dim * 4,
            Self::F16 => kv_dim * 2,
            Self::Q8_0 => (kv_dim / 32) * 34,
        }
    }
}

/// Per-layer KV cache storing `[slots, num_kv_heads * head_dim]` tensors
/// in host RAM (F32, F16, or Q8_0) or GPU VRAM (F16 or Q8_0 on CUDA/Metal/Vulkan).
///
/// Sliding-window layers use a fixed-size circular ring buffer (`ring_cap > 0`,
/// sized to `sliding_window + prefill_margin`) so KV memory stays O(1) at 32K–256K context.
#[derive(Debug)]
pub struct LayerKvCache {
    pub kv_type: KvCacheType,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub k_f16: Vec<u16>,
    pub v_f16: Vec<u16>,
    pub k_q8: Vec<u8>,
    pub v_q8: Vec<u8>,
    pub(crate) gpu_k: Option<CudaBuffer>,
    pub(crate) gpu_v: Option<CudaBuffer>,
    pub(crate) metal_k: Option<MetalBuffer>,
    pub(crate) metal_v: Option<MetalBuffer>,
    pub(crate) vk_kv: Option<GpuBuffer>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    /// `0` for linear (full-attention) cache; `> 0` for circular sliding-window ring buffer capacity.
    pub ring_cap: usize,
    /// Sliding window size (`0` for full-attention layers).
    pub sliding_window: usize,
}

impl LayerKvCache {
    #[cfg(test)]
    pub(crate) fn new(
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        ring_cap: usize,
    ) -> Self {
        Self::new_with_type(
            num_kv_heads,
            head_dim,
            sliding_window,
            ring_cap,
            KvCacheType::F32,
        )
    }

    pub(crate) fn new_with_type(
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        ring_cap: usize,
        kv_type: KvCacheType,
    ) -> Self {
        Self {
            kv_type: kv_type.effective_for_head_dim(head_dim),
            k: Vec::new(),
            v: Vec::new(),
            k_f16: Vec::new(),
            v_f16: Vec::new(),
            k_q8: Vec::new(),
            v_q8: Vec::new(),
            gpu_k: None,
            gpu_v: None,
            metal_k: None,
            metal_v: None,
            vk_kv: None,
            num_kv_heads,
            head_dim,
            seq_len: 0,
            ring_cap,
            sliding_window,
        }
    }

    #[inline]
    pub fn has_cpu_data(&self) -> bool {
        match self.kv_type {
            KvCacheType::F32 => !self.k.is_empty(),
            KvCacheType::F16 => !self.k_f16.is_empty(),
            KvCacheType::Q8_0 => !self.k_q8.is_empty(),
        }
    }

    #[inline]
    pub fn cpu_kv_ref(&self) -> CpuKvRef<'_> {
        match self.kv_type {
            KvCacheType::F32 => CpuKvRef::F32(&self.k, &self.v),
            KvCacheType::F16 => CpuKvRef::F16(&self.k_f16, &self.v_f16),
            KvCacheType::Q8_0 => CpuKvRef::Q8_0(&self.k_q8, &self.v_q8),
        }
    }

    pub(crate) fn append(&mut self, new_k: &[f32], new_v: &[f32], add_tokens: usize) {
        let kv_dim = self.num_kv_heads * self.head_dim;
        if self.ring_cap > 0
            && self.seq_len == 0
            && add_tokens > self.ring_cap.saturating_sub(self.sliding_window)
        {
            self.ring_cap = self.sliding_window + add_tokens;
        }
        match self.kv_type {
            KvCacheType::F32 => {
                if self.ring_cap == 0 {
                    self.k.extend_from_slice(new_k);
                    self.v.extend_from_slice(new_v);
                } else {
                    let total_elems = self.ring_cap * kv_dim;
                    if self.k.len() < total_elems {
                        self.k.resize(total_elems, 0.0);
                        self.v.resize(total_elems, 0.0);
                    }
                    for t in 0..add_tokens {
                        let slot = (self.seq_len + t) % self.ring_cap;
                        let src_off = t * kv_dim;
                        let dst_off = slot * kv_dim;
                        self.k[dst_off..dst_off + kv_dim]
                            .copy_from_slice(&new_k[src_off..src_off + kv_dim]);
                        self.v[dst_off..dst_off + kv_dim]
                            .copy_from_slice(&new_v[src_off..src_off + kv_dim]);
                    }
                }
            }
            KvCacheType::F16 => {
                if self.ring_cap == 0 {
                    self.k_f16.reserve(new_k.len());
                    self.v_f16.reserve(new_v.len());
                    for &x in new_k {
                        self.k_f16.push(f32_to_f16(x));
                    }
                    for &x in new_v {
                        self.v_f16.push(f32_to_f16(x));
                    }
                } else {
                    let total_elems = self.ring_cap * kv_dim;
                    if self.k_f16.len() < total_elems {
                        self.k_f16.resize(total_elems, 0);
                        self.v_f16.resize(total_elems, 0);
                    }
                    for t in 0..add_tokens {
                        let slot = (self.seq_len + t) % self.ring_cap;
                        let src_off = t * kv_dim;
                        let dst_off = slot * kv_dim;
                        for (d, &s) in self.k_f16[dst_off..dst_off + kv_dim]
                            .iter_mut()
                            .zip(&new_k[src_off..src_off + kv_dim])
                        {
                            *d = f32_to_f16(s);
                        }
                        for (d, &s) in self.v_f16[dst_off..dst_off + kv_dim]
                            .iter_mut()
                            .zip(&new_v[src_off..src_off + kv_dim])
                        {
                            *d = f32_to_f16(s);
                        }
                    }
                }
            }
            KvCacheType::Q8_0 => {
                let tok_bytes = (kv_dim / 32) * 34;
                if self.ring_cap == 0 {
                    let old_len = self.k_q8.len();
                    let add_bytes = add_tokens * tok_bytes;
                    self.k_q8.resize(old_len + add_bytes, 0);
                    self.v_q8.resize(old_len + add_bytes, 0);
                    quantize_row_q8_0_bytes(new_k, &mut self.k_q8[old_len..]);
                    quantize_row_q8_0_bytes(new_v, &mut self.v_q8[old_len..]);
                } else {
                    let total_bytes = self.ring_cap * tok_bytes;
                    if self.k_q8.len() < total_bytes {
                        self.k_q8.resize(total_bytes, 0);
                        self.v_q8.resize(total_bytes, 0);
                    }
                    for t in 0..add_tokens {
                        let slot = (self.seq_len + t) % self.ring_cap;
                        let src_off = t * kv_dim;
                        let dst_off = slot * tok_bytes;
                        quantize_row_q8_0_bytes(
                            &new_k[src_off..src_off + kv_dim],
                            &mut self.k_q8[dst_off..dst_off + tok_bytes],
                        );
                        quantize_row_q8_0_bytes(
                            &new_v[src_off..src_off + kv_dim],
                            &mut self.v_q8[dst_off..dst_off + tok_bytes],
                        );
                    }
                }
            }
        }
        self.seq_len += add_tokens;
    }

    fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.k_f16.clear();
        self.v_f16.clear();
        self.k_q8.clear();
        self.v_q8.clear();
        self.seq_len = 0;
    }

    /// True if rolling back from `self.seq_len` to `new_seq_len` keeps all needed window entries intact.
    fn can_truncate(&self, new_seq_len: usize) -> bool {
        if new_seq_len == 0
            || new_seq_len >= self.seq_len
            || self.ring_cap == 0
            || self.seq_len <= self.ring_cap
        {
            return true;
        }
        // Positions `[need_oldest .. new_seq_len)` are intact iff none were overwritten by `[new_seq_len .. self.seq_len)`.
        let need_oldest = new_seq_len.saturating_sub(self.sliding_window);
        need_oldest + self.ring_cap >= self.seq_len
    }

    fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            if self.ring_cap == 0 {
                let kv_dim = self.num_kv_heads * self.head_dim;
                let keep = new_seq_len * kv_dim;
                if !self.k.is_empty() {
                    self.k.truncate(keep);
                }
                if !self.v.is_empty() {
                    self.v.truncate(keep);
                }
                if !self.k_f16.is_empty() {
                    self.k_f16.truncate(keep);
                }
                if !self.v_f16.is_empty() {
                    self.v_f16.truncate(keep);
                }
                if !self.k_q8.is_empty() {
                    let keep_bytes = new_seq_len * (kv_dim / 32) * 34;
                    self.k_q8.truncate(keep_bytes);
                }
                if !self.v_q8.is_empty() {
                    let keep_bytes = new_seq_len * (kv_dim / 32) * 34;
                    self.v_q8.truncate(keep_bytes);
                }
            }
            self.seq_len = new_seq_len;
        }
    }
}

/// Full KV cache across all non-shared decoder layers.
#[derive(Debug)]
pub struct KvCache {
    pub kv_type: KvCacheType,
    pub layers: Vec<Option<LayerKvCache>>,
    pub seq_len: usize,
    /// Captured CUDA Graph + the `CudaScratch::generation` at capture time so any scratch
    /// reallocation invalidates the graph before replay.
    pub(crate) cuda_graph: Option<(CudaGraphExec, u64)>,
}

impl KvCache {
    pub fn new(config: &Gemma4TextConfig) -> Self {
        Self::new_with_type(config, KvCacheType::default())
    }

    pub fn new_with_type(config: &Gemma4TextConfig, kv_type: KvCacheType) -> Self {
        const RING_PREFILL_MARGIN: usize = 512;
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                if config.is_kv_shared_layer(i) {
                    None
                } else {
                    let is_sliding = !config.is_bidirectional_encoder
                        && config.layer_types[i] == "sliding_attention"
                        && config.sliding_window > 0;
                    let (sw, ring_cap) = if is_sliding {
                        (
                            config.sliding_window,
                            config.sliding_window + RING_PREFILL_MARGIN,
                        )
                    } else {
                        (0, 0)
                    };
                    Some(LayerKvCache::new_with_type(
                        config.layer_num_kv_heads(i),
                        config.layer_head_dim(i),
                        sw,
                        ring_cap,
                        kv_type,
                    ))
                }
            })
            .collect();
        Self {
            kv_type,
            layers,
            seq_len: 0,
            cuda_graph: None,
        }
    }

    pub fn clear(&mut self) {
        for c in self.layers.iter_mut().flatten() {
            c.clear();
        }
        self.seq_len = 0;
        self.cuda_graph = None;
    }

    /// Returns `true` if truncating to `new_seq_len` is lossless (all sliding-window ring entries intact).
    pub fn can_truncate(&self, new_seq_len: usize) -> bool {
        self.layers
            .iter()
            .flatten()
            .all(|c| c.can_truncate(new_seq_len))
    }

    /// Returns `true` if appending a single unchunked batch of `add_tokens` on top of `past_len`
    /// will not wrap a sliding-window ring buffer over entries still needed by that batch.
    pub fn can_append_batch(&self, past_len: usize, add_tokens: usize) -> bool {
        if past_len == 0 {
            return true;
        }
        self.layers
            .iter()
            .flatten()
            .all(|c| c.ring_cap == 0 || add_tokens <= c.ring_cap.saturating_sub(c.sliding_window))
    }

    /// Truncate to `new_seq_len` if lossless; returns `false` (leaving cache cleared) if a
    /// sliding-window ring buffer already overwrote entries needed at `new_seq_len`.
    pub fn try_truncate(&mut self, new_seq_len: usize) -> bool {
        if !self.can_truncate(new_seq_len) {
            self.clear();
            return false;
        }
        self.truncate(new_seq_len);
        true
    }

    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            for c in self.layers.iter_mut().flatten() {
                c.truncate(new_seq_len);
            }
            self.seq_len = new_seq_len;
            self.cuda_graph = None;
        }
    }
}

const KV_SNAPSHOT_MAGIC: &[u8; 4] = b"G4KV";
const KV_SNAPSHOT_VERSION: u32 = 1;

/// Serialized per-layer KV tensor bytes (either CUDA F16 or host F32).
#[derive(Debug, Clone)]
pub struct LayerKvSnapshot {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub ring_cap: usize,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
}

/// Host-RAM or on-disk snapshot of a `KvCache` + its exact `tokens` prefix.
#[derive(Debug, Clone)]
pub struct KvSnapshot {
    pub fingerprint: u64,
    pub kv_type: KvCacheType,
    pub seq_len: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<Option<LayerKvSnapshot>>,
}

/// Convert CUDA's in-VRAM per-head split Q8_0 KV layout (`[quants: head_dim][scales: n_blks*2]`)
/// into standard GGML 34-byte Q8_0 blocks (`[scale: 2][quants: 32]` per block).
fn cuda_kv_q8_0_to_ggml(src: &[u8], head_dim: usize) -> Vec<u8> {
    let n_blks = head_dim / 32;
    let head_bytes = n_blks * 34;
    if head_bytes == 0 || src.is_empty() {
        return Vec::new();
    }
    let mut dst = vec![0u8; src.len()];
    for (s_head, d_head) in src
        .chunks_exact(head_bytes)
        .zip(dst.chunks_exact_mut(head_bytes))
    {
        let (quants, scales) = s_head.split_at(head_dim);
        for b in 0..n_blks {
            let db = &mut d_head[b * 34..(b + 1) * 34];
            db[..2].copy_from_slice(&scales[b * 2..(b + 1) * 2]);
            db[2..34].copy_from_slice(&quants[b * 32..(b + 1) * 32]);
        }
    }
    dst
}

/// Convert standard GGML 34-byte Q8_0 blocks (`[scale: 2][quants: 32]` per block)
/// into CUDA's in-VRAM per-head split Q8_0 KV layout (`[quants: head_dim][scales: n_blks*2]`).
fn ggml_q8_0_to_cuda_kv(src: &[u8], head_dim: usize) -> Vec<u8> {
    let n_blks = head_dim / 32;
    let head_bytes = n_blks * 34;
    if head_bytes == 0 || src.is_empty() {
        return Vec::new();
    }
    let mut dst = vec![0u8; src.len()];
    for (s_head, d_head) in src
        .chunks_exact(head_bytes)
        .zip(dst.chunks_exact_mut(head_bytes))
    {
        let (quants, scales) = d_head.split_at_mut(head_dim);
        for b in 0..n_blks {
            let sb = &s_head[b * 34..(b + 1) * 34];
            scales[b * 2..(b + 1) * 2].copy_from_slice(&sb[..2]);
            quants[b * 32..(b + 1) * 32].copy_from_slice(&sb[2..34]);
        }
    }
    dst
}

impl KvSnapshot {
    /// Capture the current `KvCache` (downloading F16/Q8_0 tensors from VRAM on GPU, or copying host F32/F16/Q8_0).
    pub fn capture(
        cache: &KvCache,
        tokens: &[u32],
        fingerprint: u64,
        backend: &Backend,
    ) -> Result<Self> {
        let kv_type = match backend {
            Backend::Cuda(_) | Backend::Metal(_) | Backend::Vulkan(_) => match cache.kv_type {
                KvCacheType::Q8_0 => KvCacheType::Q8_0,
                _ => KvCacheType::F16,
            },
            Backend::Cpu { .. } => cache.kv_type,
        };
        let mut layers = Vec::with_capacity(cache.layers.len());
        match backend {
            Backend::Cuda(cu) => {
                let sess = cu.begin_session()?;
                for layer_opt in &cache.layers {
                    if let Some(kv) = layer_opt {
                        let kv_dim = kv.num_kv_heads * kv.head_dim;
                        let stored_slots = if kv.ring_cap > 0 {
                            kv.seq_len.min(kv.ring_cap)
                        } else {
                            kv.seq_len
                        };
                        let eff = kv_type.effective_for_head_dim(kv.head_dim);
                        let nbytes = stored_slots * eff.token_bytes(kv_dim);
                        let k_bytes = match &kv.gpu_k {
                            Some(buf) if nbytes > 0 => {
                                let raw = sess.dtoh_bytes(buf.ptr(), nbytes)?;
                                if eff == KvCacheType::Q8_0 {
                                    cuda_kv_q8_0_to_ggml(&raw, kv.head_dim)
                                } else {
                                    raw
                                }
                            }
                            _ => Vec::new(),
                        };
                        let v_bytes = match &kv.gpu_v {
                            Some(buf) if nbytes > 0 => {
                                let raw = sess.dtoh_bytes(buf.ptr(), nbytes)?;
                                if eff == KvCacheType::Q8_0 {
                                    cuda_kv_q8_0_to_ggml(&raw, kv.head_dim)
                                } else {
                                    raw
                                }
                            }
                            _ => Vec::new(),
                        };
                        layers.push(Some(LayerKvSnapshot {
                            num_kv_heads: kv.num_kv_heads,
                            head_dim: kv.head_dim,
                            sliding_window: kv.sliding_window,
                            ring_cap: kv.ring_cap,
                            k_bytes,
                            v_bytes,
                        }));
                    } else {
                        layers.push(None);
                    }
                }
            }
            Backend::Metal(mt) => {
                for layer_opt in &cache.layers {
                    if let Some(kv) = layer_opt {
                        let kv_dim = kv.num_kv_heads * kv.head_dim;
                        let stored_slots = if kv.ring_cap > 0 {
                            kv.seq_len.min(kv.ring_cap)
                        } else {
                            kv.seq_len
                        };
                        let eff = kv_type.effective_for_head_dim(kv.head_dim);
                        let nbytes = stored_slots * eff.token_bytes(kv_dim);
                        let k_bytes = match &kv.metal_k {
                            Some(buf) if nbytes > 0 => mt.read_kv_bytes(buf, nbytes),
                            _ => Vec::new(),
                        };
                        let v_bytes = match &kv.metal_v {
                            Some(buf) if nbytes > 0 => mt.read_kv_bytes(buf, nbytes),
                            _ => Vec::new(),
                        };
                        layers.push(Some(LayerKvSnapshot {
                            num_kv_heads: kv.num_kv_heads,
                            head_dim: kv.head_dim,
                            sliding_window: kv.sliding_window,
                            ring_cap: kv.ring_cap,
                            k_bytes,
                            v_bytes,
                        }));
                    } else {
                        layers.push(None);
                    }
                }
            }
            Backend::Vulkan(vk) => {
                for layer_opt in &cache.layers {
                    if let Some(kv) = layer_opt {
                        let stored_slots = if kv.ring_cap > 0 {
                            kv.seq_len.min(kv.ring_cap)
                        } else {
                            kv.seq_len
                        };
                        let eff = kv_type.effective_for_head_dim(kv.head_dim);
                        let (k_bytes, v_bytes) = match &kv.vk_kv {
                            Some(buf) if stored_slots > 0 && eff == KvCacheType::Q8_0 => vk
                                .read_kv_q8_0_bytes(
                                    buf,
                                    stored_slots,
                                    kv.num_kv_heads,
                                    kv.head_dim,
                                ),
                            Some(buf) if stored_slots > 0 => vk.read_kv_f16_bytes(
                                buf,
                                stored_slots,
                                kv.num_kv_heads,
                                kv.head_dim,
                            ),
                            _ => (Vec::new(), Vec::new()),
                        };
                        layers.push(Some(LayerKvSnapshot {
                            num_kv_heads: kv.num_kv_heads,
                            head_dim: kv.head_dim,
                            sliding_window: kv.sliding_window,
                            ring_cap: kv.ring_cap,
                            k_bytes,
                            v_bytes,
                        }));
                    } else {
                        layers.push(None);
                    }
                }
            }
            Backend::Cpu { .. } => {
                for layer_opt in &cache.layers {
                    if let Some(kv) = layer_opt {
                        let kv_dim = kv.num_kv_heads * kv.head_dim;
                        let stored_slots = if kv.ring_cap > 0 {
                            kv.seq_len.min(kv.ring_cap)
                        } else {
                            kv.seq_len
                        };
                        let (k_bytes, v_bytes) = match kv.kv_type {
                            KvCacheType::F32 => {
                                let elems = (stored_slots * kv_dim).min(kv.k.len());
                                let mut kb = Vec::with_capacity(elems * 4);
                                for &val in &kv.k[..elems] {
                                    kb.extend_from_slice(&val.to_le_bytes());
                                }
                                let mut vb = Vec::with_capacity(elems * 4);
                                for &val in &kv.v[..elems] {
                                    vb.extend_from_slice(&val.to_le_bytes());
                                }
                                (kb, vb)
                            }
                            KvCacheType::F16 => {
                                let elems = (stored_slots * kv_dim).min(kv.k_f16.len());
                                let mut kb = Vec::with_capacity(elems * 2);
                                for &val in &kv.k_f16[..elems] {
                                    kb.extend_from_slice(&val.to_le_bytes());
                                }
                                let mut vb = Vec::with_capacity(elems * 2);
                                for &val in &kv.v_f16[..elems] {
                                    vb.extend_from_slice(&val.to_le_bytes());
                                }
                                (kb, vb)
                            }
                            KvCacheType::Q8_0 => {
                                let nbytes = (stored_slots * kv.kv_type.token_bytes(kv_dim))
                                    .min(kv.k_q8.len());
                                (kv.k_q8[..nbytes].to_vec(), kv.v_q8[..nbytes].to_vec())
                            }
                        };
                        layers.push(Some(LayerKvSnapshot {
                            num_kv_heads: kv.num_kv_heads,
                            head_dim: kv.head_dim,
                            sliding_window: kv.sliding_window,
                            ring_cap: kv.ring_cap,
                            k_bytes,
                            v_bytes,
                        }));
                    } else {
                        layers.push(None);
                    }
                }
            }
        }
        Ok(Self {
            fingerprint,
            kv_type,
            seq_len: cache.seq_len,
            tokens: tokens.to_vec(),
            layers,
        })
    }

    /// True if truncating this snapshot to `new_seq_len` keeps all sliding-window ring entries intact.
    pub fn can_truncate(&self, new_seq_len: usize) -> bool {
        if new_seq_len >= self.seq_len {
            return true;
        }
        for l in self.layers.iter().flatten() {
            if l.ring_cap > 0 && self.seq_len > l.ring_cap {
                let need_oldest = new_seq_len.saturating_sub(l.sliding_window);
                if need_oldest + l.ring_cap < self.seq_len {
                    return false;
                }
            }
        }
        true
    }

    /// Restore this snapshot into a live `KvCache` (uploading F16 tensors to VRAM on CUDA, or host F32).
    pub fn restore_into(
        &self,
        cache: &mut KvCache,
        expected_fingerprint: u64,
        backend: &Backend,
    ) -> Result<()> {
        if self.fingerprint != expected_fingerprint {
            return Err(Error::InvalidArg(
                "KV cache snapshot fingerprint mismatch (different model, quantization, or backend)"
                    .into(),
            ));
        }
        if self.layers.len() != cache.layers.len() {
            return Err(Error::InvalidArg(
                "KV cache snapshot layer count mismatch".into(),
            ));
        }
        cache.cuda_graph = None;
        match backend {
            Backend::Cuda(cu) => {
                let expected = match cache.kv_type {
                    KvCacheType::Q8_0 => KvCacheType::Q8_0,
                    _ => KvCacheType::F16,
                };
                if self.kv_type != expected {
                    return Err(Error::InvalidArg(format!(
                        "KV cache snapshot is {}, cannot restore into CUDA {} cache",
                        self.kv_type.as_str(),
                        expected.as_str()
                    )));
                }
                let mut sess = cu.begin_session()?;
                for (dst_opt, src_opt) in cache.layers.iter_mut().zip(self.layers.iter()) {
                    match (dst_opt, src_opt) {
                        (Some(dst), Some(src)) => {
                            let kv_dim = src.num_kv_heads * src.head_dim;
                            let alloc_slots = if src.ring_cap > 0 {
                                src.ring_cap
                            } else {
                                self.seq_len.max(512)
                            };
                            let eff = expected.effective_for_head_dim(src.head_dim);
                            let alloc_bytes = alloc_slots * eff.token_bytes(kv_dim);
                            let (k_ptr, _) =
                                sess.ensure_kv_buf(&mut dst.gpu_k, 0, alloc_bytes, alloc_bytes)?;
                            let (v_ptr, _) =
                                sess.ensure_kv_buf(&mut dst.gpu_v, 0, alloc_bytes, alloc_bytes)?;
                            if eff == KvCacheType::Q8_0 {
                                let k_packed = ggml_q8_0_to_cuda_kv(&src.k_bytes, src.head_dim);
                                let v_packed = ggml_q8_0_to_cuda_kv(&src.v_bytes, src.head_dim);
                                sess.htod_bytes(k_ptr, &k_packed)?;
                                sess.htod_bytes(v_ptr, &v_packed)?;
                            } else {
                                sess.htod_bytes(k_ptr, &src.k_bytes)?;
                                sess.htod_bytes(v_ptr, &src.v_bytes)?;
                            }
                            dst.ring_cap = src.ring_cap;
                            dst.sliding_window = src.sliding_window;
                            dst.seq_len = self.seq_len;
                        }
                        (None, None) => {}
                        _ => {
                            return Err(Error::InvalidArg(
                                "KV cache snapshot layer sharing layout mismatch".into(),
                            ));
                        }
                    }
                }
            }
            Backend::Metal(mt) => {
                let expected = match cache.kv_type {
                    KvCacheType::Q8_0 => KvCacheType::Q8_0,
                    _ => KvCacheType::F16,
                };
                if self.kv_type != expected {
                    return Err(Error::InvalidArg(format!(
                        "KV cache snapshot is {}, cannot restore into Metal {} cache",
                        self.kv_type.as_str(),
                        expected.as_str()
                    )));
                }
                for (dst_opt, src_opt) in cache.layers.iter_mut().zip(self.layers.iter()) {
                    match (dst_opt, src_opt) {
                        (Some(dst), Some(src)) => {
                            let kv_dim = src.num_kv_heads * src.head_dim;
                            let alloc_slots = if src.ring_cap > 0 {
                                src.ring_cap
                            } else {
                                self.seq_len.max(512)
                            };
                            let eff = expected.effective_for_head_dim(src.head_dim);
                            let alloc_bytes = alloc_slots * eff.token_bytes(kv_dim);
                            mt.ensure_kv_buf(&mut dst.metal_k, 0, alloc_bytes, alloc_bytes)?;
                            mt.ensure_kv_buf(&mut dst.metal_v, 0, alloc_bytes, alloc_bytes)?;
                            let (mk, mv) = match (dst.metal_k.as_ref(), dst.metal_v.as_ref()) {
                                (Some(mk), Some(mv)) => (mk, mv),
                                _ => {
                                    return Err(Error::Backend(
                                        "Metal KV buffer missing after restore allocation".into(),
                                    ))
                                }
                            };
                            mt.write_kv_bytes(mk, &src.k_bytes);
                            mt.write_kv_bytes(mv, &src.v_bytes);
                            dst.ring_cap = src.ring_cap;
                            dst.sliding_window = src.sliding_window;
                            dst.seq_len = self.seq_len;
                        }
                        (None, None) => {}
                        _ => {
                            return Err(Error::InvalidArg(
                                "KV cache snapshot layer sharing layout mismatch".into(),
                            ));
                        }
                    }
                }
            }
            Backend::Vulkan(vk) => {
                let expected = match cache.kv_type {
                    KvCacheType::Q8_0 => KvCacheType::Q8_0,
                    _ => KvCacheType::F16,
                };
                if self.kv_type != expected {
                    return Err(Error::InvalidArg(format!(
                        "KV cache snapshot is {}, cannot restore into Vulkan {} cache",
                        self.kv_type.as_str(),
                        expected.as_str()
                    )));
                }
                for (dst_opt, src_opt) in cache.layers.iter_mut().zip(self.layers.iter()) {
                    match (dst_opt, src_opt) {
                        (Some(dst), Some(src)) => {
                            let kv_dim = src.num_kv_heads * src.head_dim;
                            let stored_slots = if src.ring_cap > 0 {
                                self.seq_len.min(src.ring_cap)
                            } else {
                                self.seq_len
                            };
                            let alloc_slots = if src.ring_cap > 0 {
                                src.ring_cap
                            } else {
                                self.seq_len.max(512)
                            };
                            let eff = expected.effective_for_head_dim(src.head_dim);
                            let tok_u32s = if eff == KvCacheType::Q8_0 {
                                src.num_kv_heads * (src.head_dim / 32) * 18
                            } else {
                                kv_dim
                            };
                            let alloc_u32s = alloc_slots * tok_u32s;
                            vk.ensure_kv_buf(&mut dst.vk_kv, 0, alloc_u32s, alloc_u32s)?;
                            let vk_kv = dst.vk_kv.as_ref().ok_or_else(|| {
                                Error::Backend(
                                    "Vulkan KV buffer missing after restore allocation".into(),
                                )
                            })?;
                            if eff == KvCacheType::Q8_0 {
                                vk.write_kv_q8_0_bytes(
                                    vk_kv,
                                    &src.k_bytes,
                                    &src.v_bytes,
                                    stored_slots,
                                    src.num_kv_heads,
                                    src.head_dim,
                                );
                            } else {
                                vk.write_kv_f16_bytes(
                                    vk_kv,
                                    &src.k_bytes,
                                    &src.v_bytes,
                                    stored_slots,
                                    src.num_kv_heads,
                                    src.head_dim,
                                );
                            }
                            dst.ring_cap = src.ring_cap;
                            dst.sliding_window = src.sliding_window;
                            dst.seq_len = self.seq_len;
                        }
                        (None, None) => {}
                        _ => {
                            return Err(Error::InvalidArg(
                                "KV cache snapshot layer sharing layout mismatch".into(),
                            ));
                        }
                    }
                }
            }
            Backend::Cpu { .. } => {
                if self.kv_type != cache.kv_type {
                    return Err(Error::InvalidArg(format!(
                        "KV cache snapshot is {}, cannot restore into host {} cache",
                        self.kv_type.as_str(),
                        cache.kv_type.as_str()
                    )));
                }
                for (dst_opt, src_opt) in cache.layers.iter_mut().zip(self.layers.iter()) {
                    match (dst_opt, src_opt) {
                        (Some(dst), Some(src)) => {
                            let kv_dim = src.num_kv_heads * src.head_dim;
                            match dst.kv_type {
                                KvCacheType::F32 => {
                                    dst.k = src
                                        .k_bytes
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .map(|&c| f32::from_le_bytes(c))
                                        .collect();
                                    dst.v = src
                                        .v_bytes
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .map(|&c| f32::from_le_bytes(c))
                                        .collect();
                                    if src.ring_cap > 0 {
                                        let total = src.ring_cap * kv_dim;
                                        if dst.k.len() < total {
                                            dst.k.resize(total, 0.0);
                                            dst.v.resize(total, 0.0);
                                        }
                                    }
                                }
                                KvCacheType::F16 => {
                                    dst.k_f16 = src
                                        .k_bytes
                                        .as_chunks::<2>()
                                        .0
                                        .iter()
                                        .map(|&c| u16::from_le_bytes(c))
                                        .collect();
                                    dst.v_f16 = src
                                        .v_bytes
                                        .as_chunks::<2>()
                                        .0
                                        .iter()
                                        .map(|&c| u16::from_le_bytes(c))
                                        .collect();
                                    if src.ring_cap > 0 {
                                        let total = src.ring_cap * kv_dim;
                                        if dst.k_f16.len() < total {
                                            dst.k_f16.resize(total, 0);
                                            dst.v_f16.resize(total, 0);
                                        }
                                    }
                                }
                                KvCacheType::Q8_0 => {
                                    dst.k_q8 = src.k_bytes.clone();
                                    dst.v_q8 = src.v_bytes.clone();
                                    if src.ring_cap > 0 {
                                        let total = src.ring_cap * dst.kv_type.token_bytes(kv_dim);
                                        if dst.k_q8.len() < total {
                                            dst.k_q8.resize(total, 0);
                                            dst.v_q8.resize(total, 0);
                                        }
                                    }
                                }
                            }
                            dst.ring_cap = src.ring_cap;
                            dst.sliding_window = src.sliding_window;
                            dst.seq_len = self.seq_len;
                        }
                        (None, None) => {}
                        _ => {
                            return Err(Error::InvalidArg(
                                "KV cache snapshot layer sharing layout mismatch".into(),
                            ));
                        }
                    }
                }
            }
        }
        cache.seq_len = self.seq_len;
        Ok(())
    }

    /// Persist this snapshot atomically to disk (`<path>.tmp` -> `<path>`).
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = path.with_extension("kvcache.tmp");
        {
            let file = std::fs::File::create(&tmp_path)?;
            let mut w = std::io::BufWriter::new(file);
            w.write_all(KV_SNAPSHOT_MAGIC)?;
            w.write_all(&KV_SNAPSHOT_VERSION.to_le_bytes())?;
            w.write_all(&self.fingerprint.to_le_bytes())?;
            w.write_all(&[self.kv_type.to_u8()])?;
            w.write_all(&(self.seq_len as u64).to_le_bytes())?;
            w.write_all(&(self.tokens.len() as u64).to_le_bytes())?;
            for &tok in &self.tokens {
                w.write_all(&tok.to_le_bytes())?;
            }
            w.write_all(&(self.layers.len() as u64).to_le_bytes())?;
            for layer_opt in &self.layers {
                if let Some(l) = layer_opt {
                    w.write_all(&[1u8])?;
                    w.write_all(&(l.num_kv_heads as u32).to_le_bytes())?;
                    w.write_all(&(l.head_dim as u32).to_le_bytes())?;
                    w.write_all(&(l.sliding_window as u32).to_le_bytes())?;
                    w.write_all(&(l.ring_cap as u32).to_le_bytes())?;
                    w.write_all(&(l.k_bytes.len() as u64).to_le_bytes())?;
                    w.write_all(&l.k_bytes)?;
                    w.write_all(&(l.v_bytes.len() as u64).to_le_bytes())?;
                    w.write_all(&l.v_bytes)?;
                } else {
                    w.write_all(&[0u8])?;
                }
            }
            w.flush()?;
        }
        if std::fs::rename(&tmp_path, path).is_err() {
            std::fs::copy(&tmp_path, path)?;
            let _ = std::fs::remove_file(&tmp_path);
        }
        Ok(())
    }

    /// Load a snapshot from disk, verifying magic, version, and `expected_fingerprint`.
    pub fn load_from_file(path: &Path, expected_fingerprint: u64) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let mut r = std::io::BufReader::new(file);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != KV_SNAPSHOT_MAGIC {
            return Err(Error::InvalidArg("invalid KV cache file magic".into()));
        }
        let read_u32 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let version = read_u32(&mut r)?;
        if version != KV_SNAPSHOT_VERSION {
            return Err(Error::InvalidArg(format!(
                "unsupported KV cache version {version}"
            )));
        }
        let fingerprint = read_u64(&mut r)?;
        if fingerprint != expected_fingerprint {
            return Err(Error::InvalidArg(
                "KV cache file fingerprint mismatch (different model, quantization, or backend)"
                    .into(),
            ));
        }
        let mut kv_type_b = [0u8; 1];
        r.read_exact(&mut kv_type_b)?;
        let kv_type = KvCacheType::from_u8(kv_type_b[0])?;
        let seq_len = read_u64(&mut r)? as usize;
        let num_tokens = read_u64(&mut r)? as usize;
        let mut tokens = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            tokens.push(read_u32(&mut r)?);
        }
        let num_layers = read_u64(&mut r)? as usize;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut present = [0u8; 1];
            r.read_exact(&mut present)?;
            if present[0] == 1 {
                let num_kv_heads = read_u32(&mut r)? as usize;
                let head_dim = read_u32(&mut r)? as usize;
                let sliding_window = read_u32(&mut r)? as usize;
                let ring_cap = read_u32(&mut r)? as usize;
                let k_len = read_u64(&mut r)? as usize;
                let mut k_bytes = vec![0u8; k_len];
                r.read_exact(&mut k_bytes)?;
                let v_len = read_u64(&mut r)? as usize;
                let mut v_bytes = vec![0u8; v_len];
                r.read_exact(&mut v_bytes)?;
                layers.push(Some(LayerKvSnapshot {
                    num_kv_heads,
                    head_dim,
                    sliding_window,
                    ring_cap,
                    k_bytes,
                    v_bytes,
                }));
            } else {
                layers.push(None);
            }
        }
        Ok(Self {
            fingerprint,
            kv_type,
            seq_len,
            tokens,
            layers,
        })
    }
}

/// Host-RAM LRU cache of prefix `KvSnapshot`s matched by Longest Common Prefix (LCP).
#[derive(Debug)]
pub struct PrefixCacheLru {
    entries: Vec<KvSnapshot>,
    max_slots: usize,
}

impl PrefixCacheLru {
    pub fn new(max_slots: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_slots,
        }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert or update a snapshot in the LRU (evicting the oldest entry if full).
    pub fn insert(&mut self, snap: KvSnapshot) {
        if self.max_slots == 0 || snap.tokens.is_empty() {
            return;
        }
        // Replace an existing entry if it is an exact match or strict prefix of the new snapshot.
        if let Some(pos) = self.entries.iter().position(|e| {
            e.tokens == snap.tokens
                || (e.tokens.len() <= snap.tokens.len() && snap.tokens.starts_with(&e.tokens))
        }) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.max_slots {
            self.entries.remove(0);
        }
        self.entries.push(snap);
    }

    /// Find the entry with the longest lossless common prefix with `prompt_ids`.
    /// Returns `(entry_index, common_prefix_len)`.
    pub fn find_best_match(&self, prompt_ids: &[u32]) -> Option<(usize, usize)> {
        if prompt_ids.len() <= 1 {
            return None;
        }
        let max_common = prompt_ids.len().saturating_sub(1);
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let common = prompt_ids
                .iter()
                .zip(entry.tokens.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_common);
            if common == 0 || !entry.can_truncate(common) {
                continue;
            }
            if best.is_none_or(|(_, best_len)| common > best_len) {
                best = Some((idx, common));
            }
        }
        best
    }

    /// Remove and return entry `idx` without cloning its KV buffers.
    pub fn take(&mut self, idx: usize) -> KvSnapshot {
        self.entries.remove(idx)
    }

    /// Touch entry `idx` as most-recently-used and return a reference to it.
    pub fn touch(&mut self, idx: usize) -> &KvSnapshot {
        let entry = self.entries.remove(idx);
        self.entries.push(entry);
        // SAFETY: We just pushed `entry` so `self.entries` is guaranteed non-empty.
        &self.entries[self.entries.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_snap(tokens: Vec<u32>, ring_cap: usize, seq_len: usize) -> KvSnapshot {
        let slots = if ring_cap > 0 {
            seq_len.min(ring_cap)
        } else {
            seq_len
        };
        KvSnapshot {
            fingerprint: 0x1234,
            tokens,
            seq_len,
            kv_type: KvCacheType::F16,
            layers: vec![Some(LayerKvSnapshot {
                num_kv_heads: 1,
                head_dim: 2,
                sliding_window: if ring_cap > 0 { 4 } else { 0 },
                ring_cap,
                k_bytes: vec![0u8; slots * 4],
                v_bytes: vec![0u8; slots * 4],
            })],
        }
    }

    #[test]
    fn layer_kv_cache_linear_and_ring_truncation_invariants() {
        // Linear cache: append 4 tokens, truncate back to 2
        let mut lin = LayerKvCache::new(1, 2, 0, 0);
        lin.append(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            4,
        );
        assert_eq!(lin.seq_len, 4);
        assert!(lin.can_truncate(2));
        lin.truncate(2);
        assert_eq!(lin.seq_len, 2);
        assert_eq!(lin.k, vec![1.0, 2.0, 3.0, 4.0]);

        // Ring cache: sliding_window = 2, ring_cap = 4 -> append 6 tokens (wrapped!)
        let mut ring = LayerKvCache::new(1, 2, 2, 4);
        for t in 0..6 {
            let v = t as f32;
            ring.append(&[v, v + 0.5], &[v * 10.0, v * 10.0 + 1.0], 1);
        }
        assert_eq!(ring.seq_len, 6);
        // Earliest retained token is 6 - 4 = 2; can truncate to 4 (needs [2..4]), cannot truncate to 2 (needs [0..2])
        assert!(ring.can_truncate(4));
        assert!(!ring.can_truncate(2));
        assert!(ring.can_truncate(0));
    }

    #[test]
    fn prefix_cache_lru_insert_take_touch_eviction_and_prefix_upgrade() {
        let mut lru = PrefixCacheLru::new(2);
        assert!(lru.is_empty());

        lru.insert(make_snap(vec![1, 2, 3], 0, 3));
        // Inserting a strict extension upgrades the existing entry in-place rather than taking a 2nd slot
        lru.insert(make_snap(vec![1, 2, 3, 4, 5], 0, 5));
        assert_eq!(lru.len(), 1);

        lru.insert(make_snap(vec![9, 8, 7, 6], 0, 4));
        assert_eq!(lru.len(), 2);

        // Best match for [1, 2, 3, 99] should pick the [1, 2, 3, 4, 5] entry with common len 3
        let (idx, common) = lru.find_best_match(&[1, 2, 3, 99]).unwrap();
        assert_eq!(common, 3);
        let taken = lru.take(idx);
        assert_eq!(taken.tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(lru.len(), 1);

        // Re-insert and trigger eviction with a 3rd distinct entry
        lru.insert(taken);
        lru.insert(make_snap(vec![42, 43, 44], 0, 3));
        assert_eq!(lru.len(), 2);
        // [9, 8, 7, 6] was oldest and must have been evicted
        assert!(lru.find_best_match(&[9, 8, 7, 6, 5]).is_none());
    }

    #[test]
    fn kv_snapshot_load_rejects_corrupted_binary_files() {
        let tmp = std::env::temp_dir().join(format!("gemma4_bad_kv_{}.kv", std::process::id()));
        // Bad magic
        std::fs::write(&tmp, b"BADMAGIC12345678").unwrap();
        assert!(KvSnapshot::load_from_file(&tmp, 0x1234).is_err());

        // Valid magic + unsupported version
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(b"G4KV");
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        std::fs::write(&tmp, &bad_ver).unwrap();
        assert!(KvSnapshot::load_from_file(&tmp, 0x1234).is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cuda_q8_0_kv_layout_roundtrip_and_alignment() {
        for head_dim in [32usize, 256, 512] {
            let n_blks = head_dim / 32;
            let head_bytes = n_blks * 34;
            let num_heads = 3; // e.g., 3 (slot, kvh) rows
            let mut ggml = Vec::with_capacity(num_heads * head_bytes);
            for h in 0..num_heads {
                for b in 0..n_blks {
                    // Distinct 2-byte scale + 32-byte quants per block
                    ggml.push(((h * 31 + b * 7 + 1) & 0xFF) as u8);
                    ggml.push(((h * 13 + b * 11 + 2) & 0xFF) as u8);
                    for i in 0..32 {
                        ggml.push(((h * 5 + b * 3 + i + 17) & 0xFF) as u8);
                    }
                }
            }
            let cuda_packed = ggml_q8_0_to_cuda_kv(&ggml, head_dim);
            assert_eq!(cuda_packed.len(), ggml.len());
            // Verify quants come first [0..head_dim] and scales follow [head_dim..head_bytes]
            for h in 0..num_heads {
                let row = &cuda_packed[h * head_bytes..(h + 1) * head_bytes];
                for b in 0..n_blks {
                    let g_blk = &ggml[h * head_bytes + b * 34..h * head_bytes + (b + 1) * 34];
                    assert_eq!(&row[b * 32..(b + 1) * 32], &g_blk[2..34]);
                    assert_eq!(&row[head_dim + b * 2..head_dim + (b + 1) * 2], &g_blk[..2]);
                }
            }
            let restored = cuda_kv_q8_0_to_ggml(&cuda_packed, head_dim);
            assert_eq!(restored, ggml);
        }
        assert!(ggml_q8_0_to_cuda_kv(&[], 256).is_empty());
        assert!(cuda_kv_q8_0_to_ggml(&[], 512).is_empty());
    }
}
