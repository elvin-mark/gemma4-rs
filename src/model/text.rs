//! Gemma 4 Text Decoder (`Gemma4TextModel`) with PLE, KV Sharing, Sliding Window, Proportional RoPE, and MoE.

use std::io::{Read, Write};
use std::path::Path;

use crate::backend::cpu::{gelu_pytorch_tanh, silu, softmax_inplace};
use crate::backend::cuda::{
    CUdeviceptr, CudaBackend, CudaBuffer, CudaGraphExec, CudaSession, SCRATCH_ARGMAX_OUT,
    SCRATCH_ARGMAX_TMP, SCRATCH_ATTN_OUT, SCRATCH_FF_OUT, SCRATCH_H, SCRATCH_K, SCRATCH_LOGITS,
    SCRATCH_MLP_ACT, SCRATCH_MLP_UP, SCRATCH_MOE_H1, SCRATCH_MOE_META, SCRATCH_MOE_SCORES,
    SCRATCH_MOE_X2, SCRATCH_NORMED, SCRATCH_PLE_ALL, SCRATCH_PLE_TOK, SCRATCH_Q, SCRATCH_STEP_POS,
    SCRATCH_TMP, SCRATCH_V, SCRATCH_VIS_BIDS, SCRATCH_XQ8,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::{dequantize_row, GgmlType, GgufFile};
use crate::formats::safetensors::SafeTensors;
use crate::model::config::{Gemma4TextConfig, RopeParams};

/// 1D f32 parameter vector (RMSNorm weights, router scales, RoPE inv_freq) kept on host
/// and optionally uploaded once to CUDA VRAM for zero-PCIe-bounce GPU-resident decoding.
pub(crate) struct GpuNorm {
    host: Vec<f32>,
    cuda: Option<CudaBuffer>,
}

impl GpuNorm {
    pub(crate) fn new(host: Vec<f32>, backend: &Backend) -> Result<Self> {
        let cuda = match backend {
            Backend::Cuda(cu) => Some(cu.create_buffer_f32(&host)?),
            _ => None,
        };
        Ok(Self { host, cuda })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.host
    }

    #[inline]
    pub(crate) fn cuda_ptr(&self) -> Option<CUdeviceptr> {
        self.cuda.as_ref().map(|b| b.ptr())
    }
}

/// Per-layer KV cache storing `[slots, num_kv_heads * head_dim]` tensors
/// in host RAM (CPU/Vulkan/Metal) or F16 directly in GPU VRAM (CUDA).
///
/// Sliding-window layers use a fixed-size circular ring buffer (`ring_cap > 0`,
/// sized to `sliding_window + prefill_margin`) so KV memory stays O(1) at 32K–256K context.
#[derive(Debug)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub(crate) gpu_k: Option<CudaBuffer>,
    pub(crate) gpu_v: Option<CudaBuffer>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    /// `0` for linear (full-attention) cache; `> 0` for circular sliding-window ring buffer capacity.
    pub ring_cap: usize,
    /// Sliding window size (`0` for full-attention layers).
    pub sliding_window: usize,
}

impl LayerKvCache {
    fn new(num_kv_heads: usize, head_dim: usize, sliding_window: usize, ring_cap: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            gpu_k: None,
            gpu_v: None,
            num_kv_heads,
            head_dim,
            seq_len: 0,
            ring_cap,
            sliding_window,
        }
    }

    fn append(&mut self, new_k: &[f32], new_v: &[f32], add_tokens: usize) {
        if self.ring_cap == 0 {
            self.k.extend_from_slice(new_k);
            self.v.extend_from_slice(new_v);
        } else {
            let kv_dim = self.num_kv_heads * self.head_dim;
            // On initial prefill (`seq_len == 0`), expand ring if a single multimodal prompt exceeds default margin.
            if self.seq_len == 0 && add_tokens > self.ring_cap.saturating_sub(self.sliding_window) {
                self.ring_cap = self.sliding_window + add_tokens;
            }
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
        self.seq_len += add_tokens;
    }

    fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.seq_len = 0;
    }

    /// True if rolling back from `self.seq_len` to `new_seq_len` keeps all needed window entries intact.
    fn can_truncate(&self, new_seq_len: usize) -> bool {
        if new_seq_len >= self.seq_len || self.ring_cap == 0 || self.seq_len <= self.ring_cap {
            return true;
        }
        // Positions `[need_oldest .. new_seq_len)` are intact iff none were overwritten by `[new_seq_len .. self.seq_len)`.
        let need_oldest = new_seq_len.saturating_sub(self.sliding_window);
        need_oldest + self.ring_cap >= self.seq_len
    }

    fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            if self.ring_cap == 0 {
                let keep = new_seq_len * self.num_kv_heads * self.head_dim;
                if !self.k.is_empty() {
                    self.k.truncate(keep);
                }
                if !self.v.is_empty() {
                    self.v.truncate(keep);
                }
            }
            self.seq_len = new_seq_len;
        }
    }
}

/// Full KV cache across all non-shared decoder layers.
#[derive(Debug)]
pub struct KvCache {
    pub layers: Vec<Option<LayerKvCache>>,
    pub seq_len: usize,
    /// Captured CUDA Graph + the `CudaScratch::generation` at capture time so any scratch
    /// reallocation invalidates the graph before replay.
    pub(crate) cuda_graph: Option<(CudaGraphExec, u64)>,
}

impl KvCache {
    pub fn new(config: &Gemma4TextConfig) -> Self {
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
                    Some(LayerKvCache::new(
                        config.layer_num_kv_heads(i),
                        config.layer_head_dim(i),
                        sw,
                        ring_cap,
                    ))
                }
            })
            .collect();
        Self {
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
    pub is_f16: bool,
    pub seq_len: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<Option<LayerKvSnapshot>>,
}

impl KvSnapshot {
    /// Capture the current `KvCache` (downloading F16 tensors from VRAM on CUDA, or copying host F32).
    pub fn capture(
        cache: &KvCache,
        tokens: &[u32],
        fingerprint: u64,
        backend: &Backend,
    ) -> Result<Self> {
        let is_cuda = matches!(backend, Backend::Cuda(_));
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
                        let nbytes = stored_slots * kv_dim * 2;
                        let k_bytes = match &kv.gpu_k {
                            Some(buf) if nbytes > 0 => sess.dtoh_bytes(buf.ptr(), nbytes)?,
                            _ => Vec::new(),
                        };
                        let v_bytes = match &kv.gpu_v {
                            Some(buf) if nbytes > 0 => sess.dtoh_bytes(buf.ptr(), nbytes)?,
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
            _ => {
                for layer_opt in &cache.layers {
                    if let Some(kv) = layer_opt {
                        let kv_dim = kv.num_kv_heads * kv.head_dim;
                        let stored_slots = if kv.ring_cap > 0 {
                            kv.seq_len.min(kv.ring_cap)
                        } else {
                            kv.seq_len
                        };
                        let elems = (stored_slots * kv_dim).min(kv.k.len());
                        let mut k_bytes = Vec::with_capacity(elems * 4);
                        for &val in &kv.k[..elems] {
                            k_bytes.extend_from_slice(&val.to_le_bytes());
                        }
                        let mut v_bytes = Vec::with_capacity(elems * 4);
                        for &val in &kv.v[..elems] {
                            v_bytes.extend_from_slice(&val.to_le_bytes());
                        }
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
            is_f16: is_cuda,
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
                if !self.is_f16 {
                    return Err(Error::InvalidArg(
                        "KV cache snapshot is host F32, cannot restore into CUDA F16 cache".into(),
                    ));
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
                            let alloc_bytes = alloc_slots * kv_dim * 2;
                            let (k_ptr, _) =
                                sess.ensure_kv_buf(&mut dst.gpu_k, 0, alloc_bytes, alloc_bytes)?;
                            let (v_ptr, _) =
                                sess.ensure_kv_buf(&mut dst.gpu_v, 0, alloc_bytes, alloc_bytes)?;
                            sess.htod_bytes(k_ptr, &src.k_bytes)?;
                            sess.htod_bytes(v_ptr, &src.v_bytes)?;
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
            _ => {
                if self.is_f16 {
                    return Err(Error::InvalidArg(
                        "KV cache snapshot is CUDA F16, cannot restore into host F32 cache".into(),
                    ));
                }
                for (dst_opt, src_opt) in cache.layers.iter_mut().zip(self.layers.iter()) {
                    match (dst_opt, src_opt) {
                        (Some(dst), Some(src)) => {
                            let kv_dim = src.num_kv_heads * src.head_dim;
                            let k_f32: Vec<f32> = src
                                .k_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| f32::from_le_bytes(c))
                                .collect();
                            let v_f32: Vec<f32> = src
                                .v_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| f32::from_le_bytes(c))
                                .collect();
                            dst.k = k_f32;
                            dst.v = v_f32;
                            if src.ring_cap > 0 {
                                let total = src.ring_cap * kv_dim;
                                if dst.k.len() < total {
                                    dst.k.resize(total, 0.0);
                                    dst.v.resize(total, 0.0);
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
            w.write_all(&[u8::from(self.is_f16)])?;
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
        let mut f16_b = [0u8; 1];
        r.read_exact(&mut f16_b)?;
        let is_f16 = f16_b[0] != 0;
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
            is_f16,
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

    /// Touch entry `idx` as most-recently-used and return a reference to it.
    pub fn touch(&mut self, idx: usize) -> &KvSnapshot {
        let entry = self.entries.remove(idx);
        self.entries.push(entry);
        self.entries.last().unwrap()
    }
}

struct CudaCorePtrs {
    h_ptr: CUdeviceptr,
    normed_ptr: CUdeviceptr,
    tmp_ptr: CUdeviceptr,
    q_ptr: CUdeviceptr,
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    attn_out_ptr: CUdeviceptr,
    mlp_act_ptr: CUdeviceptr,
    mlp_up_ptr: CUdeviceptr,
    ff_out_ptr: CUdeviceptr,
    moe_h1_ptr: CUdeviceptr,
    moe_x2_ptr: CUdeviceptr,
    moe_scores_ptr: CUdeviceptr,
    moe_ids_ptr: CUdeviceptr,
    moe_wts_ptr: CUdeviceptr,
    ple_all_ptr: Option<CUdeviceptr>,
    ple_tok_ptr: Option<CUdeviceptr>,
    vis_bids_ptr: Option<CUdeviceptr>,
}

struct TextAttention {
    is_sliding: bool,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    use_k_eq_v: bool,
    kv_source_layer: Option<usize>, // Some(src) if this layer shares KV from `src`
    q_proj: WeightMatrix,
    q_norm: GpuNorm,
    k_proj: Option<WeightMatrix>,
    k_norm: Option<GpuNorm>,
    v_proj: Option<WeightMatrix>,
    o_proj: WeightMatrix,
}

struct TextMlp {
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
}

struct TextMoE {
    router_proj: WeightMatrix,
    router_scale: GpuNorm,
    per_expert_scale: GpuNorm,
    /// Per-expert fused `[2 * moe_inter, hidden_size]` weights (kept compressed in GPU VRAM / CPU RAM)
    gate_up_exps: Vec<WeightMatrix>,
    /// Per-expert `[hidden_size, moe_inter]` weights (kept compressed in GPU VRAM / CPU RAM)
    down_exps: Vec<WeightMatrix>,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    pre_ff_norm_2: GpuNorm,
    post_ff_norm_1: GpuNorm,
    post_ff_norm_2: GpuNorm,
}

struct PerLayerInputBlock {
    gate: WeightMatrix,
    proj: WeightMatrix,
    post_norm: GpuNorm,
}

struct DecoderLayer {
    input_layernorm: GpuNorm,
    post_attention_layernorm: GpuNorm,
    pre_feedforward_layernorm: GpuNorm,
    post_feedforward_layernorm: GpuNorm,
    self_attn: TextAttention,
    mlp: TextMlp,
    moe: Option<TextMoE>,
    ple: Option<PerLayerInputBlock>,
    layer_scalar: f32,
}

/// Compact row-addressable embedding table that keeps GGUF embeddings quantized in RAM
/// and dequantizes only the requested token rows on the fly (saving ~9–14 GB RAM on E2B/E4B).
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
            Self::F32 { data, .. } => {
                WeightMatrix::from_shared_f32(out_features, in_features, std::sync::Arc::clone(data), backend)
            }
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

struct PleModelWeights {
    /// `Some` for Gemma 4 E2B/E4B; `None` for projection-only PLE (EmbeddingGemma 2).
    embed_tokens_per_layer: Option<EmbeddingTable>, // [vocab_ple, num_layers * ple_dim]
    per_layer_model_projection: WeightMatrix,
    per_layer_projection_norm: GpuNorm,
}

pub struct Gemma4TextModel {
    pub config: Gemma4TextConfig,
    pub embed_tokens: EmbeddingTable, // [vocab_size, hidden_size]
    ple_weights: Option<PleModelWeights>,
    layers: Vec<DecoderLayer>,
    norm: GpuNorm,
    sliding_inv_freq: GpuNorm,
    full_inv_freq: GpuNorm,
}

impl Gemma4TextModel {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        config: Gemma4TextConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let (_, embed_tokens_f32) = st.load_f32(&format!("{prefix}.embed_tokens.weight"))?;
        let embed_tokens = EmbeddingTable::from_f32(embed_tokens_f32, config.hidden_size);

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let tok_ple_key = format!("{prefix}.embed_tokens_per_layer.weight");
            let embed_tokens_per_layer = if st.contains(&tok_ple_key) {
                let (_, embed_tokens_per_layer_f32) = st.load_f32(&tok_ple_key)?;
                Some(EmbeddingTable::from_f32(
                    embed_tokens_per_layer_f32,
                    config.num_hidden_layers * config.hidden_size_per_layer_input,
                ))
            } else {
                None
            };
            // EmbeddingGemma 2 nests projection-only PLE under `{prefix}.ple.*`.
            let ple_prefix =
                if st.contains(&format!("{prefix}.ple.per_layer_model_projection.weight")) {
                    format!("{prefix}.ple")
                } else {
                    prefix.to_string()
                };
            let (ps, pw) =
                st.load_f32(&format!("{ple_prefix}.per_layer_model_projection.weight"))?;
            let per_layer_model_projection = WeightMatrix::new(ps[0], ps[1], pw, backend)?;
            let (_, per_layer_projection_norm) =
                st.load_f32(&format!("{ple_prefix}.per_layer_projection_norm.weight"))?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm: GpuNorm::new(per_layer_projection_norm, backend)?,
            })
        } else {
            None
        };

        // Determine the last non-sharing layer index for each layer_type
        let first_shared = config.first_kv_shared_layer_idx();
        let last_non_shared = |ltype: &str| -> Option<usize> {
            (0..first_shared)
                .rev()
                .find(|&idx| config.layer_types[idx] == ltype)
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            let is_sliding = config.layer_types[i] == "sliding_attention";
            let is_shared = config.is_kv_shared_layer(i);
            let head_dim = config.layer_head_dim(i);
            let num_kv_heads = config.layer_num_kv_heads(i);
            let use_k_eq_v = config.attention_k_eq_v && !is_sliding;

            let (qs, qw) = st.load_f32(&format!("{lp}.self_attn.q_proj.weight"))?;
            let q_proj = WeightMatrix::new(qs[0], qs[1], qw, backend)?;
            let q_norm = GpuNorm::new(
                st.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?.1,
                backend,
            )?;
            let (os, ow) = st.load_f32(&format!("{lp}.self_attn.o_proj.weight"))?;
            let o_proj = WeightMatrix::new(os[0], os[1], ow, backend)?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let (ks, kw) = st.load_f32(&format!("{lp}.self_attn.k_proj.weight"))?;
                let kp = WeightMatrix::new(ks[0], ks[1], kw, backend)?;
                let kn = GpuNorm::new(
                    st.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?.1,
                    backend,
                )?;
                let vp = if use_k_eq_v {
                    None
                } else {
                    let (vs, vw) = st.load_f32(&format!("{lp}.self_attn.v_proj.weight"))?;
                    Some(WeightMatrix::new(vs[0], vs[1], vw, backend)?)
                };
                (Some(kp), Some(kn), vp, None)
            };

            let self_attn = TextAttention {
                is_sliding,
                head_dim,
                num_heads: config.num_attention_heads,
                num_kv_heads,
                use_k_eq_v,
                kv_source_layer,
                q_proj,
                q_norm,
                k_proj,
                k_norm,
                v_proj,
                o_proj,
            };

            let (gs, gw) = st.load_f32(&format!("{lp}.mlp.gate_proj.weight"))?;
            let (us, uw) = st.load_f32(&format!("{lp}.mlp.up_proj.weight"))?;
            let (ds, dw) = st.load_f32(&format!("{lp}.mlp.down_proj.weight"))?;
            let mlp = TextMlp {
                gate_proj: WeightMatrix::new(gs[0], gs[1], gw, backend)?,
                up_proj: WeightMatrix::new(us[0], us[1], uw, backend)?,
                down_proj: WeightMatrix::new(ds[0], ds[1], dw, backend)?,
            };

            let moe = if config.enable_moe_block {
                let (rps, rpw) = st.load_f32(&format!("{lp}.router.proj.weight"))?;
                let router_proj = WeightMatrix::new(rps[0], rps[1], rpw, backend)?;
                let router_scale =
                    GpuNorm::new(st.load_f32(&format!("{lp}.router.scale"))?.1, backend)?;
                let per_expert_scale = GpuNorm::new(
                    st.load_f32(&format!("{lp}.router.per_expert_scale"))?.1,
                    backend,
                )?;
                let (_, gate_up_flat) = st.load_f32(&format!("{lp}.experts.gate_up_proj"))?;
                let (_, down_flat) = st.load_f32(&format!("{lp}.experts.down_proj"))?;
                let gu_bytes: Vec<u8> = gate_up_flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let dn_bytes: Vec<u8> = down_flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let gate_up_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    2 * config.moe_intermediate_size,
                    config.hidden_size,
                    GgmlType::F32,
                    &gu_bytes,
                    backend,
                )?;
                let down_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    config.hidden_size,
                    config.moe_intermediate_size,
                    GgmlType::F32,
                    &dn_bytes,
                    backend,
                )?;
                Some(TextMoE {
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    gate_up_exps,
                    down_exps,
                    num_experts: config.num_experts,
                    top_k: config.top_k_experts,
                    moe_inter: config.moe_intermediate_size,
                    pre_ff_norm_2: GpuNorm::new(
                        st.load_f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"))?
                            .1,
                        backend,
                    )?,
                    post_ff_norm_1: GpuNorm::new(
                        st.load_f32(&format!("{lp}.post_feedforward_layernorm_1.weight"))?
                            .1,
                        backend,
                    )?,
                    post_ff_norm_2: GpuNorm::new(
                        st.load_f32(&format!("{lp}.post_feedforward_layernorm_2.weight"))?
                            .1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                // EmbeddingGemma 2 nests layer PLE under `{lp}.ple_block.*`.
                let pb = if st.contains(&format!("{lp}.ple_block.per_layer_input_gate.weight")) {
                    format!("{lp}.ple_block")
                } else {
                    lp.clone()
                };
                let (pgs, pgw) = st.load_f32(&format!("{pb}.per_layer_input_gate.weight"))?;
                let (pps, ppw) = st.load_f32(&format!("{pb}.per_layer_projection.weight"))?;
                let post_norm = GpuNorm::new(
                    st.load_f32(&format!("{pb}.post_per_layer_input_norm.weight"))?
                        .1,
                    backend,
                )?;
                Some(PerLayerInputBlock {
                    gate: WeightMatrix::new(pgs[0], pgs[1], pgw, backend)?,
                    proj: WeightMatrix::new(pps[0], pps[1], ppw, backend)?,
                    post_norm,
                })
            } else {
                None
            };

            let layer_scalar = st
                .load_scalar_f32(&format!("{lp}.layer_scalar"))
                .unwrap_or(1.0);

            layers.push(DecoderLayer {
                input_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.input_layernorm.weight"))?.1,
                    backend,
                )?,
                post_attention_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.post_attention_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                pre_feedforward_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                post_feedforward_layernorm: GpuNorm::new(
                    st.load_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?
                        .1,
                    backend,
                )?,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = GpuNorm::new(st.load_f32(&format!("{prefix}.norm.weight"))?.1, backend)?;
        let sliding_inv_freq = GpuNorm::new(
            compute_inv_freq(config.head_dim, &config.sliding_rope),
            backend,
        )?;
        let full_inv_freq = GpuNorm::new(
            compute_inv_freq(config.global_head_dim, &config.full_rope),
            backend,
        )?;

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
        })
    }

    pub fn load_gguf(gguf: &GgufFile, config: Gemma4TextConfig, backend: &Backend) -> Result<Self> {
        let load_wm = |name: &str| -> Result<WeightMatrix> {
            let (info, raw) = gguf.tensor_raw(name)?;
            let in_f = info.dims[0];
            let out_f = info.dims[1];
            WeightMatrix::from_quantized(out_f, in_f, info.ggml_type, raw.to_vec(), backend)
        };

        let embed_tokens =
            EmbeddingTable::from_gguf(gguf, "token_embd.weight", config.hidden_size)?;

        let ple_weights = if config.hidden_size_per_layer_input > 0 {
            let packed_dim = config.num_hidden_layers * config.hidden_size_per_layer_input;
            let embed_tokens_per_layer = if gguf.contains("per_layer_token_embd.weight") {
                Some(EmbeddingTable::from_gguf(
                    gguf,
                    "per_layer_token_embd.weight",
                    packed_dim,
                )?)
            } else {
                None
            };
            let per_layer_model_projection = load_wm("per_layer_model_proj.weight")?;
            let (_, per_layer_projection_norm) = gguf.load_f32("per_layer_proj_norm.weight")?;
            Some(PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm: GpuNorm::new(per_layer_projection_norm, backend)?,
            })
        } else {
            None
        };

        let first_shared = config.first_kv_shared_layer_idx();
        let last_non_shared = |ltype: &str| -> Option<usize> {
            (0..first_shared)
                .rev()
                .find(|&idx| config.layer_types[idx] == ltype)
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let is_sliding = config.layer_types[i] == "sliding_attention";
            let is_shared = config.is_kv_shared_layer(i);
            let head_dim = config.layer_head_dim(i);
            let num_kv_heads = config.layer_num_kv_heads(i);
            let use_k_eq_v = config.attention_k_eq_v && !is_sliding;

            let q_proj = load_wm(&format!("blk.{i}.attn_q.weight"))?;
            let q_norm = GpuNorm::new(
                gguf.load_f32(&format!("blk.{i}.attn_q_norm.weight"))?.1,
                backend,
            )?;
            let o_proj = load_wm(&format!("blk.{i}.attn_output.weight"))?;

            let (k_proj, k_norm, v_proj, kv_source_layer) = if is_shared {
                (None, None, None, last_non_shared(&config.layer_types[i]))
            } else {
                let kp = load_wm(&format!("blk.{i}.attn_k.weight"))?;
                let kn = GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_k_norm.weight"))?.1,
                    backend,
                )?;
                let vp = if use_k_eq_v || !gguf.contains(&format!("blk.{i}.attn_v.weight")) {
                    None
                } else {
                    Some(load_wm(&format!("blk.{i}.attn_v.weight"))?)
                };
                (Some(kp), Some(kn), vp, None)
            };

            let self_attn = TextAttention {
                is_sliding,
                head_dim,
                num_heads: config.num_attention_heads,
                num_kv_heads,
                use_k_eq_v: k_proj.is_some() && v_proj.is_none(),
                kv_source_layer,
                q_proj,
                q_norm,
                k_proj,
                k_norm,
                v_proj,
                o_proj,
            };

            let mlp = TextMlp {
                gate_proj: load_wm(&format!("blk.{i}.ffn_gate.weight"))?,
                up_proj: load_wm(&format!("blk.{i}.ffn_up.weight"))?,
                down_proj: load_wm(&format!("blk.{i}.ffn_down.weight"))?,
            };

            let moe = if config.enable_moe_block {
                let router_proj = load_wm(&format!("blk.{i}.ffn_gate_inp.weight"))?;
                let router_scale = GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.ffn_gate_inp.scale"))?.1,
                    backend,
                )?;
                let per_expert_scale = GpuNorm::new(
                    if gguf.contains(&format!("blk.{i}.ffn_down_exps.scale")) {
                        gguf.load_f32(&format!("blk.{i}.ffn_down_exps.scale"))?.1
                    } else {
                        vec![1.0f32; config.num_experts]
                    },
                    backend,
                )?;

                let gate_up_exps = if gguf.contains(&format!("blk.{i}.ffn_gate_up_exps.weight")) {
                    let (info, raw) =
                        gguf.tensor_raw(&format!("blk.{i}.ffn_gate_up_exps.weight"))?;
                    WeightMatrix::from_quantized_packed_slices(
                        config.num_experts,
                        info.dims[1],
                        info.dims[0],
                        info.ggml_type,
                        raw,
                        backend,
                    )?
                } else {
                    let (gi, graw) = gguf.tensor_raw(&format!("blk.{i}.ffn_gate_exps.weight"))?;
                    let (ui, uraw) = gguf.tensor_raw(&format!("blk.{i}.ffn_up_exps.weight"))?;
                    let rows = gi.dims[1];
                    let cols = gi.dims[0];
                    if gi.ggml_type == ui.ggml_type {
                        let exp_bytes = rows * gi.ggml_type.row_bytes(cols);
                        let mut packed = Vec::with_capacity(exp_bytes * 2 * config.num_experts);
                        for e in 0..config.num_experts {
                            packed.extend_from_slice(&graw[e * exp_bytes..(e + 1) * exp_bytes]);
                            packed.extend_from_slice(&uraw[e * exp_bytes..(e + 1) * exp_bytes]);
                        }
                        WeightMatrix::from_quantized_packed_slices(
                            config.num_experts,
                            rows * 2,
                            cols,
                            gi.ggml_type,
                            &packed,
                            backend,
                        )?
                    } else {
                        let g = gguf.load_f32(&format!("blk.{i}.ffn_gate_exps.weight"))?.1;
                        let u = gguf.load_f32(&format!("blk.{i}.ffn_up_exps.weight"))?.1;
                        let stride = rows * cols;
                        let mut exps = Vec::with_capacity(config.num_experts);
                        for e in 0..config.num_experts {
                            let mut combined = Vec::with_capacity(stride * 2);
                            combined.extend_from_slice(&g[e * stride..(e + 1) * stride]);
                            combined.extend_from_slice(&u[e * stride..(e + 1) * stride]);
                            exps.push(WeightMatrix::new(rows * 2, cols, combined, backend)?);
                        }
                        exps
                    }
                };

                let (di, draw) = gguf.tensor_raw(&format!("blk.{i}.ffn_down_exps.weight"))?;
                let down_exps = WeightMatrix::from_quantized_packed_slices(
                    config.num_experts,
                    di.dims[1],
                    di.dims[0],
                    di.ggml_type,
                    draw,
                    backend,
                )?;

                Some(TextMoE {
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    gate_up_exps,
                    down_exps,
                    num_experts: config.num_experts,
                    top_k: config.top_k_experts,
                    moe_inter: config.moe_intermediate_size,
                    pre_ff_norm_2: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.pre_ffw_norm_2.weight"))?.1,
                        backend,
                    )?,
                    post_ff_norm_1: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_ffw_norm_1.weight"))?.1,
                        backend,
                    )?,
                    post_ff_norm_2: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_ffw_norm_2.weight"))?.1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let ple = if config.hidden_size_per_layer_input > 0 {
                Some(PerLayerInputBlock {
                    gate: load_wm(&format!("blk.{i}.inp_gate.weight"))?,
                    proj: load_wm(&format!("blk.{i}.proj.weight"))?,
                    post_norm: GpuNorm::new(
                        gguf.load_f32(&format!("blk.{i}.post_norm.weight"))?.1,
                        backend,
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = gguf
                .load_scalar_f32(&format!("blk.{i}.layer_output_scale.weight"))
                .unwrap_or(1.0);

            layers.push(DecoderLayer {
                input_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.attn_norm.weight"))?.1,
                    backend,
                )?,
                post_attention_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_attention_norm.weight"))?
                        .1,
                    backend,
                )?,
                pre_feedforward_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.ffn_norm.weight"))?.1,
                    backend,
                )?,
                post_feedforward_layernorm: GpuNorm::new(
                    gguf.load_f32(&format!("blk.{i}.post_ffw_norm.weight"))?.1,
                    backend,
                )?,
                self_attn,
                mlp,
                moe,
                ple,
                layer_scalar,
            });
        }

        let norm = GpuNorm::new(gguf.load_f32("output_norm.weight")?.1, backend)?;
        let sliding_inv_freq = GpuNorm::new(
            compute_inv_freq(config.head_dim, &config.sliding_rope),
            backend,
        )?;

        // If GGUF stores `rope_freqs.weight`, apply its exact frequency divisors (matches llama.cpp)
        let full_inv_freq_vec = if gguf.contains("rope_freqs.weight") {
            let (_, rf) = gguf.load_f32("rope_freqs.weight")?;
            let base = config.full_rope.rope_theta;
            let dim = config.global_head_dim;
            rf.iter()
                .enumerate()
                .map(|(i, &div)| {
                    if div > 1e10 || !div.is_finite() || div == 0.0 {
                        0.0
                    } else {
                        ((1.0 / base.powf((2 * i) as f64 / dim as f64)) / div as f64) as f32
                    }
                })
                .collect()
        } else {
            compute_inv_freq(config.global_head_dim, &config.full_rope)
        };
        let full_inv_freq = GpuNorm::new(full_inv_freq_vec, backend)?;

        Ok(Self {
            config,
            embed_tokens,
            ple_weights,
            layers,
            norm,
            sliding_inv_freq,
            full_inv_freq,
        })
    }

    /// Look up scaled word embeddings: `embed_tokens[id] * sqrt(hidden_size)`.
    pub fn embed_ids(&self, input_ids: &[u32]) -> Vec<f32> {
        let hidden = self.config.hidden_size;
        let scale = (hidden as f32).sqrt();
        let mut out = vec![0.0f32; input_ids.len() * hidden];
        for (t, &id) in input_ids.iter().enumerate() {
            let idx = (id as usize).min(self.config.vocab_size - 1);
            let dst = &mut out[t * hidden..(t + 1) * hidden];
            self.embed_tokens.lookup_scaled(idx, scale, dst);
        }
        out
    }

    /// Compute token-identity PLE from `llm_input_ids` (where multimodal tokens are already replaced with `pad_token_id`).
    pub fn get_per_layer_inputs(&self, llm_input_ids: &[u32]) -> Option<Vec<f32>> {
        let ple_w = self.ple_weights.as_ref()?;
        let emb_tbl = ple_w.embed_tokens_per_layer.as_ref()?;
        let num_layers = self.config.num_hidden_layers;
        let ple_dim = self.config.hidden_size_per_layer_input;
        let packed_dim = num_layers * ple_dim;
        let scale = (ple_dim as f32).sqrt();

        let mut out = vec![0.0f32; llm_input_ids.len() * packed_dim];
        for (t, &id) in llm_input_ids.iter().enumerate() {
            let idx = (id as usize).min(self.config.vocab_size_per_layer_input - 1);
            let dst = &mut out[t * packed_dim..(t + 1) * packed_dim];
            emb_tbl.lookup_scaled(idx, scale, dst);
        }
        Some(out)
    }

    /// Forward pass through the text decoder stack.
    ///
    /// - `inputs_embeds`: `[seq_len, hidden_size]`
    /// - `token_ple`: optional `[seq_len, num_layers * ple_dim]` from `get_per_layer_inputs`
    /// - `vision_block_ids`: optional `[seq_len]` where `>= 0` indicates contiguous vision block ID (for bidirectional vision attention in sliding layers)
    pub fn forward(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        backend: &Backend,
    ) -> Vec<f32> {
        if let Backend::Cuda(cu) = backend {
            match self.forward_cuda_hidden(
                inputs_embeds,
                token_ple,
                vision_block_ids,
                seq_len,
                cache,
                cu,
            ) {
                Ok(out) => return out,
                Err(e) => {
                    if cache.seq_len > 0 {
                        panic!(
                            "CUDA text_decoder failed with active GPU KV cache (seq_len={}): {e}",
                            cache.seq_len
                        );
                    }
                    eprintln!("[CUDA fallback text_decoder]: {e}");
                }
            }
        }
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let past_len = cache.seq_len;
        let is_silu = cfg.hidden_activation == "silu";

        // Project and combine PLE if enabled
        let projected_ple: Option<Vec<f32>> = self.ple_weights.as_ref().map(|ple_w| {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let num_layers = cfg.num_hidden_layers;
            let mut proj = backend.linear(
                inputs_embeds,
                &ple_w.per_layer_model_projection,
                None,
                seq_len,
            );
            let proj_scale = (hidden as f32).powf(-0.5);
            for v in &mut proj {
                *v *= proj_scale;
            }
            let normed = backend.rmsnorm(
                &proj,
                Some(ple_w.per_layer_projection_norm.as_slice()),
                seq_len * num_layers,
                ple_dim,
                eps,
            );
            if let Some(t_ple) = token_ple {
                let comb_scale = 2.0f32.powf(-0.5);
                normed
                    .iter()
                    .zip(t_ple.iter())
                    .map(|(&a, &b)| (a + b) * comb_scale)
                    .collect()
            } else {
                normed
            }
        });

        // Precompute RoPE cos/sin for positions [past_len .. past_len + seq_len]
        let (sliding_cos, sliding_sin) = compute_rope_cos_sin(
            past_len,
            seq_len,
            cfg.head_dim,
            self.sliding_inv_freq.as_slice(),
        );
        let (full_cos, full_sin) = compute_rope_cos_sin(
            past_len,
            seq_len,
            cfg.global_head_dim,
            self.full_inv_freq.as_slice(),
        );

        let mut hidden_states = inputs_embeds.to_vec();
        let ple_dim = cfg.hidden_size_per_layer_input;
        let num_layers = cfg.num_hidden_layers;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden_states.clone();
            let normed = backend.rmsnorm(
                &hidden_states,
                Some(layer.input_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );

            let (cos, sin) = if layer.self_attn.is_sliding {
                (&sliding_cos, &sliding_sin)
            } else {
                (&full_cos, &full_sin)
            };

            let attn_out = self.run_attention(
                &layer.self_attn,
                layer_idx,
                &normed,
                cos,
                sin,
                seq_len,
                past_len,
                vision_block_ids,
                cache,
                backend,
            );
            let attn_normed = backend.rmsnorm(
                &attn_out,
                Some(layer.post_attention_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + attn_normed[i];
            }

            // MLP (+ optional MoE in parallel)
            let residual = hidden_states.clone();
            let mlp_in = backend.rmsnorm(
                &hidden_states,
                Some(layer.pre_feedforward_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            let mut ff_out = backend.mlp_geglu(
                &mlp_in,
                &layer.mlp.gate_proj,
                &layer.mlp.up_proj,
                &layer.mlp.down_proj,
                seq_len,
                is_silu,
            );

            if let Some(moe) = &layer.moe {
                let h1 = backend.rmsnorm(
                    &ff_out,
                    Some(moe.post_ff_norm_1.as_slice()),
                    seq_len,
                    hidden,
                    eps,
                );
                let h2_raw = self.run_moe(moe, &residual, seq_len, hidden, eps, is_silu, backend);
                let h2 = backend.rmsnorm(
                    &h2_raw,
                    Some(moe.post_ff_norm_2.as_slice()),
                    seq_len,
                    hidden,
                    eps,
                );
                ff_out = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            }

            let ff_normed = backend.rmsnorm(
                &ff_out,
                Some(layer.post_feedforward_layernorm.as_slice()),
                seq_len,
                hidden,
                eps,
            );
            for i in 0..hidden_states.len() {
                hidden_states[i] = residual[i] + ff_normed[i];
            }

            // Per-layer input residual
            if let (Some(ple_blk), Some(all_ple)) = (&layer.ple, &projected_ple) {
                let residual = hidden_states.clone();
                let mut g = backend.linear(&hidden_states, &ple_blk.gate, None, seq_len);
                for t in 0..seq_len {
                    let ple_off = (t * num_layers + layer_idx) * ple_dim;
                    let g_off = t * ple_dim;
                    for d in 0..ple_dim {
                        let act = if is_silu {
                            silu(g[g_off + d])
                        } else {
                            gelu_pytorch_tanh(g[g_off + d])
                        };
                        g[g_off + d] = act * all_ple[ple_off + d];
                    }
                }
                let p = backend.linear(&g, &ple_blk.proj, None, seq_len);
                let p_normed =
                    backend.rmsnorm(&p, Some(ple_blk.post_norm.as_slice()), seq_len, hidden, eps);
                for i in 0..hidden_states.len() {
                    hidden_states[i] = residual[i] + p_normed[i];
                }
            }

            // Layer scalar
            if layer.layer_scalar != 1.0 {
                for v in &mut hidden_states {
                    *v *= layer.layer_scalar;
                }
            }
        }

        cache.seq_len += seq_len;
        backend.rmsnorm(
            &hidden_states,
            Some(self.norm.as_slice()),
            seq_len,
            hidden,
            eps,
        )
    }

    /// Pre-allocate all CUDA scratch slots and non-shared KV buffers before launching kernels
    /// (required for zero-allocation CUDA Graph capture and replay).
    /// Returns `(scratch_ptrs, any_kv_reallocated)`.
    #[allow(clippy::too_many_arguments)]
    fn prepare_cuda_core_ptrs(
        &self,
        sess: &mut CudaSession<'_>,
        seq_len: usize,
        past_len: usize,
        has_token_ple: bool,
        vis_bids_len: Option<usize>,
        cache: &mut KvCache,
    ) -> Result<(CudaCorePtrs, bool)> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q_dim = self
            .layers
            .iter()
            .map(|l| l.self_attn.q_proj.out_features)
            .max()
            .unwrap_or(cfg.num_attention_heads * max_hd);
        let max_kv_dim = self
            .layers
            .iter()
            .filter_map(|l| l.self_attn.k_proj.as_ref().map(|k| k.out_features))
            .max()
            .unwrap_or(
                cfg.num_key_value_heads.max(
                    cfg.num_global_key_value_heads
                        .unwrap_or(cfg.num_key_value_heads),
                ) * max_hd,
            );
        // E2B uses double-wide MLPs (2 * intermediate_size) on KV-shared layers,
        // so always size MLP scratch buffers from the actual maximum layer width.
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.mlp.gate_proj.out_features.max(l.mlp.up_proj.out_features))
            .max()
            .unwrap_or(cfg.intermediate_size);
        let moe_act_len = if cfg.enable_moe_block {
            cfg.top_k_experts * cfg.moe_intermediate_size
        } else {
            0
        };
        let max_act = max_inter.max(moe_act_len).max(ple_dim);

        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * hidden * 4)?;
        let normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * hidden * 4)?;
        let tmp_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * hidden.max(max_inter) * 4)?;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * max_q_dim * 4)?;
        let k_ptr = sess.ensure_slot(SCRATCH_K, seq_len * max_kv_dim * 4)?;
        let v_ptr = sess.ensure_slot(SCRATCH_V, seq_len * max_kv_dim * 4)?;
        let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * max_q_dim * 4)?;
        let mlp_act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * max_act * 4)?;
        let mlp_up_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * max_inter.max(1) * 4)?;
        let ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * hidden * 4)?;
        // Pre-allocate Q8_1 activation scratch for zero-allocation CUDA Graph capture/replay
        let max_q8_k = hidden
            .max(max_inter)
            .max(max_q_dim)
            .max(moe_act_len)
            .max(ple_dim);
        let _ = sess.ensure_slot(SCRATCH_XQ8, max_q8_k.div_ceil(32) * 40)?;

        let (moe_h1_ptr, moe_x2_ptr, moe_scores_ptr, moe_ids_ptr, moe_wts_ptr) =
            if cfg.enable_moe_block {
                let h1 = sess.ensure_slot(SCRATCH_MOE_H1, seq_len * hidden * 4)?;
                let x2 = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * hidden * 4)?;
                let sc = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * cfg.num_experts * 4)?;
                let ids_bytes = seq_len * cfg.top_k_experts * 4;
                let meta = sess.ensure_slot(SCRATCH_MOE_META, (ids_bytes * 2).max(64))?;
                (h1, x2, sc, meta, meta + ids_bytes as u64)
            } else {
                (0, 0, 0, 0, 0)
            };

        let (ple_all_ptr, ple_tok_ptr) = if self.ple_weights.is_some() {
            let ple_len = seq_len * num_layers * ple_dim;
            let all_p = sess.ensure_slot(SCRATCH_PLE_ALL, ple_len * 4)?;
            let tok_p = if has_token_ple {
                Some(sess.ensure_slot(SCRATCH_PLE_TOK, ple_len * 4)?)
            } else {
                None
            };
            (Some(all_p), tok_p)
        } else {
            (None, None)
        };

        let vis_bids_ptr = if let Some(n) = vis_bids_len {
            Some(sess.ensure_slot(SCRATCH_VIS_BIDS, n * 4)?)
        } else {
            None
        };

        // Pre-allocate all non-shared F16 KV buffers:
        // - Sliding-window layers: fixed-size circular ring buffer (`ring_cap` slots, O(1) VRAM!)
        // - Full-attention layers: linear growth in 512-token steps
        let mut any_kv_realloc = false;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.self_attn.kv_source_layer.is_none() {
                let kv = cache.layers[layer_idx].as_mut().unwrap();
                let kv_dim = layer.self_attn.num_kv_heads * layer.self_attn.head_dim;
                let (old_bytes, need_bytes, min_bytes) = if kv.ring_cap > 0 {
                    if past_len == 0 && seq_len > kv.ring_cap.saturating_sub(kv.sliding_window) {
                        kv.ring_cap = kv.sliding_window + seq_len;
                    }
                    let ring_bytes = kv.ring_cap * kv_dim * 2;
                    (0, ring_bytes, ring_bytes)
                } else {
                    (
                        past_len * kv_dim * 2,
                        (past_len + seq_len) * kv_dim * 2,
                        512 * kv_dim * 2,
                    )
                };
                let (_, rk) =
                    sess.ensure_kv_buf(&mut kv.gpu_k, old_bytes, need_bytes, min_bytes)?;
                let (_, rv) =
                    sess.ensure_kv_buf(&mut kv.gpu_v, old_bytes, need_bytes, min_bytes)?;
                any_kv_realloc |= rk || rv;
            }
        }

        Ok((
            CudaCorePtrs {
                h_ptr,
                normed_ptr,
                tmp_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                attn_out_ptr,
                mlp_act_ptr,
                mlp_up_ptr,
                ff_out_ptr,
                moe_h1_ptr,
                moe_x2_ptr,
                moe_scores_ptr,
                moe_ids_ptr,
                moe_wts_ptr,
                ple_all_ptr,
                ple_tok_ptr,
                vis_bids_ptr,
            },
            any_kv_realloc,
        ))
    }

    /// Launch only GPU kernels for the full text decoder stack (zero allocations, zero HtoD/DtoH,
    /// zero host syncs) — safe for both direct execution and CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_core_launch(
        &self,
        sess: &mut CudaSession<'_>,
        ptrs: &CudaCorePtrs,
        seq_len: usize,
        past_len: usize,
        d_pos_ptr: Option<CUdeviceptr>,
        cache: &KvCache,
    ) -> Result<CUdeviceptr> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let is_silu = cfg.hidden_activation == "silu";
        let num_layers = cfg.num_hidden_layers;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let total_kv = past_len + seq_len;

        // Optional PLE projection completely on GPU
        if let (Some(ple_w), Some(all_p)) = (&self.ple_weights, ptrs.ple_all_ptr) {
            let ple_len = seq_len * num_layers * ple_dim;
            let proj_desc = ple_w
                .per_layer_model_projection
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA PLE proj weight".into()))?;
            sess.linear(ptrs.h_ptr, proj_desc, all_p, seq_len)?;
            sess.scale_inplace(all_p, (hidden as f32).powf(-0.5), ple_len)?;
            sess.rmsnorm(
                all_p,
                ple_w.per_layer_projection_norm.cuda_ptr(),
                all_p,
                seq_len * num_layers,
                ple_dim,
                eps,
            )?;
            if let Some(tok_p) = ptrs.ple_tok_ptr {
                sess.ple_combine(all_p, tok_p, all_p, ple_len, 2.0f32.powf(-0.5))?;
            }
        }

        let sliding_freq_ptr = self
            .sliding_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA sliding_inv_freq".into()))?;
        let full_freq_ptr = self
            .full_inv_freq
            .cuda_ptr()
            .ok_or_else(|| Error::Backend("missing CUDA full_inv_freq".into()))?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            sess.rmsnorm(
                ptrs.h_ptr,
                layer.input_layernorm.cuda_ptr(),
                ptrs.normed_ptr,
                seq_len,
                hidden,
                eps,
            )?;

            // 2. Self-Attention
            let attn = &layer.self_attn;
            let hd = attn.head_dim;
            let nh = attn.num_heads;
            let nkvh = attn.num_kv_heads;
            let inv_freq_ptr = if attn.is_sliding {
                sliding_freq_ptr
            } else {
                full_freq_ptr
            };

            let q_desc = attn
                .q_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA q_proj".into()))?;
            sess.linear(ptrs.normed_ptr, q_desc, ptrs.q_ptr, seq_len)?;
            // Fused Q RMSNorm + RoPE (in-place on q_ptr, F32)
            sess.rmsnorm_rope_kv(
                ptrs.q_ptr,
                attn.q_norm.cuda_ptr(),
                Some(inv_freq_ptr),
                ptrs.q_ptr,
                seq_len,
                past_len,
                d_pos_ptr,
                nh,
                hd,
                eps,
                false,
                false,
                0,
            )?;

            let kv_layer_idx = match attn.kv_source_layer {
                Some(src) => src,
                None => {
                    let kv = cache.layers[layer_idx].as_ref().unwrap();
                    let kv_ring_cap = kv.ring_cap;
                    let dst_k = kv
                        .gpu_k
                        .as_ref()
                        .ok_or_else(|| Error::Backend("missing CUDA KV cache K buffer".into()))?
                        .ptr();
                    let dst_v = kv
                        .gpu_v
                        .as_ref()
                        .ok_or_else(|| Error::Backend("missing CUDA KV cache V buffer".into()))?
                        .ptr();

                    let k_desc = attn
                        .k_proj
                        .as_ref()
                        .and_then(|w| w.cuda_desc())
                        .ok_or_else(|| Error::Backend("missing CUDA k_proj".into()))?;
                    sess.linear(ptrs.normed_ptr, k_desc, ptrs.k_ptr, seq_len)?;

                    if attn.use_k_eq_v {
                        // Fused V RMSNorm written directly to F16 KV cache at position (reads raw k_ptr)
                        sess.rmsnorm_rope_kv(
                            ptrs.k_ptr,
                            None,
                            None,
                            dst_v,
                            seq_len,
                            past_len,
                            d_pos_ptr,
                            nkvh,
                            hd,
                            eps,
                            true,
                            true,
                            kv_ring_cap,
                        )?;
                    } else {
                        let v_desc = attn
                            .v_proj
                            .as_ref()
                            .and_then(|w| w.cuda_desc())
                            .ok_or_else(|| Error::Backend("missing CUDA v_proj".into()))?;
                        sess.linear(ptrs.normed_ptr, v_desc, ptrs.v_ptr, seq_len)?;
                        sess.rmsnorm_rope_kv(
                            ptrs.v_ptr,
                            None,
                            None,
                            dst_v,
                            seq_len,
                            past_len,
                            d_pos_ptr,
                            nkvh,
                            hd,
                            eps,
                            true,
                            true,
                            kv_ring_cap,
                        )?;
                    }

                    // Fused K RMSNorm + RoPE written directly to F16 KV cache at position (zero DtoD!)
                    let kn_ptr = attn.k_norm.as_ref().and_then(|n| n.cuda_ptr());
                    sess.rmsnorm_rope_kv(
                        ptrs.k_ptr,
                        kn_ptr,
                        Some(inv_freq_ptr),
                        dst_k,
                        seq_len,
                        past_len,
                        d_pos_ptr,
                        nkvh,
                        hd,
                        eps,
                        true,
                        true,
                        kv_ring_cap,
                    )?;
                    layer_idx
                }
            };

            let kv_src = cache.layers[kv_layer_idx].as_ref().unwrap();
            let src_k_ptr = kv_src
                .gpu_k
                .as_ref()
                .ok_or_else(|| Error::Backend("missing CUDA KV cache K buffer".into()))?
                .ptr();
            let src_v_ptr = kv_src
                .gpu_v
                .as_ref()
                .ok_or_else(|| Error::Backend("missing CUDA KV cache V buffer".into()))?
                .ptr();
            let sliding_win = if attn.is_sliding {
                // EmbeddingGemma 2 uses an inclusive symmetric radius `|q - k| <= sliding_window`,
                // whereas our attention kernel checks `|q - k| < sliding_win`.
                if cfg.is_bidirectional_encoder {
                    Some(cfg.sliding_window + 1)
                } else {
                    Some(cfg.sliding_window)
                }
            } else {
                None
            };
            let use_vis_bidir = if cfg.is_bidirectional_encoder {
                ptrs.vis_bids_ptr.is_some()
            } else {
                attn.is_sliding
                    && cfg.use_bidirectional_attention.as_deref() == Some("vision")
                    && past_len == 0
                    && ptrs.vis_bids_ptr.is_some()
            };

            sess.gqa_attention_pos(
                ptrs.q_ptr,
                src_k_ptr,
                src_v_ptr,
                if use_vis_bidir {
                    ptrs.vis_bids_ptr
                } else {
                    None
                },
                ptrs.attn_out_ptr,
                seq_len,
                past_len,
                total_kv,
                d_pos_ptr,
                nh,
                nkvh,
                hd,
                sliding_win,
                true,
                kv_src.ring_cap,
            )?;

            let o_desc = attn
                .o_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA o_proj".into()))?;
            sess.linear(ptrs.attn_out_ptr, o_desc, ptrs.tmp_ptr, seq_len)?;
            // Fused post-attention RMSNorm + residual add
            sess.rmsnorm_residual_add(
                ptrs.tmp_ptr,
                layer.post_attention_layernorm.cuda_ptr(),
                ptrs.h_ptr,
                seq_len,
                hidden,
                eps,
                1.0,
            )?;

            // 3. Dense MLP (+ Optional Parallel MoE)
            sess.rmsnorm(
                ptrs.h_ptr,
                layer.pre_feedforward_layernorm.cuda_ptr(),
                ptrs.normed_ptr,
                seq_len,
                hidden,
                eps,
            )?;
            let gd = layer
                .mlp
                .gate_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.gate_proj".into()))?;
            let ud = layer
                .mlp
                .up_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.up_proj".into()))?;
            let dd = layer
                .mlp
                .down_proj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("missing CUDA mlp.down_proj".into()))?;
            if gd.quant == ud.quant {
                sess.mlp_gate_up_geglu(
                    ptrs.normed_ptr,
                    gd,
                    ud,
                    ptrs.mlp_act_ptr,
                    seq_len,
                    is_silu,
                )?;
            } else {
                sess.linear(ptrs.normed_ptr, gd, ptrs.mlp_act_ptr, seq_len)?;
                sess.linear(ptrs.normed_ptr, ud, ptrs.mlp_up_ptr, seq_len)?;
                sess.geglu(
                    ptrs.mlp_act_ptr,
                    ptrs.mlp_up_ptr,
                    ptrs.mlp_act_ptr,
                    seq_len * gd.out_features,
                    is_silu,
                )?;
            }
            sess.linear(ptrs.mlp_act_ptr, dd, ptrs.ff_out_ptr, seq_len)?;

            let ff_src_ptr = if let Some(moe) = &layer.moe {
                // Branch 1: post-norm dense MLP
                sess.rmsnorm(
                    ptrs.ff_out_ptr,
                    moe.post_ff_norm_1.cuda_ptr(),
                    ptrs.moe_h1_ptr,
                    seq_len,
                    hidden,
                    eps,
                )?;

                // Branch 2: MoE router + top-K experts completely on GPU
                sess.rmsnorm(ptrs.h_ptr, None, ptrs.normed_ptr, seq_len, hidden, eps)?;
                let rs_ptr = moe
                    .router_scale
                    .cuda_ptr()
                    .ok_or_else(|| Error::Backend("missing CUDA router_scale".into()))?;
                sess.moe_router_scale(
                    ptrs.normed_ptr,
                    rs_ptr,
                    ptrs.normed_ptr,
                    seq_len,
                    hidden,
                    (hidden as f32).powf(-0.5),
                )?;
                let rp_desc = moe
                    .router_proj
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA router_proj".into()))?;
                sess.linear(ptrs.normed_ptr, rp_desc, ptrs.moe_scores_ptr, seq_len)?;
                let pes_ptr = moe
                    .per_expert_scale
                    .cuda_ptr()
                    .ok_or_else(|| Error::Backend("missing CUDA per_expert_scale".into()))?;
                sess.moe_topk_softmax(
                    ptrs.moe_scores_ptr,
                    pes_ptr,
                    ptrs.moe_ids_ptr,
                    ptrs.moe_wts_ptr,
                    seq_len,
                    moe.num_experts,
                    moe.top_k,
                )?;

                sess.rmsnorm(
                    ptrs.h_ptr,
                    moe.pre_ff_norm_2.cuda_ptr(),
                    ptrs.moe_x2_ptr,
                    seq_len,
                    hidden,
                    eps,
                )?;
                let (gu_buf, gu_qt, gu_rb, gu_stride) =
                    WeightMatrix::cuda_packed_moe_slices(&moe.gate_up_exps)
                        .ok_or_else(|| Error::Backend("missing CUDA packed gate_up_exps".into()))?;
                let (dn_buf, dn_qt, dn_rb, dn_stride) =
                    WeightMatrix::cuda_packed_moe_slices(&moe.down_exps)
                        .ok_or_else(|| Error::Backend("missing CUDA packed down_exps".into()))?;
                sess.moe_experts_batched(
                    ptrs.moe_x2_ptr,
                    gu_buf,
                    gu_qt,
                    gu_rb,
                    gu_stride,
                    dn_buf,
                    dn_qt,
                    dn_rb,
                    dn_stride,
                    ptrs.moe_ids_ptr,
                    ptrs.moe_wts_ptr,
                    ptrs.mlp_act_ptr,
                    ptrs.tmp_ptr,
                    seq_len,
                    moe.top_k,
                    hidden,
                    moe.moe_inter,
                    is_silu,
                )?;
                // Fused post_ff_norm_2 + add into moe_h1_ptr
                sess.rmsnorm_residual_add(
                    ptrs.tmp_ptr,
                    moe.post_ff_norm_2.cuda_ptr(),
                    ptrs.moe_h1_ptr,
                    seq_len,
                    hidden,
                    eps,
                    1.0,
                )?;
                ptrs.moe_h1_ptr
            } else {
                ptrs.ff_out_ptr
            };

            // Fused post-FFN RMSNorm + residual add (+ layer_scalar when no PLE block)
            let ff_scale = if layer.ple.is_none() {
                layer.layer_scalar
            } else {
                1.0
            };
            sess.rmsnorm_residual_add(
                ff_src_ptr,
                layer.post_feedforward_layernorm.cuda_ptr(),
                ptrs.h_ptr,
                seq_len,
                hidden,
                eps,
                ff_scale,
            )?;

            // 4. Per-layer input residual (E2B / E4B) + fused layer_scalar
            if let (Some(ple_blk), Some(all_p)) = (&layer.ple, ptrs.ple_all_ptr) {
                let pg_desc = ple_blk
                    .gate
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA ple.gate".into()))?;
                let pp_desc = ple_blk
                    .proj
                    .cuda_desc()
                    .ok_or_else(|| Error::Backend("missing CUDA ple.proj".into()))?;
                sess.linear(ptrs.h_ptr, pg_desc, ptrs.mlp_act_ptr, seq_len)?;
                sess.ple_gate_act_mul(
                    ptrs.mlp_act_ptr,
                    all_p,
                    ptrs.mlp_act_ptr,
                    seq_len,
                    num_layers,
                    layer_idx,
                    ple_dim,
                    is_silu,
                )?;
                sess.linear(ptrs.mlp_act_ptr, pp_desc, ptrs.tmp_ptr, seq_len)?;
                sess.rmsnorm_residual_add(
                    ptrs.tmp_ptr,
                    ple_blk.post_norm.cuda_ptr(),
                    ptrs.h_ptr,
                    seq_len,
                    hidden,
                    eps,
                    layer.layer_scalar,
                )?;
            }
        }

        sess.rmsnorm(
            ptrs.h_ptr,
            self.norm.cuda_ptr(),
            ptrs.h_ptr,
            seq_len,
            hidden,
            eps,
        )?;
        Ok(ptrs.h_ptr)
    }

    /// Execute the entire text decoder stack (PLE, all layers, GPU KV cache, MoE, final RMSNorm)
    /// completely inside a single CUDA session with zero host syncs or PCIe bounces.
    /// Returns the device pointer (`SCRATCH_H`) holding `[seq_len, hidden]` post-final-norm states.
    fn forward_cuda_core(
        &self,
        sess: &mut CudaSession<'_>,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<CUdeviceptr> {
        let past_len = cache.seq_len;
        let all_bidir_vec = if self.config.is_bidirectional_encoder {
            Some(vec![0i32; seq_len])
        } else {
            None
        };
        let eff_vis_bids = if self.config.is_bidirectional_encoder {
            all_bidir_vec.as_deref()
        } else {
            vision_block_ids
        };

        let (ptrs, any_kv_realloc) = self.prepare_cuda_core_ptrs(
            sess,
            seq_len,
            past_len,
            token_ple.is_some(),
            eff_vis_bids.map(|b| b.len()),
            cache,
        )?;
        if any_kv_realloc {
            cache.cuda_graph = None;
        }

        sess.htod_f32_pinned(ptrs.h_ptr, inputs_embeds, 0)?;
        if let (Some(t_ple), Some(tok_p)) = (token_ple, ptrs.ple_tok_ptr) {
            sess.htod_f32_pinned(tok_p, t_ple, 1)?;
        }
        if let (Some(bids), Some(vp)) = (eff_vis_bids, ptrs.vis_bids_ptr) {
            sess.htod_i32(vp, bids)?;
        }

        let out_ptr = self.forward_cuda_core_launch(sess, &ptrs, seq_len, past_len, None, cache)?;
        for kv in cache.layers.iter_mut().flatten() {
            kv.seq_len = past_len + seq_len;
        }
        cache.seq_len = past_len + seq_len;
        Ok(out_ptr)
    }

    fn forward_cuda_hidden(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        cu: &CudaBackend,
    ) -> Result<Vec<f32>> {
        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        sess.dtoh_f32(h_ptr, seq_len * self.config.hidden_size)
    }

    /// Prefill-only CUDA pass for intermediate chunks (populates GPU KV cache with zero DtoH copy).
    pub(crate) fn forward_cuda_prefill_only(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        cu: &CudaBackend,
    ) -> Result<()> {
        let mut sess = cu.begin_session()?;
        let _ = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        Ok(())
    }

    /// Full GPU-resident forward pass + `lm_head` + `softcap`, copying only the final
    /// `(logits, hidden)` back to host in a single sync.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_with_lm_head(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        all_logits: bool,
        cu: &CudaBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let out_rows = if all_logits { seq_len } else { 1 };
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let h_slice_ptr = if all_logits {
            h_ptr
        } else {
            h_ptr + ((seq_len - 1) * hidden * 4) as u64
        };
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, out_rows * vocab * 4)?;
        sess.linear(h_slice_ptr, lm_desc, logits_ptr, out_rows)?;
        if let Some(cap) = softcap {
            sess.softcap_inplace(logits_ptr, out_rows * vocab, cap)?;
        }
        let logits = sess.dtoh_f32(logits_ptr, out_rows * vocab)?;
        let h_ret = sess.dtoh_f32(h_slice_ptr, out_rows * hidden)?;
        Ok((logits, h_ret))
    }

    /// Batched greedy verification pass for MTP speculative decoding: runs the decoder, `lm_head`,
    /// and on-GPU `argmax` for all `seq_len` positions, copying back only `seq_len` token IDs
    /// (`seq_len * 4` bytes instead of `seq_len * vocab * 4` bytes) and `[seq_len, hidden]` states.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_greedy_batch_with_hidden(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        cu: &CudaBackend,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;
        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, seq_len)?;

        // `tanh(x / cap) * cap` is strictly monotonic for cap > 0, so argmax is identical without softcap.
        // Launch all `seq_len` argmax kernels asynchronously on the stream, then read back in one batch.
        let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let argmax_tmp_ptr = sess.ensure_slot(SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
        let argmax_out_ptr = sess.ensure_slot(SCRATCH_ARGMAX_OUT, (seq_len * 4).max(16))?;
        for t in 0..seq_len {
            let row_ptr = logits_ptr + (t * vocab * 4) as u64;
            let out_ptr = argmax_out_ptr + (t * 4) as u64;
            sess.argmax_launch_only(row_ptr, vocab, argmax_tmp_ptr, out_ptr)?;
        }
        let tokens = sess.dtoh_u32_vec(argmax_out_ptr, seq_len)?;
        let h_ret = sess.dtoh_f32(h_ptr, seq_len * hidden)?;
        Ok((tokens, h_ret))
    }

    /// Full GPU-resident greedy forward pass: executes all layers, GPU KV cache, `lm_head`,
    /// `softcap`, and two-stage on-GPU `argmax` — copying only **4 bytes** (`u32`) back to host!
    /// For steady-state `seq_len == 1` decoding, captures the entire decode step into a reusable
    /// CUDA Graph (`cuGraphLaunch`) to eliminate CPU kernel-launch latency.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cuda_greedy(
        &self,
        inputs_embeds: &[f32],
        token_ple: Option<&[f32]>,
        vision_block_ids: Option<&[i32]>,
        seq_len: usize,
        cache: &mut KvCache,
        lm_head: &WeightMatrix,
        softcap: Option<f32>,
        cu: &CudaBackend,
    ) -> Result<u32> {
        let hidden = self.config.hidden_size;
        let vocab = lm_head.out_features;
        let lm_desc = lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("missing CUDA lm_head".into()))?;

        let mut sess = cu.begin_session()?;

        // Steady-state single-token decode: capture & replay the entire step as a CUDA Graph!
        if seq_len == 1
            && vision_block_ids.is_none()
            && !self.config.is_bidirectional_encoder
            && cu.supports_graphs()
        {
            let past_len = cache.seq_len;
            let (ptrs, any_kv_realloc) = self.prepare_cuda_core_ptrs(
                &mut sess,
                1,
                past_len,
                token_ple.is_some(),
                None,
                cache,
            )?;
            let step_pos_ptr = sess.ensure_slot(SCRATCH_STEP_POS, 16)?;
            let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
            let argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
            let argmax_tmp_ptr = sess.ensure_slot(SCRATCH_ARGMAX_TMP, argmax_blocks * 8)?;
            let argmax_out_ptr = sess.ensure_slot(SCRATCH_ARGMAX_OUT, 16)?;
            // Ensure SCRATCH_XQ8 also covers lm_head's input dimension before stream capture.
            let _ = sess.ensure_slot(SCRATCH_XQ8, lm_desc.in_features.div_ceil(32) * 40)?;

            let scratch_gen = sess.scratch_generation();
            if any_kv_realloc
                || cache
                    .cuda_graph
                    .as_ref()
                    .is_some_and(|(_, gen)| *gen != scratch_gen)
            {
                cache.cuda_graph = None;
            }

            // Upload only this token's embedding, optional PLE, and 4-byte position scalar via pinned DMA
            sess.htod_f32_pinned(ptrs.h_ptr, inputs_embeds, 0)?;
            if let (Some(t_ple), Some(tok_p)) = (token_ple, ptrs.ple_tok_ptr) {
                sess.htod_f32_pinned(tok_p, t_ple, 1)?;
            }
            sess.htod_u32_scalar(step_pos_ptr, past_len as u32)?;

            if cache.cuda_graph.is_none() {
                sess.begin_capture()?;
                let cap_res: Result<()> = (|| {
                    let h_ptr = self.forward_cuda_core_launch(
                        &mut sess,
                        &ptrs,
                        1,
                        past_len,
                        Some(step_pos_ptr),
                        cache,
                    )?;
                    sess.linear(h_ptr, lm_desc, logits_ptr, 1)?;
                    // `tanh(x / cap) * cap` is strictly monotonic for cap > 0, so argmax is identical without softcap.
                    let _ = softcap;
                    sess.argmax_launch_only(logits_ptr, vocab, argmax_tmp_ptr, argmax_out_ptr)
                })();
                match cap_res {
                    Ok(()) => {
                        let graph = sess.end_capture_and_instantiate()?;
                        cache.cuda_graph = Some((graph, sess.scratch_generation()));
                    }
                    Err(e) => {
                        let _ = sess.end_capture_and_instantiate();
                        return Err(e);
                    }
                }
            }

            sess.launch_graph(&cache.cuda_graph.as_ref().unwrap().0)?;
            for kv in cache.layers.iter_mut().flatten() {
                kv.seq_len = past_len + 1;
            }
            cache.seq_len = past_len + 1;
            return sess.dtoh_u32_scalar(argmax_out_ptr);
        }

        let h_ptr = self.forward_cuda_core(
            &mut sess,
            inputs_embeds,
            token_ple,
            vision_block_ids,
            seq_len,
            cache,
        )?;
        let last_h_ptr = h_ptr + ((seq_len - 1) * hidden * 4) as u64;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(last_h_ptr, lm_desc, logits_ptr, 1)?;
        let _ = softcap;
        sess.argmax_u32(logits_ptr, vocab)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention(
        &self,
        attn: &TextAttention,
        layer_idx: usize,
        x: &[f32],
        cos: &[f32],
        sin: &[f32],
        seq_len: usize,
        past_len: usize,
        vision_block_ids: Option<&[i32]>,
        cache: &mut KvCache,
        backend: &Backend,
    ) -> Vec<f32> {
        let eps = self.config.rms_norm_eps;
        let head_dim = attn.head_dim;
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;

        let mut q = backend.linear(x, &attn.q_proj, None, seq_len);
        q = backend.rmsnorm(
            &q,
            Some(attn.q_norm.as_slice()),
            seq_len * num_heads,
            head_dim,
            eps,
        );
        apply_rope_inplace(&mut q, cos, sin, seq_len, num_heads, head_dim);

        let kv_layer_idx = match attn.kv_source_layer {
            Some(src) => src,
            None => {
                let k_raw = backend.linear(x, attn.k_proj.as_ref().unwrap(), None, seq_len);
                let v_raw = if attn.use_k_eq_v {
                    k_raw.clone()
                } else {
                    backend.linear(x, attn.v_proj.as_ref().unwrap(), None, seq_len)
                };

                let mut k = backend.rmsnorm(
                    &k_raw,
                    attn.k_norm.as_ref().map(|n| n.as_slice()),
                    seq_len * num_kv_heads,
                    head_dim,
                    eps,
                );
                apply_rope_inplace(&mut k, cos, sin, seq_len, num_kv_heads, head_dim);
                let v = backend.rmsnorm(&v_raw, None, seq_len * num_kv_heads, head_dim, eps);

                cache.layers[layer_idx]
                    .as_mut()
                    .unwrap()
                    .append(&k, &v, seq_len);
                layer_idx
            }
        };

        let kv = cache.layers[kv_layer_idx].as_ref().unwrap();
        let total_kv = kv.seq_len;
        let sliding_window = if attn.is_sliding {
            if self.config.is_bidirectional_encoder {
                Some(self.config.sliding_window + 1)
            } else {
                Some(self.config.sliding_window)
            }
        } else {
            None
        };
        let all_bidir_vec = if self.config.is_bidirectional_encoder {
            Some(vec![0i32; seq_len])
        } else {
            None
        };
        let use_vision_bidir = if self.config.is_bidirectional_encoder {
            true
        } else {
            attn.is_sliding
                && self.config.use_bidirectional_attention.as_deref() == Some("vision")
                && past_len == 0
                && vision_block_ids.is_some()
        };
        let bidir_ids = if self.config.is_bidirectional_encoder {
            all_bidir_vec.as_deref()
        } else if use_vision_bidir {
            vision_block_ids
        } else {
            None
        };

        let num_threads = match backend {
            Backend::Cpu { num_threads } => *num_threads,
            _ => std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        };
        let attn_out = crate::backend::cpu::causal_gqa_attention(
            &q,
            &kv.k,
            &kv.v,
            seq_len,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            bidir_ids,
            kv.ring_cap,
            num_threads,
        );

        backend.linear(&attn_out, &attn.o_proj, None, seq_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe(
        &self,
        moe: &TextMoE,
        residual: &[f32],
        seq_len: usize,
        hidden: usize,
        eps: f32,
        is_silu: bool,
        backend: &Backend,
    ) -> Vec<f32> {
        // 1. Router
        let mut r_in = backend.rmsnorm(residual, None, seq_len, hidden, eps);
        let root_inv = (hidden as f32).powf(-0.5);
        let r_scale = moe.router_scale.as_slice();
        for t in 0..seq_len {
            let row = &mut r_in[t * hidden..(t + 1) * hidden];
            for d in 0..hidden {
                row[d] *= r_scale[d] * root_inv;
            }
        }
        let mut scores = backend.linear(&r_in, &moe.router_proj, None, seq_len);

        // 2. Pre-feedforward layernorm 2 on residual
        let x2 = backend.rmsnorm(
            residual,
            Some(moe.pre_ff_norm_2.as_slice()),
            seq_len,
            hidden,
            eps,
        );

        let mut out = vec![0.0f32; seq_len * hidden];
        let per_exp = moe.per_expert_scale.as_slice();

        for t in 0..seq_len {
            let probs = &mut scores[t * moe.num_experts..(t + 1) * moe.num_experts];
            softmax_inplace(probs);

            // Find top-k experts
            let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(moe.top_k);

            let weight_sum: f32 = indexed.iter().map(|(_, p)| *p).sum();
            let x_tok = &x2[t * hidden..(t + 1) * hidden];
            let exp_ids: Vec<u32> = indexed.iter().map(|&(idx, _)| idx as u32).collect();
            let exp_wts: Vec<f32> = indexed
                .iter()
                .map(|&(idx, p)| (p / weight_sum) * per_exp[idx])
                .collect();
            let tok_out = backend.moe_top_k(
                x_tok,
                &moe.gate_up_exps,
                &moe.down_exps,
                &exp_ids,
                &exp_wts,
                moe.moe_inter,
                is_silu,
            );
            out[t * hidden..(t + 1) * hidden].copy_from_slice(&tok_out);
        }

        out
    }
}

pub(crate) fn compute_inv_freq(head_dim: usize, rope: &RopeParams) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    if rope.rope_type == "proportional" {
        let rope_angles = ((rope.partial_rotary_factor * head_dim as f64) / 2.0) as usize;
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rope_angles.min(half)) {
            let v = 1.0 / rope.rope_theta.powf((2 * i) as f64 / head_dim as f64);
            *slot = (v / rope.factor) as f32;
        }
    } else {
        for (i, slot) in inv_freq.iter_mut().enumerate().take(half) {
            let v = 1.0 / rope.rope_theta.powf((2 * i) as f64 / head_dim as f64);
            *slot = (v / rope.factor) as f32;
        }
    }
    inv_freq
}

pub(crate) fn compute_rope_cos_sin(
    past_len: usize,
    seq_len: usize,
    head_dim: usize,
    inv_freq: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; seq_len * head_dim];
    let mut sin = vec![0.0f32; seq_len * head_dim];
    for t in 0..seq_len {
        let pos = (past_len + t) as f32;
        let base = t * head_dim;
        for i in 0..half {
            let angle = pos * inv_freq[i];
            let (s, c) = angle.sin_cos();
            cos[base + i] = c;
            cos[base + half + i] = c;
            sin[base + i] = s;
            sin[base + half + i] = s;
        }
    }
    (cos, sin)
}

pub(crate) fn apply_rope_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    for t in 0..seq_len {
        let c_base = t * head_dim;
        for h in 0..num_heads {
            let x_base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[x_base + i];
                let x2 = x[x_base + half + i];
                let c1 = cos[c_base + i];
                let s1 = sin[c_base + i];
                let c2 = cos[c_base + half + i];
                let s2 = sin[c_base + half + i];
                x[x_base + i] = x1 * c1 - x2 * s1;
                x[x_base + half + i] = x2 * c2 + x1 * s2;
            }
        }
    }
}
