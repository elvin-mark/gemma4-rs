//! F32 GEMV/GEMM, vector primitives, norms, activations, and GQA/Vision attention.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::avx2::{
    axpy_f32_avx2, axpy_f32_f16_avx2_f16c, axpy_f32_q8_0_avx2_f16c, dequant_f16_slice_avx2_f16c,
    dequant_q8_0_slice_avx2_f16c, dot_f32_avx2, dot_f32_f16_avx2_f16c, dot_f32_q8_0_avx2_f16c,
    matvec_nt_avx2,
};
#[cfg(target_arch = "aarch64")]
use super::neon::{axpy_f32_neon, axpy_f32_q8_0_neon, dot_f32_neon, dot_f32_q8_0_neon};
use super::pool::{parallel_for, SyncMutPtr};
use crate::formats::safetensors::{f16_to_f32, f32_to_f16};

// ============================================================================
// F32 GEMV / GEMM (AVX2+FMA + Persistent ThreadPool)
// ============================================================================

/// Compute `C[m, n] = A[m, k] * B[n, k]^T` (row-major).
pub fn matmul_nt(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let work = m * n * k;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(if m >= 4 { m } else { n })
    } else {
        1
    };

    if threads <= 1 {
        matmul_nt_range(a, b, &mut out, m, n, k, 0, n);
        return out;
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    if m >= threads {
        let num_chunks = (threads * 2).min(m);
        let rows_per_chunk = m.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let row_start = chunk_idx * rows_per_chunk;
            if row_start >= m {
                return;
            }
            let take = rows_per_chunk.min(m - row_start);
            let a_chunk = &a[row_start * k..(row_start + take) * k];
            let ptr = out_ptr;
            // SAFETY: Disjoint row ranges in `out`.
            let out_chunk =
                unsafe { std::slice::from_raw_parts_mut(ptr.0.add(row_start * n), take * n) };
            matmul_nt_range(a_chunk, b, out_chunk, take, n, k, 0, n);
        });
    } else if m == 1 {
        let num_chunks = (threads * 4).min(n.div_ceil(16)).max(threads).min(n);
        let cols_per_chunk = n.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let col_start = chunk_idx * cols_per_chunk;
            if col_start >= n {
                return;
            }
            let take = cols_per_chunk.min(n - col_start);
            let b_chunk = &b[col_start * k..(col_start + take) * k];
            let ptr = out_ptr;
            // SAFETY: Disjoint column ranges in `out`.
            let out_chunk = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(col_start), take) };
            matvec_nt(a, b_chunk, out_chunk, take, k);
        });
    } else {
        // Small m > 1 (e.g. MTP verification m=5): parallelize over columns N so all threads stay busy
        let num_chunks = (threads * 4).min(n.div_ceil(16)).max(threads).min(n);
        let cols_per_chunk = n.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let col_start = chunk_idx * cols_per_chunk;
            if col_start >= n {
                return;
            }
            let col_end = (col_start + cols_per_chunk).min(n);
            let ptr = out_ptr;
            // SAFETY: Disjoint column ranges `[col_start..col_end)` per chunk.
            unsafe {
                for r in 0..m {
                    let a_row = &a[r * k..(r + 1) * k];
                    let out_slice = std::slice::from_raw_parts_mut(
                        ptr.0.add(r * n + col_start),
                        col_end - col_start,
                    );
                    let b_slice = &b[col_start * k..col_end * k];
                    matvec_nt(a_row, b_slice, out_slice, col_end - col_start, k);
                }
            }
        });
    }

    out
}

fn matvec_nt(x: &[f32], w: &[f32], out: &mut [f32], n: usize, k: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA were just verified via runtime detection.
        unsafe {
            matvec_nt_avx2(x, w, out, n, k);
        }
        return;
    }

    for row in 0..n {
        let w_row = &w[row * k..(row + 1) * k];
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += x[i] * w_row[i];
        }
        out[row] = sum;
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_nt_range(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let out_row = &mut out[r * n + col_start..r * n + col_end];
        let b_slice = &b[col_start * k..col_end * k];
        matvec_nt(a_row, b_slice, out_row, col_end - col_start, k);
    }
}

/// Fast SIMD dot product for attention score computation.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked.
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets (Apple Silicon, ARM64 Linux).
        return unsafe { dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Fast SIMD `dst[i] += scale * src[i]` (used in attention value accumulation).
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked.
        unsafe {
            axpy_f32_avx2(dst, src, scale);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe {
            axpy_f32_neon(dst, src, scale);
        }
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

/// Fast SIMD dot product between `f32` query and `f16` (`u16` bits) KV vector.
#[inline]
pub fn dot_f32_f16(a: &[f32], b: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: AVX2 + FMA + F16C checked.
        return unsafe { dot_f32_f16_avx2_f16c(a, b) };
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &h)| x * f16_to_f32(h))
        .sum()
}

/// Fast SIMD `dst[i] += scale * f16_to_f32(src[i])` for F16 KV value accumulation.
#[inline]
pub fn axpy_f32_f16(dst: &mut [f32], src: &[u16], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: AVX2 + FMA + F16C checked.
        unsafe { axpy_f32_f16_avx2_f16c(dst, src, scale) };
        return;
    }
    for (d, &h) in dst.iter_mut().zip(src.iter()) {
        *d += scale * f16_to_f32(h);
    }
}

/// Fast SIMD dot product between `f32` query and standard 34-byte GGML `Q8_0` KV blocks.
#[inline]
pub fn dot_f32_q8_0(a: &[f32], b: &[u8]) -> f32 {
    debug_assert_eq!(a.len() % 32, 0);
    debug_assert_eq!(b.len(), (a.len() / 32) * 34);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: AVX2 + FMA + F16C checked.
        return unsafe { dot_f32_q8_0_avx2_f16c(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        return unsafe { dot_f32_q8_0_neon(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut total = 0.0f32;
        for (x_blk, q_blk) in a
            .as_chunks::<32>()
            .0
            .iter()
            .zip(b.as_chunks::<34>().0.iter())
        {
            let d = f16_to_f32(u16::from_le_bytes([q_blk[0], q_blk[1]]));
            let mut sum = 0.0f32;
            for (&xv, &qb) in x_blk.iter().zip(q_blk[2..].iter()) {
                sum += xv * (qb as i8 as f32);
            }
            total += sum * d;
        }
        total
    }
}

/// Fast SIMD `dst[i] += scale * dequant_q8_0(src)[i]` for Q8_0 KV value accumulation.
#[inline]
pub fn axpy_f32_q8_0(dst: &mut [f32], src: &[u8], scale: f32) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: AVX2 + FMA + F16C checked.
        unsafe { axpy_f32_q8_0_avx2_f16c(dst, src, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe { axpy_f32_q8_0_neon(dst, src, scale) };
        return;
    }
    #[allow(unreachable_code)]
    for (d_blk, q_blk) in dst
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<34>().0.iter())
    {
        let s = scale * f16_to_f32(u16::from_le_bytes([q_blk[0], q_blk[1]]));
        for (dv, &qb) in d_blk.iter_mut().zip(q_blk[2..].iter()) {
            *dv += s * (qb as i8 as f32);
        }
    }
}

/// Quantize `src` (`len % 32 == 0`) into standard 34-byte GGML `Q8_0` blocks in `dst`.
pub fn quantize_row_q8_0_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), (src.len() / 32) * 34);
    for (x_blk, out_blk) in src
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<34>().0.iter_mut())
    {
        let mut amax = 0.0f32;
        for &v in x_blk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let d_bits = f32_to_f16(d).to_le_bytes();
        out_blk[0] = d_bits[0];
        out_blk[1] = d_bits[1];
        for (dst_q, &v) in out_blk[2..].iter_mut().zip(x_blk.iter()) {
            *dst_q = (v * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

#[inline]
fn dequant_f16_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2 + F16C checked.
        unsafe { dequant_f16_slice_avx2_f16c(src, dst) };
        return;
    }
    for (d, &h) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(h);
    }
}

#[inline]
fn dequant_q8_0_slice(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2 + F16C checked.
        unsafe { dequant_q8_0_slice_avx2_f16c(src, dst) };
        return;
    }
    for (d_blk, q_blk) in dst
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<34>().0.iter())
    {
        let scale = f16_to_f32(u16::from_le_bytes([q_blk[0], q_blk[1]]));
        for (dv, &qb) in d_blk.iter_mut().zip(q_blk[2..].iter()) {
            *dv = scale * (qb as i8 as f32);
        }
    }
}

/// Borrowed CPU KV cache view supporting F32, F16, and GGML Q8_0 storage.
#[derive(Clone, Copy)]
pub enum CpuKvRef<'a> {
    F32(&'a [f32], &'a [f32]),
    F16(&'a [u16], &'a [u16]),
    Q8_0(&'a [u8], &'a [u8]),
}

impl<'a> CpuKvRef<'a> {
    /// Returns a zero-copy `f32` slice for `F32` KV, or dequantizes `F16`/`Q8_0` once into `scratch`
    /// so all `kv_groups` query heads reuse the same L1-hot `f32` vector.
    #[inline]
    fn load_k_f32<'b>(
        &'b self,
        slot_head_idx: usize,
        head_dim: usize,
        scratch: &'b mut [f32],
    ) -> &'b [f32] {
        match *self {
            CpuKvRef::F32(k, _) => {
                let off = slot_head_idx * head_dim;
                &k[off..off + head_dim]
            }
            CpuKvRef::F16(k, _) => {
                let off = slot_head_idx * head_dim;
                dequant_f16_slice(&k[off..off + head_dim], &mut scratch[..head_dim]);
                &scratch[..head_dim]
            }
            CpuKvRef::Q8_0(k, _) => {
                let row_bytes = (head_dim / 32) * 34;
                let off = slot_head_idx * row_bytes;
                dequant_q8_0_slice(&k[off..off + row_bytes], &mut scratch[..head_dim]);
                &scratch[..head_dim]
            }
        }
    }

    /// Returns a zero-copy `f32` slice for `F32` KV, or dequantizes `F16`/`Q8_0` once into `scratch`
    /// so all `kv_groups` query heads reuse the same L1-hot `f32` vector.
    #[inline]
    fn load_v_f32<'b>(
        &'b self,
        slot_head_idx: usize,
        head_dim: usize,
        scratch: &'b mut [f32],
    ) -> &'b [f32] {
        match *self {
            CpuKvRef::F32(_, v) => {
                let off = slot_head_idx * head_dim;
                &v[off..off + head_dim]
            }
            CpuKvRef::F16(_, v) => {
                let off = slot_head_idx * head_dim;
                dequant_f16_slice(&v[off..off + head_dim], &mut scratch[..head_dim]);
                &scratch[..head_dim]
            }
            CpuKvRef::Q8_0(_, v) => {
                let row_bytes = (head_dim / 32) * 34;
                let off = slot_head_idx * row_bytes;
                dequant_q8_0_slice(&v[off..off + row_bytes], &mut scratch[..head_dim]);
                &scratch[..head_dim]
            }
        }
    }

    #[inline]
    fn dot_k(&self, q_vec: &[f32], slot_head_idx: usize, head_dim: usize) -> f32 {
        match *self {
            CpuKvRef::F32(k, _) => {
                let off = slot_head_idx * head_dim;
                dot_f32(q_vec, &k[off..off + head_dim])
            }
            CpuKvRef::F16(k, _) => {
                let off = slot_head_idx * head_dim;
                dot_f32_f16(q_vec, &k[off..off + head_dim])
            }
            CpuKvRef::Q8_0(k, _) => {
                let row_bytes = (head_dim / 32) * 34;
                let off = slot_head_idx * row_bytes;
                dot_f32_q8_0(q_vec, &k[off..off + row_bytes])
            }
        }
    }

    #[inline]
    fn axpy_v(&self, o_vec: &mut [f32], slot_head_idx: usize, head_dim: usize, w: f32) {
        match *self {
            CpuKvRef::F32(_, v) => {
                let off = slot_head_idx * head_dim;
                axpy_f32(o_vec, &v[off..off + head_dim], w);
            }
            CpuKvRef::F16(_, v) => {
                let off = slot_head_idx * head_dim;
                axpy_f32_f16(o_vec, &v[off..off + head_dim], w);
            }
            CpuKvRef::Q8_0(_, v) => {
                let row_bytes = (head_dim / 32) * 34;
                let off = slot_head_idx * row_bytes;
                axpy_f32_q8_0(o_vec, &v[off..off + row_bytes], w);
            }
        }
    }
}

/// Exact Gemma4RMSNorm: `x * pow(mean(x^2) + eps, -0.5) * weight` (weight is plain `w`, NOT `1 + w`!).
pub fn rmsnorm(x: &[f32], weight: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sum_sq = dot_f32(row, row);
        let inv_rms = (sum_sq / dim as f32 + eps).powf(-0.5);
        if let Some(w) = weight {
            for i in 0..dim {
                dst[i] = row[i] * inv_rms * w[i];
            }
        } else {
            for i in 0..dim {
                dst[i] = row[i] * inv_rms;
            }
        }
    }
    out
}

/// LayerNorm without bias (used in Gemma 4 Audio SubSampleConvProjectionLayer).
pub fn layernorm_no_bias(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv_std = (var + eps).powf(-0.5);
        for i in 0..dim {
            dst[i] = (row[i] - mean) * inv_std * weight[i];
        }
    }
    out
}

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn geglu(gate: &[f32], up: &[f32], is_silu: bool) -> Vec<f32> {
    if is_silu {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect()
    } else {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| gelu_pytorch_tanh(g) * u)
            .collect()
    }
}

pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Multi-threaded causal / sliding-window / vision-bidirectional GQA attention (`scaling = 1.0`)
/// over F32 CPU KV caches (thin wrapper over `causal_gqa_attention_kv`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    vision_block_ids: Option<&[i32]>,
    kv_ring_cap: usize,
    num_threads: usize,
) -> Vec<f32> {
    causal_gqa_attention_kv(
        q,
        CpuKvRef::F32(k_cache, v_cache),
        seq_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
        vision_block_ids,
        kv_ring_cap,
        num_threads,
    )
}

/// Multi-threaded causal / sliding-window / vision-bidirectional GQA attention (`scaling = 1.0`)
/// supporting F32, F16, and GGML Q8_0 CPU KV caches.
///
/// For single-token decode (`seq_len == 1 && vision_block_ids.is_none()`), uses tiled
/// Split-KV FlashDecoding grouped by KV head: each K/V vector is loaded once for all
/// `kv_groups` query heads sharing that KV head (cutting RAM bandwidth by `kv_groups`x)
/// and long KV histories are split across all available CPU threads.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_kv(
    q: &[f32],
    kv_cache: CpuKvRef<'_>,
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    vision_block_ids: Option<&[i32]>,
    kv_ring_cap: usize,
    num_threads: usize,
) -> Vec<f32> {
    gqa_attention_kv_inner(
        q,
        kv_cache,
        seq_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
        vision_block_ids,
        false,
        kv_ring_cap,
        num_threads,
    )
}

/// Multi-threaded DiffusionGemma canvas GQA attention (`scaling = 1.0`):
/// every canvas query attends bidirectionally to all canvas keys `[past_len..total_kv)`
/// and to prefix keys `[past_len.saturating_sub(sliding_window - 1)..past_len)` (or all prefix keys when `sliding_window` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn diffusion_canvas_gqa_attention_kv(
    q: &[f32],
    kv_cache: CpuKvRef<'_>,
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    kv_ring_cap: usize,
    num_threads: usize,
) -> Vec<f32> {
    gqa_attention_kv_inner(
        q,
        kv_cache,
        seq_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
        None,
        true,
        kv_ring_cap,
        num_threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn gqa_attention_kv_inner(
    q: &[f32],
    kv_cache: CpuKvRef<'_>,
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    vision_block_ids: Option<&[i32]>,
    diffusion_canvas: bool,
    kv_ring_cap: usize,
    num_threads: usize,
) -> Vec<f32> {
    let kv_groups = num_heads / num_kv_heads;
    let mut attn_out = vec![0.0f32; seq_len * num_heads * head_dim];
    let use_vision_bidir = !diffusion_canvas && vision_block_ids.is_some();

    // Fast path: single-token causal/sliding decode with Split-KV + GQA KV-head grouping.
    if seq_len == 1 && !use_vision_bidir && !diffusion_canvas {
        let q_pos = past_len;
        let ki_end = (q_pos + 1).min(total_kv);
        let ki_start = match sliding_window {
            Some(w) if q_pos + 1 > w => q_pos + 1 - w,
            _ => 0,
        };
        let kv_len = ki_end.saturating_sub(ki_start);
        if kv_len == 0 {
            return attn_out;
        }

        const TILE: usize = 64;
        let max_splits = (kv_len / 64).clamp(1, 32);
        let num_splits = if num_threads > 1 && kv_len >= 128 {
            num_threads.div_ceil(num_kv_heads).min(max_splits).max(1)
        } else {
            1
        };

        let total_tasks = num_kv_heads * num_splits;
        let threads = if kv_len * num_heads * head_dim >= 32_768 && num_threads > 1 {
            num_threads.min(total_tasks)
        } else {
            1
        };

        // Per-(split, head) partial accumulators: m, l, and O[head_dim].
        let mut split_m = vec![f32::NEG_INFINITY; num_splits * num_heads];
        let mut split_l = vec![0.0f32; num_splits * num_heads];
        let mut split_o = vec![0.0f32; num_splits * num_heads * head_dim];

        let m_ptr = SyncMutPtr(split_m.as_mut_ptr());
        let l_ptr = SyncMutPtr(split_l.as_mut_ptr());
        let o_ptr = SyncMutPtr(split_o.as_mut_ptr());

        let chunk = kv_len.div_ceil(num_splits);
        parallel_for(total_tasks, threads, |task| {
            let kvh = task / num_splits;
            let sp = task % num_splits;
            let s_start = ki_start + sp * chunk;
            let s_end = (s_start + chunk).min(ki_end);
            if s_start >= s_end {
                return;
            }
            let h_base = kvh * kv_groups;

            let mut m_acc = vec![f32::NEG_INFINITY; kv_groups];
            let mut l_acc = vec![0.0f32; kv_groups];
            let mut o_acc = vec![0.0f32; kv_groups * head_dim];
            let mut tile_scores = vec![0.0f32; kv_groups * TILE];
            let mut kv_tmp = vec![0.0f32; head_dim];

            let mut t0 = s_start;
            while t0 < s_end {
                let tlen = (s_end - t0).min(TILE);

                // 1. Load/dequantize each K vector once and dot with all `kv_groups` Q heads.
                for ti in 0..tlen {
                    let ki = t0 + ti;
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let slot_head = slot * num_kv_heads + kvh;
                    let k_vec = kv_cache.load_k_f32(slot_head, head_dim, &mut kv_tmp);
                    for g in 0..kv_groups {
                        let h = h_base + g;
                        let q_vec = &q[h * head_dim..(h + 1) * head_dim];
                        tile_scores[g * TILE + ti] = dot_f32(q_vec, k_vec);
                    }
                }

                // 2. Online softmax update once per tile (not per token).
                for g in 0..kv_groups {
                    let sc = &mut tile_scores[g * TILE..g * TILE + tlen];
                    let mut tmax = f32::NEG_INFINITY;
                    for &s in sc.iter() {
                        if s > tmax {
                            tmax = s;
                        }
                    }
                    let new_m = m_acc[g].max(tmax);
                    let exp_old = if l_acc[g] > 0.0 {
                        (m_acc[g] - new_m).exp()
                    } else {
                        0.0
                    };
                    if exp_old != 1.0 && l_acc[g] > 0.0 {
                        let o_slice = &mut o_acc[g * head_dim..(g + 1) * head_dim];
                        for x in o_slice.iter_mut() {
                            *x *= exp_old;
                        }
                    }
                    let mut tile_l = 0.0f32;
                    for s in sc.iter_mut() {
                        let w = (*s - new_m).exp();
                        *s = w;
                        tile_l += w;
                    }
                    l_acc[g] = l_acc[g] * exp_old + tile_l;
                    m_acc[g] = new_m;
                }

                // 3. Load/dequantize each V vector once and accumulate across all `kv_groups` Q heads.
                for ti in 0..tlen {
                    let any_nonzero = (0..kv_groups).any(|g| tile_scores[g * TILE + ti] != 0.0);
                    if !any_nonzero {
                        continue;
                    }
                    let ki = t0 + ti;
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let slot_head = slot * num_kv_heads + kvh;
                    let v_vec = kv_cache.load_v_f32(slot_head, head_dim, &mut kv_tmp);
                    for g in 0..kv_groups {
                        let w = tile_scores[g * TILE + ti];
                        if w != 0.0 {
                            axpy_f32(&mut o_acc[g * head_dim..(g + 1) * head_dim], v_vec, w);
                        }
                    }
                }

                t0 += tlen;
            }

            // SAFETY: Each `(sp, h_base + g)` is owned exclusively by this `(kvh, sp)` task.
            let mp = m_ptr;
            let lp = l_ptr;
            let op = o_ptr;
            for g in 0..kv_groups {
                let h = h_base + g;
                let idx = sp * num_heads + h;
                unsafe {
                    *mp.0.add(idx) = m_acc[g];
                    *lp.0.add(idx) = l_acc[g];
                    std::ptr::copy_nonoverlapping(
                        o_acc.as_ptr().add(g * head_dim),
                        op.0.add(idx * head_dim),
                        head_dim,
                    );
                }
            }
        });

        // Combine splits per head via exact log-sum-exp.
        for h in 0..num_heads {
            let mut g_m = f32::NEG_INFINITY;
            for sp in 0..num_splits {
                let idx = sp * num_heads + h;
                if split_l[idx] > 0.0 && split_m[idx] > g_m {
                    g_m = split_m[idx];
                }
            }
            let o_dst = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            let mut g_l = 0.0f32;
            for sp in 0..num_splits {
                let idx = sp * num_heads + h;
                let sl = split_l[idx];
                if sl > 0.0 {
                    let alpha = (split_m[idx] - g_m).exp();
                    g_l += sl * alpha;
                    let o_src = &split_o[idx * head_dim..(idx + 1) * head_dim];
                    axpy_f32(o_dst, o_src, alpha);
                }
            }
            if g_l > 0.0 {
                let inv_l = 1.0 / g_l;
                for x in o_dst.iter_mut() {
                    *x *= inv_l;
                }
            }
        }
        return attn_out;
    }

    let work = seq_len * total_kv * num_heads * head_dim;
    let threads = if work >= 65_536 && num_threads > 1 {
        num_threads.min(num_heads)
    } else {
        1
    };
    let out_ptr = SyncMutPtr(attn_out.as_mut_ptr());

    parallel_for(num_heads, threads, |h| {
        let kvh = h / kv_groups;
        let mut scores = vec![0.0f32; total_kv];
        let ptr = out_ptr;
        for qi in 0..seq_len {
            let q_pos = past_len + qi;
            let q_vec = &q[(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];

            let (ki_start, ki_end) = if use_vision_bidir {
                (0usize, total_kv)
            } else if diffusion_canvas {
                let start = match sliding_window {
                    Some(w) if w > 0 && past_len >= w => past_len + 1 - w,
                    _ => 0,
                };
                (start, total_kv)
            } else {
                let end = (q_pos + 1).min(total_kv);
                let start = match sliding_window {
                    Some(w) if q_pos + 1 > w => q_pos + 1 - w,
                    _ => 0,
                };
                (start, end)
            };

            if use_vision_bidir {
                let bids = vision_block_ids.unwrap();
                for ki in 0..total_kv {
                    let causal = ki <= q_pos;
                    let same_block =
                        bids[qi] >= 0 && ki >= past_len && bids[qi] == bids[ki - past_len];
                    let in_win = match sliding_window {
                        Some(w) => q_pos.abs_diff(ki) < w,
                        None => true,
                    };
                    if (causal || same_block) && in_win {
                        let slot = if kv_ring_cap > 0 {
                            ki % kv_ring_cap
                        } else {
                            ki
                        };
                        let slot_head = slot * num_kv_heads + kvh;
                        scores[ki] = kv_cache.dot_k(q_vec, slot_head, head_dim);
                    } else {
                        scores[ki] = f32::NEG_INFINITY;
                    }
                }
                softmax_inplace(&mut scores);
            } else {
                for (ki, score) in scores.iter_mut().enumerate().take(ki_end).skip(ki_start) {
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let slot_head = slot * num_kv_heads + kvh;
                    *score = kv_cache.dot_k(q_vec, slot_head, head_dim);
                }
                softmax_inplace(&mut scores[ki_start..ki_end]);
            }

            // SAFETY: Each `h` owns disjoint `(qi * num_heads + h) * head_dim` slices in `attn_out`.
            let o_vec = unsafe {
                std::slice::from_raw_parts_mut(ptr.0.add((qi * num_heads + h) * head_dim), head_dim)
            };
            for (ki, &w) in scores.iter().enumerate().take(ki_end).skip(ki_start) {
                if w == 0.0 {
                    continue;
                }
                let slot = if kv_ring_cap > 0 {
                    ki % kv_ring_cap
                } else {
                    ki
                };
                let slot_head = slot * num_kv_heads + kvh;
                kv_cache.axpy_v(o_vec, slot_head, head_dim, w);
            }
        }
    });

    attn_out
}

/// Multi-threaded bidirectional vision self-attention (`scaling = 1.0`), skipping padding patches.
#[allow(clippy::too_many_arguments)]
pub fn vision_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    padding_positions: &[bool],
    num_patches: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    num_threads: usize,
) -> Vec<f32> {
    let kv_groups = num_heads / num_kv_heads;
    let valid_keys: Vec<usize> = (0..num_patches)
        .filter(|&ki| !padding_positions[ki])
        .collect();
    let row_stride = num_heads * head_dim;
    let mut attn_out = vec![0.0f32; num_patches * row_stride];
    if valid_keys.is_empty() {
        return attn_out;
    }

    let threads = num_threads.max(1).min(num_patches.max(1));
    let num_chunks = (threads * 2).min(num_patches);
    let chunk_patches = num_patches.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(attn_out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let qi_start = chunk_idx * chunk_patches;
        if qi_start >= num_patches {
            return;
        }
        let chunk_len = chunk_patches.min(num_patches - qi_start);
        let ptr = out_ptr;
        // SAFETY: Disjoint patch ranges `[qi_start..qi_start + chunk_len)`.
        let out_chunk = unsafe {
            std::slice::from_raw_parts_mut(ptr.0.add(qi_start * row_stride), chunk_len * row_stride)
        };
        let mut scores = vec![0.0f32; valid_keys.len()];
        for local_qi in 0..chunk_len {
            let qi = qi_start + local_qi;
            if padding_positions[qi] {
                continue;
            }
            for h in 0..num_heads {
                let kvh = h / kv_groups;
                let q_vec =
                    &q[(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];
                for (idx, &ki) in valid_keys.iter().enumerate() {
                    let k_vec = &k[(ki * num_kv_heads + kvh) * head_dim
                        ..(ki * num_kv_heads + kvh + 1) * head_dim];
                    scores[idx] = dot_f32(q_vec, k_vec);
                }
                softmax_inplace(&mut scores);
                let o_vec = &mut out_chunk[local_qi * row_stride + h * head_dim
                    ..local_qi * row_stride + (h + 1) * head_dim];
                for (idx, &ki) in valid_keys.iter().enumerate() {
                    let w = scores[idx];
                    if w == 0.0 {
                        continue;
                    }
                    let v_vec = &v[(ki * num_kv_heads + kvh) * head_dim
                        ..(ki * num_kv_heads + kvh + 1) * head_dim];
                    axpy_f32(o_vec, v_vec, w);
                }
            }
        }
    });

    attn_out
}
