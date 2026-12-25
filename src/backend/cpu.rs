//! High-performance multi-threaded CPU kernels with runtime-dispatched AVX2+FMA SIMD
//! and direct quantized GEMV/GEMM (`F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`).

use crate::formats::gguf::{dequantize_row, GgmlType};
use crate::formats::safetensors::f16_to_f32;

/// Compute `C[m, n] = A[m, k] * B_quant[n, k]^T` directly from GGML quantized weights
/// without materializing the full F32 weight matrix.
pub fn matmul_nt_quantized(
    a: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    m: usize,
    n: usize,
    k: usize,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let row_bytes = ggml_type.row_bytes(k);
    let work = m * n * k;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(if m >= 4 { m } else { n })
    } else {
        1
    };

    if threads <= 1 {
        let mut scratch = vec![0.0f32; k];
        for r in 0..m {
            let a_row = &a[r * k..(r + 1) * k];
            let out_row = &mut out[r * n..(r + 1) * n];
            for col in 0..n {
                let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
                out_row[col] = dot_quantized_row(a_row, w_row, ggml_type, &mut scratch);
            }
        }
        return out;
    }

    if m == 1 {
        let cols_per_thread = n.div_ceil(threads);
        std::thread::scope(|s| {
            let mut out_rest = out.as_mut_slice();
            let mut col_start = 0;
            while col_start < n {
                let take = cols_per_thread.min(n - col_start);
                let (out_chunk, next_rest) = out_rest.split_at_mut(take);
                out_rest = next_rest;
                let b_chunk = &b_raw[col_start * row_bytes..(col_start + take) * row_bytes];
                s.spawn(move || {
                    let mut scratch = vec![0.0f32; k];
                    for (local_c, slot) in out_chunk.iter_mut().enumerate() {
                        let w_row = &b_chunk[local_c * row_bytes..(local_c + 1) * row_bytes];
                        *slot = dot_quantized_row(a, w_row, ggml_type, &mut scratch);
                    }
                });
                col_start += take;
            }
        });
    } else {
        let rows_per_thread = m.div_ceil(threads.min(m));
        std::thread::scope(|s| {
            let mut out_rest = out.as_mut_slice();
            let mut row_start = 0;
            while row_start < m {
                let take = rows_per_thread.min(m - row_start);
                let (out_chunk, next_rest) = out_rest.split_at_mut(take * n);
                out_rest = next_rest;
                let a_chunk = &a[row_start * k..(row_start + take) * k];
                s.spawn(move || {
                    let mut scratch = vec![0.0f32; k];
                    for r in 0..take {
                        let a_row = &a_chunk[r * k..(r + 1) * k];
                        let out_row = &mut out_chunk[r * n..(r + 1) * n];
                        for (col, slot) in out_row.iter_mut().enumerate() {
                            let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
                            *slot = dot_quantized_row(a_row, w_row, ggml_type, &mut scratch);
                        }
                    }
                });
                row_start += take;
            }
        });
    }

    out
}

#[inline]
fn dot_quantized_row(x: &[f32], w_row: &[u8], ggml_type: GgmlType, scratch: &mut [f32]) -> f32 {
    match ggml_type {
        GgmlType::Q8_0 => {
            let nb = x.len() / 32;
            let mut total = 0.0f32;
            for b in 0..nb {
                let blk = &w_row[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut sum = 0.0f32;
                for i in 0..32 {
                    sum += xb[i] * (qs[i] as i8) as f32;
                }
                total += sum * d;
            }
            total
        }
        GgmlType::Q4_0 => {
            let nb = x.len() / 32;
            let mut total = 0.0f32;
            for b in 0..nb {
                let blk = &w_row[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut sum = 0.0f32;
                for i in 0..16 {
                    let v0 = (qs[i] & 0x0F) as i32 - 8;
                    let v1 = (qs[i] >> 4) as i32 - 8;
                    sum += xb[i] * v0 as f32 + xb[i + 16] * v1 as f32;
                }
                total += sum * d;
            }
            total
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (&xv, &chunk) in x.iter().zip(w_row.as_chunks::<2>().0.iter()) {
                let wv = f32::from_bits((u16::from_le_bytes(chunk) as u32) << 16);
                sum += xv * wv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for (&xv, &chunk) in x.iter().zip(w_row.as_chunks::<2>().0.iter()) {
                let wv = f16_to_f32(u16::from_le_bytes(chunk));
                sum += xv * wv;
            }
            sum
        }
        _ => {
            dequantize_row(w_row, ggml_type, scratch);
            dot_f32(x, scratch)
        }
    }
}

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

    if m >= threads {
        // Parallelize across M rows (prefill)
        let rows_per_thread = m.div_ceil(threads);
        std::thread::scope(|s| {
            let mut out_rest = out.as_mut_slice();
            let mut row_start = 0;
            while row_start < m {
                let take = rows_per_thread.min(m - row_start);
                let (out_chunk, next_rest) = out_rest.split_at_mut(take * n);
                out_rest = next_rest;
                let a_chunk = &a[row_start * k..(row_start + take) * k];
                s.spawn(move || {
                    matmul_nt_range(a_chunk, b, out_chunk, take, n, k, 0, n);
                });
                row_start += take;
            }
        });
    } else {
        // Parallelize across N output features (decode / small M)
        // Compute per-thread strip of N and write into non-overlapping output slices when m == 1,
        // or per-thread scratch when m > 1.
        if m == 1 {
            let cols_per_thread = n.div_ceil(threads);
            std::thread::scope(|s| {
                let mut out_rest = out.as_mut_slice();
                let mut col_start = 0;
                while col_start < n {
                    let take = cols_per_thread.min(n - col_start);
                    let (out_chunk, next_rest) = out_rest.split_at_mut(take);
                    out_rest = next_rest;
                    let b_chunk = &b[col_start * k..(col_start + take) * k];
                    s.spawn(move || {
                        matvec_nt(a, b_chunk, out_chunk, take, k);
                    });
                    col_start += take;
                }
            });
        } else {
            let rows_per_thread = m.div_ceil(threads.min(m));
            std::thread::scope(|s| {
                let mut out_rest = out.as_mut_slice();
                let mut row_start = 0;
                while row_start < m {
                    let take = rows_per_thread.min(m - row_start);
                    let (out_chunk, next_rest) = out_rest.split_at_mut(take * n);
                    out_rest = next_rest;
                    let a_chunk = &a[row_start * k..(row_start + take) * k];
                    s.spawn(move || {
                        matmul_nt_range(a_chunk, b, out_chunk, take, n, k, 0, n);
                    });
                    row_start += take;
                }
            });
        }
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_nt_avx2(x: &[f32], w: &[f32], out: &mut [f32], n: usize, k: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut row = 0;
    let x_ptr = x.as_ptr();
    let k8 = k & !7;

    // 4-row unrolled GEMV: loads x[i..i+8] once and reuses across 4 output rows.
    while row + 4 <= n {
        let w0 = w.as_ptr().add(row * k);
        let w1 = w.as_ptr().add((row + 1) * k);
        let w2 = w.as_ptr().add((row + 2) * k);
        let w3 = w.as_ptr().add((row + 3) * k);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1.add(i)), acc1);
            acc2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2.add(i)), acc2);
            acc3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3.add(i)), acc3);
            i += 8;
        }

        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        let mut s2 = hsum256_ps(acc2);
        let mut s3 = hsum256_ps(acc3);

        while i < k {
            let xv = *x_ptr.add(i);
            s0 += xv * *w0.add(i);
            s1 += xv * *w1.add(i);
            s2 += xv * *w2.add(i);
            s3 += xv * *w3.add(i);
            i += 1;
        }

        out[row] = s0;
        out[row + 1] = s1;
        out[row + 2] = s2;
        out[row + 3] = s3;
        row += 4;
    }

    while row < n {
        let w0 = w.as_ptr().add(row * k);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(i)), acc);
            i += 8;
        }
        let mut s = hsum256_ps(acc);
        while i < k {
            s += *x_ptr.add(i) * *w0.add(i);
            i += 1;
        }
        out[row] = s;
        row += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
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
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let n8 = n & !7;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < n8 {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
        i += 8;
    }
    let mut s = hsum256_ps(acc);
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

/// Exact Gemma4RMSNorm: `x * pow(mean(x^2) + eps, -0.5) * weight` (weight is plain `w`, NOT `1 + w`!).
pub fn rmsnorm(x: &[f32], weight: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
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
    let chunk_patches = num_patches.div_ceil(threads);

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in attn_out.chunks_mut(chunk_patches * row_stride).enumerate() {
            let qi_start = chunk_idx * chunk_patches;
            let chunk_len = out_chunk.len() / row_stride;
            let valid_keys = &valid_keys;
            s.spawn(move || {
                let mut scores = vec![0.0f32; valid_keys.len()];
                for local_qi in 0..chunk_len {
                    let qi = qi_start + local_qi;
                    if padding_positions[qi] {
                        continue;
                    }
                    for h in 0..num_heads {
                        let kvh = h / kv_groups;
                        let q_vec = &q
                            [(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];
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
                            for d in 0..head_dim {
                                o_vec[d] += w * v_vec[d];
                            }
                        }
                    }
                }
            });
        }
    });

    attn_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_nt_matches_naive() {
        let m = 5;
        let n = 19;
        let k = 37;
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let got = matmul_nt(&a, &b, m, n, k, 4);
        for r in 0..m {
            for c in 0..n {
                let mut exp = 0.0f32;
                for i in 0..k {
                    exp += a[r * k + i] * b[c * k + i];
                }
                assert!((got[r * n + c] - exp).abs() < 1e-4);
            }
        }
    }
}
