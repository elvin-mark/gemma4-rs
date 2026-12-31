//! Direct quantized GEMV / GEMM dispatch and scalar fallback kernels.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::avx2::*;
#[cfg(target_arch = "aarch64")]
use super::neon::*;
use super::ops::{dot_f32, gelu_pytorch_tanh, silu};
use super::pool::{parallel_for, SyncMutPtr};
use crate::formats::gguf::{dequantize_row, GgmlType};
use crate::formats::safetensors::f16_to_f32;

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
    assert!(
        a.len() >= m * k,
        "matmul_nt_quantized: input slice too small ({} < {} * {})",
        a.len(),
        m,
        k
    );
    assert!(
        b_raw.len() >= n * row_bytes,
        "matmul_nt_quantized: weight buffer too small ({} < {} * {})",
        b_raw.len(),
        n,
        row_bytes
    );
    let work = m * n * k;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(n)
    } else {
        1
    };

    // Pre-quantize input activations once into Q8_0 for AVX2+FMA+F16C integer vpmaddubsw GEMV/GEMM.
    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(a, m, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    #[cfg(target_arch = "aarch64")]
    let q_input_neon: Option<NeonQuantizedInputQ8> =
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && k.is_multiple_of(32)
            && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
        {
            Some(quantize_inputs_q8_0_neon(a, m, k))
        } else {
            None
        };

    // Split output columns `n` into cache-friendly chunks across persistent threads.
    // Crucially, for `m > 1` (prefill & MTP verification), each thread reads each quantized
    // weight row ONCE and reuses it across all `m` input rows in L1 cache!
    let num_chunks = if threads <= 1 {
        1
    } else {
        // Give 4x finer chunks than thread count for dynamic work-stealing load balance
        (threads * 4).min(n.div_ceil(16)).max(threads).min(n)
    };
    let cols_per_chunk = n.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= n {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(n);
        let ptr = out_ptr;
        // SAFETY: Different chunks write strictly disjoint `col` indices `[col_start..col_end)`.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if let Some(ref qi) = q_input {
                match ggml_type {
                    GgmlType::Q4_0 => {
                        if m == 1 {
                            matvec_q4_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, col_start, col_end, ptr.0,
                            );
                        } else {
                            matmul_q4_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                            );
                        }
                        return;
                    }
                    GgmlType::Q8_0 => {
                        if m == 1 {
                            matvec_q8_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, col_start, col_end, ptr.0,
                            );
                        } else {
                            matmul_q8_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                            );
                        }
                        return;
                    }
                    _ => {}
                }
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(ref qi) = q_input_neon {
                match ggml_type {
                    GgmlType::Q4_0 => {
                        matmul_q4_0_q8_0_neon_dotprod(
                            qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                        );
                        return;
                    }
                    GgmlType::Q8_0 => {
                        matmul_q8_0_q8_0_neon_dotprod(
                            qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            matmul_nt_quantized_cols(
                a, b_raw, ggml_type, row_bytes, m, n, k, col_start, col_end, ptr.0,
            );
        }
    });

    out
}

/// Fused CPU `act(x * gate^T) * (x * up^T)` for quantized single-token (`m == 1`) MLP decode.
/// Quantizes `x` once and runs gate, up, and GeGLU/SiLU in a single `parallel_for` dispatch,
/// eliminating 1 barrier, 1 quantization, 2 intermediate heap allocations, and single-threaded GeGLU.
#[allow(clippy::too_many_arguments)]
pub fn mlp_gate_up_geglu_quantized(
    x: &[f32],
    gate_raw: &[u8],
    up_raw: &[u8],
    ggml_type: GgmlType,
    inter: usize,
    k: usize,
    is_silu: bool,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; inter];
    if inter == 0 || k == 0 {
        return out;
    }
    let row_bytes = ggml_type.row_bytes(k);
    assert!(
        x.len() >= k,
        "mlp_gate_up_geglu_quantized: input slice too small ({} < {})",
        x.len(),
        k
    );
    assert!(
        gate_raw.len() >= inter * row_bytes,
        "mlp_gate_up_geglu_quantized: gate buffer too small ({} < {} * {})",
        gate_raw.len(),
        inter,
        row_bytes
    );
    assert!(
        up_raw.len() >= inter * row_bytes,
        "mlp_gate_up_geglu_quantized: up buffer too small ({} < {} * {})",
        up_raw.len(),
        inter,
        row_bytes
    );
    let work = inter * k * 2;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(inter)
    } else {
        1
    };

    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(x, 1, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    let num_chunks = if threads <= 1 {
        1
    } else {
        (threads * 4)
            .min(inter.div_ceil(16))
            .max(threads)
            .min(inter)
    };
    let cols_per_chunk = inter.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= inter {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(inter);
        let chunk_len = col_end - col_start;
        let mut gate_buf = vec![0.0f32; chunk_len];
        let mut up_buf = vec![0.0f32; chunk_len];
        let g_base = &gate_raw[col_start * row_bytes..col_end * row_bytes];
        let u_base = &up_raw[col_start * row_bytes..col_end * row_bytes];
        unsafe {
            let mut handled = false;
            #[cfg(target_arch = "x86_64")]
            if let Some(ref qi) = q_input {
                match ggml_type {
                    GgmlType::Q4_0 => {
                        matvec_q4_0_q8_0_avx2_f16c(
                            qi,
                            g_base,
                            row_bytes,
                            0,
                            chunk_len,
                            gate_buf.as_mut_ptr(),
                        );
                        matvec_q4_0_q8_0_avx2_f16c(
                            qi,
                            u_base,
                            row_bytes,
                            0,
                            chunk_len,
                            up_buf.as_mut_ptr(),
                        );
                        handled = true;
                    }
                    GgmlType::Q8_0 => {
                        matvec_q8_0_q8_0_avx2_f16c(
                            qi,
                            g_base,
                            row_bytes,
                            0,
                            chunk_len,
                            gate_buf.as_mut_ptr(),
                        );
                        matvec_q8_0_q8_0_avx2_f16c(
                            qi,
                            u_base,
                            row_bytes,
                            0,
                            chunk_len,
                            up_buf.as_mut_ptr(),
                        );
                        handled = true;
                    }
                    _ => {}
                }
            }
            if !handled {
                matmul_nt_quantized_cols(
                    x,
                    g_base,
                    ggml_type,
                    row_bytes,
                    1,
                    chunk_len,
                    k,
                    0,
                    chunk_len,
                    gate_buf.as_mut_ptr(),
                );
                matmul_nt_quantized_cols(
                    x,
                    u_base,
                    ggml_type,
                    row_bytes,
                    1,
                    chunk_len,
                    k,
                    0,
                    chunk_len,
                    up_buf.as_mut_ptr(),
                );
            }
            let ptr = out_ptr;
            if is_silu {
                for i in 0..chunk_len {
                    *ptr.0.add(col_start + i) = silu(gate_buf[i]) * up_buf[i];
                }
            } else {
                for i in 0..chunk_len {
                    *ptr.0.add(col_start + i) = gelu_pytorch_tanh(gate_buf[i]) * up_buf[i];
                }
            }
        }
    });

    out
}

/// Fused CPU `argmax(x * W^T)` for single-token greedy `lm_head` decode.
/// Eliminates the 1 MB logits allocation/write and the second pass over 262K vocab entries.
pub fn argmax_matvec_quantized(
    x: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    n: usize,
    k: usize,
    num_threads: usize,
) -> u32 {
    if n == 0 || k == 0 {
        return 0;
    }
    let row_bytes = ggml_type.row_bytes(k);
    assert!(
        x.len() >= k,
        "argmax_matvec_quantized: input slice too small ({} < {})",
        x.len(),
        k
    );
    assert!(
        b_raw.len() >= n * row_bytes,
        "argmax_matvec_quantized: weight buffer too small ({} < {} * {})",
        b_raw.len(),
        n,
        row_bytes
    );
    let threads = if n * k >= 32_768 && num_threads > 1 {
        num_threads.min(n)
    } else {
        1
    };

    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(x, 1, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    let num_chunks = if threads <= 1 {
        1
    } else {
        (threads * 4).min(n.div_ceil(256)).max(threads).min(n)
    };
    #[derive(Clone, Copy)]
    struct SyncBestPtr(*mut (f32, u32));
    // SAFETY: Each chunk worker writes exclusively to its own `partial[chunk_idx]` slot.
    unsafe impl Send for SyncBestPtr {}
    unsafe impl Sync for SyncBestPtr {}

    let cols_per_chunk = n.div_ceil(num_chunks);
    let mut chunk_best = vec![(f32::NEG_INFINITY, 0u32); num_chunks];
    let best_ptr = SyncBestPtr(chunk_best.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= n {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(n);
        let mut local_best_val = f32::NEG_INFINITY;
        let mut local_best_idx = col_start as u32;
        let mut tile_buf = [0.0f32; 256];
        let mut cur = col_start;
        while cur < col_end {
            let tile_len = (col_end - cur).min(256);
            let w_tile = &b_raw[cur * row_bytes..(cur + tile_len) * row_bytes];
            unsafe {
                let mut handled = false;
                #[cfg(target_arch = "x86_64")]
                if let Some(ref qi) = q_input {
                    match ggml_type {
                        GgmlType::Q4_0 => {
                            matvec_q4_0_q8_0_avx2_f16c(
                                qi,
                                w_tile,
                                row_bytes,
                                0,
                                tile_len,
                                tile_buf.as_mut_ptr(),
                            );
                            handled = true;
                        }
                        GgmlType::Q8_0 => {
                            matvec_q8_0_q8_0_avx2_f16c(
                                qi,
                                w_tile,
                                row_bytes,
                                0,
                                tile_len,
                                tile_buf.as_mut_ptr(),
                            );
                            handled = true;
                        }
                        _ => {}
                    }
                }
                if !handled {
                    matmul_nt_quantized_cols(
                        x,
                        w_tile,
                        ggml_type,
                        row_bytes,
                        1,
                        tile_len,
                        k,
                        0,
                        tile_len,
                        tile_buf.as_mut_ptr(),
                    );
                }
            }
            for (i, &v) in tile_buf[..tile_len].iter().enumerate() {
                if v > local_best_val {
                    local_best_val = v;
                    local_best_idx = (cur + i) as u32;
                }
            }
            cur += tile_len;
        }
        let bp = best_ptr;
        // SAFETY: Each `chunk_idx` writes its own disjoint slot in `chunk_best`.
        unsafe {
            *bp.0.add(chunk_idx) = (local_best_val, local_best_idx);
        }
    });

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0u32;
    for &(v, idx) in &chunk_best {
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_quantized_cols(
    a: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    row_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_f16c = has_avx2_fma && is_x86_feature_detected!("f16c");

    if m == 1 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma {
            match ggml_type {
                GgmlType::Q4_0 => {
                    matvec_q4_0_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                GgmlType::Q8_0 => {
                    matvec_q8_0_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                GgmlType::BF16 => {
                    matvec_bf16_avx2(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::F16 if has_f16c => {
                    matvec_f16_avx2_f16c(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::Q4K => {
                    #[cfg(target_arch = "x86_64")]
                    if has_f16c {
                        matvec_q4_k_avx2_f16c(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                        return;
                    }
                    matvec_q4_k_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match ggml_type {
                GgmlType::Q4_0 => {
                    matvec_q4_0_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::Q8_0 => {
                    matvec_q8_0_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::BF16 => {
                    matvec_bf16_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                _ => {}
            }
        }

        let mut scratch = if needs_dequant_scratch(ggml_type) {
            vec![0.0f32; k]
        } else {
            Vec::new()
        };
        for col in col_start..col_end {
            let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
            *out_ptr.add(col) = dot_quantized_row_scalar(a, w_row, ggml_type, &mut scratch);
        }
        return;
    }

    // Multi-row (m > 1): dequantize each weight row ONCE into L1 cache, then dot against all `m`
    // input rows via AVX2+FMA! This eliminates re-reading & re-dequantizing weights `m` times.
    let mut w_f32 = vec![0.0f32; k];
    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        dequantize_row(w_row, ggml_type, &mut w_f32);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma {
            let mut r = 0;
            while r + 4 <= m {
                let (s0, s1, s2, s3) = dot4_f32_avx2(
                    a.as_ptr().add(r * k),
                    a.as_ptr().add((r + 1) * k),
                    a.as_ptr().add((r + 2) * k),
                    a.as_ptr().add((r + 3) * k),
                    w_f32.as_ptr(),
                    k,
                );
                *out_ptr.add(r * n + col) = s0;
                *out_ptr.add((r + 1) * n + col) = s1;
                *out_ptr.add((r + 2) * n + col) = s2;
                *out_ptr.add((r + 3) * n + col) = s3;
                r += 4;
            }
            while r < m {
                let a_row = &a[r * k..(r + 1) * k];
                *out_ptr.add(r * n + col) = dot_f32_avx2(a_row, &w_f32);
                r += 1;
            }
            continue;
        }
        for r in 0..m {
            let a_row = &a[r * k..(r + 1) * k];
            *out_ptr.add(r * n + col) = dot_f32(a_row, &w_f32);
        }
    }
}

#[inline]
fn needs_dequant_scratch(ggml_type: GgmlType) -> bool {
    !matches!(
        ggml_type,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::BF16 | GgmlType::F16
    )
}

#[inline]
pub(super) fn dot_quantized_row_scalar(
    x: &[f32],
    w_row: &[u8],
    ggml_type: GgmlType,
    scratch: &mut [f32],
) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "weight buffer too small")]
    fn matmul_nt_quantized_panics_on_empty_weight_buffer() {
        let x = vec![1.0f32; 32];
        let _ = matmul_nt_quantized(&x, &[], GgmlType::Q4_0, 1, 4, 32, 1);
    }
}
