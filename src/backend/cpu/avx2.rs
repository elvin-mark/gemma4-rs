//! x86 / x86_64 AVX2 + FMA (+ F16C) SIMD quantized and F32 kernels.

use crate::formats::safetensors::f16_to_f32;

/// Pre-quantized `Q8_0` representation of input matrix `A[m, k]` for AVX2 integer
/// `vpmaddubsw`/`vpmaddwd` dot products (`Q4_0 × Q8_0` and `Q8_0 × Q8_0`).
#[cfg(target_arch = "x86_64")]
pub(super) struct QuantizedInputQ8 {
    /// Contiguous signed `i8` blocks (`[-127, 127]`), length `m * k`.
    pub(super) qs: Vec<i8>,
    /// Per-block `f32` scales (`amax / 127.0`), length `m * nb`.
    pub(super) ds: Vec<f32>,
    /// For `Q4_0`: per-block 8×`i32` lane offsets `8 * (x[4l] + x[4l+1] + x[4l+2] + x[4l+3])`,
    /// allowing unsigned nibble `vpmaddubsw` without `-8` / `abs` / `sign` in the weight loop.
    pub(super) bias: Vec<i32>,
    pub(super) nb: usize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_row_q8_0_avx2(
    x: &[f32],
    out_qs: &mut [i8],
    out_ds: &mut [f32],
    mut out_bias: Option<&mut [i32]>,
) {
    use std::arch::x86_64::*;

    let nb = x.len() / 32;
    let x_ptr = x.as_ptr();
    let qs_ptr = out_qs.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0);
    let min_i = _mm256_set1_epi32(-127);
    let max_i = _mm256_set1_epi32(127);
    let eights_u8 = _mm256_set1_epi8(8);
    let ones_16 = _mm256_set1_epi16(1);

    for b in 0..nb {
        let xb = x_ptr.add(b * 32);
        let v0 = _mm256_loadu_ps(xb);
        let v1 = _mm256_loadu_ps(xb.add(8));
        let v2 = _mm256_loadu_ps(xb.add(16));
        let v3 = _mm256_loadu_ps(xb.add(24));

        let m01 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v0),
            _mm256_andnot_ps(sign_mask, v1),
        );
        let m23 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v2),
            _mm256_andnot_ps(sign_mask, v3),
        );
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *out_ds.get_unchecked_mut(b) = d;

        let vid = _mm256_set1_ps(id);
        let i0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), min_i),
            max_i,
        );
        let i1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vid)), min_i),
            max_i,
        );
        let i2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), min_i),
            max_i,
        );
        let i3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vid)), min_i),
            max_i,
        );

        let p0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p0, p1), 0xD8);
        _mm256_storeu_si256(qs_ptr.add(b * 32) as *mut __m256i, q);

        if let Some(ref mut bias_buf) = out_bias {
            let b16 = _mm256_maddubs_epi16(eights_u8, q);
            let b32 = _mm256_madd_epi16(b16, ones_16);
            _mm256_storeu_si256(bias_buf.as_mut_ptr().add(b * 8) as *mut __m256i, b32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn quantize_inputs_q8_0(
    a: &[f32],
    m: usize,
    k: usize,
    need_q4_bias: bool,
) -> QuantizedInputQ8 {
    let nb = k / 32;
    let mut qs = vec![0i8; m * k];
    let mut ds = vec![0.0f32; m * nb];
    let mut bias = if need_q4_bias {
        vec![0i32; m * nb * 8]
    } else {
        Vec::new()
    };
    for r in 0..m {
        let x_row = &a[r * k..(r + 1) * k];
        let q_row = &mut qs[r * k..(r + 1) * k];
        let d_row = &mut ds[r * nb..(r + 1) * nb];
        let b_row = if need_q4_bias {
            Some(&mut bias[r * nb * 8..(r + 1) * nb * 8])
        } else {
            None
        };
        // SAFETY: Caller only invokes this after verifying AVX2 + FMA.
        unsafe {
            quantize_row_q8_0_avx2(x_row, q_row, d_row, b_row);
        }
    }
    QuantizedInputQ8 { qs, ds, bias, nb }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn matvec_q4_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let x_qs = qi.qs.as_ptr();
    let x_ds = qi.ds.as_ptr();
    let x_bias = qi.bias.as_ptr();
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    let mut col = col_start;
    while col + 4 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let w2 = b_raw.as_ptr().add((col + 2) * row_bytes);
        let w3 = b_raw.as_ptr().add((col + 3) * row_bytes);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let vbias = _mm256_loadu_si256(x_bias.add(b * 8) as *const __m256i);
            let dx = *x_ds.add(b);

            let blk0 = w0.add(b * 18);
            let blk1 = w1.add(b * 18);
            let blk2 = w2.add(b * 18);
            let blk3 = w3.add(b * 18);

            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]) as u64;
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]) as u64;
            let h2 = u16::from_le_bytes([*blk2, *blk2.add(1)]) as u64;
            let h3 = u16::from_le_bytes([*blk3, *blk3.add(1)]) as u64;
            let packed_h = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
            let vd = _mm_mul_ps(
                _mm_cvtph_ps(_mm_cvtsi64_si128(packed_h as i64)),
                _mm_set1_ps(dx),
            );
            let d0 = _mm256_broadcastss_ps(vd);
            let d1 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0x55));
            let d2 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xAA));
            let d3 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xFF));

            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let qw0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask0f);
            let p0 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, vx), ones16),
                vbias,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);

            let q1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let qw1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), mask0f);
            let p1 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, vx), ones16),
                vbias,
            );
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(p1), acc1);

            let q2 = _mm_loadu_si128(blk2.add(2) as *const __m128i);
            let qw2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q2, 4), q2), mask0f);
            let p2 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, vx), ones16),
                vbias,
            );
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(p2), acc2);

            let q3 = _mm_loadu_si128(blk3.add(2) as *const __m128i);
            let qw3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q3, 4), q3), mask0f);
            let p3 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, vx), ones16),
                vbias,
            );
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(p3), acc3);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        *out_ptr.add(col + 2) = hsum256_ps(acc2);
        *out_ptr.add(col + 3) = hsum256_ps(acc3);
        col += 4;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let vbias = _mm256_loadu_si256(x_bias.add(b * 8) as *const __m256i);
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
            let d0 = _mm256_set1_ps(dw * *x_ds.add(b));
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let qw0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask0f);
            let p0 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, vx), ones16),
                vbias,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q4_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let k = nb * 32;
    let b_stride = nb * 8;
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut r = 0;
        while r + 4 <= m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xq1 = qi.qs.as_ptr().add((r + 1) * k);
            let xq2 = qi.qs.as_ptr().add((r + 2) * k);
            let xq3 = qi.qs.as_ptr().add((r + 3) * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xd1 = qi.ds.as_ptr().add((r + 1) * nb);
            let xd2 = qi.ds.as_ptr().add((r + 2) * nb);
            let xd3 = qi.ds.as_ptr().add((r + 3) * nb);
            let xb0 = qi.bias.as_ptr().add(r * b_stride);
            let xb1 = qi.bias.as_ptr().add((r + 1) * b_stride);
            let xb2 = qi.bias.as_ptr().add((r + 2) * b_stride);
            let xb3 = qi.bias.as_ptr().add((r + 3) * b_stride);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = w.add(b * 18);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let qw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask0f);

                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let vb0 = _mm256_loadu_si256(xb0.add(b * 8) as *const __m256i);
                let p0 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx0), ones16),
                    vb0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );

                let vx1 = _mm256_loadu_si256(xq1.add(b * 32) as *const __m256i);
                let vb1 = _mm256_loadu_si256(xb1.add(b * 8) as *const __m256i);
                let p1 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx1), ones16),
                    vb1,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd1.add(b)),
                    _mm256_cvtepi32_ps(p1),
                    acc1,
                );

                let vx2 = _mm256_loadu_si256(xq2.add(b * 32) as *const __m256i);
                let vb2 = _mm256_loadu_si256(xb2.add(b * 8) as *const __m256i);
                let p2 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx2), ones16),
                    vb2,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd2.add(b)),
                    _mm256_cvtepi32_ps(p2),
                    acc2,
                );

                let vx3 = _mm256_loadu_si256(xq3.add(b * 32) as *const __m256i);
                let vb3 = _mm256_loadu_si256(xb3.add(b * 8) as *const __m256i);
                let p3 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx3), ones16),
                    vb3,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd3.add(b)),
                    _mm256_cvtepi32_ps(p3),
                    acc3,
                );
            }

            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            *out_ptr.add((r + 1) * n + col) = hsum256_ps(acc1);
            *out_ptr.add((r + 2) * n + col) = hsum256_ps(acc2);
            *out_ptr.add((r + 3) * n + col) = hsum256_ps(acc3);
            r += 4;
        }
        while r < m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xb0 = qi.bias.as_ptr().add(r * b_stride);
            let mut acc0 = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = w.add(b * 18);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let qw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask0f);
                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let vb0 = _mm256_loadu_si256(xb0.add(b * 8) as *const __m256i);
                let p0 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx0), ones16),
                    vb0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );
            }
            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn matvec_q8_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let x_qs = qi.qs.as_ptr();
    let x_ds = qi.ds.as_ptr();
    let ones16 = _mm256_set1_epi16(1);

    let mut col = col_start;
    while col + 4 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let w2 = b_raw.as_ptr().add((col + 2) * row_bytes);
        let w3 = b_raw.as_ptr().add((col + 3) * row_bytes);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let dx = *x_ds.add(b);

            let blk0 = w0.add(b * 34);
            let blk1 = w1.add(b * 34);
            let blk2 = w2.add(b * 34);
            let blk3 = w3.add(b * 34);

            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]) as u64;
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]) as u64;
            let h2 = u16::from_le_bytes([*blk2, *blk2.add(1)]) as u64;
            let h3 = u16::from_le_bytes([*blk3, *blk3.add(1)]) as u64;
            let packed_h = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
            let vd = _mm_mul_ps(
                _mm_cvtph_ps(_mm_cvtsi64_si128(packed_h as i64)),
                _mm_set1_ps(dx),
            );
            let d0 = _mm256_broadcastss_ps(vd);
            let d1 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0x55));
            let d2 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xAA));
            let d3 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xFF));

            let qw0 = _mm256_loadu_si256(blk0.add(2) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(vx, qw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);

            let qw1 = _mm256_loadu_si256(blk1.add(2) as *const __m256i);
            let p1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw1, qw1), _mm256_sign_epi8(vx, qw1)),
                ones16,
            );
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(p1), acc1);

            let qw2 = _mm256_loadu_si256(blk2.add(2) as *const __m256i);
            let p2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw2, qw2), _mm256_sign_epi8(vx, qw2)),
                ones16,
            );
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(p2), acc2);

            let qw3 = _mm256_loadu_si256(blk3.add(2) as *const __m256i);
            let p3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw3, qw3), _mm256_sign_epi8(vx, qw3)),
                ones16,
            );
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(p3), acc3);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        *out_ptr.add(col + 2) = hsum256_ps(acc2);
        *out_ptr.add(col + 3) = hsum256_ps(acc3);
        col += 4;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
            let d0 = _mm256_set1_ps(dw * *x_ds.add(b));
            let qw0 = _mm256_loadu_si256(blk0.add(2) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(vx, qw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q8_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let k = nb * 32;
    let ones16 = _mm256_set1_epi16(1);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut r = 0;
        while r + 4 <= m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xq1 = qi.qs.as_ptr().add((r + 1) * k);
            let xq2 = qi.qs.as_ptr().add((r + 2) * k);
            let xq3 = qi.qs.as_ptr().add((r + 3) * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xd1 = qi.ds.as_ptr().add((r + 1) * nb);
            let xd2 = qi.ds.as_ptr().add((r + 2) * nb);
            let xd3 = qi.ds.as_ptr().add((r + 3) * nb);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = w.add(b * 34);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let qw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let ax = _mm256_sign_epi8(qw, qw);

                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let p0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx0, qw)), ones16);
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );

                let vx1 = _mm256_loadu_si256(xq1.add(b * 32) as *const __m256i);
                let p1 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx1, qw)), ones16);
                acc1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd1.add(b)),
                    _mm256_cvtepi32_ps(p1),
                    acc1,
                );

                let vx2 = _mm256_loadu_si256(xq2.add(b * 32) as *const __m256i);
                let p2 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx2, qw)), ones16);
                acc2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd2.add(b)),
                    _mm256_cvtepi32_ps(p2),
                    acc2,
                );

                let vx3 = _mm256_loadu_si256(xq3.add(b * 32) as *const __m256i);
                let p3 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx3, qw)), ones16);
                acc3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd3.add(b)),
                    _mm256_cvtepi32_ps(p3),
                    acc3,
                );
            }

            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            *out_ptr.add((r + 1) * n + col) = hsum256_ps(acc1);
            *out_ptr.add((r + 2) * n + col) = hsum256_ps(acc2);
            *out_ptr.add((r + 3) * n + col) = hsum256_ps(acc3);
            r += 4;
        }
        while r < m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let mut acc0 = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = w.add(b * 34);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let qw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let ax = _mm256_sign_epi8(qw, qw);
                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let p0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx0, qw)), ones16);
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );
            }
            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn matvec_q4_k_avx2_f16c(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = k / 256;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);

    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = &w_row[b * 144..(b + 1) * 144];
            let hd = u16::from_le_bytes([blk[0], blk[1]]) as u32;
            let hdm = u16::from_le_bytes([blk[2], blk[3]]) as u32;
            let vdd = _mm_cvtph_ps(_mm_cvtsi32_si128((hd | (hdm << 16)) as i32));
            let d = _mm_cvtss_f32(vdd);
            let dmin = _mm_cvtss_f32(_mm_shuffle_ps(vdd, vdd, 0x55));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xb_base = x_ptr.add(b * 256);

            let mut is = 0usize;
            let mut q_off = 0usize;
            for j in (0..256).step_by(64) {
                let (sc1, m1) = get_scale_min_k4_cpu(is, scales);
                let (sc2, m2) = get_scale_min_k4_cpu(is + 1, scales);
                let d1 = _mm256_set1_ps(d * sc1 as f32);
                let min1 = _mm256_set1_ps(-(dmin * m1 as f32));
                let d2 = _mm256_set1_ps(d * sc2 as f32);
                let min2 = _mm256_set1_ps(-(dmin * m2 as f32));

                let qa = _mm_loadu_si128(qs_ptr.add(q_off) as *const __m128i);
                let qb = _mm_loadu_si128(qs_ptr.add(q_off + 16) as *const __m128i);

                let lo_a = _mm_and_si128(qa, mask0f);
                let lo_b = _mm_and_si128(qb, mask0f);
                let hi_a = _mm_and_si128(_mm_srli_epi16(qa, 4), mask0f);
                let hi_b = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);

                let x_lo = xb_base.add(j);
                let x_hi = xb_base.add(j + 32);

                let vx_l0 = _mm256_loadu_ps(x_lo);
                let vx_l1 = _mm256_loadu_ps(x_lo.add(8));
                let vx_l2 = _mm256_loadu_ps(x_lo.add(16));
                let vx_l3 = _mm256_loadu_ps(x_lo.add(24));

                let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a)), vx_l0);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_a, 8))),
                    vx_l1,
                    s1,
                );
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b)), vx_l2, s1);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8))),
                    vx_l3,
                    s1,
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(vx_l0, vx_l1), _mm256_add_ps(vx_l2, vx_l3));
                acc = _mm256_fmadd_ps(s1, d1, acc);
                acc = _mm256_fmadd_ps(xsum1, min1, acc);

                let vx_h0 = _mm256_loadu_ps(x_hi);
                let vx_h1 = _mm256_loadu_ps(x_hi.add(8));
                let vx_h2 = _mm256_loadu_ps(x_hi.add(16));
                let vx_h3 = _mm256_loadu_ps(x_hi.add(24));

                let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a)), vx_h0);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_a, 8))),
                    vx_h1,
                    s2,
                );
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b)), vx_h2, s2);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8))),
                    vx_h3,
                    s2,
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(vx_h0, vx_h1), _mm256_add_ps(vx_h2, vx_h3));
                acc = _mm256_fmadd_ps(s2, d2, acc);
                acc = _mm256_fmadd_ps(xsum2, min2, acc);

                q_off += 32;
                is += 2;
            }
        }
        *out_ptr.add(col) = hsum256_ps(acc);
    }
}

// ============================================================================
// AVX2 + FMA (+ F16C) Quantized GEMV Kernels (fallback when F16C unavailable)
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "f16c")]
#[inline]
pub(super) unsafe fn f16_bits_to_f32_hw(h: u16) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let v = _mm_cvtsi32_si128(h as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_q4_0_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 32;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);
    let sub8 = _mm_set1_epi8(8);

    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let vx0 = _mm256_loadu_ps(xb);
            let vx1 = _mm256_loadu_ps(xb.add(8));
            let vx2 = _mm256_loadu_ps(xb.add(16));
            let vx3 = _mm256_loadu_ps(xb.add(24));

            // Row 0
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(q0, mask0f), sub8);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f), sub8);
            let mut s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), vx0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                vx1,
                s0,
            );
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), vx2, s0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                vx3,
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);

            // Row 1 (reuses vx0..vx3 in registers)
            let blk1 = w1.add(b * 18);
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]);
            let d1 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h1)
            } else {
                f16_to_f32(h1)
            });
            let q1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let lo1 = _mm_sub_epi8(_mm_and_si128(q1, mask0f), sub8);
            let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), mask0f), sub8);
            let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), vx0);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))),
                vx1,
                s1,
            );
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), vx2, s1);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))),
                vx3,
                s1,
            );
            acc1 = _mm256_fmadd_ps(s1, d1, acc1);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        col += 2;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(q0, mask0f), sub8);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f), sub8);
            let mut s0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),
                _mm256_loadu_ps(xb),
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                _mm256_loadu_ps(xb.add(8)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),
                _mm256_loadu_ps(xb.add(16)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                _mm256_loadu_ps(xb.add(24)),
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_q8_0_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 32;
    let x_ptr = x.as_ptr();

    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let vx0 = _mm256_loadu_ps(xb);
            let vx1 = _mm256_loadu_ps(xb.add(8));
            let vx2 = _mm256_loadu_ps(xb.add(16));
            let vx3 = _mm256_loadu_ps(xb.add(24));

            // Row 0
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0a = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let q0b = _mm_loadu_si128(blk0.add(18) as *const __m128i);
            let mut s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)), vx0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))),
                vx1,
                s0,
            );
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)), vx2, s0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))),
                vx3,
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);

            // Row 1
            let blk1 = w1.add(b * 34);
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]);
            let d1 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h1)
            } else {
                f16_to_f32(h1)
            });
            let q1a = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let q1b = _mm_loadu_si128(blk1.add(18) as *const __m128i);
            let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)), vx0);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a, 8))),
                vx1,
                s1,
            );
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)), vx2, s1);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b, 8))),
                vx3,
                s1,
            );
            acc1 = _mm256_fmadd_ps(s1, d1, acc1);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        col += 2;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0a = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let q0b = _mm_loadu_si128(blk0.add(18) as *const __m128i);
            let mut s0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),
                _mm256_loadu_ps(xb),
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))),
                _mm256_loadu_ps(xb.add(8)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),
                _mm256_loadu_ps(xb.add(16)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))),
                _mm256_loadu_ps(xb.add(24)),
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn matvec_bf16_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let b0 = _mm_loadu_si128(w0.add(i * 2) as *const __m128i);
            let b1 = _mm_loadu_si128(w1.add(i * 2) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            acc1 = _mm256_fmadd_ps(vx, f1, acc1);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        while i < k {
            let xv = *x_ptr.add(i);
            let v0 = f32::from_bits(
                (u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]) as u32) << 16,
            );
            let v1 = f32::from_bits(
                (u16::from_le_bytes([*w1.add(i * 2), *w1.add(i * 2 + 1)]) as u32) << 16,
            );
            s0 += xv * v0;
            s1 += xv * v1;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        *out_ptr.add(col + 1) = s1;
        col += 2;
    }
    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let b0 = _mm_loadu_si128(w0.add(i * 2) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        while i < k {
            let v0 = f32::from_bits(
                (u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]) as u32) << 16,
            );
            s0 += *x_ptr.add(i) * v0;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn matvec_f16_avx2_f16c(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i * 2) as *const __m128i));
            let f1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            acc1 = _mm256_fmadd_ps(vx, f1, acc1);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        while i < k {
            let xv = *x_ptr.add(i);
            let v0 = f16_to_f32(u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]));
            let v1 = f16_to_f32(u16::from_le_bytes([*w1.add(i * 2), *w1.add(i * 2 + 1)]));
            s0 += xv * v0;
            s1 += xv * v1;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        *out_ptr.add(col + 1) = s1;
        col += 2;
    }
    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        while i < k {
            let v0 = f16_to_f32(u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]));
            s0 += *x_ptr.add(i) * v0;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(super) fn get_scale_min_k4_cpu(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_q4_k_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 256;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);

    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = &w_row[b * 144..(b + 1) * 144];
            let hd = u16::from_le_bytes([blk[0], blk[1]]);
            let hdm = u16::from_le_bytes([blk[2], blk[3]]);
            let d = if use_f16c {
                f16_bits_to_f32_hw(hd)
            } else {
                f16_to_f32(hd)
            };
            let dmin = if use_f16c {
                f16_bits_to_f32_hw(hdm)
            } else {
                f16_to_f32(hdm)
            };
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xb_base = x_ptr.add(b * 256);

            let mut is = 0usize;
            let mut q_off = 0usize;
            for j in (0..256).step_by(64) {
                let (sc1, m1) = get_scale_min_k4_cpu(is, scales);
                let (sc2, m2) = get_scale_min_k4_cpu(is + 1, scales);
                let d1 = _mm256_set1_ps(d * sc1 as f32);
                let min1 = _mm256_set1_ps(-(dmin * m1 as f32));
                let d2 = _mm256_set1_ps(d * sc2 as f32);
                let min2 = _mm256_set1_ps(-(dmin * m2 as f32));

                let qa = _mm_loadu_si128(qs_ptr.add(q_off) as *const __m128i);
                let qb = _mm_loadu_si128(qs_ptr.add(q_off + 16) as *const __m128i);

                let lo_a = _mm_and_si128(qa, mask0f);
                let lo_b = _mm_and_si128(qb, mask0f);
                let hi_a = _mm_and_si128(_mm_srli_epi16(qa, 4), mask0f);
                let hi_b = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);

                let x_lo = xb_base.add(j);
                let x_hi = xb_base.add(j + 32);

                let vx_l0 = _mm256_loadu_ps(x_lo);
                let vx_l1 = _mm256_loadu_ps(x_lo.add(8));
                let vx_l2 = _mm256_loadu_ps(x_lo.add(16));
                let vx_l3 = _mm256_loadu_ps(x_lo.add(24));

                let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a)), vx_l0);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_a, 8))),
                    vx_l1,
                    s1,
                );
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b)), vx_l2, s1);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8))),
                    vx_l3,
                    s1,
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(vx_l0, vx_l1), _mm256_add_ps(vx_l2, vx_l3));
                acc = _mm256_fmadd_ps(s1, d1, acc);
                acc = _mm256_fmadd_ps(xsum1, min1, acc);

                let vx_h0 = _mm256_loadu_ps(x_hi);
                let vx_h1 = _mm256_loadu_ps(x_hi.add(8));
                let vx_h2 = _mm256_loadu_ps(x_hi.add(16));
                let vx_h3 = _mm256_loadu_ps(x_hi.add(24));

                let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a)), vx_h0);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_a, 8))),
                    vx_h1,
                    s2,
                );
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b)), vx_h2, s2);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8))),
                    vx_h3,
                    s2,
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(vx_h0, vx_h1), _mm256_add_ps(vx_h2, vx_h3));
                acc = _mm256_fmadd_ps(s2, d2, acc);
                acc = _mm256_fmadd_ps(xsum2, min2, acc);

                q_off += 32;
                is += 2;
            }
        }
        *out_ptr.add(col) = hsum256_ps(acc);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot4_f32_avx2(
    a0: *const f32,
    a1: *const f32,
    a2: *const f32,
    a3: *const f32,
    w: *const f32,
    k: usize,
) -> (f32, f32, f32, f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let k8 = k & !7;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;
    while i < k8 {
        let vw = _mm256_loadu_ps(w.add(i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0.add(i)), vw, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1.add(i)), vw, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2.add(i)), vw, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3.add(i)), vw, acc3);
        i += 8;
    }
    let mut s0 = hsum256_ps(acc0);
    let mut s1 = hsum256_ps(acc1);
    let mut s2 = hsum256_ps(acc2);
    let mut s3 = hsum256_ps(acc3);
    while i < k {
        let wv = *w.add(i);
        s0 += *a0.add(i) * wv;
        s1 += *a1.add(i) * wv;
        s2 += *a2.add(i) * wv;
        s3 += *a3.add(i) * wv;
        i += 1;
    }
    (s0, s1, s2, s3)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn matvec_nt_avx2(x: &[f32], w: &[f32], out: &mut [f32], n: usize, k: usize) {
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

#[cfg(target_arch = "x86")]
use std::arch::x86::__m256 as ArchM256;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m256 as ArchM256;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum256_ps(v: ArchM256) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = dst.len();
    let n8 = n & !7;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    while i < n8 {
        let vd = _mm256_loadu_ps(dp.add(i));
        let vr = _mm256_fmadd_ps(vs, _mm256_loadu_ps(sp.add(i)), vd);
        _mm256_storeu_ps(dp.add(i), vr);
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_f32_f16_avx2_f16c(a: &[f32], b: &[u16]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = a.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i < n16 {
        let vh0 = _mm_loadu_si128(bp.add(i) as *const __m128i);
        let vh1 = _mm_loadu_si128(bp.add(i + 8) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_cvtph_ps(vh0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_cvtph_ps(vh1), acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i < n8 {
        let vh = _mm_loadu_si128(bp.add(i) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_cvtph_ps(vh), acc0);
        i += 8;
    }
    let mut s = hsum256_ps(acc0);
    while i < n {
        s += *ap.add(i) * f16_to_f32(*bp.add(i));
        i += 1;
    }
    s
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_f32_f16_avx2_f16c(dst: &mut [f32], src: &[u16], scale: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = dst.len();
    let n8 = n & !7;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    while i < n8 {
        let vh = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(vh);
        let vd = _mm256_loadu_ps(dp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, vf, vd));
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * f16_to_f32(*sp.add(i));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_f32_q8_0_avx2_f16c(a: &[f32], b: &[u8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let nb = a.len() / 32;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    for blk in 0..nb {
        let blk_ptr = bp.add(blk * 34);
        let d_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits as i32)));
        let vd = _mm256_set1_ps(d);
        let qp = blk_ptr.add(2);
        let xp = ap.add(blk * 32);

        let mut bsum = _mm256_setzero_ps();
        for sub in 0..4 {
            let q8 = _mm_loadl_epi64(qp.add(sub * 8) as *const __m128i);
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            bsum = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp.add(sub * 8)), bsum);
        }
        acc = _mm256_fmadd_ps(bsum, vd, acc);
    }
    hsum256_ps(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_f32_q8_0_avx2_f16c(dst: &mut [f32], src: &[u8], scale: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let nb = dst.len() / 32;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    for blk in 0..nb {
        let blk_ptr = sp.add(blk * 34);
        let d_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits as i32)));
        let vs = _mm256_set1_ps(scale * d);
        let qp = blk_ptr.add(2);
        let out_p = dp.add(blk * 32);

        for sub in 0..4 {
            let q8 = _mm_loadl_epi64(qp.add(sub * 8) as *const __m128i);
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            let vd = _mm256_loadu_ps(out_p.add(sub * 8));
            _mm256_storeu_ps(out_p.add(sub * 8), _mm256_fmadd_ps(vs, qf, vd));
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn dequant_f16_slice_avx2_f16c(src: &[u16], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = src.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i < n16 {
        let vh0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let vh1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
        _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(vh0));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_cvtph_ps(vh1));
        i += 16;
    }
    while i < n8 {
        let vh = _mm_loadu_si128(sp.add(i) as *const __m128i);
        _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(vh));
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn dequant_q8_0_slice_avx2_f16c(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let nb = dst.len() / 32;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for blk in 0..nb {
        let blk_ptr = sp.add(blk * 34);
        let d_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits as i32)));
        let vd = _mm256_set1_ps(d);
        let qp = blk_ptr.add(2);
        let out_p = dp.add(blk * 32);
        for sub in 0..4 {
            let q8 = _mm_loadl_epi64(qp.add(sub * 8) as *const __m128i);
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(out_p.add(sub * 8), _mm256_mul_ps(vd, qf));
        }
    }
}
