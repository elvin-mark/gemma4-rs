//! High-performance multi-threaded CPU kernels with a persistent zero-dependency thread pool
//! and runtime-dispatched AVX2+FMA(+F16C) / ARM64 NEON SIMD direct quantized GEMV/GEMM
//! (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`).

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
mod ops;
mod pool;
mod quant;

pub use ops::{
    axpy_f32, axpy_f32_f16, axpy_f32_q8_0, causal_gqa_attention, causal_gqa_attention_kv,
    diffusion_canvas_gqa_attention_kv, dot_f32, dot_f32_f16, dot_f32_q8_0, geglu,
    gelu_pytorch_tanh, layernorm_no_bias, matmul_nt, quantize_row_q8_0_bytes, rmsnorm, silu,
    softmax_inplace, vision_attention, CpuKvRef,
};
pub use pool::{default_cpu_threads, parallel_for};
pub use quant::{argmax_matvec_quantized, matmul_nt_quantized, mlp_gate_up_geglu_quantized};

#[cfg(test)]
mod tests {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    use super::avx2::*;
    use super::quant::dot_quantized_row_scalar;
    use super::*;
    use crate::formats::gguf::GgmlType;
    use crate::formats::safetensors::f16_to_f32;
    use std::sync::atomic::{AtomicUsize, Ordering};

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

    #[test]
    fn avx2_quant_matches_scalar_all_types() {
        for (qtype, m, n, k) in [
            (GgmlType::Q4_0, 1, 65, 256),
            (GgmlType::Q4_0, 5, 65, 256),
            (GgmlType::Q8_0, 1, 65, 256),
            (GgmlType::Q8_0, 5, 65, 256),
            (GgmlType::Q4K, 1, 33, 512),
            (GgmlType::BF16, 1, 35, 130),
            (GgmlType::F16, 1, 35, 130),
        ] {
            let rb = qtype.row_bytes(k);
            let mut raw = vec![0u8; n * rb];
            let ts = qtype.type_size();
            for (i, b) in raw.iter_mut().enumerate() {
                let off = i % ts;
                *b = match qtype {
                    GgmlType::BF16 => {
                        if off == 1 {
                            0x3F
                        } else {
                            ((i * 17 + 3) & 0xFF) as u8
                        }
                    }
                    GgmlType::F16 => {
                        if off == 1 {
                            0x38
                        } else {
                            ((i * 19 + 5) & 0xFF) as u8
                        }
                    }
                    GgmlType::Q4K => match off {
                        0 | 2 => 0x00,
                        1 | 3 => 0x34,
                        _ => ((i * 29 + 11) & 0xFF) as u8,
                    },
                    _ => match off {
                        0 => 0x00,
                        1 => 0x38,
                        _ => ((i * 31 + 7) & 0xFF) as u8,
                    },
                };
            }
            let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.03).sin()).collect();
            let got = matmul_nt_quantized(&a, &raw, qtype, m, n, k, 4);
            let mut scratch = vec![0.0f32; k];
            let mut expected_all = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    expected_all[r * n + c] = dot_quantized_row_scalar(
                        &a[r * k..(r + 1) * k],
                        &raw[c * rb..(c + 1) * rb],
                        qtype,
                        &mut scratch,
                    );
                }
            }
            if matches!(qtype, GgmlType::Q4_0 | GgmlType::Q8_0) {
                // Verify exact bit-level agreement with scalar Q8_0-quantized dot product (< 1e-4)
                // AND cosine similarity > 0.9999 vs F32-input scalar reference.
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
                {
                    let qi = quantize_inputs_q8_0(&a, m, k, qtype == GgmlType::Q4_0);
                    let nb = k / 32;
                    for r in 0..m {
                        for c in 0..n {
                            let w_row = &raw[c * rb..(c + 1) * rb];
                            let mut ref_q8 = 0.0f32;
                            for b in 0..nb {
                                let dx = qi.ds[r * nb + b];
                                let xq = &qi.qs[r * k + b * 32..r * k + (b + 1) * 32];
                                if qtype == GgmlType::Q4_0 {
                                    let blk = &w_row[b * 18..(b + 1) * 18];
                                    let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                                    let mut isum = 0i32;
                                    for i in 0..16 {
                                        let v0 = (blk[2 + i] & 0x0F) as i32 - 8;
                                        let v1 = (blk[2 + i] >> 4) as i32 - 8;
                                        isum += v0 * xq[i] as i32 + v1 * xq[i + 16] as i32;
                                    }
                                    ref_q8 += (dw * dx) * isum as f32;
                                } else {
                                    let blk = &w_row[b * 34..(b + 1) * 34];
                                    let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                                    let mut isum = 0i32;
                                    for i in 0..32 {
                                        isum += (blk[2 + i] as i8) as i32 * xq[i] as i32;
                                    }
                                    ref_q8 += (dw * dx) * isum as f32;
                                }
                            }
                            let diff = (got[r * n + c] - ref_q8).abs();
                            assert!(
                                diff < 1e-4 + 1e-5 * ref_q8.abs(),
                                "{qtype:?} m={m} [{r},{c}]: avx2={} ref_q8={ref_q8} diff={diff}",
                                got[r * n + c]
                            );
                        }
                    }
                }
                let dot_eg: f64 = got
                    .iter()
                    .zip(expected_all.iter())
                    .map(|(&g, &e)| g as f64 * e as f64)
                    .sum();
                let ng: f64 = got.iter().map(|&g| (g as f64).powi(2)).sum::<f64>().sqrt();
                let ne: f64 = expected_all
                    .iter()
                    .map(|&e| (e as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let cos = dot_eg / (ng * ne + 1e-12);
                assert!(
                    cos > 0.9999,
                    "{qtype:?} m={m}: cosine vs f32 scalar too low: {cos}"
                );
            } else {
                for r in 0..m {
                    for c in 0..n {
                        let expected = expected_all[r * n + c];
                        let diff = (got[r * n + c] - expected).abs();
                        let tol = 1e-3 + 1e-5 * expected.abs();
                        assert!(
                            diff < tol,
                            "{qtype:?} m={m} [{r},{c}]: got={} expected={} diff={diff}",
                            got[r * n + c],
                            expected
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_0_quantization_and_integer_dots_match_exact_integer_math() {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c"))
        {
            return;
        }
        let k = 256usize;
        let x: Vec<f32> = (0..k)
            .map(|i| ((i as f32) * 0.07 - 3.5).sin() * 2.5)
            .collect();
        let qi = quantize_inputs_q8_0(&x, 1, k, true);
        for b in 0..k / 32 {
            let xb = &x[b * 32..(b + 1) * 32];
            let amax = xb.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            assert!((qi.ds[b] - d).abs() < 1e-6);
            for i in 0..32 {
                let expected = (xb[i] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                assert!(
                    (qi.qs[b * 32 + i] as i32 - expected as i32).abs() <= 1,
                    "block {b} idx {i}: got {} expected {expected}",
                    qi.qs[b * 32 + i]
                );
            }
            for l in 0..8 {
                let s: i32 = (0..4).map(|j| qi.qs[b * 32 + l * 4 + j] as i32).sum();
                assert_eq!(qi.bias[b * 8 + l], 8 * s);
            }
        }
    }

    #[test]
    fn thread_pool_stress_varying_threads() {
        for iter in 0..2000usize {
            let tasks = (iter % 31) + 1;
            let threads = (iter % 16) + 1;
            let sum = AtomicUsize::new(0);
            parallel_for(tasks, threads, |i| {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::SeqCst), tasks * (tasks + 1) / 2);
        }
    }

    #[test]
    fn thread_pool_recovers_cleanly_from_panics() {
        // Trigger a panic inside a task (may run on caller or worker thread) and verify
        // no UAF/deadlock occurs and subsequent parallel_for calls succeed.
        for panic_idx in [0usize, 1, 7] {
            let res = std::panic::catch_unwind(|| {
                parallel_for(16, 4, |i| {
                    if i == panic_idx {
                        panic!("intentional test panic at {i}");
                    }
                });
            });
            assert!(res.is_err());
        }

        let sum = AtomicUsize::new(0);
        parallel_for(32, 4, |i| {
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::SeqCst), 32 * 33 / 2);
    }

    #[test]
    fn causal_gqa_decode_split_kv_matches_naive_full_and_sliding_ring() {
        let num_heads = 8;
        let num_kv_heads = 2;
        let kv_groups = num_heads / num_kv_heads;
        let head_dim = 64;
        let total_kv = 600;
        let past_len = total_kv - 1;

        let q: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let k_lin: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();
        let v_lin: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();

        // Reference naive computation
        let naive = |k: &[f32], v: &[f32], sw: Option<usize>, ring_cap: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; num_heads * head_dim];
            let ki_end = (past_len + 1).min(total_kv);
            let ki_start = match sw {
                Some(w) if past_len + 1 > w => past_len + 1 - w,
                _ => 0,
            };
            for h in 0..num_heads {
                let kvh = h / kv_groups;
                let qv = &q[h * head_dim..(h + 1) * head_dim];
                let mut scores = vec![0.0f32; ki_end - ki_start];
                for (j, ki) in (ki_start..ki_end).enumerate() {
                    let slot = if ring_cap > 0 { ki % ring_cap } else { ki };
                    let kv = &k[(slot * num_kv_heads + kvh) * head_dim
                        ..(slot * num_kv_heads + kvh + 1) * head_dim];
                    scores[j] = dot_f32(qv, kv);
                }
                softmax_inplace(&mut scores);
                let ov = &mut out[h * head_dim..(h + 1) * head_dim];
                for (j, ki) in (ki_start..ki_end).enumerate() {
                    let slot = if ring_cap > 0 { ki % ring_cap } else { ki };
                    let vv = &v[(slot * num_kv_heads + kvh) * head_dim
                        ..(slot * num_kv_heads + kvh + 1) * head_dim];
                    axpy_f32(ov, vv, scores[j]);
                }
            }
            out
        };

        // 1. Full attention across multiple threads / splits
        let got_full = causal_gqa_attention(
            &q,
            &k_lin,
            &v_lin,
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            8,
        );
        let exp_full = naive(&k_lin, &v_lin, None, 0);
        for (a, b) in got_full.iter().zip(exp_full.iter()) {
            assert!((a - b).abs() < 1e-5, "full attn mismatch: got {a} exp {b}");
        }

        // 2. Sliding-window ring buffer with wrap-around
        let sw = 256;
        let ring_cap = 320;
        let mut k_ring = vec![0.0f32; ring_cap * num_kv_heads * head_dim];
        let mut v_ring = vec![0.0f32; ring_cap * num_kv_heads * head_dim];
        let kv_dim = num_kv_heads * head_dim;
        for ki in 0..total_kv {
            let slot = ki % ring_cap;
            k_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&k_lin[ki * kv_dim..(ki + 1) * kv_dim]);
            v_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&v_lin[ki * kv_dim..(ki + 1) * kv_dim]);
        }
        let got_sw = causal_gqa_attention(
            &q,
            &k_ring,
            &v_ring,
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(sw),
            None,
            ring_cap,
            8,
        );
        let exp_sw = naive(&k_ring, &v_ring, Some(sw), ring_cap);
        for (a, b) in got_sw.iter().zip(exp_sw.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "sliding ring mismatch: got {a} exp {b}"
            );
        }

        // Also verify F16 and Q8_0 CPU KV attention closely match F32 reference
        let k_f16: Vec<u16> = k_lin
            .iter()
            .map(|&x| crate::formats::safetensors::f32_to_f16(x))
            .collect();
        let v_f16: Vec<u16> = v_lin
            .iter()
            .map(|&x| crate::formats::safetensors::f32_to_f16(x))
            .collect();
        let got_f16 = causal_gqa_attention_kv(
            &q,
            CpuKvRef::F16(&k_f16, &v_f16),
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            4,
        );
        let max_f16 = got_f16
            .iter()
            .zip(exp_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_f16 < 1e-3, "CPU F16 KV attention max_diff={max_f16}");

        let mut k_q8 = vec![0u8; (k_lin.len() / 32) * 34];
        let mut v_q8 = vec![0u8; (v_lin.len() / 32) * 34];
        quantize_row_q8_0_bytes(&k_lin, &mut k_q8);
        quantize_row_q8_0_bytes(&v_lin, &mut v_q8);
        let got_q8 = causal_gqa_attention_kv(
            &q,
            CpuKvRef::Q8_0(&k_q8, &v_q8),
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            4,
        );
        let max_q8 = got_q8
            .iter()
            .zip(exp_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q8 < 5e-3, "CPU Q8_0 KV attention max_diff={max_q8}");
    }
}
