use gemma4_rs::backend::{Backend, DevicePreference, WeightMatrix};

#[test]
fn cpu_and_gpu_backends_match_if_gpu_available() {
    use gemma4_rs::formats::gguf::GgmlType;

    let cpu = Backend::new(DevicePreference::Cpu).unwrap();
    let Ok(gpu) = Backend::new(DevicePreference::Gpu) else {
        return; // Skip GPU parity check on machines without CUDA/Vulkan
    };
    eprintln!("Testing GPU parity on: {}", gpu.name());

    let check = |name: &str, a: &[f32], b: &[f32], tol: f32| {
        assert_eq!(a.len(), b.len(), "{name}: length mismatch");
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{name}: CPU/GPU mismatch max_diff={max_diff} (tol={tol}) cpu[..4]={:?} gpu[..4]={:?}",
            &a[..a.len().min(4)],
            &b[..b.len().min(4)]
        );
        eprintln!("  [PASS] {name}: max_diff={max_diff:.2e}");
    };
    let check_cos = |name: &str, a: &[f32], b: &[f32], min_cos: f64| {
        assert_eq!(a.len(), b.len(), "{name}: length mismatch");
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos >= min_cos,
            "{name}: CPU/GPU cosine mismatch cos={cos:.6} (min={min_cos}) max_diff={max_diff:.2e}"
        );
        eprintln!("  [PASS] {name}: cos={cos:.6} max_diff={max_diff:.2e}");
    };

    // 1. F32 matvec (m=1) & matmul (m=17, non-multiple of 16)
    for (m, n, k) in [(1, 128, 2816), (17, 128, 2816), (64, 768, 768)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w_data: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let w_cpu = WeightMatrix::new(n, k, w_data.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::new(n, k, w_data, &gpu).unwrap();
        check(
            &format!("f32_linear({m}x{n}x{k})"),
            &cpu.linear(&x, &w_cpu, None, m),
            &gpu.linear(&x, &w_gpu, None, m),
            1e-3,
        );
    }

    // 2. Q4_0 packed slices (MoE experts with non-zero byte_offset)
    {
        let num_experts = 16usize;
        let out_f = 64usize;
        let in_f = 704usize;
        let slice_bytes = out_f * GgmlType::Q4_0.row_bytes(in_f);
        let mut raw = vec![0u8; num_experts * slice_bytes];
        for (i, b) in raw.iter_mut().enumerate() {
            // Deterministic non-NaN f16 scale (0x3800 = 0.5) at every 18-byte block start
            let off = i % 18;
            *b = match off {
                0 => 0x00,
                1 => 0x38,
                _ => ((i * 37 + 13) & 0xFF) as u8,
            };
        }
        let exps_cpu = WeightMatrix::from_quantized_packed_slices(
            num_experts,
            out_f,
            in_f,
            GgmlType::Q4_0,
            &raw,
            &cpu,
        )
        .unwrap();
        let exps_gpu = WeightMatrix::from_quantized_packed_slices(
            num_experts,
            out_f,
            in_f,
            GgmlType::Q4_0,
            &raw,
            &gpu,
        )
        .unwrap();
        let x: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.03).sin()).collect();
        for e in [0, 1, 7, 15] {
            check_cos(
                &format!("q4_0_packed_slice[expert={e}]"),
                &cpu.linear(&x, &exps_cpu[e], None, 1),
                &gpu.linear(&x, &exps_gpu[e], None, 1),
                0.9995,
            );
        }
    }

    // 3. Q8_0 multi-row (vision / lm_head)
    {
        let (m, n, k) = (17, 128, 768);
        let raw_bytes = n * GgmlType::Q8_0.row_bytes(k);
        let mut raw = vec![0u8; raw_bytes];
        for (i, b) in raw.iter_mut().enumerate() {
            let off = i % 34;
            *b = match off {
                0 => 0x00,
                1 => 0x34,
                _ => ((i * 29 + 7) & 0xFF) as u8,
            };
        }
        let w_cpu = WeightMatrix::from_quantized(n, k, GgmlType::Q8_0, raw.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::from_quantized(n, k, GgmlType::Q8_0, raw, &gpu).unwrap();
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.05).cos()).collect();
        check_cos(
            "q8_0_linear(17x128x768)",
            &cpu.linear(&x, &w_cpu, None, m),
            &gpu.linear(&x, &w_gpu, None, m),
            0.9998,
        );
    }

    // 4. RMSNorm (rows * dim >= 65536) with & without weight
    for with_w in [false, true] {
        let (rows, dim) = (32, 2816);
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 1.0 + ((i as f32) * 0.02).cos() * 0.1)
            .collect();
        let w_opt = if with_w { Some(w.as_slice()) } else { None };
        check(
            &format!("rmsnorm(with_w={with_w})"),
            &cpu.rmsnorm(&x, w_opt, rows, dim, 1e-6),
            &gpu.rmsnorm(&x, w_opt, rows, dim, 1e-6),
            1e-4,
        );
    }

    // 5. GeGLU (len >= 65536)
    {
        let len = 65_536;
        let g: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.01).sin() * 2.0).collect();
        let u: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.02).cos()).collect();
        check(
            "geglu(gelu)",
            &cpu.geglu(&g, &u, false),
            &gpu.geglu(&g, &u, false),
            1e-4,
        );
    }

    // 6. Bidirectional vision attention with padding mask (head_dim=64 and head_dim=72)
    for (num_patches, num_heads, num_kv_heads, head_dim) in [(48, 12, 12, 64), (36, 16, 16, 72)] {
        let q: Vec<f32> = (0..num_patches * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let k: Vec<f32> = (0..num_patches * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();
        let v: Vec<f32> = (0..num_patches * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let pad: Vec<bool> = (0..num_patches).map(|i| i >= num_patches - 8).collect();
        check(
            &format!("vision_attn({num_patches}p,{num_heads}h,{head_dim}d)"),
            &cpu.vision_attention(
                &q,
                &k,
                &v,
                &pad,
                num_patches,
                num_heads,
                num_kv_heads,
                head_dim,
            ),
            &gpu.vision_attention(
                &q,
                &k,
                &v,
                &pad,
                num_patches,
                num_heads,
                num_kv_heads,
                head_dim,
            ),
            1e-4,
        );
    }

    // 7. All quantized matvec formats (F16, BF16, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K)
    for qtype in [
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ] {
        let (m, n, k) = (3, 37, 256);
        let rb = qtype.row_bytes(k);
        let ts = qtype.type_size();
        let mut raw = vec![0u8; n * rb];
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
                GgmlType::Q4K | GgmlType::Q5K => match off {
                    0 | 2 => 0x00,
                    1 | 3 => 0x34,
                    _ => ((i * 29 + 11) & 0xFF) as u8,
                },
                GgmlType::Q6K => match off {
                    208 => 0x00,
                    209 => 0x34,
                    _ => ((i * 23 + 9) & 0xFF) as u8,
                },
                _ => match off {
                    0 | 2 => 0x00,
                    1 | 3 => 0x34,
                    _ => ((i * 31 + 7) & 0xFF) as u8,
                },
            };
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.021).sin() * 0.25)
            .collect();
        let w_cpu = WeightMatrix::from_quantized(n, k, qtype, raw.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::from_quantized(n, k, qtype, raw, &gpu).unwrap();
        check(
            &format!("quant_{qtype:?}(3x37x256)"),
            &cpu.linear(&x, &w_cpu, None, m),
            &gpu.linear(&x, &w_gpu, None, m),
            5e-3,
        );
    }

    // 8. Fused dense MLP (`mlp_geglu`) & Fused MoE top-K (`moe_top_k`)
    {
        let (hidden, inter) = (256, 128);
        let mk_q4 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * GgmlType::Q4_0.row_bytes(cols)];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = match i % 18 {
                    0 => 0x00,
                    1 => 0x34,
                    _ => ((i * 37 + seed) & 0xFF) as u8,
                };
            }
            raw
        };
        let g_raw = mk_q4(inter, hidden, 11);
        let u_raw = mk_q4(inter, hidden, 23);
        let d_raw = mk_q4(hidden, inter, 37);
        let g_cpu =
            WeightMatrix::from_quantized(inter, hidden, GgmlType::Q4_0, g_raw.clone(), &cpu)
                .unwrap();
        let u_cpu =
            WeightMatrix::from_quantized(inter, hidden, GgmlType::Q4_0, u_raw.clone(), &cpu)
                .unwrap();
        let d_cpu =
            WeightMatrix::from_quantized(hidden, inter, GgmlType::Q4_0, d_raw.clone(), &cpu)
                .unwrap();
        let g_gpu =
            WeightMatrix::from_quantized(inter, hidden, GgmlType::Q4_0, g_raw, &gpu).unwrap();
        let u_gpu =
            WeightMatrix::from_quantized(inter, hidden, GgmlType::Q4_0, u_raw, &gpu).unwrap();
        let d_gpu =
            WeightMatrix::from_quantized(hidden, inter, GgmlType::Q4_0, d_raw, &gpu).unwrap();
        let x: Vec<f32> = (0..3 * hidden)
            .map(|i| ((i as f32) * 0.03).sin() * 0.5)
            .collect();
        check_cos(
            "fused_mlp_geglu(m=3)",
            &cpu.mlp_geglu(&x, &g_cpu, &u_cpu, &d_cpu, 3, false),
            &gpu.mlp_geglu(&x, &g_gpu, &u_gpu, &d_gpu, 3, false),
            0.999,
        );

        let (num_exp, moe_inter) = (16, 64);
        let gu_raw = mk_q4(num_exp * 2 * moe_inter, hidden, 41);
        let dn_raw = mk_q4(num_exp * hidden, moe_inter, 53);
        let gu_cpu = WeightMatrix::from_quantized_packed_slices(
            num_exp,
            2 * moe_inter,
            hidden,
            GgmlType::Q4_0,
            &gu_raw,
            &cpu,
        )
        .unwrap();
        let dn_cpu = WeightMatrix::from_quantized_packed_slices(
            num_exp,
            hidden,
            moe_inter,
            GgmlType::Q4_0,
            &dn_raw,
            &cpu,
        )
        .unwrap();
        let gu_gpu = WeightMatrix::from_quantized_packed_slices(
            num_exp,
            2 * moe_inter,
            hidden,
            GgmlType::Q4_0,
            &gu_raw,
            &gpu,
        )
        .unwrap();
        let dn_gpu = WeightMatrix::from_quantized_packed_slices(
            num_exp,
            hidden,
            moe_inter,
            GgmlType::Q4_0,
            &dn_raw,
            &gpu,
        )
        .unwrap();
        let x_tok: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.05).cos() * 0.5)
            .collect();
        let exp_ids = [1u32, 4, 9, 15];
        let exp_wts = [0.4f32, 0.3, 0.2, 0.1];
        check_cos(
            "fused_moe_top_k(k=4)",
            &cpu.moe_top_k(
                &x_tok, &gu_cpu, &dn_cpu, &exp_ids, &exp_wts, moe_inter, false,
            ),
            &gpu.moe_top_k(
                &x_tok, &gu_gpu, &dn_gpu, &exp_ids, &exp_wts, moe_inter, false,
            ),
            0.999,
        );
    }

    // 9. Large-N (N=1029, odd >= 1024) single-token Q4_0 & Q8_0 GEMV (exercises CUDA matvec_quant_2row)
    for (qtype, blk_sz) in [(GgmlType::Q4_0, 18usize), (GgmlType::Q8_0, 34usize)] {
        let (n, k) = (1029usize, 512usize);
        let mut raw = vec![0u8; n * qtype.row_bytes(k)];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = match i % blk_sz {
                0 => 0x00,
                1 => 0x34,
                _ => ((i * 29 + 17) & 0xFF) as u8,
            };
        }
        let w_cpu = WeightMatrix::from_quantized(n, k, qtype, raw.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::from_quantized(n, k, qtype, raw, &gpu).unwrap();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.041).sin()).collect();
        check_cos(
            &format!("matvec_2row_{qtype:?}(1x{n}x{k})"),
            &cpu.linear(&x, &w_cpu, None, 1),
            &gpu.linear(&x, &w_gpu, None, 1),
            0.9995,
        );
    }

    // 10. CUDA-specific FlashDecoding GQA attention (head_dim=256/512, sliding/full/vision-bidir)
    //     and two-stage softcap + argmax parity
    if let Backend::Cuda(cu) = &gpu {
        use gemma4_rs::backend::cpu::causal_gqa_attention;

        // 10a. Sliding window decode (head_dim=256)
        {
            let (sl, pl, tkv, nh, nkvh, hd, win) = (1, 40, 41, 8, 2, 256, Some(16));
            let q: Vec<f32> = (0..sl * nh * hd)
                .map(|i| ((i as f32) * 0.017).sin() * 0.2)
                .collect();
            let k: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();
            let ref_o =
                causal_gqa_attention(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, win, None, 0, 4);
            let gpu_o = cu
                .gqa_attention_host(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, win, None)
                .unwrap();
            check("cuda_gqa_sliding_decode(hd=256)", &ref_o, &gpu_o, 1e-4);
        }

        // 10a-2. Long-context GQA KV-head grouped decode (kv_len >= 256, kv_groups = 4, 6, 8, 16)
        for (label, nh, nkvh, hd, tkv) in [
            ("gqa4_hd256", 8, 2, 256, 300),
            ("gqa6_tail_hd256", 12, 2, 256, 300),
            ("gqa8_hd512", 16, 2, 512, 320),
            ("gqa16_hd512", 16, 1, 512, 300),
        ] {
            let (sl, pl) = (1, tkv - 1);
            let q: Vec<f32> = (0..sl * nh * hd)
                .map(|i| ((i as f32) * 0.017).sin() * 0.2)
                .collect();
            let k: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();
            let ref_o =
                causal_gqa_attention(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, None, None, 0, 4);
            let gpu_o = cu
                .gqa_attention_host(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, None, None)
                .unwrap();
            check(&format!("cuda_gqa_grouped_{label}"), &ref_o, &gpu_o, 1e-4);
        }

        // 10b. Full attention prefill (head_dim=512)
        {
            let (sl, pl, tkv, nh, nkvh, hd) = (9, 0, 9, 8, 2, 512);
            let q: Vec<f32> = (0..sl * nh * hd)
                .map(|i| ((i as f32) * 0.013).sin() * 0.15)
                .collect();
            let k: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.019).cos() * 0.15)
                .collect();
            let v: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.029).sin() * 0.3)
                .collect();
            let ref_o =
                causal_gqa_attention(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, None, None, 0, 4);
            let gpu_o = cu
                .gqa_attention_host(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, None, None)
                .unwrap();
            check("cuda_gqa_full_prefill(hd=512)", &ref_o, &gpu_o, 1e-4);
        }

        // 10c. Vision bidirectional sliding attention
        {
            let (sl, pl, tkv, nh, nkvh, hd, win) = (12, 0, 12, 8, 2, 256, Some(8));
            let q: Vec<f32> = (0..sl * nh * hd)
                .map(|i| ((i as f32) * 0.011).sin() * 0.2)
                .collect();
            let k: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.017).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..tkv * nkvh * hd)
                .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                .collect();
            let bids = vec![-1, -1, 0, 0, 0, 0, 0, -1, 1, 1, 1, -1];
            let ref_o = causal_gqa_attention(
                &q,
                &k,
                &v,
                sl,
                pl,
                tkv,
                nh,
                nkvh,
                hd,
                win,
                Some(&bids),
                0,
                4,
            );
            let gpu_o = cu
                .gqa_attention_host(&q, &k, &v, sl, pl, tkv, nh, nkvh, hd, win, Some(&bids))
                .unwrap();
            check("cuda_gqa_vision_bidir(hd=256)", &ref_o, &gpu_o, 1e-4);
        }

        // 10d. On-GPU softcap + two-stage argmax (small vocab & full 262,144 vocab)
        for (vocab, peak_idx) in [(64usize, 47usize), (262_144usize, 198_765usize)] {
            let mut logits: Vec<f32> = (0..vocab)
                .map(|i| ((i as f32) * 0.013).sin() * 12.0)
                .collect();
            logits[peak_idx] = 27.5;
            let got = cu.softcap_argmax_host(&logits, Some(30.0)).unwrap();
            assert_eq!(
                got as usize, peak_idx,
                "cuda_argmax(vocab={vocab}): got {got} expected {peak_idx}"
            );
            eprintln!("  [PASS] cuda_softcap_argmax(vocab={vocab}): idx={got}");
        }
    }
}

#[test]
fn end_to_end_decoder_cpu_vs_gpu_parity() {
    use gemma4_rs::model::Gemma4Model;

    let Ok(_gpu_probe) = Backend::new(DevicePreference::Gpu) else {
        return;
    };

    // Deterministic minimal SafeTensors writer for in-test dummy Gemma 4 models
    let write_st = |path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]| {
        let mut offset = 0usize;
        let mut entries = Vec::new();
        let mut body = Vec::new();
        for (name, shape, data) in tensors {
            let nbytes = data.len() * 4;
            let end = offset + nbytes;
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{end}]}}"
            ));
            for &v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            offset = end;
        }
        let header = format!("{{{}}}", entries.join(","));
        let hbytes = header.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + body.len());
        file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hbytes);
        file_bytes.extend_from_slice(&body);
        std::fs::write(path, file_bytes).unwrap();
    };

    let det_vec = |len: usize, seed: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..len)
            .map(|i| bias + scale * (((i + seed * 131) as f32) * 0.037).sin())
            .collect()
    };

    let tmp_root = std::env::temp_dir().join(format!("gemma4_e2e_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);

    // Variant A: E2B-style (PLE + KV sharing + sliding + full)
    // Variant B: 26B-A4B-style (MoE + k_eq_v + sliding + full)
    for (variant, is_moe) in [("e2b_ple_kvshare", false), ("moe_keqv", true)] {
        let dir = tmp_root.join(variant);
        std::fs::create_dir_all(&dir).unwrap();
        let (vocab, hidden, inter, num_layers, nh, nkvh, n_g_kvh, hd, ghd, ple_dim, shared_kv) =
            if is_moe {
                (128usize, 64, 64, 2, 4, 2, 1, 32, 64, 0, 0)
            } else {
                (128usize, 64, 64, 4, 4, 2, 1, 32, 64, 16, 2)
            };
        let (num_exp, top_k, moe_inter) = (8usize, 2usize, 32usize);
        let layer_types = if is_moe {
            r#"["sliding_attention", "full_attention"]"#
        } else {
            r#"["sliding_attention", "full_attention", "sliding_attention", "full_attention"]"#
        };
        let cfg_json = format!(
            r#"{{
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "text_config": {{
                "vocab_size": {vocab},
                "vocab_size_per_layer_input": {vocab},
                "hidden_size": {hidden},
                "intermediate_size": {inter},
                "num_hidden_layers": {num_layers},
                "layer_types": {layer_types},
                "num_attention_heads": {nh},
                "num_key_value_heads": {nkvh},
                "num_global_key_value_heads": {n_g_kvh},
                "head_dim": {hd},
                "global_head_dim": {ghd},
                "hidden_size_per_layer_input": {ple_dim},
                "num_kv_shared_layers": {shared_kv},
                "sliding_window": 4,
                "attention_k_eq_v": {is_moe},
                "enable_moe_block": {is_moe},
                "num_experts": {num_exp},
                "top_k_experts": {top_k},
                "moe_intermediate_size": {moe_inter},
                "use_double_wide_mlp": true,
                "final_logit_softcapping": 30.0
            }}
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut s = 1usize;
        let mut push = |name: String, shape: Vec<usize>, scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            tensors.push((name, shape, det_vec(n, s, scale, bias)));
            s += 1;
        };
        push(
            "model.embed_tokens.weight".into(),
            vec![vocab, hidden],
            0.08,
            0.0,
        );
        push("model.norm.weight".into(), vec![hidden], 0.05, 1.0);
        if ple_dim > 0 {
            push(
                "model.embed_tokens_per_layer.weight".into(),
                vec![vocab, num_layers * ple_dim],
                0.08,
                0.0,
            );
            push(
                "model.per_layer_model_projection.weight".into(),
                vec![num_layers * ple_dim, hidden],
                0.08,
                0.0,
            );
            push(
                "model.per_layer_projection_norm.weight".into(),
                vec![ple_dim],
                0.05,
                1.0,
            );
        }
        let first_shared = num_layers - shared_kv;
        for i in 0..num_layers {
            let is_sliding = i % 2 == 0;
            let lhd = if is_sliding { hd } else { ghd };
            let lkvh = if is_sliding || !is_moe { nkvh } else { n_g_kvh };
            let is_shared = i >= first_shared;
            let use_k_eq_v = is_moe && !is_sliding;
            let lp = format!("model.layers.{i}");
            push(
                format!("{lp}.input_layernorm.weight"),
                vec![hidden],
                0.05,
                1.0,
            );
            push(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![hidden],
                0.05,
                1.0,
            );
            push(
                format!("{lp}.pre_feedforward_layernorm.weight"),
                vec![hidden],
                0.05,
                1.0,
            );
            push(
                format!("{lp}.post_feedforward_layernorm.weight"),
                vec![hidden],
                0.05,
                1.0,
            );
            push(format!("{lp}.layer_scalar"), vec![1], 0.0, 0.95);
            push(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![nh * lhd, hidden],
                0.08,
                0.0,
            );
            push(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![lhd],
                0.05,
                1.0,
            );
            push(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![hidden, nh * lhd],
                0.08,
                0.0,
            );
            if !is_shared {
                push(
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![lkvh * lhd, hidden],
                    0.08,
                    0.0,
                );
                push(
                    format!("{lp}.self_attn.k_norm.weight"),
                    vec![lhd],
                    0.05,
                    1.0,
                );
                if !use_k_eq_v {
                    push(
                        format!("{lp}.self_attn.v_proj.weight"),
                        vec![lkvh * lhd, hidden],
                        0.08,
                        0.0,
                    );
                }
            }
            let layer_inter = if !is_moe && is_shared {
                inter * 2
            } else {
                inter
            };
            push(
                format!("{lp}.mlp.gate_proj.weight"),
                vec![layer_inter, hidden],
                0.08,
                0.0,
            );
            push(
                format!("{lp}.mlp.up_proj.weight"),
                vec![layer_inter, hidden],
                0.08,
                0.0,
            );
            push(
                format!("{lp}.mlp.down_proj.weight"),
                vec![hidden, layer_inter],
                0.08,
                0.0,
            );
            if ple_dim > 0 {
                push(
                    format!("{lp}.per_layer_input_gate.weight"),
                    vec![ple_dim, hidden],
                    0.08,
                    0.0,
                );
                push(
                    format!("{lp}.per_layer_projection.weight"),
                    vec![hidden, ple_dim],
                    0.08,
                    0.0,
                );
                push(
                    format!("{lp}.post_per_layer_input_norm.weight"),
                    vec![hidden],
                    0.05,
                    1.0,
                );
            }
            if is_moe {
                push(
                    format!("{lp}.router.proj.weight"),
                    vec![num_exp, hidden],
                    0.15,
                    0.0,
                );
                push(format!("{lp}.router.scale"), vec![hidden], 0.05, 1.0);
                push(
                    format!("{lp}.router.per_expert_scale"),
                    vec![num_exp],
                    0.05,
                    1.0,
                );
                push(
                    format!("{lp}.experts.gate_up_proj"),
                    vec![num_exp, 2 * moe_inter, hidden],
                    0.08,
                    0.0,
                );
                push(
                    format!("{lp}.experts.down_proj"),
                    vec![num_exp, hidden, moe_inter],
                    0.08,
                    0.0,
                );
                push(
                    format!("{lp}.pre_feedforward_layernorm_2.weight"),
                    vec![hidden],
                    0.05,
                    1.0,
                );
                push(
                    format!("{lp}.post_feedforward_layernorm_1.weight"),
                    vec![hidden],
                    0.05,
                    1.0,
                );
                push(
                    format!("{lp}.post_feedforward_layernorm_2.weight"),
                    vec![hidden],
                    0.05,
                    1.0,
                );
            }
        }
        write_st(&dir.join("model.safetensors"), &tensors);

        let m_cpu = Gemma4Model::load(&dir, Backend::new(DevicePreference::Cpu).unwrap()).unwrap();
        let m_gpu = Gemma4Model::load(&dir, Backend::new(DevicePreference::Gpu).unwrap()).unwrap();

        // Prefill (65 tokens — guarantees double-wide MLP scratch exceeds single-wide power-of-2)
        // + 3 autoregressive KV-cache decode steps + greedy fast path
        let prompt: Vec<u32> = (0..65).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
        let mut c_cpu = m_cpu.new_cache();
        let mut c_gpu = m_gpu.new_cache();
        let (l_cpu, h_cpu) = m_cpu
            .forward_with_hidden(&prompt, &[], &[], &mut c_cpu, true)
            .unwrap();
        let (l_gpu, h_gpu) = m_gpu
            .forward_with_hidden(&prompt, &[], &[], &mut c_gpu, true)
            .unwrap();
        let max_l = l_cpu
            .iter()
            .zip(l_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_h = h_cpu
            .iter()
            .zip(h_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_l < 5e-3, "{variant} prefill logits max_diff={max_l}");
        assert!(max_h < 2e-2, "{variant} prefill hidden max_diff={max_h}");

        let mut cur_tok = 33u32;
        for step in 0..3 {
            let t_cpu = m_cpu
                .forward_greedy_next_token(&[cur_tok], &[], &[], &mut c_cpu)
                .unwrap();
            let t_gpu = m_gpu
                .forward_greedy_next_token(&[cur_tok], &[], &[], &mut c_gpu)
                .unwrap();
            assert_eq!(
                t_cpu, t_gpu,
                "{variant} greedy decode step {step} mismatch: cpu={t_cpu} gpu={t_gpu}"
            );
            cur_tok = t_cpu;
        }
        eprintln!(
            "  [PASS] e2e_{variant} (prefill+3 decode+greedy): logits_diff={max_l:.2e} hidden_diff={max_h:.2e}"
        );

        // For MoE variants, also verify partial (`--n-cpu-moe 2`) and full (`--cpu-moe`)
        // hybrid GPU + CPU MoE offloading against the pure-CPU reference.
        if m_cpu.config.text_config.enable_moe_block {
            use gemma4_rs::model::ModelLoadOptions;
            for (label, n_cpu_moe, expected_cuda_vk) in [
                ("n_cpu_moe=2", 2usize, 2usize),
                ("cpu_moe=all", usize::MAX, num_layers),
            ] {
                let gpu_backend = Backend::new(DevicePreference::Gpu).unwrap();
                let is_discrete = matches!(gpu_backend, Backend::Cuda(_) | Backend::Vulkan(_));
                let m_hybrid = Gemma4Model::load_with_options(
                    &dir,
                    None,
                    gpu_backend,
                    ModelLoadOptions {
                        n_cpu_moe,
                        cpu_threads: Some(2),
                    },
                )
                .unwrap();
                let expected = if is_discrete { expected_cuda_vk } else { 0 };
                assert_eq!(
                    m_hybrid.language_model.cpu_moe_layer_count(),
                    expected,
                    "{variant} ({label}): unexpected cpu_moe_layer_count"
                );

                let mut c_ref = m_cpu.new_cache();
                let mut c_hyb = m_hybrid.new_cache();
                let (l_ref, h_ref) = m_cpu
                    .forward_with_hidden(&prompt, &[], &[], &mut c_ref, true)
                    .unwrap();
                let (l_hyb, h_hyb) = m_hybrid
                    .forward_with_hidden(&prompt, &[], &[], &mut c_hyb, true)
                    .unwrap();
                let hl = l_ref
                    .iter()
                    .zip(l_hyb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let hh = h_ref
                    .iter()
                    .zip(h_hyb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    hl < 5e-3,
                    "{variant} ({label}) prefill logits max_diff={hl}"
                );
                assert!(
                    hh < 2e-2,
                    "{variant} ({label}) prefill hidden max_diff={hh}"
                );

                let mut tok = 33u32;
                for step in 0..3 {
                    let t_ref = m_cpu
                        .forward_greedy_next_token(&[tok], &[], &[], &mut c_ref)
                        .unwrap();
                    let t_hyb = m_hybrid
                        .forward_greedy_next_token(&[tok], &[], &[], &mut c_hyb)
                        .unwrap();
                    assert_eq!(
                        t_ref, t_hyb,
                        "{variant} ({label}) greedy decode step {step} mismatch: cpu={t_ref} hybrid={t_hyb}"
                    );
                    tok = t_ref;
                }
                eprintln!(
                    "  [PASS] e2e_{variant}_{label} (prefill+3 decode+greedy): logits_diff={hl:.2e} hidden_diff={hh:.2e}"
                );
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
#[ignore]
fn bench_cpu_quant_throughput() {
    use gemma4_rs::backend::cpu::matmul_nt_quantized;
    use gemma4_rs::formats::gguf::GgmlType;
    use std::time::Instant;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    for (label, qtype, m, n, k, iters) in [
        (
            "Q4_0 GEMV (E4B FFN 10240x2560, m=1)",
            GgmlType::Q4_0,
            1,
            10240,
            2560,
            80,
        ),
        (
            "Q4_0 GEMM (MTP verify m=5, 10240x2560)",
            GgmlType::Q4_0,
            5,
            10240,
            2560,
            40,
        ),
        (
            "Q8_0 GEMV (lm_head 32768x2816, m=1)",
            GgmlType::Q8_0,
            1,
            32768,
            2816,
            20,
        ),
        (
            "Q8_0 GEMM (prefill m=16, 4096x2816)",
            GgmlType::Q8_0,
            16,
            4096,
            2816,
            15,
        ),
    ] {
        let rb = qtype.row_bytes(k);
        let bytes = n * rb;
        let mut raw = vec![0u8; bytes];
        let ts = qtype.type_size();
        for (i, b) in raw.iter_mut().enumerate() {
            *b = match i % ts {
                0 => 0x00,
                1 => 0x38,
                _ => ((i * 31 + 7) & 0xFF) as u8,
            };
        }
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        // Warmup
        let _ = matmul_nt_quantized(&a, &raw, qtype, m, n, k, threads);
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            let out = matmul_nt_quantized(&a, &raw, qtype, m, n, k, threads);
            sink += out[0];
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let gbps = (bytes as f64 / dt) / 1e9;
        let gflops = (2.0 * m as f64 * n as f64 * k as f64 / dt) / 1e9;
        eprintln!(
            "{label:42} | {:6.2} ms | {:5.1} GB/s | {:6.1} GFLOP/s (sink={sink:.1})",
            dt * 1e3,
            gbps,
            gflops
        );
    }
}
