use gemma4_rs::backend::{Backend, DevicePreference, WeightMatrix};
use gemma4_rs::media::{extract_audio_features, preprocess_image, RgbImage};
use gemma4_rs::model::config::Gemma4Config;
use gemma4_rs::tokenizer::{format_chat_prompt, Tokenizer};

#[test]
fn parses_gemma4_moe_and_dense_configs() {
    let moe_json = r#"{
        "model_type": "gemma4",
        "audio_config": null,
        "text_config": {
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "enable_moe_block": true,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "final_logit_softcapping": 30.0,
            "use_bidirectional_attention": "vision"
        },
        "vision_config": {
            "hidden_size": 1152,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "head_dim": 72,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "standardize": true
        }
    }"#;

    let cfg = Gemma4Config::from_json_str(moe_json).expect("valid moe config");
    assert!(cfg.audio_config.is_none());
    assert!(cfg.vision_config.as_ref().unwrap().standardize);
    assert!(cfg.text_config.enable_moe_block);
    assert_eq!(cfg.text_config.layer_head_dim(0), 256);
    assert_eq!(cfg.text_config.layer_head_dim(1), 512);
    assert_eq!(cfg.text_config.layer_num_kv_heads(0), 8);
    assert_eq!(cfg.text_config.layer_num_kv_heads(1), 2);
}

#[test]
fn tokenizer_handles_special_tokens_and_chat_template() {
    let tok_json = r#"{
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<eos>", "special": true},
            {"id": 2, "content": "<bos>", "special": true},
            {"id": 105, "content": "<|turn>", "special": true},
            {"id": 106, "content": "<turn|>", "special": true},
            {"id": 107, "content": "<|channel>", "special": true},
            {"id": 108, "content": "<channel|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "h": 3, "i": 4, "\n": 5, "u": 6, "s": 7, "e": 8, "r": 9, "m": 12, "o": 13, "d": 14, "l": 15, "t": 16, "g": 17},
            "merges": []
        }
    }"#;
    let tok = Tokenizer::from_json_str(tok_json, 2, vec![1, 106], 0).unwrap();
    let prompt = format_chat_prompt(&[("user".into(), "hi".into())]);
    let ids = tok.encode(&prompt, true);
    assert_eq!(ids[0], 2); // <bos>
    assert_eq!(ids[1], 105); // <|turn>
    assert!(ids.contains(&106)); // <turn|>
    assert!(!ids.contains(&107)); // non-thinking prompt omits <|channel>
    assert!(!ids.contains(&108)); // non-thinking prompt omits <channel|>
    let chan_ids = tok.encode("<|channel>hi<channel|>", false);
    assert_eq!(chan_ids[0], 107); // <|channel>
    assert_eq!(*chan_ids.last().unwrap(), 108); // <channel|>
    assert_eq!(tok.decode(&[3, 4], true), "hi");
}

#[test]
fn image_and_audio_preprocessors_produce_expected_shapes() {
    // 32x32 RGB image -> patch_size=8, pooling=2 -> 16 patches, 4 soft tokens
    let img = RgbImage {
        width: 32,
        height: 32,
        data: vec![128u8; 32 * 32 * 3],
    };
    let processed = preprocess_image(&img, 8, 2, 4).unwrap();
    assert_eq!(processed.max_patches, 16);
    assert_eq!(processed.patch_dim, 8 * 8 * 3);
    assert_eq!(processed.num_soft_tokens, 4);
    assert_eq!(processed.pixel_values.len(), 16 * 8 * 8 * 3);
    assert_eq!(processed.image_position_ids.len(), 16 * 2);

    // 0.25s of 16 kHz audio -> non-empty mel spectrogram + soft tokens
    let samples = vec![0.1f32; 4000];
    let aud = extract_audio_features(&samples, 128);
    assert_eq!(aud.num_mel_bins, 128);
    assert!(aud.num_frames > 0);
    assert!(aud.num_soft_tokens > 0);
    assert_eq!(aud.input_features.len(), aud.num_frames * 128);
}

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
    }

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn vision_gguf_4d_chw_matches_2d_hwc_and_compacts_padding() {
    use gemma4_rs::backend::{Backend, DevicePreference};
    use gemma4_rs::formats::gguf::GgufFile;
    use gemma4_rs::media::{preprocess_image, RgbImage};
    use gemma4_rs::model::vision::Gemma4VisionModel;

    // Minimal GGUF v3 writer for f32 tensors + u32/f32 metadata.
    fn write_test_gguf(
        path: &std::path::Path,
        u32_meta: &[(&str, u32)],
        tensors: &[(&str, Vec<u64>, Vec<f32>)],
    ) {
        let mut buf = Vec::<u8>::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(u32_meta.len() as u64).to_le_bytes());
        for &(k, v) in u32_meta {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut data_offset = 0u64;
        for (name, dims, data) in tensors {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
            buf.extend_from_slice(&data_offset.to_le_bytes());
            let nbytes = (data.len() * 4) as u64;
            data_offset += nbytes.div_ceil(32) * 32;
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        for (_, _, data) in tensors {
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            while !buf.len().is_multiple_of(32) {
                buf.push(0);
            }
        }
        std::fs::write(path, &buf).unwrap();
    }

    let hidden = 32usize;
    let inter = 64usize;
    let patch_size = 4usize;
    let pool_k = 2usize;
    let heads = 4usize;
    let head_dim = hidden / heads;
    let pos_size = 32usize;
    let patch_in = 3 * patch_size * patch_size; // 48

    // Deterministic HWC patch embedding weight [hidden, patch_size, patch_size, 3]
    let w_hwc: Vec<f32> = (0..hidden * patch_in)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.01)
        .collect();
    // Exact llama.cpp conversion/gemma.py permutation: [hidden, 3, patch_size, patch_size]
    let hw = patch_size * patch_size;
    let mut w_chw = vec![0.0f32; hidden * patch_in];
    for o in 0..hidden {
        for y in 0..patch_size {
            for x in 0..patch_size {
                for c in 0..3 {
                    let hwc_idx = o * patch_in + (y * patch_size + x) * 3 + c;
                    let chw_idx = (o * 3 + c) * hw + y * patch_size + x;
                    w_chw[chw_idx] = w_hwc[hwc_idx];
                }
            }
        }
    }

    let make_w = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed) % 89) as f32 - 44.0) * 0.01)
            .collect()
    };
    let ones = |n: usize| vec![1.0f32; n];

    let meta = vec![
        ("clip.vision.embedding_length", hidden as u32),
        ("clip.vision.feed_forward_length", inter as u32),
        ("clip.vision.block_count", 1u32),
        ("clip.vision.attention.head_count", heads as u32),
        ("clip.vision.attention.head_count_kv", heads as u32),
        ("clip.vision.attention.head_dim", head_dim as u32),
        ("clip.vision.patch_size", patch_size as u32),
        ("clip.vision.projector.scale_factor", pool_k as u32),
    ];

    let common_tensors =
        |pe_dims: Vec<u64>, pe_data: Vec<f32>| -> Vec<(&str, Vec<u64>, Vec<f32>)> {
            vec![
                ("v.patch_embd.weight", pe_dims, pe_data),
                (
                    "v.position_embd.weight",
                    vec![hidden as u64, pos_size as u64, 2],
                    make_w(2 * pos_size * hidden, 3),
                ),
                ("v.blk.0.ln1.weight", vec![hidden as u64], ones(hidden)),
                (
                    "v.blk.0.attn_post_norm.weight",
                    vec![hidden as u64],
                    ones(hidden),
                ),
                ("v.blk.0.ln2.weight", vec![hidden as u64], ones(hidden)),
                (
                    "v.blk.0.ffn_post_norm.weight",
                    vec![hidden as u64],
                    ones(hidden),
                ),
                (
                    "v.blk.0.attn_q.weight",
                    vec![hidden as u64, hidden as u64],
                    make_w(hidden * hidden, 5),
                ),
                (
                    "v.blk.0.attn_k.weight",
                    vec![hidden as u64, hidden as u64],
                    make_w(hidden * hidden, 7),
                ),
                (
                    "v.blk.0.attn_v.weight",
                    vec![hidden as u64, hidden as u64],
                    make_w(hidden * hidden, 11),
                ),
                (
                    "v.blk.0.attn_out.weight",
                    vec![hidden as u64, hidden as u64],
                    make_w(hidden * hidden, 13),
                ),
                (
                    "v.blk.0.attn_q_norm.weight",
                    vec![head_dim as u64],
                    ones(head_dim),
                ),
                (
                    "v.blk.0.attn_k_norm.weight",
                    vec![head_dim as u64],
                    ones(head_dim),
                ),
                (
                    "v.blk.0.ffn_gate.weight",
                    vec![hidden as u64, inter as u64],
                    make_w(inter * hidden, 17),
                ),
                (
                    "v.blk.0.ffn_up.weight",
                    vec![hidden as u64, inter as u64],
                    make_w(inter * hidden, 19),
                ),
                (
                    "v.blk.0.ffn_down.weight",
                    vec![inter as u64, hidden as u64],
                    make_w(hidden * inter, 23),
                ),
            ]
        };

    let tmp_dir = std::env::temp_dir().join(format!("gemma4_vis_chw_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let p_2d = tmp_dir.join("vis_2d.gguf");
    let p_4d = tmp_dir.join("vis_4d.gguf");
    write_test_gguf(
        &p_2d,
        &meta,
        &common_tensors(vec![patch_in as u64, hidden as u64], w_hwc),
    );
    write_test_gguf(
        &p_4d,
        &meta,
        &common_tensors(
            vec![patch_size as u64, patch_size as u64, 3, hidden as u64],
            w_chw,
        ),
    );

    let cpu = Backend::new(DevicePreference::Cpu).unwrap();
    let vis_2d = Gemma4VisionModel::load_gguf(&GgufFile::open(&p_2d).unwrap(), &cpu).unwrap();
    let vis_4d = Gemma4VisionModel::load_gguf(&GgufFile::open(&p_4d).unwrap(), &cpu).unwrap();

    // Non-square RGB image with distinct R/G/B horizontal & vertical gradients (ensures CHW mismatch would diverge!)
    let (w, h) = (32, 16);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            rgb.push(((x * 7 + y * 3) % 256) as u8);
            rgb.push(((y * 15 + 40) % 256) as u8);
            rgb.push((((x ^ y) * 11) % 256) as u8);
        }
    }
    let img = RgbImage {
        width: w,
        height: h,
        data: rgb,
    };
    let proc_padded = preprocess_image(&img, patch_size, pool_k, 12).unwrap();
    assert!(proc_padded.num_soft_tokens < 12);

    let (out_2d, n_2d) = vis_2d.forward(
        &proc_padded.pixel_values,
        &proc_padded.image_position_ids,
        proc_padded.max_patches,
        &cpu,
    );
    let (out_4d, n_4d) = vis_4d.forward(
        &proc_padded.pixel_values,
        &proc_padded.image_position_ids,
        proc_padded.max_patches,
        &cpu,
    );
    assert_eq!(n_2d, proc_padded.num_soft_tokens);
    assert_eq!(n_4d, proc_padded.num_soft_tokens);
    let max_diff = out_2d
        .iter()
        .zip(out_4d.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_diff, 0.0,
        "4D CHW v.patch_embd.weight must match 2D HWC bit-for-bit, got max_diff={max_diff}"
    );

    // Also verify unpadded slice produces identical output to padded input
    let real_patches = proc_padded.num_soft_tokens * pool_k * pool_k;
    let (out_unpadded, n_unpadded) = vis_4d.forward(
        &proc_padded.pixel_values[..real_patches * patch_in],
        &proc_padded.image_position_ids[..real_patches * 2],
        real_patches,
        &cpu,
    );
    assert_eq!(n_unpadded, n_4d);
    assert_eq!(out_unpadded, out_4d);

    let _ = std::fs::remove_dir_all(&tmp_dir);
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

#[test]
fn sliding_window_ring_buffer_matches_linear_and_guards_truncation() {
    use gemma4_rs::backend::cpu::causal_gqa_attention;

    let num_heads = 4;
    let num_kv_heads = 1;
    let head_dim = 16;
    let sliding_window = 8;
    let ring_cap = 12; // smaller than total_len to force multiple wraparounds
    let total_len = 37;
    let kv_dim = num_kv_heads * head_dim;

    let mut k_linear = vec![0.0f32; total_len * kv_dim];
    let mut v_linear = vec![0.0f32; total_len * kv_dim];
    let mut k_ring = vec![0.0f32; ring_cap * kv_dim];
    let mut v_ring = vec![0.0f32; ring_cap * kv_dim];

    for pos in 0..total_len {
        for d in 0..kv_dim {
            let kv = ((pos * 13 + d * 7) as f32 * 0.11).sin();
            let vv = ((pos * 5 + d * 11) as f32 * 0.17).cos();
            k_linear[pos * kv_dim + d] = kv;
            v_linear[pos * kv_dim + d] = vv;
            k_ring[(pos % ring_cap) * kv_dim + d] = kv;
            v_ring[(pos % ring_cap) * kv_dim + d] = vv;
        }
        let q: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((pos * 19 + i * 3) as f32 * 0.09).sin())
            .collect();
        let out_lin = causal_gqa_attention(
            &q,
            &k_linear[..(pos + 1) * kv_dim],
            &v_linear[..(pos + 1) * kv_dim],
            1,
            pos,
            pos + 1,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(sliding_window),
            None,
            0,
            1,
        );
        let out_ring = causal_gqa_attention(
            &q,
            &k_ring,
            &v_ring,
            1,
            pos,
            pos + 1,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(sliding_window),
            None,
            ring_cap,
            1,
        );
        let max_diff = out_lin
            .iter()
            .zip(out_ring.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "ring vs linear mismatch at pos={pos}: max_diff={max_diff}"
        );
    }
}

/// Return `dummy_models/dummy_gemma4_e2b` if present, or synthesize a tiny deterministic 4-layer
/// E2B-style SafeTensors model in `temp_dir` so KV/prefix-LRU tests always run on clean checkouts.
fn get_or_synthesize_e2b_model(tag: &str) -> (std::path::PathBuf, bool) {
    let existing = std::path::PathBuf::from("dummy_models/dummy_gemma4_e2b");
    if existing.exists() {
        return (existing, false);
    }
    let dir = std::env::temp_dir().join(format!("gemma4_ci_e2b_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (vocab, hidden, inter, num_layers, nh, nkvh, n_g_kvh, hd, ghd, ple_dim, shared_kv) =
        (128usize, 64, 64, 4, 4, 2, 1, 32, 64, 16, 2);
    let cfg = format!(
        r#"{{
          "model_type": "gemma4",
          "tie_word_embeddings": true,
          "eos_token_id": [1],
          "text_config": {{
            "vocab_size": {vocab},
            "vocab_size_per_layer_input": {vocab},
            "hidden_size": {hidden},
            "hidden_size_per_layer_input": {ple_dim},
            "intermediate_size": {inter},
            "num_hidden_layers": {num_layers},
            "num_attention_heads": {nh},
            "num_key_value_heads": {nkvh},
            "num_global_key_value_heads": {n_g_kvh},
            "head_dim": {hd},
            "global_head_dim": {ghd},
            "sliding_window": 8,
            "max_position_embeddings": 1024,
            "num_kv_shared_layers": {shared_kv},
            "use_double_wide_mlp": true,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
            "rope_parameters": {{
              "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
              "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
            }}
          }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let det = |len: usize, seed: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..len)
            .map(|i| bias + scale * (((i + seed * 131) as f32) * 0.037).sin())
            .collect()
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let p = "model.language_model";
    tensors.push((
        format!("{p}.embed_tokens.weight"),
        vec![vocab, hidden],
        det(vocab * hidden, 1, 0.08, 0.0),
    ));
    tensors.push((
        format!("{p}.norm.weight"),
        vec![hidden],
        det(hidden, 2, 0.05, 1.0),
    ));
    tensors.push((
        format!("{p}.embed_tokens_per_layer.weight"),
        vec![vocab, num_layers * ple_dim],
        det(vocab * num_layers * ple_dim, 3, 0.06, 0.0),
    ));
    tensors.push((
        format!("{p}.per_layer_model_projection.weight"),
        vec![num_layers * ple_dim, hidden],
        det(num_layers * ple_dim * hidden, 4, 0.06, 0.0),
    ));
    tensors.push((
        format!("{p}.per_layer_projection_norm.weight"),
        vec![ple_dim],
        det(ple_dim, 5, 0.05, 1.0),
    ));
    for l in 0..num_layers {
        let lp = format!("{p}.layers.{l}");
        let is_full = l >= 2;
        let is_shared = l >= num_layers - shared_kv;
        let lhd = if is_full { ghd } else { hd };
        let l_inter = if is_shared { inter * 2 } else { inter };
        let s = (l + 1) * 100;
        tensors.push((
            format!("{lp}.input_layernorm.weight"),
            vec![hidden],
            det(hidden, s + 1, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.post_attention_layernorm.weight"),
            vec![hidden],
            det(hidden, s + 2, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.pre_feedforward_layernorm.weight"),
            vec![hidden],
            det(hidden, s + 3, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![hidden],
            det(hidden, s + 4, 0.05, 1.0),
        ));
        tensors.push((format!("{lp}.layer_scalar"), vec![1], vec![0.95]));
        tensors.push((
            format!("{lp}.self_attn.q_proj.weight"),
            vec![nh * lhd, hidden],
            det(nh * lhd * hidden, s + 5, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.self_attn.q_norm.weight"),
            vec![lhd],
            det(lhd, s + 6, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.self_attn.o_proj.weight"),
            vec![hidden, nh * lhd],
            det(hidden * nh * lhd, s + 7, 0.06, 0.0),
        ));
        if !is_shared {
            tensors.push((
                format!("{lp}.self_attn.k_proj.weight"),
                vec![nkvh * lhd, hidden],
                det(nkvh * lhd * hidden, s + 8, 0.06, 0.0),
            ));
            tensors.push((
                format!("{lp}.self_attn.v_proj.weight"),
                vec![nkvh * lhd, hidden],
                det(nkvh * lhd * hidden, s + 9, 0.06, 0.0),
            ));
            tensors.push((
                format!("{lp}.self_attn.k_norm.weight"),
                vec![lhd],
                det(lhd, s + 10, 0.05, 1.0),
            ));
        }
        tensors.push((
            format!("{lp}.mlp.gate_proj.weight"),
            vec![l_inter, hidden],
            det(l_inter * hidden, s + 11, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.mlp.up_proj.weight"),
            vec![l_inter, hidden],
            det(l_inter * hidden, s + 12, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.mlp.down_proj.weight"),
            vec![hidden, l_inter],
            det(hidden * l_inter, s + 13, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.per_layer_input_gate.weight"),
            vec![ple_dim, hidden],
            det(ple_dim * hidden, s + 14, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.per_layer_projection.weight"),
            vec![hidden, ple_dim],
            det(hidden * ple_dim, s + 15, 0.06, 0.0),
        ));
        tensors.push((
            format!("{lp}.post_per_layer_input_norm.weight"),
            vec![hidden],
            det(hidden, s + 16, 0.05, 1.0),
        ));
    }

    let mut offset = 0usize;
    let mut entries = Vec::new();
    let mut body = Vec::new();
    for (name, shape, data) in &tensors {
        let end = offset + data.len() * 4;
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{end}]}}"));
        for &v in data {
            body.extend_from_slice(&v.to_le_bytes());
        }
        offset = end;
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut file_bytes = Vec::with_capacity(8 + header.len() + body.len());
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    file_bytes.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    (dir, true)
}

#[test]
fn ctx_size_guardrail_and_ring_cache_truncation_work() {
    use gemma4_rs::model::{Gemma4Model, SamplingParams};

    let (model_dir, cleanup) = get_or_synthesize_e2b_model("ctx");
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let mut model = Gemma4Model::load(&model_dir, backend).unwrap();
    if cleanup {
        let _ = std::fs::remove_dir_all(&model_dir);
    }

    assert!(model.set_ctx_size(0).is_err());
    assert!(model
        .set_ctx_size(model.config.text_config.max_position_embeddings + 1)
        .is_err());

    // Set a small ctx_size and verify prompt overflow errors cleanly & decode stops at ctx_size
    model.set_ctx_size(10).unwrap();
    let params = SamplingParams {
        max_new_tokens: 20,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let too_long: Vec<u32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    assert!(model
        .generate(&too_long, &[], &[], &params, |_| {})
        .is_err());

    let prompt = vec![2u32, 3, 4, 5, 6, 7];
    let gen = model.generate(&prompt, &[], &[], &params, |_| {}).unwrap();
    assert!(
        prompt.len() + gen.len() <= 11,
        "generation should stop at ctx_size=10, got prompt={} + gen={}",
        prompt.len(),
        gen.len()
    );

    // Verify sliding-window ring buffer is configured on sliding layers and linear on full layers
    let mut cache = model.new_cache();
    let sliding_layer = cache.layers[0].as_ref().unwrap();
    let full_layer = cache.layers[2].as_ref().unwrap();
    assert!(sliding_layer.ring_cap > sliding_layer.sliding_window);
    assert_eq!(full_layer.ring_cap, 0);

    // Simulate wraparound past ring_cap and verify try_truncate distinguishes safe vs unsafe rollbacks
    let rc = sliding_layer.ring_cap;
    let sw = sliding_layer.sliding_window;
    let simulated_len = rc + 100;
    cache.seq_len = simulated_len;
    for l in cache.layers.iter_mut().flatten() {
        l.seq_len = simulated_len;
    }
    // Small rollback within (rc - sw) margin is lossless
    assert!(cache.can_truncate(simulated_len - (rc - sw)));
    // Deep rollback past overwritten ring entries is rejected and clears the cache
    assert!(!cache.can_truncate(simulated_len - (rc - sw) - 1));
    assert!(!cache.try_truncate(simulated_len - (rc - sw) - 1));
    assert_eq!(cache.seq_len, 0);
}

#[test]
fn kv_snapshot_disk_roundtrip_and_prefix_lru_match_exact_logits() {
    use gemma4_rs::model::text::{KvSnapshot, PrefixCacheLru};
    use gemma4_rs::model::Gemma4Model;

    let (model_dir, cleanup) = get_or_synthesize_e2b_model("kvsnap");
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let model = Gemma4Model::load(&model_dir, backend).unwrap();
    if cleanup {
        let _ = std::fs::remove_dir_all(&model_dir);
    }

    // 1. Run a prefix and capture a snapshot to disk
    let prefix = vec![2u32, 10, 20, 30, 40, 50];
    let mut cache_ref = model.new_cache();
    let _ = model
        .forward(&prefix, &[], &[], &mut cache_ref, false)
        .unwrap();

    let tmp_file =
        std::env::temp_dir().join(format!("gemma4_test_kv_{}.kvcache", std::process::id()));
    model.save_kv_cache(&tmp_file, &cache_ref, &prefix).unwrap();

    // Fingerprint mismatch must be cleanly rejected
    assert!(KvSnapshot::load_from_file(&tmp_file, model.kv_cache_fingerprint() ^ 1).is_err());

    // 2. Restore into a fresh cache and verify next-token logits are bit-identical
    let mut cache_restored = model.new_cache();
    let restored_tokens = model.load_kv_cache(&tmp_file, &mut cache_restored).unwrap();
    let _ = std::fs::remove_file(&tmp_file);
    assert_eq!(restored_tokens, prefix);
    assert_eq!(cache_restored.seq_len, prefix.len());

    let next = vec![60u32, 70];
    let logits_ref = model
        .forward(&next, &[], &[], &mut cache_ref, false)
        .unwrap();
    let logits_restored = model
        .forward(&next, &[], &[], &mut cache_restored, false)
        .unwrap();
    let max_diff = logits_ref
        .iter()
        .zip(logits_restored.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-6,
        "restored KV snapshot logits mismatch: max_diff={max_diff}"
    );

    // 3. Verify PrefixCacheLru picks longest common prefix and evicts LRU entry
    let mut lru = PrefixCacheLru::new(2);
    let snap_a = model
        .capture_kv_snapshot(&cache_ref, &[2, 10, 20, 30, 40, 50, 60, 70])
        .unwrap();
    let mut cache_b = model.new_cache();
    let tokens_b = vec![2u32, 99, 98, 97, 96];
    let _ = model
        .forward(&tokens_b, &[], &[], &mut cache_b, false)
        .unwrap();
    let snap_b = model.capture_kv_snapshot(&cache_b, &tokens_b).unwrap();

    lru.insert(snap_a);
    lru.insert(snap_b);
    assert_eq!(lru.len(), 2);

    // Query continuing conversation A -> matches snap_a with 8 tokens
    let query_a = vec![2u32, 10, 20, 30, 40, 50, 60, 70, 80];
    let (idx_a, common_a) = lru.find_best_match(&query_a).unwrap();
    assert_eq!(common_a, 8);
    assert_eq!(lru.touch(idx_a).tokens.len(), 8);

    // Query continuing conversation B -> matches snap_b with 5 tokens
    let query_b = vec![2u32, 99, 98, 97, 96, 95];
    let (_, common_b) = lru.find_best_match(&query_b).unwrap();
    assert_eq!(common_b, 5);
}

#[test]
fn prefix_cache_reuse_and_lru_interleaving_match_cold_generation() {
    use gemma4_rs::model::text::PrefixCacheLru;
    use gemma4_rs::model::{Gemma4Model, SamplingParams};
    use gemma4_rs::server::ServerEngine;

    let (model_dir, cleanup) = get_or_synthesize_e2b_model("lru");
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let model = Gemma4Model::load(&model_dir, backend).unwrap();
    if cleanup {
        let _ = std::fs::remove_dir_all(&model_dir);
    }
    let kv_cache = model.new_cache();
    let mut engine = ServerEngine {
        model,
        kv_cache,
        cached_tokens: Vec::new(),
        prefix_lru: PrefixCacheLru::new(4),
        kv_cache_path: None,
    };

    let params = SamplingParams {
        max_new_tokens: 6,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    // 1. Conversation A, Turn 1 (20 tokens)
    let conv_a_t1: Vec<u32> = (10..30).collect();
    let st1 = engine.prepare_prefix_for(&conv_a_t1, false);
    assert_eq!(st1.reused_tokens, 0);
    assert_eq!(st1.prefill_tokens, 20);
    let gen_a1 = engine
        .model
        .generate_with_cache(
            &conv_a_t1,
            &[],
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_a1 = engine
        .model
        .generate(&conv_a_t1, &[], &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_a1, cold_a1);

    // 2. Exact same prompt sent twice -> reuses 19/20 tokens from live cache, matches cold output
    let st_repeat = engine.prepare_prefix_for(&conv_a_t1, false);
    assert_eq!(st_repeat.reused_tokens, 19);
    assert_eq!(st_repeat.prefill_tokens, 1);
    assert!(!st_repeat.from_lru);
    let gen_a1_repeat = engine
        .model
        .generate_with_cache(
            &conv_a_t1,
            &[],
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    assert_eq!(gen_a1_repeat, cold_a1);

    // 3. Conversation A, Turn 2 (appends Turn 1's reply + new user tokens) -> reuses live prefix
    let mut conv_a_t2 = conv_a_t1.clone();
    conv_a_t2.extend_from_slice(&gen_a1);
    conv_a_t2.extend_from_slice(&[101, 102, 103, 104]);
    let st_a2 = engine.prepare_prefix_for(&conv_a_t2, false);
    assert!(
        st_a2.reused_tokens >= conv_a_t1.len(),
        "expected Turn 2 to reuse at least Turn 1 prefix, got {st_a2:?}"
    );
    assert!(!st_a2.from_lru);
    let gen_a2 = engine
        .model
        .generate_with_cache(
            &conv_a_t2,
            &[],
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_a2 = engine
        .model
        .generate(&conv_a_t2, &[], &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_a2, cold_a2);

    // 4. Interleave unrelated Conversation B -> preserves A in host-RAM LRU
    let conv_b: Vec<u32> = (200..220).collect();
    let st_b = engine.prepare_prefix_for(&conv_b, false);
    assert_eq!(st_b.reused_tokens, 0);
    assert_eq!(engine.prefix_lru.len(), 1, "A should be saved into LRU");
    let gen_b = engine
        .model
        .generate_with_cache(
            &conv_b,
            &[],
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_b = engine
        .model
        .generate(&conv_b, &[], &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_b, cold_b);

    // 5. Return to Conversation A (Turn 3) -> restores A from LRU, saves B to LRU, matches cold!
    let mut conv_a_t3 = conv_a_t2.clone();
    conv_a_t3.extend_from_slice(&gen_a2);
    conv_a_t3.extend_from_slice(&[150, 151, 152]);
    let st_a3 = engine.prepare_prefix_for(&conv_a_t3, false);
    assert!(st_a3.from_lru, "expected A to be restored from LRU");
    assert!(
        st_a3.reused_tokens >= conv_a_t2.len(),
        "expected Turn 3 to reuse Turn 2 prefix from LRU, got {st_a3:?}"
    );
    assert_eq!(engine.prefix_lru.len(), 2, "both A and B should be in LRU");
    let gen_a3 = engine
        .model
        .generate_with_cache(
            &conv_a_t3,
            &[],
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_a3 = engine
        .model
        .generate(&conv_a_t3, &[], &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_a3, cold_a3);
}

#[test]
fn multimodal_prefix_kv_reuse_matches_cold_generation() {
    use gemma4_rs::model::{Gemma4Model, SamplingParams};
    use std::path::Path;
    let dir = Path::new("dummy_models/dummy_gemma4_e2b");
    if !dir.exists() {
        return;
    }
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let model = Gemma4Model::load(dir, backend).unwrap();
    let vc = model.config.vision_config.as_ref().unwrap();

    let make_rgb = |r: u8, g: u8, b: u8| {
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for _ in 0..32 * 32 {
            data.extend_from_slice(&[r, g, b]);
        }
        gemma4_rs::media::RgbImage {
            width: 32,
            height: 32,
            data,
        }
    };
    let img_a = gemma4_rs::media::preprocess_image(
        &make_rgb(200, 50, 20),
        vc.patch_size,
        vc.pooling_kernel_size,
        vc.default_output_length,
    )
    .unwrap();
    let img_b = gemma4_rs::media::preprocess_image(
        &make_rgb(10, 180, 240),
        vc.patch_size,
        vc.pooling_kernel_size,
        vc.default_output_length,
    )
    .unwrap();

    let kv_cache = model.new_cache();
    let mut engine = gemma4_rs::server::ServerEngine {
        model,
        kv_cache,
        cached_tokens: Vec::new(),
        prefix_lru: gemma4_rs::model::text::PrefixCacheLru::new(2),
        kv_cache_path: None,
    };
    let params = SamplingParams {
        max_new_tokens: 4,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    // Turn 1: prompt with img_a
    let raw_t1 = vec![2u32, 10, 11, 12];
    let turn1 = gemma4_rs::model::expand_multimodal_tokens(
        &raw_t1,
        &engine.model.config,
        std::slice::from_ref(&img_a),
        &[],
    );
    let keys_t1 = gemma4_rs::model::multimodal_cache_keys(
        &turn1,
        &engine.model.config,
        std::slice::from_ref(&img_a),
        &[],
    );
    let st1 = engine.prepare_prefix_with_keys(&turn1, &keys_t1);
    assert_eq!(st1.reused_tokens, 0);
    let gen_t1 = engine
        .model
        .generate_with_cache(
            &turn1,
            std::slice::from_ref(&img_a),
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();

    // Turn 2: same img_a + follow-up text -> must reuse entire Turn 1 (including image!)
    let mut turn2 = turn1.clone();
    turn2.extend_from_slice(&gen_t1);
    turn2.extend_from_slice(&[20, 21, 22]);
    let keys_t2 = gemma4_rs::model::multimodal_cache_keys(
        &turn2,
        &engine.model.config,
        std::slice::from_ref(&img_a),
        &[],
    );
    let st2 = engine.prepare_prefix_with_keys(&turn2, &keys_t2);
    assert!(
        st2.reused_tokens >= turn1.len(),
        "expected Turn 2 to reuse Turn 1 multimodal prefix ({} tokens), got {st2:?}",
        turn1.len()
    );
    let gen_t2 = engine
        .model
        .generate_with_cache(
            &turn2,
            std::slice::from_ref(&img_a),
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_t2 = engine
        .model
        .generate(&turn2, std::slice::from_ref(&img_a), &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_t2, cold_t2);

    // Turn 3: different image img_b with identical token structure -> must NOT falsely reuse img_a!
    let keys_t2_b = gemma4_rs::model::multimodal_cache_keys(
        &turn2,
        &engine.model.config,
        std::slice::from_ref(&img_b),
        &[],
    );
    let st_b = engine.prepare_prefix_with_keys(&turn2, &keys_t2_b);
    assert!(
        st_b.reused_tokens < turn1.len(),
        "different image must not falsely match cached image prefix, got {st_b:?}"
    );
    let gen_t2_b = engine
        .model
        .generate_with_cache(
            &turn2,
            std::slice::from_ref(&img_b),
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_t2_b = engine
        .model
        .generate(&turn2, std::slice::from_ref(&img_b), &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_t2_b, cold_t2_b);

    // Turn 4: keep img_b from Turn 3 AND append a second image img_a in the suffix ->
    // must reuse all of Turn 3 (skipping img_b) and only encode/prefill img_a!
    let suffix_raw = vec![30u32, 31, 32];
    let suffix_exp = gemma4_rs::model::expand_multimodal_tokens(
        &suffix_raw,
        &engine.model.config,
        std::slice::from_ref(&img_a),
        &[],
    );
    let mut turn4 = turn2.clone();
    turn4.extend_from_slice(&gen_t2_b);
    turn4.extend_from_slice(&suffix_exp);
    let two_imgs = vec![img_b.clone(), img_a.clone()];
    let keys_t4 =
        gemma4_rs::model::multimodal_cache_keys(&turn4, &engine.model.config, &two_imgs, &[]);
    let st4 = engine.prepare_prefix_with_keys(&turn4, &keys_t4);
    assert!(
        st4.reused_tokens >= turn2.len(),
        "expected Turn 4 to reuse Turn 3 multimodal prefix ({} tokens), got {st4:?}",
        turn2.len()
    );
    let gen_t4 = engine
        .model
        .generate_with_cache(
            &turn4,
            &two_imgs,
            &[],
            &params,
            &mut engine.kv_cache,
            &mut engine.cached_tokens,
            |_| true,
        )
        .unwrap();
    let cold_t4 = engine
        .model
        .generate(&turn4, &two_imgs, &[], &params, |_| {})
        .unwrap();
    assert_eq!(gen_t4, cold_t4);
}

#[test]
fn constrained_json_schema_generation_produces_valid_json() {
    use gemma4_rs::model::{Gemma4Model, SamplingParams};
    use std::path::Path;
    let dir = Path::new("dummy_models/dummy_gemma4_e2b");
    if !dir.exists() {
        return;
    }
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let model = Gemma4Model::load(dir, backend).unwrap();
    let tok = gemma4_rs::tokenizer::Tokenizer::from_dir(
        dir,
        model.config.text_config.bos_token_id,
        model.config.eos_token_ids.clone(),
        model.config.text_config.pad_token_id,
    )
    .unwrap();

    let schema_val = gemma4_rs::formats::json::JsonValue::parse(
        r#"{
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "n": { "type": "integer" }
            },
            "required": ["ok", "n"],
            "additionalProperties": false
        }"#,
    )
    .unwrap();
    let compiled =
        gemma4_rs::model::constrained::CompiledSchema::from_json_schema(&schema_val).unwrap();
    let vocab = gemma4_rs::model::constrained::VocabIndex::from_tokenizer(
        &tok,
        &model.config.eos_token_ids,
    );
    let mut dec = gemma4_rs::model::constrained::ConstrainedDecoder::new(&vocab, compiled, false);

    let prompt_ids = vec![2u32, 10, 11];
    let params = SamplingParams {
        max_new_tokens: 32,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut cache = model.new_cache();
    let mut cached_tokens = Vec::new();
    let gen = model
        .generate_with_cache_constrained(
            &prompt_ids,
            &[],
            &[],
            &params,
            &mut cache,
            &mut cached_tokens,
            Some(&mut dec),
            |_| true,
        )
        .unwrap();
    let text = tok.decode(&gen, true);
    // Even on a random-weight dummy model, every generated prefix must be valid under the schema,
    // and if EOS was reached within 32 tokens, the full text must parse as a valid JSON object.
    if gen.len() < params.max_new_tokens {
        let parsed = gemma4_rs::formats::json::JsonValue::parse(&text)
            .unwrap_or_else(|e| panic!("constrained output '{text}' is not valid JSON: {e}"));
        assert!(parsed.get("ok").and_then(|v| v.as_bool()).is_some());
        assert!(parsed.get("n").and_then(|v| v.as_f64()).is_some());
    } else {
        assert!(
            text.trim_start().starts_with('{'),
            "constrained output must start with '{{', got '{text}'"
        );
    }
}
