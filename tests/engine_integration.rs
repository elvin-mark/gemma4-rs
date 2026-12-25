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
    assert!(ids.contains(&107)); // <|channel>
    assert!(ids.contains(&108)); // <channel|>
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
            check(
                &format!("q4_0_packed_slice[expert={e}]"),
                &cpu.linear(&x, &exps_cpu[e], None, 1),
                &gpu.linear(&x, &exps_gpu[e], None, 1),
                1e-3,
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
        check(
            "q8_0_linear(17x128x768)",
            &cpu.linear(&x, &w_cpu, None, m),
            &gpu.linear(&x, &w_gpu, None, m),
            1e-3,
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
        check(
            "fused_mlp_geglu(m=3)",
            &cpu.mlp_geglu(&x, &g_cpu, &u_cpu, &d_cpu, 3, false),
            &gpu.mlp_geglu(&x, &g_gpu, &u_gpu, &d_gpu, 3, false),
            2e-3,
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
        check(
            "fused_moe_top_k(k=4)",
            &cpu.moe_top_k(
                &x_tok, &gu_cpu, &dn_cpu, &exp_ids, &exp_wts, moe_inter, false,
            ),
            &gpu.moe_top_k(
                &x_tok, &gu_gpu, &dn_gpu, &exp_ids, &exp_wts, moe_inter, false,
            ),
            2e-3,
        );
    }
}
