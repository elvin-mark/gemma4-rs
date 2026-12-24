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
            {"id": 10, "content": "<start_of_turn>", "special": true},
            {"id": 11, "content": "<end_of_turn>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "h": 3, "i": 4, "\n": 5, "u": 6, "s": 7, "e": 8, "r": 9, "m": 12, "o": 13, "d": 14, "l": 15},
            "merges": []
        }
    }"#;
    let tok = Tokenizer::from_json_str(tok_json, 2, vec![1, 11], 0).unwrap();
    let prompt = format_chat_prompt(&[("user".into(), "hi".into())]);
    let ids = tok.encode(&prompt, true);
    assert_eq!(ids[0], 2); // <bos>
    assert_eq!(ids[1], 10); // <start_of_turn>
    assert!(ids.contains(&11)); // <end_of_turn>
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
fn cpu_and_gpu_backends_match_if_vulkan_available() {
    let cpu = Backend::new(DevicePreference::Cpu).unwrap();
    let Ok(gpu) = Backend::new(DevicePreference::Gpu) else {
        return; // Skip GPU parity check on machines without Vulkan
    };

    let m = 4;
    let n = 32;
    let k = 64;
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).sin()).collect();
    let w_data: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();

    let w_cpu = WeightMatrix::new(n, k, w_data.clone(), &cpu).unwrap();
    let w_gpu = WeightMatrix::new(n, k, w_data, &gpu).unwrap();

    let out_cpu = cpu.linear(&x, &w_cpu, None, m);
    let out_gpu = gpu.linear(&x, &w_gpu, None, m);
    let max_diff = out_cpu
        .iter()
        .zip(out_gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "CPU/GPU matmul mismatch: max_diff={max_diff}"
    );
}
