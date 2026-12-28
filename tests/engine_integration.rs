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
