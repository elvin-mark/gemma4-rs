use std::path::PathBuf;

use gemma4_rs::backend::cpu::{diffusion_canvas_gqa_attention_kv, CpuKvRef};
use gemma4_rs::backend::{Backend, DevicePreference};
use gemma4_rs::model::{Gemma4Model, SamplingParams};

fn write_safetensors(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, (name, shape, data)) in tensors.iter().enumerate() {
        let byte_len = data.len() * 4;
        if idx > 0 {
            header.push(',');
        }
        let shape_str: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            shape_str.join(","),
            offset + byte_len
        ));
        offset += byte_len;
    }
    header.push('}');
    let mut buf = Vec::with_capacity(8 + header.len() + offset);
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    for (_, _, data) in tensors {
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, buf).unwrap();
}

/// Synthesize a tiny deterministic 2-layer DiffusionGemma MoE SafeTensors model matching the exact
/// `google/diffusiongemma-26B-A4B-it` HuggingFace layout (`model.decoder.*`,
/// `model.encoder.language_model.layers.*.layer_scalar`, `model.decoder.self_conditioning.*`).
fn synthesize_diffusion_gemma_model(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gemma4_diffusion_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (vocab, hidden, inter, num_layers, nh, nkvh, n_g_kvh, hd, ghd) =
        (96usize, 64, 48, 2, 4, 2, 1, 32, 64);
    let (num_experts, top_k, moe_inter, canvas_len) = (4usize, 2, 32, 8);

    // Intentionally omit `enable_moe_block` and `attention_k_eq_v` just like real HF config.json
    let cfg = format!(
        r#"{{
          "architectures": ["DiffusionGemmaForBlockDiffusion"],
          "model_type": "diffusion_gemma",
          "canvas_length": {canvas_len},
          "tie_word_embeddings": true,
          "eos_token_id": [1],
          "text_config": {{
            "model_type": "diffusion_gemma_text",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {num_layers},
            "num_attention_heads": {nh},
            "num_key_value_heads": {nkvh},
            "num_global_key_value_heads": {n_g_kvh},
            "head_dim": {hd},
            "global_head_dim": {ghd},
            "sliding_window": 16,
            "max_position_embeddings": 512,
            "num_experts": {num_experts},
            "top_k_experts": {top_k},
            "moe_intermediate_size": {moe_inter},
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {{
              "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
              "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
            }}
          }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let gen_cfg = r#"{
      "confidence_threshold": 0.005,
      "eos_token_id": [1, 95],
      "max_denoising_steps": 6,
      "pad_token_id": 0,
      "sampler_config": { "_cls_name": "EntropyBoundSamplerConfig", "entropy_bound": 0.1 },
      "stability_threshold": 1,
      "t_max": 0.8,
      "t_min": 0.4
    }"#;
    std::fs::write(dir.join("generation_config.json"), gen_cfg).unwrap();

    let det = |len: usize, seed: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..len)
            .map(|i| bias + scale * (((i + seed * 131) as f32) * 0.037).sin())
            .collect()
    };

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let p = "model.decoder";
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
    // Self-conditioning MLP
    tensors.push((
        format!("{p}.self_conditioning.pre_norm.weight"),
        vec![hidden],
        det(hidden, 3, 0.05, 1.0),
    ));
    tensors.push((
        format!("{p}.self_conditioning.gate_proj.weight"),
        vec![inter, hidden],
        det(inter * hidden, 4, 0.05, 0.0),
    ));
    tensors.push((
        format!("{p}.self_conditioning.up_proj.weight"),
        vec![inter, hidden],
        det(inter * hidden, 5, 0.05, 0.0),
    ));
    tensors.push((
        format!("{p}.self_conditioning.down_proj.weight"),
        vec![hidden, inter],
        det(hidden * inter, 6, 0.05, 0.0),
    ));

    for l in 0..num_layers {
        let lp = format!("{p}.layers.{l}");
        let is_full = l == 1;
        let lhd = if is_full { ghd } else { hd };
        let l_kvh = if is_full { n_g_kvh } else { nkvh };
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
        tensors.push((
            format!("{lp}.pre_feedforward_layernorm_2.weight"),
            vec![hidden],
            det(hidden, s + 5, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.post_feedforward_layernorm_1.weight"),
            vec![hidden],
            det(hidden, s + 6, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.post_feedforward_layernorm_2.weight"),
            vec![hidden],
            det(hidden, s + 7, 0.05, 1.0),
        ));

        tensors.push((
            format!("{lp}.self_attn.q_proj.weight"),
            vec![nh * lhd, hidden],
            det(nh * lhd * hidden, s + 8, 0.05, 0.0),
        ));
        tensors.push((
            format!("{lp}.self_attn.q_norm.weight"),
            vec![lhd],
            det(lhd, s + 9, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.self_attn.k_proj.weight"),
            vec![l_kvh * lhd, hidden],
            det(l_kvh * lhd * hidden, s + 10, 0.05, 0.0),
        ));
        tensors.push((
            format!("{lp}.self_attn.k_norm.weight"),
            vec![lhd],
            det(lhd, s + 11, 0.05, 1.0),
        ));
        if !is_full {
            // Sliding layers have v_proj; full layers omit v_proj (attention_k_eq_v = true)
            tensors.push((
                format!("{lp}.self_attn.v_proj.weight"),
                vec![l_kvh * lhd, hidden],
                det(l_kvh * lhd * hidden, s + 12, 0.05, 0.0),
            ));
        }
        tensors.push((
            format!("{lp}.self_attn.o_proj.weight"),
            vec![hidden, nh * lhd],
            det(hidden * nh * lhd, s + 13, 0.05, 0.0),
        ));

        tensors.push((
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            det(inter * hidden, s + 14, 0.05, 0.0),
        ));
        tensors.push((
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, hidden],
            det(inter * hidden, s + 15, 0.05, 0.0),
        ));
        tensors.push((
            format!("{lp}.mlp.down_proj.weight"),
            vec![hidden, inter],
            det(hidden * inter, s + 16, 0.05, 0.0),
        ));

        // MoE weights
        tensors.push((
            format!("{lp}.router.proj.weight"),
            vec![num_experts, hidden],
            det(num_experts * hidden, s + 17, 0.05, 0.0),
        ));
        tensors.push((
            format!("{lp}.router.scale"),
            vec![hidden],
            det(hidden, s + 18, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.router.per_expert_scale"),
            vec![num_experts],
            det(num_experts, s + 19, 0.05, 1.0),
        ));
        tensors.push((
            format!("{lp}.experts.gate_up_proj"),
            vec![num_experts, 2 * moe_inter, hidden],
            det(num_experts * 2 * moe_inter * hidden, s + 20, 0.04, 0.0),
        ));
        tensors.push((
            format!("{lp}.experts.down_proj"),
            vec![num_experts, hidden, moe_inter],
            det(num_experts * hidden * moe_inter, s + 21, 0.04, 0.0),
        ));

        // Distinct decoder vs encoder layer_scalar
        tensors.push((format!("{lp}.layer_scalar"), vec![1], vec![0.95]));
        tensors.push((
            format!("model.encoder.language_model.layers.{l}.layer_scalar"),
            vec![1],
            vec![1.05],
        ));
    }

    write_safetensors(&dir.join("model.safetensors"), &tensors);
    dir
}

#[test]
fn diffusion_gemma_config_loading_and_multi_canvas_generation() {
    let dir = synthesize_diffusion_gemma_model("e2e");
    let backend = Backend::new(DevicePreference::Cpu).unwrap();
    let model = Gemma4Model::load(&dir, backend).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(model.config.text_config.is_diffusion());
    assert!(model.config.text_config.enable_moe_block);
    assert!(model.config.text_config.attention_k_eq_v);
    let diff = model.config.text_config.diffusion.as_ref().unwrap();
    assert_eq!(diff.canvas_length, 8);
    assert_eq!(diff.max_denoising_steps, 6);
    assert!(model.config.eos_token_ids.contains(&95));

    let prompt = vec![2u32, 10, 11, 12, 13];
    let params = SamplingParams {
        max_new_tokens: 14, // spans 2 canvases of length 8
        seed: 77,
        ..SamplingParams::default()
    };

    let mut streamed = Vec::new();
    let out1 = model
        .generate(&prompt, &[], &[], &params, |t| streamed.push(t))
        .unwrap();
    assert_eq!(out1, streamed);
    assert!(!out1.is_empty() && out1.len() <= 14);

    // Same seed must produce identical output
    let out2 = model.generate(&prompt, &[], &[], &params, |_| {}).unwrap();
    assert_eq!(out1, out2);

    // Persistent KV cache + prefix reuse must produce identical output and never leak canvas KV
    let mut cache = model.new_cache();
    let mut cached_tokens = Vec::new();
    let out3 = model
        .generate_with_cache(
            &prompt,
            &[],
            &[],
            &params,
            &mut cache,
            &mut cached_tokens,
            |_| true,
        )
        .unwrap();
    assert_eq!(out1, out3);
    assert_eq!(cache.seq_len, cached_tokens.len());

    // Re-running with the same prompt reuses the prefix cache cleanly
    let out4 = model
        .generate_with_cache(
            &prompt,
            &[],
            &[],
            &params,
            &mut cache,
            &mut cached_tokens,
            |_| true,
        )
        .unwrap();
    assert_eq!(out1, out4);
}

#[test]
fn diffusion_canvas_attention_respects_prefix_sliding_window_and_ring_buffer() {
    let num_heads = 2;
    let num_kv_heads = 1;
    let head_dim = 8;
    let past_len = 10;
    let canvas_len = 4;
    let total_kv = past_len + canvas_len;
    let sliding_window = 5; // prefix keys allowed: [10 + 1 - 5 .. 10) = [6..10) plus canvas [10..14)
    let ring_cap = 12; // smaller than total_kv=14 to verify ring wrapping

    let kv_dim = num_kv_heads * head_dim;
    let q: Vec<f32> = (0..canvas_len * num_heads * head_dim)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k_lin: Vec<f32> = (0..total_kv * kv_dim)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v_lin: Vec<f32> = (0..total_kv * kv_dim)
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();

    // Populate ring buffer with positions 0..total_kv
    let mut k_ring = vec![0.0f32; ring_cap * kv_dim];
    let mut v_ring = vec![0.0f32; ring_cap * kv_dim];
    for pos in 0..total_kv {
        let slot = pos % ring_cap;
        k_ring[slot * kv_dim..(slot + 1) * kv_dim]
            .copy_from_slice(&k_lin[pos * kv_dim..(pos + 1) * kv_dim]);
        v_ring[slot * kv_dim..(slot + 1) * kv_dim]
            .copy_from_slice(&v_lin[pos * kv_dim..(pos + 1) * kv_dim]);
    }

    let out_lin = diffusion_canvas_gqa_attention_kv(
        &q,
        CpuKvRef::F32(&k_lin, &v_lin),
        canvas_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        Some(sliding_window),
        0,
        1,
    );
    let out_ring = diffusion_canvas_gqa_attention_kv(
        &q,
        CpuKvRef::F32(&k_ring, &v_ring),
        canvas_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        Some(sliding_window),
        ring_cap,
        1,
    );

    let max_diff = out_lin
        .iter()
        .zip(out_ring.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "diffusion canvas linear vs ring mismatch: {max_diff}"
    );

    // Mutating prefix positions 0..6 (outside [past_len + 1 - sliding_window .. total_kv))
    // must have ZERO effect on the output.
    let mut k_perturbed = k_lin.clone();
    let mut v_perturbed = v_lin.clone();
    for pos in 0..(past_len + 1 - sliding_window) {
        for d in 0..kv_dim {
            k_perturbed[pos * kv_dim + d] = 999.0;
            v_perturbed[pos * kv_dim + d] = -999.0;
        }
    }
    let out_perturbed = diffusion_canvas_gqa_attention_kv(
        &q,
        CpuKvRef::F32(&k_perturbed, &v_perturbed),
        canvas_len,
        past_len,
        total_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        Some(sliding_window),
        0,
        1,
    );
    let diff_out_of_window = out_lin
        .iter()
        .zip(out_perturbed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_out_of_window < 1e-6,
        "out-of-window prefix leaked into diffusion canvas attention: {diff_out_of_window}"
    );
}
