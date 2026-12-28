//! Shared synthetic model fixture helpers for integration tests.

/// Return `dummy_models/dummy_gemma4_e2b` if present, or synthesize a tiny deterministic 4-layer
/// E2B-style SafeTensors model in `temp_dir` so KV/prefix-LRU tests always run on clean checkouts.
pub fn get_or_synthesize_e2b_model(tag: &str) -> (std::path::PathBuf, bool) {
    let existing = std::path::PathBuf::from("dummy_models/dummy_gemma4_e2b");
    if existing.exists() && std::env::var_os("GEMMA4_FORCE_SYNTHETIC_TEST").is_none() {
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
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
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
        let is_full = l % 2 == 1;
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
