mod common;

use gemma4_rs::backend::{Backend, DevicePreference};

use common::get_or_synthesize_e2b_model;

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
    let sliding_layer = cache
        .layers
        .iter()
        .flatten()
        .find(|l| l.sliding_window > 0)
        .expect("expected at least one non-shared sliding layer");
    let full_layer = cache
        .layers
        .iter()
        .flatten()
        .find(|l| l.sliding_window == 0)
        .expect("expected at least one non-shared full-attention layer");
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
