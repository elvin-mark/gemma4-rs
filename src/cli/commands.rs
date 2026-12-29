//! CLI subcommand implementations (`generate`, `embed`, `serve`, `verify`).

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::{Backend, DevicePreference};
use crate::error::{Error, Result};
use crate::formats::json::JsonValue;
use crate::media::{
    extract_audio_features, load_wav_16khz, preprocess_image, ProcessedAudio, ProcessedImage,
    RgbImage,
};
use crate::model::constrained::{CompiledSchema, ConstrainedDecoder, ResponseFormat, VocabIndex};
use crate::model::{expand_multimodal_tokens, Gemma4Model, SamplingParams};
use crate::server;
use crate::tokenizer::format_chat_prompt;

use super::{env_device, env_kv_type, env_path, load_model_and_tokenizer, parse_device, req_arg};

pub(super) fn cmd_generate(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = env_path("GEMMA4_MODEL");
    let mut mmproj_path: Option<PathBuf> = env_path("GEMMA4_MMPROJ");
    let mut no_mmproj = false;
    let mut mtp_path: Option<PathBuf> = env_path("GEMMA4_MTP");
    let mut prompt = String::new();
    let mut device = env_device(DevicePreference::Auto)?;
    let mut ctx_size: Option<usize> = None;
    let mut kv_type = env_kv_type()?;
    let mut kv_cache_path: Option<PathBuf> = None;
    let mut params = SamplingParams::default();
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut audio_paths: Vec<PathBuf> = Vec::new();
    let mut image_tokens: Option<usize> = None;
    let mut raw_prompt = false;
    let mut response_format: Option<ResponseFormat> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(req_arg(args, i, "--mmproj")?));
            }
            "--no-mmproj" => {
                no_mmproj = true;
            }
            "--mtp" => {
                i += 1;
                mtp_path = Some(PathBuf::from(req_arg(args, i, "--mtp")?));
            }
            "--mtp-steps" => {
                i += 1;
                params.mtp_steps = req_arg(args, i, "--mtp-steps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --mtp-steps".into()))?;
            }
            "--prompt" => {
                i += 1;
                prompt = req_arg(args, i, "--prompt")?.to_string();
            }
            "--device" => {
                i += 1;
                device = parse_device(req_arg(args, i, "--device")?)?;
            }
            "--ctx-size" | "-c" => {
                i += 1;
                ctx_size = Some(
                    req_arg(args, i, "--ctx-size")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --ctx-size".into()))?,
                );
            }
            "--kv-type" => {
                i += 1;
                kv_type = crate::model::text::KvCacheType::parse(req_arg(args, i, "--kv-type")?)?;
            }
            "--kv-cache" => {
                i += 1;
                kv_cache_path = Some(PathBuf::from(req_arg(args, i, "--kv-cache")?));
            }
            "--max-tokens" => {
                i += 1;
                params.max_new_tokens = req_arg(args, i, "--max-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --max-tokens".into()))?;
            }
            "--temperature" => {
                i += 1;
                params.temperature = req_arg(args, i, "--temperature")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --temperature".into()))?;
            }
            "--top-p" => {
                i += 1;
                params.top_p = req_arg(args, i, "--top-p")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-p".into()))?;
            }
            "--top-k" => {
                i += 1;
                params.top_k = req_arg(args, i, "--top-k")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-k".into()))?;
            }
            "--seed" => {
                i += 1;
                params.seed = req_arg(args, i, "--seed")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --seed".into()))?;
            }
            "--diffusion-steps" => {
                i += 1;
                params.diffusion_steps = Some(
                    req_arg(args, i, "--diffusion-steps")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --diffusion-steps".into()))?,
                );
            }
            "--diffusion-entropy-bound" => {
                i += 1;
                params.diffusion_entropy_bound = Some(
                    req_arg(args, i, "--diffusion-entropy-bound")?
                        .parse()
                        .map_err(|_| {
                            Error::InvalidArg("invalid --diffusion-entropy-bound".into())
                        })?,
                );
            }
            "--diffusion-t-min" => {
                i += 1;
                params.diffusion_t_min = Some(
                    req_arg(args, i, "--diffusion-t-min")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --diffusion-t-min".into()))?,
                );
            }
            "--diffusion-t-max" => {
                i += 1;
                params.diffusion_t_max = Some(
                    req_arg(args, i, "--diffusion-t-max")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --diffusion-t-max".into()))?,
                );
            }
            "--diffusion-confidence-threshold" => {
                i += 1;
                params.diffusion_confidence_threshold = Some(
                    req_arg(args, i, "--diffusion-confidence-threshold")?
                        .parse()
                        .map_err(|_| {
                            Error::InvalidArg("invalid --diffusion-confidence-threshold".into())
                        })?,
                );
            }
            "--diffusion-stability-threshold" => {
                i += 1;
                params.diffusion_stability_threshold = Some(
                    req_arg(args, i, "--diffusion-stability-threshold")?
                        .parse()
                        .map_err(|_| {
                            Error::InvalidArg("invalid --diffusion-stability-threshold".into())
                        })?,
                );
            }
            "--image" => {
                i += 1;
                image_paths.push(PathBuf::from(req_arg(args, i, "--image")?));
            }
            "--audio" => {
                i += 1;
                audio_paths.push(PathBuf::from(req_arg(args, i, "--audio")?));
            }
            "--image-tokens" => {
                i += 1;
                let n: usize = req_arg(args, i, "--image-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --image-tokens".into()))?;
                if n == 0 {
                    return Err(Error::InvalidArg("--image-tokens must be > 0".into()));
                }
                image_tokens = Some(n);
            }
            "--raw" => {
                raw_prompt = true;
            }
            "--json" => {
                response_format = Some(ResponseFormat::JsonObject);
            }
            "--json-schema" => {
                i += 1;
                let spec = req_arg(args, i, "--json-schema")?;
                let schema_text = if spec.trim_start().starts_with('{') {
                    spec.to_string()
                } else {
                    std::fs::read_to_string(spec).map_err(|e| {
                        Error::InvalidArg(format!("failed to read --json-schema '{spec}': {e}"))
                    })?
                };
                let schema_val = JsonValue::parse(&schema_text).map_err(|e| {
                    Error::InvalidArg(format!("invalid JSON in --json-schema: {e}"))
                })?;
                response_format = Some(ResponseFormat::JsonSchema(schema_val));
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let (mut model, tok) = load_model_and_tokenizer(
        &model_dir,
        mmproj_path.as_deref(),
        no_mmproj,
        mtp_path.as_deref(),
        device,
    )?;
    if let Some(c) = ctx_size {
        model.set_ctx_size(c)?;
    }
    model.set_kv_type(kv_type);

    let mut images = Vec::new();
    for p in &image_paths {
        let vc = model
            .config
            .vision_config
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision tower".into()))?;
        let rgb = RgbImage::load_file(p)?;
        images.push(preprocess_image(
            &rgb,
            vc.patch_size,
            vc.pooling_kernel_size,
            image_tokens.unwrap_or(vc.default_output_length),
        )?);
    }

    let mut audios = Vec::new();
    for p in &audio_paths {
        let ac = model
            .config
            .audio_config
            .as_ref()
            .ok_or_else(|| Error::Model("model has no audio tower".into()))?;
        let wav = load_wav_16khz(p)?;
        audios.push(extract_audio_features(
            &wav,
            ac.subsampling_conv_channels[0],
        ));
    }

    let formatted_prompt = if raw_prompt {
        prompt.clone()
    } else {
        let mut user_content = String::new();
        if !images.is_empty() && !prompt.contains("<|image|>") {
            for _ in 0..images.len() {
                user_content.push_str("\n\n<|image|>\n\n");
            }
        }
        if !audios.is_empty() && !prompt.contains("<|audio|>") {
            for _ in 0..audios.len() {
                user_content.push_str("<|audio|>");
            }
        }
        user_content.push_str(&prompt);
        format_chat_prompt(&[("user".to_string(), user_content)])
    };

    let raw_ids = tok.encode(&formatted_prompt, true);
    let input_ids = expand_multimodal_tokens(&raw_ids, &model.config, &images, &audios);

    let mut cache = model.new_cache();
    let mut cached_tokens = Vec::new();
    if let Some(path) = &kv_cache_path {
        if path.exists() {
            match model.load_kv_cache(path, &mut cache) {
                Ok(toks) => {
                    eprintln!(
                        "Loaded prefix KV cache from {} ({} tokens)",
                        path.display(),
                        toks.len()
                    );
                    cached_tokens = toks;
                }
                Err(e) => {
                    eprintln!("Ignoring incompatible KV cache at {}: {e}", path.display());
                    cache.clear();
                }
            }
        }
    }

    let compiled_schema = match &response_format {
        Some(rf) => Some(CompiledSchema::from_response_format(rf)?),
        None => None,
    };
    let vocab_index = compiled_schema
        .as_ref()
        .map(|_| VocabIndex::from_tokenizer(&tok, &model.config.eos_token_ids));
    let mut constrained = match (vocab_index.as_ref(), compiled_schema) {
        (Some(vi), Some(sc)) => Some(ConstrainedDecoder::new(vi, sc, false)),
        _ => None,
    };

    let t0 = Instant::now();
    let mut first_tok_at: Option<Instant> = None;
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let mut stream_dec = tok.stream_decoder(true);
    let gen = if kv_cache_path.is_some() || constrained.is_some() {
        model.generate_with_cache_constrained(
            &input_ids,
            &images,
            &audios,
            &params,
            &mut cache,
            &mut cached_tokens,
            constrained.as_mut(),
            |tok_id| {
                if first_tok_at.is_none() {
                    first_tok_at = Some(Instant::now());
                }
                let s = stream_dec.push(tok_id);
                if !s.is_empty() {
                    let _ = write!(handle, "{s}");
                    let _ = handle.flush();
                }
                true
            },
        )?
    } else {
        model.generate(&input_ids, &images, &audios, &params, |tok_id| {
            if first_tok_at.is_none() {
                first_tok_at = Some(Instant::now());
            }
            let s = stream_dec.push(tok_id);
            if !s.is_empty() {
                let _ = write!(handle, "{s}");
                let _ = handle.flush();
            }
        })?
    };
    let tail = stream_dec.finish();
    if !tail.is_empty() {
        let _ = write!(handle, "{tail}");
        let _ = handle.flush();
    }
    writeln!(handle)?;
    if let Some(path) = &kv_cache_path {
        if cache.seq_len > 0 && cache.seq_len == cached_tokens.len() {
            if let Err(e) = model.save_kv_cache(path, &cache, &cached_tokens) {
                eprintln!(
                    "warning: failed to save KV cache to {}: {e}",
                    path.display()
                );
            } else {
                eprintln!(
                    "Saved prefix KV cache to {} ({} tokens)",
                    path.display(),
                    cached_tokens.len()
                );
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    if model.config.text_config.is_diffusion() && !gen.is_empty() {
        eprintln!(
            "Diffusion: {} tok in {:.2}s ({:.1} tok/s) | Prompt: {} tok",
            gen.len(),
            dt,
            gen.len() as f64 / dt.max(1e-6),
            input_ids.len(),
        );
    } else if let (Some(t1), true) = (first_tok_at, gen.len() > 1) {
        let prefill_s = t1.duration_since(t0).as_secs_f64();
        let decode_s = t1.elapsed().as_secs_f64();
        let decode_toks = gen.len() - 1;
        eprintln!(
            "Prompt: {} tok ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.1} tok/s) | Total: {} tok in {:.2}s ({:.1} tok/s)",
            input_ids.len(),
            input_ids.len() as f64 / prefill_s.max(1e-6),
            decode_toks,
            decode_s,
            decode_toks as f64 / decode_s.max(1e-6),
            gen.len(),
            dt,
            gen.len() as f64 / dt.max(1e-6)
        );
    } else {
        eprintln!(
            "Generated {} tokens in {:.2}s ({:.1} tok/s)",
            gen.len(),
            dt,
            gen.len() as f64 / dt.max(1e-6)
        );
    }
    Ok(())
}

pub(super) fn cmd_embed(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = env_path("GEMMA4_MODEL");
    let mut mmproj_path: Option<PathBuf> = env_path("GEMMA4_MMPROJ");
    let mut no_mmproj = false;
    let mut prompt = String::new();
    let mut device = env_device(DevicePreference::Auto)?;
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut audio_paths: Vec<PathBuf> = Vec::new();
    let mut image_tokens: Option<usize> = None;
    let mut dimensions: Option<usize> = None;
    let mut normalize = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(req_arg(args, i, "--mmproj")?));
            }
            "--no-mmproj" => {
                no_mmproj = true;
            }
            "--prompt" => {
                i += 1;
                prompt = req_arg(args, i, "--prompt")?.to_string();
            }
            "--device" => {
                i += 1;
                device = parse_device(req_arg(args, i, "--device")?)?;
            }
            "--image" => {
                i += 1;
                image_paths.push(PathBuf::from(req_arg(args, i, "--image")?));
            }
            "--audio" => {
                i += 1;
                audio_paths.push(PathBuf::from(req_arg(args, i, "--audio")?));
            }
            "--image-tokens" => {
                i += 1;
                let n: usize = req_arg(args, i, "--image-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --image-tokens".into()))?;
                if n == 0 {
                    return Err(Error::InvalidArg("--image-tokens must be > 0".into()));
                }
                image_tokens = Some(n);
            }
            "--dim" | "--dimensions" => {
                i += 1;
                let n: usize = req_arg(args, i, "--dim")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --dim".into()))?;
                dimensions = Some(n);
            }
            "--no-normalize" => {
                normalize = false;
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let (model, tok) =
        load_model_and_tokenizer(&model_dir, mmproj_path.as_deref(), no_mmproj, None, device)?;

    let mut images = Vec::new();
    for p in &image_paths {
        let vc = model
            .config
            .vision_config
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision tower".into()))?;
        let rgb = RgbImage::load_file(p)?;
        images.push(preprocess_image(
            &rgb,
            vc.patch_size,
            vc.pooling_kernel_size,
            image_tokens.unwrap_or(vc.default_output_length),
        )?);
    }

    let mut audios = Vec::new();
    for p in &audio_paths {
        let ac = model
            .config
            .audio_config
            .as_ref()
            .ok_or_else(|| Error::Model("model has no audio tower".into()))?;
        let wav = load_wav_16khz(p)?;
        audios.push(extract_audio_features(
            &wav,
            ac.subsampling_conv_channels[0],
        ));
    }

    let mut content = String::new();
    if !images.is_empty() && !prompt.contains("<|image|>") {
        for _ in 0..images.len() {
            content.push_str("<|image|>");
        }
    }
    if !audios.is_empty() && !prompt.contains("<|audio|>") {
        for _ in 0..audios.len() {
            content.push_str("<|audio|>");
        }
    }
    content.push_str(&prompt);

    let raw_ids = tok.encode(&content, true);
    let input_ids = expand_multimodal_tokens(&raw_ids, &model.config, &images, &audios);

    let t0 = Instant::now();
    let emb = model.embed(&input_ids, &images, &audios, dimensions, normalize)?;
    let dt = t0.elapsed().as_secs_f64();

    let mut out = String::with_capacity(emb.len() * 14 + 64);
    out.push_str("{\"dimensions\":");
    out.push_str(&emb.len().to_string());
    out.push_str(",\"prompt_tokens\":");
    out.push_str(&input_ids.len().to_string());
    out.push_str(",\"embedding\":[");
    for (idx, v) in emb.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!("{v:.7}"));
    }
    out.push_str("]}");
    println!("{out}");
    eprintln!(
        "Embedded {} tokens -> {}-d vector in {:.2}ms",
        input_ids.len(),
        emb.len(),
        dt * 1e3
    );
    Ok(())
}

pub(super) fn cmd_serve(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = env_path("GEMMA4_MODEL");
    let mut mmproj_path: Option<PathBuf> = env_path("GEMMA4_MMPROJ");
    let mut no_mmproj = false;
    let mut mtp_path: Option<PathBuf> = env_path("GEMMA4_MTP");
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut device = env_device(DevicePreference::Auto)?;
    let mut ctx_size: Option<usize> = None;
    let mut kv_type = env_kv_type()?;
    let mut kv_cache_path: Option<PathBuf> = None;
    let mut prefix_cache_slots: usize = 4;
    let mut model_name: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(req_arg(args, i, "--mmproj")?));
            }
            "--no-mmproj" => {
                no_mmproj = true;
            }
            "--mtp" => {
                i += 1;
                mtp_path = Some(PathBuf::from(req_arg(args, i, "--mtp")?));
            }
            "--host" => {
                i += 1;
                host = req_arg(args, i, "--host")?.to_string();
            }
            "--port" => {
                i += 1;
                port = req_arg(args, i, "--port")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --port".into()))?;
            }
            "--device" => {
                i += 1;
                device = parse_device(req_arg(args, i, "--device")?)?;
            }
            "--ctx-size" | "-c" => {
                i += 1;
                ctx_size = Some(
                    req_arg(args, i, "--ctx-size")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --ctx-size".into()))?,
                );
            }
            "--kv-type" => {
                i += 1;
                kv_type = crate::model::text::KvCacheType::parse(req_arg(args, i, "--kv-type")?)?;
            }
            "--kv-cache" => {
                i += 1;
                kv_cache_path = Some(PathBuf::from(req_arg(args, i, "--kv-cache")?));
            }
            "--prefix-cache-slots" => {
                i += 1;
                prefix_cache_slots = req_arg(args, i, "--prefix-cache-slots")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --prefix-cache-slots".into()))?;
            }
            "--model-name" => {
                i += 1;
                model_name = Some(req_arg(args, i, "--model-name")?.to_string());
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let name = model_name.unwrap_or_else(|| {
        model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gemma-4")
            .to_string()
    });
    let (mut model, tok) = load_model_and_tokenizer(
        &model_dir,
        mmproj_path.as_deref(),
        no_mmproj,
        mtp_path.as_deref(),
        device,
    )?;
    if let Some(c) = ctx_size {
        model.set_ctx_size(c)?;
    }
    model.set_kv_type(kv_type);
    server::serve(
        &host,
        port,
        model,
        tok,
        name,
        prefix_cache_slots,
        kv_cache_path,
    )
}

/// Exact numerical verification subcommand used to cross-validate against HuggingFace `transformers`.
pub(super) fn cmd_verify(args: &[String]) -> Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut mtp_path: Option<PathBuf> = None;
    let mut out_hnext_path: Option<PathBuf> = None;
    let mut mtp_gen_tokens: usize = 0;
    let mut input_ids_str: Option<String> = None;
    let mut canvas_ids_str: Option<String> = None;
    let mut self_cond_logits_bin: Option<PathBuf> = None;
    let mut out_logits_path: Option<PathBuf> = None;
    let mut device = DevicePreference::Cpu;
    let mut image_bin: Option<PathBuf> = None;
    let mut image_pos_bin: Option<PathBuf> = None;
    let mut max_patches: usize = 0;
    let mut audio_bin: Option<PathBuf> = None;
    let mut audio_mask_bin: Option<PathBuf> = None;
    let mut audio_frames: usize = 0;
    let mut audio_bins: usize = 0;
    let mut decode_steps: usize = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(req_arg(args, i, "--mmproj")?));
            }
            "--input-ids" => {
                i += 1;
                input_ids_str = Some(req_arg(args, i, "--input-ids")?.to_string());
            }
            "--canvas-ids" => {
                i += 1;
                canvas_ids_str = Some(req_arg(args, i, "--canvas-ids")?.to_string());
            }
            "--self-cond-logits" => {
                i += 1;
                self_cond_logits_bin = Some(PathBuf::from(req_arg(args, i, "--self-cond-logits")?));
            }
            "--out-logits" => {
                i += 1;
                out_logits_path = Some(PathBuf::from(req_arg(args, i, "--out-logits")?));
            }
            "--device" => {
                i += 1;
                device = parse_device(req_arg(args, i, "--device")?)?;
            }
            "--image-bin" => {
                i += 1;
                image_bin = Some(PathBuf::from(req_arg(args, i, "--image-bin")?));
            }
            "--image-pos-bin" => {
                i += 1;
                image_pos_bin = Some(PathBuf::from(req_arg(args, i, "--image-pos-bin")?));
            }
            "--max-patches" => {
                i += 1;
                max_patches = req_arg(args, i, "--max-patches")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --max-patches".into()))?;
            }
            "--audio-bin" => {
                i += 1;
                audio_bin = Some(PathBuf::from(req_arg(args, i, "--audio-bin")?));
            }
            "--audio-mask-bin" => {
                i += 1;
                audio_mask_bin = Some(PathBuf::from(req_arg(args, i, "--audio-mask-bin")?));
            }
            "--audio-frames" => {
                i += 1;
                audio_frames = req_arg(args, i, "--audio-frames")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --audio-frames".into()))?;
            }
            "--audio-bins" => {
                i += 1;
                audio_bins = req_arg(args, i, "--audio-bins")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --audio-bins".into()))?;
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = req_arg(args, i, "--decode-steps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --decode-steps".into()))?;
            }
            "--mtp" => {
                i += 1;
                mtp_path = Some(PathBuf::from(req_arg(args, i, "--mtp")?));
            }
            "--out-hnext" => {
                i += 1;
                out_hnext_path = Some(PathBuf::from(req_arg(args, i, "--out-hnext")?));
            }
            "--mtp-gen-tokens" => {
                i += 1;
                mtp_gen_tokens = req_arg(args, i, "--mtp-gen-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --mtp-gen-tokens".into()))?;
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let input_ids: Vec<u32> = input_ids_str
        .ok_or_else(|| Error::InvalidArg("missing --input-ids".into()))?
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|_| Error::InvalidArg(format!("invalid token id '{s}'")))
        })
        .collect::<Result<Vec<_>>>()?;
    let out_path =
        out_logits_path.ok_or_else(|| Error::InvalidArg("missing --out-logits".into()))?;

    let backend = Backend::new(device)?;
    eprintln!("Verify backend: {}", backend.name());
    let mut model = Gemma4Model::load_with_mmproj(&model_dir, mmproj_path.as_deref(), backend)?;
    if let Some(mp) = &mtp_path {
        model.attach_mtp(mp)?;
    }

    let mut images = Vec::new();
    if let (Some(p_bin), Some(pos_bin)) = (image_bin, image_pos_bin) {
        let p_bytes = std::fs::read(&p_bin)?;
        let pixel_values: Vec<f32> = p_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let pos_bytes = std::fs::read(&pos_bin)?;
        let image_position_ids: Vec<i32> = pos_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        if max_patches == 0 {
            return Err(Error::InvalidArg(
                "--max-patches must be > 0 when --image-bin is provided".into(),
            ));
        }
        let patch_dim = pixel_values.len() / max_patches;
        images.push(ProcessedImage {
            pixel_values,
            image_position_ids,
            max_patches,
            patch_dim,
            num_soft_tokens: 0,
        });
    }

    let mut audios = Vec::new();
    if let (Some(a_bin), Some(m_bin)) = (audio_bin, audio_mask_bin) {
        let a_bytes = std::fs::read(&a_bin)?;
        let input_features: Vec<f32> = a_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let m_bytes = std::fs::read(&m_bin)?;
        let input_features_mask: Vec<bool> = m_bytes.iter().map(|&b| b != 0).collect();
        audios.push(ProcessedAudio {
            input_features,
            input_features_mask,
            num_frames: audio_frames,
            num_mel_bins: audio_bins,
            num_soft_tokens: 0,
        });
    }

    if mtp_gen_tokens > 0 {
        let params_std = SamplingParams {
            max_new_tokens: mtp_gen_tokens,
            temperature: 0.0,
            mtp_steps: 0,
            ..SamplingParams::default()
        };
        let params_mtp = SamplingParams {
            max_new_tokens: mtp_gen_tokens,
            temperature: 0.0,
            mtp_steps: 4,
            ..SamplingParams::default()
        };
        let std_ids = model.generate(&input_ids, &images, &audios, &params_std, |_| {})?;
        let mtp_ids = model.generate(&input_ids, &images, &audios, &params_mtp, |_| {})?;
        if std_ids != mtp_ids {
            return Err(Error::Model(format!(
                "MTP lossless mismatch: std={std_ids:?} vs mtp={mtp_ids:?}"
            )));
        }
        eprintln!(
            "MTP lossless greedy match ({} tokens): {:?}",
            std_ids.len(),
            std_ids
        );
    }

    let mut cache = model.new_cache();
    let (mut logits, h_last) = if let Some(cid_str) = canvas_ids_str {
        let canvas_ids: Vec<u32> = cid_str
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .map_err(|_| Error::InvalidArg(format!("invalid canvas token id '{s}'")))
            })
            .collect::<Result<Vec<_>>>()?;
        model.prefill_diffusion_encoder(&input_ids, &images, &audios, &mut cache)?;
        let soft_embeds = if let Some(sc_path) = self_cond_logits_bin {
            let sc_bytes = std::fs::read(&sc_path)?;
            let sc_logits: Vec<f32> = sc_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Some(model.compute_soft_embeddings_from_logits(&sc_logits, canvas_ids.len()))
        } else {
            None
        };
        let l = model.forward_diffusion_decoder(&canvas_ids, soft_embeds.as_deref(), &mut cache)?;
        (l, None)
    } else if let Some(drafter) = &model.mtp_drafter {
        // Prefill target model, take greedy next token + post-norm hidden state, then run 1 MTP step
        let (t_logits, h_target) =
            model.forward_with_hidden(&input_ids, &images, &audios, &mut cache, false)?;
        let next_id = t_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
        let emb = model.language_model.embed_ids(&[next_id]);
        let (d_logits, h_next) =
            drafter.forward(&emb, &h_target, cache.seq_len, 1, &cache, &model.backend);
        (d_logits, Some(h_next))
    } else {
        let l = model.forward(&input_ids, &images, &audios, &mut cache, decode_steps == 0)?;
        (l, None)
    };

    if let (Some(h_path), Some(h_vec)) = (out_hnext_path, h_last) {
        let mut h_bytes = Vec::with_capacity(h_vec.len() * 4);
        for v in &h_vec {
            h_bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&h_path, &h_bytes)?;
    }

    if decode_steps > 0 {
        let mut all_step_logits = logits.clone();
        for _ in 0..decode_steps {
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            logits = model.forward(&[next_id], &[], &[], &mut cache, false)?;
            all_step_logits.extend_from_slice(&logits);
        }
        logits = all_step_logits;
    }

    let mut out_bytes = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out_path, &out_bytes)?;
    Ok(())
}
