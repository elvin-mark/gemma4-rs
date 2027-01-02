//! Standardized inference benchmark subcommand (`gemma4 bench`).
//!
//! Measures prompt prefill (`pp<N>`), autoregressive token generation (`tg<N>` with optional
//! prefilled KV depth `@d<D>` and `--mtp` speculative decoding), and bidirectional embedding
//! throughput (`embed<N>` for `EmbeddingGemma 2`), outputting Markdown, JSON, or CSV tables.

use std::path::PathBuf;
use std::time::Instant;

use crate::backend::DevicePreference;
use crate::error::{Error, Result};
use crate::model::text::KvCacheType;
use crate::model::Gemma4Model;

use super::{
    env_device, env_kv_type, env_n_cpu_moe, env_path, env_threads, load_model_and_tokenizer,
    parse_device, parse_n_cpu_moe, parse_threads, req_arg,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Markdown,
    Json,
    Csv,
}

impl OutputFormat {
    fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "md" | "markdown" | "table" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            other => Err(Error::InvalidArg(format!(
                "invalid --format '{other}' (expected md, json, or csv)"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
struct BenchArgs {
    model_dir: Option<PathBuf>,
    mmproj_path: Option<PathBuf>,
    no_mmproj: bool,
    mtp_path: Option<PathBuf>,
    mtp_steps: usize,
    device: DevicePreference,
    threads: Option<usize>,
    n_cpu_moe: usize,
    ctx_size: Option<usize>,
    kv_type: KvCacheType,
    prompt_lens: Vec<usize>,
    gen_lens: Vec<usize>,
    depths: Vec<usize>,
    reps: usize,
    warmup: bool,
    format: OutputFormat,
}

fn parse_usize_csv(raw: &str, flag: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: usize = trimmed
            .parse()
            .map_err(|_| Error::InvalidArg(format!("invalid {flag} value '{trimmed}'")))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err(Error::InvalidArg(format!(
            "{flag} requires at least one value"
        )));
    }
    Ok(out)
}

fn parse_bench_args(args: &[String]) -> Result<BenchArgs> {
    let mut cfg = BenchArgs {
        model_dir: env_path("GEMMA4_MODEL"),
        mmproj_path: env_path("GEMMA4_MMPROJ"),
        // Skip auto-loading mmproj by default for text benchmarks unless explicitly requested.
        no_mmproj: true,
        mtp_path: env_path("GEMMA4_MTP"),
        mtp_steps: 4,
        device: env_device(DevicePreference::Auto)?,
        threads: env_threads()?,
        n_cpu_moe: env_n_cpu_moe()?,
        ctx_size: None,
        kv_type: env_kv_type()?,
        prompt_lens: vec![512],
        gen_lens: vec![128],
        depths: vec![0],
        reps: 3,
        warmup: true,
        format: OutputFormat::Markdown,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                cfg.model_dir = Some(PathBuf::from(req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                cfg.mmproj_path = Some(PathBuf::from(req_arg(args, i, "--mmproj")?));
                cfg.no_mmproj = false;
            }
            "--no-mmproj" => {
                cfg.no_mmproj = true;
            }
            "--mtp" => {
                i += 1;
                cfg.mtp_path = Some(PathBuf::from(req_arg(args, i, "--mtp")?));
            }
            "--mtp-steps" => {
                i += 1;
                cfg.mtp_steps = req_arg(args, i, "--mtp-steps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --mtp-steps".into()))?;
            }
            "--device" => {
                i += 1;
                cfg.device = parse_device(req_arg(args, i, "--device")?)?;
            }
            "--cpu-moe" => {
                cfg.n_cpu_moe = usize::MAX;
            }
            "--n-cpu-moe" => {
                i += 1;
                cfg.n_cpu_moe = parse_n_cpu_moe(req_arg(args, i, "--n-cpu-moe")?)?;
            }
            "--threads" | "-t" => {
                i += 1;
                cfg.threads = Some(parse_threads(req_arg(args, i, "--threads")?)?);
            }
            "--ctx-size" | "-c" => {
                i += 1;
                cfg.ctx_size = Some(
                    req_arg(args, i, "--ctx-size")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --ctx-size".into()))?,
                );
            }
            "--kv-type" => {
                i += 1;
                cfg.kv_type = KvCacheType::parse(req_arg(args, i, "--kv-type")?)?;
            }
            "--prompt-tokens" | "-p" => {
                i += 1;
                cfg.prompt_lens = parse_usize_csv(req_arg(args, i, "--prompt-tokens")?, "-p")?;
            }
            "--gen-tokens" | "-n" => {
                i += 1;
                cfg.gen_lens = parse_usize_csv(req_arg(args, i, "--gen-tokens")?, "-n")?;
            }
            "--depth" | "-d" => {
                i += 1;
                cfg.depths = parse_usize_csv(req_arg(args, i, "--depth")?, "-d")?;
            }
            "--reps" | "-r" => {
                i += 1;
                let r: usize = req_arg(args, i, "--reps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --reps".into()))?;
                if r == 0 {
                    return Err(Error::InvalidArg("--reps must be >= 1".into()));
                }
                cfg.reps = r;
            }
            "--no-warmup" => {
                cfg.warmup = false;
            }
            "--format" => {
                i += 1;
                cfg.format = OutputFormat::parse(req_arg(args, i, "--format")?)?;
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    Ok(cfg)
}

#[derive(Debug, Clone)]
struct BenchRow {
    test: String,
    prompt_tokens: usize,
    gen_tokens: usize,
    depth: usize,
    tok_s_mean: f64,
    tok_s_std: f64,
    ms_per_tok: f64,
    mtp_accept_pct: Option<f64>,
    mtp_tok_per_verify: Option<f64>,
}

fn mean_and_std(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    if samples.len() < 2 {
        return (mean, 0.0);
    }
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Build a deterministic sequence of valid non-EOS, non-multimodal token IDs.
fn synthetic_tokens(model: &Gemma4Model, len: usize) -> Vec<u32> {
    let cfg = &model.config;
    let vocab = cfg.text_config.vocab_size.max(1) as u32;
    let bos = cfg.text_config.bos_token_id.min(vocab - 1);
    let pad = cfg.text_config.pad_token_id;
    let blocked = |id: u32| {
        id == pad
            || cfg.eos_token_ids.contains(&id)
            || id == cfg.boi_token_id
            || id == cfg.eoi_token_id
            || id == cfg.image_token_id
            || id == cfg.video_token_id
            || id == cfg.boa_token_id
            || id == cfg.eoa_token_id
            || id == cfg.audio_token_id
    };

    let mut ids = Vec::with_capacity(len);
    if len == 0 {
        return ids;
    }
    ids.push(bos);
    let mut candidate = 100u32 % vocab;
    for _ in 1..len {
        let mut tries = 0u32;
        while blocked(candidate) && tries < vocab {
            candidate = (candidate + 1) % vocab;
            tries += 1;
        }
        ids.push(candidate);
        candidate = (candidate.wrapping_add(37)) % vocab;
    }
    ids
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_results(
    format: OutputFormat,
    model_name: &str,
    backend_name: &str,
    kv_type: KvCacheType,
    load_time_s: f64,
    reps: usize,
    rows: &[BenchRow],
) -> String {
    match format {
        OutputFormat::Markdown => {
            let has_mtp = rows.iter().any(|r| r.mtp_accept_pct.is_some());
            let mut out = format!(
                "Model: {model_name} | Backend: {backend_name} | KV: {} | Load: {load_time_s:.2}s | Reps: {reps}\n\n",
                kv_type.as_str()
            );
            if has_mtp {
                out.push_str("| Test | Prompt | Gen | Depth | tok/s (mean ± std) | ms/tok | MTP (acc% / tok/step) |\n");
                out.push_str("|------|-------:|----:|------:|-------------------:|-------:|----------------------:|\n");
            } else {
                out.push_str("| Test | Prompt | Gen | Depth | tok/s (mean ± std) | ms/tok |\n");
                out.push_str("|------|-------:|----:|------:|-------------------:|-------:|\n");
            }
            for r in rows {
                if has_mtp {
                    let mtp_col = match (r.mtp_accept_pct, r.mtp_tok_per_verify) {
                        (Some(acc), Some(tpv)) => format!("{acc:.1}% / {tpv:.2}"),
                        _ => "-".to_string(),
                    };
                    out.push_str(&format!(
                        "| {:<14} | {:>6} | {:>3} | {:>5} | {:>8.2} ± {:>6.2} | {:>6.2} | {:>21} |\n",
                        r.test,
                        r.prompt_tokens,
                        r.gen_tokens,
                        r.depth,
                        r.tok_s_mean,
                        r.tok_s_std,
                        r.ms_per_tok,
                        mtp_col
                    ));
                } else {
                    out.push_str(&format!(
                        "| {:<14} | {:>6} | {:>3} | {:>5} | {:>8.2} ± {:>6.2} | {:>6.2} |\n",
                        r.test,
                        r.prompt_tokens,
                        r.gen_tokens,
                        r.depth,
                        r.tok_s_mean,
                        r.tok_s_std,
                        r.ms_per_tok
                    ));
                }
            }
            out
        }
        OutputFormat::Csv => {
            let mut out = String::from(
                "model,backend,kv_type,test,prompt_tokens,gen_tokens,depth,tok_s_mean,tok_s_std,ms_per_tok,mtp_accept_pct,mtp_tok_per_verify\n",
            );
            for r in rows {
                let acc = r
                    .mtp_accept_pct
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default();
                let tpv = r
                    .mtp_tok_per_verify
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_default();
                out.push_str(&format!(
                    "{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{}\n",
                    json_escape(model_name),
                    json_escape(backend_name),
                    kv_type.as_str(),
                    r.test,
                    r.prompt_tokens,
                    r.gen_tokens,
                    r.depth,
                    r.tok_s_mean,
                    r.tok_s_std,
                    r.ms_per_tok,
                    acc,
                    tpv
                ));
            }
            out
        }
        OutputFormat::Json => {
            let mut out = String::new();
            out.push_str("{\n");
            out.push_str(&format!("  \"model\": {},\n", json_escape(model_name)));
            out.push_str(&format!("  \"backend\": {},\n", json_escape(backend_name)));
            out.push_str(&format!(
                "  \"kv_type\": {},\n",
                json_escape(kv_type.as_str())
            ));
            out.push_str(&format!("  \"load_time_s\": {load_time_s:.4},\n"));
            out.push_str(&format!("  \"reps\": {reps},\n"));
            out.push_str("  \"results\": [\n");
            for (idx, r) in rows.iter().enumerate() {
                let comma = if idx + 1 < rows.len() { "," } else { "" };
                let mtp_fields = match (r.mtp_accept_pct, r.mtp_tok_per_verify) {
                    (Some(acc), Some(tpv)) => {
                        format!(", \"mtp_accept_pct\": {acc:.2}, \"mtp_tok_per_verify\": {tpv:.3}")
                    }
                    _ => String::new(),
                };
                out.push_str(&format!(
                    "    {{\"test\": {}, \"prompt_tokens\": {}, \"gen_tokens\": {}, \"depth\": {}, \"tok_s_mean\": {:.3}, \"tok_s_std\": {:.3}, \"ms_per_tok\": {:.3}{mtp_fields}}}{comma}\n",
                    json_escape(&r.test),
                    r.prompt_tokens,
                    r.gen_tokens,
                    r.depth,
                    r.tok_s_mean,
                    r.tok_s_std,
                    r.ms_per_tok
                ));
            }
            out.push_str("  ]\n}\n");
            out
        }
    }
}

pub(super) fn cmd_bench(args: &[String]) -> Result<()> {
    let cfg = parse_bench_args(args)?;
    let model_dir = cfg
        .model_dir
        .ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let model_label = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gemma4")
        .to_string();

    let t_load = Instant::now();
    let (mut model, _tok) = load_model_and_tokenizer(
        &model_dir,
        cfg.mmproj_path.as_deref(),
        cfg.no_mmproj,
        cfg.mtp_path.as_deref(),
        cfg.device,
        cfg.threads,
        cfg.n_cpu_moe,
    )?;
    if let Some(c) = cfg.ctx_size {
        model.set_ctx_size(c)?;
    }
    model.set_kv_type(cfg.kv_type);
    let load_time_s = t_load.elapsed().as_secs_f64();
    let backend_name = model.backend.name();

    let is_encoder = model.config.text_config.is_bidirectional_encoder;
    let use_mtp = model.mtp_drafter.is_some() && cfg.mtp_steps > 0 && !is_encoder;

    // Untimed warmup so GPU kernels, CUDA Graphs, and OS page cache are warm.
    if cfg.warmup {
        let warm_len = 16usize.min(model.max_ctx_len.max(1));
        let warm_ids = synthetic_tokens(&model, warm_len);
        if is_encoder {
            let _ = model.embed(&warm_ids, &[], &[], None, true)?;
        } else {
            let mut cache = model.new_cache();
            if use_mtp {
                let (next_tok, hidden) = model.bench_prefill_with_hidden(&warm_ids, &mut cache)?;
                let _ = model.bench_decode_mtp(
                    next_tok,
                    &hidden,
                    4.min(model.max_ctx_len.saturating_sub(cache.seq_len)),
                    cfg.mtp_steps,
                    &mut cache,
                )?;
            } else {
                let next_tok = model.bench_prefill(&warm_ids, &mut cache)?;
                let _ = model.bench_decode_greedy(
                    next_tok,
                    4.min(model.max_ctx_len.saturating_sub(cache.seq_len)),
                    &mut cache,
                )?;
            }
        }
    }

    let mut rows = Vec::new();

    if is_encoder {
        for &pp in &cfg.prompt_lens {
            if pp == 0 {
                continue;
            }
            let ids = synthetic_tokens(&model, pp);
            let mut rates = Vec::with_capacity(cfg.reps);
            for _ in 0..cfg.reps {
                let t0 = Instant::now();
                let _ = model.embed(&ids, &[], &[], None, true)?;
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                rates.push(pp as f64 / dt);
            }
            let (mean, std) = mean_and_std(&rates);
            rows.push(BenchRow {
                test: format!("embed{pp}"),
                prompt_tokens: pp,
                gen_tokens: 0,
                depth: 0,
                tok_s_mean: mean,
                tok_s_std: std,
                ms_per_tok: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
                mtp_accept_pct: None,
                mtp_tok_per_verify: None,
            });
        }
    } else {
        // Prompt prefill sweeps (`pp<N>`)
        for &pp in &cfg.prompt_lens {
            if pp == 0 {
                continue;
            }
            let ids = synthetic_tokens(&model, pp);
            let mut rates = Vec::with_capacity(cfg.reps);
            for _ in 0..cfg.reps {
                let mut cache = model.new_cache();
                let t0 = Instant::now();
                let _ = model.bench_prefill(&ids, &mut cache)?;
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                rates.push(pp as f64 / dt);
            }
            let (mean, std) = mean_and_std(&rates);
            rows.push(BenchRow {
                test: format!("pp{pp}"),
                prompt_tokens: pp,
                gen_tokens: 0,
                depth: 0,
                tok_s_mean: mean,
                tok_s_std: std,
                ms_per_tok: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
                mtp_accept_pct: None,
                mtp_tok_per_verify: None,
            });
        }

        // Token generation sweeps (`tg<N>` across optional KV depths)
        for &depth in &cfg.depths {
            let seed_len = depth.max(1);
            let seed_ids = synthetic_tokens(&model, seed_len);
            for &tg in &cfg.gen_lens {
                if tg == 0 {
                    continue;
                }
                let mut rates = Vec::with_capacity(cfg.reps);
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut total_verify = 0usize;
                let mut total_gen = 0usize;

                for _ in 0..cfg.reps {
                    let mut cache = model.new_cache();
                    if use_mtp {
                        let (next_tok, hidden) =
                            model.bench_prefill_with_hidden(&seed_ids, &mut cache)?;
                        let t0 = Instant::now();
                        let st = model.bench_decode_mtp(
                            next_tok,
                            &hidden,
                            tg,
                            cfg.mtp_steps,
                            &mut cache,
                        )?;
                        let dt = t0.elapsed().as_secs_f64().max(1e-9);
                        rates.push(st.generated as f64 / dt);
                        total_drafted += st.drafted;
                        total_accepted += st.accepted;
                        total_verify += st.verify_steps;
                        total_gen += st.generated;
                    } else {
                        let next_tok = model.bench_prefill(&seed_ids, &mut cache)?;
                        let t0 = Instant::now();
                        let n = model.bench_decode_greedy(next_tok, tg, &mut cache)?;
                        let dt = t0.elapsed().as_secs_f64().max(1e-9);
                        rates.push(n as f64 / dt);
                    }
                }

                let (mean, std) = mean_and_std(&rates);
                let mut label = if depth > 0 {
                    format!("tg{tg}@d{depth}")
                } else {
                    format!("tg{tg}")
                };
                if use_mtp {
                    label.push_str(&format!("+mtp{}", cfg.mtp_steps));
                }
                let (mtp_acc, mtp_tpv) = if use_mtp && total_drafted > 0 && total_verify > 0 {
                    (
                        Some(100.0 * total_accepted as f64 / total_drafted as f64),
                        Some(total_gen as f64 / total_verify as f64),
                    )
                } else {
                    (None, None)
                };
                rows.push(BenchRow {
                    test: label,
                    prompt_tokens: 0,
                    gen_tokens: tg,
                    depth,
                    tok_s_mean: mean,
                    tok_s_std: std,
                    ms_per_tok: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
                    mtp_accept_pct: mtp_acc,
                    mtp_tok_per_verify: mtp_tpv,
                });
            }
        }
    }

    let rendered = format_results(
        cfg.format,
        &model_label,
        &backend_name,
        cfg.kv_type,
        load_time_s,
        cfg.reps,
        &rows,
    );
    print!("{rendered}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::json::JsonValue;

    #[test]
    fn parse_bench_args_defaults_and_overrides() {
        let args: Vec<String> = [
            "--model",
            "e4b",
            "-p",
            "128,512",
            "-n",
            "64,128",
            "-d",
            "0,2048",
            "-r",
            "5",
            "-t",
            "4",
            "--kv-type",
            "q8_0",
            "--format",
            "json",
            "--no-warmup",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_bench_args(&args).unwrap();
        assert_eq!(cfg.model_dir, Some(PathBuf::from("e4b")));
        assert_eq!(cfg.prompt_lens, vec![128, 512]);
        assert_eq!(cfg.gen_lens, vec![64, 128]);
        assert_eq!(cfg.depths, vec![0, 2048]);
        assert_eq!(cfg.reps, 5);
        assert_eq!(cfg.threads, Some(4));
        assert_eq!(cfg.kv_type, KvCacheType::Q8_0);
        assert_eq!(cfg.format, OutputFormat::Json);
        assert!(!cfg.warmup);
        assert!(cfg.no_mmproj);

        let bad_reps: Vec<String> = ["-r", "0"].iter().map(|s| s.to_string()).collect();
        assert!(parse_bench_args(&bad_reps).is_err());
    }

    #[test]
    fn stats_and_output_formats_render_valid_md_csv_and_json() {
        let (mean, std) = mean_and_std(&[10.0, 12.0, 14.0]);
        assert!((mean - 12.0).abs() < 1e-9);
        assert!((std - 2.0).abs() < 1e-9);

        let rows = vec![
            BenchRow {
                test: "pp512".into(),
                prompt_tokens: 512,
                gen_tokens: 0,
                depth: 0,
                tok_s_mean: 1200.5,
                tok_s_std: 12.3,
                ms_per_tok: 0.83,
                mtp_accept_pct: None,
                mtp_tok_per_verify: None,
            },
            BenchRow {
                test: "tg128+mtp4".into(),
                prompt_tokens: 0,
                gen_tokens: 128,
                depth: 0,
                tok_s_mean: 64.0,
                tok_s_std: 0.5,
                ms_per_tok: 15.625,
                mtp_accept_pct: Some(68.5),
                mtp_tok_per_verify: Some(2.74),
            },
        ];

        let md = format_results(
            OutputFormat::Markdown,
            "gemma-4-E4B.gguf",
            "CPU (8 threads, AVX2+FMA)",
            KvCacheType::F16,
            0.35,
            3,
            &rows,
        );
        assert!(md.contains("| Test |"));
        assert!(md.contains("tg128+mtp4"));
        assert!(md.contains("68.5% / 2.74"));

        let csv = format_results(
            OutputFormat::Csv,
            "gemma-4-E4B.gguf",
            "CPU (8 threads, AVX2+FMA)",
            KvCacheType::F16,
            0.35,
            3,
            &rows,
        );
        assert_eq!(csv.lines().count(), 3);

        let json_str = format_results(
            OutputFormat::Json,
            "gemma-4-E4B.gguf",
            "CPU (8 threads, AVX2+FMA)",
            KvCacheType::Q8_0,
            0.35,
            3,
            &rows,
        );
        let parsed = JsonValue::parse(&json_str).expect("valid JSON");
        assert_eq!(parsed.get("kv_type").and_then(|v| v.as_str()), Some("q8_0"));
        assert_eq!(
            parsed
                .get("results")
                .and_then(|v| v.as_array())
                .map(|a| a.len()),
            Some(2)
        );
    }
}
