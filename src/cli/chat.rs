//! Interactive `gemma4 chat` REPL with zero-dependency line editing, tab completion,
//! multi-line input, Ctrl+C generation abort, ANSI markdown + reasoning display,
//! prompt state badges, timing stats, and rich slash commands.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::DevicePreference;
use crate::cli::load_model_and_tokenizer;
use crate::cli::render::StreamMarkdown;
use crate::cli::term::{
    clear_interrupt, install_sigint_handler, is_interrupted, is_tty_stdin, is_tty_stdout,
    should_use_color, unquote_path, LineEditor, ReadResult, Style,
};
use crate::error::{Error, Result};
use crate::media::{load_wav_16khz, ProcessedAudio, ProcessedImage, RgbImage};
use crate::model::{
    expand_multimodal_tokens, extract_audio_for_config, preprocess_image_for_config, SamplingParams,
};
use crate::server::gemma4_tools::{
    format_gemma4_chat_prompt, ChatMessage, Gemma4StreamParser, StreamEvent,
};

#[derive(Debug)]
struct ChatArgs {
    model_dir: Option<PathBuf>,
    mmproj_path: Option<PathBuf>,
    no_mmproj: bool,
    mtp_path: Option<PathBuf>,
    device: DevicePreference,
    threads: Option<usize>,
    n_cpu_moe: usize,
    ctx_size: Option<usize>,
    kv_type: crate::model::text::KvCacheType,
    kv_cache_path: Option<PathBuf>,
    params: SamplingParams,
    system_prompt: Option<String>,
    image_tokens: Option<usize>,
    think: bool,
    no_color: bool,
}

fn parse_chat_args(args: &[String]) -> Result<ChatArgs> {
    let mut cfg = ChatArgs {
        model_dir: crate::cli::env_path("GEMMA4_MODEL"),
        mmproj_path: crate::cli::env_path("GEMMA4_MMPROJ"),
        no_mmproj: false,
        mtp_path: crate::cli::env_path("GEMMA4_MTP"),
        device: crate::cli::env_device(DevicePreference::Auto)?,
        threads: crate::cli::env_threads()?,
        n_cpu_moe: crate::cli::env_n_cpu_moe()?,
        ctx_size: None,
        kv_type: crate::cli::env_kv_type()?,
        kv_cache_path: None,
        params: SamplingParams::default(),
        system_prompt: None,
        image_tokens: None,
        think: false,
        no_color: false,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                cfg.model_dir = Some(PathBuf::from(crate::cli::req_arg(args, i, "--model")?));
            }
            "--mmproj" => {
                i += 1;
                cfg.mmproj_path = Some(PathBuf::from(crate::cli::req_arg(args, i, "--mmproj")?));
            }
            "--no-mmproj" => {
                cfg.no_mmproj = true;
            }
            "--mtp" => {
                i += 1;
                cfg.mtp_path = Some(PathBuf::from(crate::cli::req_arg(args, i, "--mtp")?));
            }
            "--mtp-steps" => {
                i += 1;
                cfg.params.mtp_steps = crate::cli::req_arg(args, i, "--mtp-steps")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --mtp-steps".into()))?;
            }
            "--device" => {
                i += 1;
                cfg.device = crate::cli::parse_device(crate::cli::req_arg(args, i, "--device")?)?;
            }
            "--cpu-moe" => {
                cfg.n_cpu_moe = usize::MAX;
            }
            "--n-cpu-moe" => {
                i += 1;
                cfg.n_cpu_moe =
                    crate::cli::parse_n_cpu_moe(crate::cli::req_arg(args, i, "--n-cpu-moe")?)?;
            }
            "--threads" | "-t" => {
                i += 1;
                cfg.threads = Some(crate::cli::parse_threads(crate::cli::req_arg(
                    args,
                    i,
                    "--threads",
                )?)?);
            }
            "--ctx-size" | "-c" => {
                i += 1;
                cfg.ctx_size = Some(
                    crate::cli::req_arg(args, i, "--ctx-size")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --ctx-size".into()))?,
                );
            }
            "--kv-type" => {
                i += 1;
                cfg.kv_type = crate::model::text::KvCacheType::parse(crate::cli::req_arg(
                    args,
                    i,
                    "--kv-type",
                )?)?;
            }
            "--kv-cache" => {
                i += 1;
                cfg.kv_cache_path =
                    Some(PathBuf::from(crate::cli::req_arg(args, i, "--kv-cache")?));
            }
            "--max-tokens" => {
                i += 1;
                cfg.params.max_new_tokens =
                    crate::cli::req_arg(args, i, "--max-tokens")?
                        .parse()
                        .map_err(|_| Error::InvalidArg("invalid --max-tokens".into()))?;
            }
            "--temperature" => {
                i += 1;
                cfg.params.temperature = crate::cli::req_arg(args, i, "--temperature")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --temperature".into()))?;
            }
            "--top-p" => {
                i += 1;
                cfg.params.top_p = crate::cli::req_arg(args, i, "--top-p")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-p".into()))?;
            }
            "--top-k" => {
                i += 1;
                cfg.params.top_k = crate::cli::req_arg(args, i, "--top-k")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --top-k".into()))?;
            }
            "--min-p" => {
                i += 1;
                cfg.params.min_p = crate::cli::req_arg(args, i, "--min-p")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --min-p".into()))?;
            }
            "--repeat-penalty" | "--repetition-penalty" => {
                i += 1;
                cfg.params.repetition_penalty = crate::cli::req_arg(args, i, "--repeat-penalty")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --repeat-penalty".into()))?;
            }
            "--presence-penalty" => {
                i += 1;
                cfg.params.presence_penalty = crate::cli::req_arg(args, i, "--presence-penalty")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --presence-penalty".into()))?;
            }
            "--frequency-penalty" => {
                i += 1;
                cfg.params.frequency_penalty = crate::cli::req_arg(args, i, "--frequency-penalty")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --frequency-penalty".into()))?;
            }
            "--seed" => {
                i += 1;
                cfg.params.seed = crate::cli::req_arg(args, i, "--seed")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --seed".into()))?;
            }
            "--system" => {
                i += 1;
                cfg.system_prompt = Some(crate::cli::req_arg(args, i, "--system")?.to_string());
            }
            "--image-tokens" => {
                i += 1;
                let n: usize = crate::cli::req_arg(args, i, "--image-tokens")?
                    .parse()
                    .map_err(|_| Error::InvalidArg("invalid --image-tokens".into()))?;
                if n == 0 {
                    return Err(Error::InvalidArg("--image-tokens must be > 0".into()));
                }
                cfg.image_tokens = Some(n);
            }
            "--think" => {
                cfg.think = true;
            }
            "--no-color" => {
                cfg.no_color = true;
            }
            other => return Err(Error::InvalidArg(format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    Ok(cfg)
}

fn make_msg(role: &str, content: String, reasoning: Option<String>) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content,
        reasoning_content: reasoning,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

fn format_tok_count(n: usize) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn format_prompt(
    style: Style,
    interactive: bool,
    pending_imgs: usize,
    pending_auds: usize,
    ctx_used: usize,
    ctx_max: usize,
    think: bool,
) -> String {
    if !interactive {
        return String::new();
    }
    let mut parts = Vec::new();
    if pending_imgs > 0 {
        parts.push(format!("{pending_imgs} img"));
    }
    if pending_auds > 0 {
        parts.push(format!("{pending_auds} aud"));
    }
    if think {
        parts.push("think".to_string());
    }
    if ctx_used > 0 {
        parts.push(format!(
            "{}/{}",
            format_tok_count(ctx_used),
            format_tok_count(ctx_max)
        ));
    }
    if parts.is_empty() {
        format!("{} ", style.prompt_arrow(">>>"))
    } else {
        let badge = format!("[{}]", parts.join(" · "));
        format!(
            "{} {} ",
            style.prompt_badge(&badge),
            style.prompt_arrow(">>>")
        )
    }
}

fn print_help(style: Style) {
    println!("{}", style.bold("Chat REPL commands:"));
    let rows = [
        ("/help", "Show this help message"),
        (
            "/image <path>",
            "Attach an image (JPEG, PNG, BMP, PPM) to next turn",
        ),
        ("/audio <path>", "Attach a 16kHz WAV file to next turn"),
        ("/unattach", "Discard pending un-sent media attachments"),
        ("/undo", "Remove the last user/assistant exchange"),
        ("/retry", "Regenerate the last assistant reply"),
        ("/system [text]", "Show or update the system prompt"),
        (
            "/set <k> <v>",
            "Set temperature, top-p, top-k, max-tokens, seed, mtp-steps, think",
        ),
        ("/think [on|off]", "Toggle reasoning/thought mode"),
        ("/status", "Show context usage, media, and sampling params"),
        ("/save <path>", "Save conversation (.md or .json)"),
        ("/reset, /clear", "Clear conversation history and KV cache"),
        ("/quit, /exit", "Exit REPL"),
    ];
    for (cmd, desc) in rows {
        println!("  {}  {}", style.cyan(&format!("{cmd:<16}")), desc);
    }
    println!(
        "\n{}",
        style.dim("Tips: trailing '\\' or '\"\"\"' / '```' for multi-line · Tab to complete · ↑/↓ history · Ctrl+C stops generation")
    );
}

fn apply_set_command(
    arg: &str,
    params: &mut SamplingParams,
    think: &mut bool,
) -> std::result::Result<String, String> {
    let mut parts = arg.split_whitespace();
    let Some(key) = parts.next() else {
        return Err("usage: /set <key> <value>".into());
    };
    let Some(val) = parts.next() else {
        return Err(format!("missing value for '{key}'"));
    };
    match key {
        "temperature" | "temp" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.temperature = v;
            Ok(format!("temperature = {v}"))
        }
        "top-p" | "top_p" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.top_p = v;
            Ok(format!("top-p = {v}"))
        }
        "top-k" | "top_k" => {
            let v: usize = val.parse().map_err(|_| "invalid integer".to_string())?;
            params.top_k = v;
            Ok(format!("top-k = {v}"))
        }
        "min-p" | "min_p" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.min_p = v;
            Ok(format!("min-p = {v}"))
        }
        "repeat-penalty" | "repeat_penalty" | "repetition-penalty" | "repetition_penalty" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.repetition_penalty = v;
            Ok(format!("repeat-penalty = {v}"))
        }
        "presence-penalty" | "presence_penalty" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.presence_penalty = v;
            Ok(format!("presence-penalty = {v}"))
        }
        "frequency-penalty" | "frequency_penalty" => {
            let v: f32 = val.parse().map_err(|_| "invalid float".to_string())?;
            params.frequency_penalty = v;
            Ok(format!("frequency-penalty = {v}"))
        }
        "max-tokens" | "max_tokens" => {
            let v: usize = val.parse().map_err(|_| "invalid integer".to_string())?;
            params.max_new_tokens = v;
            Ok(format!("max-tokens = {v}"))
        }
        "seed" => {
            let v: u64 = val.parse().map_err(|_| "invalid integer".to_string())?;
            params.seed = v;
            Ok(format!("seed = {v}"))
        }
        "mtp-steps" | "mtp_steps" => {
            let v: usize = val.parse().map_err(|_| "invalid integer".to_string())?;
            params.mtp_steps = v;
            Ok(format!("mtp-steps = {v}"))
        }
        "think" => match val.to_ascii_lowercase().as_str() {
            "on" | "true" | "1" => {
                *think = true;
                Ok("think = on".into())
            }
            "off" | "false" | "0" => {
                *think = false;
                Ok("think = off".into())
            }
            _ => Err("expected on or off".into()),
        },
        other => Err(format!(
            "unknown setting '{other}' (try temperature, top-p, top-k, min-p, repeat-penalty, presence-penalty, frequency-penalty, max-tokens, seed, mtp-steps, think)"
        )),
    }
}

fn export_transcript(path: &Path, history: &[ChatMessage]) -> Result<()> {
    let is_json = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let out = if is_json {
        let mut s = String::from("[\n");
        for (i, m) in history.iter().enumerate() {
            if i > 0 {
                s.push_str(",\n");
            }
            s.push_str("  {\"role\":");
            s.push_str(&json_quote(&m.role));
            s.push_str(",\"content\":");
            s.push_str(&json_quote(&m.content));
            if let Some(r) = &m.reasoning_content {
                s.push_str(",\"reasoning_content\":");
                s.push_str(&json_quote(r));
            }
            s.push('}');
        }
        s.push_str("\n]\n");
        s
    } else {
        let mut s = String::new();
        for m in history {
            s.push_str(&format!("## {}\n\n", m.role));
            if let Some(r) = &m.reasoning_content {
                if !r.is_empty() {
                    s.push_str("<thought>\n");
                    s.push_str(r);
                    s.push_str("\n</thought>\n\n");
                }
            }
            s.push_str(&m.content);
            s.push_str("\n\n");
        }
        s
    };

    std::fs::write(path, out)?;
    Ok(())
}

fn json_quote(s: &str) -> String {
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

pub fn cmd_chat(args: &[String]) -> Result<()> {
    let cfg = parse_chat_args(args)?;
    let model_dir = cfg
        .model_dir
        .ok_or_else(|| Error::InvalidArg("missing --model".into()))?;
    let (mut model, tok) = load_model_and_tokenizer(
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

    let interactive = is_tty_stdin();
    let use_color = interactive && should_use_color(cfg.no_color);
    let style = Style::new(use_color);
    let show_stats = interactive && is_tty_stdout();

    let mut params = cfg.params;
    let mut system_prompt = cfg.system_prompt;
    let mut think_enabled = cfg.think;

    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = &system_prompt {
        history.push(make_msg("system", sys.clone(), None));
    }

    let mut cache = model.new_cache();
    let mut cached_tokens = Vec::new();
    if let Some(path) = &cfg.kv_cache_path {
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

    let mut all_images: Vec<ProcessedImage> = Vec::new();
    let mut all_audios: Vec<ProcessedAudio> = Vec::new();
    let mut pending_imgs: usize = 0;
    let mut pending_auds: usize = 0;
    let mut pending_media_tags = String::new();
    // Exact token IDs of the active pure-text conversation so multi-turn KV prefix reuse
    // never breaks due to BPE decode->re-encode drift (e.g. `\n`+`\n` merging into `\n\n`).
    let mut session_tokens: Vec<u32> = Vec::new();

    if interactive {
        install_sigint_handler();
        println!(
            "{} {}",
            style.bold("Gemma 4 Interactive Chat"),
            style.dim("(/help for commands, Ctrl+C to interrupt, /quit to exit)")
        );
    }

    let mut editor = LineEditor::new(interactive);
    let mut retry_pending = false;

    loop {
        let user_content = if retry_pending {
            retry_pending = false;
            None
        } else {
            let prompt = format_prompt(
                style,
                interactive,
                pending_imgs,
                pending_auds,
                cached_tokens.len(),
                model.max_ctx_len,
                think_enabled,
            );
            if interactive {
                println!();
            }
            let cont = if interactive {
                style.dim("... ")
            } else {
                String::new()
            };
            let line = match editor.read_line(&prompt, &cont)? {
                ReadResult::Eof => break,
                ReadResult::Interrupted => continue,
                ReadResult::Line(l) => l,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if interactive {
                editor.push_history(trimmed);
            }

            if trimmed == "/quit" || trimmed == "/exit" {
                break;
            }
            if trimmed == "/help" {
                print_help(style);
                continue;
            }
            if trimmed == "/reset" || trimmed == "/clear" {
                history.clear();
                if let Some(sys) = &system_prompt {
                    history.push(make_msg("system", sys.clone(), None));
                }
                all_images.clear();
                all_audios.clear();
                pending_imgs = 0;
                pending_auds = 0;
                pending_media_tags.clear();
                cache.clear();
                cached_tokens.clear();
                session_tokens.clear();
                println!("{}", style.dim("Conversation reset."));
                continue;
            }
            if trimmed == "/unattach" {
                let drop_i = pending_imgs.min(all_images.len());
                all_images.truncate(all_images.len() - drop_i);
                let drop_a = pending_auds.min(all_audios.len());
                all_audios.truncate(all_audios.len() - drop_a);
                pending_imgs = 0;
                pending_auds = 0;
                pending_media_tags.clear();
                println!("{}", style.dim("Pending media cleared."));
                continue;
            }
            if trimmed == "/undo" {
                let mut removed = 0;
                if history.last().is_some_and(|m| m.role == "assistant") {
                    history.pop();
                    removed += 1;
                }
                if history.last().is_some_and(|m| m.role == "user") {
                    if let Some(u) = history.pop() {
                        let drop_imgs = u.content.matches("<|image|>").count();
                        let drop_auds = u.content.matches("<|audio|>").count();
                        let keep_imgs = all_images.len().saturating_sub(drop_imgs + pending_imgs);
                        all_images.drain(
                            keep_imgs..keep_imgs + drop_imgs.min(all_images.len() - keep_imgs),
                        );
                        let keep_auds = all_audios.len().saturating_sub(drop_auds + pending_auds);
                        all_audios.drain(
                            keep_auds..keep_auds + drop_auds.min(all_audios.len() - keep_auds),
                        );
                    }
                    removed += 1;
                }
                if removed > 0 {
                    session_tokens.clear();
                    println!(
                        "{}",
                        style.dim(&format!("Undid last turn ({removed} message(s))."))
                    );
                } else {
                    println!("{}", style.dim("Nothing to undo."));
                }
                continue;
            }
            if trimmed == "/retry" {
                if history.last().is_some_and(|m| m.role == "assistant") {
                    history.pop();
                }
                if history.last().is_some_and(|m| m.role == "user") {
                    session_tokens.clear();
                    retry_pending = true;
                    continue;
                }
                println!("{}", style.dim("No previous turn to retry."));
                continue;
            }
            if trimmed == "/status" {
                let msg_count = history.iter().filter(|m| m.role != "system").count();
                println!(
                    "{}\n  model:       {}\n  context:     {} / {} tokens cached\n  messages:    {}\n  media:       {} img ({} pending), {} aud ({} pending)\n  think:       {}\n  sampling:    temp={} top-p={} top-k={} min-p={} rep={} pres={} freq={} max-tokens={} seed={} mtp-steps={}",
                    style.bold("Session status:"),
                    model_dir.display(),
                    cached_tokens.len(),
                    model.max_ctx_len,
                    msg_count,
                    all_images.len(),
                    pending_imgs,
                    all_audios.len(),
                    pending_auds,
                    if think_enabled { "on" } else { "off" },
                    params.temperature,
                    params.top_p,
                    params.top_k,
                    params.min_p,
                    params.repetition_penalty,
                    params.presence_penalty,
                    params.frequency_penalty,
                    params.max_new_tokens,
                    params.seed,
                    params.mtp_steps,
                );
                continue;
            }
            if trimmed == "/think" {
                println!(
                    "{}",
                    style.dim(&format!(
                        "think = {}",
                        if think_enabled { "on" } else { "off" }
                    ))
                );
                continue;
            }
            if let Some(arg) = trimmed.strip_prefix("/think ") {
                match arg.trim().to_ascii_lowercase().as_str() {
                    "on" | "true" | "1" => {
                        if !think_enabled {
                            think_enabled = true;
                            session_tokens.clear();
                        }
                        println!("{}", style.dim("think = on"));
                    }
                    "off" | "false" | "0" => {
                        if think_enabled {
                            think_enabled = false;
                            session_tokens.clear();
                        }
                        println!("{}", style.dim("think = off"));
                    }
                    _ => println!("{}", style.red("Usage: /think [on|off]")),
                }
                continue;
            }
            if trimmed == "/system" {
                match &system_prompt {
                    Some(s) => println!("{}", style.dim(&format!("system: {s}"))),
                    None => println!("{}", style.dim("system: (none)")),
                }
                continue;
            }
            if let Some(arg) = trimmed.strip_prefix("/system ") {
                let text = arg.trim();
                history.retain(|m| m.role != "system");
                session_tokens.clear();
                if text.is_empty() || text == "clear" {
                    system_prompt = None;
                    println!("{}", style.dim("System prompt cleared."));
                } else {
                    system_prompt = Some(text.to_string());
                    history.insert(0, make_msg("system", text.to_string(), None));
                    println!("{}", style.dim("System prompt updated."));
                }
                continue;
            }
            if let Some(arg) = trimmed.strip_prefix("/set ") {
                let prev_think = think_enabled;
                match apply_set_command(arg, &mut params, &mut think_enabled) {
                    Ok(msg) => {
                        if think_enabled != prev_think {
                            session_tokens.clear();
                        }
                        println!("{}", style.dim(&msg));
                    }
                    Err(e) => println!("{}", style.red(&e)),
                }
                continue;
            }
            if let Some(raw_path) = trimmed.strip_prefix("/save ") {
                let p = unquote_path(raw_path);
                match export_transcript(Path::new(&p), &history) {
                    Ok(()) => println!("{}", style.green(&format!("Saved transcript to {p}"))),
                    Err(e) => println!("{}", style.red(&format!("Failed to save: {e}"))),
                }
                continue;
            }
            if let Some(raw_path) = trimmed.strip_prefix("/image ") {
                let vc = match &model.config.vision_config {
                    Some(vc) => vc,
                    None => {
                        println!("{}", style.yellow("Model does not have a vision tower."));
                        continue;
                    }
                };
                let p = unquote_path(raw_path);
                match RgbImage::load_file(Path::new(&p)).and_then(|rgb| {
                    preprocess_image_for_config(
                        &rgb,
                        vc,
                        cfg.image_tokens.unwrap_or(vc.default_output_length),
                    )
                }) {
                    Ok(img) => {
                        println!(
                            "{}",
                            style.green(&format!(
                                "Attached image ({} soft tokens).",
                                img.num_soft_tokens
                            ))
                        );
                        all_images.push(img);
                        pending_imgs += 1;
                        pending_media_tags.push_str("<|image|>");
                    }
                    Err(e) => println!("{}", style.red(&format!("Failed to load image: {e}"))),
                }
                continue;
            }
            if let Some(raw_path) = trimmed.strip_prefix("/audio ") {
                let ac = match &model.config.audio_config {
                    Some(ac) => ac,
                    None => {
                        println!("{}", style.yellow("Model does not have an audio tower."));
                        continue;
                    }
                };
                let p = unquote_path(raw_path);
                match load_wav_16khz(Path::new(&p)) {
                    Ok(wav) => {
                        let aud = extract_audio_for_config(&wav, ac);
                        println!(
                            "{}",
                            style.green(&format!(
                                "Attached audio ({} soft tokens).",
                                aud.num_soft_tokens
                            ))
                        );
                        all_audios.push(aud);
                        pending_auds += 1;
                        pending_media_tags.push_str("<|audio|>");
                    }
                    Err(e) => println!("{}", style.red(&format!("Failed to load audio: {e}"))),
                }
                continue;
            }

            let turn_imgs = pending_imgs;
            let turn_auds = pending_auds;
            let content = if pending_media_tags.is_empty() {
                trimmed.to_string()
            } else {
                let s = format!("{pending_media_tags}{trimmed}");
                pending_media_tags.clear();
                pending_imgs = 0;
                pending_auds = 0;
                s
            };
            Some((content, turn_imgs, turn_auds))
        };

        let (new_user_content, turn_new_imgs, turn_new_auds) = match user_content {
            Some((content, ti, ta)) => {
                history.push(make_msg("user", content.clone(), None));
                (Some(content), ti, ta)
            }
            None => (None, 0, 0),
        };

        let input_ids = if !session_tokens.is_empty() && new_user_content.is_some() {
            let content = new_user_content.as_deref().unwrap_or("");
            let delta = format!("<|turn>user\n{content}<turn|>\n<|turn>model\n");
            let delta_raw = tok.encode(&delta, false);
            let img_start = all_images.len().saturating_sub(turn_new_imgs);
            let aud_start = all_audios.len().saturating_sub(turn_new_auds);
            let delta_expanded = expand_multimodal_tokens(
                &delta_raw,
                &model.config,
                &all_images[img_start..],
                &all_audios[aud_start..],
            );
            session_tokens.extend_from_slice(&delta_expanded);
            session_tokens.clone()
        } else {
            let prompt = format_gemma4_chat_prompt(&history, &[], None, think_enabled);
            let raw_ids = tok.encode(&prompt, true);
            let expanded =
                expand_multimodal_tokens(&raw_ids, &model.config, &all_images, &all_audios);
            session_tokens = expanded.clone();
            expanded
        };

        let reused_toks = if cache.seq_len == cached_tokens.len() {
            let cache_keys = crate::model::multimodal_cache_keys(
                &input_ids,
                &model.config,
                &all_images,
                &all_audios,
            );
            let (common, skip_imgs, skip_auds) = crate::model::multimodal_common_prefix(
                &input_ids,
                &cache_keys,
                &cached_tokens,
                &model.config,
                &all_images,
                &all_audios,
            );
            let suffix_has_media = skip_imgs < all_images.len() || skip_auds < all_audios.len();
            let batch_fits = !suffix_has_media
                || cache.can_append_batch(common, input_ids.len().saturating_sub(common));
            if batch_fits && cache.can_truncate(common) {
                common
            } else {
                0
            }
        } else {
            0
        };
        let prefill_new = input_ids.len().saturating_sub(reused_toks);

        clear_interrupt();
        let t0 = Instant::now();
        let mut first_tok_at: Option<Instant> = None;
        let mut reply = String::new();
        let mut reasoning = String::new();
        let mut in_thought_display = false;
        let mut printed_assistant_label = false;

        let stdout = io::stdout();
        let mut handle = stdout.lock();
        if interactive && is_tty_stdout() {
            let _ = write!(handle, "{}", style.dim("thinking…"));
            let _ = handle.flush();
        }

        let mut stream_dec = tok.stream_decoder(false);
        let mut parser = Gemma4StreamParser::new(Vec::new());
        let mut md = StreamMarkdown::new(style);

        let mut emit_events = |events: Vec<StreamEvent>, h: &mut io::StdoutLock<'_>| {
            for ev in events {
                match ev {
                    StreamEvent::Reasoning(r) => {
                        if r.is_empty() {
                            continue;
                        }
                        reasoning.push_str(&r);
                        if think_enabled {
                            if !in_thought_display {
                                in_thought_display = true;
                                if interactive {
                                    let _ = write!(h, "\r\x1b[2K");
                                }
                                let _ = writeln!(h, "{}", style.dim_italic("thought:"));
                            }
                            let _ = write!(h, "{}", style.dim_italic(&r));
                            let _ = h.flush();
                        }
                    }
                    StreamEvent::Content(c) => {
                        if c.is_empty() {
                            continue;
                        }
                        if in_thought_display {
                            in_thought_display = false;
                            let _ = write!(h, "\n\n");
                        }
                        if !printed_assistant_label {
                            printed_assistant_label = true;
                            if interactive && is_tty_stdout() {
                                let _ = write!(h, "\r\x1b[2K");
                                let _ = write!(h, "{} ", style.assistant_label("gemma4:"));
                            }
                        }
                        reply.push_str(&c);
                        let formatted = md.push(&c);
                        if !formatted.is_empty() {
                            let _ = write!(h, "{formatted}");
                            let _ = h.flush();
                        }
                    }
                    StreamEvent::ToolCall { .. } | StreamEvent::StopHit => {}
                }
            }
        };

        let gen = model.generate_with_cache(
            &input_ids,
            &all_images,
            &all_audios,
            &params,
            &mut cache,
            &mut cached_tokens,
            |tok_id| {
                if first_tok_at.is_none() {
                    first_tok_at = Some(Instant::now());
                }
                let piece = stream_dec.push(tok_id);
                if !piece.is_empty() {
                    let events = parser.push(&piece);
                    emit_events(events, &mut handle);
                }
                !is_interrupted() && !parser.is_stopped()
            },
        )?;

        let tail = stream_dec.finish();
        if !tail.is_empty() {
            let events = parser.push(&tail);
            emit_events(events, &mut handle);
        }
        let final_events = parser.finish();
        emit_events(final_events, &mut handle);

        let md_tail = md.finish();
        if !md_tail.is_empty() {
            let _ = write!(handle, "{md_tail}");
        }
        if first_tok_at.is_none() && interactive && is_tty_stdout() {
            let _ = write!(handle, "\r\x1b[2K");
        }
        let was_interrupted = is_interrupted();
        if was_interrupted {
            let _ = write!(handle, " {}", style.yellow("[interrupted]"));
        }
        writeln!(handle)?;
        let _ = handle.flush();

        if show_stats {
            let dt = t0.elapsed().as_secs_f64();
            if let (Some(t1), true) = (first_tok_at, gen.len() > 1) {
                let prefill_s = t1.duration_since(t0).as_secs_f64();
                let decode_s = t1.elapsed().as_secs_f64();
                let decode_toks = gen.len() - 1;
                let prefill_label = if reused_toks > 0 {
                    format!(
                        "prefill {} new + {} cached ({:.1} t/s)",
                        prefill_new,
                        reused_toks,
                        prefill_new as f64 / prefill_s.max(1e-6),
                    )
                } else {
                    format!(
                        "prefill {} tok ({:.1} t/s)",
                        input_ids.len(),
                        input_ids.len() as f64 / prefill_s.max(1e-6),
                    )
                };
                eprintln!(
                    "{}",
                    style.dim(&format!(
                        "  [{prefill_label} · decode {} tok ({:.1} t/s) · {:.2}s]",
                        decode_toks,
                        decode_toks as f64 / decode_s.max(1e-6),
                        dt,
                    ))
                );
            } else if !gen.is_empty() {
                eprintln!(
                    "{}",
                    style.dim(&format!(
                        "  [{} tok in {:.2}s ({:.1} t/s)]",
                        gen.len(),
                        dt,
                        gen.len() as f64 / dt.max(1e-6),
                    ))
                );
            }
        }

        if let Some(path) = &cfg.kv_cache_path {
            if cache.seq_len > 0 && cache.seq_len == cached_tokens.len() {
                if let Err(e) = model.save_kv_cache(path, &cache, &cached_tokens) {
                    eprintln!(
                        "warning: failed to save KV cache to {}: {e}",
                        path.display()
                    );
                }
            }
        }

        if !reply.is_empty() || !reasoning.is_empty() {
            if !session_tokens.is_empty() {
                session_tokens.extend_from_slice(&gen);
                session_tokens.extend(tok.encode("<turn|>\n", false));
            }
            history.push(make_msg(
                "assistant",
                reply,
                if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning)
                },
            ));
        } else {
            session_tokens.clear();
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chat_args_accepts_common_and_chat_flags() {
        let args: Vec<String> = [
            "--model",
            "m.gguf",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "20",
            "--min-p",
            "0.05",
            "--repeat-penalty",
            "1.1",
            "--presence-penalty",
            "0.2",
            "--frequency-penalty",
            "0.3",
            "-t",
            "4",
            "--seed",
            "99",
            "--think",
            "--no-color",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_chat_args(&args).unwrap();
        assert_eq!(cfg.model_dir.as_deref(), Some(Path::new("m.gguf")));
        assert_eq!(cfg.threads, Some(4));
        assert!((cfg.params.temperature - 0.7).abs() < 1e-6);
        assert!((cfg.params.top_p - 0.9).abs() < 1e-6);
        assert_eq!(cfg.params.top_k, 20);
        assert!((cfg.params.min_p - 0.05).abs() < 1e-6);
        assert!((cfg.params.repetition_penalty - 1.1).abs() < 1e-6);
        assert!((cfg.params.presence_penalty - 0.2).abs() < 1e-6);
        assert!((cfg.params.frequency_penalty - 0.3).abs() < 1e-6);
        assert_eq!(cfg.params.seed, 99);
        assert!(cfg.think);
        assert!(cfg.no_color);
    }

    #[test]
    fn apply_set_command_updates_params_and_think() {
        let mut p = SamplingParams::default();
        let mut think = false;
        assert!(apply_set_command("temp 0.8", &mut p, &mut think).is_ok());
        assert!((p.temperature - 0.8).abs() < 1e-6);
        assert!(apply_set_command("top-p 0.85", &mut p, &mut think).is_ok());
        assert!((p.top_p - 0.85).abs() < 1e-6);
        assert!(apply_set_command("top-k 16", &mut p, &mut think).is_ok());
        assert_eq!(p.top_k, 16);
        assert!(apply_set_command("max-tokens 256", &mut p, &mut think).is_ok());
        assert_eq!(p.max_new_tokens, 256);
        assert!(apply_set_command("think on", &mut p, &mut think).is_ok());
        assert!(think);
        assert!(apply_set_command("bogus 1", &mut p, &mut think).is_err());
    }

    #[test]
    fn json_quote_escapes_control_chars() {
        assert_eq!(json_quote("a\"b\nc\\d"), "\"a\\\"b\\nc\\\\d\"");
    }
}
