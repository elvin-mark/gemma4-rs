//! Command-line interface: `generate`, interactive `chat` REPL, `serve`, `bench`, and `verify`.

mod bench;
pub mod chat;
mod commands;
pub mod hub;
pub mod render;
pub mod term;
pub mod update;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::{Backend, DevicePreference};
use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::model::{Gemma4Model, ModelLoadOptions};
use crate::tokenizer::Tokenizer;

pub fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    match args[1].as_str() {
        "generate" => commands::cmd_generate(&args[2..]),
        "embed" => commands::cmd_embed(&args[2..]),
        "chat" => chat::cmd_chat(&args[2..]),
        "serve" => commands::cmd_serve(&args[2..]),
        "bench" => bench::cmd_bench(&args[2..]),
        "verify" => commands::cmd_verify(&args[2..]),
        "pull" => hub::cmd_pull(&args[2..]),
        "update" => update::cmd_update(&args[2..]),
        "-V" | "--version" | "version" => {
            println!("gemma4 {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(Error::InvalidArg(format!(
            "unknown subcommand '{other}'. Run with --help for usage."
        ))),
    }
}

fn print_usage() {
    println!(
        "gemma4 - Zero-dependency Rust inference engine for Google Gemma 4 (E2B, E4B, 26B-A4B)

USAGE:
  gemma4 generate --model <DIR> --prompt <TEXT> [OPTIONS]
  gemma4 embed    --model <DIR> [--prompt <TEXT>] [--image <PATH>] [--audio <PATH>] [OPTIONS]
  gemma4 chat     --model <DIR> [OPTIONS]
  gemma4 serve    --model <DIR> [--host 127.0.0.1] [--port 8080] [OPTIONS]
  gemma4 bench    --model <DIR> [-p 512] [-n 128] [-d 0] [-r 3] [--format md|json|csv]
  gemma4 pull     <SPEC> [--quant Q4_K_M] [--no-mmproj] [--list]
  gemma4 update   [--check] [--from-source] [--version TAG]
  gemma4 verify   --model <DIR> --input-ids <IDS> --out-logits <BIN> [OPTIONS]

COMMON OPTIONS:
  --model <SPEC>         Local model path, alias (e2b, e4b, 12b, 26b-a4b, 31b, embeddinggemma2), or HF repo spec
  --mmproj <SPEC>        Optional multimodal projector GGUF path, alias, or HF repo spec
  --no-mmproj            Skip auto-attaching/downloading companion mmproj for aliases or HF specs
  --mtp <PATH>           Optional Gemma 4 MTP drafter GGUF (gemma4-assistant) for speculative decode
  --mtp-steps <N>        Draft tokens per speculative step [default: 4]
  --device <MODE>        auto | cpu | gpu | cuda | metal | vulkan [default: auto]
  --cpu-moe              Keep all MoE expert weights in host RAM on CPU (CUDA/Vulkan hybrid)
  --n-cpu-moe <N>        Keep first N MoE layers' experts on CPU, rest on GPU (CUDA/Vulkan)
  --threads, -t <N>      CPU worker thread count [default: $GEMMA4_THREADS or physical cores]
  --ctx-size, -c <N>     Maximum context length [default: model max_position_embeddings]
  --kv-type <TYPE>       KV cache precision: f16 | q8_0 | f32 [default: $GEMMA4_KV_TYPE or f16]
  --kv-cache <PATH>      Load/save prefix KV cache snapshot on disk (generate/chat/serve)
  --prefix-cache-slots N Host-RAM prefix LRU slots for serve [default: 4]
  --max-tokens <N>       Maximum tokens to generate [default: 128]
  --temperature <F>      Sampling temperature (0 = greedy) [default: 0.0]
  --top-p <F>            Nucleus sampling probability [default: 0.95]
  --top-k <N>            Top-K sampling cutoff [default: 40]
  --min-p <F>            Min-P relative probability cutoff (0 = disabled) [default: 0.0]
  --repeat-penalty <F>   Repetition penalty (1.0 = disabled) [default: 1.0]
  --presence-penalty <F> OpenAI presence penalty [default: 0.0]
  --frequency-penalty <F> OpenAI frequency penalty [default: 0.0]
  --seed <N>             RNG seed [default: 42]

MULTIMODAL OPTIONS (generate / embed / chat):
  --image <PATH>         Attach image (JPEG, PNG, BMP, PPM); repeatable (generate/embed)
  --audio <PATH>         Attach WAV audio; repeatable (generate/embed)
  --image-tokens <N>     Max soft tokens per image (70..1120) [default: 280]

STRUCTURED OUTPUT OPTIONS (generate):
  --json                 Constrain output to a valid JSON object
  --json-schema <SPEC>   Constrain output to a JSON Schema (inline JSON or path to .json file)

EMBEDDING OPTIONS (embed):
  --dim <N>              Matryoshka output dimension (e.g. 768, 512, 256, 128)
  --no-normalize         Skip L2 normalization of the pooled embedding vector

BENCHMARK OPTIONS (bench):
  -p, --prompt-tokens CSV Prompt prefill lengths to sweep (0 to skip) [default: 512]
  -n, --gen-tokens CSV   Decode token lengths to sweep (0 to skip) [default: 128]
  -d, --depth CSV        Prefilled KV depths before decode [default: 0]
  -r, --reps <N>         Timed repetitions per test [default: 3]
  --no-warmup            Skip untimed warmup pass
  --format <FMT>         Output format: md | json | csv [default: md]

CHAT OPTIONS:
  --system <TEXT>        Initial system prompt
  --think                Enable Gemma 4 reasoning/thought channel
  --no-color             Disable ANSI colors in chat output

ENVIRONMENT VARIABLES:
  GEMMA4_MODEL           Default value for --model
  GEMMA4_MMPROJ          Default value for --mmproj
  GEMMA4_MTP             Default value for --mtp
  GEMMA4_DEVICE          Default value for --device
  GEMMA4_CPU_MOE         Keep all MoE experts on CPU (1/true/yes/on)
  GEMMA4_N_CPU_MOE       Default value for --n-cpu-moe <N>
  GEMMA4_THREADS         Default value for --threads (-t)
  GEMMA4_KV_TYPE         Default value for --kv-type (f16 | q8_0 | f32)
  GEMMA4_CACHE_DIR       Override model cache directory [default: ~/.cache/gemma4/models]
  HF_TOKEN               Optional HuggingFace token for gated repos

GLOBAL FLAGS:
  -V, --version          Print version information
  -h, --help             Print help information

CHAT REPL COMMANDS:
  /help                  List all commands and shortcuts
  /image <PATH>          Attach an image to the next turn
  /audio <PATH>          Attach a WAV audio file to the next turn
  /unattach              Discard pending media attachments
  /undo | /retry         Pop last turn or regenerate last reply
  /system [TEXT]         Show or update the system prompt
  /set <KEY> <VAL>       Update sampling params or think mode live
  /think [on|off]        Toggle reasoning/thought display
  /status                Show context usage, media, and params
  /save <PATH>           Export transcript (.md or .json)
  /reset | /clear        Clear conversation history and KV cache
  /quit | /exit          Exit REPL"
    );
}

pub(crate) fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn env_device(default: DevicePreference) -> Result<DevicePreference> {
    match std::env::var("GEMMA4_DEVICE") {
        Ok(val) if !val.trim().is_empty() => parse_device(val.trim()),
        _ => Ok(default),
    }
}

pub(crate) fn parse_threads(s: &str) -> Result<usize> {
    let n: usize = s
        .trim()
        .parse()
        .map_err(|_| Error::InvalidArg(format!("invalid --threads '{s}'")))?;
    if n == 0 {
        return Err(Error::InvalidArg("--threads must be >= 1".into()));
    }
    Ok(n)
}

pub(crate) fn env_threads() -> Result<Option<usize>> {
    match std::env::var("GEMMA4_THREADS") {
        Ok(val) if !val.trim().is_empty() => Ok(Some(parse_threads(&val)?)),
        _ => Ok(None),
    }
}

pub(crate) fn env_kv_type() -> Result<crate::model::text::KvCacheType> {
    match std::env::var("GEMMA4_KV_TYPE") {
        Ok(v) if !v.trim().is_empty() => crate::model::text::KvCacheType::parse(&v),
        _ => Ok(crate::model::text::KvCacheType::default()),
    }
}

pub(crate) fn parse_n_cpu_moe(s: &str) -> Result<usize> {
    s.trim()
        .parse::<usize>()
        .map_err(|_| Error::InvalidArg(format!("invalid --n-cpu-moe '{s}'")))
}

pub(crate) fn parse_cpu_moe_env_flag(s: &str) -> Result<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::InvalidArg(format!(
            "invalid GEMMA4_CPU_MOE '{s}' (expected 1/true or 0/false)"
        ))),
    }
}

pub(crate) fn env_n_cpu_moe() -> Result<usize> {
    if let Ok(val) = std::env::var("GEMMA4_N_CPU_MOE") {
        if !val.trim().is_empty() {
            return parse_n_cpu_moe(&val);
        }
    }
    if let Ok(val) = std::env::var("GEMMA4_CPU_MOE") {
        if !val.trim().is_empty() && parse_cpu_moe_env_flag(&val)? {
            return Ok(usize::MAX);
        }
    }
    Ok(0)
}

pub(crate) fn parse_device(s: &str) -> Result<DevicePreference> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DevicePreference::Cpu),
        "gpu" => Ok(DevicePreference::Gpu),
        "cuda" => Ok(DevicePreference::Cuda),
        "metal" => Ok(DevicePreference::Metal),
        "vulkan" => Ok(DevicePreference::Vulkan),
        "auto" => Ok(DevicePreference::Auto),
        _ => Err(Error::InvalidArg(format!("invalid --device '{s}'"))),
    }
}

pub(crate) fn load_model_and_tokenizer(
    model_path: &Path,
    mmproj_path: Option<&Path>,
    no_mmproj: bool,
    mtp_path: Option<&Path>,
    device: DevicePreference,
    threads: Option<usize>,
    n_cpu_moe: usize,
) -> Result<(Gemma4Model, Tokenizer)> {
    let t0 = Instant::now();
    let auto_mmproj = mmproj_path.is_none() && !no_mmproj;
    let (resolved_path, resolved_auto_mmproj) =
        hub::resolve_model_path_and_mmproj(model_path, auto_mmproj)?;
    let model_path = resolved_path.as_path();
    let resolved_explicit_mmproj = match mmproj_path {
        Some(p) if !no_mmproj => Some(hub::resolve_mmproj_path(p)?),
        _ => None,
    };
    let effective_mmproj = resolved_explicit_mmproj
        .as_deref()
        .or(resolved_auto_mmproj.as_deref());
    if let Some(mp) = effective_mmproj {
        eprintln!("MMProj: {}", mp.display());
    }
    let backend = Backend::new_with_threads(device, threads)?;
    eprintln!("Backend: {}", backend.name());
    let is_gguf = model_path.is_file()
        && model_path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);
    let load_opts = ModelLoadOptions {
        n_cpu_moe,
        cpu_threads: threads,
    };
    let mut model =
        Gemma4Model::load_with_options(model_path, effective_mmproj, backend, load_opts)?;
    let cpu_moe_layers = model.language_model.cpu_moe_layer_count();
    if cpu_moe_layers > 0 {
        let total_layers = model.config.text_config.num_hidden_layers;
        eprintln!(
            "MoE offload: {cpu_moe_layers}/{total_layers} layers on CPU, {} on GPU",
            total_layers.saturating_sub(cpu_moe_layers)
        );
    }
    if let Some(mp) = mtp_path {
        model.attach_mtp(mp)?;
        eprintln!("Attached MTP drafter from {}", mp.display());
    }
    let tok = if is_gguf {
        let gguf = GgufFile::open(model_path)?;
        Tokenizer::from_gguf(&gguf)?
    } else {
        Tokenizer::from_dir(
            model_path,
            model.config.text_config.bos_token_id,
            model.config.eos_token_ids.clone(),
            model.config.text_config.pad_token_id,
        )?
    };
    eprintln!(
        "Loaded model from {} in {:.2}s",
        model_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok((model, tok))
}

pub(crate) fn req_arg<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str> {
    args.get(i)
        .map(|s| s.as_str())
        .ok_or_else(|| Error::InvalidArg(format!("missing value for {flag}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_threads_and_backend_override_validate_positive_counts() {
        assert_eq!(parse_threads("4").unwrap(), 4);
        assert_eq!(parse_threads(" 1 ").unwrap(), 1);
        assert!(parse_threads("0").is_err());
        assert!(parse_threads("-2").is_err());
        assert!(parse_threads("abc").is_err());

        let cpu = Backend::new_with_threads(DevicePreference::Cpu, Some(3)).unwrap();
        assert!(matches!(cpu, Backend::Cpu { num_threads: 3 }));
        assert!(Backend::new_with_threads(DevicePreference::Cpu, Some(0)).is_err());
    }

    #[test]
    fn parse_cpu_moe_flags_and_env_values() {
        assert_eq!(parse_n_cpu_moe("0").unwrap(), 0);
        assert_eq!(parse_n_cpu_moe("12").unwrap(), 12);
        assert_eq!(parse_n_cpu_moe(" 30 ").unwrap(), 30);
        assert!(parse_n_cpu_moe("-1").is_err());
        assert!(parse_n_cpu_moe("abc").is_err());

        for truthy in ["1", "true", "TRUE", "yes", "on", " Yes "] {
            assert!(parse_cpu_moe_env_flag(truthy).unwrap());
        }
        for falsy in ["0", "false", "FALSE", "no", "off", " 0 "] {
            assert!(!parse_cpu_moe_env_flag(falsy).unwrap());
        }
        assert!(parse_cpu_moe_env_flag("maybe").is_err());
    }
}
