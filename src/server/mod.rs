//! Zero-dependency OpenAI & `llama-server` compatible HTTP/1.1 API server:
//! - `GET /health`, `GET /props`, `GET /v1/models` (`/models`)
//! - `POST /v1/chat/completions` (`/chat/completions`) with SSE streaming, `stream_options.include_usage`,
//!   native Gemma 4 tool/function calling (`tools`, `tool_choice`, `role: "tool"`, `tool_calls`),
//!   `reasoning_content` (`<|channel>thought...<channel|>`), `stop` sequences, `role: "developer"`,
//!   multimodal `image_url` / `input_audio`, and multi-turn prefix KV-cache reuse
//! - `POST /v1/completions` (`/completions`)
//! - `POST /v1/embeddings` (`/embeddings`)
//! - Supports both `Content-Length` and `Transfer-Encoding: chunked` HTTP request bodies.

pub mod gemma4_tools;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_LINE: usize = 16 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 64;
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(30);
const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

use crate::error::{Error, Result};
use crate::formats::base64;
use crate::formats::json::JsonValue;
use crate::media::{
    decode_wav_16khz, extract_audio_features, preprocess_image, ProcessedAudio, ProcessedImage,
    RgbImage,
};
use crate::model::config::Gemma4Config;
use crate::model::text::{KvCache, PrefixCacheLru};
use crate::model::{expand_multimodal_tokens, Gemma4Model, SamplingParams};
use crate::server::gemma4_tools::{
    format_gemma4_chat_prompt, ChatMessage, ChatToolCall, Gemma4StreamParser, StreamEvent,
};
use crate::tokenizer::Tokenizer;

/// Summary of prefix KV-cache selection for a single request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub reused_tokens: usize,
    pub prefill_tokens: usize,
    pub from_lru: bool,
}

pub struct ServerEngine {
    pub model: Gemma4Model,
    pub kv_cache: KvCache,
    pub cached_tokens: Vec<u32>,
    pub prefix_lru: PrefixCacheLru,
    pub kv_cache_path: Option<PathBuf>,
}

impl ServerEngine {
    /// Select the best KV cache (live GPU cache vs host-RAM prefix LRU) for `prompt_ids`.
    /// Saves the outgoing live cache into the LRU before switching conversations so returning
    /// turns restore in milliseconds instead of re-prefilling.
    pub fn prepare_prefix_for(&mut self, prompt_ids: &[u32], has_media: bool) -> PrefixCacheStats {
        if has_media || prompt_ids.len() <= 1 {
            return PrefixCacheStats {
                reused_tokens: 0,
                prefill_tokens: prompt_ids.len(),
                from_lru: false,
            };
        }
        let max_common = prompt_ids.len().saturating_sub(1);
        let live_common = if self.kv_cache.seq_len == self.cached_tokens.len() {
            let c = prompt_ids
                .iter()
                .zip(self.cached_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_common);
            if self.kv_cache.can_truncate(c) {
                c
            } else {
                0
            }
        } else {
            0
        };

        if self.prefix_lru.max_slots() > 0 {
            if let Some((best_idx, lru_common)) = self.prefix_lru.find_best_match(prompt_ids) {
                if lru_common > live_common {
                    // Touch and clone the winning LRU snapshot BEFORE inserting the outgoing live
                    // cache so `prefix_cache_slots == 1` (or a full LRU) never evicts the match.
                    let winning_snap = self.prefix_lru.touch(best_idx).clone();
                    if self.kv_cache.seq_len >= 16
                        && self.kv_cache.seq_len == self.cached_tokens.len()
                    {
                        if let Ok(outgoing) = self
                            .model
                            .capture_kv_snapshot(&self.kv_cache, &self.cached_tokens)
                        {
                            self.prefix_lru.insert(outgoing);
                        }
                    }
                    if let Ok(toks) = self
                        .model
                        .restore_kv_snapshot(&winning_snap, &mut self.kv_cache)
                    {
                        self.cached_tokens = toks;
                        return PrefixCacheStats {
                            reused_tokens: lru_common,
                            prefill_tokens: prompt_ids.len() - lru_common,
                            from_lru: true,
                        };
                    }
                }
            }

            // If the incoming prompt diverges sharply from a substantial live cache, preserve the
            // outgoing live cache in the host-RAM LRU before `generate_with_cache` truncates it.
            if self.kv_cache.seq_len >= 16
                && self.kv_cache.seq_len == self.cached_tokens.len()
                && live_common < self.cached_tokens.len() / 2
            {
                if let Ok(snap) = self
                    .model
                    .capture_kv_snapshot(&self.kv_cache, &self.cached_tokens)
                {
                    self.prefix_lru.insert(snap);
                }
            }
        }

        PrefixCacheStats {
            reused_tokens: live_common,
            prefill_tokens: prompt_ids.len() - live_common,
            from_lru: false,
        }
    }

    /// Persist the latest live KV cache to `--kv-cache <PATH>` if configured.
    pub fn persist_kv_if_configured(&self) {
        if let Some(path) = &self.kv_cache_path {
            if self.kv_cache.seq_len > 0 && self.kv_cache.seq_len == self.cached_tokens.len() {
                if let Err(e) = self
                    .model
                    .save_kv_cache(path, &self.kv_cache, &self.cached_tokens)
                {
                    eprintln!(
                        "warning: failed to save KV cache to {}: {e}",
                        path.display()
                    );
                }
            }
        }
    }
}

pub struct ServerState {
    pub engine: Mutex<ServerEngine>,
    pub config: Gemma4Config,
    pub max_ctx_len: usize,
    pub tokenizer: Tokenizer,
    pub model_name: String,
    pub req_counter: AtomicU64,
}

pub fn serve(
    host: &str,
    port: u16,
    model: Gemma4Model,
    tokenizer: Tokenizer,
    model_name: String,
    prefix_cache_slots: usize,
    kv_cache_path: Option<PathBuf>,
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let max_ctx_len = model.max_ctx_len;
    let mut kv_cache = model.new_cache();
    let mut cached_tokens = Vec::new();
    if let Some(path) = &kv_cache_path {
        if path.exists() {
            match model.load_kv_cache(path, &mut kv_cache) {
                Ok(toks) => {
                    eprintln!(
                        "Restored prefix KV cache from {} ({} tokens)",
                        path.display(),
                        toks.len()
                    );
                    cached_tokens = toks;
                }
                Err(e) => {
                    eprintln!("Ignoring incompatible KV cache at {}: {e}", path.display());
                    kv_cache.clear();
                }
            }
        }
    }
    let config = model.config.clone();
    let state = Arc::new(ServerState {
        engine: Mutex::new(ServerEngine {
            model,
            kv_cache,
            cached_tokens,
            prefix_lru: PrefixCacheLru::new(prefix_cache_slots),
            kv_cache_path,
        }),
        config,
        max_ctx_len,
        tokenizer,
        model_name,
        req_counter: AtomicU64::new(1),
    });

    eprintln!(
        "Gemma 4 OpenAI-compatible server listening on http://{addr} (ctx_size={max_ctx_len}, prefix_cache_slots={prefix_cache_slots})"
    );
    eprintln!(
        "  Endpoints: GET /health, GET /props, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings"
    );

    let active_connections = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let prev = active_connections.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNECTIONS {
                    active_connections.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &error_json("too many concurrent connections"),
                    );
                    continue;
                }
                let st = Arc::clone(&state);
                let active = Arc::clone(&active_connections);
                let spawn_res = std::thread::Builder::new()
                    .name("gemma4-http".into())
                    .spawn(move || {
                        struct ConnGuard(Arc<AtomicUsize>);
                        impl Drop for ConnGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _guard = ConnGuard(active);
                        if let Err(e) = handle_connection(stream, &st) {
                            eprintln!("connection error: {e}");
                        }
                    });
                if let Err(e) = spawn_res {
                    active_connections.fetch_sub(1, Ordering::AcqRel);
                    eprintln!("thread spawn error: {e}");
                }
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Lock the shared engine mutex, recovering cleanly from poisoning by resetting KV state.
fn lock_engine(state: &ServerState) -> MutexGuard<'_, ServerEngine> {
    state.engine.lock().unwrap_or_else(|poisoned| {
        eprintln!("warning: recovering poisoned engine mutex; clearing KV cache");
        let mut guard = poisoned.into_inner();
        guard.kv_cache.clear();
        guard.cached_tokens.clear();
        guard
    })
}

/// Read a single `\n`-terminated line up to `max_bytes` to prevent unbounded header allocations.
fn read_line_limited<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader.take((max_bytes + 1) as u64).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        return Err(Error::Server(format!(
            "HTTP line exceeds maximum length of {max_bytes} bytes"
        )));
    }
    let s = String::from_utf8(buf)
        .map_err(|_| Error::Server("HTTP header line is not valid UTF-8".into()))?;
    Ok(Some(s))
}

/// Decode an HTTP/1.1 `Transfer-Encoding: chunked` request body with strict size & framing checks.
pub fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(size_line) = read_line_limited(reader, MAX_HTTP_HEADER_LINE)? else {
            return Err(Error::Server(
                "unexpected EOF while reading chunked request body".into(),
            ));
        };
        let hex = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex, 16)
            .map_err(|_| Error::Server(format!("invalid chunk size '{hex}'")))?;
        if chunk_size == 0 {
            // Drain trailing CRLF / optional trailer headers until empty line (bounded)
            for _ in 0..=MAX_HTTP_HEADERS {
                let Some(trailer) = read_line_limited(reader, MAX_HTTP_HEADER_LINE)? else {
                    break;
                };
                if trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        let new_len = out
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| Error::Server("chunked body size overflow".into()))?;
        if new_len > MAX_HTTP_BODY_BYTES {
            return Err(Error::Server(format!(
                "request body exceeds maximum size of {MAX_HTTP_BODY_BYTES} bytes"
            )));
        }
        let start = out.len();
        out.resize(new_len, 0);
        reader.read_exact(&mut out[start..new_len])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if crlf != *b"\r\n" {
            return Err(Error::Server("missing CRLF after chunk data".into()));
        }
    }
    Ok(out)
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> Result<()> {
    let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_WRITE_TIMEOUT));

    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_line_limited(&mut reader, MAX_HTTP_HEADER_LINE) {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(()),
        Err(e) => {
            return write_json_response(&mut stream, 400, "Bad Request", &error_json(&e.to_string()));
        }
    };
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json_response(
            &mut stream,
            400,
            "Bad Request",
            &error_json("invalid request line"),
        );
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut header_count = 0usize;
    loop {
        let line = match read_line_limited(&mut reader, MAX_HTTP_HEADER_LINE) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(e) => {
                return write_json_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    &error_json(&e.to_string()),
                );
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            return write_json_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                &error_json("too many HTTP headers"),
            );
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                let parsed = match v.trim().parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        return write_json_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &error_json("invalid Content-Length header"),
                        );
                    }
                };
                if let Some(prev) = content_length {
                    if prev != parsed {
                        return write_json_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &error_json("conflicting Content-Length headers"),
                        );
                    }
                }
                content_length = Some(parsed);
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    if is_chunked && content_length.is_some() {
        return write_json_response(
            &mut stream,
            400,
            "Bad Request",
            &error_json("Transfer-Encoding and Content-Length cannot both be set"),
        );
    }

    let body = if is_chunked {
        match read_chunked_body(&mut reader) {
            Ok(b) => b,
            Err(e) => {
                let msg = e.to_string();
                let (code, status) = if msg.contains("maximum size") {
                    (413, "Payload Too Large")
                } else {
                    (400, "Bad Request")
                };
                return write_json_response(&mut stream, code, status, &error_json(&msg));
            }
        }
    } else if let Some(cl) = content_length {
        if cl > MAX_HTTP_BODY_BYTES {
            return write_json_response(
                &mut stream,
                413,
                "Payload Too Large",
                &error_json(&format!(
                    "Content-Length exceeds maximum size of {MAX_HTTP_BODY_BYTES} bytes"
                )),
            );
        }
        let mut b = Vec::with_capacity(cl.min(64 * 1024));
        reader.by_ref().take(cl as u64).read_to_end(&mut b)?;
        if b.len() != cl {
            return write_json_response(
                &mut stream,
                400,
                "Bad Request",
                &error_json("unexpected EOF while reading request body"),
            );
        }
        b
    } else {
        Vec::new()
    };

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
            Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept\r\n\
            Content-Length: 0\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return Ok(());
    }

    match (method, path) {
        ("GET", "/health") => write_json_response(&mut stream, 200, "OK", r#"{"status":"ok"}"#),
        ("GET", "/props") => {
            let ctx_len = state.max_ctx_len;
            let mut gen = BTreeMap::new();
            gen.insert("n_ctx".into(), JsonValue::Number(ctx_len as f64));
            let mut root = BTreeMap::new();
            root.insert("total_slots".into(), JsonValue::Number(1.0));
            root.insert(
                "model_path".into(),
                JsonValue::String(state.model_name.clone()),
            );
            root.insert("default_generation_settings".into(), JsonValue::Object(gen));
            write_json_response(
                &mut stream,
                200,
                "OK",
                &JsonValue::Object(root).to_json_string(),
            )
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let now = unix_timestamp();
            let mut item = BTreeMap::new();
            item.insert("id".into(), JsonValue::String(state.model_name.clone()));
            item.insert("object".into(), JsonValue::String("model".into()));
            item.insert("created".into(), JsonValue::Number(now as f64));
            item.insert("owned_by".into(), JsonValue::String("gemma4-rs".into()));

            let mut root = BTreeMap::new();
            root.insert("object".into(), JsonValue::String("list".into()));
            root.insert(
                "data".into(),
                JsonValue::Array(vec![JsonValue::Object(item)]),
            );
            write_json_response(
                &mut stream,
                200,
                "OK",
                &JsonValue::Object(root).to_json_string(),
            )
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&mut stream, &body, state)
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_completions(&mut stream, &body, state)
        }
        ("POST", "/v1/embeddings") | ("POST", "/embeddings") => {
            handle_embeddings(&mut stream, &body, state)
        }
        _ => write_json_response(
            &mut stream,
            404,
            "Not Found",
            &error_json(&format!("unknown route {method} {path}")),
        ),
    }
}

fn parse_stop_sequences(req: &JsonValue) -> Vec<String> {
    match req.get("stop") {
        Some(JsonValue::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn handle_chat_completions(stream: &mut TcpStream, body: &[u8], state: &ServerState) -> Result<()> {
    let body_str = std::str::from_utf8(body)
        .map_err(|_| Error::Server("request body is not valid UTF-8".into()))?;
    let req = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json(&format!("invalid JSON: {e}")),
            )
        }
    };

    let messages_arr = match req.get("messages").and_then(|v| v.as_array()) {
        Some(a) => a,
        None => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json("missing 'messages' array"),
            )
        }
    };

    // Default to 4096 tokens when omitted (coding agents often omit max_tokens for long edits)
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4096);
    let temperature = req
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let top_p = req
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.95);
    let top_k = req.get("top_k").and_then(|v| v.as_usize()).unwrap_or(40);
    let seed = req
        .get("seed")
        .and_then(|v| v.as_usize())
        .map(|v| v as u64)
        .unwrap_or(42);
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let enable_thinking = req
        .get("enable_thinking")
        .or_else(|| {
            req.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
        })
        .and_then(|v| v.as_bool())
        .or_else(|| {
            req.get("reasoning_effort")
                .and_then(|v| v.as_str())
                .map(|s| !matches!(s, "none" | "off" | "disabled"))
        })
        .unwrap_or(true);
    let stop_sequences = parse_stop_sequences(&req);
    let tools: Vec<JsonValue> = req
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let tool_choice = req.get("tool_choice");
    let cfg = &state.config;

    // Parse messages (system/developer/user/assistant/tool + multimodal image_url/input_audio + tool_calls)
    let mut chat_messages: Vec<ChatMessage> = Vec::with_capacity(messages_arr.len());
    let mut images: Vec<ProcessedImage> = Vec::new();
    let mut audios: Vec<ProcessedAudio> = Vec::new();

    for msg in messages_arr {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let name = msg.get("name").and_then(|v| v.as_str()).map(str::to_string);
        let tool_call_id = msg
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let reasoning_content = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        let mut tool_calls = Vec::new();
        if let Some(tc_arr) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            for (idx, tc) in tc_arr.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{}", idx + 1));
                let func = tc.get("function").unwrap_or(tc);
                let fname = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_string();
                let args = match func.get("arguments") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(v @ JsonValue::Object(_)) => v.to_json_string(),
                    _ => "{}".to_string(),
                };
                tool_calls.push(ChatToolCall {
                    id,
                    name: fname,
                    arguments: args,
                });
            }
        }

        let content_val = msg.get("content");
        let mut text_parts = String::new();

        match content_val {
            Some(JsonValue::String(s)) => text_parts.push_str(s),
            Some(JsonValue::Array(parts)) => {
                for part in parts {
                    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ptype {
                        "text" => {
                            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                text_parts.push_str(t);
                            }
                        }
                        "image_url" => {
                            let url = part
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let rgb = match load_image_from_url(url) {
                                Ok(img) => img,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("failed to load image_url: {e}")),
                                    )
                                }
                            };
                            let vc = match &cfg.vision_config {
                                Some(vc) => vc,
                                None => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json("loaded model does not support image input"),
                                    )
                                }
                            };
                            let processed = match preprocess_image(
                                &rgb,
                                vc.patch_size,
                                vc.pooling_kernel_size,
                                vc.default_output_length,
                            ) {
                                Ok(p) => p,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("image preprocessing failed: {e}")),
                                    )
                                }
                            };
                            images.push(processed);
                            text_parts.push_str("<|image|>");
                        }
                        "input_audio" => {
                            let b64 = part
                                .get("input_audio")
                                .and_then(|a| a.get("data"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let ac = match &cfg.audio_config {
                                Some(ac) => ac,
                                None => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json("loaded model does not support audio input"),
                                    )
                                }
                            };
                            let wav_bytes = match base64::decode(b64) {
                                Ok(b) => b,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("invalid base64 audio: {e}")),
                                    )
                                }
                            };
                            let samples = match decode_wav_16khz(&wav_bytes) {
                                Ok(s) => s,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("invalid WAV audio: {e}")),
                                    )
                                }
                            };
                            let feat =
                                extract_audio_features(&samples, ac.subsampling_conv_channels[0]);
                            audios.push(feat);
                            text_parts.push_str("<|audio|>");
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        chat_messages.push(ChatMessage {
            role,
            content: text_parts,
            reasoning_content,
            name,
            tool_call_id,
            tool_calls,
        });
    }

    let prompt = format_gemma4_chat_prompt(&chat_messages, &tools, tool_choice, enable_thinking);
    let raw_ids = state.tokenizer.encode(&prompt, true);
    let input_ids = expand_multimodal_tokens(&raw_ids, cfg, &images, &audios);
    let prompt_tokens = input_ids.len();

    let params = SamplingParams {
        max_new_tokens: max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        ..SamplingParams::default()
    };

    let req_id = format!(
        "chatcmpl-{}",
        state.req_counter.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();

    let mut engine = lock_engine(state);
    let pstats = engine.prepare_prefix_for(&input_ids, !images.is_empty() || !audios.is_empty());
    if pstats.reused_tokens > 0 {
        eprintln!(
            "[prefix-cache] reused {}/{} prompt tokens{} (prefill {} tok)",
            pstats.reused_tokens,
            input_ids.len(),
            if pstats.from_lru { " [LRU]" } else { " [live]" },
            pstats.prefill_tokens
        );
    }
    let ServerEngine {
        model,
        kv_cache,
        cached_tokens,
        ..
    } = &mut *engine;

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(header.as_bytes())?;

        let init_chunk = build_chat_chunk(
            &req_id,
            created,
            &state.model_name,
            Some("assistant"),
            None,
            None,
            None,
            None,
        );
        write_sse(stream, &init_chunk)?;

        let mut parser = Gemma4StreamParser::new(stop_sequences);
        let mut saw_tool_call = false;
        let mut saw_reasoning = false;
        let mut client_ok = true;
        let mut silent_tokens = 0usize;

        let mut emit_events = |events: Vec<StreamEvent>, s: &mut TcpStream| -> bool {
            for ev in events {
                match ev {
                    StreamEvent::Reasoning(r) if !r.is_empty() => {
                        if !saw_reasoning && r.trim().is_empty() {
                            continue;
                        }
                        saw_reasoning = true;
                        let chunk = build_chat_chunk(
                            &req_id,
                            created,
                            &state.model_name,
                            None,
                            None,
                            Some(&r),
                            None,
                            None,
                        );
                        if write_sse(s, &chunk).is_err() {
                            return false;
                        }
                    }
                    StreamEvent::Content(c) if !c.is_empty() => {
                        let chunk = build_chat_chunk(
                            &req_id,
                            created,
                            &state.model_name,
                            None,
                            Some(&c),
                            None,
                            None,
                            None,
                        );
                        if write_sse(s, &chunk).is_err() {
                            return false;
                        }
                    }
                    StreamEvent::ToolCall { index, call } => {
                        saw_tool_call = true;
                        let chunk = build_chat_chunk(
                            &req_id,
                            created,
                            &state.model_name,
                            None,
                            None,
                            None,
                            Some((index, &call)),
                            None,
                        );
                        if write_sse(s, &chunk).is_err() {
                            return false;
                        }
                    }
                    StreamEvent::StopHit => return false,
                    _ => {}
                }
            }
            true
        };

        let mut stream_dec = state.tokenizer.stream_decoder(false);
        let gen = model.generate_with_cache(
            &input_ids,
            &images,
            &audios,
            &params,
            kv_cache,
            cached_tokens,
            |tok_id| {
                // Decode with `skip_special = false` so `<|channel>thought`, `<|tool_call>`, `<|"|>` are preserved
                let piece = stream_dec.push(tok_id);
                if piece.is_empty() {
                    return true;
                }
                let events = parser.push(&piece);
                if events.is_empty() {
                    silent_tokens += 1;
                    // Send SSE keep-alive comment while buffering large tool calls so clients/proxies don't time out
                    if silent_tokens.is_multiple_of(32)
                        && (stream.write_all(b": keep-alive\n\n").is_err()
                            || stream.flush().is_err())
                    {
                        client_ok = false;
                        return false;
                    }
                } else {
                    silent_tokens = 0;
                    if !emit_events(events, stream) {
                        client_ok = false;
                        return false;
                    }
                }
                !parser.is_stopped()
            },
        );

        let tail_piece = stream_dec.finish();
        if client_ok && !tail_piece.is_empty() {
            let events = parser.push(&tail_piece);
            if !events.is_empty() && !emit_events(events, stream) {
                client_ok = false;
            }
        }
        if client_ok {
            let tail = parser.finish();
            let _ = emit_events(tail, stream);
        }

        let completion_tokens = gen.as_ref().map(|v| v.len()).unwrap_or(0);
        let finish = if saw_tool_call {
            "tool_calls"
        } else if completion_tokens >= max_tokens && !parser.is_stopped() {
            "length"
        } else {
            "stop"
        };

        let end_chunk = build_chat_chunk(
            &req_id,
            created,
            &state.model_name,
            None,
            None,
            None,
            None,
            Some(finish),
        );
        let _ = write_sse(stream, &end_chunk);

        if include_usage {
            let usage_chunk = build_usage_chunk(
                &req_id,
                created,
                &state.model_name,
                prompt_tokens,
                completion_tokens,
            );
            let _ = write_sse(stream, &usage_chunk);
        }

        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        engine.persist_kv_if_configured();
        Ok(())
    } else {
        let mut parser = Gemma4StreamParser::new(stop_sequences);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut parsed_calls: Vec<ChatToolCall> = Vec::new();

        let mut collect = |events: Vec<StreamEvent>| {
            for ev in events {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCall { call, .. } => parsed_calls.push(call),
                    StreamEvent::StopHit => {}
                }
            }
        };

        let mut stream_dec = state.tokenizer.stream_decoder(false);
        let gen_ids = match model.generate_with_cache(
            &input_ids,
            &images,
            &audios,
            &params,
            kv_cache,
            cached_tokens,
            |tok_id| {
                let piece = stream_dec.push(tok_id);
                if !piece.is_empty() {
                    let evs = parser.push(&piece);
                    collect(evs);
                }
                !parser.is_stopped()
            },
        ) {
            Ok(ids) => ids,
            Err(e) => {
                return write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &error_json(&format!("generation failed: {e}")),
                )
            }
        };
        let tail_piece = stream_dec.finish();
        if !tail_piece.is_empty() {
            collect(parser.push(&tail_piece));
        }
        collect(parser.finish());

        let completion_tokens = gen_ids.len();
        let finish_reason = if !parsed_calls.is_empty() {
            "tool_calls"
        } else if completion_tokens >= max_tokens && !parser.is_stopped() {
            "length"
        } else {
            "stop"
        };

        let mut message = BTreeMap::new();
        message.insert("role".into(), JsonValue::String("assistant".into()));
        if content.is_empty() && !parsed_calls.is_empty() {
            message.insert("content".into(), JsonValue::Null);
        } else {
            message.insert("content".into(), JsonValue::String(content));
        }
        if !reasoning.trim().is_empty() {
            message.insert("reasoning_content".into(), JsonValue::String(reasoning));
        }
        if !parsed_calls.is_empty() {
            let tc_json: Vec<JsonValue> = parsed_calls
                .iter()
                .map(|c| {
                    let mut func = BTreeMap::new();
                    func.insert("name".into(), JsonValue::String(c.name.clone()));
                    func.insert("arguments".into(), JsonValue::String(c.arguments.clone()));
                    let mut obj = BTreeMap::new();
                    obj.insert("id".into(), JsonValue::String(c.id.clone()));
                    obj.insert("type".into(), JsonValue::String("function".into()));
                    obj.insert("function".into(), JsonValue::Object(func));
                    JsonValue::Object(obj)
                })
                .collect();
            message.insert("tool_calls".into(), JsonValue::Array(tc_json));
        }

        let mut choice = BTreeMap::new();
        choice.insert("index".into(), JsonValue::Number(0.0));
        choice.insert("message".into(), JsonValue::Object(message));
        choice.insert(
            "finish_reason".into(),
            JsonValue::String(finish_reason.into()),
        );

        let usage = build_usage_obj(prompt_tokens, completion_tokens);

        let mut resp = BTreeMap::new();
        resp.insert("id".into(), JsonValue::String(req_id));
        resp.insert("object".into(), JsonValue::String("chat.completion".into()));
        resp.insert("created".into(), JsonValue::Number(created as f64));
        resp.insert("model".into(), JsonValue::String(state.model_name.clone()));
        resp.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );
        resp.insert("usage".into(), usage);

        engine.persist_kv_if_configured();
        write_json_response(stream, 200, "OK", &JsonValue::Object(resp).to_json_string())
    }
}

fn handle_completions(stream: &mut TcpStream, body: &[u8], state: &ServerState) -> Result<()> {
    let body_str = std::str::from_utf8(body)
        .map_err(|_| Error::Server("request body is not valid UTF-8".into()))?;
    let req = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json(&format!("invalid JSON: {e}")),
            )
        }
    };

    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .unwrap_or(256);
    let temperature = req
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let top_p = req
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.95);
    let seed = req
        .get("seed")
        .and_then(|v| v.as_usize())
        .map(|v| v as u64)
        .unwrap_or(42);
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let input_ids = state.tokenizer.encode(prompt, true);
    let prompt_tokens = input_ids.len();
    let params = SamplingParams {
        max_new_tokens: max_tokens,
        temperature,
        top_p,
        top_k: 40,
        seed,
        ..SamplingParams::default()
    };

    let req_id = format!("cmpl-{}", state.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();
    let mut engine = lock_engine(state);
    let pstats = engine.prepare_prefix_for(&input_ids, false);
    if pstats.reused_tokens > 0 {
        eprintln!(
            "[prefix-cache] reused {}/{} prompt tokens{} (prefill {} tok)",
            pstats.reused_tokens,
            input_ids.len(),
            if pstats.from_lru { " [LRU]" } else { " [live]" },
            pstats.prefill_tokens
        );
    }
    let ServerEngine {
        model,
        kv_cache,
        cached_tokens,
        ..
    } = &mut *engine;

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(header.as_bytes())?;

        let mut stream_dec = state.tokenizer.stream_decoder(true);
        let gen = model.generate_with_cache(
            &input_ids,
            &[],
            &[],
            &params,
            kv_cache,
            cached_tokens,
            |tok_id| {
                let text = stream_dec.push(tok_id);
                if !text.is_empty() {
                    let mut choice = BTreeMap::new();
                    choice.insert("text".into(), JsonValue::String(text));
                    choice.insert("index".into(), JsonValue::Number(0.0));
                    choice.insert("finish_reason".into(), JsonValue::Null);
                    let mut chunk = BTreeMap::new();
                    chunk.insert("id".into(), JsonValue::String(req_id.clone()));
                    chunk.insert("object".into(), JsonValue::String("text_completion".into()));
                    chunk.insert("created".into(), JsonValue::Number(created as f64));
                    chunk.insert("model".into(), JsonValue::String(state.model_name.clone()));
                    chunk.insert(
                        "choices".into(),
                        JsonValue::Array(vec![JsonValue::Object(choice)]),
                    );
                    if write_sse(stream, &JsonValue::Object(chunk).to_json_string()).is_err() {
                        return false;
                    }
                }
                true
            },
        );
        let tail_text = stream_dec.finish();
        if !tail_text.is_empty() {
            let mut choice = BTreeMap::new();
            choice.insert("text".into(), JsonValue::String(tail_text));
            choice.insert("index".into(), JsonValue::Number(0.0));
            choice.insert("finish_reason".into(), JsonValue::Null);
            let mut chunk = BTreeMap::new();
            chunk.insert("id".into(), JsonValue::String(req_id.clone()));
            chunk.insert("object".into(), JsonValue::String("text_completion".into()));
            chunk.insert("created".into(), JsonValue::Number(created as f64));
            chunk.insert("model".into(), JsonValue::String(state.model_name.clone()));
            chunk.insert(
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(choice)]),
            );
            let _ = write_sse(stream, &JsonValue::Object(chunk).to_json_string());
        }
        let finish = match gen {
            Ok(ids) if ids.len() >= max_tokens => "length",
            _ => "stop",
        };
        let mut choice = BTreeMap::new();
        choice.insert("text".into(), JsonValue::String(String::new()));
        choice.insert("index".into(), JsonValue::Number(0.0));
        choice.insert("finish_reason".into(), JsonValue::String(finish.into()));
        let mut chunk = BTreeMap::new();
        chunk.insert("id".into(), JsonValue::String(req_id));
        chunk.insert("object".into(), JsonValue::String("text_completion".into()));
        chunk.insert("created".into(), JsonValue::Number(created as f64));
        chunk.insert("model".into(), JsonValue::String(state.model_name.clone()));
        chunk.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );
        write_sse(stream, &JsonValue::Object(chunk).to_json_string())?;
        stream.write_all(b"data: [DONE]\n\n")?;
        stream.flush()?;
        engine.persist_kv_if_configured();
        Ok(())
    } else {
        let gen_ids = model.generate_with_cache(
            &input_ids,
            &[],
            &[],
            &params,
            kv_cache,
            cached_tokens,
            |_| true,
        )?;
        let completion_tokens = gen_ids.len();
        let finish_reason = if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let text = state.tokenizer.decode(&gen_ids, true);

        let mut choice = BTreeMap::new();
        choice.insert("text".into(), JsonValue::String(text));
        choice.insert("index".into(), JsonValue::Number(0.0));
        choice.insert(
            "finish_reason".into(),
            JsonValue::String(finish_reason.into()),
        );

        let usage = build_usage_obj(prompt_tokens, completion_tokens);

        let mut resp = BTreeMap::new();
        resp.insert("id".into(), JsonValue::String(req_id));
        resp.insert("object".into(), JsonValue::String("text_completion".into()));
        resp.insert("created".into(), JsonValue::Number(created as f64));
        resp.insert("model".into(), JsonValue::String(state.model_name.clone()));
        resp.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );
        resp.insert("usage".into(), usage);

        engine.persist_kv_if_configured();
        write_json_response(stream, 200, "OK", &JsonValue::Object(resp).to_json_string())
    }
}

fn handle_embeddings(stream: &mut TcpStream, body: &[u8], state: &ServerState) -> Result<()> {
    let body_str = std::str::from_utf8(body)
        .map_err(|_| Error::Server("request body is not valid UTF-8".into()))?;
    let req = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json(&format!("invalid JSON: {e}")),
            )
        }
    };

    let input_val = match req.get("input") {
        Some(v) => v,
        None => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json("missing 'input' field"),
            )
        }
    };
    let dimensions = req.get("dimensions").and_then(|v| v.as_usize());
    let normalize = req
        .get("normalize")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let items: Vec<&JsonValue> = match input_val {
        JsonValue::String(_) => vec![input_val],
        JsonValue::Array(arr) if !arr.is_empty() => {
            if arr[0].get("type").is_some() {
                vec![input_val]
            } else {
                arr.iter().collect()
            }
        }
        _ => {
            return write_json_response(
                stream,
                400,
                "Bad Request",
                &error_json(
                    "'input' must be a string, array of strings, or multimodal content array",
                ),
            )
        }
    };

    let cfg = &state.config;

    // Preprocess media and tokenize all items BEFORE acquiring the engine mutex.
    let mut prepared: Vec<(Vec<u32>, Vec<ProcessedImage>, Vec<ProcessedAudio>)> =
        Vec::with_capacity(items.len());
    let mut total_prompt_tokens = 0usize;

    for item in &items {
        let mut text = String::new();
        let mut images: Vec<ProcessedImage> = Vec::new();
        let mut audios: Vec<ProcessedAudio> = Vec::new();

        match item {
            JsonValue::String(s) => text.push_str(s),
            JsonValue::Array(parts) => {
                for part in parts {
                    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ptype {
                        "text" => {
                            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                text.push_str(t);
                            }
                        }
                        "image_url" => {
                            let url = part
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let rgb = match load_image_from_url(url) {
                                Ok(img) => img,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("failed to load image_url: {e}")),
                                    )
                                }
                            };
                            let vc = match &cfg.vision_config {
                                Some(vc) => vc,
                                None => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json("loaded model does not support image input"),
                                    )
                                }
                            };
                            let processed = match preprocess_image(
                                &rgb,
                                vc.patch_size,
                                vc.pooling_kernel_size,
                                vc.default_output_length,
                            ) {
                                Ok(p) => p,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("image preprocessing failed: {e}")),
                                    )
                                }
                            };
                            images.push(processed);
                            text.push_str("<|image|>");
                        }
                        "input_audio" => {
                            let b64 = part
                                .get("input_audio")
                                .and_then(|a| a.get("data"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let ac = match &cfg.audio_config {
                                Some(ac) => ac,
                                None => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json("loaded model does not support audio input"),
                                    )
                                }
                            };
                            let wav_bytes = match base64::decode(b64) {
                                Ok(b) => b,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("invalid base64 audio: {e}")),
                                    )
                                }
                            };
                            let samples = match decode_wav_16khz(&wav_bytes) {
                                Ok(s) => s,
                                Err(e) => {
                                    return write_json_response(
                                        stream,
                                        400,
                                        "Bad Request",
                                        &error_json(&format!("invalid WAV audio: {e}")),
                                    )
                                }
                            };
                            audios.push(extract_audio_features(
                                &samples,
                                ac.subsampling_conv_channels[0],
                            ));
                            text.push_str("<|audio|>");
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                return write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &error_json("each embedding input item must be a string or content array"),
                )
            }
        }

        let raw_ids = state.tokenizer.encode(&text, true);
        let input_ids = expand_multimodal_tokens(&raw_ids, cfg, &images, &audios);
        total_prompt_tokens += input_ids.len();
        prepared.push((input_ids, images, audios));
    }

    let engine = lock_engine(state);
    let model = &engine.model;
    let mut data_arr = Vec::with_capacity(prepared.len());

    for (idx, (input_ids, images, audios)) in prepared.iter().enumerate() {
        let vec = match model.embed(input_ids, images, audios, dimensions, normalize) {
            Ok(v) => v,
            Err(e) => {
                return write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &error_json(&format!("embedding failed: {e}")),
                )
            }
        };

        let mut emb_obj = BTreeMap::new();
        emb_obj.insert("object".into(), JsonValue::String("embedding".into()));
        emb_obj.insert("index".into(), JsonValue::Number(idx as f64));
        emb_obj.insert(
            "embedding".into(),
            JsonValue::Array(
                vec.into_iter()
                    .map(|v| JsonValue::Number(v as f64))
                    .collect(),
            ),
        );
        data_arr.push(JsonValue::Object(emb_obj));
    }

    let mut usage = BTreeMap::new();
    usage.insert(
        "prompt_tokens".into(),
        JsonValue::Number(total_prompt_tokens as f64),
    );
    usage.insert(
        "total_tokens".into(),
        JsonValue::Number(total_prompt_tokens as f64),
    );

    let mut resp = BTreeMap::new();
    resp.insert("object".into(), JsonValue::String("list".into()));
    resp.insert("data".into(), JsonValue::Array(data_arr));
    resp.insert("model".into(), JsonValue::String(state.model_name.clone()));
    resp.insert("usage".into(), JsonValue::Object(usage));

    write_json_response(stream, 200, "OK", &JsonValue::Object(resp).to_json_string())
}

fn load_image_from_url(url: &str) -> Result<RgbImage> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| Error::Media("data URI must use ;base64,".into()))?;
        let bytes = base64::decode(b64)?;
        RgbImage::decode_bytes(&bytes)
    } else {
        Err(Error::Media(
            "only base64 data: URIs are accepted for image_url over HTTP".into(),
        ))
    }
}

fn build_usage_obj(prompt_tokens: usize, completion_tokens: usize) -> JsonValue {
    let mut usage = BTreeMap::new();
    usage.insert(
        "prompt_tokens".into(),
        JsonValue::Number(prompt_tokens as f64),
    );
    usage.insert(
        "completion_tokens".into(),
        JsonValue::Number(completion_tokens as f64),
    );
    usage.insert(
        "total_tokens".into(),
        JsonValue::Number((prompt_tokens + completion_tokens) as f64),
    );
    JsonValue::Object(usage)
}

#[allow(clippy::too_many_arguments)]
fn build_chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    role: Option<&str>,
    content: Option<&str>,
    reasoning_content: Option<&str>,
    tool_call: Option<(usize, &ChatToolCall)>,
    finish_reason: Option<&str>,
) -> String {
    let mut delta = BTreeMap::new();
    if let Some(r) = role {
        delta.insert("role".into(), JsonValue::String(r.into()));
    }
    if let Some(c) = content {
        delta.insert("content".into(), JsonValue::String(c.into()));
    }
    if let Some(rc) = reasoning_content {
        delta.insert("reasoning_content".into(), JsonValue::String(rc.into()));
    }
    if let Some((idx, tc)) = tool_call {
        let mut func = BTreeMap::new();
        func.insert("name".into(), JsonValue::String(tc.name.clone()));
        func.insert("arguments".into(), JsonValue::String(tc.arguments.clone()));
        let mut tc_obj = BTreeMap::new();
        tc_obj.insert("index".into(), JsonValue::Number(idx as f64));
        tc_obj.insert("id".into(), JsonValue::String(tc.id.clone()));
        tc_obj.insert("type".into(), JsonValue::String("function".into()));
        tc_obj.insert("function".into(), JsonValue::Object(func));
        delta.insert(
            "tool_calls".into(),
            JsonValue::Array(vec![JsonValue::Object(tc_obj)]),
        );
    }

    let mut choice = BTreeMap::new();
    choice.insert("index".into(), JsonValue::Number(0.0));
    choice.insert("delta".into(), JsonValue::Object(delta));
    choice.insert(
        "finish_reason".into(),
        match finish_reason {
            Some(fr) => JsonValue::String(fr.into()),
            None => JsonValue::Null,
        },
    );

    let mut root = BTreeMap::new();
    root.insert("id".into(), JsonValue::String(id.into()));
    root.insert(
        "object".into(),
        JsonValue::String("chat.completion.chunk".into()),
    );
    root.insert("created".into(), JsonValue::Number(created as f64));
    root.insert("model".into(), JsonValue::String(model.into()));
    root.insert(
        "choices".into(),
        JsonValue::Array(vec![JsonValue::Object(choice)]),
    );
    JsonValue::Object(root).to_json_string()
}

fn build_usage_chunk(
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let mut root = BTreeMap::new();
    root.insert("id".into(), JsonValue::String(id.into()));
    root.insert(
        "object".into(),
        JsonValue::String("chat.completion.chunk".into()),
    );
    root.insert("created".into(), JsonValue::Number(created as f64));
    root.insert("model".into(), JsonValue::String(model.into()));
    root.insert("choices".into(), JsonValue::Array(Vec::new()));
    root.insert(
        "usage".into(),
        build_usage_obj(prompt_tokens, completion_tokens),
    );
    JsonValue::Object(root).to_json_string()
}

fn write_sse(stream: &mut TcpStream, json_data: &str) -> Result<()> {
    write!(stream, "data: {json_data}\n\n")?;
    stream.flush()?;
    Ok(())
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn error_json(msg: &str) -> String {
    let mut err = BTreeMap::new();
    err.insert("message".into(), JsonValue::String(msg.into()));
    err.insert(
        "type".into(),
        JsonValue::String("invalid_request_error".into()),
    );
    let mut root = BTreeMap::new();
    root.insert("error".into(), JsonValue::Object(err));
    JsonValue::Object(root).to_json_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn decodes_http_chunked_request_body() {
        let raw = b"7\r\n{\"a\":1,\r\n9;ext=1\r\n\"b\":\"hi\"}\r\n0\r\n\r\n";
        let mut cursor = Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor).unwrap();
        assert_eq!(String::from_utf8(decoded).unwrap(), r#"{"a":1,"b":"hi"}"#);
    }

    #[test]
    fn rejects_malformed_or_oversized_chunked_body() {
        // Forged huge chunk size should error cleanly instead of overflowing/OOMing
        let huge = b"FFFFFFFFFFFFFFFF\r\n";
        assert!(read_chunked_body(&mut Cursor::new(&huge[..])).is_err());

        // Premature EOF before terminating 0-chunk
        let truncated = b"4\r\ntest\r\n";
        assert!(read_chunked_body(&mut Cursor::new(&truncated[..])).is_err());

        // Missing CRLF after chunk payload
        let bad_crlf = b"4\r\ntestXX0\r\n\r\n";
        assert!(read_chunked_body(&mut Cursor::new(&bad_crlf[..])).is_err());
    }

    #[test]
    fn rejects_local_file_paths_in_image_url() {
        assert!(load_image_from_url("file:///etc/passwd").is_err());
        assert!(load_image_from_url("/etc/passwd").is_err());
        assert!(load_image_from_url("../../secret.png").is_err());
    }

    #[test]
    fn read_line_limited_rejects_oversized_line() {
        let long_line = vec![b'a'; 128];
        let mut cursor = Cursor::new(long_line);
        assert!(read_line_limited(&mut cursor, 64).is_err());
    }
}
