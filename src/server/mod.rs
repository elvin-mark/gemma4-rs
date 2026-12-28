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
mod http;
mod routes;

pub use http::read_chunked_body;
use http::{error_json, read_line_limited, unix_timestamp, write_json_response};
use routes::{handle_chat_completions, handle_completions, handle_embeddings};

use std::collections::BTreeMap;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const MAX_HTTP_HEADER_LINE: usize = 16 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 64;
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(30);
const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

use crate::error::Result;
use crate::formats::json::JsonValue;
use crate::model::config::Gemma4Config;
use crate::model::constrained::VocabIndex;
use crate::model::text::{KvCache, PrefixCacheLru};
use crate::model::{align_prefix_to_media_boundary, Gemma4Model};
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
        if has_media {
            return PrefixCacheStats {
                reused_tokens: 0,
                prefill_tokens: prompt_ids.len(),
                from_lru: false,
            };
        }
        self.prepare_prefix_with_keys(prompt_ids, prompt_ids)
    }

    /// Select the best KV cache (live cache vs host-RAM prefix LRU) using content-addressed
    /// `cache_keys` (supporting both pure-text and multimodal prompts).
    pub fn prepare_prefix_with_keys(
        &mut self,
        prompt_ids: &[u32],
        cache_keys: &[u32],
    ) -> PrefixCacheStats {
        if prompt_ids.len() <= 1 || cache_keys.len() != prompt_ids.len() {
            return PrefixCacheStats {
                reused_tokens: 0,
                prefill_tokens: prompt_ids.len(),
                from_lru: false,
            };
        }
        let max_common = prompt_ids.len().saturating_sub(1);
        let live_common = if self.kv_cache.seq_len == self.cached_tokens.len() {
            let raw = cache_keys
                .iter()
                .zip(self.cached_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_common);
            let c = align_prefix_to_media_boundary(prompt_ids, raw, &self.model.config);
            if self.kv_cache.can_truncate(c) {
                c
            } else {
                0
            }
        } else {
            0
        };

        if self.prefix_lru.max_slots() > 0 {
            if let Some((best_idx, raw_lru_common)) = self.prefix_lru.find_best_match(cache_keys) {
                let lru_common =
                    align_prefix_to_media_boundary(prompt_ids, raw_lru_common, &self.model.config);
                if lru_common > live_common {
                    // Move the winning LRU snapshot out without cloning its KV buffers BEFORE
                    // inserting the outgoing live cache so `prefix_cache_slots == 1` (or a full
                    // LRU) never evicts the match.
                    let winning_snap = self.prefix_lru.take(best_idx);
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
                    let restored = self
                        .model
                        .restore_kv_snapshot(&winning_snap, &mut self.kv_cache);
                    // Re-insert `winning_snap` by move when a slot is available (leaving the
                    // outgoing cache intact when `max_slots == 1` since `winning_snap` is now live).
                    if self.prefix_lru.len() < self.prefix_lru.max_slots() || restored.is_err() {
                        self.prefix_lru.insert(winning_snap);
                    }
                    if let Ok(toks) = restored {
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
    pub vocab_index: VocabIndex,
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
    let vocab_index = VocabIndex::from_tokenizer(&tokenizer, &config.eos_token_ids);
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
        vocab_index,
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
fn handle_connection(mut stream: TcpStream, state: &ServerState) -> Result<()> {
    let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_WRITE_TIMEOUT));

    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_line_limited(&mut reader, MAX_HTTP_HEADER_LINE) {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(()),
        Err(e) => {
            return write_json_response(
                &mut stream,
                400,
                "Bad Request",
                &error_json(&e.to_string()),
            );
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

#[cfg(test)]
mod tests {
    use super::routes::load_image_from_url;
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
