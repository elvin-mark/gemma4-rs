//! Zero-dependency OpenAI-compatible HTTP/1.1 API server (`POST /v1/chat/completions`,
//! `POST /v1/completions`, `GET /v1/models`, `GET /health`) with SSE streaming and full
//! multimodal support (`image_url` base64/file and `input_audio` base64 WAV).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::formats::base64;
use crate::formats::json::JsonValue;
use crate::media::{
    decode_wav_16khz, extract_audio_features, preprocess_image, ProcessedAudio, ProcessedImage,
    RgbImage,
};
use crate::model::{expand_multimodal_tokens, Gemma4Model, SamplingParams};
use crate::tokenizer::{format_chat_prompt, Tokenizer};

pub struct ServerState {
    pub model: Mutex<Gemma4Model>,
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
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let state = Arc::new(ServerState {
        model: Mutex::new(model),
        tokenizer,
        model_name,
        req_counter: AtomicU64::new(1),
    });

    eprintln!("Gemma 4 OpenAI-compatible server listening on http://{addr}");
    eprintln!(
        "  Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings"
    );

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    if let Err(e) = handle_connection(stream, &st) {
                        eprintln!("connection error: {e}");
                    }
                });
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

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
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

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
            Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
            Content-Length: 0\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return Ok(());
    }

    match (method, path) {
        ("GET", "/health") => write_json_response(&mut stream, 200, "OK", r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => {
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
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &body, state),
        ("POST", "/v1/completions") => handle_completions(&mut stream, &body, state),
        ("POST", "/v1/embeddings") => handle_embeddings(&mut stream, &body, state),
        _ => write_json_response(
            &mut stream,
            404,
            "Not Found",
            &error_json(&format!("unknown route {method} {path}")),
        ),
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

    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(128);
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

    let model = state.model.lock().unwrap();
    let cfg = &model.config;

    // Parse messages (text + multimodal image_url + input_audio)
    let mut chat_turns: Vec<(String, String)> = Vec::new();
    let mut images: Vec<ProcessedImage> = Vec::new();
    let mut audios: Vec<ProcessedAudio> = Vec::new();

    for msg in messages_arr {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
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
        chat_turns.push((role, text_parts));
    }

    let prompt = format_chat_prompt(&chat_turns);
    let raw_ids = state.tokenizer.encode(&prompt, true);
    let input_ids = expand_multimodal_tokens(&raw_ids, cfg, &images, &audios);
    let prompt_tokens = input_ids.len();

    let params = SamplingParams {
        max_new_tokens: max_tokens,
        temperature,
        top_p,
        top_k: 40,
        seed,
        ..SamplingParams::default()
    };

    let req_id = format!(
        "chatcmpl-{}",
        state.req_counter.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(header.as_bytes())?;

        // Initial role chunk
        let init_chunk = build_chat_chunk(
            &req_id,
            created,
            &state.model_name,
            Some("assistant"),
            None,
            None,
        );
        write_sse(stream, &init_chunk)?;

        let gen = model.generate(&input_ids, &images, &audios, &params, |tok_id| {
            let text = state.tokenizer.decode_token(tok_id, true);
            if !text.is_empty() {
                let chunk =
                    build_chat_chunk(&req_id, created, &state.model_name, None, Some(&text), None);
                let _ = write_sse(stream, &chunk);
            }
        });

        let finish = match gen {
            Ok(ids) if ids.len() >= max_tokens => "length",
            Ok(_) => "stop",
            Err(_) => "stop",
        };
        let end_chunk = build_chat_chunk(
            &req_id,
            created,
            &state.model_name,
            None,
            None,
            Some(finish),
        );
        write_sse(stream, &end_chunk)?;
        stream.write_all(b"data: [DONE]\n\n")?;
        stream.flush()?;
        Ok(())
    } else {
        let gen_ids = match model.generate(&input_ids, &images, &audios, &params, |_| {}) {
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
        let completion_tokens = gen_ids.len();
        let finish_reason = if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let text = state.tokenizer.decode(&gen_ids, true);

        let mut message = BTreeMap::new();
        message.insert("role".into(), JsonValue::String("assistant".into()));
        message.insert("content".into(), JsonValue::String(text));

        let mut choice = BTreeMap::new();
        choice.insert("index".into(), JsonValue::Number(0.0));
        choice.insert("message".into(), JsonValue::Object(message));
        choice.insert(
            "finish_reason".into(),
            JsonValue::String(finish_reason.into()),
        );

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

        let mut resp = BTreeMap::new();
        resp.insert("id".into(), JsonValue::String(req_id));
        resp.insert("object".into(), JsonValue::String("chat.completion".into()));
        resp.insert("created".into(), JsonValue::Number(created as f64));
        resp.insert("model".into(), JsonValue::String(state.model_name.clone()));
        resp.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );
        resp.insert("usage".into(), JsonValue::Object(usage));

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
        .unwrap_or(64);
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
    let model = state.model.lock().unwrap();

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(header.as_bytes())?;

        let gen = model.generate(&input_ids, &[], &[], &params, |tok_id| {
            let text = state.tokenizer.decode_token(tok_id, true);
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
                let _ = write_sse(stream, &JsonValue::Object(chunk).to_json_string());
            }
        });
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
        Ok(())
    } else {
        let gen_ids = model.generate(&input_ids, &[], &[], &params, |_| {})?;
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

        let mut resp = BTreeMap::new();
        resp.insert("id".into(), JsonValue::String(req_id));
        resp.insert("object".into(), JsonValue::String("text_completion".into()));
        resp.insert("created".into(), JsonValue::Number(created as f64));
        resp.insert("model".into(), JsonValue::String(state.model_name.clone()));
        resp.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(choice)]),
        );
        resp.insert("usage".into(), JsonValue::Object(usage));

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

    // Normalize `input` into a list of items (each item is either a String or a multimodal parts Array).
    let items: Vec<&JsonValue> = match input_val {
        JsonValue::String(_) => vec![input_val],
        JsonValue::Array(arr) if !arr.is_empty() => {
            // Distinguish a single multimodal content array `[{"type":"text",...}]`
            // from a batch `["str1", "str2"]` or `[[parts1], [parts2]]`.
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

    let model = state.model.lock().unwrap();
    let cfg = &model.config;

    let mut data_arr = Vec::with_capacity(items.len());
    let mut total_prompt_tokens = 0usize;

    for (idx, item) in items.iter().enumerate() {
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

        let vec = match model.embed(&input_ids, &images, &audios, dimensions, normalize) {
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
    } else if let Some(path) = url.strip_prefix("file://") {
        RgbImage::load_file(Path::new(path))
    } else {
        RgbImage::load_file(Path::new(url))
    }
}

fn build_chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    role: Option<&str>,
    content: Option<&str>,
    finish_reason: Option<&str>,
) -> String {
    let mut delta = BTreeMap::new();
    if let Some(r) = role {
        delta.insert("role".into(), JsonValue::String(r.into()));
    }
    if let Some(c) = content {
        delta.insert("content".into(), JsonValue::String(c.into()));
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
