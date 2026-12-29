//! OpenAI-compatible HTTP endpoint handlers (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`).

use std::collections::BTreeMap;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::Ordering;

use crate::error::{Error, Result};
use crate::formats::base64;
use crate::formats::json::JsonValue;
use crate::media::{
    decode_wav_16khz, extract_audio_features, preprocess_image, ProcessedAudio, ProcessedImage,
    RgbImage,
};
use crate::model::config::Gemma4Config;
use crate::model::constrained::{CompiledSchema, ConstrainedDecoder, ResponseFormat};
use crate::model::{expand_multimodal_tokens, multimodal_cache_keys, SamplingParams};
use crate::server::gemma4_tools::{
    format_gemma4_chat_prompt, ChatMessage, ChatToolCall, Gemma4StreamParser, StreamEvent,
};

use super::http::{
    build_chat_chunk, build_usage_chunk, build_usage_obj, error_json, unix_timestamp,
    write_json_response, write_sse,
};
use super::{lock_engine, ServerEngine, ServerState};

fn parse_response_format(req: &JsonValue) -> std::result::Result<Option<CompiledSchema>, String> {
    let Some(rf) = req.get("response_format") else {
        return Ok(None);
    };
    if matches!(rf, JsonValue::Null) {
        return Ok(None);
    }
    let rf_type = rf
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "response_format missing string 'type'".to_string())?;
    let parsed = match rf_type {
        "text" => return Ok(None),
        "json_object" => ResponseFormat::JsonObject,
        "json_schema" => {
            let js = rf
                .get("json_schema")
                .ok_or_else(|| "response_format type 'json_schema' missing 'json_schema' object".to_string())?;
            let schema = js
                .get("schema")
                .ok_or_else(|| "response_format.json_schema missing 'schema'".to_string())?;
            ResponseFormat::JsonSchema(schema.clone())
        }
        other => {
            return Err(format!(
                "unsupported response_format type '{other}' (expected 'text', 'json_object', or 'json_schema')"
            ))
        }
    };
    CompiledSchema::from_response_format(&parsed)
        .map(Some)
        .map_err(|e| format!("invalid response_format schema: {e}"))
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

fn parse_sampling_params(req: &JsonValue, max_new_tokens: usize) -> SamplingParams {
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
    let min_p = req
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let repetition_penalty = req
        .get("repetition_penalty")
        .or_else(|| req.get("repeat_penalty"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let presence_penalty = req
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let frequency_penalty = req
        .get("frequency_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let seed = req
        .get("seed")
        .and_then(|v| v.as_usize())
        .map(|v| v as u64)
        .unwrap_or(42);
    SamplingParams {
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        seed,
        ..SamplingParams::default()
    }
}

pub(super) fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerState,
) -> Result<()> {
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
    let params = parse_sampling_params(&req, max_tokens);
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
    let compiled_schema = match parse_response_format(&req) {
        Ok(s) => s,
        Err(msg) => return write_json_response(stream, 400, "Bad Request", &error_json(&msg)),
    };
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
                if let Err(msg) =
                    parse_multimodal_parts(parts, cfg, &mut text_parts, &mut images, &mut audios)
                {
                    return write_json_response(stream, 400, "Bad Request", &error_json(&msg));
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

    let req_id = format!(
        "chatcmpl-{}",
        state.req_counter.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();

    let cache_keys = multimodal_cache_keys(&input_ids, cfg, &images, &audios);
    let mut engine = lock_engine(state);
    let pstats = engine.prepare_prefix_with_keys(&input_ids, &cache_keys);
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

        let mut constrained = compiled_schema
            .map(|schema| ConstrainedDecoder::new(&state.vocab_index, schema, enable_thinking));
        let mut stream_dec = state.tokenizer.stream_decoder(false);
        let gen = model.generate_with_cache_constrained(
            &input_ids,
            &images,
            &audios,
            &params,
            kv_cache,
            cached_tokens,
            constrained.as_mut(),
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

        let mut constrained = compiled_schema
            .map(|schema| ConstrainedDecoder::new(&state.vocab_index, schema, enable_thinking));
        let mut stream_dec = state.tokenizer.stream_decoder(false);
        let gen_ids = match model.generate_with_cache_constrained(
            &input_ids,
            &images,
            &audios,
            &params,
            kv_cache,
            cached_tokens,
            constrained.as_mut(),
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

pub(super) fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerState,
) -> Result<()> {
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
    let params = parse_sampling_params(&req, max_tokens);
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let input_ids = state.tokenizer.encode(prompt, true);
    let prompt_tokens = input_ids.len();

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

pub(super) fn handle_embeddings(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerState,
) -> Result<()> {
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
                if let Err(msg) =
                    parse_multimodal_parts(parts, cfg, &mut text, &mut images, &mut audios)
                {
                    return write_json_response(stream, 400, "Bad Request", &error_json(&msg));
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

/// Parse an OpenAI multimodal content array (`text`, `image_url`, `input_audio`) shared by
/// `/v1/chat/completions` and `/v1/embeddings`.
fn parse_multimodal_parts(
    parts: &[JsonValue],
    cfg: &Gemma4Config,
    text_out: &mut String,
    images: &mut Vec<ProcessedImage>,
    audios: &mut Vec<ProcessedAudio>,
) -> std::result::Result<(), String> {
    for part in parts {
        let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ptype {
            "text" => {
                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    text_out.push_str(t);
                }
            }
            "image_url" => {
                let url = part
                    .get("image_url")
                    .and_then(|u| u.get("url").or(Some(u)))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let rgb = load_image_from_url(url)
                    .map_err(|e| format!("failed to load image_url: {e}"))?;
                let vc = cfg
                    .vision_config
                    .as_ref()
                    .ok_or_else(|| "loaded model does not support image input".to_string())?;
                let processed = preprocess_image(
                    &rgb,
                    vc.patch_size,
                    vc.pooling_kernel_size,
                    vc.default_output_length,
                )
                .map_err(|e| format!("image preprocessing failed: {e}"))?;
                images.push(processed);
                text_out.push_str("<|image|>");
            }
            "input_audio" => {
                let b64 = part
                    .get("input_audio")
                    .and_then(|a| a.get("data"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let ac = cfg
                    .audio_config
                    .as_ref()
                    .ok_or_else(|| "loaded model does not support audio input".to_string())?;
                let wav_bytes =
                    base64::decode(b64).map_err(|e| format!("invalid base64 audio: {e}"))?;
                let samples =
                    decode_wav_16khz(&wav_bytes).map_err(|e| format!("invalid WAV audio: {e}"))?;
                audios.push(extract_audio_features(
                    &samples,
                    ac.subsampling_conv_channels[0],
                ));
                text_out.push_str("<|audio|>");
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn load_image_from_url(url: &str) -> Result<RgbImage> {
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
