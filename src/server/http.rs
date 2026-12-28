//! HTTP/1.1 request framing (chunked & length-delimited) and OpenAI JSON/SSE response builders.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::formats::json::JsonValue;
use crate::server::gemma4_tools::ChatToolCall;

use super::{MAX_HTTP_BODY_BYTES, MAX_HTTP_HEADERS, MAX_HTTP_HEADER_LINE};

pub(super) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn read_line_limited<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)?;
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

pub(super) fn build_usage_obj(prompt_tokens: usize, completion_tokens: usize) -> JsonValue {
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
pub(super) fn build_chat_chunk(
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

pub(super) fn build_usage_chunk(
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

pub(super) fn write_sse(stream: &mut TcpStream, json_data: &str) -> Result<()> {
    write!(stream, "data: {json_data}\n\n")?;
    stream.flush()?;
    Ok(())
}

pub(super) fn write_json_response(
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

pub(super) fn error_json(msg: &str) -> String {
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
