//! Native Gemma 4 chat template, tool-calling wire format, and incremental streaming parser
//! for OpenAI-compatible coding agents (`pi`, `OpenCode`, Cline, `llama.cpp` clients, etc.).
//!
//! Gemma 4 native protocol tokens:
//! - Turns: `<|turn>system\n...<turn|>`, `<|turn>user\n...<turn|>`, `<|turn>model\n...<turn|>`
//! - Thinking channel: `<|channel>thought\n...<channel|>`
//! - Tool declarations: `<|tool>declaration:name{description:<|"|>...<|"|>,parameters:{...}}<tool|>`
//! - Tool calls: `<|tool_call>call:name{arg:<|"|>val<|"|>}<tool_call|>`
//! - Tool responses: `<|tool_response>response:name{result:<|"|>...<|"|>}<tool_response|>`

use std::collections::{BTreeMap, HashMap};

use crate::formats::json::JsonValue;

/// Parsed OpenAI-style chat message ready for Gemma 4 prompt formatting.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
}

/// Tool call attached to an assistant message (history) or parsed from model output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    /// Strict RFC 8259 JSON string (e.g. `{"path":"src/main.rs"}`).
    pub arguments: String,
}

/// Format a `JsonValue` into Gemma 4's compact schema/argument wire syntax
/// (unquoted keys, `<|"|>...<|"|>` string delimiters, optional uppercased JSON Schema `type` fields).
pub fn format_gemma4_value(val: &JsonValue, is_schema: bool) -> String {
    let mut out = String::new();
    write_gemma4_value(val, is_schema, false, &mut out);
    out
}

fn write_gemma4_value(val: &JsonValue, is_schema: bool, uppercase_type: bool, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
                out.push_str(&format!("{}", *n as i64));
            } else {
                out.push_str(&format!("{n}"));
            }
        }
        JsonValue::String(s) => {
            out.push_str("<|\"|>");
            if uppercase_type {
                out.push_str(&s.to_ascii_uppercase());
            } else {
                out.push_str(s);
            }
            out.push_str("<|\"|>");
        }
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_gemma4_value(item, is_schema, false, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            let mut first = true;
            for (k, v) in map {
                if is_schema && k == "additionalProperties" {
                    continue;
                }
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(k);
                out.push(':');
                let upper = is_schema && k == "type" && v.as_str().is_some();
                write_gemma4_value(v, is_schema, upper, out);
            }
            out.push('}');
        }
    }
}

/// Format an OpenAI `tools` entry (`{"type":"function","function":{...}}` or bare function object)
/// into Gemma 4's `<|tool>declaration:name{...}<tool|>` block.
pub fn format_tool_declaration(tool: &JsonValue) -> Option<String> {
    let func = tool.get("function").unwrap_or(tool);
    let name = func.get("name").and_then(|v| v.as_str())?;
    let mut decl = BTreeMap::new();
    if let Some(desc) = func.get("description") {
        decl.insert("description".into(), desc.clone());
    }
    if let Some(params) = func.get("parameters") {
        decl.insert("parameters".into(), params.clone());
    }
    let body = format_gemma4_value(&JsonValue::Object(decl), true);
    Some(format!("<|tool>declaration:{name}{body}<tool|>"))
}

/// Format OpenAI `messages` + optional `tools` + `tool_choice` into the official Gemma 4 prompt.
pub fn format_gemma4_chat_prompt(
    messages: &[ChatMessage],
    tools: &[JsonValue],
    tool_choice: Option<&JsonValue>,
    enable_thinking: bool,
) -> String {
    let disable_tools = matches!(tool_choice, Some(JsonValue::String(s)) if s == "none");
    let forced_tool: Option<&str> = tool_choice
        .and_then(|tc| tc.get("function"))
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str());
    let require_any_tool = matches!(tool_choice, Some(JsonValue::String(s)) if s == "required");

    // Collect leading/all system & developer prompts
    let mut system_text = String::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            if !system_text.is_empty() && !m.content.is_empty() {
                system_text.push_str("\n\n");
            }
            system_text.push_str(&m.content);
        }
    }

    let mut tool_decls = String::new();
    if !disable_tools {
        for t in tools {
            if let Some(d) = format_tool_declaration(t) {
                tool_decls.push_str(&d);
            }
        }
    }
    if let Some(fname) = forced_tool {
        if !system_text.is_empty() {
            system_text.push('\n');
        }
        system_text.push_str(&format!(
            "You MUST call the `{fname}` tool to answer the user's request."
        ));
    } else if require_any_tool && !tool_decls.is_empty() {
        if !system_text.is_empty() {
            system_text.push('\n');
        }
        system_text.push_str("You MUST call at least one of the available tools.");
    }

    let mut prompt = String::new();
    if enable_thinking || !system_text.is_empty() || !tool_decls.is_empty() {
        prompt.push_str("<|turn>system\n");
        if enable_thinking {
            prompt.push_str("<|think|>\n");
        }
        prompt.push_str(&system_text);
        prompt.push_str(&tool_decls);
        prompt.push_str("<turn|>\n");
    }

    // Track `tool_call_id -> tool_name` so `role: "tool"` messages without `name` still resolve
    let mut call_id_to_name: HashMap<String, String> = HashMap::new();

    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        match m.role.as_str() {
            "system" | "developer" => {
                i += 1;
            }
            "assistant" | "model" => {
                prompt.push_str("<|turn>model\n");
                if let Some(reason) = &m.reasoning_content {
                    if !reason.is_empty() {
                        prompt.push_str("<|channel>thought\n");
                        prompt.push_str(reason);
                        prompt.push_str("<channel|>");
                    }
                }
                prompt.push_str(&m.content);
                for tc in &m.tool_calls {
                    call_id_to_name.insert(tc.id.clone(), tc.name.clone());
                    let args_gemma = match JsonValue::parse(&tc.arguments) {
                        Ok(v @ JsonValue::Object(_)) => format_gemma4_value(&v, false),
                        _ => "{}".to_string(),
                    };
                    prompt.push_str(&format!(
                        "<|tool_call>call:{}{args_gemma}<tool_call|>",
                        tc.name
                    ));
                }
                prompt.push_str("<turn|>\n");
                i += 1;
            }
            "tool" => {
                // Group consecutive tool responses into a single user turn
                prompt.push_str("<|turn>user\n");
                while i < messages.len() && messages[i].role == "tool" {
                    let tm = &messages[i];
                    let tname = tm
                        .name
                        .as_deref()
                        .or_else(|| {
                            tm.tool_call_id
                                .as_deref()
                                .and_then(|id| call_id_to_name.get(id).map(String::as_str))
                        })
                        .unwrap_or("tool");
                    let body = match JsonValue::parse(tm.content.trim()) {
                        Ok(v @ JsonValue::Object(_)) => format_gemma4_value(&v, false),
                        _ => {
                            let mut obj = BTreeMap::new();
                            obj.insert("result".into(), JsonValue::String(tm.content.clone()));
                            format_gemma4_value(&JsonValue::Object(obj), false)
                        }
                    };
                    prompt.push_str(&format!(
                        "<|tool_response>response:{tname}{body}<tool_response|>"
                    ));
                    i += 1;
                }
                prompt.push_str("<turn|>\n");
            }
            _ => {
                prompt.push_str("<|turn>user\n");
                prompt.push_str(&m.content);
                prompt.push_str("<turn|>\n");
                i += 1;
            }
        }
    }

    prompt.push_str("<|turn>model\n");
    prompt
}

/// Parse a Gemma 4 compact tool-call payload (`call:name{k:<|"|>v<|"|>,n:1}`) into `(name, json_args)`.
pub fn parse_gemma4_tool_call(raw: &str) -> Option<(String, String)> {
    let s = raw.trim();
    let rest = s.strip_prefix("call:").unwrap_or(s).trim();
    let brace_pos = rest.find('{')?;
    let name = rest[..brace_pos].trim();
    if name.is_empty() {
        return None;
    }
    let args_src = rest[brace_pos..].trim();

    // First try Gemma 4 compact object parser (handles `<|"|>...<|"|>` & unquoted keys + standard JSON)
    let mut parser = Gemma4ValParser::new(args_src);
    if let Ok(val) = parser.parse_value() {
        return Some((name.to_string(), val.to_json_string()));
    }
    // Fallback to standard JSON parser
    if let Ok(val) = JsonValue::parse(args_src) {
        return Some((name.to_string(), val.to_json_string()));
    }
    Some((name.to_string(), "{}".to_string()))
}

const MAX_TOOL_VAL_DEPTH: usize = 128;

struct Gemma4ValParser<'a> {
    s: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> Gemma4ValParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            s,
            pos: 0,
            depth: 0,
        }
    }

    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.s.as_bytes().get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> std::result::Result<JsonValue, &'static str> {
        self.skip_ws();
        let r = self.rest();
        if r.starts_with("<|\"|>") {
            self.parse_gemma_string().map(JsonValue::String)
        } else if r.starts_with('"') {
            self.parse_quoted_string(b'"').map(JsonValue::String)
        } else if r.starts_with('\'') {
            self.parse_quoted_string(b'\'').map(JsonValue::String)
        } else if r.starts_with('{') {
            self.parse_object()
        } else if r.starts_with('[') {
            self.parse_array()
        } else if r.starts_with("true")
            && r.as_bytes()
                .get(4)
                .is_none_or(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if r.starts_with("false")
            && r.as_bytes()
                .get(5)
                .is_none_or(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else if r.starts_with("null")
            && r.as_bytes()
                .get(4)
                .is_none_or(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            self.parse_number_or_bare()
        }
    }

    fn parse_gemma_string(&mut self) -> std::result::Result<String, &'static str> {
        const DELIM: &str = "<|\"|>";
        if !self.rest().starts_with(DELIM) {
            return Err("expected <|\"|>");
        }
        self.pos += DELIM.len();
        let start = self.pos;
        if let Some(end_rel) = self.rest().find(DELIM) {
            let content = self.s[start..start + end_rel].to_string();
            self.pos = start + end_rel + DELIM.len();
            Ok(content)
        } else {
            let content = self.s[start..].to_string();
            self.pos = self.s.len();
            Ok(content)
        }
    }

    fn parse_quoted_string(&mut self, quote: u8) -> std::result::Result<String, &'static str> {
        if self.s.as_bytes().get(self.pos).copied() != Some(quote) {
            return Err("expected quote");
        }
        self.pos += 1;
        let mut out = String::new();
        let bytes = self.s.as_bytes();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' && self.pos + 1 < bytes.len() {
                self.pos += 1;
                match bytes[self.pos] {
                    b'"' => {
                        out.push('"');
                        self.pos += 1;
                    }
                    b'\'' => {
                        out.push('\'');
                        self.pos += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.pos += 1;
                    }
                    b'/' => {
                        out.push('/');
                        self.pos += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.pos += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.pos += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.pos += 1;
                    }
                    b'b' => {
                        out.push('\x08');
                        self.pos += 1;
                    }
                    b'f' => {
                        out.push('\x0c');
                        self.pos += 1;
                    }
                    b'u' => {
                        if self.pos + 5 <= bytes.len() {
                            if let Ok(hex) = std::str::from_utf8(&bytes[self.pos + 1..self.pos + 5])
                            {
                                if let Ok(code) = u16::from_str_radix(hex, 16) {
                                    self.pos += 5;
                                    if (0xD800..=0xDBFF).contains(&code)
                                        && self.pos + 6 <= bytes.len()
                                        && bytes[self.pos] == b'\\'
                                        && bytes[self.pos + 1] == b'u'
                                    {
                                        if let Some(low) =
                                            std::str::from_utf8(&bytes[self.pos + 2..self.pos + 6])
                                                .ok()
                                                .and_then(|h| u16::from_str_radix(h, 16).ok())
                                                .filter(|&c| (0xDC00..=0xDFFF).contains(&c))
                                        {
                                            self.pos += 6;
                                            let cp = 0x10000
                                                + (((code as u32 - 0xD800) << 10)
                                                    | (low as u32 - 0xDC00));
                                            if let Some(ch) = char::from_u32(cp) {
                                                out.push(ch);
                                                continue;
                                            }
                                        }
                                    }
                                    if let Some(ch) = char::from_u32(code as u32) {
                                        out.push(ch);
                                    } else {
                                        out.push(char::REPLACEMENT_CHARACTER);
                                    }
                                    continue;
                                }
                            }
                        }
                        out.push('\\');
                        out.push('u');
                        self.pos += 1;
                    }
                    _ => {
                        let ch = self
                            .rest()
                            .chars()
                            .next()
                            .ok_or("unexpected end of string")?;
                        out.push('\\');
                        out.push(ch);
                        self.pos += ch.len_utf8();
                    }
                }
            } else {
                let ch = self
                    .rest()
                    .chars()
                    .next()
                    .ok_or("unexpected end of string")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Ok(out)
    }

    fn parse_object(&mut self) -> std::result::Result<JsonValue, &'static str> {
        if self.depth >= MAX_TOOL_VAL_DEPTH {
            return Err("nesting depth exceeded");
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        let res = (|| {
            loop {
                self.skip_ws();
                if self.rest().starts_with('}') {
                    self.pos += 1;
                    break;
                }
                if self.pos >= self.s.len() {
                    break;
                }
                let key = if self.rest().starts_with("<|\"|>") {
                    self.parse_gemma_string()?
                } else if self.rest().starts_with('"') {
                    self.parse_quoted_string(b'"')?
                } else if self.rest().starts_with('\'') {
                    self.parse_quoted_string(b'\'')?
                } else {
                    let start = self.pos;
                    while let Some(b) = self.s.as_bytes().get(self.pos) {
                        if matches!(b, b':' | b' ' | b'\t' | b'\n' | b'\r' | b'}' | b',') {
                            break;
                        }
                        self.pos += 1;
                    }
                    self.s[start..self.pos].to_string()
                };
                self.skip_ws();
                if self.rest().starts_with(':') {
                    self.pos += 1;
                } else {
                    return Err("expected ':'");
                }
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                if self.rest().starts_with(',') {
                    self.pos += 1;
                } else if self.rest().starts_with('}') {
                    self.pos += 1;
                    break;
                } else if self.pos >= self.s.len() {
                    break;
                } else {
                    return Err("expected ',' or '}' in object");
                }
            }
            Ok(JsonValue::Object(map))
        })();
        self.depth -= 1;
        res
    }

    fn parse_array(&mut self) -> std::result::Result<JsonValue, &'static str> {
        if self.depth >= MAX_TOOL_VAL_DEPTH {
            return Err("nesting depth exceeded");
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut arr = Vec::new();
        let res = (|| {
            loop {
                self.skip_ws();
                if self.rest().starts_with(']') {
                    self.pos += 1;
                    break;
                }
                if self.pos >= self.s.len() {
                    break;
                }
                arr.push(self.parse_value()?);
                self.skip_ws();
                if self.rest().starts_with(',') {
                    self.pos += 1;
                } else if self.rest().starts_with(']') {
                    self.pos += 1;
                    break;
                } else if self.pos >= self.s.len() {
                    break;
                } else {
                    return Err("expected ',' or ']' in array");
                }
            }
            Ok(JsonValue::Array(arr))
        })();
        self.depth -= 1;
        res
    }

    fn parse_number_or_bare(&mut self) -> std::result::Result<JsonValue, &'static str> {
        let start = self.pos;
        while let Some(b) = self.s.as_bytes().get(self.pos) {
            if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
        }
        let tok = &self.s[start..self.pos];
        if tok.is_empty() {
            return Err("unexpected empty value");
        }
        if let Ok(n) = tok.parse::<f64>() {
            Ok(JsonValue::Number(n))
        } else {
            Ok(JsonValue::String(tok.to_string()))
        }
    }
}

/// Incremental output events produced by [`Gemma4StreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ChatToolCall },
    StopHit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal,
    InThought,
    InToolCall,
}

/// Incremental parser for Gemma 4 raw decoded output (`skip_special = false`).
///
/// Cleanly separates `<|channel>thought\n...<channel|>` into `Reasoning`,
/// `<|tool_call>call:...<tool_call|>` into `ToolCall`, and regular text into `Content`,
/// while respecting user-supplied `stop` sequences without leaking partial tags.
pub struct Gemma4StreamParser {
    state: ParserState,
    buf: String,
    tool_buf: String,
    next_tool_idx: usize,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    stopped: bool,
}

const THOUGHT_OPEN: &str = "<|channel>thought";
const THOUGHT_CLOSE: &str = "<channel|>";
const TOOL_CALL_OPEN: &str = "<|tool_call>";
const TOOL_CALL_CLOSE: &str = "<tool_call|>";
const TOOL_RESP_OPEN: &str = "<|tool_response>";
const TURN_END: &str = "<turn|>";

impl Gemma4StreamParser {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            state: ParserState::Normal,
            buf: String::new(),
            tool_buf: String::new(),
            next_tool_idx: 0,
            stop_sequences,
            max_stop_len,
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feed a newly decoded token string (decoded with `skip_special = false`).
    pub fn push(&mut self, piece: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.buf.push_str(piece);
        let mut events = Vec::new();
        self.drain(false, &mut events);
        events
    }

    /// Flush all buffered output at end-of-generation.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(true, &mut events);
        events
    }

    fn drain(&mut self, eof: bool, events: &mut Vec<StreamEvent>) {
        loop {
            if self.stopped {
                self.buf.clear();
                return;
            }
            match self.state {
                ParserState::Normal => {
                    // Check earliest marker: `<|channel>thought`, `<|tool_call>`, `<turn|>`, or any stop sequence
                    let mut earliest: Option<(usize, usize, u8)> = None; // (pos, len, kind)
                    let mut consider = |pos: usize, len: usize, kind: u8| {
                        if earliest.is_none_or(|(p, _, _)| pos < p) {
                            earliest = Some((pos, len, kind));
                        }
                    };
                    if let Some(p) = self.buf.find(THOUGHT_OPEN) {
                        consider(p, THOUGHT_OPEN.len(), 1);
                    }
                    if let Some(p) = self.buf.find(TOOL_CALL_OPEN) {
                        consider(p, TOOL_CALL_OPEN.len(), 2);
                    }
                    if let Some(p) = self.buf.find(TURN_END) {
                        consider(p, TURN_END.len(), 3);
                    }
                    if let Some(p) = self.buf.find(TOOL_RESP_OPEN) {
                        consider(p, TOOL_RESP_OPEN.len(), 3);
                    }
                    for s in &self.stop_sequences {
                        if let Some(p) = self.buf.find(s.as_str()) {
                            consider(p, s.len(), 4);
                        }
                    }

                    if let Some((pos, len, kind)) = earliest {
                        if pos > 0 {
                            let text = self.buf[..pos].to_string();
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                        }
                        self.buf.drain(..pos + len);
                        match kind {
                            1 => {
                                // Strip a single leading newline right after `<|channel>thought`
                                if self.buf.starts_with('\n') {
                                    self.buf.drain(..1);
                                }
                                self.state = ParserState::InThought;
                            }
                            2 => {
                                self.tool_buf.clear();
                                self.state = ParserState::InToolCall;
                            }
                            3 | 4 => {
                                self.stopped = true;
                                events.push(StreamEvent::StopHit);
                                return;
                            }
                            _ => {}
                        }
                        continue;
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            let text = std::mem::take(&mut self.buf);
                            events.push(StreamEvent::Content(text));
                        }
                        return;
                    }

                    // Hold back only the minimal suffix that could be a partial tag or stop sequence
                    let hold = self.suffix_holdback(&[
                        THOUGHT_OPEN,
                        TOOL_CALL_OPEN,
                        TOOL_RESP_OPEN,
                        TURN_END,
                    ]);
                    let emit_len = self.buf.len().saturating_sub(hold);
                    let emit_len = floor_char_boundary(&self.buf, emit_len);
                    if emit_len > 0 {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(StreamEvent::Content(text));
                    }
                    return;
                }
                ParserState::InThought => {
                    if let Some(pos) = self.buf.find(THOUGHT_CLOSE) {
                        if pos > 0 {
                            let text = self.buf[..pos].to_string();
                            events.push(StreamEvent::Reasoning(text));
                        }
                        self.buf.drain(..pos + THOUGHT_CLOSE.len());
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() {
                            let text = std::mem::take(&mut self.buf);
                            events.push(StreamEvent::Reasoning(text));
                        }
                        return;
                    }
                    let hold = partial_tag_holdback(&self.buf, &[THOUGHT_CLOSE]);
                    let emit_len =
                        floor_char_boundary(&self.buf, self.buf.len().saturating_sub(hold));
                    if emit_len > 0 {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(StreamEvent::Reasoning(text));
                    }
                    return;
                }
                ParserState::InToolCall => {
                    if let Some(pos) = self.buf.find(TOOL_CALL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + TOOL_CALL_CLOSE.len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some((name, arguments)) = parse_gemma4_tool_call(&raw) {
                            let idx = self.next_tool_idx;
                            self.next_tool_idx += 1;
                            events.push(StreamEvent::ToolCall {
                                index: idx,
                                call: ChatToolCall {
                                    id: format!("call_{}", idx + 1),
                                    name,
                                    arguments,
                                },
                            });
                        }
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if eof {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some((name, arguments)) = parse_gemma4_tool_call(&raw) {
                            let idx = self.next_tool_idx;
                            self.next_tool_idx += 1;
                            events.push(StreamEvent::ToolCall {
                                index: idx,
                                call: ChatToolCall {
                                    id: format!("call_{}", idx + 1),
                                    name,
                                    arguments,
                                },
                            });
                        }
                        self.state = ParserState::Normal;
                        return;
                    }
                    let hold = partial_tag_holdback(&self.buf, &[TOOL_CALL_CLOSE]);
                    let take = floor_char_boundary(&self.buf, self.buf.len().saturating_sub(hold));
                    if take > 0 {
                        self.tool_buf.push_str(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    return;
                }
            }
        }
    }

    fn suffix_holdback(&self, tags: &[&str]) -> usize {
        let mut hold = partial_tag_holdback(&self.buf, tags);
        if self.max_stop_len > 1 {
            for s in &self.stop_sequences {
                let sb = s.as_bytes();
                let max_k = (sb.len() - 1).min(self.buf.len());
                for k in (1..=max_k).rev() {
                    if self.buf.as_bytes().ends_with(&sb[..k]) {
                        hold = hold.max(k);
                        break;
                    }
                }
            }
        }
        hold
    }
}

fn partial_tag_holdback(buf: &str, tags: &[&str]) -> usize {
    let bb = buf.as_bytes();
    let mut hold = 0usize;
    for tag in tags {
        let tb = tag.as_bytes();
        let max_k = (tb.len() - 1).min(bb.len());
        for k in (1..=max_k).rev() {
            if bb.ends_with(&tb[..k]) {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_tool_declaration_and_multi_turn_prompt() {
        let tool = JsonValue::parse(
            r#"{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to file"}
                        },
                        "required": ["path"]
                    }
                }
            }"#,
        )
        .unwrap();

        let messages = vec![
            ChatMessage {
                role: "developer".into(),
                content: "You are a coding agent.".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: "user".into(),
                content: "Read Cargo.toml".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: Some("Let me inspect Cargo.toml.".into()),
                name: None,
                tool_call_id: None,
                tool_calls: vec![ChatToolCall {
                    id: "call_1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into(),
                }],
            },
            ChatMessage {
                role: "tool".into(),
                content: "[package]\nname = \"gemma4-rs\"".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: Some("call_1".into()),
                tool_calls: vec![],
            },
        ];

        let prompt = format_gemma4_chat_prompt(&messages, &[tool], None, true);
        assert!(prompt.contains("<|turn>system\n<|think|>\nYou are a coding agent."));
        assert!(prompt.contains("<|tool>declaration:read_file{description:<|\"|>Read a file from disk<|\"|>,parameters:{properties:{path:{description:<|\"|>Path to file<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"));
        assert!(prompt.contains("<|channel>thought\nLet me inspect Cargo.toml.<channel|>"));
        assert!(
            prompt.contains("<|tool_call>call:read_file{path:<|\"|>Cargo.toml<|\"|>}<tool_call|>")
        );
        assert!(prompt.contains("<|tool_response>response:read_file{result:<|\"|>[package]\nname = \"gemma4-rs\"<|\"|>}<tool_response|>"));
        assert!(prompt.ends_with("<|turn>model\n"));

        // Non-thinking mode must omit `<|think|>` and end cleanly with `<|turn>model\n`
        // (matching the official Gemma 4 canonical chat template).
        let no_think = format_gemma4_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: "hello".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            }],
            &[],
            None,
            false,
        );
        assert_eq!(no_think, "<|turn>user\nhello<turn|>\n<|turn>model\n");
    }

    #[test]
    fn streams_thought_parallel_tool_calls_and_stop_sequences() {
        let mut p = Gemma4StreamParser::new(vec!["STOP_HERE".into()]);
        let chunks = [
            "<|chan",
            "nel>thought\nI need ",
            "two files.<chan",
            "nel|><|tool_c",
            "all>call:read_file{path:<|\"|>a.rs<|\"|>,lines:50}<tool_call|>",
            "<|tool_call>call:edit_file{code:<|\"|>fn main() { println!(\"hi\"); }<|\"|>,ok:true}<tool_call|>",
            "Done! STOP_H",
            "ERE trailing",
        ];

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut hit_stop = false;

        for c in chunks {
            for ev in p.push(c) {
                match ev {
                    StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                    StreamEvent::Content(s) => content.push_str(&s),
                    StreamEvent::ToolCall { call, .. } => calls.push(call),
                    StreamEvent::StopHit => hit_stop = true,
                }
            }
        }
        for ev in p.finish() {
            match ev {
                StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                StreamEvent::Content(s) => content.push_str(&s),
                StreamEvent::ToolCall { call, .. } => calls.push(call),
                StreamEvent::StopHit => hit_stop = true,
            }
        }

        assert_eq!(reasoning, "I need two files.");
        assert_eq!(content, "Done! ");
        assert!(hit_stop);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(
            JsonValue::parse(&calls[0].arguments).unwrap(),
            JsonValue::parse(r#"{"path":"a.rs","lines":50}"#).unwrap()
        );
        assert_eq!(calls[1].name, "edit_file");
        assert_eq!(
            JsonValue::parse(&calls[1].arguments).unwrap(),
            JsonValue::parse(r#"{"code":"fn main() { println!(\"hi\"); }","ok":true}"#).unwrap()
        );
    }

    #[test]
    fn parses_single_quoted_tool_call_and_stops_on_tool_response() {
        let mut p = Gemma4StreamParser::new(vec![]);
        let raw = "<|tool_call>call:write{content: '#include <stdio.h>\nint main() { return 0; }',file_path: 'hello.c'}<tool_call|><|tool_response>hallucinated";
        let mut calls = Vec::new();
        let mut stopped = false;
        for ev in p.push(raw).into_iter().chain(p.finish()) {
            match ev {
                StreamEvent::ToolCall { call, .. } => calls.push(call),
                StreamEvent::StopHit => stopped = true,
                _ => {}
            }
        }
        assert!(stopped);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write");
        let parsed = JsonValue::parse(&calls[0].arguments).unwrap();
        assert_eq!(
            parsed.get("file_path").and_then(|v| v.as_str()),
            Some("hello.c")
        );
        assert!(parsed
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap()
            .contains("#include <stdio.h>"));
    }

    #[test]
    fn handles_non_ascii_escape_and_deep_nesting_without_panic() {
        let mut p = Gemma4ValParser::new(r#"{text: "caf\é and \日"}"#);
        let v = p.parse_value().unwrap();
        assert_eq!(
            v.get("text").and_then(|s| s.as_str()),
            Some(r"caf\é and \日")
        );

        let deep = format!("{}{}", "[".repeat(256), "]".repeat(256));
        let mut p_deep = Gemma4ValParser::new(&deep);
        assert!(p_deep.parse_value().is_err());

        // Bare identifiers starting with true/false/null must not collide with boolean/null literals
        let mut p_bare =
            Gemma4ValParser::new("{a: true_story, b: false_alarm, c: nullable, d: true}");
        let vb = p_bare.parse_value().unwrap();
        assert_eq!(vb.get("a").and_then(|s| s.as_str()), Some("true_story"));
        assert_eq!(vb.get("b").and_then(|s| s.as_str()), Some("false_alarm"));
        assert_eq!(vb.get("c").and_then(|s| s.as_str()), Some("nullable"));
        assert_eq!(vb.get("d").and_then(|s| s.as_bool()), Some(true));
    }

    #[test]
    fn decodes_unicode_escapes_and_surrogate_pairs_in_tool_calls() {
        let (name, args) = parse_gemma4_tool_call(
            r#"call:write{text:"caf\u00e9 \uD83D\uDE00", tag:"\u003cok\u003e"}"#,
        )
        .unwrap();
        assert_eq!(name, "write");
        let parsed = JsonValue::parse(&args).unwrap();
        assert_eq!(parsed.get("text").and_then(|v| v.as_str()), Some("café 😀"));
        assert_eq!(parsed.get("tag").and_then(|v| v.as_str()), Some("<ok>"));
    }
}
