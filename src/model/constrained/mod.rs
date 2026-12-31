//! Zero-dependency JSON & JSON Schema constrained decoding (structured outputs).
//!
//! Compiles an OpenAI `response_format` (`json_object` or `json_schema`) into a compact
//! byte-level incremental state machine that masks invalid tokens during greedy or sampled
//! decoding, while optionally allowing Gemma 4's `<|channel>thought...<channel|>` reasoning
//! prefix before engaging the JSON constraint.

use crate::formats::json::JsonValue;
use crate::tokenizer::Tokenizer;

/// Maximum branching parse threads for `anyOf`/`oneOf`/multi-type schemas.
pub(super) const MAX_PARSE_THREADS: usize = 256;
/// Maximum JSON nesting depth to prevent pathological recursion.
pub(super) const MAX_JSON_DEPTH: usize = 64;

/// High-level structured output specification (maps to OpenAI `response_format`).
#[derive(Debug, Clone)]
pub enum ResponseFormat {
    /// Any valid JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// Valid JSON conforming to the provided JSON Schema (`{"type": "json_schema", ...}`).
    JsonSchema(JsonValue),
}

/// Pre-indexed flat vocabulary table for fast constrained token filtering.
#[derive(Debug, Clone)]
pub struct VocabIndex {
    /// Concatenated decoded UTF-8 bytes for all non-special tokens.
    blob: Vec<u8>,
    /// `(offset, len)` into `blob` per token ID (`len == 0` for empty/special tokens).
    spans: Vec<(u32, u16)>,
    /// First byte of each token (valid when `spans[id].1 > 0`).
    first_byte: Vec<u8>,
    /// Whether token is a special/control token.
    is_special: Vec<bool>,
    /// EOS / end-of-turn token IDs permitted once the JSON value is complete.
    eos_ids: Vec<u32>,
    /// Optional `<|channel>` token ID (for Gemma 4 thinking channel prefix).
    channel_open_id: Option<u32>,
    /// Optional `<channel|>` token ID (closes Gemma 4 thinking channel).
    channel_close_id: Option<u32>,
}

impl VocabIndex {
    pub fn from_tokenizer(tok: &Tokenizer, eos_ids: &[u32]) -> Self {
        let n = tok.vocab_size();
        let mut blob = Vec::with_capacity(n * 6);
        let mut spans = Vec::with_capacity(n);
        let mut first_byte = Vec::with_capacity(n);
        let mut is_special = Vec::with_capacity(n);
        let mut channel_open_id = None;
        let mut channel_close_id = None;

        for id in 0..n {
            let uid = id as u32;
            let raw = tok.raw_token_str(uid).unwrap_or("");
            if raw == "<|channel>" {
                channel_open_id = Some(uid);
            } else if raw == "<channel|>" {
                channel_close_id = Some(uid);
            }
            let spec = tok.is_special(uid) || eos_ids.contains(&uid);
            is_special.push(spec);
            if spec {
                spans.push((0, 0));
                first_byte.push(0);
            } else {
                let bytes = tok.token_bytes(uid);
                if bytes.is_empty() || bytes.len() > u16::MAX as usize {
                    spans.push((0, 0));
                    first_byte.push(0);
                } else {
                    let off = blob.len() as u32;
                    first_byte.push(bytes[0]);
                    blob.extend_from_slice(&bytes);
                    spans.push((off, bytes.len() as u16));
                }
            }
        }

        Self {
            blob,
            spans,
            first_byte,
            is_special,
            eos_ids: eos_ids.to_vec(),
            channel_open_id,
            channel_close_id,
        }
    }

    #[inline]
    fn token_bytes(&self, id: usize) -> &[u8] {
        let (off, len) = self.spans[id];
        &self.blob[off as usize..off as usize + len as usize]
    }
}

mod parser;
mod schema;

pub use parser::JsonParserState;
pub use schema::CompiledSchema;

// ============================================================================
// Token-Level Constrained Decoder (with Optional Gemma 4 Thinking Channel)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelMode {
    /// Before first token when `allow_thinking` is true: allows `<|channel>` or direct JSON.
    MaybeThought,
    /// Inside `<|channel>thought ... <channel|>`: free-form tokens until `<channel|>`.
    InThought,
    /// Actively enforcing the JSON Schema constraint.
    InJson,
}

/// Token-level constrained sampler that masks logits and advances its JSON Schema state
/// after each generated token.
pub struct ConstrainedDecoder<'a> {
    vocab: &'a VocabIndex,
    state: JsonParserState,
    mode: ChannelMode,
}

impl<'a> ConstrainedDecoder<'a> {
    pub fn new(vocab: &'a VocabIndex, schema: CompiledSchema, allow_thinking: bool) -> Self {
        let mode = if allow_thinking && vocab.channel_open_id.is_some() {
            ChannelMode::MaybeThought
        } else {
            ChannelMode::InJson
        };
        Self {
            vocab,
            state: JsonParserState::new(schema),
            mode,
        }
    }

    /// Check whether token `id` is permitted in the current state.
    pub fn is_token_allowed(&self, id: u32) -> bool {
        let idx = id as usize;
        if idx >= self.vocab.spans.len() {
            return false;
        }
        match self.mode {
            ChannelMode::InThought => {
                // Allow all non-EOS tokens plus `<channel|>` to exit thinking
                !self.vocab.eos_ids.contains(&id)
            }
            ChannelMode::MaybeThought => {
                if self.vocab.channel_open_id == Some(id) {
                    return true;
                }
                self.is_json_token_allowed(id)
            }
            ChannelMode::InJson => self.is_json_token_allowed(id),
        }
    }

    fn is_json_token_allowed(&self, id: u32) -> bool {
        let idx = id as usize;
        if self.vocab.eos_ids.contains(&id) {
            return self.state.is_complete();
        }
        if self.vocab.is_special[idx] {
            return false;
        }
        let bytes = self.vocab.token_bytes(idx);
        if bytes.is_empty() {
            return false;
        }
        self.state.accepts_bytes(bytes)
    }

    /// Fast greedy selection: checks top-64 logits first before falling back to a full
    /// first-byte-filtered scan of the vocabulary.
    pub fn pick_greedy(&self, logits: &[f32]) -> u32 {
        let n = logits.len().min(self.vocab.spans.len());
        if self.mode == ChannelMode::InThought {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().take(n).enumerate() {
                if v > best_val && !self.vocab.eos_ids.contains(&(i as u32)) {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return best_id;
        }

        // Fast path: collect top-64 highest-logit tokens and check them in descending order.
        // In almost all decode steps, the #1 or #2 token is already schema-valid.
        let mut top = [(0u32, f32::NEG_INFINITY); 64];
        let mut min_val = f32::NEG_INFINITY;
        let mut min_pos = 0usize;
        for (i, &v) in logits.iter().take(n).enumerate() {
            if v > min_val {
                top[min_pos] = (i as u32, v);
                min_val = top[0].1;
                min_pos = 0;
                for (k, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_pos = k;
                    }
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(id, v) in &top {
            if v == f32::NEG_INFINITY {
                break;
            }
            if self.is_token_allowed(id) {
                return id;
            }
        }

        // Full scan filtered by O(1) first-byte table
        let allowed_first = self.state.allowed_next_bytes();
        let complete = self.state.is_complete();
        let mut best_id: Option<u32> = None;
        let mut best_val = f32::NEG_INFINITY;

        if self.mode == ChannelMode::MaybeThought {
            if let Some(cid) = self.vocab.channel_open_id {
                if (cid as usize) < n && logits[cid as usize] > best_val {
                    best_val = logits[cid as usize];
                    best_id = Some(cid);
                }
            }
        }
        if complete {
            for &eid in &self.vocab.eos_ids {
                if (eid as usize) < n && logits[eid as usize] > best_val {
                    best_val = logits[eid as usize];
                    best_id = Some(eid);
                }
            }
        }

        for i in 0..n {
            let v = logits[i];
            if v <= best_val || self.vocab.is_special[i] {
                continue;
            }
            let (_, len) = self.vocab.spans[i];
            if len == 0 || !allowed_first[self.vocab.first_byte[i] as usize] {
                continue;
            }
            if self.state.accepts_bytes(self.vocab.token_bytes(i)) {
                best_val = v;
                best_id = Some(i as u32);
            }
        }

        best_id.unwrap_or_else(|| self.vocab.eos_ids.first().copied().unwrap_or(0))
    }

    /// Mask all disallowed token logits to `-inf` in-place (used for temperature > 0 sampling).
    pub fn mask_logits(&self, logits: &mut [f32]) {
        let n = logits.len().min(self.vocab.spans.len());
        if self.mode == ChannelMode::InThought {
            for &eid in &self.vocab.eos_ids {
                if (eid as usize) < n {
                    logits[eid as usize] = f32::NEG_INFINITY;
                }
            }
            return;
        }

        let allowed_first = self.state.allowed_next_bytes();
        let complete = self.state.is_complete();
        let allow_open = self.mode == ChannelMode::MaybeThought;
        let mut any_valid = false;

        for i in 0..n {
            let uid = i as u32;
            let keep = if self.vocab.eos_ids.contains(&uid) {
                complete
            } else if allow_open && self.vocab.channel_open_id == Some(uid) {
                true
            } else if self.vocab.is_special[i] {
                false
            } else {
                let (_, len) = self.vocab.spans[i];
                len > 0
                    && allowed_first[self.vocab.first_byte[i] as usize]
                    && self.state.accepts_bytes(self.vocab.token_bytes(i))
            };
            if keep {
                any_valid = true;
            } else {
                logits[i] = f32::NEG_INFINITY;
            }
        }

        if !any_valid {
            // Safety fallback: permit EOS so sampling never produces NaN
            if let Some(&eid) = self.vocab.eos_ids.first() {
                if (eid as usize) < n {
                    logits[eid as usize] = 0.0;
                }
            }
        }
    }

    /// Commit the selected token ID and advance the internal state machine.
    pub fn accept_token(&mut self, id: u32) {
        match self.mode {
            ChannelMode::MaybeThought => {
                if self.vocab.channel_open_id == Some(id) {
                    self.mode = ChannelMode::InThought;
                } else {
                    self.mode = ChannelMode::InJson;
                    if !self.vocab.is_special[id as usize] {
                        let bytes = self.vocab.token_bytes(id as usize);
                        let _ = self.state.advance_bytes(bytes);
                    }
                }
            }
            ChannelMode::InThought => {
                if self.vocab.channel_close_id == Some(id) {
                    self.mode = ChannelMode::InJson;
                }
            }
            ChannelMode::InJson => {
                if (id as usize) < self.vocab.spans.len() && !self.vocab.is_special[id as usize] {
                    let bytes = self.vocab.token_bytes(id as usize);
                    let _ = self.state.advance_bytes(bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_schema(s: &str) -> CompiledSchema {
        let v = JsonValue::parse(s).expect("valid schema JSON");
        CompiledSchema::from_json_schema(&v).expect("compile schema")
    }

    fn accepts_full(schema: &CompiledSchema, input: &str) -> bool {
        let mut st = JsonParserState::new(schema.clone());
        st.advance_bytes(input.as_bytes()) && st.is_complete()
    }

    #[test]
    fn json_object_mode_accepts_objects_and_rejects_primitives() {
        let schema = CompiledSchema::from_response_format(&ResponseFormat::JsonObject).unwrap();
        assert!(accepts_full(
            &schema,
            r#"{"a": 1, "b": [true, null, "hi"]}"#
        ));
        assert!(accepts_full(&schema, "{}"));
        assert!(!accepts_full(&schema, "[1, 2, 3]"));
        assert!(!accepts_full(&schema, r#""hello""#));
        assert!(!accepts_full(&schema, r#"{"a": 1,}"#));
    }

    #[test]
    fn json_schema_enforces_required_types_and_additional_properties_false() {
        let schema = parse_schema(
            r#"{
                "type": "object",
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "age": { "type": "integer" },
                    "role": { "enum": ["admin", "user"] }
                },
                "required": ["name", "age"],
                "additionalProperties": false
            }"#,
        );
        assert!(accepts_full(&schema, r#"{"name":"Alice","age":30}"#));
        assert!(accepts_full(
            &schema,
            r#"{"age": 25, "name": "Bob", "role": "admin"}"#
        ));
        // Missing required key "age"
        assert!(!accepts_full(&schema, r#"{"name":"Alice"}"#));
        // Float for integer field
        assert!(!accepts_full(&schema, r#"{"name":"Alice","age":30.5}"#));
        // Invalid enum value
        assert!(!accepts_full(
            &schema,
            r#"{"name":"Alice","age":30,"role":"guest"}"#
        ));
        // Unknown additional property
        assert!(!accepts_full(
            &schema,
            r#"{"name":"Alice","age":30,"extra":true}"#
        ));
        // Duplicate key rejected
        assert!(!accepts_full(
            &schema,
            r#"{"name":"Alice","name":"Bob","age":30}"#
        ));
        // Empty string violates minLength: 1
        assert!(!accepts_full(&schema, r#"{"name":"","age":30}"#));
    }

    #[test]
    fn json_schema_supports_arrays_refs_and_anyof() {
        let schema = parse_schema(
            r##"{
                "$defs": {
                    "item": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "integer" },
                            "tag": { "type": ["string", "null"] }
                        },
                        "required": ["id"],
                        "additionalProperties": false
                    }
                },
                "type": "array",
                "items": { "$ref": "#/$defs/item" },
                "minItems": 1,
                "maxItems": 2
            }"##,
        );
        assert!(accepts_full(&schema, r#"[{"id": 1, "tag": "ok"}]"#));
        assert!(accepts_full(
            &schema,
            r#"[{"id": 1}, {"id": 2, "tag": null}]"#
        ));
        assert!(!accepts_full(&schema, r#"[]"#));
        assert!(!accepts_full(&schema, r#"[{"id":1},{"id":2},{"id":3}]"#));
    }

    #[test]
    fn constrained_decoder_guides_greedy_and_thought_channel() {
        let tok_json = r#"{
            "model": {
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<|channel>": 2,
                    "<channel|>": 3,
                    "thought": 4,
                    "{": 5,
                    "\"ok\"": 6,
                    ":": 7,
                    "true": 8,
                    "}": 9,
                    "hello": 10
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<|channel>", "special": true},
                {"id": 3, "content": "<channel|>", "special": true}
            ]
        }"#;
        let tok = Tokenizer::from_json_str(tok_json, 0, vec![1], 0).unwrap();
        let vocab = VocabIndex::from_tokenizer(&tok, &[1]);
        let schema = parse_schema(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#,
        );

        let mut dec = ConstrainedDecoder::new(&vocab, schema, true);
        // First token: logits prefer "hello" (10), then "<|channel>" (2), then "{" (5).
        // "hello" is invalid, so "<|channel>" wins and enters thought mode!
        let mut logits = vec![-10.0f32; 11];
        logits[10] = 5.0;
        logits[2] = 4.0;
        logits[5] = 3.0;
        let t0 = dec.pick_greedy(&logits);
        assert_eq!(t0, 2);
        dec.accept_token(t0);

        // Inside thought mode, "hello" (10) is allowed
        assert_eq!(dec.pick_greedy(&logits), 10);
        dec.accept_token(10);

        // Exit thought mode with <channel|> (3)
        dec.accept_token(3);

        // Now strictly in JSON mode: "hello" (10) and "<eos>" (1) are rejected, "{" (5) wins!
        logits[1] = 9.0;
        assert_eq!(dec.pick_greedy(&logits), 5);
        dec.accept_token(5);

        // Walk through "ok":true}
        for &tok_id in &[6u32, 7, 8, 9] {
            assert!(
                dec.is_token_allowed(tok_id),
                "token {tok_id} should be allowed"
            );
            dec.accept_token(tok_id);
        }
        // Now complete -> <eos> (1) is allowed and wins!
        assert_eq!(dec.pick_greedy(&logits), 1);
    }

    #[test]
    fn max_length_allows_utf8_continuation_bytes() {
        let schema = JsonValue::parse(r#"{"type": "string", "maxLength": 1}"#).unwrap();
        let compiled =
            CompiledSchema::from_response_format(&ResponseFormat::JsonSchema(schema)).unwrap();
        let mut st = JsonParserState::new(compiled);
        assert!(st.advance_bytes(b"\""));
        // Leading byte of 'é' (U+00E9 = 0xC3 0xA9) brings char count to 1 == maxLength.
        assert!(st.advance_bytes(&[0xC3]));
        let allowed = st.allowed_next_bytes();
        assert!(
            allowed[0xA9],
            "UTF-8 continuation byte 0xA9 must remain allowed at maxLength"
        );
        assert!(st.advance_bytes(&[0xA9, b'"']));
        assert!(st.is_complete());
    }

    #[test]
    fn large_enum_beyond_32_variants_is_not_truncated() {
        let items: Vec<String> = (0..50).map(|i| format!("\"item_{i:02}\"")).collect();
        let schema_str = format!(r#"{{"enum": [{}]}}"#, items.join(","));
        let schema = JsonValue::parse(&schema_str).unwrap();
        let compiled =
            CompiledSchema::from_response_format(&ResponseFormat::JsonSchema(schema)).unwrap();
        let mut st = JsonParserState::new(compiled.clone());
        assert!(st.advance_bytes(b"\"item_49\""));
        assert!(st.is_complete());

        let mut st_bad = JsonParserState::new(compiled);
        assert!(!st_bad.advance_bytes(b"\"item_50\""));
    }
}
