//! Zero-dependency JSON & JSON Schema constrained decoding (structured outputs).
//!
//! Compiles an OpenAI `response_format` (`json_object` or `json_schema`) into a compact
//! byte-level incremental state machine that masks invalid tokens during greedy or sampled
//! decoding, while optionally allowing Gemma 4's `<|channel>thought...<channel|>` reasoning
//! prefix before engaging the JSON constraint.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::formats::json::JsonValue;
use crate::tokenizer::Tokenizer;

/// Maximum branching parse threads for `anyOf`/`oneOf`/multi-type schemas.
const MAX_PARSE_THREADS: usize = 32;
/// Maximum JSON nesting depth to prevent pathological recursion.
const MAX_JSON_DEPTH: usize = 64;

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

// ============================================================================
// Compiled JSON Schema Arena
// ============================================================================

type SchemaId = usize;

#[derive(Debug, Clone)]
struct ObjectSchema {
    /// Declared properties in deterministic order: `(json_escaped_key_with_quotes, raw_name, schema_id)`.
    properties: Vec<(Vec<u8>, String, SchemaId)>,
    /// Indices into `properties` that are required.
    required_indices: Vec<usize>,
    /// `None` => `additionalProperties: false`, `Some(id)` => allowed with schema `id`.
    additional: Option<SchemaId>,
}

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: usize,
        max_len: Option<usize>,
    },
    /// Exact serialized JSON literal (used for `const` and `enum` items).
    Literal(Vec<u8>),
    Array {
        items: SchemaId,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object(ObjectSchema),
    /// Disjunction (`anyOf`, `oneOf`, `enum`, or multi-type `["string", "null"]`).
    Union(Vec<SchemaId>),
}

#[derive(Debug, Clone)]
pub struct CompiledSchema {
    nodes: Vec<SchemaNode>,
    root: SchemaId,
    any_obj_id: SchemaId,
    any_arr_id: SchemaId,
}

impl CompiledSchema {
    pub fn from_response_format(fmt: &ResponseFormat) -> Result<Self> {
        match fmt {
            ResponseFormat::JsonObject => {
                let b = SchemaBuilder::new(&JsonValue::Null);
                let root = b.any_obj_id;
                Ok(CompiledSchema {
                    nodes: b.nodes,
                    root,
                    any_obj_id: b.any_obj_id,
                    any_arr_id: b.any_arr_id,
                })
            }
            ResponseFormat::JsonSchema(schema) => Self::from_json_schema(schema),
        }
    }

    pub fn from_json_schema(schema: &JsonValue) -> Result<Self> {
        let mut b = SchemaBuilder::new(schema);
        let root = b.compile(schema, 0)?;
        Ok(CompiledSchema {
            nodes: b.nodes,
            root,
            any_obj_id: b.any_obj_id,
            any_arr_id: b.any_arr_id,
        })
    }
}

struct SchemaBuilder<'a> {
    root_doc: &'a JsonValue,
    nodes: Vec<SchemaNode>,
    any_id: SchemaId,
    any_obj_id: SchemaId,
    any_arr_id: SchemaId,
    refs: BTreeMap<String, SchemaId>,
}

impl<'a> SchemaBuilder<'a> {
    fn new(root_doc: &'a JsonValue) -> Self {
        let nodes = vec![
            SchemaNode::Any, // 0: any_id
            SchemaNode::Object(ObjectSchema {
                properties: Vec::new(),
                required_indices: Vec::new(),
                additional: Some(0),
            }), // 1: any_obj_id
            SchemaNode::Array {
                items: 0,
                min_items: 0,
                max_items: None,
            }, // 2: any_arr_id
        ];
        Self {
            root_doc,
            nodes,
            any_id: 0,
            any_obj_id: 1,
            any_arr_id: 2,
            refs: BTreeMap::new(),
        }
    }

    fn push(&mut self, node: SchemaNode) -> SchemaId {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn resolve_ref(&self, pointer: &str) -> Result<&'a JsonValue> {
        let rel = pointer.strip_prefix("#/").ok_or_else(|| {
            Error::InvalidArg(format!(
                "only local JSON pointer $ref ('#/...') is supported, got '{pointer}'"
            ))
        })?;
        let mut cur = self.root_doc;
        for part in rel.split('/') {
            let unescaped = part.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&unescaped)
                .ok_or_else(|| Error::InvalidArg(format!("unresolved $ref '{pointer}'")))?;
        }
        Ok(cur)
    }

    fn compile(&mut self, schema: &'a JsonValue, depth: usize) -> Result<SchemaId> {
        if depth > MAX_JSON_DEPTH {
            return Err(Error::InvalidArg("JSON schema exceeds maximum depth".into()));
        }
        match schema {
            JsonValue::Bool(true) => return Ok(self.any_id),
            JsonValue::Bool(false) => return Ok(self.push(SchemaNode::Union(Vec::new()))),
            JsonValue::Object(_) => {}
            _ => {
                return Err(Error::InvalidArg(
                    "JSON schema must be an object or boolean".into(),
                ))
            }
        }

        // $ref
        if let Some(ref_str) = schema.get("$ref").and_then(|v| v.as_str()) {
            if let Some(&id) = self.refs.get(ref_str) {
                return Ok(id);
            }
            // Reserve slot first so recursive $refs resolve cleanly
            let slot = self.push(SchemaNode::Any);
            self.refs.insert(ref_str.to_string(), slot);
            let target = self.resolve_ref(ref_str)?;
            let compiled = self.compile(target, depth + 1)?;
            self.nodes[slot] = self.nodes[compiled].clone();
            return Ok(slot);
        }

        // const
        if let Some(cval) = schema.get("const") {
            return Ok(self.push(SchemaNode::Literal(cval.to_json_string().into_bytes())));
        }

        // enum
        if let Some(arr) = schema.get("enum").and_then(|v| v.as_array()) {
            let mut alts = Vec::with_capacity(arr.len());
            for item in arr {
                alts.push(self.push(SchemaNode::Literal(item.to_json_string().into_bytes())));
            }
            return Ok(if alts.len() == 1 {
                alts[0]
            } else {
                self.push(SchemaNode::Union(alts))
            });
        }

        // anyOf / oneOf
        if let Some(arr) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(|v| v.as_array())
        {
            let mut alts = Vec::with_capacity(arr.len());
            for sub in arr {
                alts.push(self.compile(sub, depth + 1)?);
            }
            return Ok(if alts.len() == 1 {
                alts[0]
            } else {
                self.push(SchemaNode::Union(alts))
            });
        }

        // type (string or array of strings)
        if let Some(tval) = schema.get("type") {
            match tval {
                JsonValue::String(t) => return self.compile_typed(t, schema, depth),
                JsonValue::Array(types) => {
                    let mut alts = Vec::with_capacity(types.len());
                    for t in types {
                        if let Some(ts) = t.as_str() {
                            alts.push(self.compile_typed(ts, schema, depth)?);
                        }
                    }
                    return Ok(if alts.len() == 1 {
                        alts[0]
                    } else {
                        self.push(SchemaNode::Union(alts))
                    });
                }
                _ => {}
            }
        }

        // Infer object or array if properties/items present without explicit `type`
        if schema.get("properties").is_some() || schema.get("required").is_some() {
            return self.compile_typed("object", schema, depth);
        }
        if schema.get("items").is_some() {
            return self.compile_typed("array", schema, depth);
        }

        Ok(self.any_id)
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        schema: &'a JsonValue,
        depth: usize,
    ) -> Result<SchemaId> {
        match ty {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Bool)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => {
                let min_len = schema
                    .get("minLength")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let max_len = schema.get("maxLength").and_then(|v| v.as_usize());
                Ok(self.push(SchemaNode::String { min_len, max_len }))
            }
            "array" => {
                let items = match schema.get("items") {
                    Some(sub) => self.compile(sub, depth + 1)?,
                    None => self.any_id,
                };
                let min_items = schema
                    .get("minItems")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let max_items = schema.get("maxItems").and_then(|v| v.as_usize());
                Ok(self.push(SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                }))
            }
            "object" => {
                let mut properties = Vec::new();
                if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
                    for (name, sub) in props {
                        let sub_id = self.compile(sub, depth + 1)?;
                        let quoted = JsonValue::String(name.clone()).to_json_string().into_bytes();
                        properties.push((quoted, name.clone(), sub_id));
                    }
                }
                let mut required_indices = Vec::new();
                if let Some(req_arr) = schema.get("required").and_then(|v| v.as_array()) {
                    for r in req_arr {
                        if let Some(rname) = r.as_str() {
                            if let Some(idx) = properties.iter().position(|(_, n, _)| n == rname) {
                                if !required_indices.contains(&idx) {
                                    required_indices.push(idx);
                                }
                            } else {
                                // Required key not listed in properties -> allow Any value for it
                                let idx = properties.len();
                                let quoted = JsonValue::String(rname.to_string())
                                    .to_json_string()
                                    .into_bytes();
                                properties.push((quoted, rname.to_string(), self.any_id));
                                required_indices.push(idx);
                            }
                        }
                    }
                }
                let additional = match schema.get("additionalProperties") {
                    Some(JsonValue::Bool(false)) => None,
                    Some(JsonValue::Bool(true)) | None => Some(self.any_id),
                    Some(sub @ JsonValue::Object(_)) => Some(self.compile(sub, depth + 1)?),
                    _ => Some(self.any_id),
                };
                Ok(self.push(SchemaNode::Object(ObjectSchema {
                    properties,
                    required_indices,
                    additional,
                })))
            }
            other => Err(Error::InvalidArg(format!(
                "unsupported JSON schema type '{other}'"
            ))),
        }
    }
}

// ============================================================================
// Incremental Byte-Level JSON Schema State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrEsc {
    None,
    Backslash,
    /// Expecting `rem` hex digits (`1..=4`) after `\u`.
    UnicodeHex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumPhase {
    #[inline]
    fn is_accepting(self) -> bool {
        matches!(
            self,
            NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    /// Right after `[`
    Start,
    /// After an element (expecting `,` or `]`)
    AfterElem,
    /// After `,` (must see another element)
    ExpectElem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObjPhase {
    /// Right after `{`
    Start,
    /// After a property value (expecting `,` or `}`)
    AfterValue,
    /// After `,` (must see another property key)
    ExpectKey,
    /// Parsing a restricted declared key (`additionalProperties == false`), `pos` bytes matched
    /// inside the quoted JSON string (starts at 1 after opening `"`).
    KeyRestricted { pos: usize, prefix: Vec<u8> },
    /// Parsing a free-form key (`additionalProperties != false`) after opening `"`.
    KeyFree { buf: Vec<u8>, esc: StrEsc },
    /// Expecting whitespace + `:` then pushing `Value(val_schema)`.
    ExpectColon { val_schema: SchemaId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    Value(SchemaId),
    Literal {
        target: Vec<u8>,
        pos: usize,
    },
    String {
        min_len: usize,
        max_len: Option<usize>,
        len: usize,
        esc: StrEsc,
    },
    Number {
        integer_only: bool,
        phase: NumPhase,
    },
    Array {
        schema: SchemaId,
        count: usize,
        phase: ArrPhase,
    },
    Object {
        schema: SchemaId,
        /// Bitmask of seen declared property indices (`< 64`), plus overflow list if >= 64.
        seen_mask: u64,
        seen_overflow: Vec<usize>,
        seen_extra: Vec<Vec<u8>>,
        phase: ObjPhase,
    },
}

impl Frame {
    fn is_prop_seen(seen_mask: u64, seen_overflow: &[usize], idx: usize) -> bool {
        if idx < 64 {
            (seen_mask & (1u64 << idx)) != 0
        } else {
            seen_overflow.contains(&idx)
        }
    }

    fn mark_prop_seen(seen_mask: &mut u64, seen_overflow: &mut Vec<usize>, idx: usize) {
        if idx < 64 {
            *seen_mask |= 1u64 << idx;
        } else if !seen_overflow.contains(&idx) {
            seen_overflow.push(idx);
        }
    }
}

/// Maximum consecutive whitespace bytes allowed in JSON output (prevents whitespace loops).
const MAX_CONSECUTIVE_WS: u8 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParseThread {
    stack: Vec<Frame>,
    /// Number of consecutive JSON whitespace bytes consumed immediately before this point.
    ws_run: u8,
    /// True once at least one non-whitespace JSON byte has been consumed.
    started: bool,
}

impl ParseThread {
    fn is_complete(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number { phase, .. }] => phase.is_accepting(),
            _ => false,
        }
    }

    #[inline]
    fn can_take_ws(&self) -> bool {
        let limit = if self.started { MAX_CONSECUTIVE_WS } else { 1 };
        self.ws_run < limit
    }

    #[inline]
    fn with_ws(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            ws_run: self.ws_run.saturating_add(1),
            started: self.started,
        }
    }

    #[inline]
    fn with_stack(stack: Vec<Frame>) -> Self {
        Self {
            stack,
            ws_run: 0,
            started: true,
        }
    }
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Active JSON Schema parser supporting branching (`anyOf` / `oneOf` / multi-type).
#[derive(Debug, Clone)]
pub struct JsonParserState {
    schema: CompiledSchema,
    threads: Vec<ParseThread>,
}

impl JsonParserState {
    pub fn new(schema: CompiledSchema) -> Self {
        let root = schema.root;
        Self {
            schema,
            threads: vec![ParseThread {
                stack: vec![Frame::Value(root)],
                ws_run: 0,
                started: false,
            }],
        }
    }

    /// True if the bytes consumed so far form a complete valid JSON document matching the schema.
    pub fn is_complete(&self) -> bool {
        self.threads.iter().any(ParseThread::is_complete)
    }

    /// Compute a conservative 256-byte lookup table of bytes that *could* be accepted next.
    /// Any byte with `table[b] == false` is guaranteed to be rejected.
    pub fn allowed_next_bytes(&self) -> [bool; 256] {
        let mut allowed = [false; 256];
        for th in &self.threads {
            self.mark_allowed_for_thread(th, &mut allowed);
        }
        allowed
    }

    fn mark_allowed_for_thread(&self, th: &ParseThread, allowed: &mut [bool; 256]) {
        let Some(top) = th.stack.last() else {
            // Complete: only trailing whitespace allowed (bounded)
            if th.can_take_ws() {
                mark_ws(allowed);
            }
            return;
        };
        match top {
            Frame::Value(sid) => {
                if th.can_take_ws() {
                    mark_ws(allowed);
                }
                self.mark_allowed_for_schema(*sid, allowed, 0);
            }
            Frame::Literal { target, pos } => {
                if let Some(&b) = target.get(*pos) {
                    allowed[b as usize] = true;
                }
            }
            Frame::String {
                min_len,
                max_len,
                len,
                esc,
            } => match esc {
                StrEsc::None => {
                    if *len >= *min_len {
                        allowed[b'"' as usize] = true;
                    }
                    if max_len.is_none_or(|m| *len < m) {
                        for b in 0x20u8..=0xFF {
                            if b != b'"' {
                                allowed[b as usize] = true;
                            }
                        }
                    }
                }
                StrEsc::Backslash => {
                    for &b in b"\"\\/bfnrtu" {
                        allowed[b as usize] = true;
                    }
                }
                StrEsc::UnicodeHex(_) => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    for b in b'a'..=b'f' {
                        allowed[b as usize] = true;
                    }
                    for b in b'A'..=b'F' {
                        allowed[b as usize] = true;
                    }
                }
            },
            Frame::Number {
                integer_only,
                phase,
            } => {
                match phase {
                    NumPhase::AfterMinus => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumPhase::Zero => {
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumPhase::IntDigits => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumPhase::AfterDot => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumPhase::FracDigits => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        allowed[b'e' as usize] = true;
                        allowed[b'E' as usize] = true;
                    }
                    NumPhase::AfterExp => {
                        allowed[b'+' as usize] = true;
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumPhase::AfterExpSign | NumPhase::ExpDigits => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                }
                if phase.is_accepting() {
                    // Number can terminate and delegate to parent frame
                    let parent = ParseThread {
                        stack: th.stack[..th.stack.len() - 1].to_vec(),
                        ws_run: 0,
                        started: true,
                    };
                    self.mark_allowed_for_thread(&parent, allowed);
                }
            }
            Frame::Array {
                schema,
                count,
                phase,
            } => {
                mark_ws(allowed);
                if let SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                } = &self.schema.nodes[*schema]
                {
                    match phase {
                        ArrPhase::Start => {
                            if *count >= *min_items {
                                allowed[b']' as usize] = true;
                            }
                            if max_items.is_none_or(|m| *count < m) {
                                self.mark_allowed_for_schema(*items, allowed, 0);
                            }
                        }
                        ArrPhase::AfterElem => {
                            if *count >= *min_items {
                                allowed[b']' as usize] = true;
                            }
                            if max_items.is_none_or(|m| *count < m) {
                                allowed[b',' as usize] = true;
                            }
                        }
                        ArrPhase::ExpectElem => {
                            self.mark_allowed_for_schema(*items, allowed, 0);
                        }
                    }
                }
            }
            Frame::Object {
                schema,
                seen_mask,
                seen_overflow,
                phase,
                ..
            } => {
                let SchemaNode::Object(obj) = &self.schema.nodes[*schema] else {
                    return;
                };
                let all_req_seen = obj
                    .required_indices
                    .iter()
                    .all(|&idx| Frame::is_prop_seen(*seen_mask, seen_overflow, idx));
                let has_more_props = obj.additional.is_some()
                    || (0..obj.properties.len())
                        .any(|idx| !Frame::is_prop_seen(*seen_mask, seen_overflow, idx));

                match phase {
                    ObjPhase::Start => {
                        mark_ws(allowed);
                        if all_req_seen {
                            allowed[b'}' as usize] = true;
                        }
                        if has_more_props {
                            allowed[b'"' as usize] = true;
                        }
                    }
                    ObjPhase::AfterValue => {
                        mark_ws(allowed);
                        if all_req_seen {
                            allowed[b'}' as usize] = true;
                        }
                        if has_more_props {
                            allowed[b',' as usize] = true;
                        }
                    }
                    ObjPhase::ExpectKey => {
                        mark_ws(allowed);
                        allowed[b'"' as usize] = true;
                    }
                    ObjPhase::KeyRestricted { pos, prefix } => {
                        for (idx, (quoted, _, _)) in obj.properties.iter().enumerate() {
                            if !Frame::is_prop_seen(*seen_mask, seen_overflow, idx)
                                && quoted.len() > *pos
                                && quoted[..*pos] == prefix[..]
                            {
                                allowed[quoted[*pos] as usize] = true;
                            }
                        }
                    }
                    ObjPhase::KeyFree { esc, .. } => match esc {
                        StrEsc::None => {
                            for b in 0x20u8..=0xFF {
                                allowed[b as usize] = true;
                            }
                        }
                        StrEsc::Backslash => {
                            for &b in b"\"\\/bfnrtu" {
                                allowed[b as usize] = true;
                            }
                        }
                        StrEsc::UnicodeHex(_) => {
                            for b in b'0'..=b'9' {
                                allowed[b as usize] = true;
                            }
                            for b in b'a'..=b'f' {
                                allowed[b as usize] = true;
                            }
                            for b in b'A'..=b'F' {
                                allowed[b as usize] = true;
                            }
                        }
                    },
                    ObjPhase::ExpectColon { .. } => {
                        mark_ws(allowed);
                        allowed[b':' as usize] = true;
                    }
                }
            }
        }
    }

    fn mark_allowed_for_schema(&self, sid: SchemaId, allowed: &mut [bool; 256], depth: usize) {
        if depth > 16 {
            return;
        }
        match &self.schema.nodes[sid] {
            SchemaNode::Any => {
                allowed[b'{' as usize] = true;
                allowed[b'[' as usize] = true;
                allowed[b'"' as usize] = true;
                allowed[b't' as usize] = true;
                allowed[b'f' as usize] = true;
                allowed[b'n' as usize] = true;
                allowed[b'-' as usize] = true;
                for b in b'0'..=b'9' {
                    allowed[b as usize] = true;
                }
            }
            SchemaNode::Null => allowed[b'n' as usize] = true,
            SchemaNode::Bool => {
                allowed[b't' as usize] = true;
                allowed[b'f' as usize] = true;
            }
            SchemaNode::Integer | SchemaNode::Number => {
                allowed[b'-' as usize] = true;
                for b in b'0'..=b'9' {
                    allowed[b as usize] = true;
                }
            }
            SchemaNode::String { .. } => allowed[b'"' as usize] = true,
            SchemaNode::Literal(lit) => {
                if let Some(&b) = lit.first() {
                    allowed[b as usize] = true;
                }
            }
            SchemaNode::Array { .. } => allowed[b'[' as usize] = true,
            SchemaNode::Object(_) => allowed[b'{' as usize] = true,
            SchemaNode::Union(alts) => {
                for &sub in alts {
                    self.mark_allowed_for_schema(sub, allowed, depth + 1);
                }
            }
        }
    }

    /// Test whether `bytes` can be appended to the current state without violating the schema.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        let mut threads = self.threads.clone();
        for &b in bytes {
            threads = self.step_threads(&threads, b);
            if threads.is_empty() {
                return false;
            }
        }
        true
    }

    /// Advance the parser state by `bytes`. Returns `false` if rejected (leaving state unchanged).
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut threads = self.threads.clone();
        for &b in bytes {
            threads = self.step_threads(&threads, b);
            if threads.is_empty() {
                return false;
            }
        }
        self.threads = threads;
        true
    }

    fn step_threads(&self, threads: &[ParseThread], b: u8) -> Vec<ParseThread> {
        let mut next = Vec::with_capacity(threads.len());
        for th in threads {
            self.step_one_thread(th, b, &mut next);
            if next.len() >= MAX_PARSE_THREADS {
                break;
            }
        }
        // Deduplicate identical threads
        let mut dedup: Vec<ParseThread> = Vec::with_capacity(next.len());
        for th in next {
            if !dedup.contains(&th) {
                dedup.push(th);
            }
        }
        dedup
    }

    fn step_one_thread(&self, th: &ParseThread, b: u8, out: &mut Vec<ParseThread>) {
        if th.stack.len() > MAX_JSON_DEPTH {
            return;
        }
        let Some(top) = th.stack.last() else {
            if is_json_ws(b) && th.can_take_ws() {
                out.push(th.with_ws());
            }
            return;
        };

        match top {
            Frame::Value(sid) => {
                if is_json_ws(b) {
                    if th.can_take_ws() {
                        out.push(th.with_ws());
                    }
                    return;
                }
                let base_stack = &th.stack[..th.stack.len() - 1];
                self.start_value(base_stack, *sid, b, out, 0);
            }
            Frame::Literal { target, pos } => {
                if target.get(*pos) == Some(&b) {
                    let mut st = th.stack.clone();
                    if *pos + 1 == target.len() {
                        st.pop();
                    } else if let Some(Frame::Literal { pos: p, .. }) = st.last_mut() {
                        *p += 1;
                    }
                    out.push(ParseThread::with_stack(st));
                }
            }
            Frame::String {
                min_len,
                max_len,
                len,
                esc,
            } => {
                let mut st = th.stack.clone();
                match esc {
                    StrEsc::None => {
                        if b == b'"' {
                            if *len >= *min_len {
                                st.pop();
                                out.push(ParseThread::with_stack(st));
                            }
                        } else if b == b'\\' {
                            if max_len.is_none_or(|m| *len < m) {
                                if let Some(Frame::String { esc: e, .. }) = st.last_mut() {
                                    *e = StrEsc::Backslash;
                                }
                                out.push(ParseThread::with_stack(st));
                            }
                        } else if b >= 0x20 {
                            // Count UTF-8 leading bytes (non-continuation bytes) for character length
                            let is_char_start = (b & 0xC0) != 0x80;
                            let next_len = *len + usize::from(is_char_start);
                            if max_len.is_none_or(|m| next_len <= m) {
                                if let Some(Frame::String { len: l, .. }) = st.last_mut() {
                                    *l = next_len;
                                }
                                out.push(ParseThread::with_stack(st));
                            }
                        }
                    }
                    StrEsc::Backslash => {
                        if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                            if let Some(Frame::String { len: l, esc: e, .. }) = st.last_mut() {
                                *l += 1;
                                *e = StrEsc::None;
                            }
                            out.push(ParseThread::with_stack(st));
                        } else if b == b'u' {
                            if let Some(Frame::String { esc: e, .. }) = st.last_mut() {
                                *e = StrEsc::UnicodeHex(4);
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    StrEsc::UnicodeHex(rem) => {
                        if b.is_ascii_hexdigit() {
                            if let Some(Frame::String { len: l, esc: e, .. }) = st.last_mut() {
                                if *rem <= 1 {
                                    *l += 1;
                                    *e = StrEsc::None;
                                } else {
                                    *e = StrEsc::UnicodeHex(*rem - 1);
                                }
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                }
            }
            Frame::Number {
                integer_only,
                phase,
            } => {
                let next_phase = match (*phase, b) {
                    (NumPhase::AfterMinus, b'0') => Some(NumPhase::Zero),
                    (NumPhase::AfterMinus, b'1'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::IntDigits, b'0'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::Zero | NumPhase::IntDigits, b'.') if !*integer_only => {
                        Some(NumPhase::AfterDot)
                    }
                    (NumPhase::AfterDot | NumPhase::FracDigits, b'0'..=b'9') => {
                        Some(NumPhase::FracDigits)
                    }
                    (NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits, b'e' | b'E')
                        if !*integer_only =>
                    {
                        Some(NumPhase::AfterExp)
                    }
                    (NumPhase::AfterExp, b'+' | b'-') => Some(NumPhase::AfterExpSign),
                    (
                        NumPhase::AfterExp | NumPhase::AfterExpSign | NumPhase::ExpDigits,
                        b'0'..=b'9',
                    ) => Some(NumPhase::ExpDigits),
                    _ => None,
                };
                if let Some(np) = next_phase {
                    let mut st = th.stack.clone();
                    if let Some(Frame::Number { phase: p, .. }) = st.last_mut() {
                        *p = np;
                    }
                    out.push(ParseThread::with_stack(st));
                } else if phase.is_accepting() {
                    // Number finished; pop and feed `b` to parent frame
                    let parent = ParseThread::with_stack(th.stack[..th.stack.len() - 1].to_vec());
                    self.step_one_thread(&parent, b, out);
                }
            }
            Frame::Array {
                schema,
                count,
                phase,
            } => {
                if is_json_ws(b) {
                    if th.can_take_ws() {
                        out.push(th.with_ws());
                    }
                    return;
                }
                let SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                } = &self.schema.nodes[*schema]
                else {
                    return;
                };
                match phase {
                    ArrPhase::Start => {
                        if b == b']' {
                            if *count >= *min_items {
                                let mut st = th.stack.clone();
                                st.pop();
                                out.push(ParseThread::with_stack(st));
                            }
                        } else if max_items.is_none_or(|m| *count < m) {
                            let mut st = th.stack.clone();
                            if let Some(Frame::Array {
                                count: c,
                                phase: p,
                                ..
                            }) = st.last_mut()
                            {
                                *c += 1;
                                *p = ArrPhase::AfterElem;
                            }
                            self.start_value(&st, *items, b, out, 0);
                        }
                    }
                    ArrPhase::AfterElem => {
                        if b == b']' {
                            if *count >= *min_items {
                                let mut st = th.stack.clone();
                                st.pop();
                                out.push(ParseThread::with_stack(st));
                            }
                        } else if b == b',' && max_items.is_none_or(|m| *count < m) {
                            let mut st = th.stack.clone();
                            if let Some(Frame::Array { phase: p, .. }) = st.last_mut() {
                                *p = ArrPhase::ExpectElem;
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    ArrPhase::ExpectElem => {
                        let mut st = th.stack.clone();
                        if let Some(Frame::Array {
                            count: c,
                            phase: p,
                            ..
                        }) = st.last_mut()
                        {
                            *c += 1;
                            *p = ArrPhase::AfterElem;
                        }
                        self.start_value(&st, *items, b, out, 0);
                    }
                }
            }
            Frame::Object {
                schema,
                seen_mask,
                seen_overflow,
                seen_extra,
                phase,
            } => {
                let SchemaNode::Object(obj) = &self.schema.nodes[*schema] else {
                    return;
                };
                let all_req_seen = obj
                    .required_indices
                    .iter()
                    .all(|&idx| Frame::is_prop_seen(*seen_mask, seen_overflow, idx));
                let has_more_props = obj.additional.is_some()
                    || (0..obj.properties.len())
                        .any(|idx| !Frame::is_prop_seen(*seen_mask, seen_overflow, idx));

                match phase {
                    ObjPhase::Start => {
                        if is_json_ws(b) {
                            if th.can_take_ws() {
                                out.push(th.with_ws());
                            }
                        } else if b == b'}' && all_req_seen {
                            let mut st = th.stack.clone();
                            st.pop();
                            out.push(ParseThread::with_stack(st));
                        } else if b == b'"' && has_more_props {
                            let mut st = th.stack.clone();
                            let next_phase = if obj.additional.is_none() {
                                ObjPhase::KeyRestricted {
                                    pos: 1,
                                    prefix: vec![b'"'],
                                }
                            } else {
                                ObjPhase::KeyFree {
                                    buf: vec![b'"'],
                                    esc: StrEsc::None,
                                }
                            };
                            if let Some(Frame::Object { phase: p, .. }) = st.last_mut() {
                                *p = next_phase;
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    ObjPhase::AfterValue => {
                        if is_json_ws(b) {
                            if th.can_take_ws() {
                                out.push(th.with_ws());
                            }
                        } else if b == b'}' && all_req_seen {
                            let mut st = th.stack.clone();
                            st.pop();
                            out.push(ParseThread::with_stack(st));
                        } else if b == b',' && has_more_props {
                            let mut st = th.stack.clone();
                            if let Some(Frame::Object { phase: p, .. }) = st.last_mut() {
                                *p = ObjPhase::ExpectKey;
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    ObjPhase::ExpectKey => {
                        if is_json_ws(b) {
                            if th.can_take_ws() {
                                out.push(th.with_ws());
                            }
                        } else if b == b'"' {
                            let mut st = th.stack.clone();
                            let next_phase = if obj.additional.is_none() {
                                ObjPhase::KeyRestricted {
                                    pos: 1,
                                    prefix: vec![b'"'],
                                }
                            } else {
                                ObjPhase::KeyFree {
                                    buf: vec![b'"'],
                                    esc: StrEsc::None,
                                }
                            };
                            if let Some(Frame::Object { phase: p, .. }) = st.last_mut() {
                                *p = next_phase;
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    ObjPhase::KeyRestricted { pos, prefix } => {
                        let mut new_prefix = prefix.clone();
                        new_prefix.push(b);
                        let new_pos = *pos + 1;
                        let mut exact_match: Option<(usize, SchemaId)> = None;
                        let mut has_longer = false;

                        for (idx, (quoted, _, sub_id)) in obj.properties.iter().enumerate() {
                            if Frame::is_prop_seen(*seen_mask, seen_overflow, idx) {
                                continue;
                            }
                            if quoted.len() >= new_pos && quoted[..new_pos] == new_prefix[..] {
                                if quoted.len() == new_pos {
                                    exact_match = Some((idx, *sub_id));
                                } else {
                                    has_longer = true;
                                }
                            }
                        }

                        if let Some((idx, sub_id)) = exact_match {
                            let mut st = th.stack.clone();
                            if let Some(Frame::Object {
                                seen_mask: sm,
                                seen_overflow: so,
                                phase: p,
                                ..
                            }) = st.last_mut()
                            {
                                Frame::mark_prop_seen(sm, so, idx);
                                *p = ObjPhase::ExpectColon { val_schema: sub_id };
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                        if has_longer {
                            let mut st = th.stack.clone();
                            if let Some(Frame::Object { phase: p, .. }) = st.last_mut() {
                                *p = ObjPhase::KeyRestricted {
                                    pos: new_pos,
                                    prefix: new_prefix,
                                };
                            }
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                    ObjPhase::KeyFree { buf, esc } => {
                        let mut st = th.stack.clone();
                        match esc {
                            StrEsc::None => {
                                if b == b'"' {
                                    let mut full_key = buf.clone();
                                    full_key.push(b'"');
                                    // Match declared property or additionalProperties
                                    if let Some(idx) = obj
                                        .properties
                                        .iter()
                                        .position(|(q, _, _)| *q == full_key)
                                    {
                                        if Frame::is_prop_seen(*seen_mask, seen_overflow, idx) {
                                            return; // reject duplicate key
                                        }
                                        let sub_id = obj.properties[idx].2;
                                        if let Some(Frame::Object {
                                            seen_mask: sm,
                                            seen_overflow: so,
                                            phase: p,
                                            ..
                                        }) = st.last_mut()
                                        {
                                            Frame::mark_prop_seen(sm, so, idx);
                                            *p = ObjPhase::ExpectColon { val_schema: sub_id };
                                        }
                                        out.push(ParseThread::with_stack(st));
                                    } else if let Some(add_schema) = obj.additional {
                                        if seen_extra.contains(&full_key) {
                                            return; // reject duplicate key
                                        }
                                        if let Some(Frame::Object {
                                            seen_extra: se,
                                            phase: p,
                                            ..
                                        }) = st.last_mut()
                                        {
                                            se.push(full_key);
                                            *p = ObjPhase::ExpectColon {
                                                val_schema: add_schema,
                                            };
                                        }
                                        out.push(ParseThread::with_stack(st));
                                    }
                                } else if b == b'\\' {
                                    if let Some(Frame::Object {
                                        phase: ObjPhase::KeyFree { buf: kb, esc: e },
                                        ..
                                    }) = st.last_mut()
                                    {
                                        kb.push(b);
                                        *e = StrEsc::Backslash;
                                    }
                                    out.push(ParseThread::with_stack(st));
                                } else if b >= 0x20 {
                                    if let Some(Frame::Object {
                                        phase: ObjPhase::KeyFree { buf: kb, .. },
                                        ..
                                    }) = st.last_mut()
                                    {
                                        kb.push(b);
                                    }
                                    out.push(ParseThread::with_stack(st));
                                }
                            }
                            StrEsc::Backslash => {
                                if matches!(
                                    b,
                                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't'
                                ) {
                                    if let Some(Frame::Object {
                                        phase: ObjPhase::KeyFree { buf: kb, esc: e },
                                        ..
                                    }) = st.last_mut()
                                    {
                                        kb.push(b);
                                        *e = StrEsc::None;
                                    }
                                    out.push(ParseThread::with_stack(st));
                                } else if b == b'u' {
                                    if let Some(Frame::Object {
                                        phase: ObjPhase::KeyFree { buf: kb, esc: e },
                                        ..
                                    }) = st.last_mut()
                                    {
                                        kb.push(b);
                                        *e = StrEsc::UnicodeHex(4);
                                    }
                                    out.push(ParseThread::with_stack(st));
                                }
                            }
                            StrEsc::UnicodeHex(rem) => {
                                if b.is_ascii_hexdigit() {
                                    if let Some(Frame::Object {
                                        phase: ObjPhase::KeyFree { buf: kb, esc: e },
                                        ..
                                    }) = st.last_mut()
                                    {
                                        kb.push(b);
                                        *e = if *rem <= 1 {
                                            StrEsc::None
                                        } else {
                                            StrEsc::UnicodeHex(*rem - 1)
                                        };
                                    }
                                    out.push(ParseThread::with_stack(st));
                                }
                            }
                        }
                    }
                    ObjPhase::ExpectColon { val_schema } => {
                        if is_json_ws(b) {
                            if th.can_take_ws() {
                                out.push(th.with_ws());
                            }
                        } else if b == b':' {
                            let mut st = th.stack.clone();
                            let vs = *val_schema;
                            if let Some(Frame::Object { phase: p, .. }) = st.last_mut() {
                                *p = ObjPhase::AfterValue;
                            }
                            st.push(Frame::Value(vs));
                            out.push(ParseThread::with_stack(st));
                        }
                    }
                }
            }
        }
    }

    fn start_value(
        &self,
        base_stack: &[Frame],
        sid: SchemaId,
        b: u8,
        out: &mut Vec<ParseThread>,
        depth: usize,
    ) {
        if depth > 16 || out.len() >= MAX_PARSE_THREADS {
            return;
        }
        match &self.schema.nodes[sid] {
            SchemaNode::Any => match b {
                b'{' => {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::Object {
                        schema: self.schema.any_obj_id,
                        seen_mask: 0,
                        seen_overflow: Vec::new(),
                        seen_extra: Vec::new(),
                        phase: ObjPhase::Start,
                    });
                    out.push(ParseThread::with_stack(st));
                }
                b'[' => {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::Array {
                        schema: self.schema.any_arr_id,
                        count: 0,
                        phase: ArrPhase::Start,
                    });
                    out.push(ParseThread::with_stack(st));
                }
                b'"' => {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::String {
                        min_len: 0,
                        max_len: None,
                        len: 0,
                        esc: StrEsc::None,
                    });
                    out.push(ParseThread::with_stack(st));
                }
                b't' => push_literal(base_stack, b"true", out),
                b'f' => push_literal(base_stack, b"false", out),
                b'n' => push_literal(base_stack, b"null", out),
                b'-' | b'0'..=b'9' => push_number(base_stack, false, b, out),
                _ => {}
            },
            SchemaNode::Null => {
                if b == b'n' {
                    push_literal(base_stack, b"null", out);
                }
            }
            SchemaNode::Bool => {
                if b == b't' {
                    push_literal(base_stack, b"true", out);
                } else if b == b'f' {
                    push_literal(base_stack, b"false", out);
                }
            }
            SchemaNode::Integer => {
                if b == b'-' || b.is_ascii_digit() {
                    push_number(base_stack, true, b, out);
                }
            }
            SchemaNode::Number => {
                if b == b'-' || b.is_ascii_digit() {
                    push_number(base_stack, false, b, out);
                }
            }
            SchemaNode::String { min_len, max_len } => {
                if b == b'"' {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::String {
                        min_len: *min_len,
                        max_len: *max_len,
                        len: 0,
                        esc: StrEsc::None,
                    });
                    out.push(ParseThread::with_stack(st));
                }
            }
            SchemaNode::Literal(lit) => {
                if lit.first() == Some(&b) {
                    push_literal(base_stack, lit, out);
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::Array {
                        schema: sid,
                        count: 0,
                        phase: ArrPhase::Start,
                    });
                    out.push(ParseThread::with_stack(st));
                }
            }
            SchemaNode::Object(_) => {
                if b == b'{' {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::Object {
                        schema: sid,
                        seen_mask: 0,
                        seen_overflow: Vec::new(),
                        seen_extra: Vec::new(),
                        phase: ObjPhase::Start,
                    });
                    out.push(ParseThread::with_stack(st));
                }
            }
            SchemaNode::Union(alts) => {
                for &sub in alts {
                    self.start_value(base_stack, sub, b, out, depth + 1);
                }
            }
        }
    }
}

#[inline]
fn mark_ws(allowed: &mut [bool; 256]) {
    allowed[b' ' as usize] = true;
    allowed[b'\t' as usize] = true;
    allowed[b'\n' as usize] = true;
    allowed[b'\r' as usize] = true;
}

fn push_literal(base_stack: &[Frame], lit: &[u8], out: &mut Vec<ParseThread>) {
    let mut st = base_stack.to_vec();
    if lit.len() > 1 {
        st.push(Frame::Literal {
            target: lit.to_vec(),
            pos: 1,
        });
    }
    out.push(ParseThread::with_stack(st));
}

fn push_number(base_stack: &[Frame], integer_only: bool, b: u8, out: &mut Vec<ParseThread>) {
    let phase = match b {
        b'-' => NumPhase::AfterMinus,
        b'0' => NumPhase::Zero,
        b'1'..=b'9' => NumPhase::IntDigits,
        _ => return,
    };
    let mut st = base_stack.to_vec();
    st.push(Frame::Number {
        integer_only,
        phase,
    });
    out.push(ParseThread::with_stack(st));
}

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
        assert!(accepts_full(&schema, r#"{"a": 1, "b": [true, null, "hi"]}"#));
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
        assert!(accepts_full(&schema, r#"[{"id": 1}, {"id": 2, "tag": null}]"#));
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
            assert!(dec.is_token_allowed(tok_id), "token {tok_id} should be allowed");
            dec.accept_token(tok_id);
        }
        // Now complete -> <eos> (1) is allowed and wins!
        assert_eq!(dec.pick_greedy(&logits), 1);
    }
}

