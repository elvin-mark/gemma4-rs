//! Incremental byte-level JSON Schema state machine (`JsonParserState`).

use super::schema::{CompiledSchema, SchemaId, SchemaNode};
use super::{MAX_JSON_DEPTH, MAX_PARSE_THREADS};

// ============================================================================
// Incremental Byte-Level JSON Schema State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StrEsc {
    None,
    Backslash,
    /// Expecting `rem` hex digits (`1..=4`) after `\u`.
    UnicodeHex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NumPhase {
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
    pub(super) fn is_accepting(self) -> bool {
        matches!(
            self,
            NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArrPhase {
    /// Right after `[`
    Start,
    /// After an element (expecting `,` or `]`)
    AfterElem,
    /// After `,` (must see another element)
    ExpectElem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ObjPhase {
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
pub(super) enum Frame {
    Value(SchemaId),
    Literal {
        target: Vec<u8>,
        pos: usize,
    },
    Enum {
        schema: SchemaId,
        active: Vec<u32>,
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
    pub(super) fn is_prop_seen(seen_mask: u64, seen_overflow: &[usize], idx: usize) -> bool {
        if idx < 64 {
            (seen_mask & (1u64 << idx)) != 0
        } else {
            seen_overflow.contains(&idx)
        }
    }

    pub(super) fn mark_prop_seen(seen_mask: &mut u64, seen_overflow: &mut Vec<usize>, idx: usize) {
        if idx < 64 {
            *seen_mask |= 1u64 << idx;
        } else if !seen_overflow.contains(&idx) {
            seen_overflow.push(idx);
        }
    }
}

/// Maximum consecutive whitespace bytes allowed in JSON output (prevents whitespace loops).
pub(super) const MAX_CONSECUTIVE_WS: u8 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ParseThread {
    stack: Vec<Frame>,
    /// Number of consecutive JSON whitespace bytes consumed immediately before this point.
    ws_run: u8,
    /// True once at least one non-whitespace JSON byte has been consumed.
    started: bool,
}

impl ParseThread {
    pub(super) fn is_complete(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number { phase, .. }] => phase.is_accepting(),
            _ => false,
        }
    }

    #[inline]
    pub(super) fn can_take_ws(&self) -> bool {
        let limit = if self.started { MAX_CONSECUTIVE_WS } else { 1 };
        self.ws_run < limit
    }

    #[inline]
    pub(super) fn with_ws(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            ws_run: self.ws_run.saturating_add(1),
            started: self.started,
        }
    }

    #[inline]
    pub(super) fn with_stack(stack: Vec<Frame>) -> Self {
        Self {
            stack,
            ws_run: 0,
            started: true,
        }
    }
}

#[inline]
pub(super) fn is_json_ws(b: u8) -> bool {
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

    pub(super) fn mark_allowed_for_thread(&self, th: &ParseThread, allowed: &mut [bool; 256]) {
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
            Frame::Enum {
                schema,
                active,
                pos,
            } => {
                if let SchemaNode::Enum(lits) = &self.schema.nodes[*schema] {
                    for &idx in active {
                        if let Some(&b) = lits[idx as usize].get(*pos) {
                            allowed[b as usize] = true;
                        }
                    }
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
                    } else {
                        // At maxLength, still allow UTF-8 continuation bytes so a multi-byte
                        // character split across byte-level tokens can complete cleanly.
                        for b in 0x80u8..=0xBF {
                            allowed[b as usize] = true;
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

    pub(super) fn mark_allowed_for_schema(
        &self,
        sid: SchemaId,
        allowed: &mut [bool; 256],
        depth: usize,
    ) {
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
            SchemaNode::Enum(lits) => {
                for lit in lits {
                    if let Some(&b) = lit.first() {
                        allowed[b as usize] = true;
                    }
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

    pub(super) fn step_threads(&self, threads: &[ParseThread], b: u8) -> Vec<ParseThread> {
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

    pub(super) fn step_one_thread(&self, th: &ParseThread, b: u8, out: &mut Vec<ParseThread>) {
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
            Frame::Enum {
                schema,
                active,
                pos,
            } => {
                if let SchemaNode::Enum(lits) = &self.schema.nodes[*schema] {
                    let mut completed = false;
                    let mut next_active = Vec::new();
                    for &idx in active {
                        let lit = &lits[idx as usize];
                        if lit.get(*pos) == Some(&b) {
                            if *pos + 1 == lit.len() {
                                completed = true;
                            } else {
                                next_active.push(idx);
                            }
                        }
                    }
                    if completed {
                        let mut st = th.stack.clone();
                        st.pop();
                        out.push(ParseThread::with_stack(st));
                    }
                    if !next_active.is_empty() {
                        let mut st = th.stack.clone();
                        if let Some(Frame::Enum {
                            active: a, pos: p, ..
                        }) = st.last_mut()
                        {
                            *a = next_active;
                            *p += 1;
                        }
                        out.push(ParseThread::with_stack(st));
                    }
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
                                count: c, phase: p, ..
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
                            count: c, phase: p, ..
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
                                    if let Some(idx) =
                                        obj.properties.iter().position(|(q, _, _)| *q == full_key)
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

    pub(super) fn start_value(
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
            SchemaNode::Enum(lits) => {
                let mut completed = false;
                let mut active = Vec::new();
                for (idx, lit) in lits.iter().enumerate() {
                    if lit.first() == Some(&b) {
                        if lit.len() == 1 {
                            completed = true;
                        } else {
                            active.push(idx as u32);
                        }
                    }
                }
                if completed {
                    out.push(ParseThread::with_stack(base_stack.to_vec()));
                }
                if !active.is_empty() {
                    let mut st = base_stack.to_vec();
                    st.push(Frame::Enum {
                        schema: sid,
                        active,
                        pos: 1,
                    });
                    out.push(ParseThread::with_stack(st));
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
pub(super) fn mark_ws(allowed: &mut [bool; 256]) {
    allowed[b' ' as usize] = true;
    allowed[b'\t' as usize] = true;
    allowed[b'\n' as usize] = true;
    allowed[b'\r' as usize] = true;
}

pub(super) fn push_literal(base_stack: &[Frame], lit: &[u8], out: &mut Vec<ParseThread>) {
    let mut st = base_stack.to_vec();
    if lit.len() > 1 {
        st.push(Frame::Literal {
            target: lit.to_vec(),
            pos: 1,
        });
    }
    out.push(ParseThread::with_stack(st));
}

pub(super) fn push_number(
    base_stack: &[Frame],
    integer_only: bool,
    b: u8,
    out: &mut Vec<ParseThread>,
) {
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
