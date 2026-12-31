use std::collections::BTreeMap;
use std::fmt;

use crate::error::{Error, Result};

/// Lightweight, zero-dependency JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn parse(input: &str) -> Result<Self> {
        let mut p = Parser::new(input.as_bytes());
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(Error::Json(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            JsonValue::Number(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => {
                Some(*n as usize)
            }
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => write_escaped_str(s, out),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_to(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

pub fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_JSON_DEPTH: usize = 128;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(Error::Json(format!(
                "unexpected byte '{}' at {}",
                c as char, self.pos
            ))),
            None => Err(Error::Json("unexpected EOF".into())),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(Error::Json(format!("invalid literal at byte {}", self.pos)))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(Error::Json("expected digit after decimal point".into()));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(Error::Json("expected digit in exponent".into()));
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::Json("invalid UTF-8 in number".into()))?;
        let n: f64 = s
            .parse()
            .map_err(|_| Error::Json(format!("invalid number '{s}'")))?;
        if !n.is_finite() {
            return Err(Error::Json(format!("number out of range '{s}'")));
        }
        Ok(JsonValue::Number(n))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(Error::Json("truncated \\u escape".into()));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| Error::Json("invalid UTF-8 in \\u escape".into()))?;
        let v = u16::from_str_radix(s, 16)
            .map_err(|_| Error::Json(format!("invalid hex escape '\\u{s}'")))?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(Error::Json(format!("expected '\"' at {}", self.pos)));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(Error::Json(format!(
                    "unescaped control character 0x{b:02x} in string"
                )));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(Error::Json("unterminated escape".into()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    if let Some(c) = char::from_u32(cp) {
                                        out.push(c);
                                        continue;
                                    }
                                }
                            }
                            return Err(Error::Json("invalid UTF-16 surrogate pair".into()));
                        }
                        if let Some(c) = char::from_u32(code as u32) {
                            out.push(c);
                        } else {
                            return Err(Error::Json("invalid unicode code point".into()));
                        }
                    }
                    other => {
                        return Err(Error::Json(format!("invalid escape '\\{}'", other as char)))
                    }
                }
            } else {
                // Copy UTF-8 chunk directly up to next quote or backslash
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                    && self.bytes[self.pos] >= 0x20
                {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| Error::Json("invalid UTF-8 in string".into()))?;
                out.push_str(s);
            }
        }
        Err(Error::Json("unterminated string".into()))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(Error::Json(format!(
                "JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}"
            )));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut arr = Vec::new();
        let res = (|| {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(arr));
            }
            loop {
                arr.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonValue::Array(arr));
                    }
                    _ => return Err(Error::Json(format!("expected ',' or ']' at {}", self.pos))),
                }
            }
        })();
        self.depth -= 1;
        res
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(Error::Json(format!(
                "JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}"
            )));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        let res = (|| {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(Error::Json(format!("expected ':' at {}", self.pos)));
                }
                self.pos += 1;
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonValue::Object(map));
                    }
                    _ => return Err(Error::Json(format!("expected ',' or '}}' at {}", self.pos))),
                }
            }
        })();
        self.depth -= 1;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_complex_json() {
        let raw = r#"{"a":1,"b":true,"c":null,"d":[1.5,"hi\n\"there\"","\u2581hello"],"e":{}}"#;
        let v = JsonValue::parse(raw).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64(), Some(1));
        assert_eq!(v.get("b").unwrap().as_bool(), Some(true));
        assert!(v.get("c").unwrap().is_null());
        assert_eq!(
            v.get("d").unwrap().as_array().unwrap()[2].as_str(),
            Some("▁hello")
        );
        let reparsed = JsonValue::parse(&v.to_json_string()).unwrap();
        assert_eq!(v, reparsed);
    }

    #[test]
    fn rejects_excessive_nesting_depth() {
        let deep = format!("{}{}", "[".repeat(256), "]".repeat(256));
        assert!(JsonValue::parse(&deep).is_err());
    }

    #[test]
    fn rejects_malformed_json_and_fuzz_mutations_never_panic() {
        for bad in [
            "",
            "   ",
            "\"unterminated",
            "\"bad\\qescape\"",
            "\"bad\\u123\"",
            "\"bad\\uZZZZ\"",
            "\"lone\\uD800surrogate\"",
            "{",
            "[",
            "[1,]",
            "{\"a\":1,}",
            "{123:4}",
            "123 456",
            "truefalse",
            "nul",
            "1.",
            "1e",
            "1e500",
            "-1e500",
            "-",
            "\"raw\nnewline\"",
        ] {
            assert!(JsonValue::parse(bad).is_err(), "expected Err for {bad:?}");
        }
        assert_eq!(JsonValue::Number(f64::INFINITY).as_usize(), None);
        assert_eq!(JsonValue::Number(f64::INFINITY).as_i64(), None);
        assert_eq!(JsonValue::Number(1.9).as_usize(), None);
        assert_eq!(JsonValue::Number(42.0).as_usize(), Some(42));

        // Deterministic prefix truncations and byte mutations must never panic.
        let seed_doc = br#"{"a":123.45e-2,"b":[true,false,null,"\u0041\n\t"],"c":{"k":"v"}}"#;
        for cut in 0..seed_doc.len() {
            if let Ok(s) = std::str::from_utf8(&seed_doc[..cut]) {
                let _ = JsonValue::parse(s);
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200 {
            let mut mutated = seed_doc.to_vec();
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = (rng as usize) % mutated.len();
            mutated[idx] ^= ((rng >> 32) as u8).max(1);
            if let Ok(s) = std::str::from_utf8(&mutated) {
                let _ = JsonValue::parse(s);
            }
        }
    }
}
