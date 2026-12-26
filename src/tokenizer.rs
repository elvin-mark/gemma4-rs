use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::json::JsonValue;

/// Pure-Rust HuggingFace `tokenizer.json` tokenizer (BPE + Unigram + Metaspace + special tokens).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashMap<u32, bool>,
    merges: HashMap<(String, String), usize>,
    use_metaspace: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

impl Tokenizer {
    pub fn from_dir(dir: &Path, bos_id: u32, eos_ids: Vec<u32>, pad_id: u32) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        if !path.exists() {
            return Err(Error::Tokenizer(format!(
                "tokenizer.json not found in {}",
                dir.display()
            )));
        }
        let text = std::fs::read_to_string(&path)?;
        Self::from_json_str(&text, bos_id, eos_ids, pad_id)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens_arr = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Tokenizer("missing tokenizer.ggml.tokens in GGUF".into()))?;
        let types_arr = gguf
            .get_meta("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());

        let mut id_to_token = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();

        for (idx, val) in tokens_arr.iter().enumerate() {
            let tok = val.as_str().unwrap_or("").to_string();
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_ctrl = types_arr
                .and_then(|a| a.get(idx))
                .and_then(|v| v.as_usize())
                .map(|t| t == 3 || t == 4)
                .unwrap_or(false);
            if is_ctrl && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
                special_ids.insert(id, true);
            }
            id_to_token.push(tok);
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::new();
        if let Some(m_arr) = gguf
            .get_meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            for (rank, entry) in m_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(2) as u32;
        let eos_token_id = gguf
            .get_meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(1) as u32;
        let pad_token_id = gguf
            .get_meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u32;

        let mut eos_token_ids = vec![eos_token_id];
        for stop_tok in ["<turn|>", "<end_of_turn>"] {
            if let Some(&id) = token_to_id.get(stop_tok) {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        let use_metaspace = token_to_id.keys().any(|k| k.starts_with('▁'));

        Ok(Self {
            id_to_token,
            token_to_id,
            special_tokens,
            special_ids,
            merges,
            use_metaspace,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
        })
    }

    pub fn from_json_str(text: &str, bos_id: u32, eos_ids: Vec<u32>, pad_id: u32) -> Result<Self> {
        let root = JsonValue::parse(text)?;
        let model = root
            .get("model")
            .ok_or_else(|| Error::Tokenizer("missing 'model' in tokenizer.json".into()))?;

        let mut token_to_id: HashMap<String, u32> = HashMap::new();
        let mut max_id: usize = 0;

        // Vocab can be Object (BPE/WordPiece) or Array of [token, score] (Unigram).
        if let Some(vocab) = model.get("vocab") {
            if let Some(obj) = vocab.as_object() {
                for (tok, id_val) in obj {
                    if let Some(id) = id_val.as_usize() {
                        token_to_id.insert(tok.clone(), id as u32);
                        if id > max_id {
                            max_id = id;
                        }
                    }
                }
            } else if let Some(arr) = vocab.as_array() {
                for (id, entry) in arr.iter().enumerate() {
                    if let Some(pair) = entry.as_array() {
                        if let Some(tok) = pair.first().and_then(|v| v.as_str()) {
                            token_to_id.insert(tok.to_string(), id as u32);
                            if id > max_id {
                                max_id = id;
                            }
                        }
                    }
                }
            }
        }

        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                let id = match item.get("id").and_then(|v| v.as_usize()) {
                    Some(id) => id as u32,
                    None => continue,
                };
                let content = match item.get("content").and_then(|v| v.as_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                let is_special = item
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if id as usize > max_id {
                    max_id = id as usize;
                }
                token_to_id.insert(content.clone(), id);
                special_tokens.push((content, id));
                if is_special {
                    special_ids.insert(id, true);
                }
            }
        }
        // Longest special tokens first for greedy splitting.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        const MAX_VOCAB_ID: usize = 4 * 1024 * 1024;
        if max_id > MAX_VOCAB_ID {
            return Err(Error::Tokenizer(format!(
                "tokenizer max token id {max_id} exceeds limit of {MAX_VOCAB_ID}"
            )));
        }
        let mut id_to_token = if token_to_id.is_empty() {
            Vec::new()
        } else {
            vec![String::new(); max_id + 1]
        };
        for (tok, &id) in &token_to_id {
            id_to_token[id as usize] = tok.clone();
        }

        let mut merges = HashMap::new();
        if let Some(arr) = model.get("merges").and_then(|v| v.as_array()) {
            for (rank, entry) in arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        // Detect SentencePiece metaspace convention (`▁` = U+2581).
        let use_metaspace = token_to_id.keys().any(|k| k.starts_with('▁'));

        Ok(Self {
            id_to_token,
            token_to_id,
            special_tokens,
            special_ids,
            merges,
            use_metaspace,
            bos_token_id: bos_id,
            eos_token_ids: eos_ids,
            pad_token_id: pad_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_token_id);
        }
        if text.is_empty() {
            return ids;
        }

        // Split on special tokens first.
        let mut pos = 0;
        let mut plain_start = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched = None;
            for (tok, id) in &self.special_tokens {
                if !tok.is_empty() && rest.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut ids);
                }
                ids.push(id);
                pos += len;
                plain_start = pos;
            } else {
                let ch = rest.chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut ids);
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = if self.use_metaspace {
            text.replace(' ', "▁")
        } else {
            text.to_string()
        };

        if !self.merges.is_empty() {
            self.encode_bpe(&normalized, out);
        } else {
            self.encode_greedy(&normalized, out);
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        if symbols.is_empty() {
            return;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(i) => {
                    let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                    symbols[i] = merged;
                    symbols.remove(i + 1);
                }
                None => break,
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                self.encode_bytes_fallback(sym.as_bytes(), out);
            }
        }
    }

    fn encode_greedy(&self, text: &str, out: &mut Vec<u32>) {
        let mut i = 0;
        while i < text.len() {
            let rest = &text[i..];
            let mut best_len = 0usize;
            let mut best_id = None;
            // Check prefixes up to 64 bytes
            let mut end = 0;
            for ch in rest.chars() {
                end += ch.len_utf8();
                if end > 64 {
                    break;
                }
                if let Some(&id) = self.token_to_id.get(&rest[..end]) {
                    best_len = end;
                    best_id = Some(id);
                }
            }
            if let Some(id) = best_id {
                out.push(id);
                i += best_len;
            } else {
                let ch = rest.chars().next().unwrap();
                self.encode_bytes_fallback(ch.encode_utf8(&mut [0u8; 4]).as_bytes(), out);
                i += ch.len_utf8();
            }
        }
    }

    fn encode_bytes_fallback(&self, bytes: &[u8], out: &mut Vec<u32>) {
        for &b in bytes {
            let hex = format!("<0x{b:02X}>");
            if let Some(&id) = self.token_to_id.get(&hex) {
                out.push(id);
            } else if let Some(&id) = self.token_to_id.get("<unk>") {
                out.push(id);
            } else {
                out.push(self.pad_token_id);
            }
        }
    }

    /// Create a stateful incremental decoder that buffers incomplete multi-byte UTF-8
    /// `<0xXX>` byte-fallback sequences across streaming tokens.
    pub fn stream_decoder(&self, skip_special: bool) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            skip_special,
            pending: Vec::new(),
        }
    }

    fn append_token_bytes(&self, id: u32, skip_special: bool, dst: &mut Vec<u8>) {
        if skip_special && self.special_ids.get(&id).copied().unwrap_or(false) {
            return;
        }
        if let Some(tok) = self.id_to_token.get(id as usize) {
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    dst.push(b);
                    return;
                }
            }
            if self.use_metaspace {
                dst.extend_from_slice(tok.replace('▁', " ").as_bytes());
            } else {
                dst.extend_from_slice(tok.as_bytes());
            }
        }
    }

    pub fn decode_token(&self, id: u32, skip_special: bool) -> String {
        let mut raw_bytes = Vec::new();
        self.append_token_bytes(id, skip_special, &mut raw_bytes);
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            self.append_token_bytes(id, skip_special, &mut raw_bytes);
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

/// Stateful incremental token decoder for UTF-8-safe streaming of `<0xXX>` byte-fallback tokens.
pub struct StreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    pending: Vec<u8>,
}

impl StreamDecoder<'_> {
    pub fn push(&mut self, id: u32) -> String {
        self.tokenizer
            .append_token_bytes(id, self.skip_special, &mut self.pending);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        // SAFETY: `from_utf8` guarantees `..valid_len` is valid UTF-8.
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_len])
                        });
                        self.pending.drain(..valid_len);
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            // Incomplete multi-byte UTF-8 sequence; wait for the next token.
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Format a list of `(role, content)` turns into the official Gemma 4 instruction prompt.
pub fn format_chat_prompt(messages: &[(String, String)]) -> String {
    let mut prompt = String::new();
    for (role, content) in messages {
        let gemma_role = match role.as_str() {
            "assistant" | "model" => "model",
            "system" => "system",
            _ => "user",
        };
        prompt.push_str(&format!("<|turn>{gemma_role}\n{content}<turn|>\n"));
    }
    prompt.push_str("<|turn>model\n<|channel>thought\n<channel|>");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_decoder_handles_multibyte_utf8_byte_fallback_tokens() {
        // Minimal tokenizer.json with <0xXX> byte fallback tokens for "é" (C3 A9) and "😀" (F0 9F 98 80)
        let json = r#"{
            "model": {
                "vocab": {
                    "<pad>": 0,
                    "▁hi": 1,
                    "<0xC3>": 2,
                    "<0xA9>": 3,
                    "<0xF0>": 4,
                    "<0x9F>": 5,
                    "<0x98>": 6,
                    "<0x80>": 7
                },
                "merges": []
            },
            "added_tokens": []
        }"#;
        let tok = Tokenizer::from_json_str(json, 0, vec![], 0).unwrap();
        let ids = [1u32, 2, 3, 4, 5, 6, 7];

        let mut sd = tok.stream_decoder(true);
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&sd.push(id));
        }
        streamed.push_str(&sd.finish());

        assert_eq!(streamed, " hié😀");
        assert_eq!(streamed, tok.decode(&ids, true));
    }
}
