use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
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
    special_first_byte: [bool; 256],
    special_ids: HashMap<u32, bool>,
    /// ID-keyed BPE merge table: `(left_id, right_id) -> (rank, merged_id)` for O(N log N) zero-alloc BPE.
    merges: HashMap<(u32, u32), (usize, u32)>,
    use_metaspace: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

fn build_special_first_byte(special_tokens: &[(String, u32)]) -> [bool; 256] {
    let mut table = [false; 256];
    for (tok, _) in special_tokens {
        if let Some(&b) = tok.as_bytes().first() {
            table[b as usize] = true;
        }
    }
    table
}

fn insert_bpe_merge(
    merges: &mut HashMap<(u32, u32), (usize, u32)>,
    token_to_id: &HashMap<String, u32>,
    a: &str,
    b: &str,
    rank: usize,
) {
    if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
        let mut combined = String::with_capacity(a.len() + b.len());
        combined.push_str(a);
        combined.push_str(b);
        if let Some(&id_ab) = token_to_id.get(&combined) {
            merges.entry((id_a, id_b)).or_insert((rank, id_ab));
        }
    }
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
        let special_first_byte = build_special_first_byte(&special_tokens);

        let mut merges = HashMap::new();
        if let Some(m_arr) = gguf
            .get_meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            merges.reserve(m_arr.len());
            for (rank, entry) in m_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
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
            special_first_byte,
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

        const MAX_VOCAB_ID: usize = 4 * 1024 * 1024;
        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                let id_usize = match item.get("id").and_then(|v| v.as_usize()) {
                    Some(id) => id,
                    None => continue,
                };
                if id_usize > MAX_VOCAB_ID {
                    return Err(Error::Tokenizer(format!(
                        "added token id {id_usize} exceeds max allowed {MAX_VOCAB_ID}"
                    )));
                }
                let id = id_usize as u32;
                let content = match item.get("content").and_then(|v| v.as_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                let is_special = item
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if id_usize > max_id {
                    max_id = id_usize;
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

        let special_first_byte = build_special_first_byte(&special_tokens);
        let mut merges = HashMap::new();
        if let Some(arr) = model.get("merges").and_then(|v| v.as_array()) {
            merges.reserve(arr.len());
            for (rank, entry) in arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            insert_bpe_merge(&mut merges, &token_to_id, a, b, rank);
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
            special_first_byte,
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
            if self.special_first_byte[rest.as_bytes()[0] as usize] {
                for (tok, id) in &self.special_tokens {
                    if !tok.is_empty() && rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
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
        const NONE: usize = usize::MAX;
        struct Node {
            start: usize,
            end: usize,
            id: Option<u32>,
            prev: usize,
            next: usize,
            alive: bool,
        }

        let mut nodes: Vec<Node> = Vec::with_capacity(text.len());
        let mut char_buf = [0u8; 4];
        for (byte_idx, ch) in text.char_indices() {
            let s = ch.encode_utf8(&mut char_buf);
            let id = self.token_to_id.get(s).copied();
            let idx = nodes.len();
            nodes.push(Node {
                start: byte_idx,
                end: byte_idx + ch.len_utf8(),
                id,
                prev: if idx == 0 { NONE } else { idx - 1 },
                next: idx + 1,
                alive: true,
            });
        }
        if nodes.is_empty() {
            return;
        }
        if let Some(last) = nodes.last_mut() {
            last.next = NONE;
        }

        // Min-heap of (rank, left_idx, right_idx); ties break by leftmost position.
        let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> =
            BinaryHeap::with_capacity(nodes.len());
        for i in 0..nodes.len() - 1 {
            if let (Some(l_id), Some(r_id)) = (nodes[i].id, nodes[i + 1].id) {
                if let Some(&(rank, _)) = self.merges.get(&(l_id, r_id)) {
                    heap.push(Reverse((rank, i, i + 1)));
                }
            }
        }

        while let Some(Reverse((rank, l, r))) = heap.pop() {
            if !nodes[l].alive || !nodes[r].alive || nodes[l].next != r {
                continue;
            }
            let (Some(l_id), Some(r_id)) = (nodes[l].id, nodes[r].id) else {
                continue;
            };
            let Some(&(cur_rank, merged_id)) = self.merges.get(&(l_id, r_id)) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            // Merge `r` into `l`.
            let r_next = nodes[r].next;
            nodes[l].id = Some(merged_id);
            nodes[l].end = nodes[r].end;
            nodes[l].next = r_next;
            nodes[r].alive = false;
            if r_next != NONE {
                nodes[r_next].prev = l;
            }

            let l_prev = nodes[l].prev;
            if l_prev != NONE {
                if let Some(p_id) = nodes[l_prev].id {
                    if let Some(&(prank, _)) = self.merges.get(&(p_id, merged_id)) {
                        heap.push(Reverse((prank, l_prev, l)));
                    }
                }
            }
            if r_next != NONE {
                if let Some(n_id) = nodes[r_next].id {
                    if let Some(&(nrank, _)) = self.merges.get(&(merged_id, n_id)) {
                        heap.push(Reverse((nrank, l, r_next)));
                    }
                }
            }
        }

        let bytes = text.as_bytes();
        let mut cur = 0usize;
        while cur != NONE {
            let node = &nodes[cur];
            if let Some(id) = node.id {
                out.push(id);
            } else {
                self.encode_bytes_fallback(&bytes[node.start..node.end], out);
            }
            cur = node.next;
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

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.get(&id).copied().unwrap_or(false)
    }

    pub fn raw_token_str(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.append_token_bytes(id, true, &mut out);
        out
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
    prompt.push_str("<|turn>model\n");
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

    #[test]
    fn bpe_heap_respects_merge_ranks_and_leftmost_tie_breaking() {
        let json = r#"{
            "model": {
                "vocab": {
                    "<pad>": 0,
                    "a": 1,
                    "b": 2,
                    "c": 3,
                    "ab": 4,
                    "bc": 5,
                    "abc": 6,
                    "aa": 7
                },
                "merges": [
                    "a a",
                    "b c",
                    "a b",
                    "a bc"
                ]
            },
            "added_tokens": []
        }"#;
        let tok = Tokenizer::from_json_str(json, 0, vec![], 0).unwrap();
        // "abc" merges "b"+"c" (rank 1) before "a"+"b" (rank 2), then "a"+"bc" -> "abc" (6)
        assert_eq!(tok.encode("abc", false), vec![6]);
        // "aaa" has two rank-0 "a"+"a" pairs; leftmost tie-breaking merges indices (0,1) -> [7, 1]
        assert_eq!(tok.encode("aaa", false), vec![7, 1]);
    }

    #[test]
    fn rejects_added_token_id_exceeding_max_vocab_id_without_u32_truncation() {
        let json = r#"{
            "model": {
                "vocab": { "<pad>": 0, "a": 1 },
                "merges": []
            },
            "added_tokens": [
                { "id": 4294967296, "content": "<overflow>", "special": true }
            ]
        }"#;
        let err = Tokenizer::from_json_str(json, 0, vec![], 0).unwrap_err();
        assert!(err.to_string().contains("exceeds max allowed"));
    }
}
