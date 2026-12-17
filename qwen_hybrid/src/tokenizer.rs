use fancy_regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

struct AddedToken {
    content: String,
    id: u32,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    added_ids: HashSet<u32>,
    merges: HashMap<(String, String), usize>,
    added: Vec<AddedToken>,
    pretokenizer: Regex,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("reading tokenizer {}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&source).map_err(|e| e.to_string())?;
        let model = root
            .get("model")
            .ok_or_else(|| "tokenizer has no model".to_string())?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            return Err("only byte-level BPE tokenizers are supported".into());
        }

        let vocab = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer model has no vocab object".to_string())?
            .iter()
            .map(|(token, id)| {
                let id = id
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| format!("invalid token id for {token:?}"))?;
                Ok((token.clone(), id))
            })
            .collect::<Result<HashMap<_, _>, String>>()?;

        let merges = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| "tokenizer model has no merges".to_string())?
            .iter()
            .enumerate()
            .map(|(rank, merge)| {
                let (left, right) = if let Some(text) = merge.as_str() {
                    text.split_once(' ')
                        .map(|(a, b)| (a.to_string(), b.to_string()))
                        .ok_or_else(|| format!("invalid merge at rank {rank}"))?
                } else if let Some(pair) = merge.as_array().filter(|pair| pair.len() == 2) {
                    let left = pair[0]
                        .as_str()
                        .ok_or_else(|| format!("invalid merge at rank {rank}"))?;
                    let right = pair[1]
                        .as_str()
                        .ok_or_else(|| format!("invalid merge at rank {rank}"))?;
                    (left.to_string(), right.to_string())
                } else {
                    return Err(format!("invalid merge at rank {rank}"));
                };
                Ok(((left, right), rank))
            })
            .collect::<Result<HashMap<_, _>, String>>()?;

        let added = root
            .get("added_tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| "tokenizer has no added_tokens".to_string())?
            .iter()
            .map(|token| {
                let content = token
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "added token has no content".to_string())?;
                let id = token
                    .get("id")
                    .and_then(Value::as_u64)
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| format!("invalid id for added token {content:?}"))?;
                Ok(AddedToken {
                    content: content.to_string(),
                    id,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut id_to_token = HashMap::with_capacity(vocab.len() + added.len());
        for (token, &id) in &vocab {
            if id_to_token.insert(id, token.clone()).is_some() {
                return Err(format!("tokenizer has duplicate id {id}"));
            }
        }
        let mut added_ids = HashSet::with_capacity(added.len());
        for token in &added {
            if id_to_token
                .get(&token.id)
                .is_some_and(|existing| existing != &token.content)
            {
                return Err(format!("tokenizer has conflicting token id {}", token.id));
            }
            id_to_token.insert(token.id, token.content.clone());
            added_ids.insert(token.id);
        }

        let pattern = root
            .get("pre_tokenizer")
            .and_then(|value| value.get("pretokenizers"))
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .and_then(|value| value.get("pattern"))
            .and_then(|value| value.get("Regex"))
            .and_then(Value::as_str)
            .ok_or_else(|| "tokenizer has no regex pre-tokenizer".to_string())?;
        let pretokenizer = Regex::new(pattern).map_err(|e| e.to_string())?;

        Ok(Self {
            vocab,
            id_to_token,
            added_ids,
            merges,
            added,
            pretokenizer,
        })
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut output = String::new();
        let mut bytes = Vec::new();
        for id in ids {
            let token = self
                .id_to_token
                .get(id)
                .ok_or_else(|| format!("tokenizer has no token id {id}"))?;
            if self.added_ids.contains(id) {
                output.push_str(
                    std::str::from_utf8(&bytes)
                        .map_err(|e| format!("decoded bytes are invalid UTF-8: {e}"))?,
                );
                bytes.clear();
                output.push_str(token);
            } else {
                for character in token.chars() {
                    bytes.push(
                        unicode_to_byte(character).ok_or_else(|| {
                            format!("token id {id} contains an invalid byte symbol")
                        })?,
                    );
                }
            }
        }
        output.push_str(
            std::str::from_utf8(&bytes)
                .map_err(|e| format!("decoded bytes are invalid UTF-8: {e}"))?,
        );
        Ok(output)
    }

    pub fn encode(&self, input: &str) -> Result<Vec<u32>, String> {
        let _timer = crate::profile::span(crate::profile::Category::Tokenization);
        let normalized = input.nfc().collect::<String>();
        let mut ids = Vec::new();
        let mut piece_start = 0;
        let mut pos = 0;

        while pos < normalized.len() {
            let found = self
                .added
                .iter()
                .filter(|token| normalized[pos..].starts_with(&token.content))
                .max_by_key(|token| token.content.len());
            if let Some(token) = found {
                self.encode_plain(&normalized[piece_start..pos], &mut ids)?;
                ids.push(token.id);
                pos += token.content.len();
                piece_start = pos;
            } else {
                pos += normalized[pos..]
                    .chars()
                    .next()
                    .expect("position is a UTF-8 boundary")
                    .len_utf8();
            }
        }
        self.encode_plain(&normalized[piece_start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        let mut cursor = 0;
        for found in self.pretokenizer.find_iter(text) {
            let found = found.map_err(|e| e.to_string())?;
            if found.start() > cursor {
                self.encode_piece(&text[cursor..found.start()], ids)?;
            }
            self.encode_piece(&text[found.start()..found.end()], ids)?;
            cursor = found.end();
        }
        if cursor < text.len() {
            self.encode_piece(&text[cursor..], ids)?;
        }
        Ok(())
    }

    fn encode_piece(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        let mut symbols = Vec::new();
        for byte in text.as_bytes() {
            symbols.push(byte_to_unicode(*byte).to_string());
        }

        loop {
            let best = symbols
                .windows(2)
                .filter_map(|pair| {
                    self.merges
                        .get(&(pair[0].clone(), pair[1].clone()))
                        .copied()
                })
                .min();
            let Some(best_rank) = best else { break };

            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len()
                    && self
                        .merges
                        .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        == Some(&best_rank)
                {
                    merged.push(format!("{}{}", symbols[i], symbols[i + 1]));
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
        }

        for symbol in symbols {
            let id = self
                .vocab
                .get(&symbol)
                .ok_or_else(|| format!("tokenizer vocabulary is missing {symbol:?}"))?;
            ids.push(*id);
        }
        Ok(())
    }
}

fn unicode_to_byte(character: char) -> Option<u8> {
    let code = character as u32;
    match code {
        33..=126 | 161..=172 | 174..=255 => u8::try_from(code).ok(),
        256..=288 => u8::try_from(code - 256).ok(),
        289..=322 => u8::try_from(code - 162).ok(),
        323 => Some(173),
        _ => None,
    }
}

fn byte_to_unicode(byte: u8) -> char {
    if (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte) {
        return char::from(byte);
    }
    let mut skipped = 0u32;
    for value in 0..byte {
        if !((33..=126).contains(&value)
            || (161..=172).contains(&value)
            || (174..=255).contains(&value))
        {
            skipped += 1;
        }
    }
    char::from_u32(256 + skipped).expect("byte alphabet is valid Unicode")
}
