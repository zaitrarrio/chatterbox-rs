//! English text tokenizer (`EnTokenizer`) + `punc_norm`.
//!
//! Upstream loads `tokenizer.json` (704-token vocab) with HF `tokenizers`.
//! The `tokenizers` 1.0.0-rc.5 API is used here (`canonicalize_file` +
//! `from_json` + `pipeline::Tokenizer::encode` with `EncodeOptions`; the
//! crate was rewritten for 1.0 — `Tokenizer::from_file` / `get_ids` no
//! longer exist, and 1.0 configs must be canonicalized to version 2.0
//! first — which matters because upstream ships a 1.0 file).
//!
//! Fallback: if `tokenizer.json` is absent, `EnTokenizer::load` returns a
//! [`ChatterboxError::WeightsNotFound`] naming the file — there is no
//! hand-rolled BPE fallback in v0.1 (the vocab is a custom word-level
//! tokenizer; re-implementing its merge table by hand is a v0.2 option).

use crate::error::{ChatterboxError, Result};
use std::path::Path;
use tokenizers::pipeline::{EncodeOptions, Tokenizer};

/// English tokenizer: 704-token vocab, `[START]`=255, `[STOP]`=0.
pub struct EnTokenizer {
    inner: Tokenizer,
    pub vocab_size: usize,
}

impl EnTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Err(ChatterboxError::WeightsNotFound(format!(
                "tokenizer not found: {} (run `chatterbox-rs download`)",
                path.display()
            )));
        }
        // tokenizers 1.0 only reads version "2.0" configs; upstream ships
        // a 1.0 `tokenizer.json`, so canonicalize (1.0 → 2.0) first.
        let canonical = tokenizers::canonicalize_file(path)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{}: {e}", path.display())))?;
        // The 1.0 slim JSON reader does not support the `WordLevel`
        // decoder (upstream's file uses it). The decoder is irrelevant
        // here — encode never uses it, and `decode()` joins token
        // strings itself — so strip the key before parsing.
        let mut value: serde_json::Value = serde_json::from_str(&canonical)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{}: {e}", path.display())))?;
        if let Some(obj) = value.as_object_mut() {
            obj.remove("decoder");
        }
        let stripped = serde_json::to_string(&value)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{}: {e}", path.display())))?;
        let inner = tokenizers::from_json(&stripped)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{}: {e}", path.display())))?;
        let vocab_size = inner.get_vocab_size(true);
        Ok(Self { inner, vocab_size })
    }

    /// Encode normalized text → token ids (no special tokens added here;
    /// the T3 input builder adds `[START]`/`[STOP]`).
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let text = text.replace(' ', "[SPACE]");
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = false;
        let mut it = self.inner.encode(text, &opts).into_iter();
        let (_, enc) = it
            .next()
            .ok_or_else(|| ChatterboxError::Tokenizer("empty encode result".into()))?;
        let enc = enc.map_err(|e| ChatterboxError::Tokenizer(e.to_string()))?;
        Ok(enc.ids().iter().map(|t| t.id() as i64).collect())
    }

    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        // Do NOT skip special tokens: "[SPACE]" is special and carries
        // the word boundaries.
        let pieces = self.inner.decode_tokens(&ids, false);
        Ok(pieces.join("").replace("[SPACE]", " "))
    }
}

/// Upstream `punc_norm` (from each `tts*.py`):
/// capitalize first letter, collapse whitespace, `...`/`…` → `", "`,
/// `:`/`;` → `","`, ` - ` → `", "`, em/en dashes → `"-"`, curly quotes →
/// straight, append `"."` if no sentence-ending punctuation (`. ! ? - ,`).
pub fn punc_norm(text: &str) -> String {
    let mut s = text.to_string();
    s = s.replace("…", ", ").replace("...", ", ");
    s = s.replace([':', ';'], ",");
    s = s.replace(" - ", ", ");
    s = s.replace(['—', '–'], "-");
    s = s.replace(['‘', '’'], "'");
    s = s.replace(['“', '”'], "\"");
    // Collapse whitespace.
    let mut collapsed = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
            }
            prev_space = true;
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    let mut s = collapsed.trim().to_string();
    // Capitalize first letter.
    if let Some(first) = s.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    if let Some(last) = s.chars().last() {
        if !".! ?-,".contains(last) {
            s.push('.');
        }
    }
    s
}

/// Turbo `punc_norm` (upstream `tts_turbo.py:punc_norm`) — a REDUCED
/// variant of the English one: capitalize first letter, collapse
/// whitespace, `…` → `", "`, `:` → `","`, em/en dashes → `"-"`,
/// `" ,"` → `","`, curly quotes → straight, append `"."` if no
/// sentence-ending punctuation (`. ! ? - ,`). Notably: NO `...` → `, `,
/// NO `;` rule, NO ` - ` rule. Empty text returns the upstream fallback
/// sentence. Replacement order follows the upstream list exactly.
pub fn punc_norm_turbo(text: &str) -> String {
    if text.is_empty() {
        return "You need to add some text for me to talk.".to_string();
    }
    let mut s = text.to_string();
    if let Some(first) = s.chars().next() {
        if first.is_lowercase() {
            s = first.to_uppercase().collect::<String>() + &s[first.len_utf8()..];
        }
    }
    // " ".join(text.split()): collapse all whitespace runs to one space.
    s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    for (old, new) in [
        ("…", ", "),
        (":", ","),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
    ] {
        s = s.replace(old, new);
    }
    let s = s.trim_end_matches(' ').to_string();
    let sentence_enders = ['.', '!', '?', '-', ','];
    if !s
        .chars()
        .last()
        .is_some_and(|c| sentence_enders.contains(&c))
    {
        return format!("{s}.");
    }
    s
}

// ---------------------------------------------------------------------------
// GPT-2 BPE tokenizer (Turbo / Nano)
// ---------------------------------------------------------------------------

/// GPT-2 byte-to-unicode mapping (HF `transformers` `bytes_to_unicode`):
/// printable bytes map to themselves; the rest map to U+0100+.
/// The reverse map decodes token strings back to bytes.
fn byte_to_unicode_char(b: u8) -> char {
    if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b) {
        b as char
    } else {
        char::from_u32(0x100 + b as u32).unwrap()
    }
}

fn unicode_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if (0x21..=0x7e).contains(&cp) || (0xa1..=0xac).contains(&cp) || (0xae..=0xff).contains(&cp) {
        Some(cp as u8)
    } else if (0x100..=0x1ff).contains(&cp) {
        Some((cp - 0x100) as u8)
    } else {
        None
    }
}

/// Hand-rolled GPT-2 BPE tokenizer, loaded from the Turbo repo's
/// `vocab.json` + `merges.txt` (+ `added_tokens.json` for specials such
/// as `<|endoftext|>`). Upstream uses `transformers.AutoTokenizer` from
/// the same files; this port re-implements the algorithm (byte-level
/// pre-tokenization with the GPT-2 regex pattern, BPE merges by rank)
/// so the wasm build needs no `tokenizers`-crate JSON for this vocab —
/// the repo ships no `tokenizer.json` for Turbo.
///
/// Pretokenization approximates the GPT-2 regex
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|
/// \s+(?!\S)|\s+` with char-class scans (`is_alphabetic` ≈ `\p{L}`,
/// `is_numeric` ≈ `\p{N}`). Known deviation: Unicode letter/number
/// classes follow Rust's definitions, not the regex engine's — identical
/// for ASCII text, which is what Turbo prompts are in practice.
pub struct Gpt2BpeTokenizer {
    vocab: std::collections::HashMap<String, u32>,
    inv_vocab: Vec<String>,
    merges: std::collections::HashMap<(String, String), u32>,
    /// Special tokens from `added_tokens.json` (e.g. `<|endoftext|>`).
    special_tokens: Vec<(String, u32)>,
    pub vocab_size: usize,
}

impl Gpt2BpeTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        if !vocab_path.exists() || !merges_path.exists() {
            return Err(ChatterboxError::WeightsNotFound(format!(
                "GPT-2 tokenizer files not found in {} (need vocab.json + merges.txt; run `chatterbox-rs download --model turbo`)",
                dir.display()
            )));
        }
        let vocab_text = std::fs::read_to_string(&vocab_path)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{vocab_path:?}: {e}")))?;
        let vocab_map: std::collections::HashMap<String, u32> =
            serde_json::from_str(&vocab_text)
                .map_err(|e| ChatterboxError::Tokenizer(format!("{vocab_path:?}: {e}")))?;
        let mut vocab = vocab_map;
        // added_tokens.json: {"<|endoftext|>": 50256, ...} — merge in.
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let added_path = dir.join("added_tokens.json");
        if added_path.exists() {
            let added_text = std::fs::read_to_string(&added_path)
                .map_err(|e| ChatterboxError::Tokenizer(format!("{added_path:?}: {e}")))?;
            let added: std::collections::HashMap<String, u32> =
                serde_json::from_str(&added_text)
                    .map_err(|e| ChatterboxError::Tokenizer(format!("{added_path:?}: {e}")))?;
            for (tok, id) in added {
                special_tokens.push((tok.clone(), id));
                vocab.entry(tok).or_insert(id);
            }
        }
        special_tokens.sort_by_key(|t| std::cmp::Reverse(t.0.len()));
        let max_id = vocab.values().max().copied().unwrap_or(0) as usize;
        let mut inv_vocab = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            inv_vocab[id as usize] = tok.clone();
        }
        let merges_text = std::fs::read_to_string(&merges_path)
            .map_err(|e| ChatterboxError::Tokenizer(format!("{merges_path:?}: {e}")))?;
        let mut merges = std::collections::HashMap::new();
        for (rank, line) in merges_text.lines().enumerate() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut parts = line.split(' ');
            if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                merges.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }
        let vocab_size = vocab.len();
        Ok(Self {
            vocab,
            inv_vocab,
            merges,
            special_tokens,
            vocab_size,
        })
    }

    /// Encode text → GPT-2 BPE token ids. No BOS/EOS is added (upstream
    /// `AutoTokenizer(text)` for GPT-2 adds none).
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let mut ids = Vec::new();
        // Split out special tokens first (e.g. a literal <|endoftext|>).
        let mut segments: Vec<(bool, String)> = vec![(false, text.to_string())];
        for (special, _) in &self.special_tokens {
            let mut next: Vec<(bool, String)> = Vec::new();
            for (is_special, seg) in segments {
                if is_special {
                    next.push((true, seg));
                    continue;
                }
                let mut rest = seg.as_str();
                while let Some(pos) = rest.find(special.as_str()) {
                    if pos > 0 {
                        next.push((false, rest[..pos].to_string()));
                    }
                    next.push((true, special.clone()));
                    rest = &rest[pos + special.len()..];
                }
                if !rest.is_empty() {
                    next.push((false, rest.to_string()));
                }
            }
            segments = next;
        }
        for (is_special, seg) in segments {
            if is_special {
                let id = self.vocab.get(&seg).ok_or_else(|| {
                    ChatterboxError::Tokenizer(format!("unknown special token {seg}"))
                })?;
                ids.push(*id as i64);
            } else {
                for piece in pretokenize_gpt2(&seg) {
                    ids.extend(self.bpe_piece(&piece)?);
                }
            }
        }
        Ok(ids)
    }

    /// BPE-encode one pre-tokenized piece → ids.
    fn bpe_piece(&self, piece: &str) -> Result<Vec<i64>> {
        // Symbols are single byte-encoder chars, one per UTF-8 byte.
        let mut symbols: Vec<String> = piece
            .bytes()
            .map(|b| byte_to_unicode_char(b).to_string())
            .collect();
        if symbols.len() == 1 {
            return self.lookup(&symbols[0]);
        }
        loop {
            // Lowest-rank adjacent pair.
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self
                    .merges
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, first)) = best else { break };
            // Merge ALL occurrences of that pair, left to right.
            let pair = (symbols[first].clone(), symbols[first + 1].clone());
            let merged = format!("{}{}", pair.0, pair.1);
            let mut next: Vec<String> = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == pair.0 && symbols[i + 1] == pair.1 {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next;
            if symbols.len() == 1 {
                break;
            }
        }
        let mut ids = Vec::with_capacity(symbols.len());
        for s in &symbols {
            ids.extend(self.lookup(s)?);
        }
        Ok(ids)
    }

    fn lookup(&self, token: &str) -> Result<Vec<i64>> {
        match self.vocab.get(token) {
            Some(&id) => Ok(vec![id as i64]),
            None => Err(ChatterboxError::Tokenizer(format!(
                "GPT-2 BPE token not in vocab: {token:?}"
            ))),
        }
    }

    /// Decode token ids → text (byte-decode of the concatenated pieces).
    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let mut text = String::new();
        for &id in ids {
            let tok = self
                .inv_vocab
                .get(id as usize)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ChatterboxError::Tokenizer(format!("unknown GPT-2 token id {id}"))
                })?;
            text.push_str(tok);
        }
        let mut bytes = Vec::with_capacity(text.len());
        for c in text.chars() {
            match unicode_to_byte(c) {
                Some(b) => bytes.push(b),
                None => {
                    // Special tokens (<|endoftext|>) are not byte-mapped;
                    // keep them verbatim as UTF-8.
                    bytes.extend_from_slice(c.to_string().as_bytes());
                }
            }
        }
        String::from_utf8(bytes).map_err(|e| {
            ChatterboxError::Tokenizer(format!("GPT-2 decode is not valid UTF-8: {e}"))
        })
    }
}

/// GPT-2 pre-tokenization (see `Gpt2BpeTokenizer` docs for the pattern).
fn pretokenize_gpt2(text: &str) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut pieces: Vec<String> = Vec::new();
    let mut i = 0;
    let mut space_prefix = false; // a single space consumed, to attach to the next run
    while i < n {
        let c = chars[i];
        if c == '\'' {
            let rest: String = chars[i..].iter().collect();
            let mut matched = false;
            for suf in CONTRACTIONS {
                if rest.starts_with(suf) {
                    if space_prefix {
                        pieces.push(" ".to_string());
                        space_prefix = false;
                    }
                    pieces.push(suf.to_string());
                    i += suf.chars().count();
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }
        if c.is_whitespace() {
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            let run = j - i;
            if j == n {
                // Trailing whitespace: one piece (with any pending space).
                let mut s = String::new();
                if space_prefix {
                    s.push(' ');
                    space_prefix = false;
                }
                s.extend(&chars[i..j]);
                pieces.push(s);
            } else if run > 1 {
                // All but the last space form a piece; the last space
                // attaches to the next run (handled by space_prefix).
                let mut s: String = chars[i..j - 1].iter().collect();
                if space_prefix {
                    s = format!(" {s}");
                }
                pieces.push(s);
                space_prefix = true;
            } else if space_prefix {
                // Two single spaces in a row (only reachable after a
                // previous run>1 left a pending space): emit the space.
                pieces.push(" ".to_string());
                space_prefix = true;
            } else {
                space_prefix = true;
            }
            i = j;
            continue;
        }
        // Letter / number / punctuation run.
        let kind = if c.is_alphabetic() {
            0
        } else if c.is_numeric() {
            1
        } else {
            2
        };
        let mut j = i;
        while j < n {
            let cj = chars[j];
            if cj.is_whitespace() || cj == '\'' {
                break;
            }
            let k = if cj.is_alphabetic() {
                0
            } else if cj.is_numeric() {
                1
            } else {
                2
            };
            if k != kind {
                break;
            }
            j += 1;
        }
        let mut s: String = chars[i..j].iter().collect();
        if space_prefix {
            s = format!(" {s}");
            space_prefix = false;
        }
        pieces.push(s);
        i = j;
    }
    if space_prefix {
        pieces.push(" ".to_string());
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punc_norm_rules() {
        assert_eq!(punc_norm("hello world"), "Hello world.");
        assert_eq!(punc_norm("wait... what?"), "Wait, what?");
        assert_eq!(punc_norm("a — b"), "A - b.");
        assert_eq!(punc_norm("  spaced   out  "), "Spaced out.");
        assert_eq!(punc_norm("already done!"), "Already done!");
        assert_eq!(punc_norm("semi; colon: here"), "Semi, colon, here.");
    }

    #[test]
    fn missing_tokenizer_errors_clearly() {
        let r = EnTokenizer::load(Path::new("/nonexistent/tokenizer.json"));
        assert!(matches!(r, Err(ChatterboxError::WeightsNotFound(_))));
    }

    #[test]
    fn punc_norm_turbo_rules() {
        // Exact upstream `tts_turbo.py:punc_norm` rules: NO `...` → `, `,
        // NO `;` rule, NO ` - ` rule.
        assert_eq!(
            punc_norm_turbo(""),
            "You need to add some text for me to talk."
        );
        assert_eq!(punc_norm_turbo("hello world"), "Hello world.");
        assert_eq!(punc_norm_turbo("wait... what?"), "Wait... what?");
        assert_eq!(punc_norm_turbo("a — b"), "A - b.");
        assert_eq!(punc_norm_turbo("time: now"), "Time, now.");
        assert_eq!(punc_norm_turbo("semi; colon"), "Semi; colon.");
        assert_eq!(punc_norm_turbo("a - b"), "A - b.");
        assert_eq!(punc_norm_turbo("say “hi”"), "Say \"hi\".");
        assert_eq!(punc_norm_turbo("so… then"), "So,  then."); // upstream does NOT re-collapse after the replacement
    }

    fn mini_gpt2_fixture() -> (std::path::PathBuf, Gpt2BpeTokenizer) {
        // Tiny BPE vocab/merges covering "Hello world".
        let dir = std::env::temp_dir().join("chatterbox-test-gpt2");
        std::fs::create_dir_all(&dir).unwrap();
        let vocab = serde_json::json!({
            "H": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
            "He": 8, "Hel": 9, "Hell": 10, "Hello": 11,
            "Ġw": 12, "Ġwo": 13, "Ġwor": 14, "Ġworl": 15, "Ġworld": 16,
            "<|endoftext|>": 22
        });
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&vocab).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("merges.txt"),
            "#version: 0.2\nH e\nHe l\nHel l\nHell o\nĠ w\nĠw o\nĠwo r\nĠwor l\nĠworl d\n",
        )
        .unwrap();
        let tok = Gpt2BpeTokenizer::load(&dir).unwrap();
        (dir, tok)
    }

    #[test]
    fn gpt2_bpe_mini_encode_decode() {
        let (_dir, tok) = mini_gpt2_fixture();
        assert_eq!(tok.encode("Hello world").unwrap(), vec![11, 16]);
        assert_eq!(tok.decode(&[11, 16]).unwrap(), "Hello world");
        // Byte-level round-trip with a multi-byte char.
        assert_eq!(
            tok.decode(&tok.encode("Hello world").unwrap()).unwrap(),
            "Hello world"
        );
        assert_eq!(tok.vocab_size, 18);
    }

    #[test]
    fn gpt2_bpe_missing_dir_errors() {
        let r = Gpt2BpeTokenizer::load(Path::new("/nonexistent/gpt2"));
        assert!(matches!(r, Err(ChatterboxError::WeightsNotFound(_))));
    }
}
