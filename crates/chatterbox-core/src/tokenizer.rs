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
}
