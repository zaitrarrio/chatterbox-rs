//! Tokenizer round-trip against a tiny synthetic `tokenizer.json` fixture
//! (WordLevel, 7 tokens — NOT the real 704-token upstream file).
//!
//! The fixture exercises the same code path the real `tokenizer.json`
//! takes: `EnTokenizer::load` → `encode` (with the `[SPACE]` rewrite) →
//! `decode`.

use chatterbox_core::tokenizer::EnTokenizer;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("tokenizer.json")
}

#[test]
fn fixture_loads_and_reports_vocab() {
    let tok = EnTokenizer::load(&fixture()).unwrap();
    assert_eq!(tok.vocab_size, 7);
}

#[test]
fn fixture_encode_hello_world() {
    let tok = EnTokenizer::load(&fixture()).unwrap();
    let ids = tok.encode("hello world").unwrap();
    // "hello world" → "hello[SPACE]world" → [hello, [SPACE], world].
    assert_eq!(ids, vec![4, 3, 5]);
}

#[test]
fn fixture_encode_unknown_word() {
    let tok = EnTokenizer::load(&fixture()).unwrap();
    let ids = tok.encode("hello zzz").unwrap();
    assert_eq!(ids[0], 4);
    assert_eq!(ids[1], 3);
    assert_eq!(ids[2], 2); // [UNK]
}

#[test]
fn fixture_decode_roundtrip() {
    let tok = EnTokenizer::load(&fixture()).unwrap();
    let ids = tok.encode("hello world test").unwrap();
    let text = tok.decode(&ids).unwrap();
    assert_eq!(text, "hello world test");
}
