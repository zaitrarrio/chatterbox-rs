//! Config deserialization from an upstream-shaped JSON fixture.
//!
//! The fixture mirrors the upstream `T3Config` + `LLAMA_520M_CONFIG_DICT`
//! shape (including the extra `llama_config_name` field, which serde must
//! ignore). It proves the Rust config structs accept the real shapes.

use chatterbox_core::config::T3Config;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("config.json")
}

#[test]
fn upstream_shaped_config_deserializes() {
    let text = std::fs::read_to_string(fixture()).unwrap();
    let cfg: T3Config = serde_json::from_str(&text).unwrap();
    assert_eq!(cfg.text_tokens_dict_size, 704);
    assert_eq!(cfg.speech_tokens_dict_size, 8194);
    assert_eq!(cfg.start_text_token, 255);
    assert_eq!(cfg.stop_text_token, 0);
    assert_eq!(cfg.start_speech_token, 6561);
    assert_eq!(cfg.stop_speech_token, 6562);
    assert_eq!(cfg.max_text_tokens, 2048);
    assert_eq!(cfg.max_speech_tokens, 4096);
    assert_eq!(cfg.speech_cond_prompt_len, 150);
    assert_eq!(cfg.speaker_embed_size, 256);
    assert!(cfg.use_perceiver_resampler);
    assert!(cfg.emotion_adv);
    assert_eq!(cfg.llama.hidden_size, 1024);
    assert_eq!(cfg.llama.num_hidden_layers, 30);
    assert_eq!(cfg.llama.num_attention_heads, 16);
    assert_eq!(cfg.llama.num_key_value_heads, 16);
    assert_eq!(cfg.llama.intermediate_size, 4096);
    assert_eq!(cfg.llama.rope_theta, 500_000.0);
    assert_eq!(cfg.llama.rope_scaling.rope_type, "llama3");
    assert_eq!(cfg.llama.rope_scaling.factor, 8.0);
    assert_eq!(cfg.cond_prefix_len(), 34);
}

#[test]
fn default_config_matches_fixture_values() {
    let def = T3Config::default();
    let text = std::fs::read_to_string(fixture()).unwrap();
    let from_fixture: T3Config = serde_json::from_str(&text).unwrap();
    assert_eq!(def, from_fixture);
}
