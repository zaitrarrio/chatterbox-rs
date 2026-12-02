//! CLI smoke tests: `--help` and each subcommand's `--help` exit 0 and
//! mention the subcommand; `synthesize` without weights fails with a
//! clear error (never fake audio); `download --dry-run` lists the files.

use std::process::Command;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_chatterbox-rs"))
}

#[test]
fn help_exits_zero() {
    let out = cli().arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("synthesize"));
    assert!(text.contains("download"));
    assert!(text.contains("info"));
}

#[test]
fn subcommand_helps_exit_zero() {
    for sub in ["synthesize", "download", "info"] {
        let out = cli().args([sub, "--help"]).output().unwrap();
        assert!(out.status.success(), "{sub} --help failed");
    }
}

#[test]
fn info_prints_pipeline() {
    let out = cli().arg("info").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("Llama-520M"));
    assert!(text.contains("24 kHz"));
}

#[test]
fn download_dry_run_lists_files() {
    let out = cli()
        .args([
            "download",
            "--dry-run",
            "--dir",
            "/tmp/chatterbox-test-weights",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("t3_cfg.safetensors"));
    assert!(text.contains("s3gen.safetensors"));
    assert!(text.contains("ve.safetensors"));
    assert!(text.contains("tokenizer.json"));
}

#[test]
fn synthesize_without_weights_fails_clearly() {
    let dir = std::env::temp_dir().join("chatterbox-no-weights");
    let _ = std::fs::remove_dir_all(&dir);
    let out = cli()
        .args([
            "synthesize",
            "--text",
            "hello",
            "--voice",
            "nonexistent.wav",
            "--out",
            "/tmp/chatterbox-test-out.wav",
            "--weights",
            dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let text = String::from_utf8(out.stderr).unwrap();
    assert!(
        text.contains("missing") || text.contains("not found") || text.contains("download"),
        "stderr was: {text}"
    );
}

/// Weight-dependent end-to-end synthesis. Ignored by default: needs the
/// ~3.19 GB download (`chatterbox-rs download`) and a reference wav.
/// Run with: `cargo test -- --ignored`
#[test]
#[ignore]
fn synthesize_real_weights() {
    let weights = std::env::var("CHATTERBOX_WEIGHTS").unwrap_or_else(|_| "weights".into());
    let voice =
        std::env::var("CHATTERBOX_REF_WAV").unwrap_or_else(|_| "tests/fixtures/ref.wav".into());
    let out = cli()
        .args([
            "synthesize",
            "--text",
            "Hello, this is a test of the Rust Chatterbox port.",
            "--voice",
            &voice,
            "--out",
            "/tmp/chatterbox-real-out.wav",
            "--weights",
            &weights,
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::path::Path::new("/tmp/chatterbox-real-out.wav").exists());
}
