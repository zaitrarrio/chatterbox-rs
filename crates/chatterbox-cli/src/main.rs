//! `chatterbox-rs` — CLI for the lean Chatterbox TTS engine.
//!
//! Subcommands:
//! - `synthesize --text ... --voice ref.wav --out out.wav`
//! - `download [--dir weights]` — fetch the 5 English weight files from HF
//! - `info` — print config / model info
//!
//! `synthesize` without downloaded weights fails with a clear error
//! (it never fakes audio).

use anyhow::{Context, Result};
use chatterbox_core::config::{ChatterboxConfig, GenerationConfig};
use chatterbox_core::turbo::{ChatterboxTurboTTS, TurboVariant};
use chatterbox_core::weights::{ModelKind, WeightFiles};
use chatterbox_core::ChatterboxTTS;
use clap::{Args, Parser, Subcommand};
use std::io::Read;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "chatterbox-rs",
    version,
    about = "Lean Rust port of Chatterbox TTS (Resemble AI, MIT)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Synthesize speech from text with a reference voice clip.
    Synthesize(SynthArgs),
    /// Download the English weight files from Hugging Face (~3.19 GB).
    Download(DownloadArgs),
    /// Print model / config info.
    Info(InfoArgs),
}

#[derive(Args)]
struct SynthArgs {
    /// Text to speak.
    #[arg(long)]
    text: String,
    /// Reference voice clip (WAV, any sample rate; Turbo requires > 5 s).
    #[arg(long)]
    voice: PathBuf,
    /// Output WAV path (24 kHz mono).
    #[arg(long)]
    out: PathBuf,
    /// Model: standard (Llama T3 + 10-step CFM), turbo (GPT-2-medium T3
    /// + 2-step meanflow), nano (GPT-2-small T3 + 2-step meanflow).
    #[arg(long, default_value = "standard")]
    model: String,
    /// Weights directory (default: ./weights, ./weights-turbo,
    /// ./weights-nano by model).
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Sampling temperature (default 0.8).
    #[arg(long)]
    temperature: Option<f32>,
    /// CFG weight (default 0.5; ignored with a warning for turbo/nano).
    #[arg(long)]
    cfg: Option<f32>,
    /// Max speech tokens to generate (default 1000; cap this for probes).
    #[arg(long)]
    max_tokens: Option<usize>,
    /// RNG seed (default 0).
    #[arg(long, default_value = "0")]
    seed: u64,
    /// Backend: cpu (default), cuda, webgpu.
    #[arg(long, default_value = "cpu")]
    backend: String,
}

#[derive(Args)]
struct DownloadArgs {
    /// Model: standard, turbo, or nano.
    #[arg(long, default_value = "standard")]
    model: String,
    /// Weights directory (default: ./weights, ./weights-turbo,
    /// ./weights-nano by model).
    #[arg(long)]
    dir: Option<PathBuf>,
    /// Only print what would be downloaded.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct InfoArgs {
    /// Print the full default config as JSON.
    #[arg(long)]
    json: bool,
    /// Model whose config to print as JSON: standard, turbo, nano.
    #[arg(long, default_value = "standard")]
    model: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Synthesize(args) => synthesize(args),
        Command::Download(args) => download(args),
        Command::Info(args) => info(args),
    }
}

fn info(args: InfoArgs) -> Result<()> {
    let model = ModelKind::parse(&args.model).map_err(anyhow::Error::msg)?;
    let cfg = match model {
        ModelKind::Standard => ChatterboxConfig::default(),
        ModelKind::Turbo => ChatterboxConfig::turbo(),
        ModelKind::Nano => ChatterboxConfig::nano(),
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&cfg)?);
        return Ok(());
    }
    println!(
        "chatterbox-rs v{} — lean Rust port of Chatterbox TTS",
        env!("CARGO_PKG_VERSION")
    );
    println!("upstream: Resemble AI Chatterbox (MIT, retired Aug 2026), commit ab55923");
    println!();
    println!("pipeline (standard): text -> EnTokenizer (704) -> T3 Llama-520M -> S3Gen CFM (10 steps) -> HiFT -> 24 kHz WAV");
    println!("T3: hidden 1024, 30 layers, 16 heads, RoPE-llama3 theta 500k, speech vocab 8194");
    println!("S3Gen: Conformer 512-d 6+4 layers (second stack after x2 upsample), CFM CFG 0.7, 80-bin mel @ 50 fps");
    println!("vocoder: HiFT (NSF + iSTFT 16/4), upsample [8, 5, 3]");
    println!("voice: GE2E LSTM 256-d + Perceiver (32 queries, shared attn block) + CAMPPlus 192-d + S3TokenizerV2 (FSQ 3^8)");
    println!();
    println!("pipeline (turbo/nano): text -> GPT-2 BPE (50276) -> T3 GPT-2-medium/small -> S3Gen meanflow (2 steps) -> HiFT -> 24 kHz WAV");
    println!("Turbo T3: GPT-2-medium, hidden 1024, 24 layers, 16 heads, learned wpe positions, speech vocab 6563, no CFG/min_p/perceiver/emotion");
    println!("Nano T3: GPT-2-small, hidden 768, 12 layers, 12 heads, same meanflow S3Gen");
    println!("Turbo conditioning: ref > 5 s, loudness -27 LUFS (RMS approx), 15 s / 375 prompt tokens, 10 s S3Gen ref");
    println!();
    println!("backends (v0.3):");
    println!("  cpu    — pure-Rust tensor engine (default, always available)");
    println!("  cuda   — cudarc directly (cuBLAS SGEMM + NVRTC elementwise kernels); needs libcuda + GPU at runtime");
    println!(
        "  webgpu — wgpu + hand-written WGSL; wasm32 target (async readback implemented in v0.2)"
    );
    println!();
    println!("weights (~3.19 GB standard, ResembleAI/chatterbox): t3_cfg.safetensors, s3gen.safetensors,");
    println!("  ve.safetensors, tokenizer.json, conds.pt — see `chatterbox-rs download --dry-run`");
    println!("weights (~4.05 GB turbo, ResembleAI/chatterbox-turbo): t3_turbo_v1.safetensors,");
    println!(
        "  s3gen_meanflow.safetensors, s3gen.safetensors, ve.safetensors, vocab.json, merges.txt,"
    );
    println!(
        "  tokenizer_config.json, conds.pt — see `chatterbox-rs download --model turbo --dry-run`"
    );
    println!("weights (nano, ResembleAI/chatterbox-nano): t3_nano_v1.safetensors + the turbo files above");
    println!();
    println!("v0.3 status: Turbo/Nano mode implemented (GPT-2 T3, GPT-2 BPE, meanflow");
    println!("  S3Gen, Turbo conditioning). Remaining: conds.pt (torch pickle, use a");
    println!("  reference WAV), Perth watermark (omitted), wasm weight-fetch path,");
    println!("  long-audio tokenizer sliding window (see README.md).");
    println!("NOTE: the KV-cache time/head layout bug fixed in v0.3 (see VERIFICATION.md)");
    println!("  also affected the v0.2 Llama path — standard generation before v0.3");
    println!("  attended to mixed head/time keys.");
    Ok(())
}

fn synthesize(args: SynthArgs) -> Result<()> {
    if args.backend != "cpu" {
        eprintln!(
            "note: backend '{}' requested; v0.3 model forward runs on CPU. \
             GPU backends accelerate individual ops (see `chatterbox-rs info`).",
            args.backend
        );
    }
    let model = ModelKind::parse(&args.model).map_err(anyhow::Error::msg)?;
    let weights_dir = args
        .weights
        .unwrap_or_else(|| PathBuf::from(model.default_dir()));
    match model {
        ModelKind::Standard => {
            let cfg = ChatterboxConfig::default();
            let mut gen = GenerationConfig::default();
            if let Some(t) = args.temperature {
                gen.temperature = t;
            }
            if let Some(c) = args.cfg {
                gen.cfg_weight = c;
            }
            if let Some(m) = args.max_tokens {
                gen.max_new_tokens = m;
            }
            let tts = ChatterboxTTS::load(&weights_dir, cfg)
                .context("failed to load Chatterbox pipeline")?;
            let wav = tts
                .synthesize_file(&args.text, &args.voice, &gen, args.seed)
                .context("synthesis failed")?;
            write_out(&args.out, &wav)
        }
        ModelKind::Turbo | ModelKind::Nano => {
            let variant = match model {
                ModelKind::Turbo => TurboVariant::Turbo,
                _ => TurboVariant::Nano,
            };
            let mut gen = GenerationConfig::turbo();
            if let Some(t) = args.temperature {
                gen.temperature = t;
            }
            if let Some(c) = args.cfg {
                gen.cfg_weight = c; // warned + ignored inside generate()
            }
            if let Some(m) = args.max_tokens {
                gen.max_new_tokens = m;
            }
            let tts = ChatterboxTurboTTS::load(&weights_dir, variant)
                .context("failed to load Chatterbox Turbo pipeline")?;
            let wav = tts
                .synthesize_file(&args.text, &args.voice, &gen, args.seed)
                .context("synthesis failed")?;
            write_out(&args.out, &wav)
        }
    }
}

fn write_out(out: &std::path::Path, wav: &[f32]) -> Result<()> {
    chatterbox_core::audio::write_wav(out, wav, chatterbox_core::config::S3GEN_SR)
        .context("failed to write output WAV")?;
    println!(
        "wrote {} ({} samples @ 24 kHz, {:.2}s)",
        out.display(),
        wav.len(),
        wav.len() as f32 / 24_000.0
    );
    Ok(())
}

fn download(args: DownloadArgs) -> Result<()> {
    let model = ModelKind::parse(&args.model).map_err(anyhow::Error::msg)?;
    let dir = args
        .dir
        .unwrap_or_else(|| PathBuf::from(model.default_dir()));
    let files = WeightFiles::new_model(&dir, model);
    let missing = files.missing();
    if missing.is_empty() {
        println!(
            "all {} weights present in {}",
            model.as_str(),
            dir.display()
        );
        return Ok(());
    }
    let total: u64 = missing.iter().map(|(_, s, _)| s).sum();
    println!(
        "downloading {} file(s) ({:.2} GiB) into {}",
        missing.len(),
        total as f64 / (1 << 30) as f64,
        dir.display()
    );
    for (name, size, url) in &missing {
        println!("  {name} ({size} bytes)\n    {url}");
    }
    if args.dry_run {
        println!("dry run — nothing downloaded.");
        return Ok(());
    }
    std::fs::create_dir_all(&dir)?;
    for (name, size, url) in &missing {
        let dest = dir.join(name);
        if dest.exists() {
            println!("  {name}: already present, skipping");
            continue;
        }
        println!("  {name}: downloading {size} bytes ...");
        download_one(url, &dest, *size)?;
        println!("  {name}: done");
    }
    println!("all weights downloaded to {}", dir.display());
    Ok(())
}

fn download_one(url: &str, dest: &std::path::Path, expected: u64) -> Result<()> {
    let mut resp = ureq::get(url)
        .call()
        .with_context(|| format!("GET {url}"))?;
    let mut file = std::fs::File::create(dest)?;
    let mut reader = resp.body_mut().as_reader();
    let mut buf = [0u8; 1 << 20];
    let mut done: u64 = 0;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        if done % (256 << 20) < (1 << 20) as u64 {
            eprint!("\r    {done} bytes");
        }
    }
    eprintln!();
    if done != expected {
        anyhow::bail!(
            "{}: downloaded {done} bytes, expected {expected} — file may be truncated; delete and retry",
            dest.display()
        );
    }
    Ok(())
}
