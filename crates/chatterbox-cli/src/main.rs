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
use chatterbox_core::weights::WeightFiles;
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
    /// Reference voice clip (WAV, any sample rate).
    #[arg(long)]
    voice: PathBuf,
    /// Output WAV path (24 kHz mono).
    #[arg(long)]
    out: PathBuf,
    /// Weights directory (default: ./weights).
    #[arg(long, default_value = "weights")]
    weights: PathBuf,
    /// Sampling temperature (default 0.8).
    #[arg(long)]
    temperature: Option<f32>,
    /// CFG weight (default 0.5).
    #[arg(long)]
    cfg: Option<f32>,
    /// RNG seed (default 0).
    #[arg(long, default_value = "0")]
    seed: u64,
    /// Backend: cpu (default), cuda, webgpu.
    #[arg(long, default_value = "cpu")]
    backend: String,
}

#[derive(Args)]
struct DownloadArgs {
    /// Weights directory (default: ./weights).
    #[arg(long, default_value = "weights")]
    dir: PathBuf,
    /// Only print what would be downloaded.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct InfoArgs {
    /// Print the full default config as JSON.
    #[arg(long)]
    json: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Synthesize(args) => synthesize(args),
        Command::Download(args) => download(args),
        Command::Info(args) => info(args),
    }
}

fn synthesize(args: SynthArgs) -> Result<()> {
    if args.backend != "cpu" {
        eprintln!(
            "note: backend '{}' requested; v0.2 model forward runs on CPU. \
             GPU backends accelerate individual ops (see `chatterbox-rs info`).",
            args.backend
        );
    }
    let cfg = ChatterboxConfig::default();
    let mut gen = GenerationConfig::default();
    if let Some(t) = args.temperature {
        gen.temperature = t;
    }
    if let Some(c) = args.cfg {
        gen.cfg_weight = c;
    }
    let tts =
        ChatterboxTTS::load(&args.weights, cfg).context("failed to load Chatterbox pipeline")?;
    let wav = tts
        .synthesize_file(&args.text, &args.voice, &gen, args.seed)
        .context("synthesis failed")?;
    chatterbox_core::audio::write_wav(&args.out, &wav, chatterbox_core::config::S3GEN_SR)
        .context("failed to write output WAV")?;
    println!(
        "wrote {} ({} samples @ 24 kHz, {:.2}s)",
        args.out.display(),
        wav.len(),
        wav.len() as f32 / 24_000.0
    );
    Ok(())
}

fn download(args: DownloadArgs) -> Result<()> {
    let files = WeightFiles::new(&args.dir);
    let missing = files.missing();
    if missing.is_empty() {
        println!("all weights present in {}", args.dir.display());
        return Ok(());
    }
    let total: u64 = missing.iter().map(|(_, s, _)| s).sum();
    println!(
        "downloading {} file(s) ({:.2} GiB) into {}",
        missing.len(),
        total as f64 / (1 << 30) as f64,
        args.dir.display()
    );
    for (name, size, url) in &missing {
        println!("  {name} ({size} bytes)\n    {url}");
    }
    if args.dry_run {
        println!("dry run — nothing downloaded.");
        return Ok(());
    }
    std::fs::create_dir_all(&args.dir)?;
    for (name, size, url) in &missing {
        let dest = args.dir.join(name);
        if dest.exists() {
            println!("  {name}: already present, skipping");
            continue;
        }
        println!("  {name}: downloading {size} bytes ...");
        download_one(url, &dest)?;
        println!("  {name}: done");
    }
    println!("all weights downloaded to {}", args.dir.display());
    Ok(())
}

fn download_one(url: &str, dest: &std::path::Path) -> Result<()> {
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
    Ok(())
}

fn info(args: InfoArgs) -> Result<()> {
    let cfg = ChatterboxConfig::default();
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
    println!("pipeline: text -> EnTokenizer (704) -> T3 Llama-520M -> S3Gen CFM (10 steps) -> HiFT -> 24 kHz WAV");
    println!("T3: hidden 1024, 30 layers, 16 heads, RoPE-llama3 theta 500k, speech vocab 8194");
    println!("S3Gen: Conformer 512-d 6+4 layers (second stack after x2 upsample), CFM CFG 0.7, 80-bin mel @ 50 fps");
    println!("vocoder: HiFT (NSF + iSTFT 16/4), upsample [8, 5, 3]");
    println!("voice: GE2E LSTM 256-d + Perceiver (32 queries, shared attn block) + CAMPPlus 192-d + S3TokenizerV2 (FSQ 3^8)");
    println!();
    println!("backends (v0.2):");
    println!("  cpu    — pure-Rust tensor engine (default, always available)");
    println!("  cuda   — cudarc directly (cuBLAS SGEMM + NVRTC elementwise kernels); needs libcuda + GPU at runtime");
    println!(
        "  webgpu — wgpu + hand-written WGSL; wasm32 target (async readback implemented in v0.2)"
    );
    println!();
    println!("weights (~3.19 GB, ResembleAI/chatterbox): t3_cfg.safetensors, s3gen.safetensors,");
    println!("  ve.safetensors, tokenizer.json, conds.pt — see `chatterbox-rs download --dry-run`");
    println!();
    println!("v0.2 status: all pipeline modules are real forwards (Conformer, CFM U-Net,");
    println!("  S3TokenizerV2 encoder, HiFT upsample stack, CAMPPlus, wasm async readback,");
    println!("  cudarc elementwise kernels). Remaining: conds.pt (torch pickle, use a");
    println!("  reference WAV), Perth watermark (omitted), wasm weight-fetch path,");
    println!("  Meanflow/Turbo mode, long-audio tokenizer sliding window (see README.md).");
    Ok(())
}
