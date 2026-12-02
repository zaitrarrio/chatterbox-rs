//! Stage probe for the Turbo pipeline (run with real weights):
//!
//! ```sh
//! cargo run --release -p chatterbox-cli --example stage_probe_turbo -- \
//!   --weights weights-turbo --voice weights/ref6.wav \
//!   --text "Hello world" --max-tokens 8 --out weights-turbo/probe_out.wav
//! ```
//!
//! Loads the Turbo pipeline, prepares conditionals, runs T3 with a
//! CAPPED token count, then S3Gen meanflow + HiFT, logging per-stage
//! timings and a finite-audio check. The reference in this repo
//! (`weights/ref6.wav`) is a 6 s sine tone, NOT a human voice, so this
//! probe proves the pipeline runs end-to-end and how fast — not voice
//! quality, and EOS/babbling behaviour with a tone reference is
//! expected to be poor.

use chatterbox_core::config::GenerationConfig;
use chatterbox_core::turbo::{ChatterboxTurboTTS, TurboVariant};
use std::path::PathBuf;
use std::time::Instant;

fn arg(args: &[String], name: &str, default: &str) -> String {
    for (i, a) in args.iter().enumerate() {
        if a == name {
            if let Some(v) = args.get(i + 1) {
                return v.clone();
            }
        }
        if let Some(v) = a.strip_prefix(&format!("{name}=")) {
            return v.to_string();
        }
    }
    default.to_string()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let weights = arg(&args, "--weights", "weights-turbo");
    let voice = arg(&args, "--voice", "weights/ref6.wav");
    let text = arg(&args, "--text", "Hello world");
    let max_tokens: usize = arg(&args, "--max-tokens", "8").parse()?;
    let out = arg(&args, "--out", "weights-turbo/probe_out.wav");
    let variant = match arg(&args, "--model", "turbo").as_str() {
        "nano" => TurboVariant::Nano,
        _ => TurboVariant::Turbo,
    };

    let t0 = Instant::now();
    let tts = ChatterboxTurboTTS::load(&PathBuf::from(&weights), variant)?;
    println!("stage load: {:.2}s", t0.elapsed().as_secs_f32());

    let t0 = Instant::now();
    let (cond, ref_dict) = tts.prepare_conditionals(&PathBuf::from(&voice))?;
    println!(
        "stage prepare_conditionals: {:.2}s (prompt emb {:?}, prompt tokens {})",
        t0.elapsed().as_secs_f32(),
        cond.cond_prompt_speech_emb.shape,
        ref_dict.prompt_token.len()
    );

    let text_norm = chatterbox_core::tokenizer::punc_norm_turbo(&text);
    let text_ids = tts.tokenizer.encode(&text_norm)?;
    println!("bpe: {text_norm:?} -> {text_ids:?}");

    let mut gen = GenerationConfig::turbo();
    gen.max_new_tokens = max_tokens;
    let t0 = Instant::now();
    let mut tokens = tts.t3.generate_turbo(&text_ids, &cond, &gen, 0)?;
    let t3_secs = t0.elapsed().as_secs_f32();
    println!(
        "stage t3 generate: {:.2}s for {} tokens ({:.2}s/token)",
        t3_secs,
        tokens.len(),
        t3_secs / tokens.len().max(1) as f32
    );
    tokens = chatterbox_core::sampling::drop_invalid_tokens(&tokens);
    println!("valid speech tokens: {} {:?}", tokens.len(), tokens);
    tokens.extend([chatterbox_core::config::S3GEN_SIL; 3]);

    let t0 = Instant::now();
    let mel = tts.s3gen.tokens_to_mel(&tokens, &ref_dict)?;
    println!(
        "stage s3gen tokens_to_mel (meanflow, {} steps): {:.2}s, mel {:?}",
        tts.cfg.s3gen.cfm_steps,
        t0.elapsed().as_secs_f32(),
        mel.shape
    );

    let t0 = Instant::now();
    let mut wav = tts.vocoder.forward(&mel)?;
    chatterbox_core::vocoder::trim_fade(&mut wav, chatterbox_core::config::S3GEN_SR);
    println!(
        "stage vocoder: {:.2}s, {} samples ({:.2}s audio)",
        t0.elapsed().as_secs_f32(),
        wav.len(),
        wav.len() as f32 / 24_000.0
    );

    let finite = wav.iter().all(|v| v.is_finite());
    let peak = wav.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len().max(1) as f32).sqrt();
    println!("audio finite: {finite}, peak: {peak:.4}, rms: {rms:.4}");
    anyhow::ensure!(finite, "non-finite audio produced");
    chatterbox_core::audio::write_wav(
        &PathBuf::from(&out),
        &wav,
        chatterbox_core::config::S3GEN_SR,
    )?;
    println!("wrote {out}");
    Ok(())
}
