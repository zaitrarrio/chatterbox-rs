//! Stage timing probe for the real-weights pipeline (v0.2 integration).
//! Not part of the shipped CLI: loads the pipeline, prepares conditionals
//! from a reference wav, generates a few T3 tokens, and runs S3Gen +
//! vocoder on them, printing wall time per stage. Run detached:
//!   cargo build --release --example stage_probe -p chatterbox-core
//!   nohup ./target/release/examples/stage_probe <weights> <ref.wav> > /tmp/probe.log 2>&1 &
//! Delete after the v0.2 verification run if it proves unnecessary.

use chatterbox_core::config::{ChatterboxConfig, GenerationConfig};
use chatterbox_core::pipeline::ChatterboxTTS;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let weights = args.get(1).map(|s| s.as_str()).unwrap_or("weights");
    let ref_wav = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/ref.wav");
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);

    let t0 = Instant::now();
    let tts = ChatterboxTTS::load(Path::new(weights), ChatterboxConfig::default())?;
    println!("[{:.1}s] load OK", t0.elapsed().as_secs_f32());

    let t1 = Instant::now();
    let (cond, ref_dict) = tts.prepare_conditionals(Path::new(ref_wav))?;
    println!(
        "[{:.1}s] prepare_conditionals OK (+{:.1}s) prompt_tokens={} prompt_mel_frames={} emb={:?}",
        t0.elapsed().as_secs_f32(),
        t1.elapsed().as_secs_f32(),
        ref_dict.prompt_token.len(),
        ref_dict.prompt_feat.shape[1],
        ref_dict.embedding.shape,
    );

    let gen = GenerationConfig {
        max_new_tokens: max_tokens,
        ..Default::default()
    };
    let t2 = Instant::now();
    let text_ids = tts.tokenizer.encode("Hello world")?;
    let tokens = tts.t3.generate(&text_ids, &cond, &gen, 0)?;
    println!(
        "[{:.1}s] T3 generate {} tokens (+{:.1}s, {:.2}s/token): {:?}",
        t0.elapsed().as_secs_f32(),
        tokens.len(),
        t2.elapsed().as_secs_f32(),
        t2.elapsed().as_secs_f32() / tokens.len().max(1) as f32,
        tokens,
    );

    let t3 = Instant::now();
    let mel = tts.s3gen.tokens_to_mel_seeded(&tokens, &ref_dict, 0)?;
    println!(
        "[{:.1}s] tokens_to_mel OK (+{:.1}s) mel shape {:?}",
        t0.elapsed().as_secs_f32(),
        t3.elapsed().as_secs_f32(),
        mel.shape,
    );

    let t4 = Instant::now();
    let wav = tts.vocoder.forward(&mel)?;
    println!(
        "[{:.1}s] vocoder OK (+{:.1}s) wav samples={} ({:.2}s audio)",
        t0.elapsed().as_secs_f32(),
        t4.elapsed().as_secs_f32(),
        wav.len(),
        wav.len() as f32 / 24_000.0,
    );
    let finite = wav.iter().all(|x| x.is_finite());
    let peak = wav.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    println!("wav finite={finite} peak={peak:.4}");
    Ok(())
}
