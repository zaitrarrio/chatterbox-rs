//! Top-level pipeline: `ChatterboxTTS`.
//!
//! Upstream: `src/chatterbox/tts.py` (`ChatterboxTTS.generate`).
//!
//! Flow:
//! 1. `prepare_conditionals(ref_wav)`: VoiceEncoder embedding (16 kHz,
//!    first 6 s) + S3TokenizerV2 prompt tokens (≤150) → `T3Cond`
//!    (via Perceiver) + S3Gen `RefDict` (10 s 24 kHz ref).
//! 2. `generate(text, cond)`: punc_norm → EnTokenizer → T3.generate
//!    (CFG sampling) → drop invalid tokens → S3Gen.tokens_to_mel →
//!    HiFT vocode → trim_fade → 24 kHz f32 wav.
//! 3. Built-in voice: `conds.pt` ships precomputed conditionals; v0.1
//!    does NOT parse torch pickle — the CLI/wasm must supply a reference
//!    wav, or the pipeline errors clearly (see `ChatterboxTTS::load`).
//!
//! Perth watermark: NOT reproduced in v0.1 (separate neural model in the
//! `resemble-perth` repo). Outputs are unwatermarked; documented in README.

use crate::audio::{read_wav, resample_linear};
use crate::conditioning::{CampPlus, PerceiverResampler, VoiceEncoder};
use crate::config::{ChatterboxConfig, GenerationConfig, S3GEN_SR, S3_SR};
use crate::error::{ChatterboxError, Result};
use crate::s3gen::{RefDict, S3Gen};
use crate::s3tokenizer::AudioEncoderV2;
use crate::t3::{T3Cond, T3};
use crate::tokenizer::{punc_norm, EnTokenizer};
use crate::vocoder::HiftGenerator;
use crate::weights::{MmapWeights, WeightFiles};
use std::path::Path;

/// The full English TTS pipeline.
pub struct ChatterboxTTS {
    pub cfg: ChatterboxConfig,
    pub tokenizer: EnTokenizer,
    pub t3: T3,
    pub s3gen: S3Gen,
    pub vocoder: HiftGenerator,
    pub voice_encoder: VoiceEncoder,
    pub perceiver: PerceiverResampler,
    pub s3_tokenizer: AudioEncoderV2,
    pub campplus: CampPlus,
}

impl ChatterboxTTS {
    /// Load the pipeline from a weights directory. Every missing file is
    /// reported by name; nothing is faked.
    pub fn load(weights_dir: &Path, cfg: ChatterboxConfig) -> Result<Self> {
        let files = WeightFiles::new(weights_dir);
        let missing = files.missing();
        if !missing.is_empty() {
            let names: Vec<String> = missing
                .iter()
                .map(|(n, size, _)| format!("{n} ({size} bytes)"))
                .collect();
            return Err(ChatterboxError::WeightsNotFound(format!(
                "missing {} in {}: {}. Run `chatterbox-rs download`.",
                names.len(),
                weights_dir.display(),
                names.join(", ")
            )));
        }
        let tokenizer = EnTokenizer::load(&files.tokenizer_path())?;
        let t3_w = MmapWeights::open(&files.t3_path())?;
        let t3 = T3::from_weights(cfg.t3.clone(), &t3_w)?;
        // v0.2: every module loads its real weights. `t3_cfg` holds the
        // perceiver (`cond_enc.perceiver.*`); `s3gen.safetensors` holds
        // S3Gen (`flow.*`), HiFT (`mel2wav.*`), the S3 tokenizer
        // (`tokenizer.*`) and CAMPPlus (`speaker_encoder.*`);
        // `ve.safetensors` holds the VoiceEncoder LSTM (`lstm.*`, `proj.*`).
        let perceiver = PerceiverResampler::from_weights(&t3_w)?;
        let s3_w = MmapWeights::open(&files.s3gen_path())?;
        let s3gen = S3Gen::from_weights(cfg.s3gen.clone(), &s3_w)?;
        let vocoder = HiftGenerator::from_weights(cfg.vocoder.clone(), &s3_w)?;
        let s3_tokenizer = AudioEncoderV2::from_weights(&s3_w)?;
        let campplus = CampPlus::from_weights(&s3_w)?;
        let ve_w = MmapWeights::open(&files.ve_path())?;
        let voice_encoder = VoiceEncoder::from_weights(&ve_w)?;
        Ok(Self {
            cfg: cfg.clone(),
            tokenizer,
            t3,
            s3gen,
            vocoder,
            voice_encoder,
            perceiver,
            s3_tokenizer,
            campplus,
        })
    }

    /// Prepare conditioning from a reference wav file (any sample rate).
    pub fn prepare_conditionals(&self, ref_wav_path: &Path) -> Result<(T3Cond, RefDict)> {
        let (wav, sr) = read_wav(ref_wav_path)?;
        self.prepare_conditionals_from_samples(&wav, sr)
    }

    /// Prepare conditioning from raw samples + sample rate.
    pub fn prepare_conditionals_from_samples(
        &self,
        wav: &[f32],
        sr: u32,
    ) -> Result<(T3Cond, RefDict)> {
        // Voice encoder: first 6 s @ 16 kHz.
        let wav16 = resample_linear(wav, sr, S3_SR);
        let wav16_6s: Vec<f32> = wav16.iter().take(6 * S3_SR as usize).copied().collect();
        let speaker_emb = self.voice_encoder.embed_wav_16k(&wav16_6s)?;
        // S3 prompt tokens: first 6 s @ 16 kHz, ≤150 tokens.
        let prompt_tokens = crate::s3tokenizer::tokenize_wav(&wav16_6s, 150, &self.s3_tokenizer)?;
        // Embed prompt tokens + perceiver resample → [1, 32, 1024].
        let prompt_emb = self.t3.speech_emb.forward_ids(&[prompt_tokens])?;
        let prompt_emb = prompt_emb.reshape(vec![1, prompt_emb.shape[1], 1024])?;
        let cond_prompt_speech_emb = self.perceiver.forward(&prompt_emb)?;
        let cond = T3Cond {
            speaker_emb,
            cond_prompt_speech_emb,
            emotion_adv: self.cfg.generation.emotion_adv,
        };
        // S3Gen ref dict: first 10 s @ 24 kHz.
        let wav24 = resample_linear(wav, sr, S3GEN_SR);
        let wav24_10s: Vec<f32> = wav24.iter().take(10 * S3GEN_SR as usize).copied().collect();
        let ref_dict = RefDict::from_ref_wav(
            &wav24_10s,
            &self.cfg.s3gen,
            &self.s3_tokenizer,
            &self.campplus,
        )?;
        Ok((cond, ref_dict))
    }

    /// Full synthesis: text + conditionals → 24 kHz f32 wav.
    pub fn generate(
        &self,
        text: &str,
        cond: &T3Cond,
        ref_dict: &RefDict,
        gen: &GenerationConfig,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let text = punc_norm(text);
        let text_ids = self.tokenizer.encode(&text)?;
        let tokens = self.t3.generate(&text_ids, cond, gen, seed)?;
        let tokens = crate::sampling::drop_invalid_tokens(&tokens);
        if tokens.is_empty() {
            return Err(ChatterboxError::Other(
                "T3 produced no valid speech tokens".into(),
            ));
        }
        let mel = self.s3gen.tokens_to_mel(&tokens, ref_dict)?;
        let mut wav = self.vocoder.forward(&mel)?;
        crate::vocoder::trim_fade(&mut wav, S3GEN_SR);
        Ok(wav)
    }

    /// Convenience: synthesize from a reference wav file path.
    pub fn synthesize_file(
        &self,
        text: &str,
        ref_wav_path: &Path,
        gen: &GenerationConfig,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let (cond, ref_dict) = self.prepare_conditionals(ref_wav_path)?;
        self.generate(text, &cond, &ref_dict, gen, seed)
    }
}

/// Silence token padding used by Turbo (3 × 4299 appended after T3 tokens).
pub fn append_silence_tokens(tokens: &mut Vec<i64>) {
    tokens.extend([crate::config::S3GEN_SIL; 3]);
}

/// Max text length guard (upstream truncates long inputs in the app layer).
pub const MAX_TEXT_CHARS: usize = 2000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_missing_weights_errors() {
        let r = ChatterboxTTS::load(
            Path::new("/nonexistent/weights"),
            ChatterboxConfig::default(),
        );
        assert!(matches!(r, Err(ChatterboxError::WeightsNotFound(_))));
    }
}
