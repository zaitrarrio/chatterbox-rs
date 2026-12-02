//! Turbo / Nano pipeline: `ChatterboxTurboTTS`.
//!
//! Upstream: `src/chatterbox/tts_turbo.py` (`ChatterboxTurboTTS`).
//!
//! Flow:
//! 1. `prepare_conditionals(ref_wav)`: ref must be **> 5 s** (upstream
//!    assert); loudness-normalize to **−27 LUFS** (approximation — see
//!    `norm_loudness_db`); VoiceEncoder embedding over the full 16 kHz
//!    ref; S3TokenizerV2 prompt tokens over the first 15 s @ 16 kHz,
//!    truncated to **375**; S3Gen `RefDict` over the first 10 s @ 24 kHz.
//!    The T3 cond is speaker (1) + raw prompt embeddings (≤375) — no
//!    perceiver, no emotion (`emotion_adv` is stored as 0.0 and ignored).
//! 2. `generate(text, cond, ref_dict)`: Turbo `punc_norm` → GPT-2 BPE
//!    → `Gpt2T3::generate_turbo` (no CFG/min_p) → drop invalid tokens
//!    (< 6561) → append 3 × silence 4299 → S3Gen meanflow
//!    (`tokens_to_mel`, 2 steps) → HiFT vocode → trim_fade → 24 kHz wav.
//!
//! Unsupported upstream knobs (`cfg_weight > 0`, `exaggeration > 0`,
//! `min_p > 0`) are warned about on stderr and ignored, exactly as
//! upstream logs a warning and ignores them. No Perth watermark is
//! reproduced (see `pipeline.rs`).

use crate::audio::{read_wav, resample_linear};
use crate::conditioning::{CampPlus, VoiceEncoder};
use crate::config::{
    ChatterboxConfig, GenerationConfig, S3GEN_SIL, S3GEN_SR, S3_SR, TURBO_DEC_COND_LEN,
    TURBO_ENC_COND_LEN, TURBO_MIN_REF_SECS, TURBO_TARGET_LUFS,
};
use crate::error::{ChatterboxError, Result};
use crate::s3gen::{RefDict, S3Gen};
use crate::s3tokenizer::AudioEncoderV2;
use crate::t3::T3Cond;
use crate::t3_gpt2::Gpt2T3;
use crate::tokenizer::{punc_norm_turbo, Gpt2BpeTokenizer};
use crate::vocoder::HiftGenerator;
use crate::weights::{MmapWeights, WeightFiles};
use std::path::Path;

/// Turbo / Nano variant selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboVariant {
    Turbo,
    Nano,
}

impl TurboVariant {
    /// CLI spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            TurboVariant::Turbo => "turbo",
            TurboVariant::Nano => "nano",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "turbo" => Ok(TurboVariant::Turbo),
            "nano" => Ok(TurboVariant::Nano),
            other => Err(ChatterboxError::Other(format!(
                "unknown model {other:?} (expected turbo or nano)"
            ))),
        }
    }

    /// T3 checkpoint filename for this variant.
    pub fn t3_filename(&self) -> &'static str {
        match self {
            TurboVariant::Turbo => "t3_turbo_v1.safetensors",
            TurboVariant::Nano => "t3_nano_v1.safetensors",
        }
    }

    /// Whole-pipeline config for this variant.
    pub fn config(&self) -> ChatterboxConfig {
        match self {
            TurboVariant::Turbo => ChatterboxConfig::turbo(),
            TurboVariant::Nano => ChatterboxConfig::nano(),
        }
    }
}

/// Loudness normalization (upstream `ChatterboxTurboTTS.norm_loudness`,
/// pyloudnorm BS.1770 integrated loudness to −27 LUFS).
///
/// Approximation: this port has no BS.1770 K-weighting filter, so it
/// estimates loudness as `20·log10(RMS) − 0.691` dB (the K-weighting
/// offset for speech-like content) and applies the corresponding linear
/// gain. Documented as approximate in README/VERIFICATION; exact
/// pyloudnorm parity is not required by the spec. Silent input is
/// returned unchanged; non-finite gain is skipped (upstream prints a
/// warning and skips in the same situation).
pub fn norm_loudness_db(wav: &[f32], target_lufs: f32) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    let ms: f32 = wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32;
    let rms = ms.sqrt();
    if rms <= 0.0 || !rms.is_finite() {
        return wav.to_vec();
    }
    let loudness = 20.0 * rms.log10() - 0.691;
    let gain_db = target_lufs - loudness;
    let gain = 10.0f32.powf(gain_db / 20.0);
    if !gain.is_finite() || gain <= 0.0 {
        return wav.to_vec();
    }
    wav.iter().map(|v| v * gain).collect()
}

/// The full Turbo / Nano TTS pipeline.
pub struct ChatterboxTurboTTS {
    pub cfg: ChatterboxConfig,
    pub variant: TurboVariant,
    pub tokenizer: Gpt2BpeTokenizer,
    pub t3: Gpt2T3,
    pub s3gen: S3Gen,
    pub vocoder: HiftGenerator,
    pub voice_encoder: VoiceEncoder,
    pub s3_tokenizer: AudioEncoderV2,
    pub campplus: CampPlus,
}

impl ChatterboxTurboTTS {
    /// Load the pipeline from a weights directory. Every missing file is
    /// reported by name; nothing is faked. `s3gen.safetensors` holds
    /// S3Gen (standard) weights for the vocoder / S3 tokenizer /
    /// CAMPPlus; `s3gen_meanflow.safetensors` holds the meanflow S3Gen
    /// (`flow.*` + `time_embed_mixer`).
    pub fn load(weights_dir: &Path, variant: TurboVariant) -> Result<Self> {
        let cfg = variant.config();
        let files = WeightFiles::new_for(weights_dir, variant);
        let missing = files.missing();
        if !missing.is_empty() {
            let names: Vec<String> = missing
                .iter()
                .map(|(n, size, _)| format!("{n} ({size} bytes)"))
                .collect();
            return Err(ChatterboxError::WeightsNotFound(format!(
                "missing {} in {}: {}. Run `chatterbox-rs download --model {}`.",
                names.len(),
                weights_dir.display(),
                names.join(", "),
                variant.as_str()
            )));
        }
        let tokenizer = Gpt2BpeTokenizer::load(weights_dir)?;
        let t3_w = MmapWeights::open(&files.t3_turbo_path(variant))?;
        let t3 = Gpt2T3::from_weights(cfg.t3.clone(), &t3_w)?;
        let s3_w = MmapWeights::open(&files.s3gen_path())?;
        let vocoder = HiftGenerator::from_weights(cfg.vocoder.clone(), &s3_w)?;
        let s3_tokenizer = AudioEncoderV2::from_weights(&s3_w)?;
        let campplus = CampPlus::from_weights(&s3_w)?;
        let mf_w = MmapWeights::open(&files.s3gen_meanflow_path())?;
        let s3gen = S3Gen::from_weights(cfg.s3gen.clone(), &mf_w)?;
        if s3gen.decoder.time_embed_mixer.is_none() {
            return Err(ChatterboxError::WeightLoad(
                "s3gen_meanflow.safetensors has no flow.decoder.estimator.time_embed_mixer.weight — not a meanflow checkpoint".into(),
            ));
        }
        let ve_w = MmapWeights::open(&files.ve_path())?;
        let voice_encoder = VoiceEncoder::from_weights(&ve_w)?;
        Ok(Self {
            cfg,
            variant,
            tokenizer,
            t3,
            s3gen,
            vocoder,
            voice_encoder,
            s3_tokenizer,
            campplus,
        })
    }

    /// Prepare conditioning from a reference wav file (any sample rate).
    pub fn prepare_conditionals(&self, ref_wav_path: &Path) -> Result<(T3Cond, RefDict)> {
        let (wav, sr) = read_wav(ref_wav_path)?;
        self.prepare_conditionals_from_samples(&wav, sr)
    }

    /// Prepare conditioning from raw samples + sample rate
    /// (upstream `tts_turbo.py:prepare_conditionals`).
    pub fn prepare_conditionals_from_samples(
        &self,
        wav: &[f32],
        sr: u32,
    ) -> Result<(T3Cond, RefDict)> {
        let duration = wav.len() as f32 / sr as f32;
        if duration <= TURBO_MIN_REF_SECS {
            return Err(ChatterboxError::Audio(format!(
                "Audio prompt must be longer than 5 seconds! (got {duration:.2}s)"
            )));
        }
        // 24 kHz ref, loudness-normalized, truncated to 10 s for S3Gen.
        let wav24_full = resample_linear(wav, sr, S3GEN_SR);
        let wav24_norm = norm_loudness_db(&wav24_full, TURBO_TARGET_LUFS);
        let wav24_10s: Vec<f32> = wav24_norm
            .iter()
            .take(TURBO_DEC_COND_LEN)
            .copied()
            .collect();
        let ref_dict = RefDict::from_ref_wav(
            &wav24_10s,
            &self.cfg.s3gen,
            &self.s3_tokenizer,
            &self.campplus,
        )?;
        // 16 kHz ref (from the normalized 24 kHz audio, as upstream
        // resamples the normalized clip).
        let wav16_full = resample_linear(&wav24_norm, S3GEN_SR, S3_SR);
        // Voice-encoder speaker embedding over the full 16 kHz ref
        // (upstream passes the whole clip, unlike English's 6 s cap).
        let speaker_emb = self.voice_encoder.embed_wav_16k(&wav16_full)?;
        // Speech cond prompt tokens: first 15 s @ 16 kHz, ≤375 tokens.
        let wav16_enc: Vec<f32> = wav16_full
            .iter()
            .take(TURBO_ENC_COND_LEN)
            .copied()
            .collect();
        let prompt_tokens = crate::s3tokenizer::tokenize_wav(
            &wav16_enc,
            self.cfg.t3.speech_cond_prompt_len,
            &self.s3_tokenizer,
        )?;
        let prompt_emb = self.t3.speech_emb.forward_ids(&[prompt_tokens])?;
        let cond = T3Cond {
            speaker_emb,
            cond_prompt_speech_emb: prompt_emb,
            // Turbo has no emotion conditioning; generate() warns and
            // ignores any non-zero exaggeration.
            emotion_adv: 0.0,
        };
        Ok((cond, ref_dict))
    }

    /// Full synthesis: text + conditionals → 24 kHz f32 wav.
    /// `gen` is copied and forced to the Turbo-supported subset
    /// (cfg_weight/min_p/emotion_adv → 0, with an upstream-style
    /// warning when the caller asked for a non-zero value).
    pub fn generate(
        &self,
        text: &str,
        cond: &T3Cond,
        ref_dict: &RefDict,
        gen: &GenerationConfig,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let mut gen = gen.clone();
        if gen.cfg_weight > 0.0 || gen.emotion_adv > 0.0 || gen.min_p > 0.0 {
            eprintln!(
                "warning: CFG, min_p and exaggeration are not supported by the {} version and will be ignored.",
                if self.variant == TurboVariant::Turbo {
                    "Turbo"
                } else {
                    "Nano"
                }
            );
            gen.cfg_weight = 0.0;
            gen.emotion_adv = 0.0;
            gen.min_p = 0.0;
        }
        let text = punc_norm_turbo(text);
        let text_ids = self.tokenizer.encode(&text)?;
        let mut tokens = self.t3.generate_turbo(&text_ids, cond, &gen, seed)?;
        tokens = crate::sampling::drop_invalid_tokens(&tokens);
        if tokens.is_empty() {
            return Err(ChatterboxError::Other(
                "Turbo T3 produced no valid speech tokens".into(),
            ));
        }
        // Append 3 × silence (upstream `generate`).
        tokens.extend([S3GEN_SIL; 3]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_loudness_targets_minus_27() {
        // RMS 0.5 → loudness ≈ -6.71 dB; gain to -27 dB ≈ 0.0965.
        let wav = vec![0.5f32; 16000];
        let out = norm_loudness_db(&wav, -27.0);
        let ms: f32 = out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32;
        let loudness = 20.0 * ms.sqrt().log10() - 0.691;
        assert!((loudness - (-27.0)).abs() < 0.01, "loudness {loudness}");
    }

    #[test]
    fn norm_loudness_silence_unchanged() {
        let wav = vec![0.0f32; 100];
        assert_eq!(norm_loudness_db(&wav, -27.0), wav);
    }

    #[test]
    fn variant_filenames_and_configs() {
        assert_eq!(TurboVariant::Turbo.t3_filename(), "t3_turbo_v1.safetensors");
        assert_eq!(TurboVariant::Nano.t3_filename(), "t3_nano_v1.safetensors");
        assert_eq!(TurboVariant::parse("nano").unwrap(), TurboVariant::Nano);
        assert!(TurboVariant::parse("standard").is_err());
        let cfg = TurboVariant::Nano.config();
        assert_eq!(cfg.t3.gpt2.hidden_size, 768);
        assert!(cfg.s3gen.meanflow);
        assert_eq!(cfg.s3gen.cfm_steps, 2);
    }

    #[test]
    fn load_missing_weights_errors() {
        let r =
            ChatterboxTurboTTS::load(Path::new("/nonexistent/weights-turbo"), TurboVariant::Turbo);
        assert!(matches!(r, Err(ChatterboxError::WeightsNotFound(_))));
    }
}
