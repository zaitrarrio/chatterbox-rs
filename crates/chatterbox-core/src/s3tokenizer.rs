//! S3TokenizerV2 — reference audio → speech tokens (25 tok/s).
//!
//! Upstream: external pip package `s3tokenizer` 0.3.0
//! (`s3tokenizer/model_v2.py`); weights ship inside `s3gen.safetensors`
//! under the `tokenizer.` prefix. Encoder: Conv1d(128→1280, k3, s2) → GELU
//! → Conv1d(1280→1280, k3, s2) → GELU → 6 ResidualAttentionBlocks
//! (n_state 1280, 20 heads, RoPE) → FSQ quantizer (level 3, 8 dims → 6561
//! codes).
//!
//! v0.1 status:
//! - **FSQ is REAL** (pure arithmetic, no learned codebook): `fsq_encode`
//!   maps a [T, 8] float latent to token ids, `fsq_decode` inverts it.
//!   Verified against the 3^8=6561 codebook bounds in tests.
//! - The mel frontend (`audio::log_mel_128`) is real.
//! - The conv/attention encoder forward is a SHAPE-ONLY skeleton
//!   (`AudioEncoderV2::forward` returns `NotImplemented` until the
//!   `tokenizer.` weights are mapped in v0.2); the module shapes and the
//!   tokenize entry point (`tokenize_wav`) are wired so the pipeline fails
//!   loudly rather than silently.

use crate::config::S3_SR;
use crate::error::{ChatterboxError, Result};
use crate::tensor::Tensor;

/// FSQ levels: 3 per dim, 8 dims → 3^8 = 6561 codes.
pub const FSQ_LEVELS: [i64; 8] = [3; 8];
pub const FSQ_DIM: usize = 8;

/// FSQ encode: bound each dim to [-1, 1] (tanh), scale to [0, 2], round to
/// {0, 1, 2}, then flatten as a base-3 number → token id in [0, 6561).
///
/// Input: [T, 8] latent (the encoder's projected output, already tanh-ed
/// in the real model — the bound here mirrors `FSQCodebook`'s
/// `tanh` + `round_ste` path). Returns one token id per row.
pub fn fsq_encode(latent: &Tensor) -> Result<Vec<i64>> {
    if latent.ndim() != 2 || latent.shape[1] != FSQ_DIM {
        return Err(ChatterboxError::Shape(format!(
            "fsq_encode needs [T, 8], got {:?}",
            latent.shape
        )));
    }
    let mut tokens = Vec::with_capacity(latent.shape[0]);
    for row in latent.data.chunks(FSQ_DIM) {
        let mut code: i64 = 0;
        for (i, &x) in row.iter().enumerate() {
            let bounded = x.tanh(); // [-1, 1]
            let scaled = (bounded + 1.0) / 2.0 * 2.0; // [0, 2]
            let q = scaled.round().clamp(0.0, 2.0) as i64;
            code += q * 3i64.pow(i as u32);
        }
        tokens.push(code);
    }
    Ok(tokens)
}

/// FSQ decode: token id → [8] dequantized values in [-1, 1].
pub fn fsq_decode(token: i64) -> [f32; FSQ_DIM] {
    let mut out = [0.0f32; FSQ_DIM];
    let mut rem = token;
    for o in out.iter_mut() {
        let q = rem % 3;
        rem /= 3;
        *o = q as f32 / 2.0 * 2.0 - 1.0; // {0,1,2} → {-1, 0, 1}
    }
    out
}

/// S3TokenizerV2 encoder — shape skeleton for v0.1.
pub struct AudioEncoderV2 {
    /// Conv1d(128→1280, k3, s2) weight [1280, 128, 3].
    pub conv1_weight: Option<Tensor>,
    /// Conv1d(1280→1280, k3, s2) weight [1280, 1280, 3].
    pub conv2_weight: Option<Tensor>,
    /// FSQ projection to 8 dims [1280, 8].
    pub fsq_proj_weight: Option<Tensor>,
}

impl AudioEncoderV2 {
    pub fn unloaded() -> Self {
        Self {
            conv1_weight: None,
            conv2_weight: None,
            fsq_proj_weight: None,
        }
    }

    /// Encode 128-bin log-mel frames [T_mel, 128] → speech token ids.
    /// v0.1: returns `NotImplemented` until the `tokenizer.` weights are
    /// mapped (the FSQ math above is the only part that needs no weights).
    pub fn forward(&self, _mel: &Tensor) -> Result<Vec<i64>> {
        crate::error::unimplemented(
            "S3TokenizerV2 encoder forward needs tokenizer.* weights from s3gen.safetensors (v0.2: map conv/attention weights; FSQ encode/decode already implemented)",
        )
    }
}

/// Tokenize a 16 kHz waveform into speech token ids (≤150 for a 6 s prompt).
/// `max_len` truncates (upstream truncates mel to `max_len * 4` frames).
pub fn tokenize_wav(wav_16k: &[f32], max_len: usize, encoder: &AudioEncoderV2) -> Result<Vec<i64>> {
    let _ = S3_SR;
    let mel = crate::audio::log_mel_128(wav_16k);
    let max_frames = max_len * 4;
    let mel = if mel.len() > max_frames {
        mel[..max_frames].to_vec()
    } else {
        mel
    };
    let n_frames = mel.len();
    let mut data = Vec::with_capacity(n_frames * 128);
    for row in mel {
        data.extend_from_slice(&row);
    }
    let mel_t = Tensor::new(vec![n_frames, 128], data)?;
    let mut tokens = encoder.forward(&mel_t)?;
    tokens.truncate(max_len);
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPEECH_VOCAB_SIZE;

    #[test]
    fn fsq_roundtrip() {
        // All-zero latent → all dims decode to 0 → token = 1*3^0+...+1*3^7.
        let latent = Tensor::zeros(vec![4, 8]);
        let toks = fsq_encode(&latent).unwrap();
        let expected: i64 = (0..8).map(|i| 3i64.pow(i)).sum();
        assert_eq!(toks, vec![expected; 4]);
        let dec = fsq_decode(expected);
        assert_eq!(dec, [0.0; 8]);
    }

    #[test]
    fn fsq_bounds() {
        // Extreme latents saturate to the codebook corners.
        let latent = Tensor::new(
            vec![2, 8],
            vec![100.0; 8].into_iter().chain(vec![-100.0; 8]).collect(),
        )
        .unwrap();
        let toks = fsq_encode(&latent).unwrap();
        assert_eq!(toks[0], 6560); // all 2s
        assert_eq!(toks[1], 0); // all 0s
        assert!(toks
            .iter()
            .all(|&t| t >= 0 && (t as usize) < SPEECH_VOCAB_SIZE));
    }

    #[test]
    fn fsq_decode_encode_inverse() {
        for tok in [0i64, 1, 1234, 6560, 4299] {
            let dec = fsq_decode(tok);
            let latent = Tensor::new(vec![1, 8], dec.to_vec()).unwrap();
            // tanh(±1) ≈ ±0.76 → rounds back to the same corner codes.
            let back = fsq_encode(&latent).unwrap();
            assert_eq!(back[0], tok, "token {tok}");
        }
    }
}
