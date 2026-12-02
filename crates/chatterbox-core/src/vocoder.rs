//! HiFT vocoder — mel → waveform (neural source-filter + iSTFT).
//!
//! Upstream: `models/s3gen/hifigan.py` (`HiFTGenerator`),
//! `f0_predictor.py` (`ConvRNNF0Predictor`). HiFTNet: NSF + iSTFTNet.
//! Config: sr 24000, upsample [8, 5, 3] (120×), kernels [16, 11, 7],
//! source resblock kernels [7, 7, 11], dilations [[1,3,5]] × 3,
//! iSTFT n_fft 16 / hop 4 (4×) → total 480× = mel hop.
//! in_channels 80, base 512, nb_harmonics 8, audio_limit 0.99.
//!
//! v0.1 status:
//! - **iSTFT is REAL** (`istft_mel` via `fft::istft`, tested).
//! - **Snake activation is REAL** (`Tensor::snake`).
//! - **Weight-norm fusion is REAL** (`weights::get_weight_norm_fused`).
//! - **SineGen source is REAL math** (`sine_harmonics`): F0 → sine
//!   harmonics + noise branch, with the 10 Hz voiced threshold.
//! - The upsample ResBlock stack + F0 predictor forwards are SHAPE-ONLY
//!   skeletons (`NotImplemented`) — conv-transpose + ResBlock weights are
//!   v0.2 items. `vocode` therefore fails loudly without them.
//!
//! Non-determinism note (upstream): the source module draws uniform phase
//! and Gaussian noise, so HiFT output is non-deterministic by design —
//! exact bit-match with upstream is impossible, only statistical match.

use crate::config::VocoderConfig;
use crate::error::Result;
use crate::fft::{istft, C32};
use crate::sampling::Rng;
use crate::tensor::Tensor;

/// SineGen: F0 (Hz, per mel frame) → sine harmonics at audio rate.
/// Returns [nb_harmonics+1, samples] (last row is the noise branch).
/// `upsample`: audio samples per mel frame (480).
pub fn sine_harmonics(
    f0: &[f32],
    upsample: usize,
    nb_harmonics: usize,
    sine_amp: f32,
    noise_std: f32,
    voiced_threshold: f32,
    rng: &mut Rng,
) -> Vec<Vec<f32>> {
    let n_frames = f0.len();
    let n_samples = n_frames * upsample;
    // Upsample F0 by repetition (upstream uses interpolate).
    let mut f0_up = Vec::with_capacity(n_samples);
    for &f in f0 {
        for _ in 0..upsample {
            f0_up.push(f);
        }
    }
    // Phase accumulation: phase[t] = 2π · cumsum(f0 / sr).
    let sr = 24_000.0f32;
    let mut phase = vec![0.0f32; n_samples];
    let mut acc = 0.0f32;
    // Random initial phase (upstream: uniform).
    let prev = rng.next_f32() * 2.0 * std::f32::consts::PI;
    for (i, &f) in f0_up.iter().enumerate() {
        acc += 2.0 * std::f32::consts::PI * f / sr;
        phase[i] = prev + acc;
    }
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(nb_harmonics + 1);
    for h in 1..=nb_harmonics {
        let row: Vec<f32> = phase
            .iter()
            .zip(f0_up.iter())
            .map(|(&p, &f)| {
                if f < voiced_threshold {
                    0.0
                } else {
                    (p * h as f32).sin() * sine_amp
                }
            })
            .collect();
        out.push(row);
    }
    // Noise branch.
    let noise: Vec<f32> = (0..n_samples)
        .map(|_| rng.next_normal() * noise_std)
        .collect();
    out.push(noise);
    out
}

/// iSTFT for HiFT's conv_post output: magnitude `exp(x[:, :9])`,
/// phase `sin(x[:, 9:])`, n_fft 16, hop 4.
/// `post`: [1, 18, T_frames] (9 mag + 9 phase channels) → waveform.
pub fn istft_from_post(post: &Tensor, cfg: &VocoderConfig) -> Result<Vec<f32>> {
    if post.ndim() != 3 || post.shape[0] != 1 || post.shape[1] != 18 {
        return Err(crate::error::ChatterboxError::Shape(format!(
            "istft_from_post needs [1, 18, T], got {:?}",
            post.shape
        )));
    }
    let t = post.shape[2];
    let n_fft = cfg.istft_n_fft;
    let half = n_fft / 2 + 1; // 9
    let mut spec: Vec<Vec<C32>> = Vec::with_capacity(t);
    for ti in 0..t {
        let mut frame = Vec::with_capacity(half);
        for k in 0..half {
            let mag = post.data[k * t + ti].exp();
            let ph = post.data[(9 + k) * t + ti].sin();
            // magnitude * (cos(phase) + i sin(phase)); upstream stores
            // phase as sin only and reconstructs via ISTFT magnitude/phase.
            frame.push(C32::new(mag * (1.0 - ph * ph).sqrt().max(0.0), mag * ph));
        }
        spec.push(frame);
    }
    let wav = istft(&spec, n_fft, cfg.istft_hop);
    Ok(wav
        .into_iter()
        .map(|x| x.clamp(-cfg.audio_limit, cfg.audio_limit))
        .collect())
}

/// HiFT generator — shape skeleton for v0.1.
pub struct HiftGenerator {
    pub cfg: VocoderConfig,
}

impl HiftGenerator {
    pub fn new(cfg: VocoderConfig) -> Self {
        Self { cfg }
    }

    /// mel [1, T, 80] → waveform @24kHz. v0.1: `NotImplemented`
    /// (upsample ResBlock stack needs HiFT weights).
    pub fn forward(&self, _mel: &Tensor) -> Result<Vec<f32>> {
        crate::error::unimplemented(
            "HiFTGenerator forward needs hift.* weights from s3gen.safetensors (v0.2: conv-transpose upsample + ResBlocks + Snake)",
        )
    }
}

/// Post-processing fade-in (upstream `S3Token2Wav`): first 40 ms faded in
/// with a cosine `trim_fade` to suppress reference spillover.
pub fn trim_fade(wav: &mut [f32], sample_rate: u32) {
    let n_trim = (sample_rate / 50) as usize; // 480 @ 24kHz
    let n = n_trim.min(wav.len());
    for (i, w_i) in wav.iter_mut().take(n).enumerate() {
        let w = 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / n as f32).cos();
        *w_i *= w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_harmonics_unvoiced_is_zero() {
        let mut rng = Rng::new(1);
        let f0 = vec![0.0; 4]; // below 10 Hz threshold
        let rows = sine_harmonics(&f0, 480, 8, 0.1, 0.003, 10.0, &mut rng);
        assert_eq!(rows.len(), 9);
        assert!(rows[..8].iter().flatten().all(|&x| x == 0.0));
        assert_eq!(rows[8].len(), 4 * 480);
    }

    #[test]
    fn sine_harmonics_voiced_bounded() {
        let mut rng = Rng::new(2);
        let f0 = vec![120.0; 2];
        let rows = sine_harmonics(&f0, 480, 8, 0.1, 0.003, 10.0, &mut rng);
        assert!(rows[..8].iter().flatten().all(|&x| x.abs() <= 0.10001));
    }

    #[test]
    fn istft_from_post_shape() {
        let cfg = VocoderConfig::default();
        let post = Tensor::rand(vec![1, 18, 10], 5, -1.0, 1.0);
        let wav = istft_from_post(&post, &cfg).unwrap();
        // (10-1)*4 + 16 = 52 samples.
        assert_eq!(wav.len(), 52);
        assert!(wav.iter().all(|&x| x.abs() <= 0.99));
    }

    #[test]
    fn trim_fade_ramps() {
        let mut wav = vec![1.0f32; 1000];
        trim_fade(&mut wav, 24_000);
        assert!(wav[0] < 0.01);
        assert!((wav[480] - 1.0).abs() < 1e-6);
        assert!((wav[999] - 1.0).abs() < 1e-6);
    }
}
