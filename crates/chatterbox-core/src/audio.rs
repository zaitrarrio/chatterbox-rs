//! Audio I/O and the three mel frontends.
//!
//! Upstream uses librosa (`center=True`, reflect padding) for the voice
//! encoder and torchaudio-style mels elsewhere. The three frontends differ:
//!
//! | Frontend | sr | n_fft | hop | bins | scale |
//! |---|---|---|---|---|---|
//! | VoiceEncoder | 16k | 400 | 160 | 40 | power (magnitude²), un-normalized |
//! | S3TokenizerV2 | 16k | 400 | 160 | 128 | log10, clamped, `(x+4)/4` |
//! | S3Gen ref | 24k | 1920 | 480 | 80 | log compression, fmax 8000, center=False |
//!
//! Mel filterbanks are built with the standard triangular construction
//! on the Hz scale, with librosa Slaney area normalization applied per
//! row (`enorm = 2 / (f_hi − f_lo)`), matching every upstream call site.

use crate::error::{ChatterboxError, Result};
use crate::fft::{hann_window, stft_mag};
use crate::tensor::Tensor;

/// Read a WAV file (any sample rate / channels; downmixed to mono f32).
/// Returns `(samples, sample_rate)`.
pub fn read_wav(path: &std::path::Path) -> Result<(Vec<f32>, u32)> {
    let bytes = std::fs::read(path).map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    read_wav_bytes(&bytes)
}

/// Read WAV bytes (16-bit PCM or float, any channels; downmixed to mono).
pub fn read_wav_bytes(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut cursor = std::io::Cursor::new(bytes);
    let mut reader =
        hound::WavReader::new(&mut cursor).map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    let spec = reader.spec();
    let sr = spec.sample_rate;
    let nch = spec.channels as usize;
    let mut mono: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut frame: Vec<f32> = Vec::with_capacity(nch);
            for s in reader.samples::<f32>() {
                let s = s.map_err(|e| ChatterboxError::Audio(e.to_string()))?;
                frame.push(s);
                if frame.len() == nch {
                    mono.push(frame.iter().sum::<f32>() / nch as f32);
                    frame.clear();
                }
            }
        }
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            let mut frame: Vec<f32> = Vec::with_capacity(nch);
            for s in reader.samples::<i32>() {
                let s = s.map_err(|e| ChatterboxError::Audio(e.to_string()))?;
                frame.push(s as f32 / max);
                if frame.len() == nch {
                    mono.push(frame.iter().sum::<f32>() / nch as f32);
                    frame.clear();
                }
            }
        }
    }
    Ok((mono, sr))
}

/// Write f32 mono samples as 16-bit PCM WAV.
pub fn write_wav(path: &std::path::Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer
            .write_sample(q)
            .map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    Ok(())
}

/// Write WAV bytes to an in-memory buffer (used by the wasm API).
pub fn write_wav_bytes(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)
            .map_err(|e| ChatterboxError::Audio(e.to_string()))?;
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(q)
                .map_err(|e| ChatterboxError::Audio(e.to_string()))?;
        }
        writer
            .finalize()
            .map_err(|e| ChatterboxError::Audio(e.to_string()))?;
    }
    Ok(cursor.into_inner())
}

/// Linear-interpolation resample (mono). Good enough for the reference path;
/// upstream uses kaiser_fast — a v0.2 improvement is a proper polyphase resampler.
pub fn resample_linear(samples: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr {
        return samples.to_vec();
    }
    let ratio = to_sr as f64 / from_sr as f64;
    let n_out = ((samples.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let pos = i as f64 / ratio;
        let i0 = pos.floor() as usize;
        let frac = (pos - i0 as f64) as f32;
        let a = *samples.get(i0).unwrap_or(&0.0);
        let b = *samples.get(i0 + 1).unwrap_or(&a);
        out.push(a + (b - a) * frac);
    }
    out
}

/// Triangular mel filterbank: returns `n_mels × (n_fft/2+1)` weights.
///
/// librosa Slaney area normalization (the default in every upstream
/// call site: S3Gen 80-bin mel, S3-tokenizer 128-bin mel, voice-encoder
/// 40-bin mel): each row is scaled by `enorm = 2 / (f_hi − f_lo)`, the
/// bandwidth of that row's triangle in Hz. Without it the mel is
/// +3…+6 log units too high and HiFT's `exp()` overdrives into the
/// ±0.99 clamp (Dec 5, 2026 noise isolation).
pub fn mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, fmin: f32, fmax: f32) -> Vec<Vec<f32>> {
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10f32.powf(mel / 2595.0) - 1.0);
    let m_min = hz_to_mel(fmin);
    let m_max = hz_to_mel(fmax);
    let points: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * i as f32 / (n_mels + 1) as f32))
        .collect();
    let n_bins = n_fft / 2 + 1;
    let fft_freqs: Vec<f32> = (0..n_bins)
        .map(|i| i as f32 * sr as f32 / n_fft as f32)
        .collect();
    let mut fb = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let (lo, c, hi) = (points[m], points[m + 1], points[m + 2]);
        // Slaney normalization: area under each triangular filter ≈ 1.
        let enorm = 2.0 / (hi - lo);
        for (j, &f) in fft_freqs.iter().enumerate() {
            if f >= lo && f <= c && c > lo {
                fb[m][j] = enorm * (f - lo) / (c - lo);
            } else if f > c && f <= hi && hi > c {
                fb[m][j] = enorm * (hi - f) / (hi - c);
            }
        }
    }
    fb
}

/// Apply a mel filterbank to STFT magnitudes: frames × bins → frames × mels.
pub fn apply_mel(mags: &[Vec<f32>], fb: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n_mels = fb.len();
    mags.iter()
        .map(|frame| {
            (0..n_mels)
                .map(|m| {
                    frame
                        .iter()
                        .zip(fb[m].iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect()
        })
        .collect()
}

/// Voice-encoder frontend: 40-bin POWER mel (magnitude²), 16 kHz, center=True.
/// Returns frames × 40.
///
/// Upstream `melspec.py:38-39,42` (`mel_power=2.0`): the STFT magnitudes
/// are squared **before** the mel filterbank (`spec_magnitudes **= 2`,
/// then `fb @ spec_magnitudes`). Squaring after the mel — `(Σ fb·|X|)²` —
/// is a different quantity (~52× too small per bin, measured Dec 2026)
/// and corrupts the speaker embedding downstream.
pub fn power_mel_40(signal_16k: &[f32]) -> Vec<Vec<f32>> {
    let n_fft = 400;
    let win = hann_window(n_fft);
    let mags = stft_mag(signal_16k, n_fft, 160, &win, true);
    let power: Vec<Vec<f32>> = mags
        .iter()
        .map(|frame| frame.iter().map(|&x| x * x).collect())
        .collect();
    let fb = mel_filterbank(16_000, n_fft, 40, 0.0, 8000.0);
    apply_mel(&power, &fb)
}

/// S3TokenizerV2 frontend: 128-bin log-mel, 16 kHz.
/// `log10(clamp(mel, 1e-10))`, clamp to max−8, then `(x+4)/4`. Returns frames × 128.
///
/// Upstream `s3tokenizer.py:161` (`model_v2.py` `log_mel_spectrogram`):
/// `stft.abs()**2` — the magnitudes are squared **before** the mel
/// filterbank — and the last STFT frame is dropped (`[..., :-1]`).
/// Feeding |X| unsquared shifted the mean from upstream's −0.172 to
/// +0.155 (measured Dec 2026). The dropped last frame is absorbed by
/// `tokenize_wav`'s `max_len * 4` truncation for the 6 s prompt
/// (601 → 600 frames, truncated to 600 either way), but it is applied
/// here so the frontend itself matches upstream for any input length.
pub fn log_mel_128(signal_16k: &[f32]) -> Vec<Vec<f32>> {
    let n_fft = 400;
    let win = hann_window(n_fft);
    let mags = stft_mag(signal_16k, n_fft, 160, &win, true);
    let power: Vec<Vec<f32>> = mags
        .iter()
        .map(|frame| frame.iter().map(|&x| x * x).collect())
        .collect();
    let fb = mel_filterbank(16_000, n_fft, 128, 0.0, 8000.0);
    let mut mel = apply_mel(&power, &fb);
    // Upstream drops the last STFT frame (`stft[..., :-1]`).
    mel.pop();
    mel.into_iter()
        .map(|row| {
            let logged: Vec<f32> = row.iter().map(|&x| x.max(1e-10).log10()).collect();
            let max = logged.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            logged
                .into_iter()
                .map(|x| ((x.max(max - 8.0)) + 4.0) / 4.0)
                .collect()
        })
        .collect()
}

/// Reflect-pad a signal by `pad` samples on each side (torch/numpy
/// `reflect`: left pad is `x[pad], …, x[1]`, right pad is
/// `x[n-2], …, x[n-1-pad]`). Out-of-range indices (signal shorter than
/// the pad) fall back to 0.
pub fn reflect_pad(signal: &[f32], pad: usize) -> Vec<f32> {
    let n = signal.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(*signal.get(i).unwrap_or(&0.0));
    }
    out.extend_from_slice(signal);
    for i in 0..pad {
        out.push(*signal.get(n.saturating_sub(2 + i)).unwrap_or(&0.0));
    }
    out
}

/// S3Gen frontend: 80-bin log mel, 24 kHz, n_fft 1920, hop 480, center=False.
/// Upstream (`models/s3gen/utils/mel.py`) reflect-pads `(720, 720)` —
/// `(n_fft − hop) / 2` — before the `center=False` STFT, so 10 s of audio
/// yields 500 frames (50 fps) and the prompt is 250 tokens, not 248.
/// Returns frames × 80 as a [`Tensor`] (frames, 80).
///
/// NOTE: unlike the other two frontends, this one is a **magnitude** mel,
/// not a power mel — upstream (Matcha-TTS `mel_spectrogram`, which
/// `mel.py` inherits) does `spec = sqrt(spec.pow(2).sum(-1) + 1e-9)`,
/// i.e. |X|, then `mel_basis @ spec`, then log. Do NOT square here.
pub fn log_mel_80_s3gen(signal_24k: &[f32]) -> Tensor {
    let n_fft = 1920;
    let win = hann_window(n_fft);
    let padded = reflect_pad(signal_24k, (n_fft - 480) / 2);
    let mags = stft_mag(&padded, n_fft, 480, &win, false);
    let fb = mel_filterbank(24_000, n_fft, 80, 0.0, 8000.0);
    let mel = apply_mel(&mags, &fb);
    let n_frames = mel.len();
    let mut data = Vec::with_capacity(n_frames * 80);
    for row in mel {
        for &x in row.iter() {
            // torchaudio-style log compression used by S3Gen's mel util.
            data.push((x.max(1e-5)).ln());
        }
    }
    Tensor::new(vec![n_frames, 80], data).expect("mel tensor shape")
}

/// Trim leading/trailing silence (librosa.effects.trim, top_db=20, approx):
/// drop frames whose max amplitude is >20 dB below the peak.
pub fn trim_silence(samples: &[f32], top_db: f32) -> &[f32] {
    let peak = samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    if peak <= 0.0 {
        return samples;
    }
    let thresh = peak * 10f32.powf(-top_db / 20.0);
    let start = samples.iter().position(|&x| x.abs() >= thresh).unwrap_or(0);
    let end = samples
        .iter()
        .rposition(|&x| x.abs() >= thresh)
        .map(|i| i + 1)
        .unwrap_or(samples.len());
    &samples[start..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_filterbank_is_slaney_normalized() {
        // librosa Slaney: each row peaks at enorm = 2/(f_hi − f_lo)
        // (up to FFT-bin quantization of the triangle peak), NOT at 1.0.
        // For the 80-bin / 24 kHz bank enorm runs ≈ 0.044 (lowest band)
        // down to ≈ 0.0038 (highest band) — the checkpoint's stored
        // tokenizer bank peaks at 0.005–0.037, same scale.
        let fb = mel_filterbank(24_000, 1920, 80, 0.0, 8000.0);
        let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
        let mel_to_hz = |mel: f32| 700.0 * (10f32.powf(mel / 2595.0) - 1.0);
        let (m_min, m_max) = (hz_to_mel(0.0), hz_to_mel(8000.0));
        for (m, row) in fb.iter().enumerate() {
            let lo = mel_to_hz(m_min + (m_max - m_min) * m as f32 / 81.0);
            let hi = mel_to_hz(m_min + (m_max - m_min) * (m + 2) as f32 / 81.0);
            let enorm = 2.0 / (hi - lo);
            let peak = row.iter().fold(0.0f32, |a, &b| a.max(b));
            assert!(
                peak <= enorm * (1.0 + 1e-6),
                "band {m}: peak {peak} > enorm {enorm}"
            );
            // Nearest FFT bin (12.5 Hz spacing) is ≤ 6.25 Hz off the
            // triangle apex; the narrowest half-width is ≈ 22 Hz.
            assert!(
                peak >= 0.7 * enorm,
                "band {m}: peak {peak} far below enorm {enorm}"
            );
        }
        let top_peak = fb[0].iter().fold(0.0f32, |a, &b| a.max(b));
        assert!(
            top_peak < 0.05,
            "lowest band peak {top_peak} should be Slaney-scale, not 1.0"
        );
    }

    #[test]
    fn mel_shapes() {
        // 1 s of 440 Hz sine at 16 kHz → 100 frames at hop 160 (center pad).
        let sig: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let m40 = power_mel_40(&sig);
        assert_eq!(m40[0].len(), 40);
        assert!((95..=105).contains(&m40.len()), "frames {}", m40.len());
        let m128 = log_mel_128(&sig);
        assert_eq!(m128[0].len(), 128);
        // center=True gives 101 STFT frames; upstream drops the last one.
        assert_eq!(m128.len(), 100, "frames {}", m128.len());
        // log-mel values are in a sane range after (x+4)/4.
        assert!(m128.iter().flatten().all(|&x| x > -3.0 && x < 3.0));
        let sig24: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin())
            .collect();
        let m80 = log_mel_80_s3gen(&sig24);
        // (720, 720) reflect pad + center=False: (24000+1440−1920)/480 + 1
        // = 50 frames (50 fps nominal).
        assert_eq!(m80.shape, vec![50, 80]);
    }

    #[test]
    fn s3gen_mel_10s_is_500_frames() {
        // 10 s @ 24 kHz → 500 frames, so the S3Gen prompt is 250 tokens.
        let sig24: Vec<f32> = (0..240_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin())
            .collect();
        let m80 = log_mel_80_s3gen(&sig24);
        assert_eq!(m80.shape, vec![500, 80]);
    }

    #[test]
    fn power_mel_40_squares_before_mel() {
        // Regression test for the round-2 frontend fix (upstream
        // `melspec.py`: `spec_magnitudes **= 2` then `fb @ spec`).
        // Reference computed independently from `stft_mag` + the shared
        // filterbank: Σ fb·|X|². The old placement, (Σ fb·|X|)², is
        // ~52× smaller per bin on a narrowband signal (median ratio
        // 0.019 measured Dec 2026), so it fails this by a wide margin.
        let sig: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let got = power_mel_40(&sig);
        let win = hann_window(400);
        let mags = stft_mag(&sig, 400, 160, &win, true);
        let fb = mel_filterbank(16_000, 400, 40, 0.0, 8000.0);
        let power: Vec<Vec<f32>> = mags
            .iter()
            .map(|f| f.iter().map(|&x| x * x).collect())
            .collect();
        let want = apply_mel(&power, &fb);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want.iter()) {
            for (a, b) in g.iter().zip(w.iter()) {
                let tol = 1e-4 * b.abs().max(1.0);
                assert!((a - b).abs() <= tol, "got {a} want {b}");
            }
        }
        // And it must NOT equal the old placement.
        let old = apply_mel(&mags, &fb)
            .into_iter()
            .map(|row| row.into_iter().map(|x| x * x).collect::<Vec<f32>>())
            .collect::<Vec<_>>();
        let peak_got = got.iter().flatten().fold(0.0f32, |a, &b| a.max(b));
        let peak_old = old.iter().flatten().fold(0.0f32, |a, &b| a.max(b));
        assert!(
            peak_got > 10.0 * peak_old,
            "peak got {peak_got} vs old-placement {peak_old}"
        );
    }

    #[test]
    fn log_mel_128_squares_before_mel() {
        // Same placement rule for the tokenizer frontend (upstream
        // `s3tokenizer.py:161`: `stft.abs()**2` then mel, then log10).
        // Undo the log10/(x+4)/4 scaling on one frame and compare
        // against Σ fb·|X|² computed independently.
        let sig: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let got = log_mel_128(&sig);
        let win = hann_window(400);
        let mags = stft_mag(&sig, 400, 160, &win, true);
        let fb = mel_filterbank(16_000, 400, 128, 0.0, 8000.0);
        let power: Vec<Vec<f32>> = mags
            .iter()
            .map(|f| f.iter().map(|&x| x * x).collect())
            .collect();
        let mut want = apply_mel(&power, &fb);
        want.pop(); // upstream drops the last STFT frame
        assert_eq!(got.len(), want.len());
        for (g_row, w_row) in got.iter().zip(want.iter()) {
            let logged: Vec<f32> = w_row.iter().map(|&x| x.max(1e-10).log10()).collect();
            let max = logged.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            for (g, l) in g_row.iter().zip(logged.iter()) {
                let want_v = ((l.max(max - 8.0)) + 4.0) / 4.0;
                assert!((g - want_v).abs() < 1e-5, "got {g} want {want_v}");
            }
        }
    }

    #[test]
    fn wav_roundtrip_bytes() {
        let samples: Vec<f32> = (0..240).map(|i| i as f32 / 240.0 - 0.5).collect();
        let bytes = write_wav_bytes(&samples, 24_000).unwrap();
        // RIFF header + fmt + data chunks.
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[24..28], 24_000u32.to_le_bytes());
    }
}
