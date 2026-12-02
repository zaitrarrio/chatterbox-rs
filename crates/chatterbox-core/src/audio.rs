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
//! Mel filterbanks are built with the standard triangular (Slaney-style)
//! construction on the Hz scale.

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
        for (j, &f) in fft_freqs.iter().enumerate() {
            if f >= lo && f <= c && c > lo {
                fb[m][j] = (f - lo) / (c - lo);
            } else if f > c && f <= hi && hi > c {
                fb[m][j] = (hi - f) / (hi - c);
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
pub fn power_mel_40(signal_16k: &[f32]) -> Vec<Vec<f32>> {
    let n_fft = 400;
    let win = hann_window(n_fft);
    let mags = stft_mag(signal_16k, n_fft, 160, &win, true);
    let fb = mel_filterbank(16_000, n_fft, 40, 0.0, 8000.0);
    apply_mel(&mags, &fb)
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * x).collect())
        .collect()
}

/// S3TokenizerV2 frontend: 128-bin log-mel, 16 kHz.
/// `log10(clamp(mel, 1e-10))`, clamp to max−8, then `(x+4)/4`. Returns frames × 128.
pub fn log_mel_128(signal_16k: &[f32]) -> Vec<Vec<f32>> {
    let n_fft = 400;
    let win = hann_window(n_fft);
    let mags = stft_mag(signal_16k, n_fft, 160, &win, true);
    let fb = mel_filterbank(16_000, n_fft, 128, 0.0, 8000.0);
    apply_mel(&mags, &fb)
        .into_iter()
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

/// S3Gen frontend: 80-bin log mel, 24 kHz, n_fft 1920, hop 480, center=False.
/// Returns frames × 80 as a [`Tensor`] (frames, 80).
pub fn log_mel_80_s3gen(signal_24k: &[f32]) -> Tensor {
    let n_fft = 1920;
    let win = hann_window(n_fft);
    let mags = stft_mag(signal_24k, n_fft, 480, &win, false);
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
        // log-mel values are in a sane range after (x+4)/4.
        assert!(m128.iter().flatten().all(|&x| x > -3.0 && x < 3.0));
        let sig24: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin())
            .collect();
        let m80 = log_mel_80_s3gen(&sig24);
        // center=False: (24000-1920)/480 + 1 = 47 frames (50 fps nominal).
        assert_eq!(m80.shape, vec![47, 80]);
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
