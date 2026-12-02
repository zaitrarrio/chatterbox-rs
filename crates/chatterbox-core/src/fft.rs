//! Iterative radix-2 FFT + STFT helpers.
//!
//! Hand-rolled (no `rustfft` dependency) to keep the wasm build lean.
//! The three mel frontends in `audio.rs` all build on `stft_mag` here.

use std::f32::consts::PI;

/// Complex number (f32 pairs); kept private to this module.
#[derive(Clone, Copy, Debug)]
pub struct C32 {
    pub re: f32,
    pub im: f32,
}

impl C32 {
    pub fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    pub fn abs(&self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
}

/// In-place iterative Cooley–Tukey FFT. `buf.len()` must be a power of two.
pub fn fft(buf: &mut [C32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "fft length must be a power of two");
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let wlen = C32::new(ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = C32::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = buf[i + k];
                let v = C32::new(
                    buf[i + k + len / 2].re * w.re - buf[i + k + len / 2].im * w.im,
                    buf[i + k + len / 2].re * w.im + buf[i + k + len / 2].im * w.re,
                );
                buf[i + k] = C32::new(u.re + v.re, u.im + v.im);
                buf[i + k + len / 2] = C32::new(u.re - v.re, u.im - v.im);
                w = C32::new(
                    w.re * wlen.re - w.im * wlen.im,
                    w.re * wlen.im + w.im * wlen.re,
                );
            }
        }
        len *= 2;
    }
}

/// DFT of arbitrary length: power-of-two sizes use the FFT above, other
/// sizes (400, 1920 — the upstream STFT sizes) use Bluestein's algorithm
/// (chirp-Z), which reduces an N-point DFT to a power-of-two convolution.
/// Exact (up to float error), not zero-padding.
pub fn dft(input: &[C32]) -> Vec<C32> {
    let n = input.len();
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft(&mut buf);
        return buf;
    }
    // Bluestein: X[k] = W^(k²/2) · Σ_j (x[j]·W^(j²/2)) · W^(-(k-j)²/2),
    // W = exp(-2πi/N).
    let m = (2 * n - 1).next_power_of_two();
    let mut a = vec![C32::new(0.0, 0.0); m];
    let mut b = vec![C32::new(0.0, 0.0); m];
    for j in 0..n {
        let ang = -PI * (j * j) as f32 / n as f32;
        let w = C32::new(ang.cos(), ang.sin());
        a[j] = C32::new(
            input[j].re * w.re - input[j].im * w.im,
            input[j].re * w.im + input[j].im * w.re,
        );
    }
    for (i, b_i) in b.iter_mut().enumerate().take(2 * n - 1) {
        let k = i as i64 - (n as i64 - 1);
        let ang = PI * (k * k) as f32 / n as f32;
        *b_i = C32::new(ang.cos(), ang.sin());
    }
    fft(&mut a);
    fft(&mut b);
    for i in 0..m {
        let (ar, ai) = (a[i].re, a[i].im);
        a[i] = C32::new(ar * b[i].re - ai * b[i].im, ar * b[i].im + ai * b[i].re);
    }
    // Inverse FFT (conjugate FFT / M).
    for c in a.iter_mut() {
        c.im = -c.im;
    }
    fft(&mut a);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let conv = C32::new(a[n - 1 + k].re / m as f32, -a[n - 1 + k].im / m as f32);
        let ang = -PI * (k * k) as f32 / n as f32;
        let w = C32::new(ang.cos(), ang.sin());
        out.push(C32::new(
            conv.re * w.re - conv.im * w.im,
            conv.re * w.im + conv.im * w.re,
        ));
    }
    out
}

/// Hann window of length `n` (periodic, matching librosa/numpy `hann`).
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos())
        .collect()
}

/// STFT magnitude: returns frames × (n_fft/2+1) magnitudes.
///
/// `center`: pad the signal with `n_fft/2` reflect padding on both sides
/// (librosa default, used by the voice encoder). `center=false` matches the
/// S3Gen mel (no padding).
pub fn stft_mag(
    signal: &[f32],
    n_fft: usize,
    hop: usize,
    window: &[f32],
    center: bool,
) -> Vec<Vec<f32>> {
    assert!(window.len() == n_fft, "window length must equal n_fft");
    let padded: Vec<f32> = if center {
        let pad = n_fft / 2;
        let mut p = Vec::with_capacity(signal.len() + 2 * pad);
        // reflect padding
        for i in (1..=pad).rev() {
            p.push(*signal.get(i).unwrap_or(&0.0));
        }
        p.extend_from_slice(signal);
        // Right reflect pad, descending from the second-to-last sample
        // (torch/numpy `reflect`): len-2, len-3, ..., len-1-pad.
        // (v0.2 fix: the old loop emitted them ascending, which shifted
        // the last center=True STFT frame by one sample.)
        for i in 0..pad {
            let idx = signal.len().saturating_sub(2 + i);
            p.push(*signal.get(idx).unwrap_or(&0.0));
        }
        p
    } else {
        signal.to_vec()
    };
    let n_frames = if padded.len() < n_fft {
        0
    } else {
        (padded.len() - n_fft) / hop + 1
    };
    let mut frames = Vec::with_capacity(n_frames);
    let mut buf = vec![C32::new(0.0, 0.0); n_fft];
    for f in 0..n_frames {
        let start = f * hop;
        for i in 0..n_fft {
            buf[i] = C32::new(padded[start + i] * window[i], 0.0);
        }
        let spec = dft(&buf);
        frames.push(spec[..n_fft / 2 + 1].iter().map(|c| c.abs()).collect());
    }
    frames
}

/// Inverse STFT (overlap-add) for a magnitude/phase pair, used by the HiFT
/// vocoder's iSTFT step (n_fft=16, hop=4). `spec` is frames × (n_fft/2+1)
/// complex bins; returns the time-domain signal.
pub fn istft(spec: &[Vec<C32>], n_fft: usize, hop: usize) -> Vec<f32> {
    let n_frames = spec.len();
    if n_frames == 0 {
        return Vec::new();
    }
    let out_len = (n_frames - 1) * hop + n_fft;
    let mut out = vec![0.0f32; out_len];
    let mut norm = vec![0.0f32; out_len];
    let window = hann_window(n_fft);
    let mut buf = vec![C32::new(0.0, 0.0); n_fft];
    for (f, frame) in spec.iter().enumerate() {
        buf[..n_fft / 2 + 1].copy_from_slice(&frame[..n_fft / 2 + 1]);
        // Rebuild the Hermitian half.
        for i in n_fft / 2 + 1..n_fft {
            let c = frame[n_fft - i];
            buf[i] = C32::new(c.re, -c.im);
        }
        // Inverse FFT = conjugate FFT / N.
        for c in buf.iter_mut() {
            c.im = -c.im;
        }
        fft(&mut buf);
        for (i, c) in buf.iter().enumerate() {
            let v = c.re / n_fft as f32 * window[i];
            let t = f * hop + i;
            out[t] += v;
            norm[t] += window[i] * window[i];
        }
    }
    for i in 0..out_len {
        if norm[i] > 1e-8 {
            out[i] /= norm[i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_of_delta_is_flat() {
        let n = 8;
        let mut buf = vec![C32::new(0.0, 0.0); n];
        buf[0] = C32::new(1.0, 0.0);
        fft(&mut buf);
        for c in &buf {
            assert!((c.abs() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn dft_non_power_of_two_matches_naive() {
        // 6-point DFT vs direct summation.
        let n = 6;
        let x: Vec<C32> = (0..n)
            .map(|i| C32::new((i as f32 * 0.7).sin(), (i as f32 * 0.3).cos()))
            .collect();
        let got = dft(&x);
        for (k, got_k) in got.iter().enumerate() {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (j, v) in x.iter().enumerate() {
                let ang = -2.0 * PI * (j * k) as f32 / n as f32;
                re += v.re * ang.cos() - v.im * ang.sin();
                im += v.re * ang.sin() + v.im * ang.cos();
            }
            assert!((got_k.re - re).abs() < 1e-4, "k={k} re");
            assert!((got_k.im - im).abs() < 1e-4, "k={k} im");
        }
    }

    #[test]
    fn fft_roundtrip_via_istft() {
        // A 440 Hz sine at 24 kHz, one STFT frame pair, magnitude+phase istft.
        let sr = 24000usize;
        let sig: Vec<f32> = (0..480)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let n_fft = 64;
        let win = hann_window(n_fft);
        // Build complex spectrogram directly.
        let mut buf = vec![C32::new(0.0, 0.0); n_fft];
        for i in 0..n_fft {
            buf[i] = C32::new(sig[i] * win[i], 0.0);
        }
        fft(&mut buf);
        let spec = vec![buf[..n_fft / 2 + 1].to_vec()];
        let rec = istft(&spec, n_fft, n_fft / 2);
        // First frame region should approximate the windowed sine (up to window norm).
        let orig: f32 = sig[..n_fft].iter().map(|x| x * x).sum();
        let got: f32 = rec[..n_fft].iter().map(|x| x * x).sum();
        assert!((orig - got).abs() / orig < 0.05, "orig {orig} got {got}");
    }
}
