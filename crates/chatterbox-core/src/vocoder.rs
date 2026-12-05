//! HiFT vocoder — mel → waveform (neural source-filter + iSTFT).
//!
//! Upstream: `models/s3gen/hifigan.py` (`HiFTGenerator`),
//! `f0_predictor.py` (`ConvRNNF0Predictor`). HiFTNet: NSF + iSTFTNet.
//! Config: sr 24000, upsample [8, 5, 3] (120×), kernels [16, 11, 7],
//! source resblock kernels [7, 7, 11], dilations [[1,3,5]] × 3,
//! iSTFT n_fft 16 / hop 4 (4×) → total 480× = mel hop.
//! in_channels 80, base 512, nb_harmonics 8, audio_limit 0.99.
//!
//! v0.2 status — **the forward is REAL**:
//! - `Conv1d` / `ConvTranspose1d` (plain CPU kernels, PyTorch layouts).
//! - `ResBlock` (Snake activations, dilations [1,3,5]) and the full
//!   3-stage upsample stack with source fusion (`source_downs` +
//!   `source_resblocks`, ResBlock mean over kernels [3,7,11]).
//! - `ConvRnnF0Predictor` (5× WN Conv1d + ELU → Linear(512→1) → abs).
//! - `SourceModuleHnNsf` / `sine_harmonics` (upstream-faithful SineGen:
//!   per-harmonic uniform phase with fundamental phase 0, UV-gated sine
//!   + per-harmonic Gaussian noise, `Linear(9→1)` + Tanh merge).
//! - `stft_complex` (center=True reflect STFT of the source, n_fft 16,
//!   hop 4) feeding the 18-channel source spectrogram.
//! - `istft_from_post` (magnitude `exp`, phase `sin`, Hann iSTFT).
//! - `trim_fade` matches upstream exactly: first 20 ms silenced,
//!   next 20 ms cosine ramp (960-sample buffer).
//! - `HiftGenerator::from_weights` loads `mel2wav.*` from
//!   `s3gen.safetensors` — key names/shapes verified against the real
//!   checkpoint header (see `WEIGHT KEYS` below). Weight-norm is fused
//!   at load, per dim-0 slice.
//!
//! ## WEIGHT KEYS (verified vs the live `s3gen.safetensors` header,
//! 2026-12-01; 328 `mel2wav.*` tensors, all F32)
//! The checkpoint uses the **new** `torch.nn.utils.parametrizations`
//! weight-norm format — `…​.parametrizations.weight.original0` (g,
//! `[C0, 1, 1]`) + `…​.parametrizations.weight.original1` (v) — NOT the
//! legacy `weight_g` / `weight_v` keys. (`weights::get_weight_norm_fused`
//! only knows the legacy names, so fusion lives here; see `fuse_weight_norm`.)
//! For the transpose convs, `original0` is `[in_channels, 1, 1]`
//! (norm dim is 0 = in-channels), so fusion is per dim-0 slice in all cases.
//! - `mel2wav.conv_pre.{bias, parametrizations.weight.original0 [512,1,1],
//!   original1 [512,80,7]}`; `conv_post` same with `[18,64,7]`.
//! - `mel2wav.ups.{0,1,2}.bias [256|128|64]`,
//!   `original0 [512|256|128,1,1]`, `original1 [512,256,16]|[256,128,11]|
//!   [128,64,7]`.
//! - `mel2wav.source_downs.{0,1,2}.{weight [256|128|64,18,30|6|1], bias}`
//!   (plain Conv1d, NO weight norm).
//! - `mel2wav.{resblocks.{0..8}, source_resblocks.{0..2}}.convs{1,2}.{0,1,2}.{
//!   bias, parametrizations.weight.original0/1}`,
//!   `…​.activations{1,2}.{0,1,2}.alpha [channels]`.
//!   resblocks: channels 256×3 (k 3,7,11), 128×3, 64×3;
//!   source_resblocks: 256 (k7), 128 (k7), 64 (k11).
//! - `mel2wav.f0_predictor.condnet.{0,2,4,6,8}.{bias,
//!   parametrizations.weight.original0/1}` (`[512,80|512,3]`),
//!   `f0_predictor.classifier.{weight [1,512], bias [1]}`.
//! - `mel2wav.m_source.l_linear.{weight [1,9], bias [1]}`.
//!
//! Non-determinism note (upstream): the source module draws uniform phase
//! and Gaussian noise, so HiFT output is non-deterministic by design —
//! exact bit-match with upstream is impossible, only statistical match.
//! `forward` seeds its RNG from wall-clock time; `forward_with_rng` takes
//! an explicit RNG for deterministic tests.
//!
//! Length note: `istft_from_post` returns `(T_post-1)*hop` samples
//! = `480 * T_mel`, matching upstream `torch.istft(center=True)`, which
//! trims `n_fft/2 = 8` samples from each end of the overlap-add output.
//! The trim is not cosmetic: the last OLA samples sit where the Hann
//! window envelope is ~0.0015, so dividing by it amplifies the final
//! frame ~26× and produced a deterministic 0.21-amplitude click in the
//! final 2 samples of every file the pipeline wrote (measured Dec 5,
//! 2026, round-2 noise measurement §11 — byte-identical across Turbo,
//! Nano and the sine probe). Trimming the 8+8 center-pad samples
//! removes exactly those under-normalized edge samples.

use crate::config::VocoderConfig;
use crate::error::{ChatterboxError, Result};
use crate::fft::{dft, hann_window, istft, C32};
use crate::nn::Linear;
use crate::sampling::Rng;
use crate::tensor::Tensor;
use crate::weights::MmapWeights;

/// HiFT resblock kernels (upstream `hifigan.py` defaults, also the
/// `S3Token2Wav` instantiation in `s3gen.py`).
pub const RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
/// Source resblock kernels (upstream `s3gen.py` passes `[7, 7, 11]`).
pub const SOURCE_RESBLOCK_KERNELS: [usize; 3] = [7, 7, 11];
/// Resblock dilations (upstream: `[[1, 3, 5]] × 3` everywhere).
pub const RESBLOCK_DILATIONS: [usize; 3] = [1, 3, 5];

/// SineGen constants (upstream `SineGen` / `SourceModuleHnNSF` defaults).
pub const NSF_SINE_AMP: f32 = 0.1;
pub const NSF_NOISE_STD: f32 = 0.003;
pub const NSF_VOICED_THRESHOLD: f32 = 10.0;

// ---------------------------------------------------------------------------
// Small activation helpers
// ---------------------------------------------------------------------------

/// ELU (α=1): x if x > 0 else exp(x) − 1.
pub fn elu(x: &Tensor) -> Tensor {
    x.map(|v| if v > 0.0 { v } else { v.exp() - 1.0 })
}

/// Leaky ReLU with an explicit negative slope.
pub fn leaky_relu(x: &Tensor, slope: f32) -> Tensor {
    x.map(|v| if v >= 0.0 { v } else { slope * v })
}

/// Snake activation over the channel axis of a [B, C, T] tensor:
/// `x + sin²(α_c · x) / α_c`, per-channel α. Upstream `Snake` adds
/// `1e-9` to the denominator; `Tensor::snake` works on the last dim,
/// which is T here, so this channel-wise variant is needed.
pub fn snake_channels(x: &Tensor, alpha: &[f32]) -> Result<Tensor> {
    if x.ndim() != 3 || x.shape[1] != alpha.len() {
        return Err(ChatterboxError::Shape(format!(
            "snake_channels needs [B, C, T] with alpha len C, got {:?} / {}",
            x.shape,
            alpha.len()
        )));
    }
    let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut out = x.data.clone();
    for bi in 0..b {
        for (ci, &a) in alpha.iter().enumerate() {
            let inv = 1.0 / (a + 1e-9);
            for ti in 0..t {
                let idx = (bi * c + ci) * t + ti;
                let v = out[idx];
                let s = (a * v).sin();
                out[idx] = v + s * s * inv;
            }
        }
    }
    Ok(Tensor {
        shape: x.shape.clone(),
        data: out,
    })
}

// ---------------------------------------------------------------------------
// Conv1d / ConvTranspose1d (PyTorch layouts, batch-first)
// ---------------------------------------------------------------------------

/// 1-D convolution: weight `[out, in, kernel]` (PyTorch layout),
/// optional bias `[out]`.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
}

impl Conv1d {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Self> {
        if weight.ndim() != 3 {
            return Err(ChatterboxError::Shape(format!(
                "Conv1d weight must be 3-D [out, in, k], got {:?}",
                weight.shape
            )));
        }
        let (out_channels, in_channels, kernel_size) =
            (weight.shape[0], weight.shape[1], weight.shape[2]);
        if let Some(b) = &bias {
            if b.shape != vec![out_channels] {
                return Err(ChatterboxError::Shape(format!(
                    "Conv1d bias {:?} != [{out_channels}]",
                    b.shape
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            in_channels,
            out_channels,
            kernel_size,
        })
    }

    pub fn zeros(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            weight: Tensor::zeros(vec![out_channels, in_channels, kernel_size]),
            bias: Some(Tensor::zeros(vec![out_channels])),
            stride,
            padding,
            dilation,
            in_channels,
            out_channels,
            kernel_size,
        }
    }

    pub fn random(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        seed: u64,
    ) -> Self {
        Self {
            weight: Tensor::rand(
                vec![out_channels, in_channels, kernel_size],
                seed,
                -0.02,
                0.02,
            ),
            bias: Some(Tensor::zeros(vec![out_channels])),
            stride,
            padding,
            dilation,
            in_channels,
            out_channels,
            kernel_size,
        }
    }

    /// Forward on `[B, in, T]` → `[B, out, L]`,
    /// `L = (T + 2p − d·(k−1) − 1) / s + 1`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 || x.shape[1] != self.in_channels {
            return Err(ChatterboxError::Shape(format!(
                "Conv1d {:?} x in_channels {}",
                x.shape, self.in_channels
            )));
        }
        let (b, _c, t) = (x.shape[0], x.shape[1], x.shape[2]);
        let l = (t + 2 * self.padding).saturating_sub(self.dilation * (self.kernel_size - 1) + 1)
            / self.stride
            + 1;
        let mut out = vec![0.0f32; b * self.out_channels * l];
        for bi in 0..b {
            for oc in 0..self.out_channels {
                let bias = self.bias.as_ref().map(|b| b.data[oc]).unwrap_or(0.0);
                for li in 0..l {
                    let mut acc = bias;
                    for ic in 0..self.in_channels {
                        for k in 0..self.kernel_size {
                            let ti = li * self.stride + k * self.dilation;
                            if ti < self.padding || ti >= self.padding + t {
                                continue;
                            }
                            let ti = ti - self.padding;
                            acc += self.weight.data
                                [(oc * self.in_channels + ic) * self.kernel_size + k]
                                * x.data[(bi * self.in_channels + ic) * t + ti];
                        }
                    }
                    out[(bi * self.out_channels + oc) * l + li] = acc;
                }
            }
        }
        Tensor::new(vec![b, self.out_channels, l], out)
    }
}

/// Transposed 1-D convolution: weight `[in, out, kernel]` (PyTorch
/// layout), optional bias `[out]`.
#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
}

impl ConvTranspose1d {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        if weight.ndim() != 3 {
            return Err(ChatterboxError::Shape(format!(
                "ConvTranspose1d weight must be 3-D [in, out, k], got {:?}",
                weight.shape
            )));
        }
        let (in_channels, out_channels, kernel_size) =
            (weight.shape[0], weight.shape[1], weight.shape[2]);
        if let Some(b) = &bias {
            if b.shape != vec![out_channels] {
                return Err(ChatterboxError::Shape(format!(
                    "ConvTranspose1d bias {:?} != [{out_channels}]",
                    b.shape
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            in_channels,
            out_channels,
            kernel_size,
        })
    }

    pub fn zeros(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self {
            weight: Tensor::zeros(vec![in_channels, out_channels, kernel_size]),
            bias: Some(Tensor::zeros(vec![out_channels])),
            stride,
            padding,
            in_channels,
            out_channels,
            kernel_size,
        }
    }

    pub fn random(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        seed: u64,
    ) -> Self {
        Self {
            weight: Tensor::rand(
                vec![in_channels, out_channels, kernel_size],
                seed,
                -0.02,
                0.02,
            ),
            bias: Some(Tensor::zeros(vec![out_channels])),
            stride,
            padding,
            in_channels,
            out_channels,
            kernel_size,
        }
    }

    /// Forward on `[B, in, T]` → `[B, out, (T−1)·s − 2p + k]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 || x.shape[1] != self.in_channels {
            return Err(ChatterboxError::Shape(format!(
                "ConvTranspose1d {:?} x in_channels {}",
                x.shape, self.in_channels
            )));
        }
        let (b, _c, t) = (x.shape[0], x.shape[1], x.shape[2]);
        let l = (t - 1) * self.stride + self.kernel_size - 2 * self.padding;
        let mut out = vec![0.0f32; b * self.out_channels * l];
        for bi in 0..b {
            for oc in 0..self.out_channels {
                let bias = self.bias.as_ref().map(|b| b.data[oc]).unwrap_or(0.0);
                for li in 0..l {
                    let mut acc = bias;
                    for ic in 0..self.in_channels {
                        for k in 0..self.kernel_size {
                            // li = ti·s + k − p  →  ti = (li + p − k) / s
                            let num = li as isize + self.padding as isize - k as isize;
                            if num < 0 || num % self.stride as isize != 0 {
                                continue;
                            }
                            let ti = (num / self.stride as isize) as usize;
                            if ti >= t {
                                continue;
                            }
                            acc += self.weight.data
                                [(ic * self.out_channels + oc) * self.kernel_size + k]
                                * x.data[(bi * self.in_channels + ic) * t + ti];
                        }
                    }
                    out[(bi * self.out_channels + oc) * l + li] = acc;
                }
            }
        }
        Tensor::new(vec![b, self.out_channels, l], out)
    }
}

// ---------------------------------------------------------------------------
// Weight loading helpers (mel2wav.* keys)
// ---------------------------------------------------------------------------

/// Required tensor or record the missing name (T3-style strict=False
/// reporting: the load fails at the end with the full missing list).
fn req_tensor(w: &MmapWeights, name: &str, missing: &mut Vec<String>) -> Option<Tensor> {
    match w.get_f32(name) {
        Ok(t) => Some(t),
        Err(_) => {
            missing.push(name.to_string());
            None
        }
    }
}

/// Fuse a weight-norm pair into a single weight tensor, per dim-0 slice:
/// `w = g · v / ‖v‖` where the norm is over all dims except 0.
///
/// Key formats (in preference order):
///   - new parametrizations format (this checkpoint):
///     `{prefix}.parametrizations.weight.original0` (g, `[C0, 1, 1]`) and
///     `{prefix}.parametrizations.weight.original1` (v);
///   - legacy format: `{prefix}.weight_g` / `{prefix}.weight_v`.
///     Returns `None` (and records both names missing) when neither pair exists.
fn fuse_weight_norm(w: &MmapWeights, prefix: &str, missing: &mut Vec<String>) -> Option<Tensor> {
    let (g_name, v_name) = if w.contains(&format!("{prefix}.parametrizations.weight.original0")) {
        (
            format!("{prefix}.parametrizations.weight.original0"),
            format!("{prefix}.parametrizations.weight.original1"),
        )
    } else {
        (format!("{prefix}.weight_g"), format!("{prefix}.weight_v"))
    };
    let g = req_tensor(w, &g_name, missing)?;
    let v = req_tensor(w, &v_name, missing)?;
    if g.numel() != v.shape[0] || v.ndim() < 2 {
        missing.push(format!(
            "{prefix} (bad weight-norm pair g {g:?} v {:?})",
            v.shape
        ));
        return None;
    }
    let out_ch = v.shape[0];
    let per_ch: usize = v.shape[1..].iter().product();
    let mut data = v.data.clone();
    for oc in 0..out_ch {
        let norm: f32 = v.data[oc * per_ch..(oc + 1) * per_ch]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        // g is [C0] (legacy) or [C0, 1, 1] (parametrizations) — either
        // way g.data[oc] is the oc-th scale.
        let scale = if norm > 0.0 { g.data[oc] / norm } else { 0.0 };
        for x in data[oc * per_ch..(oc + 1) * per_ch].iter_mut() {
            *x *= scale;
        }
    }
    Tensor::new(v.shape.clone(), data).ok()
}

#[allow(clippy::too_many_arguments)]
fn load_wn_conv1d(
    w: &MmapWeights,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    missing: &mut Vec<String>,
) -> Result<Conv1d> {
    let weight = fuse_weight_norm(w, prefix, missing)
        .unwrap_or_else(|| Tensor::zeros(vec![out_channels, in_channels, kernel]));
    let bias = req_tensor(w, &format!("{prefix}.bias"), missing);
    Conv1d::new(weight, bias, stride, padding, dilation)
}

#[allow(clippy::too_many_arguments)]
fn load_wn_conv_transpose1d(
    w: &MmapWeights,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    missing: &mut Vec<String>,
) -> Result<ConvTranspose1d> {
    let weight = fuse_weight_norm(w, prefix, missing)
        .unwrap_or_else(|| Tensor::zeros(vec![in_channels, out_channels, kernel]));
    let bias = req_tensor(w, &format!("{prefix}.bias"), missing);
    ConvTranspose1d::new(weight, bias, stride, padding)
}

#[allow(clippy::too_many_arguments)]
fn load_plain_conv1d(
    w: &MmapWeights,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    missing: &mut Vec<String>,
) -> Result<Conv1d> {
    let weight = req_tensor(w, &format!("{prefix}.weight"), missing)
        .unwrap_or_else(|| Tensor::zeros(vec![out_channels, in_channels, kernel]));
    let bias = req_tensor(w, &format!("{prefix}.bias"), missing);
    Conv1d::new(weight, bias, stride, padding, dilation)
}

// ---------------------------------------------------------------------------
// ResBlock
// ---------------------------------------------------------------------------

/// HiFiGAN residual block: 3 × (Snake → Conv1d(dilated) → Snake →
/// Conv1d(d=1)) with residual adds. Upstream `ResBlock` in `hifigan.py`.
#[derive(Debug, Clone)]
pub struct ResBlock {
    pub channels: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub convs1: Vec<Conv1d>,
    pub convs2: Vec<Conv1d>,
    /// Per-conv Snake alphas, one `[channels]` vec per conv.
    pub alphas1: Vec<Vec<f32>>,
    pub alphas2: Vec<Vec<f32>>,
}

impl ResBlock {
    pub fn zeros(channels: usize, kernel_size: usize, dilations: &[usize]) -> Self {
        let pad = |d: usize| (kernel_size * d - d) / 2; // get_padding
        Self {
            channels,
            kernel_size,
            dilations: dilations.to_vec(),
            convs1: dilations
                .iter()
                .map(|&d| Conv1d::zeros(channels, channels, kernel_size, 1, pad(d), d))
                .collect(),
            convs2: dilations
                .iter()
                .map(|_| Conv1d::zeros(channels, channels, kernel_size, 1, pad(1), 1))
                .collect(),
            alphas1: dilations.iter().map(|_| vec![1.0; channels]).collect(),
            alphas2: dilations.iter().map(|_| vec![1.0; channels]).collect(),
        }
    }

    pub fn random(channels: usize, kernel_size: usize, dilations: &[usize], seed: u64) -> Self {
        let pad = |d: usize| (kernel_size * d - d) / 2;
        let mut s = seed;
        let mut next = || {
            s += 1;
            s
        };
        Self {
            channels,
            kernel_size,
            dilations: dilations.to_vec(),
            convs1: dilations
                .iter()
                .map(|&d| Conv1d::random(channels, channels, kernel_size, 1, pad(d), d, next()))
                .collect(),
            convs2: dilations
                .iter()
                .map(|_| Conv1d::random(channels, channels, kernel_size, 1, pad(1), 1, next()))
                .collect(),
            alphas1: dilations.iter().map(|_| vec![1.0; channels]).collect(),
            alphas2: dilations.iter().map(|_| vec![1.0; channels]).collect(),
        }
    }

    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let pad = |d: usize| (kernel_size * d - d) / 2;
        let mut convs1 = Vec::new();
        let mut convs2 = Vec::new();
        let mut alphas1 = Vec::new();
        let mut alphas2 = Vec::new();
        for (j, &d) in dilations.iter().enumerate() {
            convs1.push(load_wn_conv1d(
                w,
                &format!("{prefix}.convs1.{j}"),
                channels,
                channels,
                kernel_size,
                1,
                pad(d),
                d,
                missing,
            )?);
            convs2.push(load_wn_conv1d(
                w,
                &format!("{prefix}.convs2.{j}"),
                channels,
                channels,
                kernel_size,
                1,
                pad(1),
                1,
                missing,
            )?);
            let a1 = req_tensor(w, &format!("{prefix}.activations1.{j}.alpha"), missing)
                .map(|t| t.data)
                .unwrap_or_else(|| vec![1.0; channels]);
            let a2 = req_tensor(w, &format!("{prefix}.activations2.{j}.alpha"), missing)
                .map(|t| t.data)
                .unwrap_or_else(|| vec![1.0; channels]);
            alphas1.push(a1);
            alphas2.push(a2);
        }
        Ok(Self {
            channels,
            kernel_size,
            dilations: dilations.to_vec(),
            convs1,
            convs2,
            alphas1,
            alphas2,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for idx in 0..self.convs1.len() {
            let mut xt = snake_channels(&x, &self.alphas1[idx])?;
            xt = self.convs1[idx].forward(&xt)?;
            xt = snake_channels(&xt, &self.alphas2[idx])?;
            xt = self.convs2[idx].forward(&xt)?;
            x = xt.add(&x)?;
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// SineGen / SourceModuleHnNSF
// ---------------------------------------------------------------------------

/// SineGen: F0 (Hz, at audio rate) → sine harmonics.
/// Returns `[nb_harmonics + 1, samples]` — row `h` is the `(h+1)`-th
/// harmonic (row 0 = fundamental), already UV-gated and with the
/// per-harmonic Gaussian noise added, exactly as upstream `SineGen`:
///   - `theta = 2π · (cumsum(f0·(h+1)/sr) mod 1)`,
///   - per-harmonic uniform phase in (−π, π), fundamental phase 0,
///   - `sine = sine_amp · sin(theta + phase) · uv + noise`,
///     `noise_amp = uv·noise_std + (1−uv)·sine_amp/3`, `uv = f0 > threshold`.
///     (v0.1's helper shared one phase across harmonics, omitted the 9th
///     harmonic, and returned the noise as a separate row — all corrected here.)
pub fn sine_harmonics(
    f0: &[f32],
    nb_harmonics: usize,
    sine_amp: f32,
    noise_std: f32,
    voiced_threshold: f32,
    rng: &mut Rng,
) -> Vec<Vec<f32>> {
    let n = f0.len();
    let sr = 24_000.0f32;
    // Per-harmonic phase: fundamental 0, others uniform(−π, π).
    let mut phases = vec![0.0f32; nb_harmonics + 1];
    for ph in phases.iter_mut().skip(1) {
        *ph = (rng.next_f32() * 2.0 - 1.0) * std::f32::consts::PI;
    }
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(nb_harmonics + 1);
    for (h, &phase) in phases.iter().enumerate() {
        let mult = (h + 1) as f32;
        let mut acc = 0.0f32;
        let mut row = Vec::with_capacity(n);
        for &f in f0 {
            acc += 2.0 * std::f32::consts::PI * f * mult / sr;
            let theta = acc % (2.0 * std::f32::consts::PI);
            let s = sine_amp * (theta + phase).sin();
            let uv = if f > voiced_threshold { 1.0 } else { 0.0 };
            let noise_amp = uv * noise_std + (1.0 - uv) * sine_amp / 3.0;
            row.push(s * uv + noise_amp * rng.next_normal());
        }
        out.push(row);
    }
    out
}

/// SourceModuleHnNSF: merges the SineGen harmonics with `Linear(9→1)` +
/// Tanh into a single excitation signal at audio rate. (The parallel
/// `randn · sine_amp/3` noise branch and the UV signal are returned by
/// upstream but never consumed by `decode`, so they are not produced here.)
#[derive(Debug, Clone)]
pub struct SourceModuleHnNsf {
    pub linear_weight: Tensor, // [1, nb_harmonics+1]
    pub linear_bias: Tensor,   // [1]
    pub nb_harmonics: usize,
}

impl SourceModuleHnNsf {
    pub fn zeros(nb_harmonics: usize) -> Self {
        Self {
            linear_weight: Tensor::zeros(vec![1, nb_harmonics + 1]),
            linear_bias: Tensor::zeros(vec![1]),
            nb_harmonics,
        }
    }

    pub fn random(nb_harmonics: usize, seed: u64) -> Self {
        Self {
            linear_weight: Tensor::rand(vec![1, nb_harmonics + 1], seed, -0.02, 0.02),
            linear_bias: Tensor::zeros(vec![1]),
            nb_harmonics,
        }
    }

    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        nb_harmonics: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let linear_weight = req_tensor(w, &format!("{prefix}.l_linear.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![1, nb_harmonics + 1]));
        let linear_bias = req_tensor(w, &format!("{prefix}.l_linear.bias"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![1]));
        Ok(Self {
            linear_weight,
            linear_bias,
            nb_harmonics,
        })
    }

    /// Audio-rate F0 → merged excitation `[samples]`, each sample
    /// `tanh(w · sine_harmonics[t] + b)`.
    pub fn forward(&self, f0_up: &[f32], rng: &mut Rng) -> Vec<f32> {
        let sine = sine_harmonics(
            f0_up,
            self.nb_harmonics,
            NSF_SINE_AMP,
            NSF_NOISE_STD,
            NSF_VOICED_THRESHOLD,
            rng,
        );
        let l = f0_up.len();
        let mut out = vec![0.0f32; l];
        for (t, o) in out.iter_mut().enumerate() {
            let mut acc = self.linear_bias.data[0];
            for (w, srow) in self.linear_weight.data.iter().zip(sine.iter()) {
                acc += w * srow[t];
            }
            *o = acc.tanh();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// F0 predictor
// ---------------------------------------------------------------------------

/// ConvRNNF0Predictor: 5× weight-normed Conv1d + ELU, then
/// `Linear(512→1)` and `abs()` → F0 in Hz, one value per mel frame.
/// Upstream `f0_predictor.py` (the "RNN" in the name is historical —
/// there is no recurrence in the module).
#[derive(Debug, Clone)]
pub struct ConvRnnF0Predictor {
    pub convs: Vec<Conv1d>,        // 5: (80→512), then 4× (512→512), k3 p1
    pub classifier_weight: Tensor, // [1, 512]
    pub classifier_bias: Tensor,   // [1]
}

impl ConvRnnF0Predictor {
    pub fn zeros() -> Self {
        let mut convs = vec![Conv1d::zeros(80, 512, 3, 1, 1, 1)];
        for _ in 0..4 {
            convs.push(Conv1d::zeros(512, 512, 3, 1, 1, 1));
        }
        Self {
            convs,
            classifier_weight: Tensor::zeros(vec![1, 512]),
            classifier_bias: Tensor::zeros(vec![1]),
        }
    }

    pub fn random(seed: u64) -> Self {
        let mut convs = vec![Conv1d::random(80, 512, 3, 1, 1, 1, seed)];
        for i in 0..4 {
            convs.push(Conv1d::random(512, 512, 3, 1, 1, 1, seed + 1 + i as u64));
        }
        Self {
            convs,
            classifier_weight: Tensor::rand(vec![1, 512], seed + 10, -0.02, 0.02),
            classifier_bias: Tensor::zeros(vec![1]),
        }
    }

    pub fn from_weights(w: &MmapWeights, prefix: &str, missing: &mut Vec<String>) -> Result<Self> {
        let mut convs = Vec::new();
        for (i, (in_ch, idx)) in [(80usize, 0usize), (512, 2), (512, 4), (512, 6), (512, 8)]
            .into_iter()
            .enumerate()
        {
            let _ = i;
            convs.push(load_wn_conv1d(
                w,
                &format!("{prefix}.condnet.{idx}"),
                in_ch,
                512,
                3,
                1,
                1,
                1,
                missing,
            )?);
        }
        let classifier_weight = req_tensor(w, &format!("{prefix}.classifier.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![1, 512]));
        let classifier_bias = req_tensor(w, &format!("{prefix}.classifier.bias"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![1]));
        Ok(Self {
            convs,
            classifier_weight,
            classifier_bias,
        })
    }

    /// mel `[1, 80, T]` → F0 `[T]` (Hz, ≥ 0).
    pub fn forward(&self, mel_bct: &Tensor) -> Result<Vec<f32>> {
        if mel_bct.ndim() != 3 || mel_bct.shape[0] != 1 || mel_bct.shape[1] != 80 {
            return Err(ChatterboxError::Shape(format!(
                "f0 predictor needs [1, 80, T], got {:?}",
                mel_bct.shape
            )));
        }
        let t = mel_bct.shape[2];
        let mut x = mel_bct.clone();
        for conv in &self.convs {
            x = elu(&conv.forward(&x)?);
        }
        // x [1, 512, T] → [T, 512] → Linear(512→1) → abs.
        let mut data = vec![0.0f32; t * 512];
        for ti in 0..t {
            for c in 0..512 {
                data[ti * 512 + c] = x.data[c * t + ti];
            }
        }
        let xt = Tensor::new(vec![t, 512], data)?;
        let lin = Linear::new(
            self.classifier_weight.clone(),
            Some(self.classifier_bias.clone()),
        )?;
        let y = lin.forward(&xt)?;
        Ok(y.data.iter().map(|v| v.abs()).collect())
    }
}

// ---------------------------------------------------------------------------
// STFT of the source (complex, center=True reflect padding)
// ---------------------------------------------------------------------------

/// Complex STFT with `center=True` reflect padding (torch.stft defaults),
/// returning frames × (n_fft/2+1) complex bins. The reflect padding here is
/// the correct one (both sides descend from the edge); note `fft::stft_mag`
/// reverses the right pad — see the report, not fixed here (other file).
pub fn stft_complex(signal: &[f32], n_fft: usize, hop: usize, window: &[f32]) -> Vec<Vec<C32>> {
    assert_eq!(window.len(), n_fft);
    let pad = n_fft / 2;
    let mut padded = Vec::with_capacity(signal.len() + 2 * pad);
    for i in (1..=pad).rev() {
        padded.push(*signal.get(i).unwrap_or(&0.0));
    }
    padded.extend_from_slice(signal);
    for i in 1..=pad {
        let idx = signal.len().saturating_sub(1 + i);
        padded.push(*signal.get(idx).unwrap_or(&0.0));
    }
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
        frames.push(spec[..n_fft / 2 + 1].to_vec());
    }
    frames
}

/// `[1, T, C]` mel → `[1, C, T]` (upstream works channel-first).
fn mel_to_bct(mel: &Tensor, n_mels: usize) -> Result<Tensor> {
    let t = mel.shape[1];
    let mut data = vec![0.0f32; n_mels * t];
    for ti in 0..t {
        for c in 0..n_mels {
            data[c * t + ti] = mel.data[ti * n_mels + c];
        }
    }
    Tensor::new(vec![1, n_mels, t], data)
}

/// `ReflectionPad1d((1, 0))`: one reflected sample on the left.
fn reflection_pad_left_1(x: &Tensor) -> Result<Tensor> {
    let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut out = vec![0.0f32; b * c * (t + 1)];
    for bi in 0..b {
        for ci in 0..c {
            let src = if t > 1 { 1 } else { 0 };
            out[(bi * c + ci) * (t + 1)] = x.data[(bi * c + ci) * t + src];
            for ti in 0..t {
                out[(bi * c + ci) * (t + 1) + ti + 1] = x.data[(bi * c + ci) * t + ti];
            }
        }
    }
    Tensor::new(vec![b, c, t + 1], out)
}

/// Source downsample factors, from the upsample rates:
/// `downsample_rates = [1] + upsample_rates[::-1][:-1]`,
/// cumulative product, reversed. For `[8, 5, 3]` → `[15, 3, 1]`.
fn source_downsample_rates(upsample_rates: &[usize]) -> Vec<usize> {
    let mut rates = vec![1usize];
    // [::-1][:-1]: reversed upsample rates without their last element.
    rates.extend(
        upsample_rates
            .iter()
            .rev()
            .take(upsample_rates.len().saturating_sub(1)),
    );
    let mut cum = Vec::with_capacity(rates.len());
    let mut acc = 1usize;
    for r in &rates {
        acc *= *r;
        cum.push(acc);
    }
    cum.reverse();
    cum
}

// ---------------------------------------------------------------------------
// HiFT generator
// ---------------------------------------------------------------------------

/// HiFT generator — full forward is real in v0.2.
pub struct HiftGenerator {
    pub cfg: VocoderConfig,
    pub conv_pre: Conv1d,
    pub ups: Vec<ConvTranspose1d>,
    pub source_downs: Vec<Conv1d>,
    pub source_resblocks: Vec<ResBlock>,
    pub resblocks: Vec<ResBlock>,
    pub conv_post: Conv1d,
    pub f0_predictor: ConvRnnF0Predictor,
    pub source: SourceModuleHnNsf,
}

impl HiftGenerator {
    /// Zero weights (deterministic, finite output — useful for shape tests).
    pub fn new(cfg: VocoderConfig) -> Self {
        Self::zeros(cfg)
    }

    pub fn zeros(cfg: VocoderConfig) -> Self {
        let base = cfg.base_channels;
        let mut ups = Vec::new();
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(cfg.upsample_kernel_sizes.iter())
            .enumerate()
        {
            ups.push(ConvTranspose1d::zeros(
                base >> i,
                base >> (i + 1),
                k,
                u,
                (k - u) / 2,
            ));
        }
        let down_rates = source_downsample_rates(&cfg.upsample_rates);
        let mut source_downs = Vec::new();
        let mut source_resblocks = Vec::new();
        for (i, &u) in down_rates.iter().enumerate() {
            let ch = base >> (i + 1);
            if u == 1 {
                source_downs.push(Conv1d::zeros(18, ch, 1, 1, 0, 1));
            } else {
                source_downs.push(Conv1d::zeros(18, ch, u * 2, u, u / 2, 1));
            }
            source_resblocks.push(ResBlock::zeros(
                ch,
                SOURCE_RESBLOCK_KERNELS[i],
                &RESBLOCK_DILATIONS,
            ));
        }
        let mut resblocks = Vec::new();
        for i in 0..cfg.upsample_rates.len() {
            let ch = base >> (i + 1);
            for &k in RESBLOCK_KERNELS.iter() {
                resblocks.push(ResBlock::zeros(ch, k, &RESBLOCK_DILATIONS));
            }
        }
        Self {
            conv_pre: Conv1d::zeros(cfg.in_channels, base, 7, 1, 3, 1),
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post: Conv1d::zeros(base >> cfg.upsample_rates.len(), 18, 7, 1, 3, 1),
            f0_predictor: ConvRnnF0Predictor::zeros(),
            source: SourceModuleHnNsf::zeros(cfg.nb_harmonics),
            cfg,
        }
    }

    /// Small random weights (tests / shape checks, no real audio).
    pub fn random(cfg: VocoderConfig, seed: u64) -> Self {
        let base = cfg.base_channels;
        let mut s = seed;
        let mut next = || {
            s += 1;
            s
        };
        let mut ups = Vec::new();
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(cfg.upsample_kernel_sizes.iter())
            .enumerate()
        {
            ups.push(ConvTranspose1d::random(
                base >> i,
                base >> (i + 1),
                k,
                u,
                (k - u) / 2,
                next(),
            ));
        }
        let down_rates = source_downsample_rates(&cfg.upsample_rates);
        let mut source_downs = Vec::new();
        let mut source_resblocks = Vec::new();
        for (i, &u) in down_rates.iter().enumerate() {
            let ch = base >> (i + 1);
            if u == 1 {
                source_downs.push(Conv1d::random(18, ch, 1, 1, 0, 1, next()));
            } else {
                source_downs.push(Conv1d::random(18, ch, u * 2, u, u / 2, 1, next()));
            }
            source_resblocks.push(ResBlock::random(
                ch,
                SOURCE_RESBLOCK_KERNELS[i],
                &RESBLOCK_DILATIONS,
                next(),
            ));
        }
        let mut resblocks = Vec::new();
        for i in 0..cfg.upsample_rates.len() {
            let ch = base >> (i + 1);
            for &k in RESBLOCK_KERNELS.iter() {
                resblocks.push(ResBlock::random(ch, k, &RESBLOCK_DILATIONS, next()));
            }
        }
        Self {
            conv_pre: Conv1d::random(cfg.in_channels, base, 7, 1, 3, 1, next()),
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post: Conv1d::random(base >> cfg.upsample_rates.len(), 18, 7, 1, 3, 1, next()),
            f0_predictor: ConvRnnF0Predictor::random(next()),
            source: SourceModuleHnNsf::random(cfg.nb_harmonics, next()),
            cfg,
        }
    }

    /// Load `mel2wav.*` from a `s3gen.safetensors` mmap. Fails with the
    /// full missing-key list when any required tensor is absent.
    pub fn from_weights(cfg: VocoderConfig, w: &MmapWeights) -> Result<Self> {
        let mut missing: Vec<String> = Vec::new();
        let p = "mel2wav";
        let base = cfg.base_channels;
        let conv_pre = load_wn_conv1d(
            w,
            &format!("{p}.conv_pre"),
            cfg.in_channels,
            base,
            7,
            1,
            3,
            1,
            &mut missing,
        )?;
        let mut ups = Vec::new();
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(cfg.upsample_kernel_sizes.iter())
            .enumerate()
        {
            ups.push(load_wn_conv_transpose1d(
                w,
                &format!("{p}.ups.{i}"),
                base >> i,
                base >> (i + 1),
                k,
                u,
                (k - u) / 2,
                &mut missing,
            )?);
        }
        let down_rates = source_downsample_rates(&cfg.upsample_rates);
        let mut source_downs = Vec::new();
        let mut source_resblocks = Vec::new();
        for (i, &u) in down_rates.iter().enumerate() {
            let ch = base >> (i + 1);
            if u == 1 {
                source_downs.push(load_plain_conv1d(
                    w,
                    &format!("{p}.source_downs.{i}"),
                    18,
                    ch,
                    1,
                    1,
                    0,
                    1,
                    &mut missing,
                )?);
            } else {
                source_downs.push(load_plain_conv1d(
                    w,
                    &format!("{p}.source_downs.{i}"),
                    18,
                    ch,
                    u * 2,
                    u,
                    u / 2,
                    1,
                    &mut missing,
                )?);
            }
            source_resblocks.push(ResBlock::from_weights(
                w,
                &format!("{p}.source_resblocks.{i}"),
                ch,
                SOURCE_RESBLOCK_KERNELS[i],
                &RESBLOCK_DILATIONS,
                &mut missing,
            )?);
        }
        let mut resblocks = Vec::new();
        for i in 0..cfg.upsample_rates.len() {
            let ch = base >> (i + 1);
            for (j, &k) in RESBLOCK_KERNELS.iter().enumerate() {
                resblocks.push(ResBlock::from_weights(
                    w,
                    &format!("{p}.resblocks.{}", i * RESBLOCK_KERNELS.len() + j),
                    ch,
                    k,
                    &RESBLOCK_DILATIONS,
                    &mut missing,
                )?);
            }
        }
        let conv_post = load_wn_conv1d(
            w,
            &format!("{p}.conv_post"),
            base >> cfg.upsample_rates.len(),
            18,
            7,
            1,
            3,
            1,
            &mut missing,
        )?;
        let f0_predictor =
            ConvRnnF0Predictor::from_weights(w, &format!("{p}.f0_predictor"), &mut missing)?;
        let source = SourceModuleHnNsf::from_weights(
            w,
            &format!("{p}.m_source"),
            cfg.nb_harmonics,
            &mut missing,
        )?;
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "mel2wav missing {} tensors: {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self {
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            f0_predictor,
            source,
            cfg,
        })
    }

    /// mel `[1, T, 80]` → waveform @24kHz. RNG is seeded from wall-clock
    /// time (upstream is non-deterministic by design).
    pub fn forward(&self, mel: &Tensor) -> Result<Vec<f32>> {
        let mut rng = time_seeded_rng();
        self.forward_with_rng(mel, &mut rng)
    }

    /// Deterministic variant: explicit RNG (tests, reproducibility).
    pub fn forward_with_rng(&self, mel: &Tensor, rng: &mut Rng) -> Result<Vec<f32>> {
        if mel.ndim() != 3 || mel.shape[0] != 1 || mel.shape[2] != self.cfg.in_channels {
            return Err(ChatterboxError::Shape(format!(
                "HiFTGenerator needs mel [1, T, {}], got {:?}",
                self.cfg.in_channels, mel.shape
            )));
        }
        let t = mel.shape[1];
        if t == 0 {
            return Err(ChatterboxError::Shape("HiFTGenerator needs T >= 1".into()));
        }
        let mel_bct = mel_to_bct(mel, self.cfg.in_channels)?;
        // mel → f0 → upsample ×480 (nearest) → source excitation.
        let f0 = self.f0_predictor.forward(&mel_bct)?;
        let up = self.cfg.upsample_rates.iter().product::<usize>() * self.cfg.istft_hop;
        let mut f0_up = Vec::with_capacity(t * up);
        for &f in &f0 {
            for _ in 0..up {
                f0_up.push(f);
            }
        }
        let s = self.source.forward(&f0_up, rng);
        self.decode(&mel_bct, &s)
    }

    /// Upstream `HiFTGenerator.decode`: mel + source → waveform.
    /// (Streaming `cache_source` is not implemented — sync path only,
    /// matching upstream's `inference` with an empty cache.)
    fn decode(&self, mel_bct: &Tensor, s: &[f32]) -> Result<Vec<f32>> {
        // STFT of the source: [B, 9, TT] real + [B, 9, TT] imag → [1, 18, TT].
        let window = hann_window(self.cfg.istft_n_fft);
        let spec = stft_complex(s, self.cfg.istft_n_fft, self.cfg.istft_hop, &window);
        let tt = spec.len();
        let mut s_data = vec![0.0f32; 18 * tt];
        for (ti, frame) in spec.iter().enumerate() {
            for k in 0..9 {
                s_data[k * tt + ti] = frame[k].re;
                s_data[(9 + k) * tt + ti] = frame[k].im;
            }
        }
        let s_stft = Tensor::new(vec![1, 18, tt], s_data)?;
        let mut x = self.conv_pre.forward(mel_bct)?;
        for i in 0..self.ups.len() {
            x = leaky_relu(&x, 0.1);
            x = self.ups[i].forward(&x)?;
            if i == self.ups.len() - 1 {
                x = reflection_pad_left_1(&x)?;
            }
            // Source fusion.
            let mut si = self.source_downs[i].forward(&s_stft)?;
            si = self.source_resblocks[i].forward(&si)?;
            x = x.add(&si)?;
            // Mean over the 3 kernel ResBlocks of this stage.
            let n_k = RESBLOCK_KERNELS.len();
            let mut xs = self.resblocks[i * n_k].forward(&x)?;
            for j in 1..n_k {
                let r = self.resblocks[i * n_k + j].forward(&x)?;
                xs = xs.add(&r)?;
            }
            x = xs.mul_scalar(1.0 / n_k as f32);
        }
        x = leaky_relu(&x, 0.01);
        let post = self.conv_post.forward(&x)?;
        istft_from_post(&post, &self.cfg)
    }
}

fn time_seeded_rng() -> Rng {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    Rng::new(nanos ^ 0x9e37_79b9_7f4a_7c15)
}

/// Magnitude/phase → complex bin, upstream `hifigan.py:440,404-413`:
/// `phase = sin(x)`, `real = mag·cos(phase)`, `imag = mag·sin(phase)`
/// — the bin is `mag·e^{i·sin(x)}`. (The old code used
/// `real = mag·√(1−sin²x)`, confusing `sin(phase)` with `sin(x)`;
/// `√(1−sin²x) = |cos x|` where `cos(sin x)` is needed. Magnitude is
/// preserved either way; the error is phase incoherence.)
fn mag_phase_to_complex(mag: f32, phase_raw: f32) -> C32 {
    let ph = phase_raw.sin();
    C32::new(mag * ph.cos(), mag * ph.sin())
}

/// iSTFT for HiFT's conv_post output: magnitude `exp(x[:, :9])`,
/// phase `sin(x[:, 9:])`, n_fft 16, hop 4.
/// `post`: [1, 18, T_frames] (9 mag + 9 phase channels) → waveform.
/// Returns `(T-1)*hop = 480·T_mel` samples: the overlap-add output is
/// trimmed by `n_fft/2` on each end, matching upstream
/// `torch.istft(center=True)` (see the module length note — the trim
/// also removes the under-normalized edge samples that clicked).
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
            // Upstream `_istft` (hifigan.py:412) clips magnitude at 1e2
            // before the iSTFT; without the clip an overdriven conv_post
            // output is amplified without bound instead of capped at
            // ln(100) ≈ 4.6.
            let mag = post.data[k * t + ti].exp().min(100.0);
            frame.push(mag_phase_to_complex(mag, post.data[(9 + k) * t + ti]));
        }
        spec.push(frame);
    }
    let wav = istft(&spec, n_fft, cfg.istft_hop);
    // torch.istft(center=True) trims n_fft/2 samples from each end.
    let trim = n_fft / 2;
    let wav = if wav.len() > 2 * trim {
        wav[trim..wav.len() - trim].to_vec()
    } else {
        Vec::new()
    };
    Ok(wav
        .into_iter()
        .map(|x| x.clamp(-cfg.audio_limit, cfg.audio_limit))
        .collect())
}

/// Post-processing fade (upstream `S3Token2Wav`): the `2·n_trim` buffer is
/// zeros for the first `n_trim` samples (20 ms silenced) then a cosine
/// ramp 0→1 over the next `n_trim` samples (20 ms), i.e. a 40 ms fade-in
/// in total. `n_trim = sample_rate / 50` (480 @ 24 kHz).
pub fn trim_fade(wav: &mut [f32], sample_rate: u32) {
    let n_trim = (sample_rate / 50) as usize;
    if n_trim == 0 {
        return;
    }
    for (i, w_i) in wav.iter_mut().enumerate().take(2 * n_trim) {
        if i < n_trim {
            *w_i = 0.0;
        } else {
            // upstream: (cos(linspace(π, 0, n_trim)) + 1) / 2
            let j = (i - n_trim) as f32;
            let denom = (n_trim - 1).max(1) as f32;
            *w_i *= 0.5 - 0.5 * (std::f32::consts::PI * j / denom).cos();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> VocoderConfig {
        VocoderConfig {
            base_channels: 32,
            ..Default::default()
        }
    }

    #[test]
    fn conv1d_pointwise() {
        let w = Tensor::new(vec![1, 1, 1], vec![2.0]).unwrap();
        let conv = Conv1d::new(w, Some(Tensor::new(vec![1], vec![1.0]).unwrap()), 1, 0, 1).unwrap();
        let x = Tensor::ones(vec![1, 1, 3]);
        assert_eq!(conv.forward(&x).unwrap().data, vec![3.0, 3.0, 3.0]);
    }

    #[test]
    fn conv1d_dilated_delta() {
        // kernel [1, 0, 1], dilation 2, padding 2: output = x[t-2] + x[t+2].
        let w = Tensor::new(vec![1, 1, 3], vec![1.0, 0.0, 1.0]).unwrap();
        let conv = Conv1d::new(w, None, 1, 2, 2).unwrap();
        let x = Tensor::new(vec![1, 1, 5], vec![0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let y = conv.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 1, 5]);
        assert_eq!(y.data, vec![1.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn conv_transpose1d_upsample() {
        let w = Tensor::new(vec![1, 1, 2], vec![1.0, 1.0]).unwrap();
        let conv = ConvTranspose1d::new(w, None, 2, 0).unwrap();
        let x = Tensor::new(vec![1, 1, 2], vec![1.0, 2.0]).unwrap();
        let y = conv.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 1, 4]);
        assert_eq!(y.data, vec![1.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn resblock_zero_weights_is_identity() {
        let rb = ResBlock::zeros(8, 7, &[1, 3, 5]);
        let x = Tensor::rand(vec![1, 8, 6], 4, -1.0, 1.0);
        let y = rb.forward(&x).unwrap();
        assert_eq!(y.shape, x.shape);
        for (a, b) in y.data.iter().zip(x.data.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn resblock_random_shape() {
        let rb = ResBlock::random(8, 3, &[1, 3, 5], 5);
        let x = Tensor::rand(vec![1, 8, 6], 6, -0.1, 0.1);
        let y = rb.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 8, 6]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sine_harmonics_rows_and_bounds() {
        let mut rng = Rng::new(1);
        let f0 = vec![120.0; 4];
        let rows = sine_harmonics(&f0, 8, 0.1, 0.003, 10.0, &mut rng);
        assert_eq!(rows.len(), 9); // fundamental + 8 harmonics
        assert!(rows.iter().all(|r| r.len() == 4));
        // sine (≤0.1) + noise (σ 0.003): bounded well below 0.2.
        assert!(rows.iter().flatten().all(|&x| x.abs() < 0.2));
    }

    #[test]
    fn sine_harmonics_unvoiced_is_noise_only() {
        // Upstream: unvoiced sine is gated to 0, leaving only the noise
        // branch (σ = sine_amp/3 ≈ 0.033) — NOT silence.
        let mut rng = Rng::new(2);
        let f0 = vec![0.0; 8];
        let rows = sine_harmonics(&f0, 8, 0.1, 0.003, 10.0, &mut rng);
        assert_eq!(rows.len(), 9);
        let all: Vec<f32> = rows.into_iter().flatten().collect();
        assert!(all.iter().any(|&x| x != 0.0));
        assert!(all.iter().all(|&x| x.abs() < 0.25));
        let mean: f32 = all.iter().sum::<f32>() / all.len() as f32;
        assert!(mean.abs() < 0.02, "noise mean {mean}");
    }

    #[test]
    fn f0_predictor_shape_and_nonnegative() {
        let p = ConvRnnF0Predictor::random(3);
        let mel = Tensor::rand(vec![1, 80, 5], 7, -1.0, 1.0);
        let f0 = p.forward(&mel).unwrap();
        assert_eq!(f0.len(), 5);
        assert!(f0.iter().all(|&f| f >= 0.0 && f.is_finite()));
    }

    #[test]
    fn source_module_tanh_bounded() {
        let s = SourceModuleHnNsf::random(8, 4);
        let mut rng = Rng::new(5);
        let f0_up = vec![150.0; 480];
        let out = s.forward(&f0_up, &mut rng);
        assert_eq!(out.len(), 480);
        assert!(out.iter().all(|&x| x.abs() <= 1.0 && x.is_finite()));
    }

    #[test]
    fn stft_complex_frame_count() {
        let sig = vec![0.0f32; 480];
        let win = hann_window(16);
        let spec = stft_complex(&sig, 16, 4, &win);
        // center=True: (480 + 16 − 16) / 4 + 1 = 121 frames.
        assert_eq!(spec.len(), 121);
        assert!(spec.iter().flatten().all(|c| c.re == 0.0 && c.im == 0.0));
    }

    #[test]
    fn full_vocoder_small_cfg_shape() {
        let gen = HiftGenerator::random(small_cfg(), 11);
        let mel = Tensor::rand(vec![1, 3, 80], 12, -1.0, 1.0);
        let mut rng = Rng::new(13);
        let wav = gen.forward_with_rng(&mel, &mut rng).unwrap();
        // (120·3) post frames → (361−1)·4 = 1440 samples (center trim).
        assert_eq!(wav.len(), 1440);
        assert!(wav.iter().all(|&x| x.is_finite() && x.abs() <= 0.99));
    }

    #[test]
    fn full_vocoder_deterministic_with_seed() {
        let gen = HiftGenerator::random(small_cfg(), 21);
        let mel = Tensor::rand(vec![1, 2, 80], 22, -1.0, 1.0);
        let a = gen.forward_with_rng(&mel, &mut Rng::new(23)).unwrap();
        let b = gen.forward_with_rng(&mel, &mut Rng::new(23)).unwrap();
        assert_eq!(a, b);
        let c = gen.forward_with_rng(&mel, &mut Rng::new(24)).unwrap();
        assert_ne!(a, c, "different RNG seeds must change the source noise");
    }

    #[test]
    fn full_vocoder_zero_weights_finite() {
        let gen = HiftGenerator::new(small_cfg());
        let mel = Tensor::rand(vec![1, 2, 80], 25, -1.0, 1.0);
        let wav = gen.forward_with_rng(&mel, &mut Rng::new(26)).unwrap();
        assert_eq!(wav.len(), 960);
        assert!(wav.iter().all(|&x| x.is_finite() && x.abs() <= 0.99));
    }

    #[test]
    fn istft_from_post_shape() {
        let cfg = VocoderConfig::default();
        let post = Tensor::rand(vec![1, 18, 10], 5, -1.0, 1.0);
        let wav = istft_from_post(&post, &cfg).unwrap();
        // (10-1)*4 = 36 samples (torch.istft center=True trim).
        assert_eq!(wav.len(), 36);
        assert!(wav.iter().all(|&x| x.abs() <= 0.99));
    }

    #[test]
    fn phase_reconstruction_spot_values() {
        // Upstream `hifigan.py:440`: phase = sin(x), bin = mag·e^{i·phase}.
        // mag 2, x = π/2 → phase = 1 → (2·cos 1, 2·sin 1).
        let c = mag_phase_to_complex(2.0, std::f32::consts::FRAC_PI_2);
        assert!((c.re - 2.0 * 1.0f32.cos()).abs() < 1e-6, "re {}", c.re);
        assert!((c.im - 2.0 * 1.0f32.sin()).abs() < 1e-6, "im {}", c.im);
        // x = 0 → phase 0 → (mag, 0); x = π → sin π ≈ 0 → (mag, 0).
        let c = mag_phase_to_complex(3.0, 0.0);
        assert!((c.re - 3.0).abs() < 1e-6 && c.im.abs() < 1e-6);
        let c = mag_phase_to_complex(3.0, std::f32::consts::PI);
        assert!((c.re - 3.0).abs() < 1e-5 && c.im.abs() < 1e-5);
        // Magnitude is preserved for every phase input (the old
        // √(1−sin²x) formula also preserved it — the bug was phase only,
        // so check the phase itself too: x = π/6 → phase = 0.5).
        for x in [0.3f32, 1.0, 2.0, -0.7, 3.0] {
            let c = mag_phase_to_complex(2.5, x);
            let mag = (c.re * c.re + c.im * c.im).sqrt();
            assert!((mag - 2.5).abs() < 1e-5, "x={x} mag {mag}");
            let ph = x.sin();
            assert!((c.re - 2.5 * ph.cos()).abs() < 1e-6, "x={x} re {}", c.re);
            assert!((c.im - 2.5 * ph.sin()).abs() < 1e-6, "x={x} im {}", c.im);
        }
    }

    #[test]
    fn istft_from_post_has_no_end_click() {
        // Regression test for the deterministic 0.21 end-click (round-2
        // measurement §11): a DC-only final frame. Untrimmed, the last
        // OLA sample divides by the Hann envelope ≈ 0.0015 and the
        // constant 1/16-per-sample frame blows up to the ±0.99 clamp;
        // with the center=True trim the tail stays at signal level.
        let cfg = VocoderConfig::default();
        let t = 10usize;
        let mut data = vec![-10.0f32; 18 * t];
        // Mag channel 0 occupies data[0..t] (layout: channel k at k*t+ti).
        data[..t].fill(0.0); // exp(0) = 1
        let post = Tensor::new(vec![1, 18, t], data).unwrap();
        let wav = istft_from_post(&post, &cfg).unwrap();
        assert_eq!(wav.len(), 36);
        let peak = wav.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak < 0.2, "peak {peak} — end-click regression");
        assert!(
            wav.last().unwrap().abs() < 0.2,
            "last sample {} — end-click regression",
            wav.last().unwrap()
        );
    }

    #[test]
    fn trim_fade_matches_upstream() {
        // Upstream: first 480 samples silenced, next 480 cosine ramp 0→1.
        let mut wav = vec![1.0f32; 2000];
        trim_fade(&mut wav, 24_000);
        assert!(wav[..480].iter().all(|&x| x == 0.0));
        assert!(wav[480] < 0.01);
        assert!((wav[959] - 1.0).abs() < 0.01);
        assert!((wav[960] - 1.0).abs() < 1e-6);
        assert!((wav[1999] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn source_downsample_rates_values() {
        assert_eq!(super::source_downsample_rates(&[8, 5, 3]), vec![15, 3, 1]);
    }

    #[test]
    fn weight_norm_fusion_parametrizations_format() {
        // Tiny safetensors file in the NEW format: g=[10] (as [1,1,1]),
        // v=[[3,4]] (norm 5) → fused [6,8].
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-vocoder");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wn2.safetensors");
        let vb: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let gb: Vec<u8> = [10.0f32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = [
            (
                "conv.parametrizations.weight.original1".to_string(),
                TensorView::new(Dtype::F32, vec![1, 2], &vb).unwrap(),
            ),
            (
                "conv.parametrizations.weight.original0".to_string(),
                TensorView::new(Dtype::F32, vec![1, 1, 1], &gb).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let mut missing = Vec::new();
        let fused = fuse_weight_norm(&w, "conv", &mut missing).unwrap();
        assert!(missing.is_empty());
        assert!((fused.data[0] - 6.0).abs() < 1e-6);
        assert!((fused.data[1] - 8.0).abs() < 1e-6);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn from_weights_missing_keys_errors() {
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-vocoder");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.safetensors");
        let bytes: Vec<u8> = [1.0f32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = [(
            "x".to_string(),
            TensorView::new(Dtype::F32, vec![1], &bytes).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let r = HiftGenerator::from_weights(small_cfg(), &w);
        assert!(r.is_err(), "missing mel2wav keys must fail loudly");
        std::fs::remove_file(&path).unwrap();
    }
}
