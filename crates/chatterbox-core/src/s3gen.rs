//! S3Gen — speech tokens → mel (CFM) → waveform.
//!
//! Upstream: `models/s3gen/{s3gen,flow,flow_matching,decoder}.py`,
//! `transformer/upsample_encoder.py`, `transformer/{attention,encoder_layer,
//! embedding,subsampling,positionwise_feed_forward}.py`, `matcha/decoder.py`,
//! `matcha/transformer.py`, `utils/mask.py`. Derived from CosyVoice
//! (Apache 2.0 — see LICENSES in the repo root).
//!
//! Pipeline (`S3Token2Mel.forward` → `CausalMaskedDiffWithXvec.inference`,
//! `flow.py`):
//! 1. `embed_ref` (10 s 24 kHz ref): S3 tokens + 80-bin mel + CAMPPlus
//!    x-vector (192-d) → `ref_dict`.
//! 2. Token embedding `flow.input_embedding` [6561, 512]; prompt + generated
//!    tokens concatenated; `UpsampleConformerEncoder` → `encoder_proj`
//!    `Linear(512 → 80)` → `mu` [B, 80, T_mel].
//! 3. CFM decoder: `CausalConditionalCFM` — 10 Euler steps, cosine
//!    t-schedule, CFG rate 0.7 (batch doubled, unconditional rows zeroed),
//!    U-Net `ConditionalDecoder` (in 320 = 80 x + 80 mu + 80 spks + 80 cond).
//! 4. Prompt mel region stripped; HiFT vocoder (see `vocoder.rs`).
//!
//! Verified against the real `s3gen.safetensors` header (2,489 keys,
//! fetched 2026-12-01; key list saved at
//! `upstream-research/s3gen_safetensors_keys.json`):
//! - Encoder: **6** `encoders.{0..5}` + **4** `up_encoders.{0..3}`
//!   Conformer layers (the v0.1 note "512-d x 6 layers" understated it —
//!   there is a second 4-layer stack after the ×2 upsample), 512-d, 8 heads,
//!   FFN 2048, Swish, `use_cnn_module=False`, `macaron_style=False`,
//!   `rel_pos_espnet` + `rel_selfattn`. No conv-module / macaron /
//!   `norm_final` keys exist in the checkpoint.
//! - `flow.encoder.embed.out.{0,1}` / `up_embed.out.{0,1}` are the
//!   `LinearNoSubsampling` Linear + LayerNorm (eps 1e-5); the ESPnet
//!   relative positional encoding itself has **no weights** (computed
//!   sinusoid table, `embedding.py:EspnetRelPositionalEncoding`).
//! - Conformer LayerNorms use eps **1e-12** (`encoder_layer.py`);
//!   `after_norm` eps 1e-5.
//! - Decoder: `channels=[256]`, 1 down block, **12** mid blocks, 1 up
//!   block, 4 transformer blocks each, 8 heads × 64 head-dim, GELU FF
//!   (inner 1024, exact erf), time-embed dim 1024. With a single channel
//!   level the "downsample"/"upsample" are causal Conv1d k3 (no resolution
//!   change); `Downsample1D`/`Upsample1D` only apply for multi-level
//!   configs and are implemented for generality.
//! - All weights F32 in the checkpoint.
//!
//! v0.2 status:
//! - Conformer encoder (rel-pos attention, PreLookahead, ×2 upsample),
//!   ConditionalDecoder U-Net, and the full `tokens_to_mel` flow
//!   (mu/conds/spks build + CFG Euler loop) are REAL forwards.
//! - `RefDict::from_ref_wav` is REAL (v0.2 integration): S3TokenizerV2
//!   prompt tokens + 80-bin 24 kHz mel + CAMPPlus x-vector, following
//!   upstream `S3Token2Mel.embed_ref` (token truncation when
//!   `mel_len != 2 * token_len`).
//! - Masks: upstream threads pad/chunk masks through every block. This
//!   port implements the B=1, exact-length inference path (the only path
//!   upstream uses: `assert batch size 1`), where all masks are all-ones
//!   and therefore no-ops. Padded batches are not supported.
//! - Meanflow mode (`meanflow=True`, Turbo) is implemented: the
//!   `time_embed_mixer` (`utils/intmeanflow.py`, `Linear(2048 → 1024,
//!   bias=False)`, `[I | 0]` init) mixes the `t`/`r` time embeddings in
//!   `ConditionalDecoder::forward_meanflow`, and `basic_euler` runs the
//!   2-step no-CFG, no-cosine Euler loop (`flow_matching.py:
//!   CausalConditionalCFM.forward` with `meanflow=True`). The standard
//!   10-step cosine/CFG path is unchanged.

use crate::audio::{log_mel_80_s3gen, resample_linear};
use crate::conditioning::CampPlus;
use crate::config::{S3GenConfig, SPEECH_VOCAB_SIZE};
use crate::error::{ChatterboxError, Result};
use crate::nn::{layer_norm, sdpa, Embedding, Linear};
use crate::s3tokenizer::{tokenize_wav, AudioEncoderV2};
use crate::sampling::Rng;
use crate::tensor::Tensor;
use crate::weights::MmapWeights;

// ---------------------------------------------------------------------------
// Shared low-level helpers (also used by `s3tokenizer.rs`)
// ---------------------------------------------------------------------------

/// 1-D convolution over [B, Cin, T].
/// `weight`: [Cout, Cin/groups, K] (PyTorch layout), `bias`: [Cout].
/// `groups` supports depthwise convs (FSMN: groups == Cin == Cout).
pub(crate) fn conv1d_bct(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    groups: usize,
) -> Result<Tensor> {
    if x.ndim() != 3 || weight.ndim() != 3 {
        return Err(ChatterboxError::Shape(format!(
            "conv1d_bct needs [B,C,T] x [Co,Ci/g,K], got {:?} x {:?}",
            x.shape, weight.shape
        )));
    }
    let (b, cin, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (cout, cin_g, k) = (weight.shape[0], weight.shape[1], weight.shape[2]);
    if cin != cin_g * groups || cout % groups != 0 {
        return Err(ChatterboxError::Shape(format!(
            "conv1d_bct groups mismatch: x {:?} w {:?} groups {groups}",
            x.shape, weight.shape
        )));
    }
    if let Some(bias) = bias {
        if bias.shape != vec![cout] {
            return Err(ChatterboxError::Shape(format!(
                "conv1d bias {:?} != [{cout}]",
                bias.shape
            )));
        }
    }
    let tout = (t + pad_left + pad_right).saturating_sub(k) / stride + 1;
    let cout_g = cout / groups;
    let mut out = vec![0.0f32; b * cout * tout];
    for bi in 0..b {
        for g in 0..groups {
            for oc in 0..cout_g {
                let oc_glob = g * cout_g + oc;
                for ti in 0..tout {
                    let mut acc = bias.map(|bb| bb.data[oc_glob]).unwrap_or(0.0);
                    for ic in 0..cin_g {
                        let ic_glob = g * cin_g + ic;
                        for ki in 0..k {
                            let src =
                                ti as isize * stride as isize + ki as isize - pad_left as isize;
                            if src >= 0 && (src as usize) < t {
                                acc += x.data[(bi * cin + ic_glob) * t + src as usize]
                                    * weight.data[(oc_glob * cin_g + ic) * k + ki];
                            }
                        }
                    }
                    out[(bi * cout + oc_glob) * tout + ti] = acc;
                }
            }
        }
    }
    Tensor::new(vec![b, cout, tout], out)
}

/// 1-D transposed convolution over [B, Cin, T].
/// `weight`: [Cin, Cout/groups, K] (PyTorch `ConvTranspose1d` layout).
/// Used by the general (multi-level) U-Net `Upsample1D`; the shipped
/// `channels=[256]` config never executes it (its upsample is causal).
pub(crate) fn conv_transpose1d_bct(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    output_padding: usize,
) -> Result<Tensor> {
    if x.ndim() != 3 || weight.ndim() != 3 {
        return Err(ChatterboxError::Shape(format!(
            "conv_transpose1d_bct needs [B,C,T] x [Ci,Co,K], got {:?} x {:?}",
            x.shape, weight.shape
        )));
    }
    let (b, cin, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (w_cin, cout, k) = (weight.shape[0], weight.shape[1], weight.shape[2]);
    if w_cin != cin {
        return Err(ChatterboxError::Shape(format!(
            "conv_transpose1d cin mismatch: x {:?} w {:?}",
            x.shape, weight.shape
        )));
    }
    let tout = (t - 1) * stride + output_padding + k - 2 * padding;
    let mut out = vec![0.0f32; b * cout * tout];
    for bi in 0..b {
        for oc in 0..cout {
            for to in 0..tout {
                let mut acc = bias.map(|bb| bb.data[oc]).unwrap_or(0.0);
                for ic in 0..cin {
                    for ki in 0..k {
                        // to + padding - ki must be divisible by stride.
                        let num = to as isize + padding as isize - ki as isize;
                        if num < 0 || num % stride as isize != 0 {
                            continue;
                        }
                        let ti = (num / stride as isize) as usize;
                        if ti < t {
                            acc += x.data[(bi * cin + ic) * t + ti]
                                * weight.data[(ic * cout + oc) * k + ki];
                        }
                    }
                }
                out[(bi * cout + oc) * tout + to] = acc;
            }
        }
    }
    Tensor::new(vec![b, cout, tout], out)
}

/// Dense layer over the last dim: y = x @ W^T (+ b), W [out, in].
/// Works for any leading dims (uses `matmul_last`).
pub(crate) fn linear_last(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if weight.ndim() != 2 {
        return Err(ChatterboxError::Shape(format!(
            "linear_last weight must be 2-D, got {:?}",
            weight.shape
        )));
    }
    let y = x.matmul_last(&weight.transpose2d()?)?;
    match bias {
        Some(b) => {
            if b.shape != vec![weight.shape[0]] {
                return Err(ChatterboxError::Shape(format!(
                    "linear_last bias {:?} != [{}]",
                    b.shape, weight.shape[0]
                )));
            }
            let last = weight.shape[0];
            let mut data = y.data.clone();
            for (i, v) in data.iter_mut().enumerate() {
                *v += b.data[i % last];
            }
            Ok(Tensor {
                shape: y.shape,
                data,
            })
        }
        None => Ok(y),
    }
}

/// Swap axes 1 and 2 of a 3-D tensor: [B, C, T] ↔ [B, T, C].
pub(crate) fn transpose_bct(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 3 {
        return Err(ChatterboxError::Shape(format!(
            "transpose_bct needs 3-D, got {:?}",
            x.shape
        )));
    }
    let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut out = vec![0.0f32; b * c * t];
    for bi in 0..b {
        for ci in 0..c {
            for ti in 0..t {
                out[(bi * t + ti) * c + ci] = x.data[(bi * c + ci) * t + ti];
            }
        }
    }
    Tensor::new(vec![b, t, c], out)
}

/// Swap axes 1 and 2 of a 4-D tensor: [B, H, T, D] ↔ [B, T, H, D].
pub(crate) fn transpose_4d_12(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(ChatterboxError::Shape(format!(
            "transpose_4d_12 needs 4-D, got {:?}",
            x.shape
        )));
    }
    let (b, h, t, d) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let mut out = vec![0.0f32; b * h * t * d];
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    out[((bi * t + ti) * h + hi) * d + di] =
                        x.data[((bi * h + hi) * t + ti) * d + di];
                }
            }
        }
    }
    Tensor::new(vec![b, t, h, d], out)
}

/// Transpose the last two axes of a 4-D tensor: [B, H, M, K] → [B, H, K, M].
pub(crate) fn transpose_4d_last2(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(ChatterboxError::Shape(format!(
            "transpose_4d_last2 needs 4-D, got {:?}",
            x.shape
        )));
    }
    let (b, h, m, k) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let mut out = vec![0.0f32; b * h * m * k];
    for bi in 0..b {
        for hi in 0..h {
            for mi in 0..m {
                for ki in 0..k {
                    out[((bi * h + hi) * k + ki) * m + mi] =
                        x.data[((bi * h + hi) * m + mi) * k + ki];
                }
            }
        }
    }
    Tensor::new(vec![b, h, k, m], out)
}

/// Batched matmul [B, H, M, K] x [B2, H, K, N] → [B, H, M, N]; a batch-1
/// rhs broadcasts over the lhs batch (used for the shared rel-pos table).
pub(crate) fn bmm4(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() != 4 || b.ndim() != 4 || a.shape[1] != b.shape[1] || a.shape[3] != b.shape[2] {
        return Err(ChatterboxError::Shape(format!(
            "bmm4 {:?} x {:?}",
            a.shape, b.shape
        )));
    }
    let (ba, h, m, k, n) = (a.shape[0], a.shape[1], a.shape[2], a.shape[3], b.shape[3]);
    let bb = b.shape[0];
    if bb != 1 && bb != ba {
        return Err(ChatterboxError::Shape(format!(
            "bmm4 batch mismatch {:?} x {:?}",
            a.shape, b.shape
        )));
    }
    let mut out = vec![0.0f32; ba * h * m * n];
    for bi in 0..ba {
        let bj = if bb == 1 { 0 } else { bi };
        for hi in 0..h {
            for mi in 0..m {
                for ki in 0..k {
                    let av = a.data[((bi * h + hi) * m + mi) * k + ki];
                    if av == 0.0 {
                        continue;
                    }
                    for ni in 0..n {
                        out[((bi * h + hi) * m + mi) * n + ni] +=
                            av * b.data[((bj * h + hi) * k + ki) * n + ni];
                    }
                }
            }
        }
    }
    Tensor::new(vec![ba, h, m, n], out)
}

/// Error function (Abramowitz & Stegun 7.1.26, |ε| ≤ 1.5e-7).
pub(crate) fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.0614054 * t - 1.453152) * t) + 1.4214137) * t - 0.28449672) * t + 0.2548296)
            * t
            * (-x * x).exp();
    sign * y
}

/// Exact-erf GELU (upstream `nn.GELU` default / diffusers `GELU`).
/// NOTE: this is NOT `Tensor::gelu`, which is the tanh approximation.
pub(crate) fn gelu_erf(x: &Tensor) -> Tensor {
    x.map(|v| 0.5 * v * (1.0 + erf_f32(v / std::f32::consts::SQRT_2)))
}

/// Mish: x · tanh(softplus(x)) (upstream `nn.Mish`, stable softplus).
pub(crate) fn mish(x: &Tensor) -> Tensor {
    x.map(|v| {
        let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
        v * sp.tanh()
    })
}

pub(crate) fn leaky_relu(x: &Tensor, neg_slope: f32) -> Tensor {
    x.map(|v| if v >= 0.0 { v } else { neg_slope * v })
}

/// Transformer-XL relative shift (`attention.py:RelPositionMultiHeadedAttention.
/// rel_shift`): input [B, H, T, 2T-1] → [B, H, T, T].
/// Verified by hand for T=3 (see test): out[i, j] = x[i, j - i + T - 1].
pub(crate) fn rel_shift(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(ChatterboxError::Shape(format!(
            "rel_shift needs 4-D, got {:?}",
            x.shape
        )));
    }
    let (b, h, t, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    if w != 2 * t - 1 {
        return Err(ChatterboxError::Shape(format!(
            "rel_shift needs last dim 2T-1, got {:?}",
            x.shape
        )));
    }
    let mut out = vec![0.0f32; b * h * t * t];
    for bi in 0..b {
        for hi in 0..h {
            for i in 0..t {
                for j in 0..t {
                    let src = j as isize - i as isize + t as isize - 1;
                    out[((bi * h + hi) * t + i) * t + j] =
                        x.data[((bi * h + hi) * t + i) * w + src as usize];
                }
            }
        }
    }
    Tensor::new(vec![b, h, t, t], out)
}

/// ESPnet relative positional encoding table
/// (`embedding.py:EspnetRelPositionalEncoding`, max_len folded to the
/// current T — values depend only on relative position, so this equals
/// the upstream slice `pe[:, pe_len//2 - T + 1 : pe_len//2 + T]`).
/// Returns [1, 2T-1, dim]: rows run over relative positions -(T-1)..(T-1).
pub(crate) fn espnet_rel_pos_emb(t: usize, dim: usize) -> Tensor {
    let mut pos = vec![0.0f32; t * dim];
    for i in 0..t {
        for j in (0..dim).step_by(2) {
            let div = (-((j as f32) * (10000.0f32.ln()) / dim as f32)).exp();
            pos[i * dim + j] = (i as f32 * div).sin();
            if j + 1 < dim {
                pos[i * dim + j + 1] = (i as f32 * div).cos();
            }
        }
    }
    // pe_positive flipped (relative +T-1 .. 0) then pe_negative[1:] (1 .. T-1).
    let mut data = vec![0.0f32; (2 * t - 1) * dim];
    for i in 0..t {
        // flipped positive row i holds position (t-1-i).
        data[i * dim..(i + 1) * dim].copy_from_slice(&pos[(t - 1 - i) * dim..(t - i) * dim]);
    }
    for i in 1..t {
        // negative row: sin(-p), cos(-p) for p = i.
        for j in (0..dim).step_by(2) {
            let div = (-((j as f32) * (10000.0f32.ln()) / dim as f32)).exp();
            data[(t - 1 + i) * dim + j] = (-(i as f32) * div).sin();
            if j + 1 < dim {
                data[(t - 1 + i) * dim + j + 1] = (-(i as f32) * div).cos();
            }
        }
    }
    Tensor {
        shape: vec![1, 2 * t - 1, dim],
        data,
    }
}

/// Sinusoidal time embedding (`matcha/decoder.py:SinusoidalPosEmb`):
/// t [B] (seconds-scale, `scale=1000`) → [B, dim], `cat(sin, cos)`.
/// `dim` must be even (320 upstream).
pub(crate) fn sinusoidal_pos_emb(t: &[f32], dim: usize) -> Result<Tensor> {
    if !dim.is_multiple_of(2) {
        return Err(ChatterboxError::Shape(format!(
            "sinusoidal_pos_emb needs even dim, got {dim}"
        )));
    }
    let half = dim / 2;
    let emb = (10000.0f32.ln()) / (half - 1) as f32;
    let mut data = Vec::with_capacity(t.len() * dim);
    for &tv in t {
        let mut row = vec![0.0f32; dim];
        for i in 0..half {
            let freq = (-(i as f32) * emb).exp();
            let e = 1000.0 * tv * freq;
            row[i] = e.sin();
            row[half + i] = e.cos();
        }
        data.extend_from_slice(&row);
    }
    Tensor::new(vec![t.len(), dim], data)
}

/// Concatenate two [B, C, T] tensors along the channel dim.
pub(crate) fn cat_channels(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() != 3 || b.ndim() != 3 || a.shape[0] != b.shape[0] || a.shape[2] != b.shape[2] {
        return Err(ChatterboxError::Shape(format!(
            "cat_channels {:?} + {:?}",
            a.shape, b.shape
        )));
    }
    let (batch, t) = (a.shape[0], a.shape[2]);
    let (ca, cb) = (a.shape[1], b.shape[1]);
    let mut data = Vec::with_capacity(batch * (ca + cb) * t);
    for bi in 0..batch {
        data.extend_from_slice(&a.data[bi * ca * t..(bi + 1) * ca * t]);
        data.extend_from_slice(&b.data[bi * cb * t..(bi + 1) * cb * t]);
    }
    Tensor::new(vec![batch, ca + cb, t], data)
}

/// L2-normalize each row of a 2-D tensor (upstream `F.normalize(x, dim=1)`).
fn l2_normalize_rows(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 2 {
        return Err(ChatterboxError::Shape(format!(
            "l2_normalize_rows needs 2-D, got {:?}",
            x.shape
        )));
    }
    let (r, c) = (x.shape[0], x.shape[1]);
    let mut data = x.data.clone();
    for i in 0..r {
        let n: f32 = data[i * c..(i + 1) * c]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        let inv = if n > 0.0 { 1.0 / n } else { 0.0 };
        for v in data[i * c..(i + 1) * c].iter_mut() {
            *v *= inv;
        }
    }
    Tensor::new(vec![r, c], data)
}

// ---------------------------------------------------------------------------
// Weight-loading helper (t3.rs pattern: collect missing, report at end)
// ---------------------------------------------------------------------------

struct Loader<'a> {
    w: &'a MmapWeights,
    pub missing: Vec<String>,
}

impl<'a> Loader<'a> {
    fn new(w: &'a MmapWeights) -> Self {
        Self {
            w,
            missing: Vec::new(),
        }
    }

    fn get(&mut self, name: &str) -> Option<Tensor> {
        match self.w.get_f32(name) {
            Ok(t) => Some(t),
            Err(_) => {
                self.missing.push(name.to_string());
                None
            }
        }
    }

    fn finish(self, file: &str) -> Result<()> {
        if !self.missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "{file} missing {} required tensors (first 10): {:?}",
                self.missing.len(),
                &self.missing[..self.missing.len().min(10)]
            )));
        }
        Ok(())
    }
}

fn load_linear(l: &mut Loader, prefix: &str, with_bias: bool) -> Option<Linear> {
    let w = l.get(&format!("{prefix}.weight"))?;
    let b = if with_bias {
        l.get(&format!("{prefix}.bias"))
    } else {
        None
    };
    // A missing bias on a with_bias linear is recorded by `get` already;
    // only build the layer when the weight exists. If bias was required
    // but missing, fall back to a zero bias so the error still reports it.
    let bias = b.or_else(|| {
        if with_bias {
            Some(Tensor::zeros(vec![w.shape[0]]))
        } else {
            None
        }
    });
    Linear::new(w, bias).ok()
}

/// Load a LayerNorm (gamma, beta) pair; returns (gamma, beta).
fn load_ln(l: &mut Loader, prefix: &str, dim: usize) -> (Tensor, Tensor) {
    let gamma = l
        .get(&format!("{prefix}.weight"))
        .unwrap_or_else(|| Tensor::ones(vec![dim]));
    let beta = l
        .get(&format!("{prefix}.bias"))
        .unwrap_or_else(|| Tensor::zeros(vec![dim]));
    (gamma, beta)
}

// ---------------------------------------------------------------------------
// ESPnet relative-position multi-head self-attention
// (`transformer/attention.py:RelPositionMultiHeadedAttention`)
// ---------------------------------------------------------------------------

/// Rel-pos self-attention: `linear_q/k/v/out` [512, 512] (+bias, incl. k),
/// `linear_pos` [512, 512] no bias, `pos_bias_u/v` [heads, d_k].
/// Forward: q/k/v [B, T, 512] + pos_emb [1, 2T-1, 512] → [B, T, 512].
/// Scores = (mat_ac + rel_shift(mat_bd)) / sqrt(d_k), full (non-causal)
/// attention — upstream applies only the pad mask, all-ones at B=1.
#[derive(Debug, Clone)]
pub struct RelPositionMultiHeadedAttention {
    pub num_heads: usize,
    pub d_k: usize,
    pub linear_q: Linear,
    pub linear_k: Linear,
    pub linear_v: Linear,
    pub linear_out: Linear,
    pub linear_pos: Linear,
    pub pos_bias_u: Tensor, // [heads, d_k]
    pub pos_bias_v: Tensor, // [heads, d_k]
}

impl RelPositionMultiHeadedAttention {
    pub fn zeros(num_heads: usize, d_model: usize) -> Self {
        let d_k = d_model / num_heads;
        Self {
            num_heads,
            d_k,
            linear_q: Linear::zeros(d_model, d_model, true),
            linear_k: Linear::zeros(d_model, d_model, true),
            linear_v: Linear::zeros(d_model, d_model, true),
            linear_out: Linear::zeros(d_model, d_model, true),
            linear_pos: Linear::zeros(d_model, d_model, false),
            pos_bias_u: Tensor::zeros(vec![num_heads, d_k]),
            pos_bias_v: Tensor::zeros(vec![num_heads, d_k]),
        }
    }

    pub fn random(num_heads: usize, d_model: usize, seed: u64) -> Self {
        let mut m = Self::zeros(num_heads, d_model);
        let s = 0.05;
        m.linear_q.weight = Tensor::rand(vec![d_model, d_model], seed, -s, s);
        m.linear_k.weight = Tensor::rand(vec![d_model, d_model], seed + 1, -s, s);
        m.linear_v.weight = Tensor::rand(vec![d_model, d_model], seed + 2, -s, s);
        m.linear_out.weight = Tensor::rand(vec![d_model, d_model], seed + 3, -s, s);
        m.linear_pos.weight = Tensor::rand(vec![d_model, d_model], seed + 4, -s, s);
        m.pos_bias_u = Tensor::rand(vec![num_heads, m.d_k], seed + 5, -s, s);
        m.pos_bias_v = Tensor::rand(vec![num_heads, m.d_k], seed + 6, -s, s);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        if let Some(v) = load_linear(l, &format!("{prefix}.linear_q"), true) {
            self.linear_q = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.linear_k"), true) {
            self.linear_k = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.linear_v"), true) {
            self.linear_v = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.linear_out"), true) {
            self.linear_out = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.linear_pos"), false) {
            self.linear_pos = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.pos_bias_u")) {
            self.pos_bias_u = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.pos_bias_v")) {
            self.pos_bias_v = v;
        }
    }

    /// Split [B, T, D] into [B, H, T, d_k] (per-head view).
    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
        let h = self.num_heads;
        let dk = self.d_k;
        let mut out = vec![0.0f32; b * h * t * dk];
        for bi in 0..b {
            for ti in 0..t {
                for hi in 0..h {
                    for di in 0..dk {
                        out[((bi * h + hi) * t + ti) * dk + di] =
                            x.data[(bi * t + ti) * d + hi * dk + di];
                    }
                }
            }
        }
        Tensor::new(vec![b, h, t, dk], out)
    }

    /// Merge [B, H, T, d_k] back to [B, T, D].
    fn merge_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, t, dk) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let d = h * dk;
        let mut out = vec![0.0f32; b * t * d];
        for bi in 0..b {
            for ti in 0..t {
                for hi in 0..h {
                    for di in 0..dk {
                        out[(bi * t + ti) * d + hi * dk + di] =
                            x.data[((bi * h + hi) * t + ti) * dk + di];
                    }
                }
            }
        }
        Tensor::new(vec![b, t, d], out)
    }

    pub fn forward(&self, x: &Tensor, pos_emb: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 {
            return Err(ChatterboxError::Shape(format!(
                "rel-pos attn needs [B,T,D], got {:?}",
                x.shape
            )));
        }
        let (b, t, _d) = (x.shape[0], x.shape[1], x.shape[2]);
        let h = self.num_heads;
        let dk = self.d_k;
        // q/k/v: [B, T, D] → [B, H, T, d_k].
        let q = self.split_heads(&linear_last(
            x,
            &self.linear_q.weight,
            self.linear_q.bias.as_ref(),
        )?)?;
        let k = self.split_heads(&linear_last(
            x,
            &self.linear_k.weight,
            self.linear_k.bias.as_ref(),
        )?)?;
        let v = self.split_heads(&linear_last(
            x,
            &self.linear_v.weight,
            self.linear_v.bias.as_ref(),
        )?)?;
        // p = linear_pos(pos_emb): [1, 2T-1, D] → [1, H, 2T-1, d_k].
        let p = self.split_heads(&linear_last(
            pos_emb,
            &self.linear_pos.weight,
            self.linear_pos.bias.as_ref(),
        )?)?;
        // q with u/v biases: [B, T, H, d_k] + [H, d_k] → [B, H, T, d_k].
        let q_t = transpose_4d_12(&q)?;
        let add_bias = |q_t: &Tensor, bias: &Tensor| -> Result<Tensor> {
            let mut data = q_t.data.clone();
            for bi in 0..b {
                for ti in 0..t {
                    for hi in 0..h {
                        for di in 0..dk {
                            data[((bi * t + ti) * h + hi) * dk + di] += bias.data[hi * dk + di];
                        }
                    }
                }
            }
            Tensor::new(q_t.shape.clone(), data)
        };
        let q_u = transpose_4d_12(&add_bias(&q_t, &self.pos_bias_u)?)?;
        let q_v = transpose_4d_12(&add_bias(&q_t, &self.pos_bias_v)?)?;
        // matrix_ac [B,H,T,T], matrix_bd [B,H,T,2T-1] → rel_shift → [B,H,T,T].
        let mat_ac = bmm4(&q_u, &transpose_4d_last2(&k)?)?;
        let mat_bd = bmm4(&q_v, &transpose_4d_last2(&p)?)?;
        let mat_bd = rel_shift(&mat_bd)?;
        let scale = 1.0 / (dk as f32).sqrt();
        let mut scores = vec![0.0f32; b * h * t * t];
        for (s, (a, b)) in scores
            .iter_mut()
            .zip(mat_ac.data.iter().zip(mat_bd.data.iter()))
        {
            *s = (a + b) * scale;
        }
        let scores = Tensor::new(vec![b, h, t, t], scores)?;
        // Softmax over keys, then context = attn @ v.
        let attn = scores.softmax_last();
        let ctx = bmm4(&attn, &v)?;
        let merged = self.merge_heads(&ctx)?;
        linear_last(
            &merged,
            &self.linear_out.weight,
            self.linear_out.bias.as_ref(),
        )
    }
}

// ---------------------------------------------------------------------------
// Conformer pieces (`transformer/{positionwise_feed_forward,encoder_layer}.py`)
// ---------------------------------------------------------------------------

/// PositionwiseFeedForward: Linear(D→2048) → Swish (SiLU) → Linear(2048→D).
/// (`positionwise_feed_forward.py`, activation `swish` = `torch.nn.SiLU`.)
#[derive(Debug, Clone)]
pub struct PositionwiseFeedForward {
    pub w_1: Linear,
    pub w_2: Linear,
}

impl PositionwiseFeedForward {
    pub fn zeros(d_model: usize, hidden: usize) -> Self {
        Self {
            w_1: Linear::zeros(d_model, hidden, true),
            w_2: Linear::zeros(hidden, d_model, true),
        }
    }

    pub fn random(d_model: usize, hidden: usize, seed: u64) -> Self {
        let mut m = Self::zeros(d_model, hidden);
        m.w_1.weight = Tensor::rand(vec![hidden, d_model], seed, -0.05, 0.05);
        m.w_2.weight = Tensor::rand(vec![d_model, hidden], seed + 1, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        if let Some(v) = load_linear(l, &format!("{prefix}.w_1"), true) {
            self.w_1 = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.w_2"), true) {
            self.w_2 = v;
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = linear_last(x, &self.w_1.weight, self.w_1.bias.as_ref())?.silu();
        linear_last(&h, &self.w_2.weight, self.w_2.bias.as_ref())
    }
}

/// One Conformer encoder layer, S3Gen instantiation:
/// `use_cnn_module=False`, `macaron_style=False` → no conv module, no
/// macaron FFN, no `norm_final`. `normalize_before=True`, LayerNorm eps 1e-12.
/// Forward: x + attn(norm_mha(x)) then x + ff(norm_ff(x)) (ff_scale 1.0).
#[derive(Debug, Clone)]
pub struct ConformerEncoderLayer {
    pub self_attn: RelPositionMultiHeadedAttention,
    pub feed_forward: PositionwiseFeedForward,
    pub norm_ff_gamma: Tensor,
    pub norm_ff_beta: Tensor,
    pub norm_mha_gamma: Tensor,
    pub norm_mha_beta: Tensor,
}

impl ConformerEncoderLayer {
    pub fn zeros(d_model: usize, num_heads: usize, hidden: usize) -> Self {
        Self {
            self_attn: RelPositionMultiHeadedAttention::zeros(num_heads, d_model),
            feed_forward: PositionwiseFeedForward::zeros(d_model, hidden),
            norm_ff_gamma: Tensor::ones(vec![d_model]),
            norm_ff_beta: Tensor::zeros(vec![d_model]),
            norm_mha_gamma: Tensor::ones(vec![d_model]),
            norm_mha_beta: Tensor::zeros(vec![d_model]),
        }
    }

    pub fn random(d_model: usize, num_heads: usize, hidden: usize, seed: u64) -> Self {
        Self {
            self_attn: RelPositionMultiHeadedAttention::random(num_heads, d_model, seed),
            feed_forward: PositionwiseFeedForward::random(d_model, hidden, seed + 10),
            norm_ff_gamma: Tensor::ones(vec![d_model]),
            norm_ff_beta: Tensor::zeros(vec![d_model]),
            norm_mha_gamma: Tensor::ones(vec![d_model]),
            norm_mha_beta: Tensor::zeros(vec![d_model]),
        }
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        self.self_attn.load(l, &format!("{prefix}.self_attn"));
        self.feed_forward.load(l, &format!("{prefix}.feed_forward"));
        let (g, b) = load_ln(l, &format!("{prefix}.norm_ff"), self.norm_ff_gamma.shape[0]);
        self.norm_ff_gamma = g;
        self.norm_ff_beta = b;
        let (g, b) = load_ln(
            l,
            &format!("{prefix}.norm_mha"),
            self.norm_mha_gamma.shape[0],
        );
        self.norm_mha_gamma = g;
        self.norm_mha_beta = b;
    }

    pub fn forward(&self, x: &Tensor, pos_emb: &Tensor) -> Result<Tensor> {
        // Multi-headed self-attention module (pre-norm).
        let residual = x.clone();
        let xn = layer_norm(x, &self.norm_mha_gamma, &self.norm_mha_beta, 1e-12)?;
        let x_att = self.self_attn.forward(&xn, pos_emb)?;
        let x = residual.add(&x_att)?;
        // Feed-forward module (pre-norm, ff_scale 1.0: no macaron).
        let residual = x.clone();
        let xn = layer_norm(&x, &self.norm_ff_gamma, &self.norm_ff_beta, 1e-12)?;
        let x_ff = self.feed_forward.forward(&xn)?;
        residual.add(&x_ff)
    }
}

/// `LinearNoSubsampling` (`transformer/subsampling.py`):
/// Linear(idim→odim) → LayerNorm(eps 1e-5), then ESPnet rel-pos encoding
/// (x scaled by sqrt(d), pos_emb table returned separately).
/// Forward: [B, T, D] → ([B, T, D] scaled, pos_emb [1, 2T-1, D]).
#[derive(Debug, Clone)]
pub struct LinearNoSubsampling {
    pub linear: Linear,
    pub ln_gamma: Tensor,
    pub ln_beta: Tensor,
}

impl LinearNoSubsampling {
    pub fn zeros(d_model: usize) -> Self {
        Self {
            linear: Linear::zeros(d_model, d_model, true),
            ln_gamma: Tensor::ones(vec![d_model]),
            ln_beta: Tensor::zeros(vec![d_model]),
        }
    }

    pub fn random(d_model: usize, seed: u64) -> Self {
        let mut m = Self::zeros(d_model);
        m.linear.weight = Tensor::rand(vec![d_model, d_model], seed, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        // Upstream Sequential: out.0 = Linear, out.1 = LayerNorm.
        if let Some(v) = load_linear(l, &format!("{prefix}.out.0"), true) {
            self.linear = v;
        }
        let (g, b) = load_ln(l, &format!("{prefix}.out.1"), self.ln_gamma.shape[0]);
        self.ln_gamma = g;
        self.ln_beta = b;
    }

    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = linear_last(x, &self.linear.weight, self.linear.bias.as_ref())?;
        let h = layer_norm(&h, &self.ln_gamma, &self.ln_beta, 1e-5)?;
        let t = h.shape[1];
        let d = h.shape[2];
        let scaled = h.mul_scalar((d as f32).sqrt());
        let pos_emb = espnet_rel_pos_emb(t, d);
        Ok((scaled, pos_emb))
    }
}

/// PreLookaheadLayer (`transformer/upsample_encoder.py`):
/// Conv1d(512→512, k4) → LeakyReLU(0.01) → Conv1d(512→512, k3), residual.
/// Input [B, T, 512]; conv1 looks 3 frames ahead (right-pad 3), conv2 is
/// left-padded by 2 so the length stays T.
#[derive(Debug, Clone)]
pub struct PreLookaheadLayer {
    pub conv1_weight: Tensor, // [512, 512, 4]
    pub conv1_bias: Tensor,
    pub conv2_weight: Tensor, // [512, 512, 3]
    pub conv2_bias: Tensor,
}

impl PreLookaheadLayer {
    pub fn zeros(d_model: usize) -> Self {
        Self {
            conv1_weight: Tensor::zeros(vec![d_model, d_model, 4]),
            conv1_bias: Tensor::zeros(vec![d_model]),
            conv2_weight: Tensor::zeros(vec![d_model, d_model, 3]),
            conv2_bias: Tensor::zeros(vec![d_model]),
        }
    }

    pub fn random(d_model: usize, seed: u64) -> Self {
        let mut m = Self::zeros(d_model);
        m.conv1_weight = Tensor::rand(vec![d_model, d_model, 4], seed, -0.02, 0.02);
        m.conv2_weight = Tensor::rand(vec![d_model, d_model, 3], seed + 1, -0.02, 0.02);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        if let Some(v) = l.get(&format!("{prefix}.conv1.weight")) {
            self.conv1_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.conv1.bias")) {
            self.conv1_bias = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.conv2.weight")) {
            self.conv2_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.conv2.bias")) {
            self.conv2_bias = v;
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let bct = transpose_bct(x)?;
        let h = conv1d_bct(&bct, &self.conv1_weight, Some(&self.conv1_bias), 1, 0, 3, 1)?;
        let h = leaky_relu(&h, 0.01);
        let h = conv1d_bct(&h, &self.conv2_weight, Some(&self.conv2_bias), 1, 2, 0, 1)?;
        let h = transpose_bct(&h)?;
        x.add(&h)
    }
}

/// Upsample1D (`transformer/upsample_encoder.py`): nearest ×2, left-pad 4,
/// Conv1d(512→512, k5, s1). [B, 512, T] → [B, 512, 2T]; lengths ×2.
#[derive(Debug, Clone)]
pub struct Upsample1DLayer {
    pub conv_weight: Tensor, // [512, 512, 5]
    pub conv_bias: Tensor,
}

impl Upsample1DLayer {
    pub fn zeros(d_model: usize) -> Self {
        Self {
            conv_weight: Tensor::zeros(vec![d_model, d_model, 5]),
            conv_bias: Tensor::zeros(vec![d_model]),
        }
    }

    pub fn random(d_model: usize, seed: u64) -> Self {
        let mut m = Self::zeros(d_model);
        m.conv_weight = Tensor::rand(vec![d_model, d_model, 5], seed, -0.02, 0.02);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        if let Some(v) = l.get(&format!("{prefix}.conv.weight")) {
            self.conv_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.conv.bias")) {
            self.conv_bias = v;
        }
    }

    /// x: [B, C, T] → [B, C, 2T].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 {
            return Err(ChatterboxError::Shape(format!(
                "Upsample1D needs [B,C,T], got {:?}",
                x.shape
            )));
        }
        let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
        let mut up = vec![0.0f32; b * c * 2 * t];
        for bi in 0..b {
            for ci in 0..c {
                for ti in 0..t {
                    let v = x.data[(bi * c + ci) * t + ti];
                    up[(bi * c + ci) * 2 * t + 2 * ti] = v;
                    up[(bi * c + ci) * 2 * t + 2 * ti + 1] = v;
                }
            }
        }
        let up = Tensor::new(vec![b, c, 2 * t], up)?;
        conv1d_bct(&up, &self.conv_weight, Some(&self.conv_bias), 1, 4, 0, 1)
    }
}

// ---------------------------------------------------------------------------
// UpsampleConformerEncoder (`transformer/upsample_encoder.py`)
// ---------------------------------------------------------------------------

/// Encoder: `embed` (Linear+LN+rel-pos) → PreLookahead → 6 Conformer
/// layers → ×2 upsample → `up_embed` → 4 Conformer layers → `after_norm`.
/// Input: token embeddings [B, T_tok, 512]. Output: [B, 2·T_tok, 512].
/// (s3gen.py instantiates output_size=512, 8 heads, linear_units=2048,
/// num_blocks=6, input_layer='linear', pos_enc='rel_pos_espnet',
/// selfattention='rel_selfattn', use_cnn_module=False, macaron=False.)
#[derive(Debug, Clone)]
pub struct UpsampleConformerEncoder {
    pub cfg: S3GenConfig,
    pub embed: LinearNoSubsampling,
    pub pre_lookahead: PreLookaheadLayer,
    pub encoders: Vec<ConformerEncoderLayer>,
    pub up_layer: Upsample1DLayer,
    pub up_embed: LinearNoSubsampling,
    pub up_encoders: Vec<ConformerEncoderLayer>,
    pub after_norm_gamma: Tensor,
    pub after_norm_beta: Tensor,
}

impl UpsampleConformerEncoder {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self::zeros(cfg)
    }

    pub fn zeros(cfg: S3GenConfig) -> Self {
        let d = cfg.encoder_output_size;
        let h = cfg.encoder_num_heads;
        let ff = cfg.encoder_linear_units;
        Self {
            embed: LinearNoSubsampling::zeros(d),
            pre_lookahead: PreLookaheadLayer::zeros(d),
            encoders: (0..cfg.encoder_num_blocks)
                .map(|_| ConformerEncoderLayer::zeros(d, h, ff))
                .collect(),
            up_layer: Upsample1DLayer::zeros(d),
            up_embed: LinearNoSubsampling::zeros(d),
            up_encoders: (0..4)
                .map(|_| ConformerEncoderLayer::zeros(d, h, ff))
                .collect(),
            after_norm_gamma: Tensor::ones(vec![d]),
            after_norm_beta: Tensor::zeros(vec![d]),
            cfg,
        }
    }

    pub fn random(cfg: S3GenConfig, seed: u64) -> Self {
        let d = cfg.encoder_output_size;
        let h = cfg.encoder_num_heads;
        let ff = cfg.encoder_linear_units;
        Self {
            embed: LinearNoSubsampling::random(d, seed),
            pre_lookahead: PreLookaheadLayer::random(d, seed + 1),
            encoders: (0..cfg.encoder_num_blocks)
                .map(|i| ConformerEncoderLayer::random(d, h, ff, seed + 10 + i as u64 * 20))
                .collect(),
            up_layer: Upsample1DLayer::random(d, seed + 2),
            up_embed: LinearNoSubsampling::random(d, seed + 3),
            up_encoders: (0..4)
                .map(|i| ConformerEncoderLayer::random(d, h, ff, seed + 200 + i as u64 * 20))
                .collect(),
            after_norm_gamma: Tensor::ones(vec![d]),
            after_norm_beta: Tensor::zeros(vec![d]),
            cfg,
        }
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        self.embed.load(l, &format!("{prefix}.embed"));
        self.pre_lookahead
            .load(l, &format!("{prefix}.pre_lookahead_layer"));
        for (i, layer) in self.encoders.iter_mut().enumerate() {
            layer.load(l, &format!("{prefix}.encoders.{i}"));
        }
        self.up_layer.load(l, &format!("{prefix}.up_layer"));
        self.up_embed.load(l, &format!("{prefix}.up_embed"));
        for (i, layer) in self.up_encoders.iter_mut().enumerate() {
            layer.load(l, &format!("{prefix}.up_encoders.{i}"));
        }
        let (g, b) = load_ln(
            l,
            &format!("{prefix}.after_norm"),
            self.after_norm_gamma.shape[0],
        );
        self.after_norm_gamma = g;
        self.after_norm_beta = b;
    }

    /// Token embeddings [B, T, 512] → upsampled encoder output [B, 2T, 512].
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if xs.ndim() != 3 || xs.shape[2] != self.cfg.encoder_output_size {
            return Err(ChatterboxError::Shape(format!(
                "UpsampleConformerEncoder needs [B,T,{}], got {:?}",
                self.cfg.encoder_output_size, xs.shape
            )));
        }
        // Embed + lookahead + 6 Conformer layers.
        let (mut x, pos_emb) = self.embed.forward(xs)?;
        x = self.pre_lookahead.forward(&x)?;
        for layer in &self.encoders {
            x = layer.forward(&x, &pos_emb)?;
        }
        // ×2 upsample + re-embed + 4 Conformer layers.
        let x_bct = transpose_bct(&x)?;
        let x_up = self.up_layer.forward(&x_bct)?;
        let x_up = transpose_bct(&x_up)?;
        let (mut x, pos_emb_up) = self.up_embed.forward(&x_up)?;
        for layer in &self.up_encoders {
            x = layer.forward(&x, &pos_emb_up)?;
        }
        // normalize_before → after_norm.
        layer_norm(&x, &self.after_norm_gamma, &self.after_norm_beta, 1e-5)
    }
}

// ---------------------------------------------------------------------------
// ConditionalDecoder — causal 1-D U-Net (`decoder.py`, `matcha/decoder.py`,
// `matcha/transformer.py`)
// ---------------------------------------------------------------------------

/// Causal Conv1d k3 (left-pad k-1, stride 1) — `decoder.py:CausalConv1d`.
fn causal_conv1d(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let k = weight.shape[2];
    conv1d_bct(x, weight, Some(bias), 1, k - 1, 0, 1)
}

/// `CausalBlock1D` (`decoder.py`): CausalConv1d(dim→dim_out, k3) →
/// LayerNorm(dim_out, eps 1e-5, over [B, T, C]) → Mish, with mask
/// multiply (all-ones at B=1, so the mask is a no-op here).
/// Key layout: `block.0` = conv, `block.2` = LayerNorm (indices 1, 3 are
/// the no-op transposes).
#[derive(Debug, Clone)]
pub struct CausalBlock1D {
    pub conv_weight: Tensor, // [dim_out, dim, 3]
    pub conv_bias: Tensor,
    pub ln_gamma: Tensor, // [dim_out]
    pub ln_beta: Tensor,
}

impl CausalBlock1D {
    pub fn zeros(dim: usize, dim_out: usize) -> Self {
        Self {
            conv_weight: Tensor::zeros(vec![dim_out, dim, 3]),
            conv_bias: Tensor::zeros(vec![dim_out]),
            ln_gamma: Tensor::ones(vec![dim_out]),
            ln_beta: Tensor::zeros(vec![dim_out]),
        }
    }

    pub fn random(dim: usize, dim_out: usize, seed: u64) -> Self {
        let mut m = Self::zeros(dim, dim_out);
        m.conv_weight = Tensor::rand(vec![dim_out, dim, 3], seed, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        // `block` is the Sequential: 0=conv, 2=LayerNorm.
        if let Some(v) = l.get(&format!("{prefix}.block.0.weight")) {
            self.conv_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.block.0.bias")) {
            self.conv_bias = v;
        }
        let (g, b) = load_ln(l, &format!("{prefix}.block.2"), self.ln_gamma.shape[0]);
        self.ln_gamma = g;
        self.ln_beta = b;
    }

    /// [B, C, T] → [B, C_out, T].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = causal_conv1d(x, &self.conv_weight, &self.conv_bias)?;
        let h = transpose_bct(&h)?;
        let h = layer_norm(&h, &self.ln_gamma, &self.ln_beta, 1e-5)?;
        let h = transpose_bct(&h)?;
        Ok(mish(&h))
    }
}

/// `CausalResnetBlock1D` (`decoder.py`): block1 → + time-MLP →
/// block2 → + res_conv(x). `mlp` is Sequential(Mish, Linear(1024→dim_out))
/// so the only mlp key is `mlp.1`.
#[derive(Debug, Clone)]
pub struct CausalResnetBlock1D {
    pub block1: CausalBlock1D,
    pub block2: CausalBlock1D,
    pub mlp_weight: Tensor, // [dim_out, time_emb_dim]
    pub mlp_bias: Tensor,
    pub res_conv_weight: Tensor, // [dim_out, dim, 1]
    pub res_conv_bias: Tensor,
}

impl CausalResnetBlock1D {
    pub fn zeros(dim: usize, dim_out: usize, time_emb_dim: usize) -> Self {
        Self {
            block1: CausalBlock1D::zeros(dim, dim_out),
            block2: CausalBlock1D::zeros(dim_out, dim_out),
            mlp_weight: Tensor::zeros(vec![dim_out, time_emb_dim]),
            mlp_bias: Tensor::zeros(vec![dim_out]),
            res_conv_weight: Tensor::zeros(vec![dim_out, dim, 1]),
            res_conv_bias: Tensor::zeros(vec![dim_out]),
        }
    }

    pub fn random(dim: usize, dim_out: usize, time_emb_dim: usize, seed: u64) -> Self {
        let mut m = Self::zeros(dim, dim_out, time_emb_dim);
        m.block1 = CausalBlock1D::random(dim, dim_out, seed);
        m.block2 = CausalBlock1D::random(dim_out, dim_out, seed + 1);
        m.mlp_weight = Tensor::rand(vec![dim_out, time_emb_dim], seed + 2, -0.05, 0.05);
        m.res_conv_weight = Tensor::rand(vec![dim_out, dim, 1], seed + 3, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        self.block1.load(l, &format!("{prefix}.block1"));
        self.block2.load(l, &format!("{prefix}.block2"));
        if let Some(v) = l.get(&format!("{prefix}.mlp.1.weight")) {
            self.mlp_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.mlp.1.bias")) {
            self.mlp_bias = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.res_conv.weight")) {
            self.res_conv_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.res_conv.bias")) {
            self.res_conv_bias = v;
        }
    }

    /// x [B, dim, T], time_emb [B, time_emb_dim] → [B, dim_out, T].
    pub fn forward(&self, x: &Tensor, time_emb: &Tensor) -> Result<Tensor> {
        let mut h = self.block1.forward(x)?;
        // h += mlp(time_emb): Mish then Linear, broadcast over T.
        let t = mish(time_emb);
        let t = linear_last(&t, &self.mlp_weight, Some(&self.mlp_bias))?; // [B, dim_out]
        let (b, c, tt) = (h.shape[0], h.shape[1], h.shape[2]);
        for bi in 0..b {
            for ci in 0..c {
                let add = t.data[bi * c + ci];
                for ti in 0..tt {
                    h.data[(bi * c + ci) * tt + ti] += add;
                }
            }
        }
        let h = self.block2.forward(&h)?;
        let res = conv1d_bct(
            x,
            &self.res_conv_weight,
            Some(&self.res_conv_bias),
            1,
            0,
            0,
            1,
        )?;
        h.add(&res)
    }
}

/// Diffusers `BasicTransformerBlock` (`matcha/transformer.py`) as
/// instantiated by the decoder: self-attention only (no cross-attention),
/// LayerNorms, FFN = GELU(Linear 256→1024) → Linear(1024→256).
/// Attention: `to_q/k/v` [512, 256] no bias, `to_out.0` [256, 512] + bias,
/// 8 heads × 64, scale 1/sqrt(64), full (non-causal) attention.
#[derive(Debug, Clone)]
pub struct BasicTransformerBlock {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm1_gamma: Tensor,
    pub norm1_beta: Tensor,
    pub to_q: Tensor, // [512, 256]
    pub to_k: Tensor,
    pub to_v: Tensor,
    pub to_out_weight: Tensor, // [256, 512]
    pub to_out_bias: Tensor,
    pub norm3_gamma: Tensor,
    pub norm3_beta: Tensor,
    pub ff_proj_weight: Tensor, // [1024, 256] (GELU's Linear)
    pub ff_proj_bias: Tensor,
    pub ff_out_weight: Tensor, // [256, 1024]
    pub ff_out_bias: Tensor,
}

impl BasicTransformerBlock {
    pub fn zeros(dim: usize, num_heads: usize, head_dim: usize) -> Self {
        let inner = num_heads * head_dim;
        let ff_inner = dim * 4;
        Self {
            dim,
            num_heads,
            head_dim,
            norm1_gamma: Tensor::ones(vec![dim]),
            norm1_beta: Tensor::zeros(vec![dim]),
            to_q: Tensor::zeros(vec![inner, dim]),
            to_k: Tensor::zeros(vec![inner, dim]),
            to_v: Tensor::zeros(vec![inner, dim]),
            to_out_weight: Tensor::zeros(vec![dim, inner]),
            to_out_bias: Tensor::zeros(vec![dim]),
            norm3_gamma: Tensor::ones(vec![dim]),
            norm3_beta: Tensor::zeros(vec![dim]),
            ff_proj_weight: Tensor::zeros(vec![ff_inner, dim]),
            ff_proj_bias: Tensor::zeros(vec![ff_inner]),
            ff_out_weight: Tensor::zeros(vec![dim, ff_inner]),
            ff_out_bias: Tensor::zeros(vec![dim]),
        }
    }

    pub fn random(dim: usize, num_heads: usize, head_dim: usize, seed: u64) -> Self {
        let mut m = Self::zeros(dim, num_heads, head_dim);
        let inner = num_heads * head_dim;
        let ff_inner = dim * 4;
        m.to_q = Tensor::rand(vec![inner, dim], seed, -0.05, 0.05);
        m.to_k = Tensor::rand(vec![inner, dim], seed + 1, -0.05, 0.05);
        m.to_v = Tensor::rand(vec![inner, dim], seed + 2, -0.05, 0.05);
        m.to_out_weight = Tensor::rand(vec![dim, inner], seed + 3, -0.05, 0.05);
        m.ff_proj_weight = Tensor::rand(vec![ff_inner, dim], seed + 4, -0.05, 0.05);
        m.ff_out_weight = Tensor::rand(vec![dim, ff_inner], seed + 5, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        let (g, b) = load_ln(l, &format!("{prefix}.norm1"), self.dim);
        self.norm1_gamma = g;
        self.norm1_beta = b;
        if let Some(v) = l.get(&format!("{prefix}.attn1.to_q.weight")) {
            self.to_q = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.attn1.to_k.weight")) {
            self.to_k = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.attn1.to_v.weight")) {
            self.to_v = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.attn1.to_out.0.weight")) {
            self.to_out_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.attn1.to_out.0.bias")) {
            self.to_out_bias = v;
        }
        let (g, b) = load_ln(l, &format!("{prefix}.norm3"), self.dim);
        self.norm3_gamma = g;
        self.norm3_beta = b;
        if let Some(v) = l.get(&format!("{prefix}.ff.net.0.proj.weight")) {
            self.ff_proj_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.ff.net.0.proj.bias")) {
            self.ff_proj_bias = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.ff.net.2.weight")) {
            self.ff_out_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.ff.net.2.bias")) {
            self.ff_out_bias = v;
        }
    }

    /// [B, T, dim] → [B, T, dim]. Full self-attention (upstream chunk mask
    /// is all-ones at static_chunk_size=0, B=1).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _d) = (x.shape[0], x.shape[1], x.shape[2]);
        let h = self.num_heads;
        let hd = self.head_dim;
        // 1. Self-attention (pre-norm).
        let normed = layer_norm(x, &self.norm1_gamma, &self.norm1_beta, 1e-5)?;
        let q = linear_last(&normed, &self.to_q, None)?;
        let k = linear_last(&normed, &self.to_k, None)?;
        let v = linear_last(&normed, &self.to_v, None)?;
        let reshape = |z: &Tensor| -> Result<Tensor> {
            let mut out = vec![0.0f32; b * h * t * hd];
            for bi in 0..b {
                for ti in 0..t {
                    for hi in 0..h {
                        for di in 0..hd {
                            out[((bi * h + hi) * t + ti) * hd + di] =
                                z.data[(bi * t + ti) * (h * hd) + hi * hd + di];
                        }
                    }
                }
            }
            Tensor::new(vec![b, h, t, hd], out)
        };
        let q = reshape(&q)?;
        let k = reshape(&k)?;
        let v = reshape(&v)?;
        let ctx = sdpa(&q, &k, &v, false)?;
        // Merge heads back to [B, T, heads*head_dim] (the attention inner
        // dim, 512 — NOT the model dim 256; `to_out` projects it down).
        let inner = h * hd;
        let mut merged = vec![0.0f32; b * t * inner];
        for bi in 0..b {
            for ti in 0..t {
                for hi in 0..h {
                    for di in 0..hd {
                        merged[(bi * t + ti) * inner + hi * hd + di] =
                            ctx.data[((bi * h + hi) * t + ti) * hd + di];
                    }
                }
            }
        }
        let merged = Tensor::new(vec![b, t, inner], merged)?;
        let attn_out = linear_last(&merged, &self.to_out_weight, Some(&self.to_out_bias))?;
        let x = x.add(&attn_out)?;
        // 2. Feed-forward (pre-norm): GELU(Linear) → Linear.
        let normed = layer_norm(&x, &self.norm3_gamma, &self.norm3_beta, 1e-5)?;
        let ff = linear_last(&normed, &self.ff_proj_weight, Some(&self.ff_proj_bias))?;
        let ff = gelu_erf(&ff);
        let ff = linear_last(&ff, &self.ff_out_weight, Some(&self.ff_out_bias))?;
        x.add(&ff)
    }
}

/// One U-Net stage: Resnet + N transformer blocks + a down/upsample op.
#[derive(Debug, Clone)]
pub struct UnetStage {
    pub resnet: CausalResnetBlock1D,
    pub transformers: Vec<BasicTransformerBlock>,
    /// Down/upsample conv weight [C, C, 3] (+bias): causal conv when the
    /// stage is last, else stride-2 conv (down) / transpose conv (up).
    pub sample_weight: Tensor,
    pub sample_bias: Tensor,
    pub sample_is_last: bool,
    pub is_up: bool,
}

impl UnetStage {
    #[allow(clippy::too_many_arguments)]
    fn zeros(
        dim_in: usize,
        dim_out: usize,
        time_emb_dim: usize,
        n_blocks: usize,
        num_heads: usize,
        head_dim: usize,
        sample_is_last: bool,
        is_up: bool,
    ) -> Self {
        Self {
            resnet: CausalResnetBlock1D::zeros(dim_in, dim_out, time_emb_dim),
            transformers: (0..n_blocks)
                .map(|_| BasicTransformerBlock::zeros(dim_out, num_heads, head_dim))
                .collect(),
            sample_weight: Tensor::zeros(vec![dim_out, dim_out, 3]),
            sample_bias: Tensor::zeros(vec![dim_out]),
            sample_is_last,
            is_up,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn random(
        dim_in: usize,
        dim_out: usize,
        time_emb_dim: usize,
        n_blocks: usize,
        num_heads: usize,
        head_dim: usize,
        sample_is_last: bool,
        is_up: bool,
        seed: u64,
    ) -> Self {
        Self {
            resnet: CausalResnetBlock1D::random(dim_in, dim_out, time_emb_dim, seed),
            transformers: (0..n_blocks)
                .map(|i| {
                    BasicTransformerBlock::random(
                        dim_out,
                        num_heads,
                        head_dim,
                        seed + 10 + i as u64,
                    )
                })
                .collect(),
            sample_weight: Tensor::rand(vec![dim_out, dim_out, 3], seed + 50, -0.05, 0.05),
            sample_bias: Tensor::zeros(vec![dim_out]),
            sample_is_last,
            is_up,
        }
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        self.resnet.load(l, &format!("{prefix}.0"));
        for (i, blk) in self.transformers.iter_mut().enumerate() {
            blk.load(l, &format!("{prefix}.1.{i}"));
        }
        if let Some(v) = l.get(&format!("{prefix}.2.weight")) {
            self.sample_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.2.bias")) {
            self.sample_bias = v;
        }
    }

    /// Apply the stage's sampling op: causal k3 conv (last stage) or
    /// stride-2 conv (down) / k4-s2 transpose conv (up).
    fn sample(&self, x: &Tensor) -> Result<Tensor> {
        if self.sample_is_last {
            causal_conv1d(x, &self.sample_weight, &self.sample_bias)
        } else if self.is_up {
            // Upsample1D: ConvTranspose1d(ch, ch, 4, stride 2, pad 1).
            // Stored weight layout here is [C, C, 3] for the causal case;
            // a real transpose weight would be [C, C, 4] — see
            // `ConditionalDecoder::load` note. This branch is unreachable
            // for the shipped channels=[256] config.
            conv_transpose1d_bct(x, &self.sample_weight, Some(&self.sample_bias), 2, 1, 0)
        } else {
            // Downsample1D: Conv1d(ch, ch, 3, stride 2, pad 1).
            conv1d_bct(x, &self.sample_weight, Some(&self.sample_bias), 2, 1, 1, 1)
        }
    }
}

/// ConditionalDecoder (`decoder.py`): causal 1-D U-Net over mel.
/// Instantiated (s3gen.py) with in_channels=320, out_channels=80,
/// causal=True, channels=[256], n_blocks=4, num_mid_blocks=12,
/// num_heads=8, attention_head_dim=64, act_fn='gelu', dropout=0.
/// Input packing (forward): cat([x, mu]) + repeat(spks) + cond → 320 ch.
/// Time: SinusoidalPosEmb(320) → TimestepEmbedding Linear(320→1024) →
/// SiLU → Linear(1024→1024).
#[derive(Debug, Clone)]
pub struct ConditionalDecoder {
    pub cfg: S3GenConfig,
    pub in_channels: usize,
    pub out_channels: usize,
    pub channels: Vec<usize>,
    pub n_blocks: usize,
    pub num_mid_blocks: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub time_mlp_1: Linear, // [1024, 320]
    pub time_mlp_2: Linear, // [1024, 1024]
    /// Meanflow time-embed mixer (`decoder.py`: `time_embed_mixer`,
    /// `utils/intmeanflow.py:get_intmeanflow_time_mixer`):
    /// `Linear(2048 → 1024, bias=False)` over `cat([t_emb, r_emb])`,
    /// `[I | 0]` init. `None` in the standard (non-meanflow) decoder;
    /// present in `s3gen_meanflow.safetensors` as
    /// `flow.decoder.estimator.time_embed_mixer.weight`.
    pub time_embed_mixer: Option<Linear>,
    pub down_blocks: Vec<UnetStage>,
    pub mid_blocks: Vec<(CausalResnetBlock1D, Vec<BasicTransformerBlock>)>,
    pub up_blocks: Vec<UnetStage>,
    pub final_block: CausalBlock1D,
    pub final_proj_weight: Tensor, // [80, 256, 1]
    pub final_proj_bias: Tensor,
}

impl ConditionalDecoder {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self::zeros(cfg)
    }

    fn time_embed_dim(&self) -> usize {
        self.channels[0] * 4
    }

    pub fn zeros(cfg: S3GenConfig) -> Self {
        let channels = vec![256usize];
        let n_blocks = 4;
        let num_mid_blocks = 12;
        let num_heads = 8;
        let head_dim = 64;
        let time_emb_dim = channels[0] * 4;
        let in_channels = 320;
        let mut down_blocks = Vec::new();
        let mut output_channel = in_channels;
        for (i, &ch) in channels.iter().enumerate() {
            let is_last = i == channels.len() - 1;
            down_blocks.push(UnetStage::zeros(
                output_channel,
                ch,
                time_emb_dim,
                n_blocks,
                num_heads,
                head_dim,
                is_last,
                false,
            ));
            output_channel = ch;
        }
        let mid_blocks: Vec<(CausalResnetBlock1D, Vec<BasicTransformerBlock>)> = (0
            ..num_mid_blocks)
            .map(|_| {
                (
                    CausalResnetBlock1D::zeros(
                        channels[channels.len() - 1],
                        channels[channels.len() - 1],
                        time_emb_dim,
                    ),
                    (0..n_blocks)
                        .map(|_| {
                            BasicTransformerBlock::zeros(
                                channels[channels.len() - 1],
                                num_heads,
                                head_dim,
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        let rev: Vec<usize> = channels
            .iter()
            .rev()
            .cloned()
            .chain(std::iter::once(channels[0]))
            .collect();
        let mut up_blocks = Vec::new();
        for i in 0..rev.len() - 1 {
            let is_last = i == rev.len() - 2;
            up_blocks.push(UnetStage::zeros(
                rev[i] * 2,
                rev[i + 1],
                time_emb_dim,
                n_blocks,
                num_heads,
                head_dim,
                is_last,
                true,
            ));
        }
        Self {
            time_mlp_1: Linear::zeros(in_channels, time_emb_dim, true),
            time_mlp_2: Linear::zeros(time_emb_dim, time_emb_dim, true),
            time_embed_mixer: None,
            down_blocks,
            mid_blocks,
            up_blocks,
            final_block: CausalBlock1D::zeros(
                channels[channels.len() - 1],
                channels[channels.len() - 1],
            ),
            final_proj_weight: Tensor::zeros(vec![80, channels[channels.len() - 1], 1]),
            final_proj_bias: Tensor::zeros(vec![80]),
            cfg,
            in_channels,
            out_channels: 80,
            channels,
            n_blocks,
            num_mid_blocks,
            num_heads,
            head_dim,
        }
    }

    pub fn random(cfg: S3GenConfig, seed: u64) -> Self {
        let mut m = Self::zeros(cfg);
        let time_emb_dim = m.time_embed_dim();
        m.time_mlp_1.weight = Tensor::rand(vec![time_emb_dim, 320], seed, -0.05, 0.05);
        m.time_mlp_2.weight = Tensor::rand(vec![time_emb_dim, time_emb_dim], seed + 1, -0.05, 0.05);
        // Random mixer with the upstream [I | 0] init shape (used by the
        // meanflow tests); real weights come from `load`.
        m.time_embed_mixer = Some(time_mixer_identity(time_emb_dim));
        for (i, stage) in m.down_blocks.iter_mut().enumerate() {
            *stage = UnetStage::random(
                320,
                256,
                time_emb_dim,
                4,
                8,
                64,
                true,
                false,
                seed + 10 + i as u64 * 100,
            );
        }
        for (i, (res, trs)) in m.mid_blocks.iter_mut().enumerate() {
            *res = CausalResnetBlock1D::random(256, 256, time_emb_dim, seed + 100 + i as u64 * 10);
            for (j, blk) in trs.iter_mut().enumerate() {
                *blk = BasicTransformerBlock::random(
                    256,
                    8,
                    64,
                    seed + 110 + i as u64 * 10 + j as u64,
                );
            }
        }
        for (i, stage) in m.up_blocks.iter_mut().enumerate() {
            *stage = UnetStage::random(
                512,
                256,
                time_emb_dim,
                4,
                8,
                64,
                true,
                true,
                seed + 500 + i as u64 * 100,
            );
        }
        m.final_block = CausalBlock1D::random(256, 256, seed + 900);
        m.final_proj_weight = Tensor::rand(vec![80, 256, 1], seed + 901, -0.05, 0.05);
        m
    }

    fn load(&mut self, l: &mut Loader, prefix: &str) {
        if let Some(v) = load_linear(l, &format!("{prefix}.time_mlp.linear_1"), true) {
            self.time_mlp_1 = v;
        }
        if let Some(v) = load_linear(l, &format!("{prefix}.time_mlp.linear_2"), true) {
            self.time_mlp_2 = v;
        }
        // Meanflow mixer: optional — the standard checkpoint has no such
        // key, so check directly instead of recording it as missing.
        if let Ok(t) = l.w.get_f32(&format!("{prefix}.time_embed_mixer.weight")) {
            if let Ok(lin) = Linear::new(t, None) {
                self.time_embed_mixer = Some(lin);
            }
        }
        for (i, stage) in self.down_blocks.iter_mut().enumerate() {
            stage.load(l, &format!("{prefix}.down_blocks.{i}"));
        }
        for (i, (res, trs)) in self.mid_blocks.iter_mut().enumerate() {
            res.load(l, &format!("{prefix}.mid_blocks.{i}.0"));
            for (j, blk) in trs.iter_mut().enumerate() {
                blk.load(l, &format!("{prefix}.mid_blocks.{i}.1.{j}"));
            }
        }
        for (i, stage) in self.up_blocks.iter_mut().enumerate() {
            stage.load(l, &format!("{prefix}.up_blocks.{i}"));
        }
        self.final_block.load(l, &format!("{prefix}.final_block"));
        if let Some(v) = l.get(&format!("{prefix}.final_proj.weight")) {
            self.final_proj_weight = v;
        }
        if let Some(v) = l.get(&format!("{prefix}.final_proj.bias")) {
            self.final_proj_bias = v;
        }
    }

    /// Time embedding for a batch of scalar times: [B] → [B, 1024].
    fn time_embed(&self, t: &[f32]) -> Result<Tensor> {
        let emb = sinusoidal_pos_emb(t, self.in_channels)?;
        let h = self
            .time_mlp_1
            .forward(&emb.reshape(vec![t.len(), self.in_channels])?)?;
        let h = h.silu();
        let h2 = h.reshape(vec![t.len(), self.time_embed_dim()])?;
        self.time_mlp_2.forward(&h2)
    }

    /// Meanflow mixed time embedding (`decoder.py:forward`, meanflow
    /// branch): `mixer(cat([time_mlp(sinusoidal(t)),
    /// time_mlp(sinusoidal(r))]))` → [B, 1024]. With the upstream
    /// `[I | 0]` init this returns the `t` embedding unchanged.
    pub fn time_embed_mixed(&self, t: &[f32], r: &[f32]) -> Result<Tensor> {
        let mixer = self.time_embed_mixer.as_ref().ok_or_else(|| {
            ChatterboxError::Other(
                "ConditionalDecoder has no time_embed_mixer (not a meanflow checkpoint)".into(),
            )
        })?;
        let te = self.time_embed(t)?;
        let re = self.time_embed(r)?;
        let d = te.shape[1];
        let mut data = Vec::with_capacity(te.data.len() * 2);
        for bi in 0..te.shape[0] {
            data.extend_from_slice(&te.data[bi * d..(bi + 1) * d]);
            data.extend_from_slice(&re.data[bi * d..(bi + 1) * d]);
        }
        let cat = Tensor::new(vec![te.shape[0], 2 * d], data)?;
        cat.matmul_last(&mixer.weight.transpose2d()?)
    }

    /// Full upstream forward: x [B, 80, T] (current mel), mu [B, 80, T]
    /// (encoder output), spks [B, 80] (optional, zeroed rows = uncond),
    /// cond [B, 80, T] (optional, prompt mel), t scalar → dx/dt [B, 80, T].
    pub fn forward(
        &self,
        x: &Tensor,
        mu: &Tensor,
        spks: Option<&Tensor>,
        cond: Option<&Tensor>,
        t: f32,
    ) -> Result<Tensor> {
        if x.ndim() != 3 || mu.ndim() != 3 || x.shape != mu.shape {
            return Err(ChatterboxError::Shape(format!(
                "ConditionalDecoder needs x == mu [B,80,T], got {:?} vs {:?}",
                x.shape, mu.shape
            )));
        }
        let b = x.shape[0];
        let t_emb = self.time_embed(&vec![t; b])?;
        self.forward_with_t_emb(x, mu, spks, cond, &t_emb)
    }

    /// Meanflow forward (`decoder.py:forward` with `r` given): same as
    /// `forward` but the time embedding is the mixed `(t, r)` embedding.
    /// `r` is the end time of the current Euler interval.
    pub fn forward_meanflow(
        &self,
        x: &Tensor,
        mu: &Tensor,
        spks: Option<&Tensor>,
        cond: Option<&Tensor>,
        t: f32,
        r: f32,
    ) -> Result<Tensor> {
        if x.ndim() != 3 || mu.ndim() != 3 || x.shape != mu.shape {
            return Err(ChatterboxError::Shape(format!(
                "ConditionalDecoder needs x == mu [B,80,T], got {:?} vs {:?}",
                x.shape, mu.shape
            )));
        }
        let b = x.shape[0];
        let t_emb = self.time_embed_mixed(&vec![t; b], &vec![r; b])?;
        self.forward_with_t_emb(x, mu, spks, cond, &t_emb)
    }

    /// Shared U-Net body given a precomputed [B, 1024] time embedding.
    fn forward_with_t_emb(
        &self,
        x: &Tensor,
        mu: &Tensor,
        spks: Option<&Tensor>,
        cond: Option<&Tensor>,
        t_emb: &Tensor,
    ) -> Result<Tensor> {
        let (b, _c, tt) = (x.shape[0], x.shape[1], x.shape[2]);
        // Pack: [x, mu] (+ spks repeated) (+ cond) → [B, 320, T].
        let mut packed = cat_channels(x, mu)?;
        if let Some(spks) = spks {
            if spks.ndim() != 2 || spks.shape[0] != b || spks.shape[1] != 80 {
                return Err(ChatterboxError::Shape(format!(
                    "ConditionalDecoder spks needs [B,80], got {:?}",
                    spks.shape
                )));
            }
            let mut data = Vec::with_capacity(b * 80 * tt);
            for bi in 0..b {
                for ci in 0..80 {
                    for _ in 0..tt {
                        data.push(spks.data[bi * 80 + ci]);
                    }
                }
            }
            let spks_t = Tensor::new(vec![b, 80, tt], data)?;
            packed = cat_channels(&packed, &spks_t)?;
        }
        if let Some(cond) = cond {
            if cond.shape != x.shape {
                return Err(ChatterboxError::Shape(format!(
                    "ConditionalDecoder cond {:?} != x {:?}",
                    cond.shape, x.shape
                )));
            }
            packed = cat_channels(&packed, cond)?;
        }
        if packed.shape[1] != self.in_channels {
            return Err(ChatterboxError::Shape(format!(
                "ConditionalDecoder packed channels {} != {} (spks/cond missing?)",
                packed.shape[1], self.in_channels
            )));
        }
        let mut x = packed;
        let mut hiddens: Vec<Tensor> = Vec::new();
        for stage in &self.down_blocks {
            x = stage.resnet.forward(&x, t_emb)?;
            let mut xt = transpose_bct(&x)?;
            for blk in &stage.transformers {
                xt = blk.forward(&xt)?;
            }
            x = transpose_bct(&xt)?;
            hiddens.push(x.clone());
            x = stage.sample(&x)?;
        }
        for (resnet, transformers) in &self.mid_blocks {
            x = resnet.forward(&x, t_emb)?;
            let mut xt = transpose_bct(&x)?;
            for blk in transformers {
                xt = blk.forward(&xt)?;
            }
            x = transpose_bct(&xt)?;
        }
        for stage in &self.up_blocks {
            let skip = hiddens.pop().ok_or_else(|| {
                ChatterboxError::Shape("ConditionalDecoder up_blocks: hidden stack empty".into())
            })?;
            let skip_t = skip.shape[2];
            let x_trim = if x.shape[2] > skip_t {
                // x[:, :, :skip_T]
                let (bb, cc, _) = (x.shape[0], x.shape[1], x.shape[2]);
                let mut data = Vec::with_capacity(bb * cc * skip_t);
                for bi in 0..bb {
                    for ci in 0..cc {
                        data.extend_from_slice(
                            &x.data
                                [(bi * cc + ci) * x.shape[2]..(bi * cc + ci) * x.shape[2] + skip_t],
                        );
                    }
                }
                Tensor::new(vec![bb, cc, skip_t], data)?
            } else {
                x.clone()
            };
            x = cat_channels(&x_trim, &skip)?;
            x = stage.resnet.forward(&x, t_emb)?;
            let mut xt = transpose_bct(&x)?;
            for blk in &stage.transformers {
                xt = blk.forward(&xt)?;
            }
            x = transpose_bct(&xt)?;
            x = stage.sample(&x)?;
        }
        let x = self.final_block.forward(&x)?;
        conv1d_bct(
            &x,
            &self.final_proj_weight,
            Some(&self.final_proj_bias),
            1,
            0,
            0,
            1,
        )
    }
}

// ---------------------------------------------------------------------------
// Reference conditioning + CFM loop + S3Gen top level
// ---------------------------------------------------------------------------

/// Reference conditioning for S3Gen (upstream `S3Token2Mel.embed_ref`).
#[derive(Debug, Clone)]
pub struct RefDict {
    /// Prompt speech tokens [1, T_tok].
    pub prompt_token: Vec<i64>,
    /// Prompt mel [1, T_mel, 80].
    pub prompt_feat: Tensor,
    /// CAMPPlus x-vector [1, 192].
    pub embedding: Tensor,
}

impl RefDict {
    /// Build from a 24 kHz reference wav (≤10 s), following upstream
    /// `S3Token2Mel.embed_ref` (`models/s3gen/s3gen.py`):
    /// - prompt mel: 80-bin log mel @24 kHz → `[1, T_mel, 80]`;
    /// - x-vector: resample to 16 kHz → CAMPPlus → `[1, 192]`;
    /// - prompt tokens: S3TokenizerV2 over the 16 kHz ref (≤250 tokens
    ///   for 10 s). When `T_mel != 2 * T_tok` (input not padded to a
    ///   40 ms multiple) the tokens are truncated to `T_mel // 2`,
    ///   exactly as upstream does.
    pub fn from_ref_wav(
        wav_24k: &[f32],
        _cfg: &S3GenConfig,
        tokenizer: &AudioEncoderV2,
        campplus: &CampPlus,
    ) -> Result<Self> {
        // Prompt mel [T_mel, 80] → [1, T_mel, 80].
        let mel = log_mel_80_s3gen(wav_24k);
        let t_mel = mel.shape[0];
        let prompt_feat = mel.reshape(vec![1, t_mel, 80])?;
        // 16 kHz ref for tokenizer + speaker encoder.
        let wav16 = resample_linear(wav_24k, 24_000, 16_000);
        let embedding = campplus.embed_wav_16k(&wav16)?;
        let embedding = embedding.reshape(vec![1, 192])?;
        // Prompt speech tokens (10 s → ≤250 tokens at 25 tok/s).
        let mut prompt_token = tokenize_wav(&wav16, 250, tokenizer)?;
        if prompt_token.len() * 2 != t_mel {
            let keep = t_mel / 2;
            prompt_token.truncate(keep);
        }
        Ok(Self {
            prompt_token,
            prompt_feat,
            embedding,
        })
    }
}

/// Cosine t-schedule remap (upstream `flow_matching.py`):
/// `t → 1 - cos(t·π/2)`.
pub fn cosine_t_remap(t: f32) -> f32 {
    1.0 - (t * std::f32::consts::PI / 2.0).cos()
}

/// One Euler step of conditional flow matching with CFG.
///
/// `x`: current mel [B, 80, T] (flattened row-major).
/// `decoder`: the ConditionalDecoder — given (x, t) returns
///   `(dxdt_cond, dxdt_uncond)` (the batch-doubled forward).
/// `cfg_rate`: 0.7 upstream (`dxdt = (1+0.7)·cond − 0.7·uncond`).
/// Returns the updated x.
pub fn cfm_step<F>(x: &Tensor, t: f32, r: f32, cfg_rate: f32, decoder: &F) -> Result<Tensor>
where
    F: Fn(&Tensor, f32) -> Result<(Tensor, Tensor)>,
{
    let (dxdt_cond, dxdt_uncond) = decoder(x, t)?;
    if dxdt_cond.shape != x.shape || dxdt_uncond.shape != x.shape {
        return Err(ChatterboxError::Shape(format!(
            "cfm decoder returned {:?} / {:?}, expected {:?}",
            dxdt_cond.shape, dxdt_uncond.shape, x.shape
        )));
    }
    let dxdt = dxdt_cond
        .mul_scalar(1.0 + cfg_rate)
        .sub(&dxdt_uncond.mul_scalar(cfg_rate))?;
    let dt = r - t;
    x.add(&dxdt.mul_scalar(dt))
}

/// Meanflow time-embed mixer with the upstream init
/// (`utils/intmeanflow.py:get_intmeanflow_time_mixer`): `Linear(2*dims →
/// dims, bias=False)` with weight `[I | 0]` — the `t` embedding passes
/// through unchanged and `r` contributes nothing at init; training
/// (and the shipped meanflow checkpoint) moves it off the diagonal.
pub fn time_mixer_identity(dims: usize) -> Linear {
    let mut data = vec![0.0f32; dims * 2 * dims];
    for i in 0..dims {
        data[i * 2 * dims + i] = 1.0;
    }
    Linear {
        weight: Tensor::new(vec![dims, 2 * dims], data).unwrap(),
        bias: None,
        in_features: 2 * dims,
        out_features: dims,
    }
}

/// Meanflow Euler loop (upstream `flow_matching.py`:
/// `CausalConditionalCFM.basic_euler`): `z ~ N(0, I)`,
/// `t_span = linspace(0, 1, steps+1)` with NO cosine remap (cosine is
/// only applied when `not meanflow`), `steps` Euler steps, NO CFG —
/// `decoder` is called once per step with `(x, t, r)` and returns a
/// single `dx/dt`. Turbo uses `steps = 2`.
pub fn basic_euler<F>(shape: Vec<usize>, steps: usize, rng: &mut Rng, decoder: F) -> Result<Tensor>
where
    F: Fn(&Tensor, f32, f32) -> Result<Tensor>,
{
    let n: usize = shape.iter().product();
    let z: Vec<f32> = (0..n).map(|_| rng.next_normal()).collect();
    let mut x = Tensor::new(shape, z)?;
    let t_span: Vec<f32> = (0..=steps).map(|i| i as f32 / steps as f32).collect();
    for i in 0..steps {
        let (t, r) = (t_span[i], t_span[i + 1]);
        let dxdt = decoder(&x, t, r)?;
        if dxdt.shape != x.shape {
            return Err(ChatterboxError::Shape(format!(
                "meanflow decoder returned {:?}, expected {:?}",
                dxdt.shape, x.shape
            )));
        }
        x = x.add(&dxdt.mul_scalar(r - t))?;
    }
    Ok(x)
}

/// Full CFM inference loop (upstream `CausalConditionalCFM.inference`):
/// `z ~ N(0, I)`, `t_span = linspace(0, 1, n+1)` remapped by cosine,
/// `n` Euler steps. Returns the generated mel [B, 80, T].
pub fn cfm_euler<F>(
    shape: Vec<usize>,
    steps: usize,
    cfg_rate: f32,
    rng: &mut Rng,
    decoder: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, f32) -> Result<(Tensor, Tensor)>,
{
    let n: usize = shape.iter().product();
    let z: Vec<f32> = (0..n).map(|_| rng.next_normal()).collect();
    let mut x = Tensor::new(shape, z)?;
    let t_span: Vec<f32> = (0..=steps)
        .map(|i| cosine_t_remap(i as f32 / steps as f32))
        .collect();
    for i in 0..steps {
        let (t, r) = (t_span[i], t_span[i + 1]);
        x = cfm_step(&x, t, r, cfg_rate, &decoder)?;
    }
    Ok(x)
}

/// S3Gen top level: tokens → mel → wav.
///
/// Holds the `flow.*` weights (`flow_matching.py` /
/// `flow.py:CausalMaskedDiffWithXvec`): token embedding, speaker-affine,
/// encoder, encoder projection, CFM decoder.
#[derive(Debug, Clone)]
pub struct S3Gen {
    pub cfg: S3GenConfig,
    pub input_embedding: Embedding, // flow.input_embedding [6561, 512]
    pub spk_affine: Linear,         // flow.spk_embed_affine_layer [80, 192]
    pub encoder: UpsampleConformerEncoder,
    pub encoder_proj: Linear, // flow.encoder_proj [80, 512]
    pub decoder: ConditionalDecoder,
}

impl S3Gen {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self::zeros(cfg)
    }

    /// Zero weights (LN gammas 1, biases 0): forwards run shape-correctly
    /// but carry no signal. Use `from_weights` for real synthesis.
    pub fn zeros(cfg: S3GenConfig) -> Self {
        Self {
            encoder: UpsampleConformerEncoder::zeros(cfg.clone()),
            decoder: ConditionalDecoder::zeros(cfg.clone()),
            input_embedding: Embedding {
                weight: Tensor::zeros(vec![SPEECH_VOCAB_SIZE, cfg.encoder_output_size]),
            },
            spk_affine: Linear::zeros(cfg.xvec_size, cfg.mel_bins, true),
            encoder_proj: Linear::zeros(cfg.encoder_output_size, cfg.mel_bins, true),
            cfg,
        }
    }

    pub fn random(cfg: S3GenConfig, seed: u64) -> Self {
        let mut m = Self::zeros(cfg.clone());
        m.input_embedding.weight = Tensor::rand(
            vec![SPEECH_VOCAB_SIZE, cfg.encoder_output_size],
            seed,
            -0.05,
            0.05,
        );
        m.spk_affine.weight =
            Tensor::rand(vec![cfg.mel_bins, cfg.xvec_size], seed + 1, -0.05, 0.05);
        m.encoder_proj.weight = Tensor::rand(
            vec![cfg.mel_bins, cfg.encoder_output_size],
            seed + 2,
            -0.05,
            0.05,
        );
        m.encoder = UpsampleConformerEncoder::random(cfg.clone(), seed + 10);
        m.decoder = ConditionalDecoder::random(cfg, seed + 1000);
        m
    }

    /// Load the `flow.*` weights from a `s3gen.safetensors` mmap.
    /// Strict (t3.rs pattern): errors listing every missing required key.
    /// Keys verified against the real checkpoint header (2,489 keys):
    /// `flow.input_embedding.weight`, `flow.spk_embed_affine_layer.{weight,
    /// bias}`, `flow.encoder_proj.{weight,bias}`,
    /// `flow.encoder.{embed,pre_lookahead_layer,encoders.{0..5},up_layer,
    /// up_embed,up_encoders.{0..3},after_norm}.*`,
    /// `flow.decoder.estimator.{time_mlp,down_blocks.0,mid_blocks.{0..11},
    /// up_blocks.0,final_block,final_proj}.*`.
    pub fn from_weights(cfg: S3GenConfig, w: &MmapWeights) -> Result<Self> {
        let mut model = Self::zeros(cfg);
        let mut l = Loader::new(w);
        if let Some(t) = l.get("flow.input_embedding.weight") {
            model.input_embedding = Embedding::new(t)?;
        }
        if let Some(v) = load_linear(&mut l, "flow.spk_embed_affine_layer", true) {
            model.spk_affine = v;
        }
        if let Some(v) = load_linear(&mut l, "flow.encoder_proj", true) {
            model.encoder_proj = v;
        }
        model.encoder.load(&mut l, "flow.encoder");
        model.decoder.load(&mut l, "flow.decoder.estimator");
        l.finish("s3gen.safetensors")?;
        Ok(model)
    }

    /// tokens → mel [1, T_mel, 80] (upstream `S3Token2Mel.forward` +
    /// `CausalMaskedDiffWithXvec.inference` + `CausalConditionalCFM`).
    /// Sync path (`finalize=True`): no lookahead frames are dropped.
    /// The CFM starting noise is seeded from the wall clock (upstream
    /// draws fresh `randn` per call); use `tokens_to_mel_seeded` for a
    /// deterministic run.
    pub fn tokens_to_mel(&self, tokens: &[i64], ref_dict: &RefDict) -> Result<Tensor> {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15);
        self.tokens_to_mel_seeded(tokens, ref_dict, seed)
    }

    /// Deterministic variant of `tokens_to_mel` (same math, fixed seed).
    pub fn tokens_to_mel_seeded(
        &self,
        tokens: &[i64],
        ref_dict: &RefDict,
        seed: u64,
    ) -> Result<Tensor> {
        // x-vector projection: L2-normalize then Linear(192 → 80).
        let emb = Tensor::new(
            vec![1, ref_dict.embedding.shape[1]],
            ref_dict.embedding.data.clone(),
        )?;
        let emb = l2_normalize_rows(&emb)?;
        let spks = self.spk_affine.forward(&emb)?; // [1, 80]

        // Concat prompt + generated tokens; embed; encode; project.
        let mut full_tokens: Vec<i64> = ref_dict.prompt_token.clone();
        full_tokens.extend_from_slice(tokens);
        if full_tokens.is_empty() {
            return Err(ChatterboxError::Shape(
                "tokens_to_mel needs at least one token (prompt or generated)".into(),
            ));
        }
        let xs = self.input_embedding.forward_ids(&[full_tokens])?; // [1, T, 512]
        let h = self.encoder.forward(&xs)?; // [1, 2T, 512]
        let h = linear_last(
            &h,
            &self.encoder_proj.weight,
            self.encoder_proj.bias.as_ref(),
        )?;
        let mu = transpose_bct(&h)?; // [1, 80, 2T]
        let t_mel = mu.shape[2];

        // conds: prompt mel in the first mel_len1 frames, zeros elsewhere.
        let mel_len1 = ref_dict.prompt_feat.shape[1];
        if mel_len1 > t_mel {
            return Err(ChatterboxError::Shape(format!(
                "prompt mel {mel_len1} frames exceeds encoder output {t_mel} frames"
            )));
        }
        let mut conds = Tensor::zeros(vec![1, 80, t_mel]);
        for ti in 0..mel_len1 {
            for c in 0..80 {
                // prompt_feat is [1, T_mel, 80].
                conds.data[c * t_mel + ti] = ref_dict.prompt_feat.data[ti * 80 + c];
            }
        }

        // Meanflow path (Turbo / Nano): `basic_euler`, 2 steps, no CFG,
        // no cosine remap — single decoder call per step with (t, r).
        // Standard path: CFG Euler loop (upstream `solve_euler`).
        let mut rng = Rng::new(seed);
        let steps = self.cfg.cfm_steps;
        let feat = if self.cfg.meanflow {
            let decoder = &self.decoder;
            basic_euler(vec![1, 80, t_mel], steps, &mut rng, |x, t, r| {
                decoder.forward_meanflow(x, &mu, Some(&spks), Some(&conds), t, r)
            })?
        } else {
            let cfg_rate = self.cfg.inference_cfg_rate;
            let decoder = &self.decoder;
            cfm_euler(vec![1, 80, t_mel], steps, cfg_rate, &mut rng, |x, t| {
                // Build the doubled batch [2, 80, T].
                let mut x2 = Vec::with_capacity(2 * x.data.len());
                x2.extend_from_slice(&x.data);
                x2.extend_from_slice(&x.data);
                let x2 = Tensor::new(vec![2, 80, t_mel], x2)?;
                let mut mu2 = Vec::with_capacity(2 * mu.data.len());
                mu2.extend_from_slice(&mu.data);
                mu2.extend_from_slice(&vec![0.0; mu.data.len()]);
                let mu2 = Tensor::new(vec![2, 80, t_mel], mu2)?;
                let mut spks2 = Vec::with_capacity(2 * spks.data.len());
                spks2.extend_from_slice(&spks.data);
                spks2.extend_from_slice(&vec![0.0; spks.data.len()]);
                let spks2 = Tensor::new(vec![2, 80], spks2)?;
                let mut cond2 = Vec::with_capacity(2 * conds.data.len());
                cond2.extend_from_slice(&conds.data);
                cond2.extend_from_slice(&vec![0.0; conds.data.len()]);
                let cond2 = Tensor::new(vec![2, 80, t_mel], cond2)?;
                let dxdt = decoder.forward(&x2, &mu2, Some(&spks2), Some(&cond2), t)?;
                let n = dxdt.data.len() / 2;
                let cond_dx = Tensor::new(vec![1, 80, t_mel], dxdt.data[..n].to_vec())?;
                let uncond_dx = Tensor::new(vec![1, 80, t_mel], dxdt.data[n..].to_vec())?;
                Ok((cond_dx, uncond_dx))
            })?
        };

        // Strip the prompt region; return [1, T_mel_gen, 80].
        let mel_len2 = t_mel - mel_len1;
        let mut out = Vec::with_capacity(mel_len2 * 80);
        for ti in mel_len1..t_mel {
            for c in 0..80 {
                out.push(feat.data[c * t_mel + ti]);
            }
        }
        Tensor::new(vec![1, mel_len2, 80], out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> S3GenConfig {
        S3GenConfig::default()
    }

    #[test]
    fn cosine_remap_endpoints() {
        assert!((cosine_t_remap(0.0) - 0.0).abs() < 1e-6);
        assert!((cosine_t_remap(1.0) - 1.0).abs() < 1e-6);
        assert!((cosine_t_remap(0.5) - (1.0 - (std::f32::consts::PI / 4.0).cos())).abs() < 1e-6);
    }

    #[test]
    fn cfm_euler_with_identity_decoder() {
        // Decoder returns dx/dt = -x (flow toward 0): after 10 steps x shrinks.
        let mut rng = Rng::new(11);
        let shape = vec![1, 2, 4];
        let x0 = cfm_euler(shape.clone(), 10, 0.7, &mut rng, |x, _t| {
            Ok((x.mul_scalar(-1.0), Tensor::zeros(x.shape.clone())))
        })
        .unwrap();
        assert_eq!(x0.shape, shape);
        let norm: f32 = x0.data.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm < 5.0, "shrunk norm {norm}");
    }

    #[test]
    fn cfm_step_shape_mismatch_errors() {
        let x = Tensor::zeros(vec![1, 2, 2]);
        let r = cfm_step(&x, 0.0, 0.1, 0.7, &|_, _| {
            Ok((Tensor::zeros(vec![1, 2, 3]), Tensor::zeros(vec![1, 2, 2])))
        });
        assert!(r.is_err());
    }

    #[test]
    fn rel_shift_hand_checked() {
        // T=3: out[i,j] = x[i, j-i+2]. Fill x[b,h,i,k] = i*10+k.
        let mut data = Vec::new();
        for i in 0..3 {
            for k in 0..5 {
                data.push(i as f32 * 10.0 + k as f32);
            }
        }
        let x = Tensor::new(vec![1, 1, 3, 5], data).unwrap();
        let y = rel_shift(&x).unwrap();
        assert_eq!(y.shape, vec![1, 1, 3, 3]);
        // (0,0)->x[0,2]=2, (0,1)->x[0,3]=3, (1,0)->x[1,1]=11, (2,2)->x[2,2]=22.
        assert_eq!(y.data[0], 2.0);
        assert_eq!(y.data[1], 3.0);
        assert_eq!(y.data[3], 11.0);
        assert_eq!(y.data[8], 22.0);
    }

    #[test]
    fn espnet_pos_emb_shape_and_values() {
        // dim=4, T=2: rows are [sin(+1), sin(0), sin(-1)] — the table is
        // [flipped positive, negative[1:]], i.e. row r holds the embedding
        // for relative position r-(T-1) with the ESPnet sign convention.
        let pe = espnet_rel_pos_emb(2, 4);
        assert_eq!(pe.shape, vec![1, 3, 4]);
        // Row 1 (rel 0): sin(0)=0, cos(0)=1 per pair.
        assert!((pe.data[4] - 0.0).abs() < 1e-6);
        assert!((pe.data[5] - 1.0).abs() < 1e-6);
        // Row 0: sin(+1), cos(1) (j=0 pair, div=1).
        assert!((pe.data[0] - 1.0f32.sin()).abs() < 1e-6);
        assert!((pe.data[1] - 1.0f32.cos()).abs() < 1e-6);
        // Row 2: sin(-1), cos(1).
        assert!((pe.data[8] - (-1.0f32).sin()).abs() < 1e-6);
        assert!((pe.data[9] - 1.0f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn sinusoidal_pos_emb_t_zero() {
        // t=0 → sin part 0, cos part 1.
        let e = sinusoidal_pos_emb(&[0.0, 0.5], 8).unwrap();
        assert_eq!(e.shape, vec![2, 8]);
        assert!(e.data[0..4].iter().all(|&v| v.abs() < 1e-6));
        assert!(e.data[4..8].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(e.data[8..16].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rel_pos_attention_shape_and_deterministic() {
        let attn = RelPositionMultiHeadedAttention::random(8, 512, 7);
        let x = Tensor::rand(vec![1, 4, 512], 3, -0.1, 0.1);
        let pos = espnet_rel_pos_emb(4, 512);
        let y1 = attn.forward(&x, &pos).unwrap();
        let y2 = attn.forward(&x, &pos).unwrap();
        assert_eq!(y1.shape, vec![1, 4, 512]);
        assert_eq!(y1, y2);
        assert!(y1.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn conformer_layer_shape() {
        let layer = ConformerEncoderLayer::random(512, 8, 2048, 5);
        let x = Tensor::rand(vec![1, 4, 512], 9, -0.1, 0.1);
        let pos = espnet_rel_pos_emb(4, 512);
        let y = layer.forward(&x, &pos).unwrap();
        assert_eq!(y.shape, vec![1, 4, 512]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pre_lookahead_and_upsample_shapes() {
        let pre = PreLookaheadLayer::random(512, 4);
        let x = Tensor::rand(vec![1, 5, 512], 2, -0.1, 0.1);
        let y = pre.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 5, 512]);
        let up = Upsample1DLayer::random(512, 6);
        let xb = transpose_bct(&x).unwrap();
        let yu = up.forward(&xb).unwrap();
        assert_eq!(yu.shape, vec![1, 512, 10]);
    }

    #[test]
    fn upsample_conformer_encoder_shape() {
        let enc = UpsampleConformerEncoder::random(small_cfg(), 42);
        let xs = Tensor::rand(vec![1, 4, 512], 1, -0.1, 0.1);
        let y = enc.forward(&xs).unwrap();
        assert_eq!(y.shape, vec![1, 8, 512]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn causal_block_and_resnet_shapes() {
        let blk = CausalBlock1D::random(320, 256, 3);
        let x = Tensor::rand(vec![1, 320, 4], 3, -0.1, 0.1);
        let y = blk.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 256, 4]);
        let res = CausalResnetBlock1D::random(320, 256, 1024, 8);
        let t = Tensor::rand(vec![1, 1024], 4, -0.1, 0.1);
        let y = res.forward(&x, &t).unwrap();
        assert_eq!(y.shape, vec![1, 256, 4]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn basic_transformer_block_shape() {
        let blk = BasicTransformerBlock::random(256, 8, 64, 11);
        let x = Tensor::rand(vec![1, 4, 256], 5, -0.1, 0.1);
        let y = blk.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 4, 256]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn conditional_decoder_forward_shape() {
        let dec = ConditionalDecoder::random(small_cfg(), 21);
        let x = Tensor::rand(vec![1, 80, 4], 2, -0.1, 0.1);
        let mu = Tensor::rand(vec![1, 80, 4], 3, -0.1, 0.1);
        let spks = Tensor::rand(vec![1, 80], 4, -0.1, 0.1);
        let cond = Tensor::rand(vec![1, 80, 4], 5, -0.1, 0.1);
        let y = dec.forward(&x, &mu, Some(&spks), Some(&cond), 0.3).unwrap();
        assert_eq!(y.shape, vec![1, 80, 4]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn time_mixer_identity_init() {
        // [I | 0]: mixer(cat([t, r])) == t, r contributes nothing.
        let mixer = time_mixer_identity(4);
        assert_eq!(mixer.weight.shape, vec![4, 8]);
        assert!(mixer.bias.is_none());
        let cat = Tensor::new(vec![1, 8], vec![1.0, 2.0, 3.0, 4.0, 9.0, 8.0, 7.0, 6.0]).unwrap();
        let out = cat
            .matmul_last(&mixer.weight.transpose2d().unwrap())
            .unwrap();
        assert_eq!(out.data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn basic_euler_two_steps_no_cosine() {
        // dx/dt = 1 constant, t_span linspace(0,1,3) = [0, 0.5, 1]:
        // x = z + 0.5 + 0.5 = z + 1 (no cosine remap would change the
        // step sizes to 0.293/0.707).
        let mut rng = Rng::new(3);
        let shape = vec![1, 2, 2];
        let x = basic_euler(shape, 2, &mut rng, |_x, t, r| {
            assert!((r - t - 0.5).abs() < 1e-6, "step {t} -> {r}");
            Ok(Tensor::ones(vec![1, 2, 2]))
        })
        .unwrap();
        assert_eq!(x.shape, vec![1, 2, 2]);
        assert!(x.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn forward_meanflow_matches_forward_with_identity_mixer() {
        // With the [I | 0] mixer, mixed(t, r) == plain(t), so
        // forward_meanflow(x, t, r) == forward(x, t) for any r.
        let dec = ConditionalDecoder::random(small_cfg(), 21);
        let x = Tensor::rand(vec![1, 80, 4], 2, -0.1, 0.1);
        let mu = Tensor::rand(vec![1, 80, 4], 3, -0.1, 0.1);
        let spks = Tensor::rand(vec![1, 80], 4, -0.1, 0.1);
        let cond = Tensor::rand(vec![1, 80, 4], 5, -0.1, 0.1);
        let a = dec.forward(&x, &mu, Some(&spks), Some(&cond), 0.3).unwrap();
        let b = dec
            .forward_meanflow(&x, &mu, Some(&spks), Some(&cond), 0.3, 0.9)
            .unwrap();
        assert_eq!(a.shape, b.shape);
        for (u, v) in a.data.iter().zip(b.data.iter()) {
            assert!((u - v).abs() < 1e-5, "{u} vs {v}");
        }
    }

    #[test]
    fn tokens_to_mel_meanflow_tiny() {
        // Same end-to-end shape as the standard path, but 2 meanflow
        // steps and no CFG batch doubling.
        let mut cfg = small_cfg();
        cfg.cfm_steps = 2;
        cfg.meanflow = true;
        let s3gen = S3Gen::random(cfg, 77);
        assert!(s3gen.decoder.time_embed_mixer.is_some());
        let ref_dict = RefDict {
            prompt_token: vec![1234],
            prompt_feat: Tensor::rand(vec![1, 2, 80], 8, -0.5, 0.5),
            embedding: Tensor::rand(vec![1, 192], 9, -0.1, 0.1),
        };
        let mel = s3gen.tokens_to_mel_seeded(&[5678], &ref_dict, 123).unwrap();
        assert_eq!(mel.shape, vec![1, 2, 80]);
        assert!(mel.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tokens_to_mel_end_to_end_tiny() {
        // 1 prompt token + 1 generated token, 1 CFM step: exercises the
        // whole flow (embed → encoder → proj → conds → CFG Euler → strip).
        let mut cfg = small_cfg();
        cfg.cfm_steps = 1;
        let s3gen = S3Gen::random(cfg, 77);
        let ref_dict = RefDict {
            prompt_token: vec![1234],
            prompt_feat: Tensor::rand(vec![1, 2, 80], 8, -0.5, 0.5),
            embedding: Tensor::rand(vec![1, 192], 9, -0.1, 0.1),
        };
        let mel = s3gen.tokens_to_mel_seeded(&[5678], &ref_dict, 123).unwrap();
        // Total tokens 2 → 4 mel frames; prompt occupies 2 → 2 generated.
        assert_eq!(mel.shape, vec![1, 2, 80]);
        assert!(mel.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn s3gen_from_weights_missing_keys_named() {
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-s3gen");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.safetensors");
        let bytes: Vec<u8> = 0.0f32.to_le_bytes().to_vec();
        let views = [(
            "unrelated.weight".to_string(),
            TensorView::new(Dtype::F32, vec![1], &bytes).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let err = S3Gen::from_weights(small_cfg(), &w).unwrap_err();
        let msg = err.to_string();
        // Fingerprint of the full key set: 1121 `flow.*` keys in the real
        // checkpoint header minus the 66 linear biases that `load_linear`
        // never records (weight missing → early return) = 1055. Any wrong
        // key name or wrong block count changes this total.
        assert!(msg.contains("1055 required tensors"), "{msg}");
        assert!(msg.contains("flow.input_embedding.weight"), "{msg}");
        assert!(msg.contains("flow.encoder.embed.out.0.weight"), "{msg}");
        assert!(
            msg.contains("flow.encoder.pre_lookahead_layer.conv1.weight"),
            "{msg}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}
