//! Voice conditioning: VoiceEncoder (GE2E LSTM) + Perceiver resampler +
//! CAMPPlus x-vector.
//!
//! Upstream: `models/voice_encoder/voice_encoder.py` (3-layer LSTM, 40-bin
//! power mel @16kHz, 256-d L2-normalized embedding),
//! `models/t3/modules/{cond_enc,perceiver}.py`, and
//! `models/s3gen/xvector.py` (CAMPPlus).
//!
//! v0.1 status:
//! - `VoiceEncoder` forward math is REAL (LSTM cells, linear + ReLU + L2 norm,
//!   partial-frame splitting + mean-pooling).
//! - `PerceiverResampler` forward math is REAL (cross-attention over learned
//!   32 queries + self-attention), built on `nn::sdpa`.
//! - Both need real weights to produce a real embedding; with random weights
//!   the shapes are exact and the pipeline runs end-to-end in tests.
//!
//! v0.2 status:
//! - `CampPlus` forward math is REAL: FCM head (2-D ResNet), TDNN,
//!   3 CAMDenseTDNN blocks (12/24/16 layers, growth 32), TransitLayers,
//!   StatsPool (mean+unbiased std) → DenseLayer → 192-d embedding, plus
//!   the Kaldi-style 80-bin fbank frontend (`fbank_80`) and
//!   `embed_wav_16k`. `CampPlus::from_weights` loads `speaker_encoder.*`
//!   from `s3gen.safetensors` (keys verified against the live checkpoint
//!   header, 2026-12-01; see `CampPlus::from_weights` docs).

use crate::audio::{mel_filterbank, power_mel_40, trim_silence};
use crate::config::VoiceEncoderConfig;
use crate::error::{ChatterboxError, Result};
use crate::fft::{dft, C32};
use crate::nn::{layer_norm, sdpa};
use crate::tensor::Tensor;
use crate::vocoder::Conv1d;
use crate::weights::MmapWeights;

// ---------------------------------------------------------------------------
// LSTM
// ---------------------------------------------------------------------------

/// One LSTM layer's parameters (PyTorch layout: 4 gates concatenated,
/// order i, f, g, o; weight_ih [4h, in], weight_hh [4h, h], biases [4h]).
#[derive(Debug, Clone)]
pub struct LstmParams {
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Tensor,
    pub bias_hh: Tensor,
    pub input_size: usize,
    pub hidden_size: usize,
}

impl LstmParams {
    pub fn zeros(input_size: usize, hidden_size: usize) -> Self {
        Self {
            weight_ih: Tensor::zeros(vec![4 * hidden_size, input_size]),
            weight_hh: Tensor::zeros(vec![4 * hidden_size, hidden_size]),
            bias_ih: Tensor::zeros(vec![4 * hidden_size]),
            bias_hh: Tensor::zeros(vec![4 * hidden_size]),
            input_size,
            hidden_size,
        }
    }

    /// Run one layer over a [seq, input] sequence. Returns final hidden
    /// state [hidden] (last-layer final hidden, upstream takes `h_n`).
    pub fn forward_last_hidden(&self, seq: &Tensor) -> Result<Tensor> {
        let t = seq.shape[0];
        let h = self.hidden_size;
        let mut h_t = vec![0.0f32; h];
        let mut c_t = vec![0.0f32; h];
        for step in 0..t {
            let x_t = Tensor::new(
                vec![1, self.input_size],
                seq.data[step * self.input_size..(step + 1) * self.input_size].to_vec(),
            )?;
            let h_prev = Tensor::new(vec![1, h], h_t.clone())?;
            // gates = x @ W_ih^T + b_ih + h @ W_hh^T + b_hh
            let g1 = x_t.matmul(&self.weight_ih.transpose2d()?)?;
            let g2 = h_prev.matmul(&self.weight_hh.transpose2d()?)?;
            let mut gates = g1.add(&g2)?;
            for i in 0..4 * h {
                gates.data[i] += self.bias_ih.data[i] + self.bias_hh.data[i];
            }
            let mut h_new = vec![0.0f32; h];
            let mut c_new = vec![0.0f32; h];
            for i in 0..h {
                let ig = sigmoid(gates.data[i]);
                let fg = sigmoid(gates.data[h + i]);
                let gg = gates.data[2 * h + i].tanh();
                let og = sigmoid(gates.data[3 * h + i]);
                c_new[i] = fg * c_t[i] + ig * gg;
                h_new[i] = og * c_new[i].tanh();
            }
            h_t = h_new;
            c_t = c_new;
        }
        Tensor::new(vec![h], h_t)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// VoiceEncoder: 3-layer LSTM → Linear(256→256) → ReLU → L2-normalize.
#[derive(Debug, Clone)]
pub struct VoiceEncoder {
    pub cfg: VoiceEncoderConfig,
    pub layers: Vec<LstmParams>,
    pub proj_weight: Tensor, // [256, 256]
    pub proj_bias: Tensor,   // [256]
}

impl VoiceEncoder {
    pub fn zeros(cfg: VoiceEncoderConfig) -> Self {
        let mut layers = Vec::new();
        let mut in_size = cfg.num_mels;
        for _ in 0..cfg.num_layers {
            layers.push(LstmParams::zeros(in_size, cfg.hidden_size));
            in_size = cfg.hidden_size;
        }
        Self {
            cfg,
            layers,
            proj_weight: Tensor::zeros(vec![256, 256]),
            proj_bias: Tensor::zeros(vec![256]),
        }
    }

    /// Load `ve.safetensors` (16 tensors, keys verified against the live
    /// checkpoint header 2026-12-02): `lstm.{weight_ih,weight_hh,bias_ih,
    /// bias_hh}_l{0,1,2}` + `proj.{weight,bias}`. `similarity_weight/bias`
    /// are unused at inference and ignored.
    pub fn from_weights(w: &MmapWeights) -> Result<Self> {
        let cfg = VoiceEncoderConfig::default();
        let mut missing: Vec<String> = Vec::new();
        let mut layers = Vec::new();
        let mut in_size = cfg.num_mels;
        for li in 0..cfg.num_layers {
            let p = "lstm";
            let weight_ih = camp_req(w, &format!("{p}.weight_ih_l{li}"), &mut missing)
                .unwrap_or_else(|| Tensor::zeros(vec![4 * cfg.hidden_size, in_size]));
            let weight_hh = camp_req(w, &format!("{p}.weight_hh_l{li}"), &mut missing)
                .unwrap_or_else(|| Tensor::zeros(vec![4 * cfg.hidden_size, cfg.hidden_size]));
            let bias_ih = camp_req(w, &format!("{p}.bias_ih_l{li}"), &mut missing)
                .unwrap_or_else(|| Tensor::zeros(vec![4 * cfg.hidden_size]));
            let bias_hh = camp_req(w, &format!("{p}.bias_hh_l{li}"), &mut missing)
                .unwrap_or_else(|| Tensor::zeros(vec![4 * cfg.hidden_size]));
            layers.push(LstmParams {
                weight_ih,
                weight_hh,
                bias_ih,
                bias_hh,
                input_size: in_size,
                hidden_size: cfg.hidden_size,
            });
            in_size = cfg.hidden_size;
        }
        let proj_weight = camp_req(w, "proj.weight", &mut missing)
            .unwrap_or_else(|| Tensor::zeros(vec![256, 256]));
        let proj_bias =
            camp_req(w, "proj.bias", &mut missing).unwrap_or_else(|| Tensor::zeros(vec![256]));
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "ve.safetensors missing {} tensors: {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self {
            cfg,
            layers,
            proj_weight,
            proj_bias,
        })
    }

    /// Embed one utterance's mel frames [frames, 40] → [256] L2-normalized.
    /// Partials: 160 frames, 50% overlap, frame_step ≈ 123 (rate 1.3).
    pub fn embed_mel(&self, mel: &[Vec<f32>]) -> Result<Tensor> {
        let n = mel.len();
        let pf = self.cfg.partial_frames;
        let step = (pf as f32 / 1.3).round() as usize; // ≈123
        let mut partials: Vec<Tensor> = Vec::new();
        let mut start = 0usize;
        loop {
            let end = (start + pf).min(n);
            let frames = &mel[start..end];
            let mut data = Vec::with_capacity(frames.len() * 40);
            for f in frames {
                data.extend_from_slice(&f[..40.min(f.len())]);
            }
            let seq = Tensor::new(vec![frames.len(), 40], data)?;
            partials.push(self.embed_partial(&seq)?);
            if end >= n {
                break;
            }
            start += step;
        }
        // Mean-pool partials, L2-normalize.
        let mut mean = vec![0.0f32; 256];
        for p in &partials {
            for (m, v) in mean.iter_mut().zip(p.data.iter()) {
                *m += v / partials.len() as f32;
            }
        }
        let norm: f32 = mean.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in mean.iter_mut() {
                *x /= norm;
            }
        }
        Tensor::new(vec![256], mean)
    }

    fn embed_partial(&self, seq: &Tensor) -> Result<Tensor> {
        // Stack LSTM layers: each layer consumes [seq, in] and returns the
        // full sequence of hidden states — but upstream only needs the final
        // hidden of the LAST layer. Intermediate layers need full sequences,
        // so run them step-wise here via a helper that returns all steps.
        let mut cur = seq.clone();
        for (li, layer) in self.layers.iter().enumerate() {
            if li == self.layers.len() - 1 {
                let h = layer.forward_last_hidden(&cur)?;
                // Linear + ReLU.
                let y = Tensor::new(vec![1, 256], h.data.clone())?
                    .matmul(&self.proj_weight.transpose2d()?)?;
                let mut y = y.add_row_bias(&self.proj_bias)?;
                for v in y.data.iter_mut() {
                    *v = v.max(0.0);
                }
                let norm: f32 = y.data.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for v in y.data.iter_mut() {
                        *v /= norm;
                    }
                }
                return Tensor::new(vec![256], y.data);
            } else {
                cur = run_lstm_sequence(layer, &cur)?;
            }
        }
        unreachable!()
    }

    /// Full pipeline from raw 16 kHz audio: trim silence → mel → embed.
    pub fn embed_wav_16k(&self, wav: &[f32]) -> Result<Tensor> {
        let trimmed = trim_silence(wav, 20.0);
        let mel = power_mel_40(trimmed);
        self.embed_mel(&mel)
    }
}

/// Run an LSTM layer over [seq, in], returning [seq, hidden] all steps.
pub fn run_lstm_sequence(layer: &LstmParams, seq: &Tensor) -> Result<Tensor> {
    let t = seq.shape[0];
    let h = layer.hidden_size;
    let mut h_t = vec![0.0f32; h];
    let mut c_t = vec![0.0f32; h];
    let mut out = Vec::with_capacity(t * h);
    for step in 0..t {
        let x_t = Tensor::new(
            vec![1, layer.input_size],
            seq.data[step * layer.input_size..(step + 1) * layer.input_size].to_vec(),
        )?;
        let h_prev = Tensor::new(vec![1, h], h_t.clone())?;
        let g1 = x_t.matmul(&layer.weight_ih.transpose2d()?)?;
        let g2 = h_prev.matmul(&layer.weight_hh.transpose2d()?)?;
        let mut gates = g1.add(&g2)?;
        for i in 0..4 * h {
            gates.data[i] += layer.bias_ih.data[i] + layer.bias_hh.data[i];
        }
        let mut h_new = vec![0.0f32; h];
        let mut c_new = vec![0.0f32; h];
        for i in 0..h {
            let ig = sigmoid(gates.data[i]);
            let fg = sigmoid(gates.data[h + i]);
            let gg = gates.data[2 * h + i].tanh();
            let og = sigmoid(gates.data[3 * h + i]);
            c_new[i] = fg * c_t[i] + ig * gg;
            h_new[i] = og * c_new[i].tanh();
        }
        h_t = h_new;
        c_t = c_new;
        out.extend_from_slice(&h_t);
    }
    Tensor::new(vec![t, h], out)
}

// ---------------------------------------------------------------------------
// Perceiver resampler
// ---------------------------------------------------------------------------

/// Perceiver resampler: 32 learned queries cross-attend to the prompt
/// embeddings, then self-attend. (B, T, 1024) → (B, 32, 1024).
///
/// Upstream: `models/t3/modules/perceiver.py` (`Perceiver` + a single
/// `AttentionBlock2`). v0.2 CORRECTS a v0.1 deviation: upstream uses ONE
/// attention block (`self.attn`) applied twice — cross-attention
/// (`attn(query, prompt)`) then self-attention (`attn(latent, latent)`)
/// with the SAME `to_q/to_k/to_v/proj_out` weights and the SAME LayerNorm
/// (applied to both the query-side and the KV-side inputs, with real
/// learned gamma/beta). v0.1 had two independent projection sets and a
/// gamma=1/beta=0 norm, which does not match the checkpoint
/// (`cond_enc.perceiver.attn.*` — a single set of keys).
///
/// Head-count caveat: upstream redacts the `Perceiver.__init__` defaults
/// in the published source, and the checkpoint does not pin the head count
/// (the projections are single [1024, 1024] matrices either way). This
/// port keeps v0.1's 4 heads × 256 dim; if real-weight audio is wrong,
/// 1 head (the `AttentionBlock2` default) is the first thing to try.
#[derive(Debug, Clone)]
pub struct PerceiverResampler {
    pub num_queries: usize,
    pub dim: usize,
    pub num_heads: usize,
    /// Learned queries [32, 1024] (`cond_enc.perceiver.pre_attention_query`).
    pub queries: Tensor,
    /// Shared `AttentionBlock2` projections [1024, 1024] + biases [1024].
    pub to_q: Tensor,
    pub to_q_bias: Tensor,
    pub to_k: Tensor,
    pub to_k_bias: Tensor,
    pub to_v: Tensor,
    pub to_v_bias: Tensor,
    pub proj_out: Tensor,
    pub proj_out_bias: Tensor,
    /// Shared LayerNorm gamma/beta [1024] (`attn.norm.*`).
    pub norm_weight: Tensor,
    pub norm_bias: Tensor,
}

impl PerceiverResampler {
    pub fn zeros(dim: usize, num_queries: usize, num_heads: usize) -> Self {
        Self {
            num_queries,
            dim,
            num_heads,
            queries: Tensor::zeros(vec![num_queries, dim]),
            to_q: Tensor::zeros(vec![dim, dim]),
            to_q_bias: Tensor::zeros(vec![dim]),
            to_k: Tensor::zeros(vec![dim, dim]),
            to_k_bias: Tensor::zeros(vec![dim]),
            to_v: Tensor::zeros(vec![dim, dim]),
            to_v_bias: Tensor::zeros(vec![dim]),
            proj_out: Tensor::zeros(vec![dim, dim]),
            proj_out_bias: Tensor::zeros(vec![dim]),
            norm_weight: Tensor::ones(vec![dim]),
            norm_bias: Tensor::zeros(vec![dim]),
        }
    }

    /// Load `cond_enc.perceiver.*` from a `t3_cfg.safetensors` mmap (keys
    /// verified against the live checkpoint header 2026-12-02).
    pub fn from_weights(w: &MmapWeights) -> Result<Self> {
        let mut missing: Vec<String> = Vec::new();
        let p = "cond_enc.perceiver";
        let q = camp_req(w, &format!("{p}.pre_attention_query"), &mut missing)
            .unwrap_or_else(|| Tensor::zeros(vec![1, 32, 1024]));
        let queries = Tensor::new(vec![32, 1024], q.data.clone())?;
        let mut load = |name: &str, shape: Vec<usize>| {
            camp_req(w, &format!("{p}.attn.{name}"), &mut missing)
                .unwrap_or_else(|| Tensor::zeros(shape))
        };
        let to_q = load("to_q.weight", vec![1024, 1024]);
        let to_q_bias = load("to_q.bias", vec![1024]);
        let to_k = load("to_k.weight", vec![1024, 1024]);
        let to_k_bias = load("to_k.bias", vec![1024]);
        let to_v = load("to_v.weight", vec![1024, 1024]);
        let to_v_bias = load("to_v.bias", vec![1024]);
        let proj_out = load("proj_out.weight", vec![1024, 1024]);
        let proj_out_bias = load("proj_out.bias", vec![1024]);
        let norm_weight = load("norm.weight", vec![1024]);
        let norm_bias = load("norm.bias", vec![1024]);
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "cond_enc.perceiver missing {} tensors: {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self {
            num_queries: 32,
            dim: 1024,
            num_heads: 4,
            queries,
            to_q,
            to_q_bias,
            to_k,
            to_k_bias,
            to_v,
            to_v_bias,
            proj_out,
            proj_out_bias,
            norm_weight,
            norm_bias,
        })
    }

    /// One `AttentionBlock2` application: `x1 + proj_out(attn(LN(x1),
    /// LN(x2)))`, with Q from `x1` and K/V from `x2`.
    fn attn_block(&self, x1: &Tensor, x2: &Tensor) -> Result<Tensor> {
        let h = self.num_heads;
        let hd = self.dim / h;
        let n1 = layer_norm(x1, &self.norm_weight, &self.norm_bias, 1e-5)?;
        let n2 = layer_norm(x2, &self.norm_weight, &self.norm_bias, 1e-5)?;
        let q = n1.matmul_last(&self.to_q)?.add_row_bias(&self.to_q_bias)?;
        let k = n2.matmul_last(&self.to_k)?.add_row_bias(&self.to_k_bias)?;
        let v = n2.matmul_last(&self.to_v)?.add_row_bias(&self.to_v_bias)?;
        let qh = split_heads(&q, h, hd)?;
        let kh = split_heads(&k, h, hd)?;
        let vh = split_heads(&v, h, hd)?;
        let att = sdpa(&qh, &kh, &vh, false)?;
        let merged = merge_heads(&att, h, hd)?;
        let out = merged
            .matmul_last(&self.proj_out)?
            .add_row_bias(&self.proj_out_bias)?;
        x1.add(&out)
    }

    /// prompt: [1, T, dim] → [1, 32, dim]. (Batch 1; the T3 path uses
    /// batch 2 for CFG by running this twice.)
    pub fn forward(&self, prompt: &Tensor) -> Result<Tensor> {
        if prompt.ndim() != 3 || prompt.shape[0] != 1 || prompt.shape[2] != self.dim {
            return Err(crate::error::ChatterboxError::Shape(format!(
                "perceiver expects [1, T, {}], got {:?}",
                self.dim, prompt.shape
            )));
        }
        let queries = self
            .queries
            .clone()
            .reshape(vec![1, self.num_queries, self.dim])?;
        // Cross-attention, then self-attention — same block, same weights.
        let latent = self.attn_block(&queries, prompt)?;
        self.attn_block(&latent, &latent)
    }
}

/// Split [b, t, dim] → [b, heads, t, head_dim].
pub fn split_heads(x: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    debug_assert_eq!(d, heads * head_dim);
    let mut out = vec![0.0f32; b * heads * t * head_dim];
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..heads {
                for di in 0..head_dim {
                    out[((bi * heads + hi) * t + ti) * head_dim + di] =
                        x.data[(bi * t + ti) * d + hi * head_dim + di];
                }
            }
        }
    }
    Tensor::new(vec![b, heads, t, head_dim], out)
}

/// Merge [b, heads, t, head_dim] → [b, t, dim].
pub fn merge_heads(x: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let (b, _h, t, _d) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let dim = heads * head_dim;
    let mut out = vec![0.0f32; b * t * dim];
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..heads {
                for di in 0..head_dim {
                    out[(bi * t + ti) * dim + hi * head_dim + di] =
                        x.data[((bi * heads + hi) * t + ti) * head_dim + di];
                }
            }
        }
    }
    Tensor::new(vec![b, t, dim], out)
}

// ---------------------------------------------------------------------------
// CAMPPlus x-vector (upstream `models/s3gen/xvector.py`)
// ---------------------------------------------------------------------------

/// BatchNorm in eval mode (running stats only): per-channel
/// `(x − mean) / sqrt(var + eps) · weight + bias` over the channel axis
/// (dim 1) for any input with ndim ≥ 2. `weight`/`bias` are `None` for
/// affine=False layers (upstream `batchnorm_`).
#[derive(Debug, Clone)]
pub struct BatchNorm {
    pub weight: Option<Tensor>, // [C]
    pub bias: Option<Tensor>,   // [C]
    pub running_mean: Tensor,   // [C]
    pub running_var: Tensor,    // [C]
    pub eps: f32,
    pub channels: usize,
}

impl BatchNorm {
    pub fn zeros(channels: usize, affine: bool) -> Self {
        Self {
            weight: if affine {
                Some(Tensor::ones(vec![channels]))
            } else {
                None
            },
            bias: if affine {
                Some(Tensor::zeros(vec![channels]))
            } else {
                None
            },
            running_mean: Tensor::zeros(vec![channels]),
            running_var: Tensor::ones(vec![channels]),
            eps: 1e-5,
            channels,
        }
    }

    pub fn random(channels: usize, affine: bool, seed: u64) -> Self {
        Self {
            weight: if affine {
                Some(Tensor::rand(vec![channels], seed, 0.9, 1.1))
            } else {
                None
            },
            bias: if affine {
                Some(Tensor::rand(vec![channels], seed + 1, -0.02, 0.02))
            } else {
                None
            },
            running_mean: Tensor::zeros(vec![channels]),
            running_var: Tensor::ones(vec![channels]),
            eps: 1e-5,
            channels,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() < 2 || x.shape[1] != self.channels {
            return Err(ChatterboxError::Shape(format!(
                "BatchNorm {:?} x channels {}",
                x.shape, self.channels
            )));
        }
        let c = self.channels;
        let inner: usize = x.shape[2..].iter().product();
        let mut out = x.data.clone();
        for (i, v) in out.iter_mut().enumerate() {
            let ch = (i / inner) % c;
            let inv = 1.0 / (self.running_var.data[ch] + self.eps).sqrt();
            let w = self.weight.as_ref().map(|t| t.data[ch]).unwrap_or(1.0);
            let b = self.bias.as_ref().map(|t| t.data[ch]).unwrap_or(0.0);
            *v = (*v - self.running_mean.data[ch]) * inv * w + b;
        }
        Ok(Tensor {
            shape: x.shape.clone(),
            data: out,
        })
    }
}

fn relu(x: &Tensor) -> Tensor {
    x.map(|v| v.max(0.0))
}

/// 2-D convolution: weight `[out, in, kh, kw]` (PyTorch layout),
/// optional bias `[out]`, stride/padding as `(h, w)`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: (usize, usize),
}

impl Conv2d {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Result<Self> {
        if weight.ndim() != 4 {
            return Err(ChatterboxError::Shape(format!(
                "Conv2d weight must be 4-D [out, in, kh, kw], got {:?}",
                weight.shape
            )));
        }
        let (out_channels, in_channels, kh, kw) = (
            weight.shape[0],
            weight.shape[1],
            weight.shape[2],
            weight.shape[3],
        );
        if let Some(b) = &bias {
            if b.shape != vec![out_channels] {
                return Err(ChatterboxError::Shape(format!(
                    "Conv2d bias {:?} != [{out_channels}]",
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
            kernel: (kh, kw),
        })
    }

    pub fn zeros(
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Self {
        Self {
            weight: Tensor::zeros(vec![out_channels, in_channels, kernel.0, kernel.1]),
            bias: None,
            stride,
            padding,
            in_channels,
            out_channels,
            kernel,
        }
    }

    pub fn random(
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        seed: u64,
    ) -> Self {
        Self {
            weight: Tensor::rand(
                vec![out_channels, in_channels, kernel.0, kernel.1],
                seed,
                -0.02,
                0.02,
            ),
            bias: None,
            stride,
            padding,
            in_channels,
            out_channels,
            kernel,
        }
    }

    /// Forward on `[B, in, H, W]` → `[B, out, Ho, Wo]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 4 || x.shape[1] != self.in_channels {
            return Err(ChatterboxError::Shape(format!(
                "Conv2d {:?} x in_channels {}",
                x.shape, self.in_channels
            )));
        }
        let (b, _c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let (kh, kw) = self.kernel;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let ho = (h + 2 * ph - kh) / sh + 1;
        let wo = (w + 2 * pw - kw) / sw + 1;
        let mut out = vec![0.0f32; b * self.out_channels * ho * wo];
        for bi in 0..b {
            for oc in 0..self.out_channels {
                let bias = self.bias.as_ref().map(|t| t.data[oc]).unwrap_or(0.0);
                for hi in 0..ho {
                    for wi in 0..wo {
                        let mut acc = bias;
                        for ic in 0..self.in_channels {
                            for ki in 0..kh {
                                let h_in = hi * sh + ki;
                                if h_in < ph || h_in >= ph + h {
                                    continue;
                                }
                                let h_in = h_in - ph;
                                for kj in 0..kw {
                                    let w_in = wi * sw + kj;
                                    if w_in < pw || w_in >= pw + w {
                                        continue;
                                    }
                                    let w_in = w_in - pw;
                                    acc += self.weight.data
                                        [((oc * self.in_channels + ic) * kh + ki) * kw + kj]
                                        * x.data[(bi * self.in_channels + ic) * h * w
                                            + h_in * w
                                            + w_in];
                                }
                            }
                        }
                        out[(bi * self.out_channels + oc) * ho * wo + hi * wo + wi] = acc;
                    }
                }
            }
        }
        Tensor::new(vec![b, self.out_channels, ho, wo], out)
    }
}

// --- weight-loading helpers (same strict=False reporting as T3) ---

fn camp_req(w: &MmapWeights, name: &str, missing: &mut Vec<String>) -> Option<Tensor> {
    match w.get_f32(name) {
        Ok(t) => Some(t),
        Err(_) => {
            missing.push(name.to_string());
            None
        }
    }
}

fn camp_opt(w: &MmapWeights, name: &str) -> Option<Tensor> {
    w.get_f32(name).ok()
}

fn load_bn(
    w: &MmapWeights,
    prefix: &str,
    channels: usize,
    affine: bool,
    missing: &mut Vec<String>,
) -> Result<BatchNorm> {
    let weight = if affine {
        camp_req(w, &format!("{prefix}.weight"), missing)
    } else {
        None
    };
    let bias = if affine {
        camp_req(w, &format!("{prefix}.bias"), missing)
    } else {
        None
    };
    let running_mean = camp_req(w, &format!("{prefix}.running_mean"), missing)
        .unwrap_or_else(|| Tensor::zeros(vec![channels]));
    let running_var = camp_req(w, &format!("{prefix}.running_var"), missing)
        .unwrap_or_else(|| Tensor::ones(vec![channels]));
    Ok(BatchNorm {
        weight,
        bias,
        running_mean,
        running_var,
        eps: 1e-5,
        channels,
    })
}

/// `BasicResBlock` (2-D): `relu(bn1(conv1(x))) → bn2(conv2) → + shortcut
/// → relu`. Shortcut is a 1×1 conv + BN iff `stride != 1` or channels differ.
#[derive(Debug, Clone)]
pub struct BasicResBlock2d {
    pub conv1: Conv2d,
    pub bn1: BatchNorm,
    pub conv2: Conv2d,
    pub bn2: BatchNorm,
    pub shortcut: Option<(Conv2d, BatchNorm)>,
}

impl BasicResBlock2d {
    pub fn zeros(in_planes: usize, planes: usize, stride: usize) -> Self {
        let shortcut = if stride != 1 || in_planes != planes {
            Some((
                Conv2d::zeros(in_planes, planes, (1, 1), (stride, 1), (0, 0)),
                BatchNorm::zeros(planes, true),
            ))
        } else {
            None
        };
        Self {
            conv1: Conv2d::zeros(in_planes, planes, (3, 3), (stride, 1), (1, 1)),
            bn1: BatchNorm::zeros(planes, true),
            conv2: Conv2d::zeros(planes, planes, (3, 3), (1, 1), (1, 1)),
            bn2: BatchNorm::zeros(planes, true),
            shortcut,
        }
    }

    pub fn random(in_planes: usize, planes: usize, stride: usize, seed: u64) -> Self {
        let shortcut = if stride != 1 || in_planes != planes {
            Some((
                Conv2d::random(in_planes, planes, (1, 1), (stride, 1), (0, 0), seed + 4),
                BatchNorm::random(planes, true, seed + 5),
            ))
        } else {
            None
        };
        Self {
            conv1: Conv2d::random(in_planes, planes, (3, 3), (stride, 1), (1, 1), seed),
            bn1: BatchNorm::random(planes, true, seed + 1),
            conv2: Conv2d::random(planes, planes, (3, 3), (1, 1), (1, 1), seed + 2),
            bn2: BatchNorm::random(planes, true, seed + 3),
            shortcut,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        in_planes: usize,
        planes: usize,
        stride: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let conv1_w = camp_req(w, &format!("{prefix}.conv1.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![planes, in_planes, 3, 3]));
        let conv1 = Conv2d::new(conv1_w, None, (stride, 1), (1, 1))?;
        let bn1 = load_bn(w, &format!("{prefix}.bn1"), planes, true, missing)?;
        let conv2_w = camp_req(w, &format!("{prefix}.conv2.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![planes, planes, 3, 3]));
        let conv2 = Conv2d::new(conv2_w, None, (1, 1), (1, 1))?;
        let bn2 = load_bn(w, &format!("{prefix}.bn2"), planes, true, missing)?;
        let shortcut = if stride != 1 || in_planes != planes {
            let sc_w = camp_req(w, &format!("{prefix}.shortcut.0.weight"), missing)
                .unwrap_or_else(|| Tensor::zeros(vec![planes, in_planes, 1, 1]));
            let sc = Conv2d::new(sc_w, None, (stride, 1), (0, 0))?;
            let sc_bn = load_bn(w, &format!("{prefix}.shortcut.1"), planes, true, missing)?;
            Some((sc, sc_bn))
        } else {
            None
        };
        Ok(Self {
            conv1,
            bn1,
            conv2,
            bn2,
            shortcut,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = relu(&self.bn1.forward(&self.conv1.forward(x)?)?);
        out = self.bn2.forward(&self.conv2.forward(&out)?)?;
        let sc = match &self.shortcut {
            Some((c, bn)) => bn.forward(&c.forward(x)?)?,
            None => x.clone(),
        };
        out = out.add(&sc)?;
        Ok(relu(&out))
    }
}

/// FCM head: `[B, 80, T]` → `[B, 320, T/4]` (freq 80 → 10, time halved
/// twice). `out_channels = m_channels · (feat_dim // 8) = 32 · 10 = 320`.
#[derive(Debug, Clone)]
pub struct Fcm {
    pub conv1: Conv2d,
    pub bn1: BatchNorm,
    pub layer1: Vec<BasicResBlock2d>,
    pub layer2: Vec<BasicResBlock2d>,
    pub conv2: Conv2d,
    pub bn2: BatchNorm,
}

impl Fcm {
    pub fn zeros() -> Self {
        Self {
            conv1: Conv2d::zeros(1, 32, (3, 3), (1, 1), (1, 1)),
            bn1: BatchNorm::zeros(32, true),
            layer1: vec![
                BasicResBlock2d::zeros(32, 32, 2),
                BasicResBlock2d::zeros(32, 32, 1),
            ],
            layer2: vec![
                BasicResBlock2d::zeros(32, 32, 2),
                BasicResBlock2d::zeros(32, 32, 1),
            ],
            conv2: Conv2d::zeros(32, 32, (3, 3), (2, 1), (1, 1)),
            bn2: BatchNorm::zeros(32, true),
        }
    }

    pub fn random(seed: u64) -> Self {
        Self {
            conv1: Conv2d::random(1, 32, (3, 3), (1, 1), (1, 1), seed),
            bn1: BatchNorm::random(32, true, seed + 1),
            layer1: vec![
                BasicResBlock2d::random(32, 32, 2, seed + 10),
                BasicResBlock2d::random(32, 32, 1, seed + 20),
            ],
            layer2: vec![
                BasicResBlock2d::random(32, 32, 2, seed + 30),
                BasicResBlock2d::random(32, 32, 1, seed + 40),
            ],
            conv2: Conv2d::random(32, 32, (3, 3), (2, 1), (1, 1), seed + 2),
            bn2: BatchNorm::random(32, true, seed + 3),
        }
    }

    pub fn from_weights(w: &MmapWeights, prefix: &str, missing: &mut Vec<String>) -> Result<Self> {
        let conv1_w = camp_req(w, &format!("{prefix}.conv1.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![32, 1, 3, 3]));
        let conv1 = Conv2d::new(conv1_w, None, (1, 1), (1, 1))?;
        let bn1 = load_bn(w, &format!("{prefix}.bn1"), 32, true, missing)?;
        let mut layer1 = Vec::new();
        for (i, s) in [2usize, 1].into_iter().enumerate() {
            layer1.push(BasicResBlock2d::from_weights(
                w,
                &format!("{prefix}.layer1.{i}"),
                32,
                32,
                s,
                missing,
            )?);
        }
        let mut layer2 = Vec::new();
        for (i, s) in [2usize, 1].into_iter().enumerate() {
            layer2.push(BasicResBlock2d::from_weights(
                w,
                &format!("{prefix}.layer2.{i}"),
                32,
                32,
                s,
                missing,
            )?);
        }
        let conv2_w = camp_req(w, &format!("{prefix}.conv2.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![32, 32, 3, 3]));
        let conv2 = Conv2d::new(conv2_w, None, (2, 1), (1, 1))?;
        let bn2 = load_bn(w, &format!("{prefix}.bn2"), 32, true, missing)?;
        Ok(Self {
            conv1,
            bn1,
            layer1,
            layer2,
            conv2,
            bn2,
        })
    }

    /// `[B, 80, T]` → `[B, 320, T']`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 || x.shape[1] != 80 {
            return Err(ChatterboxError::Shape(format!(
                "Fcm needs [B, 80, T], got {:?}",
                x.shape
            )));
        }
        let (b, _f, t) = (x.shape[0], x.shape[1], x.shape[2]);
        let x4 = Tensor::new(vec![b, 1, 80, t], x.data.clone())?;
        let mut out = relu(&self.bn1.forward(&self.conv1.forward(&x4)?)?);
        for blk in &self.layer1 {
            out = blk.forward(&out)?;
        }
        for blk in &self.layer2 {
            out = blk.forward(&out)?;
        }
        out = relu(&self.bn2.forward(&self.conv2.forward(&out)?)?);
        // [B, 32, 10, T'] → [B, 320, T'] (contiguous merge).
        let t2 = out.shape[3];
        out.reshape(vec![b, 320, t2])
    }
}

/// TDNN layer: Conv1d + BatchNorm1d + ReLU (`config_str="batchnorm-relu"`).
#[derive(Debug, Clone)]
pub struct TdnnLayer {
    pub linear: Conv1d,
    pub norm: BatchNorm,
}

impl TdnnLayer {
    pub fn zeros(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            linear: Conv1d::zeros(in_channels, out_channels, kernel, stride, padding, dilation),
            norm: BatchNorm::zeros(out_channels, true),
        }
    }

    pub fn random(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        seed: u64,
    ) -> Self {
        Self {
            linear: Conv1d::random(
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
                seed,
            ),
            norm: BatchNorm::random(out_channels, true, seed + 1),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let weight = camp_req(w, &format!("{prefix}.linear.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![out_channels, in_channels, kernel]));
        let linear = Conv1d::new(weight, None, stride, padding, dilation)?;
        let norm = load_bn(
            w,
            &format!("{prefix}.nonlinear.batchnorm"),
            out_channels,
            true,
            missing,
        )?;
        Ok(Self { linear, norm })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(relu(&self.norm.forward(&self.linear.forward(x)?)?))
    }
}

/// Segment pooling (upstream `CAMLayer.seg_pooling`, avg, seg_len=100):
/// each 100-frame block is replaced by its block mean, where the mean
/// divides by the full kernel size (100) even for a partial final block
/// (PyTorch `avg_pool1d` with `ceil_mode=True`, `count_include_pad=True`).
fn seg_pooling(x: &Tensor, seg_len: usize) -> Result<Tensor> {
    let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut out = vec![0.0f32; b * c * t];
    for bi in 0..b {
        for ci in 0..c {
            let base = (bi * c + ci) * t;
            let nseg = t.div_ceil(seg_len);
            for s in 0..nseg {
                let start = s * seg_len;
                let end = (start + seg_len).min(t);
                let mut sum = 0.0f32;
                for ti in start..end {
                    sum += x.data[base + ti];
                }
                let v = sum / seg_len as f32;
                for ti in start..end {
                    out[base + ti] = v;
                }
            }
        }
    }
    Tensor::new(vec![b, c, t], out)
}

/// CAM layer: local conv branch gated by a global+segment context mask.
/// `context = mean_time(x) + seg_pooling(x)`,
/// `m = sigmoid(linear2(relu(linear1(context))))`, output `y · m`.
#[derive(Debug, Clone)]
pub struct CamLayer {
    pub linear_local: Conv1d,
    pub linear1: Conv1d,
    pub linear2: Conv1d,
}

impl CamLayer {
    pub fn zeros(
        bn_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            linear_local: Conv1d::zeros(
                bn_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
            ),
            linear1: Conv1d::zeros(bn_channels, bn_channels / 2, 1, 1, 0, 1),
            linear2: Conv1d::zeros(bn_channels / 2, out_channels, 1, 1, 0, 1),
        }
    }

    pub fn random(
        bn_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        seed: u64,
    ) -> Self {
        Self {
            linear_local: Conv1d::random(
                bn_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
                seed,
            ),
            linear1: Conv1d::random(bn_channels, bn_channels / 2, 1, 1, 0, 1, seed + 1),
            linear2: Conv1d::random(bn_channels / 2, out_channels, 1, 1, 0, 1, seed + 2),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        bn_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let local_w = camp_req(w, &format!("{prefix}.linear_local.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![out_channels, bn_channels, kernel]));
        // CAMDenseTDNNLayer passes bias=False → no bias key upstream.
        let local_b = camp_opt(w, &format!("{prefix}.linear_local.bias"));
        let linear_local = Conv1d::new(local_w, local_b, stride, padding, dilation)?;
        let l1_w = camp_req(w, &format!("{prefix}.linear1.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![bn_channels / 2, bn_channels, 1]));
        let l1_b = camp_req(w, &format!("{prefix}.linear1.bias"), missing);
        let linear1 = Conv1d::new(l1_w, l1_b, 1, 0, 1)?;
        let l2_w = camp_req(w, &format!("{prefix}.linear2.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![out_channels, bn_channels / 2, 1]));
        let l2_b = camp_req(w, &format!("{prefix}.linear2.bias"), missing);
        let linear2 = Conv1d::new(l2_w, l2_b, 1, 0, 1)?;
        Ok(Self {
            linear_local,
            linear1,
            linear2,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.linear_local.forward(x)?;
        let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
        // context = global mean (per channel) + segment-pooled mean.
        let seg = seg_pooling(x, 100)?;
        let mut context = seg.data.clone();
        for bi in 0..b {
            for ci in 0..c {
                let base = (bi * c + ci) * t;
                let mean: f32 = x.data[base..base + t].iter().sum::<f32>() / t as f32;
                for ti in 0..t {
                    context[base + ti] += mean;
                }
            }
        }
        let context = Tensor::new(vec![b, c, t], context)?;
        let mut m = self.linear1.forward(&context)?;
        m = relu(&m);
        m = self.linear2.forward(&m)?;
        let m = m.map(|v| 1.0 / (1.0 + (-v).exp()));
        y.mul(&m)
    }
}

/// One dense TDNN layer with channel attention:
/// `BN+ReLU → Conv1d(in→128, k1) → BN+ReLU → CAMLayer(128→32)`.
#[derive(Debug, Clone)]
pub struct CamDenseTdnnLayer {
    pub norm1: BatchNorm,
    pub linear1: Conv1d,
    pub norm2: BatchNorm,
    pub cam: CamLayer,
}

impl CamDenseTdnnLayer {
    pub fn zeros(
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Self {
        let padding = (kernel - 1) / 2 * dilation;
        Self {
            norm1: BatchNorm::zeros(in_channels, true),
            linear1: Conv1d::zeros(in_channels, bn_channels, 1, 1, 0, 1),
            norm2: BatchNorm::zeros(bn_channels, true),
            cam: CamLayer::zeros(bn_channels, out_channels, kernel, 1, padding, dilation),
        }
    }

    pub fn random(
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
        seed: u64,
    ) -> Self {
        let padding = (kernel - 1) / 2 * dilation;
        Self {
            norm1: BatchNorm::random(in_channels, true, seed),
            linear1: Conv1d::random(in_channels, bn_channels, 1, 1, 0, 1, seed + 1),
            norm2: BatchNorm::random(bn_channels, true, seed + 2),
            cam: CamLayer::random(
                bn_channels,
                out_channels,
                kernel,
                1,
                padding,
                dilation,
                seed + 3,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let padding = (kernel - 1) / 2 * dilation;
        let norm1 = load_bn(
            w,
            &format!("{prefix}.nonlinear1.batchnorm"),
            in_channels,
            true,
            missing,
        )?;
        let l1_w = camp_req(w, &format!("{prefix}.linear1.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![bn_channels, in_channels, 1]));
        let linear1 = Conv1d::new(l1_w, None, 1, 0, 1)?;
        let norm2 = load_bn(
            w,
            &format!("{prefix}.nonlinear2.batchnorm"),
            bn_channels,
            true,
            missing,
        )?;
        let cam = CamLayer::from_weights(
            w,
            &format!("{prefix}.cam_layer"),
            bn_channels,
            out_channels,
            kernel,
            1,
            padding,
            dilation,
            missing,
        )?;
        Ok(Self {
            norm1,
            linear1,
            norm2,
            cam,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.linear1.forward(&relu(&self.norm1.forward(x)?))?;
        let x = relu(&self.norm2.forward(&x)?);
        self.cam.forward(&x)
    }
}

/// Dense block: each layer's 32-channel output is concatenated onto the
/// input (`torch.cat([x, layer(x)], dim=1)`).
#[derive(Debug, Clone)]
pub struct CamDenseTdnnBlock {
    pub layers: Vec<CamDenseTdnnLayer>,
}

impl CamDenseTdnnBlock {
    pub fn zeros(
        num_layers: usize,
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Self {
        let mut layers = Vec::new();
        for i in 0..num_layers {
            layers.push(CamDenseTdnnLayer::zeros(
                in_channels + i * out_channels,
                out_channels,
                bn_channels,
                kernel,
                dilation,
            ));
        }
        Self { layers }
    }

    pub fn random(
        num_layers: usize,
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
        seed: u64,
    ) -> Self {
        let mut layers = Vec::new();
        for i in 0..num_layers {
            layers.push(CamDenseTdnnLayer::random(
                in_channels + i * out_channels,
                out_channels,
                bn_channels,
                kernel,
                dilation,
                seed + 10 * i as u64,
            ));
        }
        Self { layers }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        num_layers: usize,
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel: usize,
        dilation: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..num_layers {
            layers.push(CamDenseTdnnLayer::from_weights(
                w,
                &format!("{prefix}.tdnnd{}", i + 1),
                in_channels + i * out_channels,
                out_channels,
                bn_channels,
                kernel,
                dilation,
                missing,
            )?);
        }
        Ok(Self { layers })
    }

    /// `[B, C, T]` → `[B, C + n·out, T]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _c, t) = (x.shape[0], x.shape[1], x.shape[2]);
        let mut x = x.clone();
        for layer in &self.layers {
            let y = layer.forward(&x)?;
            let new_c = x.shape[1] + y.shape[1];
            let mut data = Vec::with_capacity(b * new_c * t);
            for bi in 0..b {
                for ci in 0..new_c {
                    let src = if ci < x.shape[1] { &x } else { &y };
                    let sci = if ci < x.shape[1] { ci } else { ci - x.shape[1] };
                    let sc = src.shape[1];
                    data.extend_from_slice(&src.data[(bi * sc + sci) * t..(bi * sc + sci + 1) * t]);
                }
            }
            x = Tensor::new(vec![b, new_c, t], data)?;
        }
        Ok(x)
    }
}

/// Transit layer: `BN+ReLU → Conv1d(in→out, k1)` (halves channels).
#[derive(Debug, Clone)]
pub struct TransitLayer {
    pub norm: BatchNorm,
    pub linear: Conv1d,
}

impl TransitLayer {
    pub fn zeros(in_channels: usize, out_channels: usize) -> Self {
        Self {
            norm: BatchNorm::zeros(in_channels, true),
            linear: Conv1d::zeros(in_channels, out_channels, 1, 1, 0, 1),
        }
    }

    pub fn random(in_channels: usize, out_channels: usize, seed: u64) -> Self {
        Self {
            norm: BatchNorm::random(in_channels, true, seed),
            linear: Conv1d::random(in_channels, out_channels, 1, 1, 0, 1, seed + 1),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        w: &MmapWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        missing: &mut Vec<String>,
    ) -> Result<Self> {
        let norm = load_bn(
            w,
            &format!("{prefix}.nonlinear.batchnorm"),
            in_channels,
            true,
            missing,
        )?;
        let weight = camp_req(w, &format!("{prefix}.linear.weight"), missing)
            .unwrap_or_else(|| Tensor::zeros(vec![out_channels, in_channels, 1]));
        let linear = Conv1d::new(weight, None, 1, 0, 1)?;
        Ok(Self { norm, linear })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear.forward(&relu(&self.norm.forward(x)?))
    }
}

/// Statistics pooling: mean + unbiased std over time → `[B, 2C]`.
/// (Upstream `statistics_pooling`, `unbiased=True`; T=1 gives std 0
/// instead of torch's NaN.)
pub fn stats_pool(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 3 {
        return Err(ChatterboxError::Shape(format!(
            "stats_pool needs [B, C, T], got {:?}",
            x.shape
        )));
    }
    let (b, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut out = vec![0.0f32; b * 2 * c];
    for bi in 0..b {
        for ci in 0..c {
            let base = (bi * c + ci) * t;
            let mean: f32 = x.data[base..base + t].iter().sum::<f32>() / t as f32;
            let var: f32 = if t > 1 {
                x.data[base..base + t]
                    .iter()
                    .map(|v| (v - mean) * (v - mean))
                    .sum::<f32>()
                    / (t - 1) as f32
            } else {
                0.0
            };
            out[(bi * 2 * c) + ci] = mean;
            out[(bi * 2 * c) + c + ci] = var.sqrt();
        }
    }
    Tensor::new(vec![b, 2 * c], out)
}

/// Povey window (Kaldi): Hann raised to 0.85.
pub fn povey_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1) as f32).cos();
            hann.powf(0.85)
        })
        .collect()
}

/// Kaldi-style fbank frontend (upstream `xvector.extract_feature` via
/// `torchaudio.compliance.kaldi.fbank`, defaults): 16 kHz, 25 ms window
/// (400 samples), 10 ms shift (160), 80 mel bins, preemphasis 0.97,
/// DC removal, Povey window, 512-point FFT (`round_to_power_of_two`),
/// log mel energies. Returns frames × 80; frames follow `snip_edges`
/// (`1 + (len − 400) / 160`, 0 when shorter than one frame).
///
/// Fidelity caveat: torchaudio is not installed in this environment, so
/// the frontend is implemented from the documented Kaldi defaults and
/// has NOT been numerically checked against torchaudio. The two
/// judgement calls are (a) DC removal is applied to the whole signal
/// before framing, and (b) the log floor is `ln(max(e, 1e-10))`. The
/// network below it is exact per `xvector.py`.
pub fn fbank_80(signal_16k: &[f32]) -> Vec<Vec<f32>> {
    let n = signal_16k.len();
    if n < 400 {
        return Vec::new();
    }
    // DC removal (whole-signal mean) + preemphasis 0.97.
    let mean = signal_16k.iter().sum::<f32>() / n as f32;
    let mut y = Vec::with_capacity(n);
    let mut prev = 0.0f32;
    for (i, &s) in signal_16k.iter().enumerate() {
        let v = s - mean;
        let p = if i == 0 { v } else { v - 0.97 * prev };
        prev = v;
        y.push(p);
    }
    let win = povey_window(400);
    let fb = mel_filterbank(16_000, 512, 80, 20.0, 8000.0);
    let n_frames = (n - 400) / 160 + 1;
    let mut feats = Vec::with_capacity(n_frames);
    let mut buf = vec![C32::new(0.0, 0.0); 512];
    for f in 0..n_frames {
        let start = f * 160;
        for i in 0..512 {
            let s = if i < 400 { y[start + i] * win[i] } else { 0.0 };
            buf[i] = C32::new(s, 0.0);
        }
        let spec = dft(&buf);
        let mut row = Vec::with_capacity(80);
        for fb_row in fb.iter().take(80) {
            let mut e = 0.0f32;
            for k in 0..257 {
                let p = spec[k].re * spec[k].re + spec[k].im * spec[k].im;
                e += p * fb_row[k];
            }
            row.push(e.max(1e-10).ln());
        }
        feats.push(row);
    }
    feats
}

/// CAMPPlus speaker embedding (upstream `models/s3gen/xvector.py`).
///
/// - FCM head: `[B, 80, T]` → `[B, 320, T/4]`.
/// - TDNN(320→128, k5, stride 2), then 3 `CAMDenseTDNNBlock`s
///   (12 layers k3 d1 / 24 layers k3 d2 / 16 layers k3 d2, growth 32,
///   bn 128) with `TransitLayer` halving channels after each block
///   (128→512→256→1024→512→1024→512).
/// - `out_nonlinear` (BN+ReLU, 512) → StatsPool (mean+std) → DenseLayer
///   (1024→192, BN affine=False) → **192-d** embedding.
///
/// ## WEIGHT KEYS (verified vs the live `s3gen.safetensors` header,
/// 2026-12-01; 937 `speaker_encoder.*` tensors, all F32)
/// - `speaker_encoder.head.{conv1.weight [32,1,3,3], bn1.*, layer1.{0,1}.*
///   , layer2.{0,1}.*, conv2.weight [32,32,3,3], bn2.*}`; each
///   `layerN.M.{conv1,conv2,bn1,bn2}.weight…​`, plus `shortcut.0.weight
///   [32,32,1,1]` + `shortcut.1.*` on the stride-2 blocks (`.0` only).
///   BN keys: `{weight, bias, running_mean, running_var}` (+ an I64
///   `num_batches_tracked` we ignore).
/// - `speaker_encoder.xvector.tdnn.{linear.weight [128,320,5],
///   nonlinear.batchnorm.*}`.
/// - `speaker_encoder.xvector.block{1,2,3}.tdnnd{1..12|24|16}.{
///   nonlinear1.batchnorm.*, linear1.weight [128,in,1],
///   nonlinear2.batchnorm.*, cam_layer.{linear_local.weight [32,128,3],
///   linear1.{weight [64,128,1], bias}, linear2.{weight [32,64,1], bias}}}`.
/// - `speaker_encoder.xvector.transit{1,2,3}.{nonlinear.batchnorm.*,
///   linear.weight [256,512,1]|[512,1024,1]|[512,1024,1]}` (no bias).
/// - `speaker_encoder.xvector.out_nonlinear.batchnorm.* [512]`.
/// - `speaker_encoder.xvector.dense.{linear.weight [192,1024,1],
///   nonlinear.batchnorm.{running_mean, running_var}}` (affine=False:
///   no weight/bias keys).
#[derive(Debug, Clone)]
pub struct CampPlus {
    pub head: Fcm,
    pub tdnn: TdnnLayer,
    pub blocks: Vec<CamDenseTdnnBlock>,
    pub transits: Vec<TransitLayer>,
    pub out_norm: BatchNorm,
    pub dense_linear: Conv1d,
    pub dense_norm: BatchNorm,
}

impl CampPlus {
    pub fn zeros() -> Self {
        Self {
            head: Fcm::zeros(),
            tdnn: TdnnLayer::zeros(320, 128, 5, 2, 2, 1),
            blocks: vec![
                CamDenseTdnnBlock::zeros(12, 128, 32, 128, 3, 1),
                CamDenseTdnnBlock::zeros(24, 256, 32, 128, 3, 2),
                CamDenseTdnnBlock::zeros(16, 512, 32, 128, 3, 2),
            ],
            transits: vec![
                TransitLayer::zeros(512, 256),
                TransitLayer::zeros(1024, 512),
                TransitLayer::zeros(1024, 512),
            ],
            out_norm: BatchNorm::zeros(512, true),
            dense_linear: Conv1d::zeros(1024, 192, 1, 1, 0, 1),
            dense_norm: BatchNorm::zeros(192, false),
        }
    }

    pub fn random(seed: u64) -> Self {
        Self {
            head: Fcm::random(seed),
            tdnn: TdnnLayer::random(320, 128, 5, 2, 2, 1, seed + 100),
            blocks: vec![
                CamDenseTdnnBlock::random(12, 128, 32, 128, 3, 1, seed + 200),
                CamDenseTdnnBlock::random(24, 256, 32, 128, 3, 2, seed + 300),
                CamDenseTdnnBlock::random(16, 512, 32, 128, 3, 2, seed + 400),
            ],
            transits: vec![
                TransitLayer::random(512, 256, seed + 500),
                TransitLayer::random(1024, 512, seed + 510),
                TransitLayer::random(1024, 512, seed + 520),
            ],
            out_norm: BatchNorm::random(512, true, seed + 600),
            dense_linear: Conv1d::random(1024, 192, 1, 1, 0, 1, seed + 700),
            dense_norm: BatchNorm::random(192, false, seed + 710),
        }
    }

    /// Load `speaker_encoder.*` from a `s3gen.safetensors` mmap. Fails
    /// with the full missing-key list when any required tensor is absent.
    pub fn from_weights(w: &MmapWeights) -> Result<Self> {
        Self::from_weights_prefix(w, "speaker_encoder")
    }

    pub fn from_weights_prefix(w: &MmapWeights, prefix: &str) -> Result<Self> {
        let mut missing: Vec<String> = Vec::new();
        let head = Fcm::from_weights(w, &format!("{prefix}.head"), &mut missing)?;
        let tdnn = TdnnLayer::from_weights(
            w,
            &format!("{prefix}.xvector.tdnn"),
            320,
            128,
            5,
            2,
            2,
            1,
            &mut missing,
        )?;
        let mut blocks = Vec::new();
        let mut transits = Vec::new();
        for (i, (num_layers, in_ch, dilation)) in
            [(12usize, 128usize, 1usize), (24, 256, 2), (16, 512, 2)]
                .into_iter()
                .enumerate()
        {
            blocks.push(CamDenseTdnnBlock::from_weights(
                w,
                &format!("{prefix}.xvector.block{}", i + 1),
                num_layers,
                in_ch,
                32,
                128,
                3,
                dilation,
                &mut missing,
            )?);
            let transit_in = in_ch + num_layers * 32;
            let transit_out = transit_in / 2;
            transits.push(TransitLayer::from_weights(
                w,
                &format!("{prefix}.xvector.transit{}", i + 1),
                transit_in,
                transit_out,
                &mut missing,
            )?);
        }
        let out_norm = load_bn(
            w,
            &format!("{prefix}.xvector.out_nonlinear.batchnorm"),
            512,
            true,
            &mut missing,
        )?;
        let dense_w = camp_req(
            w,
            &format!("{prefix}.xvector.dense.linear.weight"),
            &mut missing,
        )
        .unwrap_or_else(|| Tensor::zeros(vec![192, 1024, 1]));
        let dense_linear = Conv1d::new(dense_w, None, 1, 0, 1)?;
        let dense_norm = load_bn(
            w,
            &format!("{prefix}.xvector.dense.nonlinear.batchnorm"),
            192,
            false,
            &mut missing,
        )?;
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "speaker_encoder missing {} tensors: {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self {
            head,
            tdnn,
            blocks,
            transits,
            out_norm,
            dense_linear,
            dense_norm,
        })
    }

    /// Fbank features `[1, T, 80]` (mean-subtracted, as upstream
    /// `extract_feature` produces) → `[1, 192]` x-vector.
    pub fn forward(&self, feat: &Tensor) -> Result<Tensor> {
        if feat.ndim() != 3 || feat.shape[0] != 1 || feat.shape[2] != 80 {
            return Err(ChatterboxError::Shape(format!(
                "CampPlus needs [1, T, 80], got {:?}",
                feat.shape
            )));
        }
        let t = feat.shape[1];
        if t == 0 {
            return Err(ChatterboxError::Shape("CampPlus needs T >= 1".into()));
        }
        // Upstream: x.permute(0, 2, 1) — (B, T, F) → (B, F, T).
        let mut data = vec![0.0f32; 80 * t];
        for ti in 0..t {
            for f in 0..80 {
                data[f * t + ti] = feat.data[ti * 80 + f];
            }
        }
        let feat_bft = Tensor::new(vec![1, 80, t], data)?;
        let x = self.head.forward(&feat_bft)?;
        let mut x = self.tdnn.forward(&x)?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x)?;
            x = self.transits[i].forward(&x)?;
        }
        let x = relu(&self.out_norm.forward(&x)?);
        let stats = stats_pool(&x)?;
        // DenseLayer: [B, 1024] → Conv1d(1024→192, k1) → BN (affine=False).
        let stats3 = stats.reshape(vec![stats.shape[0], stats.shape[1], 1])?;
        let emb3 = self.dense_linear.forward(&stats3)?;
        let emb = emb3.reshape(vec![emb3.shape[0], emb3.shape[1]])?;
        self.dense_norm.forward(&emb)
    }

    /// Full path from 16 kHz audio (upstream `CAMPPlus.inference`):
    /// fbank → per-utterance mean subtraction → forward → `[192]`.
    pub fn embed_wav_16k(&self, wav: &[f32]) -> Result<Tensor> {
        let feats = fbank_80(wav);
        if feats.is_empty() {
            return Err(ChatterboxError::Shape(
                "CampPlus needs at least 25 ms of 16 kHz audio".into(),
            ));
        }
        let t = feats.len();
        let mut means = vec![0.0f32; 80];
        for m in 0..80 {
            means[m] = feats.iter().map(|r| r[m]).sum::<f32>() / t as f32;
        }
        let mut data = Vec::with_capacity(t * 80);
        for row in &feats {
            for m in 0..80 {
                data.push(row[m] - means[m]);
            }
        }
        let feat = Tensor::new(vec![1, t, 80], data)?;
        let emb = self.forward(&feat)?;
        emb.reshape(vec![192])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VoiceEncoderConfig;

    #[test]
    fn voice_encoder_zero_weights_shape() {
        let ve = VoiceEncoder::zeros(VoiceEncoderConfig::default());
        // 1 s of silence-ish mel: 100 frames × 40.
        let mel = vec![vec![0.01f32; 40]; 100];
        let emb = ve.embed_mel(&mel).unwrap();
        assert_eq!(emb.shape, vec![256]);
        // Zero weights → zero embedding (norm guard keeps zeros).
        assert!(emb.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn perceiver_shape() {
        let p = PerceiverResampler::zeros(1024, 32, 4);
        let prompt = Tensor::rand(vec![1, 150, 1024], 3, -0.1, 0.1);
        let out = p.forward(&prompt).unwrap();
        assert_eq!(out.shape, vec![1, 32, 1024]);
    }

    #[test]
    fn split_merge_roundtrip() {
        let x = Tensor::rand(vec![1, 5, 8], 9, -1.0, 1.0);
        let h = split_heads(&x, 2, 4).unwrap();
        let back = merge_heads(&h, 2, 4).unwrap();
        assert_eq!(x, back);
    }

    #[test]
    fn campplus_zero_weights_shape() {
        let c = CampPlus::zeros();
        let feat = Tensor::rand(vec![1, 100, 80], 3, -0.5, 0.5);
        let out = c.forward(&feat).unwrap();
        assert_eq!(out.shape, vec![1, 192]);
        assert!(out.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn campplus_random_shape_finite() {
        let c = CampPlus::random(7);
        let feat = Tensor::rand(vec![1, 100, 80], 8, -0.5, 0.5);
        let out = c.forward(&feat).unwrap();
        assert_eq!(out.shape, vec![1, 192]);
        assert!(out.data.iter().all(|&x| x.is_finite()), "no NaN/inf");
    }

    #[test]
    fn campplus_short_input_shape() {
        // 4 fbank frames: FCM 4→2→1, tdnn keeps 1, stats pool T=1 (std 0).
        let c = CampPlus::random(9);
        let feat = Tensor::rand(vec![1, 4, 80], 10, -0.5, 0.5);
        let out = c.forward(&feat).unwrap();
        assert_eq!(out.shape, vec![1, 192]);
        assert!(out.data.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn fbank_80_frame_count() {
        let sig: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let feats = fbank_80(&sig);
        // snip_edges: 1 + (16000 − 400) / 160 = 98 frames × 80 bins.
        assert_eq!(feats.len(), 98);
        assert!(feats.iter().all(|r| r.len() == 80));
        assert!(feats.iter().flatten().all(|&x| x.is_finite()));
        assert!(fbank_80(&sig[..100]).is_empty(), "shorter than one frame");
    }

    #[test]
    fn campplus_embed_wav_16k() {
        let c = CampPlus::random(11);
        let sig: Vec<f32> = (0..8000)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let emb = c.embed_wav_16k(&sig).unwrap();
        assert_eq!(emb.shape, vec![192]);
        assert!(emb.data.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn seg_pooling_block_means() {
        // T=250, seg 100: blocks [0..100), [100..200), [200..250) with
        // divisor 100 even for the partial last block.
        let mut data = vec![0.0f32; 250];
        for (i, d) in data.iter_mut().enumerate() {
            *d = i as f32;
        }
        let x = Tensor::new(vec![1, 1, 250], data).unwrap();
        let seg = seg_pooling(&x, 100).unwrap();
        // block 0 mean = (0+..+99)/100 = 49.5; block 2 = (200+..+249)/100 = 112.25.
        assert!((seg.data[0] - 49.5).abs() < 1e-4);
        assert!((seg.data[150] - 149.5).abs() < 1e-4);
        assert!((seg.data[249] - 112.25).abs() < 1e-4);
    }

    #[test]
    fn stats_pool_mean_std() {
        let x = Tensor::new(vec![1, 1, 4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let s = stats_pool(&x).unwrap();
        assert_eq!(s.shape, vec![1, 2]);
        assert!((s.data[0] - 2.5).abs() < 1e-6);
        // unbiased std: sqrt(((1.5²+0.5²+0.5²+1.5²)/3)) = sqrt(5/3).
        assert!((s.data[1] - (5.0f32 / 3.0).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn campplus_from_weights_missing_keys_errors() {
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-campplus");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.safetensors");
        let bytes: Vec<u8> = [1.0f32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = [(
            "x".to_string(),
            TensorView::new(Dtype::F32, vec![1], &bytes).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let r = CampPlus::from_weights(&w);
        assert!(r.is_err(), "missing speaker_encoder keys must fail loudly");
        std::fs::remove_file(&path).unwrap();
    }
}
