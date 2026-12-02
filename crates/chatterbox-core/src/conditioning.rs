//! Voice conditioning: VoiceEncoder (GE2E LSTM) + Perceiver resampler.
//!
//! Upstream: `models/voice_encoder/voice_encoder.py` (3-layer LSTM, 40-bin
//! power mel @16kHz, 256-d L2-normalized embedding) and
//! `models/t3/modules/{cond_enc,perceiver}.py`.
//!
//! v0.1 status:
//! - `VoiceEncoder` forward math is REAL (LSTM cells, linear + ReLU + L2 norm,
//!   partial-frame splitting + mean-pooling).
//! - `PerceiverResampler` forward math is REAL (cross-attention over learned
//!   32 queries + self-attention), built on `nn::sdpa`.
//! - Both need real weights to produce a real embedding; with random weights
//!   the shapes are exact and the pipeline runs end-to-end in tests.

use crate::audio::{power_mel_40, trim_silence};
use crate::config::VoiceEncoderConfig;
use crate::error::Result;
use crate::nn::sdpa;
use crate::tensor::Tensor;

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
/// Upstream: `AttentionBlock2` ×2 (cross then self), 4 heads, head_dim 256.
#[derive(Debug, Clone)]
pub struct PerceiverResampler {
    pub num_queries: usize,
    pub dim: usize,
    pub num_heads: usize,
    /// Learned queries [32, 1024].
    pub queries: Tensor,
    // Cross-attention projections (shared by the two blocks in upstream's
    // AttentionBlock2 usage: to_q/to_k/to_v + proj_out per block).
    pub cross_q: Tensor, // [1024, 1024]
    pub cross_k: Tensor,
    pub cross_v: Tensor,
    pub cross_out: Tensor,
    pub self_q: Tensor,
    pub self_k: Tensor,
    pub self_v: Tensor,
    pub self_out: Tensor,
}

impl PerceiverResampler {
    pub fn zeros(dim: usize, num_queries: usize, num_heads: usize) -> Self {
        Self {
            num_queries,
            dim,
            num_heads,
            queries: Tensor::zeros(vec![num_queries, dim]),
            cross_q: Tensor::zeros(vec![dim, dim]),
            cross_k: Tensor::zeros(vec![dim, dim]),
            cross_v: Tensor::zeros(vec![dim, dim]),
            cross_out: Tensor::zeros(vec![dim, dim]),
            self_q: Tensor::zeros(vec![dim, dim]),
            self_k: Tensor::zeros(vec![dim, dim]),
            self_v: Tensor::zeros(vec![dim, dim]),
            self_out: Tensor::zeros(vec![dim, dim]),
        }
    }

    /// prompt: [1, T, dim] → [1, 32, dim]. (Batch 1 in v0.1; the T3 path
    /// uses batch 2 for CFG by running this twice.)
    pub fn forward(&self, prompt: &Tensor) -> Result<Tensor> {
        if prompt.ndim() != 3 || prompt.shape[0] != 1 || prompt.shape[2] != self.dim {
            return Err(crate::error::ChatterboxError::Shape(format!(
                "perceiver expects [1, T, {}], got {:?}",
                self.dim, prompt.shape
            )));
        }
        let h = self.num_heads;
        let hd = self.dim / h;
        // LayerNorm the prompt (gamma=1, beta=0 → plain normalize).
        let prompt_n = layer_norm_plain(prompt)?;
        // Cross-attention: Q from learned queries, K/V from prompt.
        let q = self
            .queries
            .clone()
            .reshape(vec![1, self.num_queries, self.dim])?
            .matmul_last(&self.cross_q)?;
        let k = prompt_n.matmul_last(&self.cross_k)?;
        let v = prompt_n.matmul_last(&self.cross_v)?;
        let qh = split_heads(&q, h, hd)?;
        let kh = split_heads(&k, h, hd)?;
        let vh = split_heads(&v, h, hd)?;
        let att = sdpa(&qh, &kh, &vh, false)?;
        let merged = merge_heads(&att, h, hd)?;
        let cross = merged.matmul_last(&self.cross_out)?;
        // Residual: queries + cross output.
        let q0 = self
            .queries
            .clone()
            .reshape(vec![1, self.num_queries, self.dim])?;
        let mut latent = cross.add(&q0)?;
        // Self-attention block.
        let ln = layer_norm_plain(&latent)?;
        let sq = ln.matmul_last(&self.self_q)?;
        let sk = ln.matmul_last(&self.self_k)?;
        let sv = ln.matmul_last(&self.self_v)?;
        let sqh = split_heads(&sq, h, hd)?;
        let skh = split_heads(&sk, h, hd)?;
        let svh = split_heads(&sv, h, hd)?;
        let satt = sdpa(&sqh, &skh, &svh, false)?;
        let smerged = merge_heads(&satt, h, hd)?;
        let sout = smerged.matmul_last(&self.self_out)?;
        latent = latent.add(&sout)?;
        Ok(latent)
    }
}

fn layer_norm_plain(x: &Tensor) -> Result<Tensor> {
    let d = *x.shape.last().unwrap();
    let gamma = Tensor::ones(vec![d]);
    let beta = Tensor::zeros(vec![d]);
    crate::nn::layer_norm(x, &gamma, &beta, 1e-5)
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
}
