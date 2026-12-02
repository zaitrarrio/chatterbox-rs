//! Neural-network building blocks over [`Tensor`].
//!
//! All blocks are backend-agnostic host math (CPU). The GPU backends
//! (`backend.rs`) accelerate the same ops; the *shapes and semantics* here
//! are the reference every backend is checked against (the fastwan
//! "`check` every kernel vs the CPU reference" discipline — see REUSE.md).

use crate::config::{LlamaConfig, RopeScaling};
use crate::error::{ChatterboxError, Result};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Linear / Embedding
// ---------------------------------------------------------------------------

/// Dense layer: y = x @ W^T (+ b). W is [out, in] (PyTorch layout).
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor,       // [out, in]
    pub bias: Option<Tensor>, // [out]
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        if weight.ndim() != 2 {
            return Err(ChatterboxError::Shape(format!(
                "Linear weight must be 2-D, got {:?}",
                weight.shape
            )));
        }
        Ok(Self {
            out_features: weight.shape[0],
            in_features: weight.shape[1],
            weight,
            bias,
        })
    }

    pub fn zeros(in_features: usize, out_features: usize, bias: bool) -> Self {
        Self {
            weight: Tensor::zeros(vec![out_features, in_features]),
            bias: if bias {
                Some(Tensor::zeros(vec![out_features]))
            } else {
                None
            },
            in_features,
            out_features,
        }
    }

    /// Forward for 2-D input [n, in] → [n, out].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 2 || x.shape[1] != self.in_features {
            return Err(ChatterboxError::Shape(format!(
                "Linear {:?} x in {}",
                x.shape, self.in_features
            )));
        }
        let y = x.matmul(&self.weight.transpose2d()?)?;
        match &self.bias {
            Some(b) => y.add_row_bias(b),
            None => Ok(y),
        }
    }
}

/// Token embedding: gather rows by id. Input ids are a 2-D int tensor
/// represented as f32-cast i64s in a plain Vec (see `Embedding::forward_ids`).
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Tensor, // [vocab, dim]
}

impl Embedding {
    pub fn new(weight: Tensor) -> Result<Self> {
        if weight.ndim() != 2 {
            return Err(ChatterboxError::Shape(format!(
                "Embedding weight must be 2-D, got {:?}",
                weight.shape
            )));
        }
        Ok(Self { weight })
    }

    pub fn vocab_size(&self) -> usize {
        self.weight.shape[0]
    }
    pub fn dim(&self) -> usize {
        self.weight.shape[1]
    }

    /// ids: [batch, seq] → [batch, seq, dim].
    pub fn forward_ids(&self, ids: &[Vec<i64>]) -> Result<Tensor> {
        let (b, t) = (ids.len(), ids.first().map(|r| r.len()).unwrap_or(0));
        let d = self.dim();
        let mut data = Vec::with_capacity(b * t * d);
        for row in ids {
            if row.len() != t {
                return Err(ChatterboxError::Shape("ragged token ids".into()));
            }
            for &id in row {
                if id < 0 || id as usize >= self.vocab_size() {
                    return Err(ChatterboxError::Shape(format!(
                        "token id {id} out of vocab {}",
                        self.vocab_size()
                    )));
                }
                let off = id as usize * d;
                data.extend_from_slice(&self.weight.data[off..off + d]);
            }
        }
        Tensor::new(vec![b, t, d], data)
    }
}

// ---------------------------------------------------------------------------
// Norms
// ---------------------------------------------------------------------------

/// RMSNorm: x / sqrt(mean(x²) + eps) * gamma. gamma is [dim].
pub fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
    if x.ndim() < 1 || gamma.shape != vec![*x.shape.last().unwrap()] {
        return Err(ChatterboxError::Shape(format!(
            "rms_norm {:?} gamma {:?}",
            x.shape, gamma.shape
        )));
    }
    let d = *x.shape.last().unwrap();
    let mut out = x.data.clone();
    for row in out.chunks_mut(d) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps as f32).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v = *v * inv * gamma.data[i];
        }
    }
    Ok(Tensor {
        shape: x.shape.clone(),
        data: out,
    })
}

/// LayerNorm: (x - mean) / sqrt(var + eps) * gamma + beta.
pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> Result<Tensor> {
    if x.ndim() < 1 || gamma.shape != vec![*x.shape.last().unwrap()] || beta.shape != gamma.shape {
        return Err(ChatterboxError::Shape(format!(
            "layer_norm {:?} gamma {:?} beta {:?}",
            x.shape, gamma.shape, beta.shape
        )));
    }
    let d = *x.shape.last().unwrap();
    let mut out = x.data.clone();
    for row in out.chunks_mut(d) {
        let mean: f32 = row.iter().sum::<f32>() / d as f32;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps as f32).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * gamma.data[i] + beta.data[i];
        }
    }
    Ok(Tensor {
        shape: x.shape.clone(),
        data: out,
    })
}

// ---------------------------------------------------------------------------
// RoPE (llama3 scaling)
// ---------------------------------------------------------------------------

/// RoPE frequencies with llama3 scaling (upstream Llama config:
/// rope_theta=500000, factor 8, low_freq_factor 1, high_freq_factor 4,
/// original_max_position_embeddings 8192).
///
/// For a wavelength λ, HF llama3 scaling uses
/// `factor = low + (high - low) * clamp((λ - low_wavelen) / (high_wavelen - low_wavelen), 0, 1)`
/// where `low_wavelen = original_max / low_freq_factor`,
/// `high_wavelen = original_max / high_freq_factor`, and the effective
/// base becomes `theta / factor` per frequency band.
pub fn rope_freqs_llama3(
    dim: usize,
    positions: &[usize],
    cfg: &LlamaConfig,
) -> (Vec<f32>, Vec<f32>) {
    let RopeScaling {
        factor,
        low_freq_factor,
        high_freq_factor,
        original_max_position_embeddings,
        ..
    } = &cfg.rope_scaling;
    let low_wavelen = *original_max_position_embeddings as f32 / *low_freq_factor as f32;
    let high_wavelen = *original_max_position_embeddings as f32 / *high_freq_factor as f32;
    let half = dim / 2;
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for &pos in positions {
        for i in 0..half {
            let theta_i = cfg.rope_theta as f32;
            let freq = 1.0 / theta_i.powf(2.0 * i as f32 / dim as f32);
            let wavelen = 2.0 * std::f32::consts::PI / freq;
            // llama3 per-band scaling factor.
            let f = if wavelen < low_wavelen {
                1.0
            } else if wavelen > high_wavelen {
                *factor as f32
            } else {
                let smooth = (wavelen - low_wavelen) / (high_wavelen - low_wavelen);
                (*low_freq_factor as f32)
                    + ((*high_freq_factor as f32) - (*low_freq_factor as f32)) * smooth
            };
            let angle = pos as f32 * freq / f;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// Apply RoPE to q/k of shape [batch, heads, seq, head_dim] (interleaved
/// complex-pair layout: pairs (2i, 2i+1)). `cos`/`sin` are [seq, head_dim/2].
pub fn apply_rope(x: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(ChatterboxError::Shape(format!(
            "apply_rope needs 4-D [b,h,t,d], got {:?}",
            x.shape
        )));
    }
    let (b, h, t, d) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let half = d / 2;
    if cos.len() != t * half || sin.len() != t * half {
        return Err(ChatterboxError::Shape(
            "rope cos/sin length mismatch".into(),
        ));
    }
    let mut out = x.data.clone();
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                let base = ((bi * h + hi) * t + ti) * d;
                for i in 0..half {
                    let c = cos[ti * half + i];
                    let s = sin[ti * half + i];
                    let x0 = x.data[base + 2 * i];
                    let x1 = x.data[base + 2 * i + 1];
                    out[base + 2 * i] = x0 * c - x1 * s;
                    out[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
    Ok(Tensor {
        shape: x.shape.clone(),
        data: out,
    })
}

// ---------------------------------------------------------------------------
// Attention with KV cache
// ---------------------------------------------------------------------------

/// Per-layer KV cache for autoregressive decoding: stores K/V per head as
/// [batch, heads, seq_so_far, head_dim] flat rows appended in time order.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub seq_len: usize,
    pub batch: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl KvCache {
    pub fn new(batch: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            seq_len: 0,
            batch,
            num_heads,
            head_dim,
        }
    }

    /// Append one step of K/V: both [batch, heads, head_dim] flattened.
    pub fn append(&mut self, k_step: &[f32], v_step: &[f32]) {
        debug_assert_eq!(k_step.len(), self.batch * self.num_heads * self.head_dim);
        debug_assert_eq!(v_step.len(), self.batch * self.num_heads * self.head_dim);
        self.k.extend_from_slice(k_step);
        self.v.extend_from_slice(v_step);
        self.seq_len += 1;
    }

    /// K as [batch, heads, seq, head_dim] tensor (row-major).
    ///
    /// Storage layout is per-step appends: `[seq, batch, heads, head_dim]`
    /// (each `append` pushes one step's `[batch, heads, head_dim]` block),
    /// so this transposes time and head axes. (A naive `Tensor` view of
    /// the stored bytes as `[batch, heads, seq, head_dim]` would swap
    /// time and head — tokens would attend to the wrong heads' keys at
    /// the wrong positions, and the causal mask would leak future tokens.
    /// Found 2026-12-02 by the GPT-2 prefill/step equivalence test:
    /// layer-0 outputs for tokens 0..3 differed between a 5-token and a
    /// 4-token prefill.)
    pub fn k_tensor(&self) -> Tensor {
        self.transpose_time_head(&self.k)
    }

    pub fn v_tensor(&self) -> Tensor {
        self.transpose_time_head(&self.v)
    }

    /// Stored `[seq, batch, heads, head_dim]` → `[batch, heads, seq, head_dim]`.
    fn transpose_time_head(&self, data: &[f32]) -> Tensor {
        let (b, h, t, d) = (self.batch, self.num_heads, self.seq_len, self.head_dim);
        let mut out = vec![0.0f32; b * h * t * d];
        for ti in 0..t {
            for bi in 0..b {
                for hi in 0..h {
                    for di in 0..d {
                        out[((bi * h + hi) * t + ti) * d + di] =
                            data[((ti * b + bi) * h + hi) * d + di];
                    }
                }
            }
        }
        Tensor {
            shape: vec![b, h, t, d],
            data: out,
        }
    }
}

/// Scaled dot-product attention with an optional causal mask.
/// q, k, v: [batch, heads, seq_q, head_dim] / [batch, heads, seq_kv, head_dim].
/// Returns [batch, heads, seq_q, head_dim].
pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
        return Err(ChatterboxError::Shape("sdpa needs 4-D q/k/v".into()));
    }
    let (b, h, tq, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
    let tkv = k.shape[2];
    if k.shape != [b, h, tkv, d] || v.shape != [b, h, tkv, d] {
        return Err(ChatterboxError::Shape(format!(
            "sdpa k {:?} v {:?} vs q {:?}",
            k.shape, v.shape, q.shape
        )));
    }
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; b * h * tq * d];
    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..tq {
                // scores over kv positions
                let mut scores = vec![f32::NEG_INFINITY; tkv];
                let mut smax = f32::NEG_INFINITY;
                for (ki, s_out) in scores.iter_mut().enumerate() {
                    if causal && ki > qi {
                        continue;
                    }
                    let mut s = 0.0f32;
                    for di in 0..d {
                        s += q.data[((bi * h + hi) * tq + qi) * d + di]
                            * k.data[((bi * h + hi) * tkv + ki) * d + di];
                    }
                    s *= scale;
                    *s_out = s;
                    smax = smax.max(s);
                }
                let mut denom = 0.0f32;
                let mut probs = vec![0.0f32; tkv];
                for (ki, p) in probs.iter_mut().enumerate() {
                    if scores[ki] != f32::NEG_INFINITY {
                        *p = (scores[ki] - smax).exp();
                        denom += *p;
                    }
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for di in 0..d {
                    let mut acc = 0.0f32;
                    for (ki, p) in probs.iter().enumerate() {
                        acc += p * inv * v.data[((bi * h + hi) * tkv + ki) * d + di];
                    }
                    out[((bi * h + hi) * tq + qi) * d + di] = acc;
                }
            }
        }
    }
    Ok(Tensor {
        shape: vec![b, h, tq, d],
        data: out,
    })
}

/// SwiGLU MLP: silu(x @ W_gate) * (x @ W_up) @ W_down.
/// Works on any leading dims (uses `matmul_last`); weights are [out, in].
pub fn swiglu_mlp(x: &Tensor, gate: &Linear, up: &Linear, down: &Linear) -> Result<Tensor> {
    let g = x.matmul_last(&gate.weight.transpose2d()?)?.silu();
    let u = x.matmul_last(&up.weight.transpose2d()?)?;
    let h = g.mul(&u)?;
    h.matmul_last(&down.weight.transpose2d()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LlamaConfig;

    #[test]
    fn linear_forward_shape() {
        let lin = Linear::zeros(8, 4, true);
        let x = Tensor::ones(vec![3, 8]);
        assert_eq!(lin.forward(&x).unwrap().shape, vec![3, 4]);
    }

    #[test]
    fn embedding_gather() {
        let w = Tensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let emb = Embedding::new(w).unwrap();
        let out = emb.forward_ids(&[vec![0, 2], vec![1, 1]]).unwrap();
        assert_eq!(out.shape, vec![2, 2, 2]);
        assert_eq!(out.data[0..2], [1.0, 2.0]);
        assert_eq!(out.data[2..4], [5.0, 6.0]);
    }

    #[test]
    fn rms_norm_unit_scale() {
        let x = Tensor::new(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let g = Tensor::ones(vec![4]);
        let y = rms_norm(&x, &g, 1e-5).unwrap();
        let ms: f32 = y.data.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-4, "ms {ms}");
    }

    #[test]
    fn rope_identity_at_zero() {
        let cfg = LlamaConfig::default();
        let (cos, sin) = rope_freqs_llama3(64, &[0], &cfg);
        assert_eq!(cos.len(), 32);
        assert!(cos.iter().all(|&c| (c - 1.0).abs() < 1e-6));
        assert!(sin.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn sdpa_uniform_attention() {
        // q·k = 0 everywhere → uniform weights → output = mean of v rows.
        let q = Tensor::zeros(vec![1, 1, 1, 4]);
        let k = Tensor::zeros(vec![1, 1, 2, 4]);
        let v = Tensor::new(
            vec![1, 1, 2, 4],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        let out = sdpa(&q, &k, &v, false).unwrap();
        assert_eq!(out.data, vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn kv_cache_append() {
        let mut cache = KvCache::new(1, 2, 4);
        cache.append(&[1.0; 8], &[2.0; 8]);
        cache.append(&[3.0; 8], &[4.0; 8]);
        assert_eq!(cache.seq_len, 2);
        assert_eq!(cache.k_tensor().shape, vec![1, 2, 2, 4]);
    }
}
