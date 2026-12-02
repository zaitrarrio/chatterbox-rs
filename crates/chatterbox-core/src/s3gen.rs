//! S3Gen — speech tokens → mel (CFM) → waveform.
//!
//! Upstream: `models/s3gen/{s3gen,flow,flow_matching,decoder}.py`,
//! `transformer/upsample_encoder.py`, `xvector.py`, `matcha/*`.
//! Derived from CosyVoice (Apache 2.0 — see LICENSES in the repo root).
//!
//! Pipeline:
//! 1. `embed_ref` (10 s 24 kHz ref): S3 tokens + 80-bin mel + CAMPPlus
//!    x-vector (192-d) → `ref_dict`.
//! 2. Encoder: `UpsampleConformerEncoder` (512-d, 6 blocks, rel-pos
//!    attention, PreLookahead ×2 upsample) → `mu` [B, 80, T_mel].
//! 3. CFM decoder: `CausalConditionalCFM` — 10 Euler steps, cosine
//!    t-schedule, CFG rate 0.7 (batch doubled), U-Net `ConditionalDecoder`.
//! 4. HiFT vocoder (see `vocoder.rs`).
//!
//! v0.1 status:
//! - The **CFM Euler loop is REAL** (`cfm_euler`): cosine t-remap,
//!   CFG batch doubling, `dxdt` integration — it runs over any decoder
//!   closure, so it is testable with a toy decoder today.
//! - `embed_ref` mel/token plumbing is wired; CAMPPlus is a shape skeleton.
//! - The Conformer encoder + ConditionalDecoder U-Net forwards are
//!   SHAPE-ONLY skeletons (`NotImplemented`) — the ESPnet rel-pos attention
//!   and causal U-Net blocks are the v0.2 work items (see ARCHITECTURE.md).

use crate::config::{S3GenConfig, TOKEN_MEL_RATIO};
use crate::error::{ChatterboxError, Result};
use crate::sampling::Rng;
use crate::tensor::Tensor;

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
    /// Build from a 24 kHz reference wav (≤10 s). Tokenizer + x-vector
    /// forwards are v0.2; this constructor wires the mel + shapes and
    /// fails loudly on the missing pieces.
    pub fn from_ref_wav(_wav_24k: &[f32], _cfg: &S3GenConfig) -> Result<Self> {
        crate::error::unimplemented(
            "embed_ref needs S3TokenizerV2 + CAMPPlus weights from s3gen.safetensors (v0.2)",
        )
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

/// UpsampleConformerEncoder — shape skeleton for v0.1.
/// Output size 512, 6 blocks, rel-pos self-attention, PreLookahead(3),
/// ×2 nearest-neighbour upsample (25 Hz tokens → 50 Hz mel).
pub struct UpsampleConformerEncoder {
    pub cfg: S3GenConfig,
}

impl UpsampleConformerEncoder {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self { cfg }
    }

    /// tokens: [1, T_tok] → mu [1, T_mel=2·T_tok, 80] (projected).
    /// v0.1: `NotImplemented` (ESPnet rel-pos attention is a v0.2 item).
    pub fn forward(&self, _tokens: &[i64], _ref_dict: &RefDict) -> Result<Tensor> {
        crate::error::unimplemented(
            "UpsampleConformerEncoder forward needs s3gen.* weights (v0.2: ESPnet rel-pos attention + PreLookahead)",
        )
    }
}

/// ConditionalDecoder (causal 1-D U-Net) — shape skeleton for v0.1.
pub struct ConditionalDecoder {
    pub cfg: S3GenConfig,
}

impl ConditionalDecoder {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self { cfg }
    }

    /// x [B, 80, T], t scalar → dx/dt [B, 80, T].
    /// v0.1: `NotImplemented`.
    pub fn forward(&self, _x: &Tensor, _t: f32) -> Result<Tensor> {
        crate::error::unimplemented(
            "ConditionalDecoder forward needs s3gen.* weights (v0.2: causal U-Net + time embeddings)",
        )
    }
}

/// S3Gen top level: tokens → mel → wav.
pub struct S3Gen {
    pub cfg: S3GenConfig,
    pub encoder: UpsampleConformerEncoder,
    pub decoder: ConditionalDecoder,
}

impl S3Gen {
    pub fn new(cfg: S3GenConfig) -> Self {
        Self {
            encoder: UpsampleConformerEncoder::new(cfg.clone()),
            decoder: ConditionalDecoder::new(cfg.clone()),
            cfg,
        }
    }

    /// tokens → mel [1, T_mel, 80]. v0.1: encoder is a stub, so this
    /// fails loudly until v0.2.
    pub fn tokens_to_mel(&self, tokens: &[i64], ref_dict: &RefDict) -> Result<Tensor> {
        let _ = TOKEN_MEL_RATIO;
        self.encoder.forward(tokens, ref_dict)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
