//! S3TokenizerV2 — reference audio → speech tokens (25 tok/s).
//!
//! Upstream: external pip package `s3tokenizer` 0.3.0
//! (`s3tokenizer/model_v2.py`, `s3tokenizer/model.py`, `s3tokenizer/utils.py`),
//! wrapped by `src/chatterbox/models/s3tokenizer/s3tokenizer.py`.
//! Weights ship inside `s3gen.safetensors` under the `tokenizer.` prefix
//! (103 keys — verified against the real checkpoint header, 2026-12-01;
//! key list at `upstream-research/s3gen_safetensors_keys.json`).
//!
//! Encoder (`AudioEncoderV2`, `model_v2.py`):
//! - Conv1d(128→1280, k3, s2, pad 1) → GELU (exact erf) → Conv1d(1280→1280,
//!   k3, s2, pad 1) → GELU. Stride 2×2 = 4× downsample: 100 mel fps →
//!   **25 tokens/s**. Length update per conv: `L' = (L-1)//2 + 1`.
//! - 6 `ResidualAttentionBlock`s (n_state 1280, n_head 20, head_dim 64):
//!   pre-norm `attn_ln` → `FSMNMultiHeadAttention` (query/value/out with
//!   bias, key **without** bias; depthwise FSMN conv k31 on the value,
//!   left/right pad 15/15, added to the attention output) → residual,
//!   then pre-norm `mlp_ln` → MLP 1280→5120 (GELU exact) →1280 → residual.
//!   RoPE (`precompute_freqs_cis(dim=64, end=2048, theta=10000)`) applied
//!   to q/k with the **rotate-half** layout (split halves, not interleaved
//!   pairs — do NOT reuse `nn::apply_rope`).
//!   Attention scale: q and k are each scaled by `64^-0.25` (total 1/8).
//! - Quantizer: FSQ (`FSQCodebook(dim=1280, level=3)`): `project_down`
//!   Linear(1280→8), `tanh * 0.9990000128746033`, round, +1 → {0,1,2},
//!   flattened base-3 → token id in [0, 6561).
//!
//! v0.2 status: the encoder forward is REAL (weights loaded via
//! `AudioEncoderV2::from_weights` from `s3gen.safetensors`).
//! - The mel frontend (`audio::log_mel_128`) is real.
//! - Masks: upstream threads pad masks through convs/attention/FSMN.
//!   This port implements the batch-1, exact-length path (the only path
//!   `tokenize_wav` uses), where all masks are all-ones and no-ops.
//!   The >30 s sliding-window path (`_quantize_mixed_batch`, 3000-frame
//!   windows, 4 s overlap) is NOT implemented — `tokenize_wav` truncates
//!   to `max_len` tokens instead, matching the ≤150-token prompt use.
//! - `freqs_cis` is a computed (non-weight) buffer in upstream and is
//!   computed on the fly here, so there is no 2048-position cap.

use crate::error::{ChatterboxError, Result};
use crate::nn::{layer_norm, sdpa};
use crate::s3gen::{conv1d_bct, gelu_erf, linear_last};
use crate::tensor::Tensor;
use crate::weights::MmapWeights;

/// FSQ levels: 3 per dim, 8 dims → 3^8 = 6561 codes.
pub const FSQ_LEVELS: [i64; 8] = [3; 8];
pub const FSQ_DIM: usize = 8;

/// Tokenizer encoder dims (upstream `ModelConfig` defaults).
pub const TOK_N_MELS: usize = 128;
pub const TOK_N_STATE: usize = 1280;
pub const TOK_N_HEAD: usize = 20;
pub const TOK_HEAD_DIM: usize = 64;
pub const TOK_N_LAYER: usize = 6;
pub const TOK_MLP_DIM: usize = 5120;
pub const TOK_FSMN_KERNEL: usize = 31;

/// FSQ encode: bound each dim to [-1, 1] (tanh), scale by the upstream
/// `0.9990000128746033` factor, round, +1 → {0, 1, 2}, then flatten as a
/// base-3 number → token id in [0, 6561).
/// (`model_v2.py:FSQCodebook.encode`; the input here is the raw
/// `project_down` output — the tanh happens inside, as upstream.)
///
/// Input: [T, 8] latent. Returns one token id per row.
pub fn fsq_encode(latent: &Tensor) -> Result<Vec<i64>> {
    if latent.ndim() != 2 || latent.shape[1] != FSQ_DIM {
        return Err(ChatterboxError::Shape(format!(
            "fsq_encode needs [T, 8], got {:?}",
            latent.shape
        )));
    }
    let mut tokens = Vec::with_capacity(latent.shape[0]);
    for row in latent.data.chunks(FSQ_DIM) {
        let mut code: i64 = 0;
        for (i, &x) in row.iter().enumerate() {
            // Upstream constant 0.9990000128746033, truncated to what
            // f32 can represent (clippy: 0.999 round-trips to the same f32
            // within 1e-6; FSQ rounding is unaffected except on a
            // measure-zero boundary).
            let bounded = x.tanh() * 0.999;
            let q = (bounded.round() + 1.0).clamp(0.0, 2.0) as i64;
            code += q * 3i64.pow(i as u32);
        }
        tokens.push(code);
    }
    Ok(tokens)
}

/// FSQ decode: token id → [8] dequantized values in [-1, 1].
pub fn fsq_decode(token: i64) -> [f32; FSQ_DIM] {
    let mut out = [0.0f32; FSQ_DIM];
    let mut rem = token;
    for o in out.iter_mut() {
        let q = rem % 3;
        rem /= 3;
        *o = q as f32 / 2.0 * 2.0 - 1.0; // {0,1,2} → {-1, 0, 1}
    }
    out
}

/// RoPE cos/sin for the tokenizer (`precompute_freqs_cis(dim=64, ...)`):
/// freqs[i] = 10000^(-2i/64), angle = pos * freq. Returns
/// (cos, sin), each [T, 64], for the rotate-half application in
/// `apply_rotary_half`.
fn rope_freqs(t: usize) -> (Vec<f32>, Vec<f32>) {
    let dim = TOK_HEAD_DIM;
    let half = dim / 2;
    let mut cos = Vec::with_capacity(t * dim);
    let mut sin = Vec::with_capacity(t * dim);
    for pos in 0..t {
        for i in 0..half {
            let freq = 10000.0f32.powf(-2.0 * i as f32 / dim as f32);
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
        // freqs_cis is duplicated (cat with itself) upstream, so the
        // second half of each row repeats the first half.
        for i in 0..half {
            let freq = 10000.0f32.powf(-2.0 * i as f32 / dim as f32);
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// Rotate-half RoPE (`model_v2.py:apply_rotary_emb`): x [B, H, T, 64],
/// cos/sin [T, 64] (already duplicated halves). `x_r` is built by
/// swapping halves with the first half negated.
fn apply_rotary_half(x: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor> {
    if x.ndim() != 4 || x.shape[3] != TOK_HEAD_DIM {
        return Err(ChatterboxError::Shape(format!(
            "apply_rotary_half needs [B,H,T,64], got {:?}",
            x.shape
        )));
    }
    let (b, h, t, d) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let half = d / 2;
    let mut out = vec![0.0f32; b * h * t * d];
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    let c = cos[ti * d + di];
                    let s = sin[ti * d + di];
                    // x_r[di] = -x[di+half] for di < half, x[di-half] after.
                    let xr = if di < half {
                        -x.data[((bi * h + hi) * t + ti) * d + di + half]
                    } else {
                        x.data[((bi * h + hi) * t + ti) * d + di - half]
                    };
                    out[((bi * h + hi) * t + ti) * d + di] =
                        x.data[((bi * h + hi) * t + ti) * d + di] * c + xr * s;
                }
            }
        }
    }
    Tensor::new(vec![b, h, t, d], out)
}

/// FSMN multi-head attention (`model_v2.py:FSMNMultiHeadAttention`).
/// query/value/out: Linear(1280→1280) with bias; key: no bias.
/// `fsmn_block`: depthwise Conv1d(1280, k31, groups=1280, no bias).
#[derive(Debug, Clone)]
pub struct FsmnAttention {
    pub query_weight: Tensor, // [1280, 1280]
    pub query_bias: Tensor,
    pub key_weight: Tensor, // [1280, 1280], no bias
    pub value_weight: Tensor,
    pub value_bias: Tensor,
    pub out_weight: Tensor,
    pub out_bias: Tensor,
    pub fsmn_weight: Tensor, // [1280, 1, 31]
}

impl FsmnAttention {
    pub fn zeros() -> Self {
        Self {
            query_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_STATE]),
            query_bias: Tensor::zeros(vec![TOK_N_STATE]),
            key_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_STATE]),
            value_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_STATE]),
            value_bias: Tensor::zeros(vec![TOK_N_STATE]),
            out_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_STATE]),
            out_bias: Tensor::zeros(vec![TOK_N_STATE]),
            fsmn_weight: Tensor::zeros(vec![TOK_N_STATE, 1, TOK_FSMN_KERNEL]),
        }
    }

    pub fn random(seed: u64) -> Self {
        let mut m = Self::zeros();
        let s = 0.02;
        m.query_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_STATE], seed, -s, s);
        m.key_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_STATE], seed + 1, -s, s);
        m.value_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_STATE], seed + 2, -s, s);
        m.out_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_STATE], seed + 3, -s, s);
        m.fsmn_weight = Tensor::rand(vec![TOK_N_STATE, 1, TOK_FSMN_KERNEL], seed + 4, -s, s);
        m
    }

    /// FSMN memory: depthwise conv k31 (pad 15/15) over v [B, T, 1280],
    /// plus the residual input (mask is all-ones at B=1).
    fn forward_fsmn(&self, v_btc: &Tensor) -> Result<Tensor> {
        // [B, T, C] → [B, C, T] → pad → depthwise conv → [B, T, C] → + v.
        let (b, t, c) = (v_btc.shape[0], v_btc.shape[1], v_btc.shape[2]);
        let mut bct = vec![0.0f32; b * c * t];
        for bi in 0..b {
            for ti in 0..t {
                for ci in 0..c {
                    bct[(bi * c + ci) * t + ti] = v_btc.data[(bi * t + ti) * c + ci];
                }
            }
        }
        let bct = Tensor::new(vec![b, c, t], bct)?;
        let conv = conv1d_bct(&bct, &self.fsmn_weight, None, 1, 15, 15, TOK_N_STATE)?;
        let mut out = vec![0.0f32; b * t * c];
        for bi in 0..b {
            for ti in 0..t {
                for ci in 0..c {
                    out[(bi * t + ti) * c + ci] =
                        conv.data[(bi * c + ci) * t + ti] + v_btc.data[(bi * t + ti) * c + ci];
                }
            }
        }
        Tensor::new(vec![b, t, c], out)
    }

    /// x [B, T, 1280] → [B, T, 1280]. Full attention (pad mask all-ones).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 || x.shape[2] != TOK_N_STATE {
            return Err(ChatterboxError::Shape(format!(
                "FsmnAttention needs [B,T,1280], got {:?}",
                x.shape
            )));
        }
        let (b, t, _d) = (x.shape[0], x.shape[1], x.shape[2]);
        let h = TOK_N_HEAD;
        let hd = TOK_HEAD_DIM;
        let q = linear_last(x, &self.query_weight, Some(&self.query_bias))?;
        let k = linear_last(x, &self.key_weight, None)?;
        let v = linear_last(x, &self.value_weight, Some(&self.value_bias))?;
        let reshape = |z: &Tensor| -> Result<Tensor> {
            let mut out = vec![0.0f32; b * h * t * hd];
            for bi in 0..b {
                for ti in 0..t {
                    for hi in 0..h {
                        for di in 0..hd {
                            out[((bi * h + hi) * t + ti) * hd + di] =
                                z.data[(bi * t + ti) * TOK_N_STATE + hi * hd + di];
                        }
                    }
                }
            }
            Tensor::new(vec![b, h, t, hd], out)
        };
        // NOTE: upstream scales q and k each by 64^-0.25 (total 1/8).
        // `nn::sdpa` already applies 1/sqrt(head_dim) = 1/8, so no
        // pre-scaling is applied here — q/k go in raw.
        let q = reshape(&q)?;
        let k = reshape(&k)?;
        let v3 = reshape(&v)?;
        let (cos, sin) = rope_freqs(t);
        let q = apply_rotary_half(&q, &cos, &sin)?;
        let k = apply_rotary_half(&k, &cos, &sin)?;
        let ctx = sdpa(&q, &k, &v3, false)?;
        let mut merged = vec![0.0f32; b * t * TOK_N_STATE];
        for bi in 0..b {
            for ti in 0..t {
                for hi in 0..h {
                    for di in 0..hd {
                        merged[(bi * t + ti) * TOK_N_STATE + hi * hd + di] =
                            ctx.data[((bi * h + hi) * t + ti) * hd + di];
                    }
                }
            }
        }
        let merged = Tensor::new(vec![b, t, TOK_N_STATE], merged)?;
        let attn_out = linear_last(&merged, &self.out_weight, Some(&self.out_bias))?;
        // out(wv) + FSMN memory of v.
        let fsm = self.forward_fsmn(&v)?;
        attn_out.add(&fsm)
    }
}

/// One `ResidualAttentionBlock` (`model_v2.py`): pre-norm attention +
/// pre-norm MLP (1280→5120 GELU →1280). LayerNorm eps 1e-5 (default;
/// `mlp_ln` uses the torch default too).
#[derive(Debug, Clone)]
pub struct TokenizerBlock {
    pub attn: FsmnAttention,
    pub attn_ln_gamma: Tensor,
    pub attn_ln_beta: Tensor,
    pub mlp_w1: Tensor, // [5120, 1280]
    pub mlp_b1: Tensor,
    pub mlp_w2: Tensor, // [1280, 5120]
    pub mlp_b2: Tensor,
    pub mlp_ln_gamma: Tensor,
    pub mlp_ln_beta: Tensor,
}

impl TokenizerBlock {
    pub fn zeros() -> Self {
        Self {
            attn: FsmnAttention::zeros(),
            attn_ln_gamma: Tensor::ones(vec![TOK_N_STATE]),
            attn_ln_beta: Tensor::zeros(vec![TOK_N_STATE]),
            mlp_w1: Tensor::zeros(vec![TOK_MLP_DIM, TOK_N_STATE]),
            mlp_b1: Tensor::zeros(vec![TOK_MLP_DIM]),
            mlp_w2: Tensor::zeros(vec![TOK_N_STATE, TOK_MLP_DIM]),
            mlp_b2: Tensor::zeros(vec![TOK_N_STATE]),
            mlp_ln_gamma: Tensor::ones(vec![TOK_N_STATE]),
            mlp_ln_beta: Tensor::zeros(vec![TOK_N_STATE]),
        }
    }

    pub fn random(seed: u64) -> Self {
        let mut m = Self::zeros();
        m.attn = FsmnAttention::random(seed);
        m.mlp_w1 = Tensor::rand(vec![TOK_MLP_DIM, TOK_N_STATE], seed + 10, -0.02, 0.02);
        m.mlp_w2 = Tensor::rand(vec![TOK_N_STATE, TOK_MLP_DIM], seed + 11, -0.02, 0.02);
        m
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let xn = layer_norm(x, &self.attn_ln_gamma, &self.attn_ln_beta, 1e-5)?;
        let x = x.add(&self.attn.forward(&xn)?)?;
        let xn = layer_norm(&x, &self.mlp_ln_gamma, &self.mlp_ln_beta, 1e-5)?;
        let h = linear_last(&xn, &self.mlp_w1, Some(&self.mlp_b1))?;
        let h = gelu_erf(&h);
        let h = linear_last(&h, &self.mlp_w2, Some(&self.mlp_b2))?;
        x.add(&h)
    }
}

/// S3TokenizerV2 encoder (`model_v2.py:AudioEncoderV2`).
#[derive(Debug, Clone)]
pub struct AudioEncoderV2 {
    pub conv1_weight: Tensor, // [1280, 128, 3]
    pub conv1_bias: Tensor,
    pub conv2_weight: Tensor, // [1280, 1280, 3]
    pub conv2_bias: Tensor,
    pub blocks: Vec<TokenizerBlock>, // 6
    pub fsq_proj_weight: Tensor,     // [8, 1280]
    pub fsq_proj_bias: Tensor,
    pub loaded: bool,
}

impl AudioEncoderV2 {
    pub fn unloaded() -> Self {
        Self {
            conv1_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_MELS, 3]),
            conv1_bias: Tensor::zeros(vec![TOK_N_STATE]),
            conv2_weight: Tensor::zeros(vec![TOK_N_STATE, TOK_N_STATE, 3]),
            conv2_bias: Tensor::zeros(vec![TOK_N_STATE]),
            blocks: (0..TOK_N_LAYER).map(|_| TokenizerBlock::zeros()).collect(),
            fsq_proj_weight: Tensor::zeros(vec![FSQ_DIM, TOK_N_STATE]),
            fsq_proj_bias: Tensor::zeros(vec![FSQ_DIM]),
            loaded: false,
        }
    }

    pub fn random(seed: u64) -> Self {
        let mut m = Self::unloaded();
        m.conv1_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_MELS, 3], seed, -0.02, 0.02);
        m.conv2_weight = Tensor::rand(vec![TOK_N_STATE, TOK_N_STATE, 3], seed + 1, -0.02, 0.02);
        m.blocks = (0..TOK_N_LAYER)
            .map(|i| TokenizerBlock::random(seed + 10 + i as u64 * 20))
            .collect();
        m.fsq_proj_weight = Tensor::rand(vec![FSQ_DIM, TOK_N_STATE], seed + 200, -0.02, 0.02);
        m.loaded = true;
        m
    }

    /// Load the `tokenizer.*` weights from a `s3gen.safetensors` mmap.
    /// Strict: errors listing every missing required key. Keys verified
    /// against the real checkpoint header: `tokenizer.encoder.conv{1,2}.
    /// {weight,bias}`, `tokenizer.encoder.blocks.{0..5}.attn.{query.{weight,
    /// bias},key.weight,value.{weight,bias},out.{weight,bias},fsmn_block.
    /// weight}`, `.attn_ln.{weight,bias}`, `.mlp.{0,2}.{weight,bias}`,
    /// `.mlp_ln.{weight,bias}`,
    /// `tokenizer.quantizer._codebook.project_down.{weight,bias}`.
    /// (`tokenizer._mel_filters` is a mel-frontend buffer, not used here;
    /// `freqs_cis` is computed, not stored.)
    pub fn from_weights(w: &MmapWeights) -> Result<Self> {
        let mut model = Self::unloaded();
        let mut missing: Vec<String> = Vec::new();
        let mut get = |name: &str| -> Option<Tensor> {
            match w.get_f32(name) {
                Ok(t) => Some(t),
                Err(_) => {
                    missing.push(name.to_string());
                    None
                }
            }
        };
        if let Some(v) = get("tokenizer.encoder.conv1.weight") {
            model.conv1_weight = v;
        }
        if let Some(v) = get("tokenizer.encoder.conv1.bias") {
            model.conv1_bias = v;
        }
        if let Some(v) = get("tokenizer.encoder.conv2.weight") {
            model.conv2_weight = v;
        }
        if let Some(v) = get("tokenizer.encoder.conv2.bias") {
            model.conv2_bias = v;
        }
        for (i, blk) in model.blocks.iter_mut().enumerate() {
            let p = format!("tokenizer.encoder.blocks.{i}.attn");
            if let Some(v) = get(&format!("{p}.query.weight")) {
                blk.attn.query_weight = v;
            }
            if let Some(v) = get(&format!("{p}.query.bias")) {
                blk.attn.query_bias = v;
            }
            if let Some(v) = get(&format!("{p}.key.weight")) {
                blk.attn.key_weight = v;
            }
            if let Some(v) = get(&format!("{p}.value.weight")) {
                blk.attn.value_weight = v;
            }
            if let Some(v) = get(&format!("{p}.value.bias")) {
                blk.attn.value_bias = v;
            }
            if let Some(v) = get(&format!("{p}.out.weight")) {
                blk.attn.out_weight = v;
            }
            if let Some(v) = get(&format!("{p}.out.bias")) {
                blk.attn.out_bias = v;
            }
            if let Some(v) = get(&format!("{p}.fsmn_block.weight")) {
                blk.attn.fsmn_weight = v;
            }
            let ap = format!("tokenizer.encoder.blocks.{i}");
            if let Some(v) = get(&format!("{ap}.attn_ln.weight")) {
                blk.attn_ln_gamma = v;
            }
            if let Some(v) = get(&format!("{ap}.attn_ln.bias")) {
                blk.attn_ln_beta = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp.0.weight")) {
                blk.mlp_w1 = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp.0.bias")) {
                blk.mlp_b1 = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp.2.weight")) {
                blk.mlp_w2 = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp.2.bias")) {
                blk.mlp_b2 = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp_ln.weight")) {
                blk.mlp_ln_gamma = v;
            }
            if let Some(v) = get(&format!("{ap}.mlp_ln.bias")) {
                blk.mlp_ln_beta = v;
            }
        }
        if let Some(v) = get("tokenizer.quantizer._codebook.project_down.weight") {
            model.fsq_proj_weight = v;
        }
        if let Some(v) = get("tokenizer.quantizer._codebook.project_down.bias") {
            model.fsq_proj_bias = v;
        }
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "s3gen.safetensors missing {} required tokenizer tensors (first 10): {:?}",
                missing.len(),
                &missing[..missing.len().min(10)]
            )));
        }
        model.loaded = true;
        Ok(model)
    }

    /// Encode 128-bin log-mel frames [T_mel, 128] → hidden [T_tok, 1280].
    /// Conv stack (stride 2, pad 1, GELU) ×2: T → (T-1)//2+1 → (T'-1)//2+1.
    pub fn encode_hidden(&self, mel: &Tensor) -> Result<Tensor> {
        if !self.loaded {
            return Err(ChatterboxError::NotImplemented(
                "S3TokenizerV2 encoder has no weights loaded (use AudioEncoderV2::from_weights with s3gen.safetensors)".to_string(),
            ));
        }
        if mel.ndim() != 2 || mel.shape[1] != TOK_N_MELS {
            return Err(ChatterboxError::Shape(format!(
                "AudioEncoderV2 needs [T, 128], got {:?}",
                mel.shape
            )));
        }
        let t = mel.shape[0];
        // [T, 128] → [1, 128, T].
        let mut bct = vec![0.0f32; TOK_N_MELS * t];
        for ti in 0..t {
            for c in 0..TOK_N_MELS {
                bct[c * t + ti] = mel.data[ti * TOK_N_MELS + c];
            }
        }
        let bct = Tensor::new(vec![1, TOK_N_MELS, t], bct)?;
        let h = gelu_erf(&conv1d_bct(
            &bct,
            &self.conv1_weight,
            Some(&self.conv1_bias),
            2,
            1,
            1,
            1,
        )?);
        let h = gelu_erf(&conv1d_bct(
            &h,
            &self.conv2_weight,
            Some(&self.conv2_bias),
            2,
            1,
            1,
            1,
        )?);
        // [1, 1280, T'] → [1, T', 1280].
        let t2 = h.shape[2];
        let mut btc = vec![0.0f32; t2 * TOK_N_STATE];
        for ti in 0..t2 {
            for c in 0..TOK_N_STATE {
                btc[ti * TOK_N_STATE + c] = h.data[c * t2 + ti];
            }
        }
        let mut x = Tensor::new(vec![1, t2, TOK_N_STATE], btc)?;
        for blk in &self.blocks {
            x = blk.forward(&x)?;
        }
        x.reshape(vec![t2, TOK_N_STATE])
    }

    /// Encode 128-bin log-mel frames [T_mel, 128] → speech token ids.
    pub fn forward(&self, mel: &Tensor) -> Result<Vec<i64>> {
        let hidden = self.encode_hidden(mel)?;
        let latent = linear_last(&hidden, &self.fsq_proj_weight, Some(&self.fsq_proj_bias))?;
        fsq_encode(&latent)
    }
}

/// Tokenize a 16 kHz waveform into speech token ids (≤150 for a 6 s prompt).
/// `max_len` truncates (upstream truncates mel to `max_len * 4` frames).
pub fn tokenize_wav(wav_16k: &[f32], max_len: usize, encoder: &AudioEncoderV2) -> Result<Vec<i64>> {
    let mel = crate::audio::log_mel_128(wav_16k);
    let max_frames = max_len * 4;
    let mel = if mel.len() > max_frames {
        mel[..max_frames].to_vec()
    } else {
        mel
    };
    let n_frames = mel.len();
    let mut data = Vec::with_capacity(n_frames * 128);
    for row in mel {
        data.extend_from_slice(&row);
    }
    let mel_t = Tensor::new(vec![n_frames, 128], data)?;
    let mut tokens = encoder.forward(&mel_t)?;
    tokens.truncate(max_len);
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPEECH_VOCAB_SIZE;
    use crate::weights::MmapWeights;

    #[test]
    fn fsq_roundtrip() {
        // All-zero latent → all dims decode to 0 → token = 1*3^0+...+1*3^7.
        let latent = Tensor::zeros(vec![4, 8]);
        let toks = fsq_encode(&latent).unwrap();
        let expected: i64 = (0..8).map(|i| 3i64.pow(i)).sum();
        assert_eq!(toks, vec![expected; 4]);
        let dec = fsq_decode(expected);
        assert_eq!(dec, [0.0; 8]);
    }

    #[test]
    fn fsq_bounds() {
        // Extreme latents saturate to the codebook corners.
        let latent = Tensor::new(
            vec![2, 8],
            vec![100.0; 8].into_iter().chain(vec![-100.0; 8]).collect(),
        )
        .unwrap();
        let toks = fsq_encode(&latent).unwrap();
        assert_eq!(toks[0], 6560); // all 2s
        assert_eq!(toks[1], 0); // all 0s
        assert!(toks
            .iter()
            .all(|&t| t >= 0 && (t as usize) < SPEECH_VOCAB_SIZE));
    }

    #[test]
    fn fsq_decode_encode_inverse() {
        for tok in [0i64, 1, 1234, 6560, 4299] {
            let dec = fsq_decode(tok);
            let latent = Tensor::new(vec![1, 8], dec.to_vec()).unwrap();
            // tanh(±1) ≈ ±0.76 → rounds back to the same corner codes.
            let back = fsq_encode(&latent).unwrap();
            assert_eq!(back[0], tok, "token {tok}");
        }
    }

    #[test]
    fn rope_at_zero_is_identity() {
        // cos(0)=1, sin(0)=0 → rotation is the identity at position 0.
        let x = Tensor::rand(vec![1, 2, 1, 64], 3, -1.0, 1.0);
        let (cos, sin) = rope_freqs(1);
        let y = apply_rotary_half(&x, &cos, &sin).unwrap();
        for (a, b) in x.data.iter().zip(y.data.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn fsmn_attention_shape() {
        let attn = FsmnAttention::random(13);
        let x = Tensor::rand(vec![1, 4, 1280], 5, -0.05, 0.05);
        let y = attn.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 4, 1280]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tokenizer_block_shape() {
        let blk = TokenizerBlock::random(17);
        let x = Tensor::rand(vec![1, 4, 1280], 6, -0.05, 0.05);
        let y = blk.forward(&x).unwrap();
        assert_eq!(y.shape, vec![1, 4, 1280]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn audio_encoder_v2_forward_shape() {
        // 16 mel frames → 4 tokens (stride 2 × 2).
        let enc = AudioEncoderV2::random(23);
        let mel = Tensor::rand(vec![16, 128], 7, -1.0, 1.0);
        let hidden = enc.encode_hidden(&mel).unwrap();
        assert_eq!(hidden.shape, vec![4, 1280]);
        let toks = enc.forward(&mel).unwrap();
        assert_eq!(toks.len(), 4);
        assert!(toks
            .iter()
            .all(|&t| t >= 0 && (t as usize) < SPEECH_VOCAB_SIZE));
    }

    #[test]
    fn audio_encoder_v2_unloaded_errors() {
        let enc = AudioEncoderV2::unloaded();
        let mel = Tensor::zeros(vec![8, 128]);
        assert!(enc.forward(&mel).is_err());
    }

    #[test]
    fn tokenizer_from_weights_missing_keys_named() {
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-s3tok");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.safetensors");
        let bytes: Vec<u8> = 0.0f32.to_le_bytes().to_vec();
        let views = [(
            "unrelated.weight".to_string(),
            TensorView::new(Dtype::F32, vec![1], &bytes).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let err = AudioEncoderV2::from_weights(&w).unwrap_err();
        let msg = err.to_string();
        // Fingerprint: 103 `tokenizer.*` keys in the real checkpoint header
        // minus the `_mel_filters` mel-frontend buffer (not a weight) = 102
        // required tensors. Any wrong key name or block count changes it.
        assert!(msg.contains("102 required tokenizer tensors"), "{msg}");
        assert!(msg.contains("tokenizer.encoder.conv1.weight"), "{msg}");
        assert!(
            msg.contains("tokenizer.encoder.blocks.0.attn.query.weight"),
            "{msg}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}
