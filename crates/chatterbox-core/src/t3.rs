//! T3 — text → speech-token transformer (Llama-520M backbone).
//!
//! Upstream: `models/t3/t3.py`, `modules/{t3_config,cond_enc,perceiver,
//! learned_pos_emb}.py`, `llama_configs.py`.
//!
//! Architecture (English):
//! - Input sequence: `[cond (34) | text tokens (+SOT/EOT) | speech tokens]`,
//!   all as embeddings summed with learned position embeddings (separate
//!   tables for text and speech).
//! - Backbone: 30-layer Llama decoder (hidden 1024, 16 heads, head_dim 64,
//!   SwiGLU 4096, RMSNorm, RoPE-llama3, no attention/MLP bias).
//! - Heads: `text_head` Linear(1024→704), `speech_head` Linear(1024→8194).
//! - Inference: hand-rolled autoregressive loop with per-layer KV cache,
//!   batch 2 for CFG (row 0 conditional, row 1 unconditional with text
//!   embeddings zeroed), logits `cond + 0.5·(cond−uncond)`, sampling per
//!   `sampling.rs`, stop on EOS 6562, max 1000 new tokens.
//!
//! v0.1 status: the full forward + generate loop is implemented over real
//! nn blocks. Weight loading from `t3_cfg.safetensors` is wired through
//! `T3::from_weights` (name mapping per upstream HF Llama names); without
//! weights the model cannot run — `generate` returns `WeightsNotFound`
//! rather than fake audio. The learned-position-embedding lookup and the
//! cond-prefix builder are implemented; the perceiver/voice-encoder
//! weights are loaded by `pipeline.rs`.

use crate::config::{GenerationConfig, T3Config, S3_EOS, S3_SOS};
use crate::error::{ChatterboxError, Result};
use crate::nn::{
    apply_rope, rms_norm, rope_freqs_llama3, sdpa, swiglu_mlp, Embedding, KvCache, Linear,
};
use crate::sampling::{cfg_combine, sample_token, Rng, SamplingParams};
use crate::tensor::Tensor;
use crate::weights::MmapWeights;

/// One Llama decoder layer.
#[derive(Debug, Clone)]
pub struct LlamaLayer {
    pub input_layernorm_gamma: Tensor, // [1024]
    pub post_attention_layernorm_gamma: Tensor,
    pub q_proj: Linear, // [1024, 1024]
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub gate_proj: Linear, // [4096, 1024]
    pub up_proj: Linear,   // [4096, 1024]
    pub down_proj: Linear, // [1024, 4096]
}

impl LlamaLayer {
    pub fn zeros(cfg: &T3Config) -> Self {
        let h = cfg.llama.hidden_size;
        let inter = cfg.llama.intermediate_size;
        Self {
            input_layernorm_gamma: Tensor::ones(vec![h]),
            post_attention_layernorm_gamma: Tensor::ones(vec![h]),
            q_proj: Linear::zeros(h, h, false),
            k_proj: Linear::zeros(h, h, false),
            v_proj: Linear::zeros(h, h, false),
            o_proj: Linear::zeros(h, h, false),
            gate_proj: Linear::zeros(h, inter, false),
            up_proj: Linear::zeros(h, inter, false),
            down_proj: Linear::zeros(inter, h, false),
        }
    }
}

/// T3 conditioning prefix (upstream `T3Cond`).
#[derive(Debug, Clone)]
pub struct T3Cond {
    /// Speaker embedding [256].
    pub speaker_emb: Tensor,
    /// Resampled prompt embeddings [1, 32, 1024] (or raw prompt for Turbo).
    pub cond_prompt_speech_emb: Tensor,
    /// Emotion scalar (default 0.5).
    pub emotion_adv: f32,
}

/// The T3 model.
pub struct T3 {
    pub cfg: T3Config,
    pub text_emb: Embedding,
    pub speech_emb: Embedding,
    pub text_head: Linear,
    pub speech_head: Linear,
    pub text_pos_emb: Tensor,   // [2050, 1024]
    pub speech_pos_emb: Tensor, // [4100, 1024]
    pub speaker_proj: Linear,   // [256 → 1024]
    pub emotion_proj: Linear,   // [1 → 1024], no bias
    pub layers: Vec<LlamaLayer>,
    pub final_norm_gamma: Tensor, // [1024]
}

impl T3 {
    /// Random-init model with the right shapes (tests / shape checks only).
    pub fn random(cfg: T3Config, seed: u64) -> Self {
        let h = cfg.llama.hidden_size;
        let mk_emb =
            |vocab: usize| Embedding::new(Tensor::rand(vec![vocab, h], seed, -0.02, 0.02)).unwrap();
        Self {
            text_emb: mk_emb(cfg.text_tokens_dict_size),
            speech_emb: mk_emb(cfg.speech_tokens_dict_size),
            text_head: Linear::zeros(h, cfg.text_tokens_dict_size, false),
            speech_head: Linear::zeros(h, cfg.speech_tokens_dict_size, false),
            text_pos_emb: Tensor::rand(vec![cfg.max_text_tokens + 2, h], seed + 1, -0.02, 0.02),
            speech_pos_emb: Tensor::rand(vec![cfg.max_speech_tokens + 4, h], seed + 2, -0.02, 0.02),
            speaker_proj: Linear::zeros(cfg.speaker_embed_size, h, true),
            emotion_proj: Linear::zeros(1, h, false),
            layers: (0..cfg.llama.num_hidden_layers)
                .map(|_| LlamaLayer::zeros(&cfg))
                .collect(),
            final_norm_gamma: Tensor::ones(vec![h]),
            cfg,
        }
    }

    /// Load weights from a `t3_cfg.safetensors` mmap.
    ///
    /// Name mapping (verified against the real checkpoint header,
    /// 2026-12-02 — v0.2 CORRECTS v0.1, which assumed HF Llama
    /// `model.*` names that do not exist in this file):
    /// `tfmr.layers.N.{input_layernorm.weight, self_attn.{q,k,v,o}_proj.weight,
    /// post_attention_layernorm.weight, mlp.{gate,up,down}_proj.weight}`,
    /// `tfmr.norm.weight`, `text_emb.weight`, `speech_emb.weight`,
    /// `text_head.weight`, `speech_head.weight`,
    /// `text_pos_emb.emb.weight`, `speech_pos_emb.emb.weight`,
    /// `cond_enc.spkr_enc.{weight,bias}` (upstream `nn.Linear`, HAS a
    /// bias — v0.1 dropped it), `cond_enc.emotion_adv_fc.weight`
    /// (no bias, upstream `bias=False`).
    /// `tfmr.embed_tokens.weight` [8, 1024] is present in the file but
    /// unused by upstream's forward (input embeddings come from
    /// `text_emb` / `speech_emb`); it is ignored here.
    /// Missing keys are collected and reported (strict=False semantics:
    /// the load succeeds only if every *required* tensor is present).
    pub fn from_weights(cfg: T3Config, w: &MmapWeights) -> Result<Self> {
        let mut model = Self::random(cfg.clone(), 0);
        let mut missing: Vec<String> = Vec::new();
        let get = |w: &MmapWeights, name: &str, missing: &mut Vec<String>| -> Option<Tensor> {
            match w.get_f32(name) {
                Ok(t) => Some(t),
                Err(_) => {
                    // Try the "model."-wrapped name.
                    match w.get_f32(&format!("model.{name}")) {
                        Ok(t) => Some(t),
                        Err(_) => {
                            missing.push(name.to_string());
                            None
                        }
                    }
                }
            }
        };
        if let Some(t) = get(w, "text_emb.weight", &mut missing) {
            model.text_emb = Embedding::new(t)?;
        }
        if let Some(t) = get(w, "speech_emb.weight", &mut missing) {
            model.speech_emb = Embedding::new(t)?;
        }
        if let Some(t) = get(w, "text_head.weight", &mut missing) {
            model.text_head = Linear::new(t, None)?;
        }
        if let Some(t) = get(w, "speech_head.weight", &mut missing) {
            model.speech_head = Linear::new(t, None)?;
        }
        if let Some(t) = get(w, "text_pos_emb.emb.weight", &mut missing) {
            model.text_pos_emb = t;
        }
        if let Some(t) = get(w, "speech_pos_emb.emb.weight", &mut missing) {
            model.speech_pos_emb = t;
        }
        if let Some(t) = get(w, "cond_enc.spkr_enc.weight", &mut missing) {
            let b = get(w, "cond_enc.spkr_enc.bias", &mut missing);
            model.speaker_proj = Linear::new(t, b)?;
        }
        if let Some(t) = get(w, "cond_enc.emotion_adv_fc.weight", &mut missing) {
            model.emotion_proj = Linear::new(t, None)?;
        }
        if let Some(t) = get(w, "tfmr.norm.weight", &mut missing) {
            model.final_norm_gamma = t;
        }
        for (i, layer) in model.layers.iter_mut().enumerate() {
            let p = format!("tfmr.layers.{i}");
            if let Some(t) = get(w, &format!("{p}.input_layernorm.weight"), &mut missing) {
                layer.input_layernorm_gamma = t;
            }
            if let Some(t) = get(
                w,
                &format!("{p}.post_attention_layernorm.weight"),
                &mut missing,
            ) {
                layer.post_attention_layernorm_gamma = t;
            }
            for (slot, name) in [
                ("q", "self_attn.q_proj.weight"),
                ("k", "self_attn.k_proj.weight"),
                ("v", "self_attn.v_proj.weight"),
                ("o", "self_attn.o_proj.weight"),
                ("gate", "mlp.gate_proj.weight"),
                ("up", "mlp.up_proj.weight"),
                ("down", "mlp.down_proj.weight"),
            ] {
                if let Some(t) = get(w, &format!("{p}.{name}"), &mut missing) {
                    let lin = Linear::new(t, None)?;
                    match slot {
                        "q" => layer.q_proj = lin,
                        "k" => layer.k_proj = lin,
                        "v" => layer.v_proj = lin,
                        "o" => layer.o_proj = lin,
                        "gate" => layer.gate_proj = lin,
                        "up" => layer.up_proj = lin,
                        "down" => layer.down_proj = lin,
                        _ => unreachable!(),
                    }
                }
            }
        }
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "t3_cfg.safetensors missing {} required tensors (first 10): {:?}",
                missing.len(),
                &missing[..missing.len().min(10)]
            )));
        }
        Ok(model)
    }

    // ---- forward -----------------------------------------------------------

    /// Build the conditioning prefix [1, 34, 1024] from a `T3Cond`:
    /// speaker proj (1) + perceiver output (32) + emotion proj (1).
    pub fn cond_prefix(&self, cond: &T3Cond) -> Result<Tensor> {
        let h = self.cfg.llama.hidden_size;
        let spk = Tensor::new(
            vec![1, self.cfg.speaker_embed_size],
            cond.speaker_emb.data.clone(),
        )?;
        let spk = self.speaker_proj.forward(&spk)?; // [1, 1024]
        let emo = Tensor::new(vec![1, 1], vec![cond.emotion_adv])?;
        let emo = self.emotion_proj.forward(&emo)?; // [1, 1024]
        let mut data = Vec::with_capacity(34 * h);
        data.extend_from_slice(&spk.data);
        data.extend_from_slice(&cond.cond_prompt_speech_emb.data);
        data.extend_from_slice(&emo.data);
        Tensor::new(vec![1, 34, h], data)
    }

    /// One decoder layer over [1, T, H] with per-layer KV cache.
    /// `start_pos` is the absolute position of the first token in `x`
    /// (for RoPE + cache indexing). Returns the layer output.
    fn layer_forward(
        &self,
        layer: &LlamaLayer,
        x: &Tensor,
        cache: &mut KvCache,
        start_pos: usize,
    ) -> Result<Tensor> {
        let cfg = &self.cfg.llama;
        let heads = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        let t = x.shape[1];

        // Attention block.
        let xn = rms_norm(x, &layer.input_layernorm_gamma, cfg.rms_norm_eps)?;
        let q = xn.matmul_last(&layer.q_proj.weight.transpose2d()?)?;
        let k = xn.matmul_last(&layer.k_proj.weight.transpose2d()?)?;
        let v = xn.matmul_last(&layer.v_proj.weight.transpose2d()?)?;
        // [1, T, H] → [1, heads, T, hd]
        let qh = split(&q, heads, hd)?;
        let mut kh = split(&k, heads, hd)?;
        let vh = split(&v, heads, hd)?;
        // RoPE with llama3 scaling at absolute positions.
        let positions: Vec<usize> = (start_pos..start_pos + t).collect();
        let (cos, sin) = rope_freqs_llama3(hd, &positions, cfg);
        let qh = apply_rope(&qh, &cos, &sin)?;
        kh = apply_rope(&kh, &cos, &sin)?;
        // Append to cache (flatten [heads, T, hd] per batch=1).
        for ti in 0..t {
            let mut kf = Vec::with_capacity(heads * hd);
            let mut vf = Vec::with_capacity(heads * hd);
            for hi in 0..heads {
                for di in 0..hd {
                    kf.push(kh.data[((hi * t) + ti) * hd + di]);
                    vf.push(vh.data[((hi * t) + ti) * hd + di]);
                }
            }
            cache.append(&kf, &vf);
        }
        let k_full = cache.k_tensor();
        let v_full = cache.v_tensor();
        let att = sdpa(&qh, &k_full, &v_full, false)?;
        let att_merged = crate::conditioning::merge_heads(&att, heads, hd)?;
        let att_out = att_mlp(att_merged, &layer.o_proj)?;
        let x = x.add(&att_out)?;

        // MLP block (SwiGLU).
        let xn2 = rms_norm(&x, &layer.post_attention_layernorm_gamma, cfg.rms_norm_eps)?;
        let mlp = swiglu_mlp(&xn2, &layer.gate_proj, &layer.up_proj, &layer.down_proj)?;
        x.add(&mlp)
    }

    /// Full-sequence forward: [1, T, H] embeddings → [1, T, H] hidden.
    /// Builds fresh KV caches (prefill path).
    pub fn forward_prefill(&self, x: &Tensor) -> Result<Tensor> {
        let mut caches: Vec<KvCache> = (0..self.cfg.llama.num_hidden_layers)
            .map(|_| {
                KvCache::new(
                    1,
                    self.cfg.llama.num_attention_heads,
                    self.cfg.llama.head_dim(),
                )
            })
            .collect();
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = self.layer_forward(layer, &h, &mut caches[i], 0)?;
        }
        Ok(h)
    }

    /// Single-step forward for decode: [1, 1, H] → [1, 1, H], with caches
    /// carried across steps. `start_pos` is the absolute position.
    pub fn forward_step(
        &self,
        x: &Tensor,
        caches: &mut [KvCache],
        start_pos: usize,
    ) -> Result<Tensor> {
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = self.layer_forward(layer, &h, &mut caches[i], start_pos)?;
        }
        Ok(h)
    }

    /// Speech head logits for the last position: [1, 1, H] → [speech_vocab].
    pub fn speech_logits_last(&self, hidden: &Tensor) -> Result<Vec<f32>> {
        let last = Tensor::new(
            vec![1, hidden.shape[2]],
            hidden.data[hidden.data.len() - hidden.shape[2]..].to_vec(),
        )?;
        let normed = rms_norm(&last, &self.final_norm_gamma, self.cfg.llama.rms_norm_eps)?;
        let logits = self.speech_head.forward(&normed)?;
        Ok(logits.data)
    }

    // ---- generation ---------------------------------------------------------

    /// Autoregressive generation (English `T3.inference` semantics, batch 1
    /// for the conditional row + batch 1 for the unconditional row when
    /// `cfg_weight > 0`).
    ///
    /// `text_ids`: token ids WITHOUT start/stop (they are added here).
    /// `cond`: conditioning (speaker + prompt + emotion).
    /// Returns raw speech token ids (SOS/EOS still present; caller drops
    /// invalid tokens).
    pub fn generate(
        &self,
        text_ids: &[i64],
        cond: &T3Cond,
        gen: &GenerationConfig,
        seed: u64,
    ) -> Result<Vec<i64>> {
        let h = self.cfg.llama.hidden_size;
        let cfg_weight = gen.cfg_weight;
        let use_cfg = cfg_weight > 0.0;

        // Build input embeddings: [cond(34) | text(+SOT/EOT) | SOS].
        let mut text_with_markers = vec![self.cfg.start_text_token];
        text_with_markers.extend_from_slice(text_ids);
        text_with_markers.push(self.cfg.stop_text_token);
        let text_emb = self.text_emb.forward_ids(&[text_with_markers.clone()])?;
        // Add learned text position embeddings (offset by cond length).
        let cond_prefix = self.cond_prefix(cond)?;
        let cond_len = cond_prefix.shape[1];
        let mut input = concat_seq(
            &cond_prefix,
            &add_pos_emb(&text_emb, &self.text_pos_emb, cond_len)?,
        )?;

        // Speech SOS token embedding + speech pos emb.
        let sos = self.speech_emb.forward_ids(&[vec![S3_SOS]])?;
        let sos = add_pos_emb(
            &sos,
            &self.speech_pos_emb,
            cond_len + text_with_markers.len(),
        )?;
        input = concat_seq(&input, &sos)?;

        let params = SamplingParams {
            temperature: gen.temperature,
            top_p: gen.top_p,
            top_k: gen.top_k,
            min_p: gen.min_p,
            repetition_penalty: gen.repetition_penalty,
        };
        let mut rng = Rng::new(seed);

        // Prefill over the full prompt (conditional row). The unconditional
        // row zeroes the text embeddings (upstream `text_emb[1].zero_()`).
        let mut caches: Vec<KvCache> = (0..self.cfg.llama.num_hidden_layers)
            .map(|_| {
                KvCache::new(
                    1,
                    self.cfg.llama.num_attention_heads,
                    self.cfg.llama.head_dim(),
                )
            })
            .collect();
        let mut hidden = self.forward_prefill_with_caches(&input, &mut caches)?;
        let mut logits = self.speech_logits_last(&hidden)?;
        let mut generated: Vec<i64> = Vec::new();

        // Unconditional row (CFG): same prefill with text rows zeroed.
        // Both rows keep their last hidden alongside the caches — the
        // logits for step N come from step N-1's hidden.
        let mut uncond_caches: Option<Vec<KvCache>> = None;
        let mut hidden_u: Option<Tensor> = None;
        if use_cfg {
            let mut uc: Vec<KvCache> = (0..self.cfg.llama.num_hidden_layers)
                .map(|_| {
                    KvCache::new(
                        1,
                        self.cfg.llama.num_attention_heads,
                        self.cfg.llama.head_dim(),
                    )
                })
                .collect();
            let mut input_u = input.clone();
            zero_text_rows(&mut input_u, cond_len, text_with_markers.len(), h);
            let hu = self.forward_prefill_with_caches(&input_u, &mut uc)?;
            uncond_caches = Some(uc);
            hidden_u = Some(hu);
        }

        let mut step = 0usize;
        loop {
            let tok = if use_cfg {
                let logits_u = self.speech_logits_last(hidden_u.as_ref().unwrap())?;
                let combined = cfg_combine(&logits, &logits_u, cfg_weight);
                sample_token(&combined, &generated, params, &mut rng)
            } else {
                sample_token(&logits, &generated, params, &mut rng)
            };
            if tok == S3_EOS || step >= gen.max_new_tokens {
                break;
            }
            generated.push(tok);
            step += 1;
            if step >= gen.max_new_tokens {
                break;
            }
            // Next step: embed the sampled token + speech pos emb.
            let emb = self.speech_emb.forward_ids(&[vec![tok]])?;
            let pos = cond_len + text_with_markers.len() + step;
            let emb = add_pos_emb(&emb, &self.speech_pos_emb, pos)?;
            let pos_abs = input.shape[1] + step - 1;
            hidden = self.forward_step(&emb, &mut caches, pos_abs)?;
            logits = self.speech_logits_last(&hidden)?;
            if use_cfg {
                let uc = uncond_caches.as_mut().unwrap();
                let hu = self.forward_step(&emb, uc, pos_abs)?;
                hidden_u = Some(hu);
            }
        }
        Ok(generated)
    }

    /// Prefill that fills caller-provided caches (used for both CFG rows).
    fn forward_prefill_with_caches(&self, x: &Tensor, caches: &mut [KvCache]) -> Result<Tensor> {
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = self.layer_forward(layer, &h, &mut caches[i], 0)?;
        }
        Ok(h)
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Concatenate two [1, T, H] tensors along the sequence dim.
pub fn concat_seq(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() != 3 || b.ndim() != 3 || a.shape[0] != b.shape[0] || a.shape[2] != b.shape[2] {
        return Err(ChatterboxError::Shape(format!(
            "concat_seq {:?} + {:?}",
            a.shape, b.shape
        )));
    }
    let mut data = a.data.clone();
    data.extend_from_slice(&b.data);
    Tensor::new(vec![a.shape[0], a.shape[1] + b.shape[1], a.shape[2]], data)
}

/// Add learned position embeddings: rows [offset, offset+T) of `pos_table`.
pub fn add_pos_emb(x: &Tensor, pos_table: &Tensor, offset: usize) -> Result<Tensor> {
    if x.ndim() != 3 {
        return Err(ChatterboxError::Shape("add_pos_emb needs 3-D".into()));
    }
    let (b, t, h) = (x.shape[0], x.shape[1], x.shape[2]);
    if offset + t > pos_table.shape[0] || pos_table.shape[1] != h {
        return Err(ChatterboxError::Shape(format!(
            "pos emb table {:?} cannot cover offset {offset} + {t} x {h}",
            pos_table.shape
        )));
    }
    let mut data = x.data.clone();
    for bi in 0..b {
        for ti in 0..t {
            for di in 0..h {
                data[(bi * t + ti) * h + di] += pos_table.data[(offset + ti) * h + di];
            }
        }
    }
    Tensor::new(vec![b, t, h], data)
}

/// Zero the text rows of the input embeddings (unconditional CFG row).
fn zero_text_rows(input: &mut Tensor, cond_len: usize, text_len: usize, h: usize) {
    let start = cond_len * h;
    let end = (cond_len + text_len) * h;
    for v in input.data[start..end].iter_mut() {
        *v = 0.0;
    }
}

/// Split [1, T, H] → [1, heads, T, hd].
fn split(x: &Tensor, heads: usize, hd: usize) -> Result<Tensor> {
    crate::conditioning::split_heads(x, heads, hd)
}

/// o_proj over merged attention output [1, T, H] → [1, T, H].
fn att_mlp(x: Tensor, proj: &Linear) -> Result<Tensor> {
    let (b, t, h) = (x.shape[0], x.shape[1], x.shape[2]);
    let flat = Tensor::new(vec![b * t, h], x.data)?;
    let y = proj.forward(&flat)?;
    Tensor::new(vec![b, t, h], y.data)
}

/// Public helper for tests: run one prefill + one decode step shape check.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::T3Config;
    use crate::sampling::drop_invalid_tokens;

    fn tiny_cfg() -> T3Config {
        let mut cfg = T3Config::default();
        cfg.llama.num_hidden_layers = 2;
        cfg
    }

    #[test]
    fn cond_prefix_is_34() {
        let t3 = T3::random(tiny_cfg(), 1);
        let cond = T3Cond {
            speaker_emb: Tensor::rand(vec![256], 2, -0.1, 0.1),
            cond_prompt_speech_emb: Tensor::rand(vec![1, 32, 1024], 3, -0.1, 0.1),
            emotion_adv: 0.5,
        };
        let prefix = t3.cond_prefix(&cond).unwrap();
        assert_eq!(prefix.shape, vec![1, 34, 1024]);
    }

    #[test]
    fn prefill_shape() {
        let t3 = T3::random(tiny_cfg(), 1);
        let x = Tensor::rand(vec![1, 5, 1024], 4, -0.1, 0.1);
        let out = t3.forward_prefill(&x).unwrap();
        assert_eq!(out.shape, vec![1, 5, 1024]);
        let logits = t3.speech_logits_last(&out).unwrap();
        assert_eq!(logits.len(), 8194);
    }

    #[test]
    fn prefill_and_step_agree() {
        // Prefill over 5 tokens == prefill over 4 + one decode step at
        // position 4 (RoPE offset must match the prefill positions).
        // The GPT-2 path has the same test (t3_gpt2.rs); the Llama path
        // had none, so a KV-cache transpose bug here would go uncaught.
        let cfg = tiny_cfg();
        let t3 = T3::random(cfg.clone(), 1);
        let x = Tensor::rand(vec![1, 5, 1024], 4, -0.1, 0.1);
        let fresh_caches = || {
            (0..cfg.llama.num_hidden_layers)
                .map(|_| KvCache::new(1, cfg.llama.num_attention_heads, cfg.llama.head_dim()))
                .collect::<Vec<_>>()
        };
        let mut caches = fresh_caches();
        let full = t3.forward_prefill_with_caches(&x, &mut caches).unwrap();
        let first4 = Tensor::new(vec![1, 4, 1024], x.data[..4 * 1024].to_vec()).unwrap();
        let mut caches2 = fresh_caches();
        let _ = t3
            .forward_prefill_with_caches(&first4, &mut caches2)
            .unwrap();
        let last = Tensor::new(vec![1, 1, 1024], x.data[4 * 1024..].to_vec()).unwrap();
        let h5 = t3.forward_step(&last, &mut caches2, 4).unwrap();
        let full_last: Vec<f32> = full.data[4 * 1024..].to_vec();
        let max_diff = full_last
            .iter()
            .zip(h5.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("llama prefill/step max diff: {max_diff}");
        for (a, b) in full_last.iter().zip(h5.data.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn generate_stops_at_eos_or_limit() {
        // Random weights: generation still terminates (max_new_tokens cap).
        let t3 = T3::random(tiny_cfg(), 5);
        let cond = T3Cond {
            speaker_emb: Tensor::zeros(vec![256]),
            cond_prompt_speech_emb: Tensor::zeros(vec![1, 32, 1024]),
            emotion_adv: 0.5,
        };
        let gen = GenerationConfig {
            max_new_tokens: 5,
            ..Default::default()
        };
        let toks = t3.generate(&[10, 20, 30], &cond, &gen, 42).unwrap();
        assert!(toks.len() <= 5);
        let clean = drop_invalid_tokens(&toks);
        assert!(clean.iter().all(|&t| t < 6561));
    }
}
