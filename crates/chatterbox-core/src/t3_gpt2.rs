//! T3 with a GPT-2 backbone — Turbo (GPT-2-medium) and Nano (GPT-2-small).
//!
//! Upstream: `models/t3/t3.py` (`T3`, `is_gpt` branch, `inference_turbo`
//! at line 393), `models/t3/llama_configs.py` (`GPT2_MEDIUM_CONFIG` /
//! `GPT2_SMALL_CONFIG`), `tts_turbo.py` (`from_local`: `hp.llama_config_name
//! = "GPT2_medium"`, `speech_cond_prompt_len = 375`, `use_perceiver_resampler
//! = False`, `emotion_adv = False`, `del t3.tfmr.wte`).
//!
//! Differences from the Llama T3 (`t3.rs`):
//! - Backbone is a plain HF `GPT2Model`: learned absolute positions
//!   (`wpe`, n_positions 8196) added inside the backbone — NO RoPE, NO
//!   learned text/speech position tables (`input_pos_emb=None`), NO
//!   perceiver, NO emotion projection, NO CFG in T3, NO min_p.
//! - `tfmr.wte` is deleted upstream: the backbone's own token embedding
//!   is never used (inputs come from `text_emb` / `speech_emb`); this
//!   port does not load it at all.
//! - Conditioning prefix is speaker projection (1 token) + the RAW
//!   prompt-speech embeddings (up to 375 tokens, un-resampled) = up to
//!   376 tokens. (Docs that say "1 token" mean 1 speaker token plus the
//!   prompt; see `docs/UPSTREAM.md` §3.3 — the code is authoritative.)
//! - `speech_head` is `Linear(hidden → 6563, bias=True)` for GPT-2
//!   (`bias=is_gpt` in `t3.py`); `text_head` is bias-free.
//! - MLP is GELU-new (the tanh approximation in `Tensor::gelu`,
//!   matching HF `gelu_new`), intermediate = 4 × hidden, all projections
//!   biased, LayerNorm eps 1e-5, causal self-attention, 1/sqrt(head_dim)
//!   scaling, dropout 0 at inference.
//!
//! Generation mirrors `inference_turbo` exactly: prefill over
//! `[cond | text (raw BPE, NO markers) | SOS]`, sample the first token
//! from the last hidden state, then one KV-cached step per token for up
//! to `max_gen_len` (1000) more tokens, stop on EOS 6562, strip a
//! trailing EOS. Logits processors in upstream order: temperature →
//! top-k → top-p → repetition penalty (see `sampling::sample_token_turbo`).

use crate::config::{GenerationConfig, Gpt2Config, T3Config, S3_EOS, S3_SOS};
use crate::error::{ChatterboxError, Result};
use crate::nn::{layer_norm, Embedding, KvCache, Linear};
use crate::sampling::{sample_token_turbo, Rng, SamplingParams};
use crate::t3::{concat_seq, T3Cond};
use crate::tensor::Tensor;
use crate::weights::MmapWeights;

/// One GPT-2 decoder block (HF `GPT2Block`).
#[derive(Debug, Clone)]
pub struct Gpt2Layer {
    pub ln_1_gamma: Tensor,
    pub ln_1_beta: Tensor,
    pub ln_2_gamma: Tensor,
    pub ln_2_beta: Tensor,
    /// Fused QKV projection: [3*hidden, hidden] + bias.
    pub c_attn: Linear,
    /// Attention output projection: [hidden, hidden] + bias.
    pub c_proj: Linear,
    /// MLP up: [4*hidden, hidden] + bias.
    pub c_fc: Linear,
    /// MLP down: [hidden, 4*hidden] + bias.
    pub mlp_c_proj: Linear,
}

impl Gpt2Layer {
    pub fn zeros(cfg: &Gpt2Config) -> Self {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Self {
            ln_1_gamma: Tensor::ones(vec![h]),
            ln_1_beta: Tensor::zeros(vec![h]),
            ln_2_gamma: Tensor::ones(vec![h]),
            ln_2_beta: Tensor::zeros(vec![h]),
            c_attn: Linear::zeros(h, 3 * h, true),
            c_proj: Linear::zeros(h, h, true),
            c_fc: Linear::zeros(h, inter, true),
            mlp_c_proj: Linear::zeros(inter, h, true),
        }
    }

    pub fn random(cfg: &Gpt2Config, seed: u64) -> Self {
        let mut m = Self::zeros(cfg);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let s = 0.02;
        m.c_attn.weight = Tensor::rand(vec![3 * h, h], seed, -s, s);
        m.c_proj.weight = Tensor::rand(vec![h, h], seed + 1, -s, s);
        m.c_fc.weight = Tensor::rand(vec![inter, h], seed + 2, -s, s);
        m.mlp_c_proj.weight = Tensor::rand(vec![h, inter], seed + 3, -s, s);
        m
    }
}

/// GPT-2 T3 model (Turbo / Nano).
pub struct Gpt2T3 {
    pub cfg: T3Config,
    pub gpt2: Gpt2Config,
    /// Learned absolute positions [8196, hidden] (`tfmr.wpe.weight`).
    pub wpe: Embedding,
    pub layers: Vec<Gpt2Layer>,
    pub ln_f_gamma: Tensor,
    pub ln_f_beta: Tensor,
    pub text_emb: Embedding,
    pub speech_emb: Embedding,
    /// `text_head` is unused by `inference_turbo` but present in the
    /// checkpoint; loaded when present, zero otherwise.
    pub text_head: Linear,
    /// `speech_head`: Linear(hidden → 6563, bias=True) for GPT-2.
    pub speech_head: Linear,
    /// Speaker projection `cond_enc.spkr_enc`: Linear(256 → hidden).
    pub speaker_proj: Linear,
}

impl Gpt2T3 {
    /// Random-init model with the right shapes (tests / shape checks only).
    pub fn random(cfg: T3Config, seed: u64) -> Self {
        let g = cfg.gpt2.clone();
        let h = g.hidden_size;
        let mk_emb =
            |vocab: usize| Embedding::new(Tensor::rand(vec![vocab, h], seed, -0.02, 0.02)).unwrap();
        Self {
            wpe: mk_emb(g.max_position_embeddings),
            layers: (0..g.num_hidden_layers)
                .map(|i| Gpt2Layer::random(&g, seed + 10 + i as u64))
                .collect(),
            ln_f_gamma: Tensor::ones(vec![h]),
            ln_f_beta: Tensor::zeros(vec![h]),
            text_emb: mk_emb(cfg.text_tokens_dict_size),
            speech_emb: mk_emb(cfg.speech_tokens_dict_size),
            text_head: Linear::zeros(h, cfg.text_tokens_dict_size, false),
            speech_head: Linear::zeros(h, cfg.speech_tokens_dict_size, true),
            speaker_proj: Linear::zeros(cfg.speaker_embed_size, h, true),
            cfg,
            gpt2: g,
        }
    }

    /// Load weights from a `t3_turbo_v1.safetensors` / `t3_nano_v1.safetensors`
    /// mmap. Name mapping (HF `GPT2Model` + T3 custom layers):
    /// `tfmr.wpe.weight`, `tfmr.ln_f.{weight,bias}`,
    /// `tfmr.h.{i}.{ln_1,ln_2}.{weight,bias}`,
    /// `tfmr.h.{i}.attn.c_attn.{weight,bias}`,
    /// `tfmr.h.{i}.attn.c_proj.{weight,bias}`,
    /// `tfmr.h.{i}.mlp.c_fc.{weight,bias}`,
    /// `tfmr.h.{i}.mlp.c_proj.{weight,bias}`,
    /// `text_emb.weight`, `speech_emb.weight`, `text_head.weight`,
    /// `speech_head.{weight,bias}`, `cond_enc.spkr_enc.{weight,bias}`.
    /// `tfmr.wte.weight` is present in the file but is DELETED upstream
    /// (`del t3.tfmr.wte`) and is never loaded here. A `"model."` wrapper
    /// prefix (as in `t3_cfg.safetensors`) is tolerated, as in `t3.rs`.
    /// Missing keys are collected and reported.
    pub fn from_weights(cfg: T3Config, w: &MmapWeights) -> Result<Self> {
        let mut model = Self::random(cfg.clone(), 0);
        let mut missing: Vec<String> = Vec::new();
        let get = |w: &MmapWeights, name: &str, missing: &mut Vec<String>| -> Option<Tensor> {
            match w.get_f32(name) {
                Ok(t) => Some(t),
                Err(_) => match w.get_f32(&format!("model.{name}")) {
                    Ok(t) => Some(t),
                    Err(_) => {
                        missing.push(name.to_string());
                        None
                    }
                },
            }
        };
        // Optional: present in the checkpoint but unused by inference_turbo.
        let get_opt = |w: &MmapWeights, name: &str| -> Option<Tensor> {
            w.get_f32(name)
                .or_else(|_| w.get_f32(&format!("model.{name}")))
                .ok()
        };
        if let Some(t) = get(w, "tfmr.wpe.weight", &mut missing) {
            model.wpe = Embedding::new(t)?;
        }
        if let Some(t) = get(w, "tfmr.ln_f.weight", &mut missing) {
            model.ln_f_gamma = t;
        }
        if let Some(t) = get(w, "tfmr.ln_f.bias", &mut missing) {
            model.ln_f_beta = t;
        }
        if let Some(t) = get(w, "text_emb.weight", &mut missing) {
            model.text_emb = Embedding::new(t)?;
        }
        if let Some(t) = get(w, "speech_emb.weight", &mut missing) {
            model.speech_emb = Embedding::new(t)?;
        }
        if let Some(t) = get_opt(w, "text_head.weight") {
            model.text_head = Linear::new(t, None)?;
        }
        if let Some(t) = get(w, "speech_head.weight", &mut missing) {
            let b = get(w, "speech_head.bias", &mut missing);
            model.speech_head = Linear::new(t, b)?;
        }
        if let Some(t) = get(w, "cond_enc.spkr_enc.weight", &mut missing) {
            let b = get(w, "cond_enc.spkr_enc.bias", &mut missing);
            model.speaker_proj = Linear::new(t, b)?;
        }
        for (i, layer) in model.layers.iter_mut().enumerate() {
            let p = format!("tfmr.h.{i}");
            let ln = |w: &MmapWeights, name: &str, missing: &mut Vec<String>| -> (Tensor, Tensor) {
                let g = get(w, &format!("{name}.weight"), missing)
                    .unwrap_or_else(|| Tensor::ones(vec![model.gpt2.hidden_size]));
                let b = get(w, &format!("{name}.bias"), missing)
                    .unwrap_or_else(|| Tensor::zeros(vec![model.gpt2.hidden_size]));
                (g, b)
            };
            let (g, b) = ln(w, &format!("{p}.ln_1"), &mut missing);
            layer.ln_1_gamma = g;
            layer.ln_1_beta = b;
            let (g, b) = ln(w, &format!("{p}.ln_2"), &mut missing);
            layer.ln_2_gamma = g;
            layer.ln_2_beta = b;
            for (slot, name) in [
                ("attn", "attn.c_attn"),
                ("proj", "attn.c_proj"),
                ("fc", "mlp.c_fc"),
                ("mlp_proj", "mlp.c_proj"),
            ] {
                let wt = get(w, &format!("{p}.{name}.weight"), &mut missing);
                let bs = get(w, &format!("{p}.{name}.bias"), &mut missing);
                if let Some(t) = wt {
                    // HF GPT-2 uses `Conv1D` (not `nn.Linear`): weights are
                    // stored TRANSPOSED as [in, out] — e.g. `c_attn.weight`
                    // is [1024, 3072], `c_fc.weight` is [1024, 4096]
                    // (verified against the real `t3_turbo_v1.safetensors`
                    // header, 2026-12-02). Transpose into this port's
                    // [out, in] `Linear` convention at load. (The square
                    // `c_proj` [1024, 1024] would otherwise load silently
                    // transposed.)
                    let t = t.transpose2d()?;
                    let lin = Linear::new(t, bs)?;
                    match slot {
                        "attn" => layer.c_attn = lin,
                        "proj" => layer.c_proj = lin,
                        "fc" => layer.c_fc = lin,
                        "mlp_proj" => layer.mlp_c_proj = lin,
                        _ => unreachable!(),
                    }
                }
            }
        }
        if !missing.is_empty() {
            return Err(ChatterboxError::WeightLoad(format!(
                "t3 turbo/nano safetensors missing {} required tensors (first 10): {:?}",
                missing.len(),
                &missing[..missing.len().min(10)]
            )));
        }
        Ok(model)
    }

    // ---- conditioning ------------------------------------------------------

    /// Turbo conditioning prefix [1, 1 + n_prompt, hidden]: speaker
    /// projection (1 token) + raw prompt-speech embeddings (no perceiver,
    /// no emotion — `use_perceiver_resampler=False`, `emotion_adv=False`).
    pub fn cond_prefix(&self, cond: &T3Cond) -> Result<Tensor> {
        let h = self.gpt2.hidden_size;
        let spk = Tensor::new(
            vec![1, self.cfg.speaker_embed_size],
            cond.speaker_emb.data.clone(),
        )?;
        let spk = self.speaker_proj.forward(&spk)?; // [1, hidden]
        let mut data = Vec::with_capacity((1 + cond.cond_prompt_speech_emb.shape[1]) * h);
        data.extend_from_slice(&spk.data);
        data.extend_from_slice(&cond.cond_prompt_speech_emb.data);
        let n = 1 + cond.cond_prompt_speech_emb.shape[1];
        Tensor::new(vec![1, n, h], data)
    }

    /// Add GPT-2 learned positions (`wpe`) for absolute positions
    /// `start_pos..start_pos+T` to [1, T, H] embeddings.
    fn add_wpe(&self, x: &Tensor, start_pos: usize) -> Result<Tensor> {
        let (t, h) = (x.shape[1], x.shape[2]);
        if start_pos + t > self.wpe.weight.shape[0] {
            return Err(ChatterboxError::Shape(format!(
                "wpe table {} cannot cover position {} + {t}",
                self.wpe.weight.shape[0], start_pos
            )));
        }
        let mut data = x.data.clone();
        for ti in 0..t {
            for di in 0..h {
                data[ti * h + di] += self.wpe.weight.data[(start_pos + ti) * h + di];
            }
        }
        Tensor::new(x.shape.clone(), data)
    }

    // ---- forward -----------------------------------------------------------

    /// Causal attention with an absolute-position offset: query token at
    /// absolute position `start_pos + qi` may attend to keys `ki <=
    /// start_pos + qi`. `nn::sdpa(causal=true)` only masks within the
    /// query block, which is wrong for single-step decoding against a
    /// full KV cache, so this is implemented directly here.
    fn causal_attn_offset(
        q: &Tensor,
        k_full: &Tensor,
        v_full: &Tensor,
        start_pos: usize,
    ) -> Result<Tensor> {
        if q.ndim() != 4 || k_full.ndim() != 4 || v_full.ndim() != 4 {
            return Err(ChatterboxError::Shape(
                "causal_attn_offset needs 4-D q/k/v".into(),
            ));
        }
        let (b, h, tq, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
        let tkv = k_full.shape[2];
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0f32; b * h * tq * d];
        for bi in 0..b {
            for hi in 0..h {
                for qi in 0..tq {
                    let abs_q = start_pos + qi;
                    let mut scores = vec![f32::NEG_INFINITY; tkv];
                    let mut smax = f32::NEG_INFINITY;
                    for (ki, s_out) in scores.iter_mut().enumerate().take(abs_q.min(tkv - 1) + 1) {
                        let mut s = 0.0f32;
                        for di in 0..d {
                            s += q.data[((bi * h + hi) * tq + qi) * d + di]
                                * k_full.data[((bi * h + hi) * tkv + ki) * d + di];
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
                            acc += p * inv * v_full.data[((bi * h + hi) * tkv + ki) * d + di];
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

    /// One GPT-2 block over [1, T, H] with per-layer KV cache.
    fn layer_forward(
        &self,
        layer: &Gpt2Layer,
        x: &Tensor,
        cache: &mut KvCache,
        start_pos: usize,
    ) -> Result<Tensor> {
        let g = &self.gpt2;
        let heads = g.num_attention_heads;
        let hd = g.head_dim();
        let t = x.shape[1];
        let eps = g.layer_norm_epsilon;

        // Attention block (pre-norm).
        let xn = layer_norm(x, &layer.ln_1_gamma, &layer.ln_1_beta, eps)?;
        // c_attn over the last dim: [1, T, 3H].
        let qkv = xn.matmul_last(&layer.c_attn.weight.transpose2d()?)?;
        let qkv = match &layer.c_attn.bias {
            Some(b) => qkv.add_row_bias(b)?,
            None => qkv,
        };
        let split3 = |offset: usize| -> Result<Tensor> {
            let mut data = vec![0.0f32; t * g.hidden_size];
            for ti in 0..t {
                for di in 0..g.hidden_size {
                    data[ti * g.hidden_size + di] =
                        qkv.data[ti * 3 * g.hidden_size + offset * g.hidden_size + di];
                }
            }
            Tensor::new(vec![1, t, g.hidden_size], data)
        };
        let split_heads = |z: &Tensor| -> Result<Tensor> {
            let mut out = vec![0.0f32; heads * t * hd];
            for ti in 0..t {
                for hi in 0..heads {
                    for di in 0..hd {
                        out[(hi * t + ti) * hd + di] = z.data[ti * g.hidden_size + hi * hd + di];
                    }
                }
            }
            Tensor::new(vec![1, heads, t, hd], out)
        };
        let qh = split_heads(&split3(0)?)?;
        let kh = split_heads(&split3(1)?)?;
        let vh = split_heads(&split3(2)?)?;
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
        let att = Self::causal_attn_offset(&qh, &cache.k_tensor(), &cache.v_tensor(), start_pos)?;
        // Merge heads → [1, T, H], c_proj.
        let mut merged = vec![0.0f32; t * g.hidden_size];
        for ti in 0..t {
            for hi in 0..heads {
                for di in 0..hd {
                    merged[ti * g.hidden_size + hi * hd + di] = att.data[((hi * t) + ti) * hd + di];
                }
            }
        }
        let merged = Tensor::new(vec![1, t, g.hidden_size], merged)?;
        let att_out = merged.matmul_last(&layer.c_proj.weight.transpose2d()?)?;
        let att_out = match &layer.c_proj.bias {
            Some(b) => att_out.add_row_bias(b)?,
            None => att_out,
        };
        let x = x.add(&att_out)?;

        // MLP block (pre-norm): GELU-new(c_fc) → c_proj.
        let xn2 = layer_norm(&x, &layer.ln_2_gamma, &layer.ln_2_beta, eps)?;
        let mut mlp = xn2.matmul_last(&layer.c_fc.weight.transpose2d()?)?;
        if let Some(b) = &layer.c_fc.bias {
            mlp = mlp.add_row_bias(b)?;
        }
        let mlp = mlp.gelu();
        let mut mlp = mlp.matmul_last(&layer.mlp_c_proj.weight.transpose2d()?)?;
        if let Some(b) = &layer.mlp_c_proj.bias {
            mlp = mlp.add_row_bias(b)?;
        }
        x.add(&mlp)
    }

    /// Prefill forward: [1, T, H] embeddings (positions already added by
    /// the caller via `add_wpe`) → [1, T, H] hidden (after `ln_f`).
    /// Fills fresh KV caches.
    pub fn forward_prefill(&self, x: &Tensor) -> Result<(Tensor, Vec<KvCache>)> {
        let mut caches: Vec<KvCache> = (0..self.gpt2.num_hidden_layers)
            .map(|_| KvCache::new(1, self.gpt2.num_attention_heads, self.gpt2.head_dim()))
            .collect();
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = self.layer_forward(layer, &h, &mut caches[i], 0)?;
        }
        let h = layer_norm(
            &h,
            &self.ln_f_gamma,
            &self.ln_f_beta,
            self.gpt2.layer_norm_epsilon,
        )?;
        Ok((h, caches))
    }

    /// Single-step forward: [1, 1, H] (positions added) → [1, 1, H].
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
        layer_norm(
            &h,
            &self.ln_f_gamma,
            &self.ln_f_beta,
            self.gpt2.layer_norm_epsilon,
        )
    }

    /// Speech-head logits for the last position: [1, 1, H] → [6563].
    /// (The hidden state is already `ln_f`-normalized by the forwards.)
    pub fn speech_logits_last(&self, hidden: &Tensor) -> Result<Vec<f32>> {
        let h = hidden.shape[2];
        let last = Tensor::new(vec![1, h], hidden.data[hidden.data.len() - h..].to_vec())?;
        Ok(self.speech_head.forward(&last)?.data)
    }

    // ---- generation ---------------------------------------------------------

    /// Autoregressive generation mirroring upstream `T3.inference_turbo`
    /// (`t3.py:393`): no CFG, no min_p, temperature → top-k → top-p →
    /// repetition penalty, `max_gen_len` from `gen.max_new_tokens`
    /// (1000). `text_ids` are raw GPT-2 BPE ids (NO start/stop markers).
    /// Returns generated speech tokens (SOS excluded; a trailing EOS is
    /// stripped, as upstream does). Progress is logged to stderr every
    /// 100 tokens (upstream uses tqdm).
    pub fn generate_turbo(
        &self,
        text_ids: &[i64],
        cond: &T3Cond,
        gen: &GenerationConfig,
        seed: u64,
    ) -> Result<Vec<i64>> {
        // Input: [cond (1 + prompt) | text | SOS]; positions are added by
        // the backbone (`wpe`) at absolute sequence positions.
        let cond_prefix = self.cond_prefix(cond)?;
        let text_emb = self.text_emb.forward_ids(&[text_ids.to_vec()])?;
        let sos = self.speech_emb.forward_ids(&[vec![S3_SOS]])?;
        let mut input = concat_seq(&cond_prefix, &text_emb)?;
        input = concat_seq(&input, &sos)?;
        let seq_len = input.shape[1];
        let input = self.add_wpe(&input, 0)?;

        let mut rng = Rng::new(seed);
        let params = SamplingParams {
            temperature: gen.temperature,
            top_p: gen.top_p,
            top_k: gen.top_k,
            min_p: 0.0, // Turbo: no min_p (upstream ignores it).
            repetition_penalty: gen.repetition_penalty,
        };
        let (hidden, mut caches) = self.forward_prefill(&input)?;
        let mut logits = self.speech_logits_last(&hidden)?;
        // First token: repetition-penalty history is just the SOS token.
        let first = sample_token_turbo(&logits, &[S3_SOS], params, &mut rng);
        let mut generated: Vec<i64> = vec![first];
        let mut current = first;

        let max_gen_len = gen.max_new_tokens;
        for step in 0..max_gen_len {
            if current == S3_EOS {
                break;
            }
            if step % 100 == 0 {
                // Log the token COUNT, not the step index: the old
                // `generated {step} tokens` printed "0 tokens" at step 0
                // and nothing else for a 71-token run, which read as a
                // failure in the synth logs (round-2 measurement §2).
                eprintln!("turbo t3: generated {} tokens", generated.len());
            }
            let emb = self.speech_emb.forward_ids(&[vec![current]])?;
            let emb = self.add_wpe(&emb, seq_len + step)?;
            let hidden = self.forward_step(&emb, &mut caches, seq_len + step)?;
            logits = self.speech_logits_last(&hidden)?;
            if logits.iter().all(|&l| l == f32::NEG_INFINITY) {
                eprintln!("turbo t3: warning: all logits are -inf, stopping");
                break;
            }
            let next = sample_token_turbo(&logits, &generated, params, &mut rng);
            generated.push(next);
            current = next;
        }
        // Strip a trailing EOS (upstream `inference_turbo` tail).
        if generated.last() == Some(&S3_EOS) {
            generated.pop();
        }
        eprintln!("turbo t3: generated {} tokens", generated.len());
        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::T3Config;
    use crate::sampling::drop_invalid_tokens;
    use crate::tensor::Tensor;

    fn tiny_cfg() -> T3Config {
        let mut cfg = T3Config::turbo();
        cfg.gpt2.hidden_size = 32;
        cfg.gpt2.num_hidden_layers = 2;
        cfg.gpt2.num_attention_heads = 4;
        cfg.gpt2.intermediate_size = 128;
        cfg.gpt2.max_position_embeddings = 64;
        cfg
    }

    fn tiny_cond(h: usize) -> T3Cond {
        T3Cond {
            speaker_emb: Tensor::rand(vec![256], 2, -0.1, 0.1),
            cond_prompt_speech_emb: Tensor::rand(vec![1, 3, h], 3, -0.1, 0.1),
            emotion_adv: 0.0,
        }
    }

    #[test]
    fn cond_prefix_is_speaker_plus_prompt() {
        let t3 = Gpt2T3::random(tiny_cfg(), 1);
        let prefix = t3.cond_prefix(&tiny_cond(32)).unwrap();
        assert_eq!(prefix.shape, vec![1, 4, 32]); // 1 speaker + 3 prompt
    }

    #[test]
    fn prefill_and_step_agree_one_layer() {
        let mut cfg = tiny_cfg();
        cfg.gpt2.num_hidden_layers = 1;
        let t3 = Gpt2T3::random(cfg, 1);
        let x = Tensor::rand(vec![1, 5, 32], 4, -0.1, 0.1);
        let x = t3.add_wpe(&x, 0).unwrap();
        let (full, _) = t3.forward_prefill(&x).unwrap();
        let first4 = Tensor::new(vec![1, 4, 32], x.data[..4 * 32].to_vec()).unwrap();
        let (mut caches, _) = {
            let (h, c) = t3.forward_prefill(&first4).unwrap();
            (c, h)
        };
        let last = Tensor::new(vec![1, 1, 32], x.data[4 * 32..].to_vec()).unwrap();
        let h5 = t3.forward_step(&last, &mut caches, 4).unwrap();
        let max_diff = full.data[4 * 32..]
            .iter()
            .zip(h5.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("one-layer prefill/step max diff: {max_diff}");
        assert!(max_diff < 1e-5, "max diff {max_diff}");
    }

    #[test]
    fn prefill_and_step_agree() {
        // Prefill over 5 tokens == prefill over 4 + one decode step at
        // position 4 (causal offset mask must match the prefill mask).
        let t3 = Gpt2T3::random(tiny_cfg(), 1);
        let x = Tensor::rand(vec![1, 5, 32], 4, -0.1, 0.1);
        let x = t3.add_wpe(&x, 0).unwrap();
        let (full, _) = t3.forward_prefill(&x).unwrap();
        let first4 = Tensor::new(vec![1, 4, 32], x.data[..4 * 32].to_vec()).unwrap();
        let (mut caches, h4) = {
            let (h, c) = t3.forward_prefill(&first4).unwrap();
            (c, h)
        };
        let last = Tensor::new(vec![1, 1, 32], x.data[4 * 32..].to_vec()).unwrap();
        let h5 = t3.forward_step(&last, &mut caches, 4).unwrap();
        let full_last: Vec<f32> = full.data[4 * 32..].to_vec();
        let step_last: Vec<f32> = h5.data.clone();
        let max_diff = full_last
            .iter()
            .zip(step_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("prefill/step max diff: {max_diff}");
        for (a, b) in full_last.iter().zip(step_last.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        let _ = h4;
    }

    #[test]
    fn generate_turbo_terminates_and_stays_in_vocab() {
        let t3 = Gpt2T3::random(tiny_cfg(), 5);
        let cond = tiny_cond(32);
        let mut gen = GenerationConfig::turbo();
        gen.max_new_tokens = 5; // tiny wpe table (64 positions) caps the run
        let toks = t3
            .generate_turbo(&[100, 200, 300], &cond, &gen, 42)
            .unwrap();
        assert!(toks.len() <= 6);
        assert!(!toks.contains(&S3_EOS));
        let clean = drop_invalid_tokens(&toks);
        assert!(clean.iter().all(|&t| t < 6561));
    }

    #[test]
    fn from_weights_transposes_conv1d_layout() {
        // HF GPT-2 `Conv1D` weights are stored [in, out]; the loader must
        // transpose them into [out, in]. Build a minimal 1-layer
        // checkpoint (hidden 8, heads 2, inter 32) and check.
        use safetensors::tensor::{Dtype, TensorView};
        let dir = std::env::temp_dir().join("chatterbox-test-gpt2-weights");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t3_turbo_mini.safetensors");
        let h = 8usize;
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add = |entries: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   shape: Vec<usize>,
                   vals: Vec<f32>| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            entries.push((name.to_string(), shape, bytes));
        };
        let cattn_vals: Vec<f32> = (0..8 * 24).map(|i| i as f32).collect();
        add(
            &mut entries,
            "tfmr.wpe.weight",
            vec![64, h],
            vec![0.0; 64 * h],
        );
        add(&mut entries, "tfmr.ln_f.weight", vec![h], vec![1.0; h]);
        add(&mut entries, "tfmr.ln_f.bias", vec![h], vec![0.0; h]);
        add(
            &mut entries,
            "text_emb.weight",
            vec![50276, h],
            vec![0.0; 50276 * h],
        );
        add(
            &mut entries,
            "speech_emb.weight",
            vec![6563, h],
            vec![0.0; 6563 * h],
        );
        add(
            &mut entries,
            "speech_head.weight",
            vec![6563, h],
            vec![0.0; 6563 * h],
        );
        add(
            &mut entries,
            "speech_head.bias",
            vec![6563],
            vec![0.0; 6563],
        );
        add(
            &mut entries,
            "cond_enc.spkr_enc.weight",
            vec![h, 256],
            vec![0.0; h * 256],
        );
        add(
            &mut entries,
            "cond_enc.spkr_enc.bias",
            vec![h],
            vec![0.0; h],
        );
        for (name, shape, n) in [
            ("tfmr.h.0.ln_1.weight", vec![h], h),
            ("tfmr.h.0.ln_1.bias", vec![h], h),
            ("tfmr.h.0.ln_2.weight", vec![h], h),
            ("tfmr.h.0.ln_2.bias", vec![h], h),
            ("tfmr.h.0.attn.c_attn.bias", vec![24], 24),
            ("tfmr.h.0.attn.c_proj.weight", vec![h, h], h * h),
            ("tfmr.h.0.attn.c_proj.bias", vec![h], h),
            ("tfmr.h.0.mlp.c_fc.weight", vec![h, 32], h * 32),
            ("tfmr.h.0.mlp.c_fc.bias", vec![32], 32),
            ("tfmr.h.0.mlp.c_proj.weight", vec![32, h], 32 * h),
            ("tfmr.h.0.mlp.c_proj.bias", vec![h], h),
        ] {
            add(&mut entries, name, shape, vec![0.0; n]);
        }
        add(
            &mut entries,
            "tfmr.h.0.attn.c_attn.weight",
            vec![h, 24],
            cattn_vals,
        );
        let views: Vec<(String, TensorView)> = entries
            .iter()
            .map(|(n, s, b)| {
                (
                    n.clone(),
                    TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let mut cfg = T3Config::turbo();
        cfg.gpt2.hidden_size = h;
        cfg.gpt2.num_hidden_layers = 1;
        cfg.gpt2.num_attention_heads = 2;
        cfg.gpt2.intermediate_size = 32;
        cfg.gpt2.max_position_embeddings = 64;
        let t3 = Gpt2T3::from_weights(cfg, &w).unwrap();
        let lin = &t3.layers[0].c_attn;
        assert_eq!(lin.weight.shape, vec![24, 8]);
        // Stored [in, out] row i, col j = i*24+j; transposed [j, i] = i*24+j.
        for j in 0..24 {
            for i in 0..8 {
                assert_eq!(lin.weight.data[j * 8 + i], (i * 24 + j) as f32);
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn turbo_config_dims() {
        let cfg = T3Config::turbo();
        assert!(cfg.is_gpt);
        assert_eq!(cfg.gpt2.hidden_size, 1024);
        assert_eq!(cfg.gpt2.num_hidden_layers, 24);
        assert_eq!(cfg.gpt2.num_attention_heads, 16);
        assert_eq!(cfg.text_tokens_dict_size, 50276);
        assert_eq!(cfg.speech_tokens_dict_size, 6563);
        assert_eq!(cfg.speech_cond_prompt_len, 375);
        assert!(!cfg.use_perceiver_resampler && !cfg.emotion_adv);
        let nano = T3Config::nano();
        assert_eq!(nano.gpt2.hidden_size, 768);
        assert_eq!(nano.gpt2.num_hidden_layers, 12);
        let g = GenerationConfig::turbo();
        assert_eq!(g.top_k, 1000);
        assert_eq!(g.min_p, 0.0);
        assert_eq!(g.cfg_weight, 0.0);
    }
}
