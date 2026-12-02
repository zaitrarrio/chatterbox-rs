//! Tensor-shape tests for every model module with tiny random weights.
//!
//! These run on CPU with small dims (a 2-layer T3, tiny perceiver, etc.)
//! and assert exact shapes — the same discipline as fastwan's
//! `check` (every kernel vs the CPU reference), applied here to module
//! shapes. No test requires downloaded weights.

use chatterbox_core::audio::{log_mel_128, log_mel_80_s3gen, power_mel_40};
use chatterbox_core::conditioning::{PerceiverResampler, VoiceEncoder};
use chatterbox_core::config::{ChatterboxConfig, GenerationConfig, T3Config};
use chatterbox_core::nn::{Embedding, Linear};
use chatterbox_core::quant::{dequantize_q8, quantize_q8_row};
use chatterbox_core::s3gen::{cfm_euler, cosine_t_remap};
use chatterbox_core::s3tokenizer::{fsq_decode, fsq_encode};
use chatterbox_core::sampling::Rng;
use chatterbox_core::t3::{T3Cond, T3};
use chatterbox_core::Tensor;

fn tiny_t3() -> T3 {
    let mut cfg = T3Config::default();
    cfg.llama.num_hidden_layers = 2;
    T3::random(cfg, 7)
}

#[test]
fn t3_prefill_and_logits_shapes() {
    let t3 = tiny_t3();
    let x = Tensor::rand(vec![1, 6, 1024], 1, -0.05, 0.05);
    let out = t3.forward_prefill(&x).unwrap();
    assert_eq!(out.shape, vec![1, 6, 1024]);
    let logits = t3.speech_logits_last(&out).unwrap();
    assert_eq!(logits.len(), 8194);
}

#[test]
fn t3_generate_short_text_terminates() {
    let t3 = tiny_t3();
    let cond = T3Cond {
        speaker_emb: Tensor::zeros(vec![256]),
        cond_prompt_speech_emb: Tensor::zeros(vec![1, 32, 1024]),
        emotion_adv: 0.5,
    };
    let gen = GenerationConfig {
        max_new_tokens: 4,
        ..Default::default()
    };
    let toks = t3.generate(&[42, 43], &cond, &gen, 99).unwrap();
    assert!(toks.len() <= 4);
}

#[test]
fn perceiver_and_voice_encoder_shapes() {
    let p = PerceiverResampler::zeros(1024, 32, 4);
    let prompt = Tensor::rand(vec![1, 37, 1024], 2, -0.1, 0.1);
    assert_eq!(p.forward(&prompt).unwrap().shape, vec![1, 32, 1024]);

    let ve = VoiceEncoder::zeros(Default::default());
    let mel = vec![vec![0.02f32; 40]; 200];
    let emb = ve.embed_mel(&mel).unwrap();
    assert_eq!(emb.shape, vec![256]);
}

#[test]
fn linear_and_embedding_shapes() {
    let lin = Linear::zeros(16, 8, true);
    let x = Tensor::rand(vec![5, 16], 3, -1.0, 1.0);
    assert_eq!(lin.forward(&x).unwrap().shape, vec![5, 8]);
    let emb = Embedding::new(Tensor::rand(vec![100, 16], 4, -0.1, 0.1)).unwrap();
    assert_eq!(
        emb.forward_ids(&[vec![0, 99]]).unwrap().shape,
        vec![1, 2, 16]
    );
}

#[test]
fn mel_frontend_shapes() {
    let sig16: Vec<f32> = (0..16_000)
        .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    assert_eq!(power_mel_40(&sig16)[0].len(), 40);
    assert_eq!(log_mel_128(&sig16)[0].len(), 128);
    let sig24: Vec<f32> = (0..24_000)
        .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 24_000.0).sin())
        .collect();
    assert_eq!(log_mel_80_s3gen(&sig24).shape[1], 80);
}

#[test]
fn fsq_codebook_bounds() {
    let latent = Tensor::rand(vec![50, 8], 5, -3.0, 3.0);
    let toks = fsq_encode(&latent).unwrap();
    assert_eq!(toks.len(), 50);
    assert!(toks.iter().all(|&t| (0..6561).contains(&t)));
    for &t in &toks {
        let dec = fsq_decode(t);
        assert!(dec.iter().all(|&x| (-1.0..=1.0).contains(&x)));
    }
}

#[test]
fn cfm_loop_produces_mel_shape() {
    let mut rng = Rng::new(3);
    let mel = cfm_euler(vec![1, 80, 6], 10, 0.7, &mut rng, |x, _t| {
        Ok((x.mul_scalar(-0.1), Tensor::zeros(x.shape.clone())))
    })
    .unwrap();
    assert_eq!(mel.shape, vec![1, 80, 6]);
    assert!((cosine_t_remap(0.0) - 0.0).abs() < 1e-6);
    assert!((cosine_t_remap(1.0) - 1.0).abs() < 1e-6);
}

#[test]
fn q8_quantize_dequantize_roundtrip() {
    let row: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).sin()).collect();
    let (codes, scales) = quantize_q8_row(&row);
    let back = dequantize_q8(&codes, &scales);
    let err: f32 = row
        .iter()
        .zip(back.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(err < 0.01, "q8 err {err}");
}

#[test]
fn config_defaults_are_upstream() {
    let cfg = ChatterboxConfig::default();
    assert_eq!(cfg.t3.llama.hidden_size, 1024);
    assert_eq!(cfg.s3gen.cfm_steps, 10);
    assert_eq!(cfg.vocoder.upsample_rates, vec![8, 5, 3]);
    assert_eq!(cfg.generation.temperature, 0.8);
}
