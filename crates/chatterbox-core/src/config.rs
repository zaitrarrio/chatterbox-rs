//! Model configuration — serde structs matching upstream hyper-parameters.
//!
//! Values are taken from `docs/UPSTREAM.md` §3–§6 (upstream
//! `src/chatterbox/models/t3/modules/t3_config.py`, `llama_configs.py`,
//! `models/s3gen/{configs,const,flow}.py`). The JSON fixture in
//! `tests/fixtures/config.json` mirrors the upstream training-config shape.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Audio constants (upstream `models/s3gen/const.py`, `s3tokenizer.py`)
// ---------------------------------------------------------------------------

/// Output sample rate (Hz).
pub const S3GEN_SR: u32 = 24_000;
/// Speech-tokenizer / voice-encoder sample rate (Hz).
pub const S3_SR: u32 = 16_000;
/// Speech tokens per second.
pub const S3_TOKEN_RATE: u32 = 25;
/// Speech vocab size (FSQ codebook 3^8).
pub const SPEECH_VOCAB_SIZE: usize = 6561;
/// SOS / EOS speech token ids.
pub const S3_SOS: i64 = 6561;
pub const S3_EOS: i64 = 6562;
/// Silence token appended by Turbo.
pub const S3GEN_SIL: i64 = 4299;
/// Turbo conditioning: first 15 s of 16 kHz ref → ≤375 prompt tokens
/// (`tts_turbo.py:ENC_COND_LEN`).
pub const TURBO_ENC_COND_LEN: usize = 15 * S3_SR as usize;
/// Turbo S3Gen ref: first 10 s of 24 kHz ref (`tts_turbo.py:DEC_COND_LEN`).
pub const TURBO_DEC_COND_LEN: usize = 10 * S3GEN_SR as usize;
/// Turbo reference audio must be longer than this many seconds
/// (upstream assert in `prepare_conditionals`).
pub const TURBO_MIN_REF_SECS: f32 = 5.0;
/// Turbo loudness target in LUFS (`norm_loudness`, pyloudnorm upstream).
pub const TURBO_TARGET_LUFS: f32 = -27.0;
/// S3Gen mel bins.
pub const S3GEN_N_MELS: usize = 80;
/// S3Gen mel hop (samples @ 24 kHz) → 50 mel fps.
pub const S3GEN_HOP: usize = 480;
/// Token:mel frame ratio.
pub const TOKEN_MEL_RATIO: usize = 2;

// ---------------------------------------------------------------------------
// T3 (text → speech tokens)
// ---------------------------------------------------------------------------

/// Llama-520M backbone config (upstream `LLAMA_520M_CONFIG_DICT`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LlamaConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// RoPE llama3 scaling: (factor, low_freq_factor, high_freq_factor,
    /// original_max_position_embeddings).
    pub rope_scaling: RopeScaling,
    pub torch_dtype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: usize,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 30,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            intermediate_size: 4096,
            max_position_embeddings: 131072,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            rope_scaling: RopeScaling {
                rope_type: "llama3".to_string(),
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            },
            torch_dtype: "bfloat16".to_string(),
        }
    }
}

impl LlamaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// GPT-2 backbone config (upstream `llama_configs.py`:
/// `GPT2_MEDIUM_CONFIG` / `GPT2_SMALL_CONFIG`, used by Turbo / Nano).
/// GPT-2 has no RoPE, no KV-head split (full MHA), GELU-new MLP
/// (intermediate = 4 × hidden), learned absolute positions (`wpe`,
/// n_positions 8196), LayerNorm eps 1e-5, all projections biased.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Gpt2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_epsilon: f64,
}

impl Gpt2Config {
    /// GPT-2-medium (Turbo): hidden 1024, 24 layers, 16 heads.
    pub fn medium() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            intermediate_size: 4096,
            vocab_size: 50276,
            max_position_embeddings: 8196,
            layer_norm_epsilon: 1e-5,
        }
    }

    /// GPT-2-small (Nano): hidden 768, 12 layers, 12 heads.
    pub fn small() -> Self {
        Self {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            vocab_size: 50276,
            max_position_embeddings: 8196,
            layer_norm_epsilon: 1e-5,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

impl Default for Gpt2Config {
    fn default() -> Self {
        Self::medium()
    }
}

/// T3 model config (upstream `T3Config`, English defaults).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct T3Config {
    pub text_tokens_dict_size: usize,
    pub start_text_token: i64,
    pub stop_text_token: i64,
    pub max_text_tokens: usize,
    pub start_speech_token: i64,
    pub stop_speech_token: i64,
    pub speech_tokens_dict_size: usize,
    pub max_speech_tokens: usize,
    pub speech_cond_prompt_len: usize,
    pub speaker_embed_size: usize,
    pub use_perceiver_resampler: bool,
    pub emotion_adv: bool,
    pub llama: LlamaConfig,
    /// True for the GPT-2 Turbo / Nano backbones (`is_gpt` in upstream
    /// `T3.__init__`, from `LLAMA_CONFIGS[name]["model_type"] == "gpt2"`).
    #[serde(default)]
    pub is_gpt: bool,
    /// GPT-2 backbone dims (medium by default); only used when `is_gpt`.
    #[serde(default)]
    pub gpt2: Gpt2Config,
}

impl Default for T3Config {
    fn default() -> Self {
        Self {
            text_tokens_dict_size: 704,
            start_text_token: 255,
            stop_text_token: 0,
            max_text_tokens: 2048,
            start_speech_token: S3_SOS,
            stop_speech_token: S3_EOS,
            speech_tokens_dict_size: 8194,
            max_speech_tokens: 4096,
            speech_cond_prompt_len: 150,
            speaker_embed_size: 256,
            use_perceiver_resampler: true,
            emotion_adv: true,
            llama: LlamaConfig::default(),
            is_gpt: false,
            gpt2: Gpt2Config::medium(),
        }
    }
}

impl T3Config {
    /// Turbo T3 config (upstream `tts_turbo.py:from_local`): GPT-2-medium,
    /// text vocab 50276 (GPT-2 BPE), speech vocab 6563, cond prompt 375,
    /// no perceiver, no emotion, `input_pos_emb=None` (GPT-2 `wpe`
    /// positions instead). Text BOS/EOS are `<|endoftext|>` (50256) per
    /// `GPT2_*_CONFIG`, but `inference_turbo` adds NO text markers — the
    /// raw BPE ids go straight in — so these are documentation only.
    pub fn turbo() -> Self {
        Self {
            text_tokens_dict_size: 50276,
            start_text_token: 50256,
            stop_text_token: 50256,
            max_text_tokens: 2048,
            start_speech_token: S3_SOS,
            stop_speech_token: S3_EOS,
            speech_tokens_dict_size: 6563,
            max_speech_tokens: 1000,
            speech_cond_prompt_len: 375,
            speaker_embed_size: 256,
            use_perceiver_resampler: false,
            emotion_adv: false,
            llama: LlamaConfig::default(),
            is_gpt: true,
            gpt2: Gpt2Config::medium(),
        }
    }

    /// Nano T3 config: same as Turbo with the GPT-2-small backbone.
    pub fn nano() -> Self {
        let mut cfg = Self::turbo();
        cfg.gpt2 = Gpt2Config::small();
        cfg
    }

    /// Conditioning prefix length: speaker (1) + perceiver (32) + emotion (1).
    pub fn cond_prefix_len(&self) -> usize {
        if self.use_perceiver_resampler {
            34
        } else {
            1
        }
    }
}

// ---------------------------------------------------------------------------
// S3Gen (speech tokens → mel → wav)
// ---------------------------------------------------------------------------

/// S3Gen / flow config (upstream `flow.py`, `flow_matching.py`, `decoder.py`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct S3GenConfig {
    /// Conformer encoder output size.
    pub encoder_output_size: usize,
    pub encoder_num_heads: usize,
    pub encoder_num_blocks: usize,
    pub encoder_linear_units: usize,
    /// Mel bins (decoder in/out channels).
    pub mel_bins: usize,
    /// CFM inference steps (10 standard, 2 Turbo meanflow).
    pub cfm_steps: usize,
    /// CFM inference CFG rate.
    pub inference_cfg_rate: f32,
    /// X-vector embedding size (CAMPPlus).
    pub xvec_size: usize,
    /// Pre-lookahead length (frames dropped at finalize=False).
    pub pre_lookahead_len: usize,
    /// Meanflow mode (Turbo / Nano, upstream `S3Gen(meanflow=True)`):
    /// 2-step `basic_euler`, no cosine remap, no CFG, time-embed mixer.
    #[serde(default)]
    pub meanflow: bool,
}

impl Default for S3GenConfig {
    fn default() -> Self {
        Self {
            encoder_output_size: 512,
            encoder_num_heads: 8,
            encoder_num_blocks: 6,
            encoder_linear_units: 2048,
            mel_bins: S3GEN_N_MELS,
            cfm_steps: 10,
            inference_cfg_rate: 0.7,
            xvec_size: 192,
            pre_lookahead_len: 3,
            meanflow: false,
        }
    }
}

impl S3GenConfig {
    /// Turbo / Nano S3Gen config: meanflow, 2 CFM steps, CFG rate unused
    /// (kept at 0.7 in the struct; the meanflow path never reads it).
    pub fn meanflow() -> Self {
        Self {
            cfm_steps: 2,
            meanflow: true,
            ..Default::default()
        }
    }
}

/// HiFT vocoder config (upstream `hifigan.py`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VocoderConfig {
    pub sampling_rate: u32,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub in_channels: usize,
    pub base_channels: usize,
    pub nb_harmonics: usize,
    pub audio_limit: f32,
    pub istft_n_fft: usize,
    pub istft_hop: usize,
}

impl Default for VocoderConfig {
    fn default() -> Self {
        Self {
            sampling_rate: S3GEN_SR,
            upsample_rates: vec![8, 5, 3],
            upsample_kernel_sizes: vec![16, 11, 7],
            in_channels: S3GEN_N_MELS,
            base_channels: 512,
            nb_harmonics: 8,
            audio_limit: 0.99,
            istft_n_fft: 16,
            istft_hop: 4,
        }
    }
}

/// Voice encoder config (upstream `voice_encoder/config.py`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceEncoderConfig {
    pub num_mels: usize,
    pub sample_rate: u32,
    pub speaker_embed_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub partial_frames: usize,
}

impl Default for VoiceEncoderConfig {
    fn default() -> Self {
        Self {
            num_mels: 40,
            sample_rate: S3_SR,
            speaker_embed_size: 256,
            hidden_size: 256,
            num_layers: 3,
            partial_frames: 160,
        }
    }
}

// ---------------------------------------------------------------------------
// Generation / sampling defaults (upstream `tts.py`, `t3.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GenerationConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub cfg_weight: f32,
    /// `exaggeration` — scalar fed to the emotion Linear(1→1024).
    pub emotion_adv: f32,
    pub max_new_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 0, // 0 = disabled (English path has no top-k)
            min_p: 0.05,
            repetition_penalty: 1.2,
            cfg_weight: 0.5,
            emotion_adv: 0.5,
            max_new_tokens: 1000,
        }
    }
}

impl GenerationConfig {
    /// Turbo / Nano generation defaults (upstream `tts_turbo.py:generate`
    /// + `t3.py:inference_turbo`).
    ///
    /// Temperature 0.8, top_p 0.95, top_k 1000, repetition penalty 1.2,
    /// NO min_p, NO CFG, NO exaggeration — all three are warned-and-ignored
    /// upstream.
    pub fn turbo() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 1000,
            min_p: 0.0,
            repetition_penalty: 1.2,
            cfg_weight: 0.0,
            emotion_adv: 0.0,
            max_new_tokens: 1000,
        }
    }
}

/// Whole-pipeline config: one struct the CLI / wasm API carry around.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ChatterboxConfig {
    pub t3: T3Config,
    pub s3gen: S3GenConfig,
    pub vocoder: VocoderConfig,
    pub voice_encoder: VoiceEncoderConfig,
    pub generation: GenerationConfig,
}

impl ChatterboxConfig {
    /// Turbo pipeline config (GPT-2-medium T3 + meanflow S3Gen).
    pub fn turbo() -> Self {
        Self {
            t3: T3Config::turbo(),
            s3gen: S3GenConfig::meanflow(),
            generation: GenerationConfig::turbo(),
            ..Default::default()
        }
    }

    /// Nano pipeline config (GPT-2-small T3 + meanflow S3Gen).
    pub fn nano() -> Self {
        Self {
            t3: T3Config::nano(),
            s3gen: S3GenConfig::meanflow(),
            generation: GenerationConfig::turbo(),
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_upstream() {
        let t3 = T3Config::default();
        assert_eq!(t3.llama.hidden_size, 1024);
        assert_eq!(t3.llama.num_hidden_layers, 30);
        assert_eq!(t3.llama.num_attention_heads, 16);
        assert_eq!(t3.llama.intermediate_size, 4096);
        assert_eq!(t3.llama.rope_theta, 500_000.0);
        assert_eq!(t3.speech_tokens_dict_size, 8194);
        assert_eq!(t3.cond_prefix_len(), 34);
        assert_eq!(S3GEN_SR, 24_000);
        assert_eq!(SPEECH_VOCAB_SIZE, 6561);
        let g = GenerationConfig::default();
        assert_eq!(g.temperature, 0.8);
        assert_eq!(g.cfg_weight, 0.5);
    }

    #[test]
    fn config_json_roundtrip() {
        let cfg = ChatterboxConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: ChatterboxConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }
}
