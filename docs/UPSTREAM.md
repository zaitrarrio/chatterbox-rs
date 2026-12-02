# Upstream Chatterbox — Research Notes

Research for the **chatterbox-rs** Rust port. Upstream: https://github.com/resemble-ai/chatterbox
(`chatterbox-tts` 0.1.7, Python ≥ 3.10).

- Clone used: `~/workspace/chatterbox-rs/upstream-research/chatterbox`, shallow `--depth 1`,
  HEAD commit `ab55923` ("Update README (#581)").
- **Status (per upstream README, Aug 2026): Chatterbox is retired research and no longer
  maintained.** The code stays public as an archive. Expect no upstream fixes.
- License: **MIT** (see `LICENSE`, Copyright (c) 2025 Resemble AI). HF model cards also say
  `license: mit`. Caveat: subcomponents carry their own licenses — S3Gen is adapted from
  CosyVoice (**Apache 2.0**), the HiFT vocoder / F0 predictor from CosyVoice / HiFTNet
  (**Apache 2.0**), the voice encoder from Real-Time-Voice-Cloning (**MIT**). A Rust port that
  re-implements these algorithms from the source should keep the Apache-2.0 notices for the
  CosyVoice-derived parts.

## 1. Architecture overview

```
                          ┌─ reference audio (wav, any sr) ─────────────────┐
                          │                                                 │
                          │  ┌─ 16 kHz ──► VoiceEncoder ──► speaker_emb (256)
                          │  │   (GE2E 3-layer LSTM, L2-normed)
                          │  │
                          │  ├─ 16 kHz ──► S3TokenizerV2 ──► cond prompt
                          │  │   speech tokens (≤150, 25 tok/s)
                          │  │
                          │  └─ 24 kHz ──► mel (80 bins) + CAMPPlus x-vector
                          │      + S3TokenizerV2 tokens ──► S3Gen ref dict
                          │
text ──► punc_norm ──► text tokenizer ──► T3 (Llama-520M / GPT-2) ──► speech tokens (25 tok/s)
                                                              │
                                                              ▼
                                              S3Gen: tokens ──► Conformer encoder (×2 upsample)
                                                              ──► Conditional CFM U-Net (Euler, 10 steps)
                                                              ──► mel (80 bins, 50 fps, 24 kHz)
                                                              ──► HiFT vocoder (NSF + iSTFT)
                                                              ──► WAV 24 kHz ──► Perth watermark
```

Pipeline stages and the files that implement them:

| Stage | Upstream file(s) | Output |
|---|---|---|
| Text tokenize | `src/chatterbox/models/tokenizers/tokenizer.py` (`EnTokenizer`, `MTLTokenizer`) | int token ids |
| T3 text→speech tokens | `src/chatterbox/models/t3/t3.py`, `modules/{t3_config,cond_enc,perceiver,learned_pos_emb}.py`, `llama_configs.py` | S3 speech tokens, 25 tok/s |
| Speech tokenize (ref + VC source) | `src/chatterbox/models/s3tokenizer/s3tokenizer.py` + **external pip package `s3tokenizer` 0.3.0** (`S3TokenizerV2`, FSQ) | S3 speech tokens |
| Voice encoder | `src/chatterbox/models/voice_encoder/{voice_encoder,config,melspec}.py` | speaker embedding, 256-d |
| S3Gen token→mel | `src/chatterbox/models/s3gen/{s3gen,flow,flow_matching,decoder}.py`, `transformer/upsample_encoder.py`, `xvector.py`, `matcha/*` | mel, 80 bins @ 50 fps |
| Vocoder mel→wav | `src/chatterbox/models/s3gen/{hifigan,f0_predictor}.py` | WAV @ 24 kHz |
| Orchestration | `src/chatterbox/{tts,mtl_tts,tts_turbo,vc}.py` | `ChatterboxTTS`, `ChatterboxMultilingualTTS`, `ChatterboxTurboTTS`, `ChatterboxVC` |
| Watermark | external `resemble-perth` package (`perth.PerthImplicitWatermarker`) | watermarked WAV |

Entry points: `ChatterboxTTS.from_pretrained(device)` downloads from `ResembleAI/chatterbox`;
`ChatterboxTurboTTS.from_pretrained(device, nano=False)` from `ResembleAI/chatterbox-turbo` /
`ResembleAI/chatterbox-nano`; `ChatterboxMultilingualTTS.from_pretrained(device, t3_model="v3")`
from `ResembleAI/chatterbox`; `ChatterboxVC` needs only S3Gen (+ optional `conds.pt`).

## 2. Global audio constants (exact)

| Constant | Value | Where |
|---|---|---|
| Output sample rate `S3GEN_SR` | **24,000 Hz** | `models/s3gen/const.py` |
| Tokenizer / voice-encoder sample rate `S3_SR` | **16,000 Hz** | `models/s3tokenizer/s3tokenizer.py` |
| S3 token rate `S3_TOKEN_RATE` | **25 tokens/s** (40 ms/token) | same |
| S3 mel hop `S3_HOP` | 160 samples @ 16 kHz = 100 frames/s | same |
| S3 token hop `S3_TOKEN_HOP` | 640 samples = 4 mel frames per token | same |
| Speech vocab `SPEECH_VOCAB_SIZE` | **6561** (= 3^8, FSQ codebook) | same |
| S3 SOS / EOS token ids | 6561 / 6562 (`SOS = SPEECH_VOCAB_SIZE`, `EOS = +1`) | `models/s3tokenizer/__init__.py` |
| Silence token `S3GEN_SIL` | **4299** (3 appended at end by Turbo) | `models/s3gen/const.py` |
| S3Gen mel | **80 bins**, n_fft 1920, hop 480, win 1920, fmin 0, fmax 8000, center=False, log compression | `models/s3gen/utils/mel.py` |
| S3Gen mel frame rate | 24000 / 480 = **50 fps** → token:mel ratio **2** (`token_mel_ratio=2`) | `models/s3gen/flow.py` |
| T3 cond prompt (English) | first **6 s** of 16 kHz ref (`ENC_COND_LEN = 6 * S3_SR`), truncated to **150 tokens** | `tts.py`, `t3_config.py` |
| S3Gen cond prompt | first **10 s** of 24 kHz ref (`DEC_COND_LEN = 10 * S3GEN_SR`) | `tts.py` |
| Turbo T3 cond prompt | first **15 s** of 16 kHz ref, truncated to **375 tokens** | `tts_turbo.py` |

## 3. T3 — text-to-speech-token transformer

`src/chatterbox/models/t3/t3.py` (+ `modules/t3_config.py`, `llama_configs.py`).

### 3.1 Config (`T3Config`, English default)

| Field | English | Multilingual | Turbo / Nano |
|---|---|---|---|
| `text_tokens_dict_size` | 704 | 2454 | 50276 (GPT-2 BPE) |
| `start_text_token` / `stop_text_token` | 255 / 0 | 255 / 0 | (GPT-2: `<\|endoftext\|>` as BOS/EOS/PAD) |
| `max_text_tokens` | 2048 | 2048 | — (yaml says 402; code uses `T3Config` defaults) |
| `start_speech_token` / `stop_speech_token` | 6561 / 6562 | 6561 / 6562 | 6561 / 6562 |
| `speech_tokens_dict_size` | **8194** | 8194 | **6563** |
| `max_speech_tokens` | 4096 | 4096 | 1000 (`max_gen_len` in `inference_turbo`) |
| `llama_config_name` | `Llama_520M` | `Llama_520M` | `GPT2_medium` / `GPT2_small` |
| `input_pos_emb` | `"learned"` | `"learned"` | `None` (backbone handles positions) |
| `speech_cond_prompt_len` | 150 | 150 | 375 |
| `speaker_embed_size` | 256 | 256 | 256 |
| `use_perceiver_resampler` | True | True | **False** |
| `emotion_adv` | True | True | **False** |

Note: English `speech_tokens_dict_size` is 8194 although only ids 0..6562 are ever used
(6561 speech tokens + SOS 6561 + EOS 6562); the extra rows are dead weight in the checkpoint.

### 3.2 Backbone — Llama-520M (`LLAMA_520M_CONFIG_DICT`)

A HF `LlamaModel` (not `LlamaForCausalLM`): hidden_size **1024**, **30 layers**,
**16 attention heads**, head_dim **64**, intermediate_size **4096**, 16 KV heads (no GQA),
`rope_theta=500000.0`, RoPE scaling `llama3` (factor 8.0, high_freq_factor 4.0,
low_freq_factor 1.0, original_max_position_embeddings 8192), `max_position_embeddings=131072`,
`rms_norm_eps=1e-5`, `hidden_act="silu"`, `attention_bias=False`, `mlp_bias=False`,
`tie_word_embeddings=False`, `torch_dtype="bfloat16"`, `attn_implementation="sdpa"`.
`vocab_size=8` in the dict is a dummy — the backbone is fed `inputs_embeds` directly, never
token ids, so its own embedding matrix is unused (Turbo explicitly `del t3.tfmr.wte`).

Custom input/output layers replace the LM head:
- `text_emb`: `Embedding(704 or 2454, 1024)`; `speech_emb`: `Embedding(8194 or 6563, 1024)`.
- `text_head`: `Linear(1024, text_vocab, bias=False)`; `speech_head`: `Linear(1024, speech_vocab,
  bias=is_gpt)` (bias only for the GPT-2 variants).
- Learned position embeddings (`LearnedPositionEmbeddings`, N(0, 0.02) init): text table length
  `max_text_tokens + 2 = 2050`, speech table length `max_speech_tokens + 2 + 2 = 4100`.
  During inference, each generated token gets `speech_pos_emb.get_fixed_embedding(step)`.

### 3.3 Conditioning (`T3CondEnc`, `modules/cond_enc.py`)

`T3Cond` fields: `speaker_emb` (B, 256), `cond_prompt_speech_tokens` / `cond_prompt_speech_emb`,
`emotion_adv` (default 0.5, scalar). `T3CondEnc.forward` concatenates, in order:

1. Speaker: `Linear(256 → 1024)` → **(B, 1, 1024)**.
2. CLAP: **not implemented** — asserts `clap_emb is None`, contributes 0 tokens.
3. Cond prompt speech: `speech_emb(tokens)` + learned speech pos emb, then (English/MTL only)
   **Perceiver resampler** → **(B, 32, 1024)**.
4. Emotion: `Linear(1 → 1024, bias=False)` on scalar `emotion_adv` → **(B, 1, 1024)**.

Total conditioning prefix = **1 + 0 + 32 + 1 = 34 tokens** (English/MTL), or 1 token (Turbo:
no perceiver, no emotion — just the speaker projection; the raw prompt tokens are still
embedded and passed through, un-resampled, as `cond_prompt_speech_emb`).

Input sequence to the backbone: `[cond (34) | text tokens (+SOT/EOT) | speech tokens]`,
all as embeddings summed with learned position embeddings (text and speech use separate tables).

### 3.4 Perceiver resampler (`modules/perceiver.py`)

- Learnable query: `pre_attention_query` **(1, 32, 1024)**, uniform init ±sqrt(3)·sqrt(2/64).
- `AttentionBlock2`: LayerNorm → separate `to_q/to_k/to_v` Linear(1024→1024) → multi-head
  attention (4 heads, head_dim 256, dropout 0.1/0.2) → `proj_out` Linear → residual.
  Flash attention enabled by default (`flash_attention=True`).
- Forward: cross-attention `attn(query, h)` then self-attention `attn(pre_att, pre_att)`.
  No relative position bias in the instantiated path (`relative_pos_embeddings=False`).

### 3.5 Inference (`T3.inference`, English/MTL)

Hand-rolled autoregressive loop with KV cache (the HF `generate` path via
`T3HuggingfaceBackend` exists in `inference/t3_hf_backend.py` but is commented out in `t3.py`):

- Batch size **2** for classifier-free guidance: row 0 = conditional, row 1 = unconditional
  (text embeddings zeroed when `cfg_weight > 0`, `prepare_input_embeds` line `text_emb[1].zero_()`).
- Initial forward over `[cond | text | BOS speech token]`; then one token per step, KV-cached.
- Logits combine: `logits = cond + cfg_weight * (cond - uncond)`, default `cfg_weight=0.5`.
- Logits processors in order: `RepetitionPenaltyLogitsProcessor(penalty=1.2)` → temperature
  divide (default 0.8) → `MinPLogitsWarper(min_p=0.05)` → `TopPLogitsWarper(top_p=0.95)`.
  `top_p` default is **1.0** in `ChatterboxTTS.generate` (0.95 inside `T3.inference` signature).
- Sample with `torch.multinomial(softmax(logits))`; stop on EOS 6562; `max_new_tokens=1000`.
- Caller (`tts.py`) then: keep batch 0 only, `drop_invalid_tokens` (drop SOS/EOS, keep ids
  `< 6561`), feed to S3Gen.

### 3.6 Turbo inference (`T3.inference_turbo`)

No CFG, no learned pos emb, no perceiver/emotion. Logits processors:
temperature (0.8) → `TopKLogitsWarper(top_k=1000)` → `TopPLogitsWarper(top_p=0.95)` →
repetition penalty 1.2. `max_gen_len=1000`. GPT-2 backbone (`GPT2_medium`: n_layer **24**,
n_embd **1024**, n_head **16**; `GPT2_small` for Nano: n_layer **12**, n_embd **768**,
n_head **12**; both n_positions/n_ctx 8196, vocab 50276, GELU-new, layer_norm_epsilon 1e-5).
Turbo `generate()` appends 3 silence tokens (4299) after the speech tokens and calls
S3Gen with `n_cfm_timesteps=2`.

## 4. S3TokenizerV2 — speech tokenizer (reference audio → tokens)

`src/chatterbox/models/s3tokenizer/s3tokenizer.py` wraps the **external pip package
`s3tokenizer` 0.3.0** (`s3tokenizer.model_v2.S3TokenizerV2`, checkpoint name
`"speech_tokenizer_v2_25hz"` — its weights live **inside `s3gen.safetensors`**, loaded with
`strict=False`, ignoring missing `_mel_filters` / `window` buffers).

- Input mel: 16 kHz, n_fft **400**, hop **160**, Hann window, **128 mels** (`ModelConfig.n_mels=128`).
  `log_mel_spectrogram`: `log10(clamp(mel, 1e-10))`, clamp to `max - 8.0`, then `(x + 4.0) / 4.0`.
- Encoder (`AudioEncoderV2`): Conv1d(128→1280, k3, stride 2) → GELU → Conv1d(1280→1280, k3,
  stride 2) → GELU → **6** `ResidualAttentionBlock`s, n_state **1280**, n_head **20**,
  RoPE (`precompute_freqs_cis(dim=64, end=2048, theta=10000)`). Stride 2×2 = 4× downsample:
  100 mel fps → **25 tokens/s**.
- Quantizer: **FSQ** (`FSQCodebook(dim=1280, level=3)`), codebook size **3^8 = 6561**.
  Output token ids are the flattened FSQ codes.
- `forward(wavs, max_len)`: pads wav to a multiple of 40 ms, truncates mel to `max_len * 4`
  frames, `quantize` returns `(tokens, token_lens)`. Long audio (>30 s / 3000 frames) uses a
  sliding-window path (`_quantize_mixed_batch`).

## 5. VoiceEncoder — speaker embedding

`src/chatterbox/models/voice_encoder/{voice_encoder.py, config.py, melspec.py}`.
Adapted from Real-Time-Voice-Cloning (GE2E). **Not used at synthesis time except from a
reference clip** — `conds.pt` ships precomputed embeddings for the built-in voice.

- Config: `num_mels=40`, `sample_rate=16000`, `speaker_embed_size=256`, `ve_hidden_size=256`,
  `ve_partial_frames=160`, `ve_final_relu=True`, `n_fft=400`, `hop_size=160`, `win_size=400`,
  `fmin=0`, `fmax=8000`, `mel_power=2.0`, `mel_type="amp"` (NOT dB), `normalized_mels=False`,
  `preemphasis=0.0`, `stft_magnitude_min=1e-4`.
- Network: **3-layer LSTM** (input 40, hidden 256, `batch_first=True`) → take last-layer final
  hidden state → `Linear(256 → 256)` → ReLU → **L2-normalize** → (B, 256).
  (`similarity_weight=10.0`, `similarity_bias=-5.0` parameters exist but are unused at inference.)
- `embeds_from_wavs`: resample to 16 kHz (kaiser_fast), trim silence (`librosa.effects.trim`,
  top_db=20), mel per utterance, split into overlapping partials (160 frames, 50% overlap,
  `rate=1.3` → frame_step ≈ 123), embed each partial, mean-pool partials, L2-normalize.
  `ChatterboxTTS` then means over the (single) utterance embedding.
- Mel is computed with librosa STFT, `center=True`, `pad_mode="reflect"`, magnitude **squared**
  (`mel_power=2.0`) — note the mel here is a power mel, un-normalized, values in [0, ∞).

## 6. S3Gen — speech tokens → mel → waveform

`src/chatterbox/models/s3gen/s3gen.py`. `S3Gen` is `S3Token2Wav(S3Token2Mel)`.
Derived from CosyVoice (Apache 2.0). Batch size is effectively **1** throughout.

### 6.1 Reference embedding (`S3Token2Mel.embed_ref`)

Given a ≤10 s, 24 kHz reference wav, returns `ref_dict`:
- `prompt_token`: S3TokenizerV2 tokens of the 16 kHz resample, shape (1, T_tok).
- `prompt_token_len`: (1,) lengths.
- `prompt_feat`: 24 kHz mel (80 bins, hop 480) transposed to (1, T_mel, 80). If
  `T_mel != 2 * T_tok`, tokens are truncated to `T_mel // 2`.
- `prompt_feat_len`: None.
- `embedding`: **CAMPPlus** x-vector of the 16 kHz wav, shape (1, **192**).

### 6.2 CAMPPlus x-vector (`xvector.py`)

- `FCM` head: feat_dim 80 → `out_channels = m_channels * (feat_dim // 8)` with m_channels 32
  → 320 channels.
- TDNN(320→128, k5, stride 2) then 3 `CAMDenseTDNNBlock`s: (12 layers, k3, dil 1),
  (24 layers, k3, dil 2), (16 layers, k3, dil 2), growth_rate **32**, bn_size 4, with
  `TransitLayer` halving channels after each block; `StatsPool` (mean+std) → `DenseLayer`
  → **192-d** embedding. `memory_efficient=False` at inference (disables checkpointing).

### 6.3 Flow (`flow.py`: `CausalMaskedDiffWithXvec`)

- Token embedding: `Embedding(6561, 512)`; prompt tokens and generated tokens concatenated.
- `spk_embed_affine_layer`: `Linear(192 → 80)` on the L2-normalized x-vector.
- Encoder: `UpsampleConformerEncoder` — output_size **512**, **8 heads**, linear_units **2048**,
  **6 blocks**, `normalize_before=True`, input_layer `linear`, pos_enc `rel_pos_espnet`,
  self-attention `rel_selfattn`, `use_cnn_module=False`, activation Swish, plus a
  `PreLookaheadLayer(channels=512, pre_lookahead_len=3)` and a ×2 nearest-neighbor upsample
  (token 25 Hz → mel 50 Hz). `encoder_proj`: `Linear(512 → 80)`.
- At inference with `finalize=False` (streaming), the last `pre_lookahead_len * token_mel_ratio
  = 3 * 2 = 6` mel frames are dropped; the sync path always uses `finalize=True`.
- Decoder input `mu` (B, 80, T_mel) is the projected encoder output; `conds` (B, 80, T_mel)
  is the prompt mel in the first `mel_len1` frames, zeros elsewhere; the prompt region of the
  output mel is discarded (`feat[:, :, mel_len1:]`).

### 6.4 CFM decoder (`flow_matching.py`: `CausalConditionalCFM`, `decoder.py`: `ConditionalDecoder`)

- `CFM_PARAMS`: `sigma_min=1e-6`, solver `euler`, `t_scheduler="cosine"`,
  `training_cfg_rate=0.2`, **`inference_cfg_rate=0.7`**, `reg_loss_type="l1"`.
- Inference: `z ~ N(0, I)` (B, 80, T); `t_span = linspace(0, 1, n+1)` remapped by cosine
  `t → 1 - cos(t·π/2)`; **n = 10 Euler steps** (standard) or **n = 2** (Turbo meanflow).
  Each step duplicates the batch (2B) for CFG: row 0 conditional (mu/spks/cond present),
  row 1 unconditional (mu/spks/cond zeroed); `dxdt = (1 + 0.7)·dxdt_cond − 0.7·dxdt_uncond`;
  `x += (r − t)·dxdt`. Meanflow mode (`meanflow=True`, Turbo/Nano) uses `basic_euler`
  (no CFG, no cosine remap) with a time-mixer on `(t, r)` embeddings, and starts from a
  pre-noised mel when `noised_mels` is given.
- `ConditionalDecoder` (U-Net 1D, causal): `in_channels=320` = concat[x(80) | mu(80) |
  spks(80) | cond(80)], `out_channels=80`. `channels=[256]` (single down/up level),
  `n_blocks=4` transformer blocks per stage, `num_mid_blocks=12`, `num_heads=8`,
  `attention_head_dim=64`, GELU, dropout 0. Time embedding: `SinusoidalPosEmb(320)` →
  `TimestepEmbedding(320 → 1024, silu)`. Causal convolutions (`CausalConv1d`, left-pad k−1),
  `CausalResnetBlock1D` (Conv → LayerNorm → Mish), `BasicTransformerBlock` (Matcha).
  Final: `CausalBlock1D` → `Conv1d(256 → 80, k1)`.

### 6.5 HiFT vocoder (`hifigan.py`: `HiFTGenerator`, `f0_predictor.py`)

HiFTNet: neural source-filter + iSTFTNet. Instantiated with `sampling_rate=24000`,
`upsample_rates=[8, 5, 3]` (120×), `upsample_kernel_sizes=[16, 11, 7]`,
`source_resblock_kernel_sizes=[7, 7, 11]`, dilations `[[1,3,5]] × 3`,
`istft_params={n_fft: 16, hop_len: 4}` (4×) → total upsample **480×** = mel hop.
`in_channels=80`, `base_channels=512`, `nb_harmonics=8`, `audio_limit=0.99`.

- F0 predictor (`ConvRNNF0Predictor`): 5× weight-normed `Conv1d(80→512, k3, p1)` + ELU
  (first layer 80→512, rest 512→512), then `Linear(512 → 1)`, `abs()` → F0 in Hz, shape (B, T_mel).
- Source (`SourceModuleHnNSF` / `SineGen`): F0 upsampled ×480 → sine harmonics
  (sine_amp 0.1, noise_std 0.003, voiced_threshold **10 Hz**), merged by
  `Linear(9 → 1)` + Tanh; parallel noise branch `randn * 0.1/3`.
- Generator: `conv_pre` Conv1d(80→512, k7) → 3 upsample stages (ConvTranspose1d, channels
  512→256→128→64) each fused with a downsampled source signal (`source_downs` /
  `ResBlock`) and 3 `ResBlock`s (kernels [3,7,11], dilations [1,3,5], **Snake** activation
  `x + sin²(αx)/α`) averaged → `conv_post` Conv1d(64→18, k7) → magnitude `exp(x[:, :9])`,
  phase `sin(x[:, 9:])` → **iSTFT** (n_fft 16, hop 4, Hann) → clamp ±0.99.
  All convs are **weight-normed** (must be reparameterized or fused at load: `weight_g`/`weight_v`).
- Post-processing in `S3Token2Wav`: first 40 ms faded in with a cosine `trim_fade`
  (`n_trim = 24000 // 50 = 480` samples, 2·n_trim buffer) to suppress reference spillover.
  Output wav is float32 in [−0.99, 0.99].

## 7. Text tokenizers

### English — `EnTokenizer`
- HF `tokenizers` `Tokenizer` loaded from `tokenizer.json` (25,470 bytes). Vocab size **704**.
- `encode`: replace `' '` with literal `"[SPACE]"`, then BPE/word-level encode. Special tokens:
  `[START]` (id 255 = `start_text_token`), `[STOP]` (id 0), `[UNK]`, `[SPACE]`, `[PAD]`,
  `[SEP]`, `[CLS]`, `[MASK]`. `text_to_tokens` returns `IntTensor` (B=1, T).
- `punc_norm` (in each `tts*.py`): capitalize first letter, collapse whitespace, replace
  `...`/`…` → `", "`, `:`/`;` → `","`, ` - ` → `", "`, em/en dashes → `"-"`, curly quotes →
  straight, append `"."` if no sentence-ending punctuation (`. ! ? - ,`).

### Multilingual — `MTLTokenizer`
- Vocab file `grapheme_mtl_merged_expanded_v1.json` (69,989 bytes), vocab size **2454**.
- `preprocess_text`: lowercase + NFKD normalize. Language-specific preprocessing:
  - `zh`: pkuseg segmentation + **Cangjie** encoding (`Cangjie5_TC.json`, 1,920,163 bytes;
    each CJK char → `[cj_X]...[cj_.]` tokens).
  - `ja`: pykakasi kanji→hiragana, then NFKD.
  - `he`: `dicta_onnx` diacritization (optional dep, not in pyproject — may be absent).
  - `ko`: Hangul syllable → Jamo decomposition (pure Python).
  - `ru`: `russian_text_stresser` (optional dep, not in pyproject).
- Language token prepended: `"[fr]"` etc. before tokenization. `generate()` requires
  `language_id`; 23 languages: ar da de el en es fi fr he hi it ja ko ms nl no pl pt ru sv sw
  tr zh. `ChatterboxMultilingualTTS.from_local` loads **`.pt`** files (`ve.pt`, `s3gen.pt`)
  while `from_pretrained` downloads the same names — note the English class loads
  `.safetensors` instead.

### Turbo / Nano — GPT-2 BPE
- `transformers.AutoTokenizer` from the repo: `vocab.json` (999,186 bytes) + `merges.txt`
  (456,318 bytes) + `tokenizer_config.json` + `special_tokens_map.json` + `added_tokens.json`.
  Vocab **50276**; BOS/EOS/PAD/UNK all `<|endoftext|>`. Paralinguistic tags (`[laugh]`,
  `[chuckle]`, `[cough]`, …) are plain text in the prompt — no special handling in code.
- Turbo `punc_norm` is a reduced variant (no `...` → `, `, no `;` rule, no ` - ` rule).
- Turbo `prepare_conditionals` requires ref audio **> 5 s** and normalizes loudness to
  **−27 LUFS** (`pyloudnorm`) by default; English/MTL do not normalize.

## 8. Voice conversion (`vc.py`: `ChatterboxVC`)

- Needs only **S3Gen** (+ optional `conds.pt` ref dict). No T3, no VoiceEncoder, no text.
- `generate(audio)`: load source at 16 kHz → `s3gen.tokenizer` → S3 tokens → `s3gen.inference`
  with target-voice `ref_dict` → watermarked 24 kHz wav.
- `set_target_voice(wav_fpath)`: `embed_ref` on the first 10 s at 24 kHz.

## 9. Weight files (HuggingFace, verified 2026-12-01 via HF API)

All weights are **safetensors** (fp32 unless noted); `.pt` duplicates exist for the
multilingual path. Sizes below are exact bytes from
`https://huggingface.co/api/models/<repo>/tree/main`.

### `ResembleAI/chatterbox` (usedStorage ≈ 23.65 GB total incl. all variants)

| File | Size | Used by |
|---|---|---|
| `ve.safetensors` | 5,695,784 (~5.4 MiB) | VoiceEncoder (all variants) |
| `t3_cfg.safetensors` | 2,129,653,744 (~1.98 GiB) | T3 English (Llama-520M, fp32) |
| `s3gen.safetensors` | 1,056,484,620 (~1008 MiB) | S3Gen incl. S3TokenizerV2 + CAMPPlus (fp32) |
| `t3_mtl23ls_v2.safetensors` | 2,143,989,752 | T3 multilingual V2 |
| `t3_mtl23ls_v3.safetensors` | 2,143,989,928 | T3 multilingual V3 (default) |
| `s3gen_v3.safetensors` | 1,056,381,804 | S3Gen V3 variant (not loaded by current code) |
| `t3_23lang.safetensors` | 2,143,154,168 | older multilingual T3 (unused by current code) |
| `tokenizer.json` | 25,470 | English text tokenizer |
| `grapheme_mtl_merged_expanded_v1.json` | 69,989 | Multilingual text tokenizer |
| `mtl_tokenizer.json` | 68,125 | (present in repo; not loaded by current code) |
| `Cangjie5_TC.json` | 1,920,163 | Chinese Cangjie map |
| `conds.pt` | 107,374 | built-in voice conditionals (torch.save of `T3Cond` + gen dict) |
| `t3_cfg.pt` / `ve.pt` / `s3gen.pt` / `s3gen_v3.pt` | 1,064,892,246 / 5,698,626 / 1,057,165,844 / 1,056,903,694 | `.pt` duplicates (t3 `.pt` is ~half the size → fp16/bf16) |

English TTS total download: ve + t3_cfg + s3gen + tokenizer + conds ≈ **3.19 GB**.
`t3_cfg.safetensors` sometimes wraps weights under a `"model"` key
(`t3_state["model"][0]`) — the loader handles both.

### `ResembleAI/chatterbox-turbo` (usedStorage ≈ 4.05 GB)

| File | Size | Notes |
|---|---|---|
| `t3_turbo_v1.safetensors` | 1,915,480,052 (~1.78 GiB) | GPT-2-medium T3, fp32 |
| `s3gen_meanflow.safetensors` | 1,064,875,036 (~1016 MiB) | S3Gen meanflow (2-step CFM) |
| `s3gen.safetensors` | 1,056,484,620 | same blob as main repo (non-meanflow S3Gen) |
| `ve.safetensors` | 5,695,784 | same blob as main repo |
| `conds.pt` | 169,454 | built-in voice |
| `vocab.json` / `merges.txt` / `tokenizer_config.json` | 999,186 / 456,318 / 3,878 | GPT-2 BPE tokenizer |
| `t3_turbo_v1.yaml` | 8,457 | training config dump (mostly unrelated legacy fields; useful cross-checks: `speech_tokens_dict_size: 6563`, `text_tokens_dict_size: 50276`, `speech_cond_prompt_len: 250` — note the code overrides this to 375) |

### `ResembleAI/chatterbox-nano`

Same layout as turbo; `t3_nano_v1.safetensors` = **869,899,204** bytes (~830 MiB,
GPT-2-small T3). Shares the identical `s3gen*.safetensors`, `ve.safetensors`, `conds.pt`,
and tokenizer files (same LFS OIDs as turbo).

### Dtypes / precision
- Upstream runs T3 in **bfloat16** (`torch_dtype="bfloat16"` in the Llama config) but the
  safetensors files are fp32 (2.13 GB ≈ 520M params × 4 B). S3Gen runs in fp32
  (`estimator_dtype = "fp32"`; `flow_inference` casts mels to `self.dtype`).
- A Rust port can load fp32 directly, or cast to bf16/f16 for T3. Safetensors parsing is
  straightforward (JSON header + raw tensors); the only wrinkle is the optional `"model"`
  wrapper key in T3 files and `strict=False` loading for S3Gen (tokenizer buffers
  `_mel_filters`/`window` are absent from the checkpoint and built at runtime from librosa).

## 10. Sampling / generation defaults

| Param | English/MTL `generate()` | Turbo `generate()` |
|---|---|---|
| `temperature` | 0.8 | 0.8 |
| `top_p` | 1.0 (T3 default 0.95) | 0.95 |
| `top_k` | — | 1000 |
| `min_p` | 0.05 | 0.00 (ignored; warning) |
| `repetition_penalty` | 1.2 | 1.2 |
| `cfg_weight` | 0.5 | 0.0 (ignored; warning) |
| `exaggeration` (`emotion_adv`) | 0.5 | 0.0 (ignored; warning) |
| `max_new_tokens` / `max_gen_len` | 1000 | 1000 |
| CFM steps | 10 (Euler, cosine, CFG 0.7) | 2 (meanflow Euler) |
| Watermark | Perth implicit, always on | same |

`exaggeration` is just the scalar fed to the emotion `Linear(1→1024)`; 0.5 is neutral-ish,
higher ≈ faster/more expressive per README tips (with lower `cfg_weight` ~0.3 to compensate).

## 11. Notable details / gotchas

- **Retired project** (Aug 2026): no upstream maintenance; pin to commit `ab55923`.
- **Perth watermark**: every output wav is watermarked (`perth.PerthImplicitWatermarker`,
  `apply_watermark(wav, sample_rate=24000)`). A Rust port must decide whether to reproduce
  it (separate neural model, not in this repo — `resemble-perth` git dependency) or omit it;
  omitting changes output bits but not intelligibility. Watermarked audio is detectable as 1.0
  vs 0.0 via `get_watermark`.
- **Streaming**: `S3Gen` has a streaming path (`finalize=False` drops the last 6 mel frames;
  `flow_inference`/`hift_inference` expose chunked calls; `S3Token2Wav.forward` mentions an
  `S3GenStreamer` class that **does not exist in this repo** — only a comment references it).
  The sync `inference()` path is the complete, working reference.
- **Batch size is 1** in practice everywhere except the CFG-duplicated batch of 2 inside T3.
- **RoPE + learned pos emb coexist** in T3-Llama: the backbone applies RoPE internally while
  the model also adds learned absolute position embeddings to the inputs. Both must be
  reproduced for bit-faithfulness (RoPE theta 500000, llama3 scaling).
- **GPT-2 Turbo has no learned pos emb** (`input_pos_emb=None`) — positions come from the
  backbone's own `wpe` table.
- **S3Gen `strict=False` load**: the checkpoint contains keys the runtime module doesn't have
  and vice versa (e.g. tokenizer mel buffers); a Rust loader should ignore unknown/missing keys.
- **Weight-norm**: HiFT convs and the F0 predictor use `torch.nn.utils.parametrizations.weight_norm`.
  In safetensors these appear as `weight_g` + `weight_v` (+ bias); inference weight is
  `g * v / ||v||` per output channel. Must fuse at load time.
- **S3TokenizerV2 is not in this repo** — it is the pip package `s3tokenizer` (0.3.0,
  `xingchensong/S3Tokenizer`). Its `ModelConfig` defaults are quoted in §4; the actual
  checkpoint weights ship inside `s3gen.safetensors` under the `tokenizer.` prefix.
- **Multilingual `from_local` loads `.pt`, English loads `.safetensors`** — inconsistent, and
  the `.pt` files need `torch.load(weights_only=True)`.
- **Turbo yaml is a red herring**: `t3_turbo_v1.yaml` is a full legacy training-config dump
  (Tortoise-era fields: `dcnar_*`, `rvc_*`, `taco_*` …). Only a few fields match the code;
  trust `tts_turbo.py` / `t3.py` over the yaml (e.g. yaml `speech_cond_prompt_len: 250`
  vs code `375`; yaml `max_speech_tokens: 604` vs code `1000`).
- **Dependencies** (pyproject): torch 2.6.0, torchaudio 2.6.0, transformers 5.2.0,
  diffusers 0.29.0, safetensors 0.5.3, conformer 0.3.2, librosa 0.11.0, `s3tokenizer`,
  `resemble-perth` (git), `spacy-pkuseg`, `pykakasi`, `pyloudnorm`, `omegaconf`, gradio 6.8.
  `dicta_onnx` and `russian_text_stresser` are imported lazily and **not** in dependencies.
- **No training code** in the repo — inference only.

## 12. Feasibility for a Rust v0.1 port

Suggested cut: **English T3 (Llama-520M) + S3Gen (CFM 10-step) + HiFT + VoiceEncoder +
S3TokenizerV2 + EnTokenizer**, `ChatterboxTTS.generate` semantics. Defer Turbo/Nano/MTL/VC.

| Component | Effort | Notes |
|---|---|---|
| Safetensors loading | Low | Pure format; use the `safetensors` crate. Handle `"model"`-wrapped T3 dicts and `strict=False` extras. |
| EnTokenizer (704-token) | Low | `tokenizers` crate can load `tokenizer.json` directly. `punc_norm` is trivial string munging. |
| VoiceEncoder | Low | 3-layer LSTM + Linear + L2 norm; 40-bin power mel via own STFT (librosa-compatible Hann, reflect padding). Small (5.7 MB). |
| T3 Llama-520M | Medium | Standard Llama decoder (RMSNorm, SwiGLU, RoPE-llama3, 30 layers) + custom input/output layers + learned pos emb. Needs KV cache + the hand-rolled sampling loop (temp/top-p/min-p/repetition penalty/multinomial). CFG doubles the batch. RoPE scaling (llama3 factor 8) is the fiddly bit; `candle-transformers` has Llama but RoPE-llama3 scaling + custom embeddings need care. |
| Perceiver resampler | Low | 32 learned queries, 2 attention blocks (4 heads). Plain attention, no mask. |
| S3TokenizerV2 | Medium | Conv stack + 6 transformer blocks (RoPE, 20 heads, dim 1280) + **FSQ quantization** (level-3, 8 dims → 6561 codes; bounded-rounding math, no learned codebook — pure arithmetic, very portable). Mel frontend is 128-bin log-mel. |
| CAMPPlus x-vector | Medium | TDNN + 3 dense blocks (52 conv layers total) + stats pooling. All 1-D convs; mechanical but large. Only needed for the reference path. |
| UpsampleConformerEncoder | Medium-High | 6 Conformer layers with **relative-position self-attention** (`rel_selfattn`, ESPnet-style relative pos emb), PreLookaheadLayer, ×2 upsample. The rel-pos attention and ESPnet positional encoding are the awkward parts; `candle` has no Conformer. |
| CFM U-Net decoder | High | Causal 1-D U-Net with ResNet + transformer blocks, time embeddings, CFG batch doubling, 10 Euler steps × full U-Net forward. The single biggest compute block after T3. Causal convs + chunk masks (`add_optional_chunk_mask`) need care; at inference with static_chunk_size=0 the mask is effectively a plain causal/pad mask. |
| HiFT vocoder | Medium | ConvTranspose upsampling + Snake activations + SineGen source (needs RNG: uniform phase + Gaussian noise — **output is non-deterministic by design**; exact bit-match with upstream is impossible, only statistical match). iSTFT (16/4) is easy. Weight-norm fusion at load. |
| CFM / flow matching | Medium | Euler ODE loop is simple; the cost is 10 (or 2) U-Net passes. Cosine t-schedule remap is one line. |
| Perth watermark | Defer / stub | Separate model + repo; omit in v0.1 and document the difference. |
| Multilingual | Defer | Same T3/S3Gen, only tokenizer + T3 weights differ — but needs Cangjie/pkuseg/pykakasi/dicta per-language preprocessing. |
| Turbo / Nano | Defer (or first?) | GPT-2 backbone is *simpler* than Llama (no RoPE, no learned pos emb, no perceiver, no CFG in T3, 2-step meanflow). **Nano (GPT-2-small, 110M) is arguably the best v0.1 target**: smallest T3, same S3Gen. Trade-off: GPT-2 BPE tokenizer + meanflow time-mixer add their own work, and Turbo's `inference_turbo` lacks min_p/CFG. |
| `conds.pt` built-in voice | Low | `torch.save` pickle format — needs a tiny pickle parser or a one-time conversion to safetensors/JSON during weight prep. |

**Weight-conversion effort**: none of the weights need retraining. A prep script (Python +
`torch`/`safetensors`) can: (1) download the 5 English files (~3.2 GB); (2) cast T3 fp32→bf16
(optional, halves T3 to ~1.06 GB — matches the size of the shipped `t3_cfg.pt`, suggesting
upstream itself ships bf16 there); (3) fuse HiFT/F0 weight-norm pairs; (4) export `conds.pt`
tensors to safetensors; (5) emit a manifest of tensor names/shapes. The main risk is **tensor
name mapping** (HF Llama names vs `candle` names; CosyVoice/ESPnet names vs Rust structs) —
budget a full name-by-name audit against a loaded state dict.

**Tricky ops inventory**: RoPE with llama3 scaling; KV-cache autoregressive sampling with
CFG batch-2; FSQ quantization; ESPnet relative-position attention; causal Conv1d; Snake
activation; weight-norm fusion; iSTFT; log-mel frontends (two different ones: 128-bin for S3
tokens, 80-bin for S3Gen ref, 40-bin power-mel for the voice encoder); multinomial sampling
with top-p/min-p/repetition-penalty.

## 13. Sources

- Repo (commit `ab55923`): `README.md`, `LICENSE`, `pyproject.toml`,
  `src/chatterbox/{tts,mtl_tts,tts_turbo,vc}.py`,
  `src/chatterbox/models/t3/{t3,llama_configs}.py`,
  `src/chatterbox/models/t3/modules/{t3_config,cond_enc,perceiver,learned_pos_emb}.py`,
  `src/chatterbox/models/t3/inference/t3_hf_backend.py`,
  `src/chatterbox/models/s3gen/{s3gen,configs,const,flow,flow_matching,decoder,hifigan,
  f0_predictor,xvector}.py`, `src/chatterbox/models/s3gen/utils/{mel,mask}.py`,
  `src/chatterbox/models/s3gen/transformer/upsample_encoder.py`,
  `src/chatterbox/models/s3gen/matcha/{decoder,transformer,flow_matching}.py`,
  `src/chatterbox/models/s3tokenizer/s3tokenizer.py`,
  `src/chatterbox/models/tokenizers/tokenizer.py`,
  `src/chatterbox/models/voice_encoder/{voice_encoder,config,melspec}.py`.
- HF API (queried 2026-12-01): `huggingface.co/api/models/ResembleAI/chatterbox`,
  `.../chatterbox-turbo`, `.../chatterbox-nano`, and their `/tree/main` listings (file sizes
  above); `ResembleAI/chatterbox-turbo/resolve/main/t3_turbo_v1.yaml`.
- External package inspected: `s3tokenizer` 0.3.0 wheel (`s3tokenizer/model_v2.py`,
  `ModelConfig` / `AudioEncoderV2` / `FSQVectorQuantization`).
- Upstream acknowledgements: CosyVoice, Real-Time-Voice-Cloning, HiFT-GAN/HiFTNet,
  Llama 3, S3Tokenizer.
