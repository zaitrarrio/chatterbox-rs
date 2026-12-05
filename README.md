# chatterbox-rs

A **lean Rust port** of [Chatterbox TTS](https://github.com/resemble-ai/chatterbox)
(Resemble AI, MIT, retired/unmaintained Aug 2026). English text-to-speech
with zero-shot voice cloning: text → T3 (Llama-520M) → speech tokens
(25 tok/s) → S3Gen (Conformer + conditional flow matching) → 80-bin mel →
HiFT vocoder → 24 kHz WAV.

> **v0.3 adds Chatterbox Turbo** (`--model turbo`, GPT-2-medium T3 +
> 2-step meanflow S3Gen) and Nano (`--model nano`, GPT-2-small) through
> the same path: hand-rolled GPT-2 BPE tokenizer, `inference_turbo`
> generation, `time_embed_mixer` + `basic_euler`, Turbo conditioning
> (ref > 5 s, 375-token prompt, −27 LUFS). Proven end-to-end against
> the real Turbo weights on Dec 2, 2026 (see `VERIFICATION.md`).
> Nano is now also **run against real Nano weights** (same day, same
> real voice): 74 tokens at 0.93 s/token, EOS, 3.06 s intelligible
> audio — see `VERIFICATION.md`.
> v0.3 also fixes a KV-cache time/head layout bug that affected v0.2's
> Llama path (see `VERIFICATION.md`).
> **Dec 5, 2026 — noise fix:** the Dec 5 user-reported hiss is fixed at
> the source — the mel filterbank now applies librosa Slaney
> normalization (it was +4.3 log units too high, over-driving HiFT into
> the ±0.99 clamp), plus the missing (720, 720) reflect pad and a
> magnitude clip in the vocoder. Re-synthesized with the same voice and
> text, the gap floor fell from −50.6 dBFS to −76.5 dBFS (Turbo) /
> −77.5 dBFS (Nano) — at or below the reference recording's own floor —
> with the phrase still intelligible by Whisper transcript. See
> `VERIFICATION.md` and `docs/noise-isolation.md`.

## Stack decision (read first)

**No Burn.** Burn 0.22.1 was evaluated and dropped the same day (Dec 1,
2026) on the user's direction: *as lean as possible, wasm must be tiny*.
Burn's CubeCL + tensor framework is many MB of wasm before any model code.
Instead this repo has a **hand-rolled lean engine**: one small f32 tensor
engine (`tensor.rs`) + a fused-op `Backend` trait, reusing design patterns
from the user's earlier projects (see `docs/REUSE.md`).

| Backend | Runs on | How | Feature |
|---|---|---|---|
| CPU | anywhere | plain Rust loops (reference) | `cpu` (default) |
| CUDA | NVIDIA, native only | **cudarc directly** (driver API + cuBLAS SGEMM) | `cuda` (opt-in) |
| WebGPU | browsers + native GPUs | **wgpu + hand-written WGSL** | `webgpu` |

- Native GPU is cudarc, per the user's preference ("I prefer rust on
  cudarc"). No generic `gpu` flag — the feature names say which backend.
- CUDA is opt-in: the default CPU build needs no CUDA. The `cuda` feature
  builds without a CUDA toolkit (`dynamic-loading` loads `libcuda` at
  runtime); it needs CUDA 12.8+ API bindings at build time
  (`cuda-12080` feature on cudarc — bump if your target's CUDA is older).
- Wasm keeps wgpu/WebGPU (cudarc cannot run in a browser).
- Reuse from `fastvideo-rs` / `fastwan-rs` is design-level (Backend trait,
  WGSL organization, Q8/Q4 quant math, mmap safetensors loader, test
  discipline). **No files were vendored/copied** — that step is blocked
  pending explicit user approval (see `docs/REUSE.md`).

## Wasm size budget

**Target: < 3 MB gzipped.** Measured v0.3 (Dec 2, 2026):

| Artifact | Bytes | Gzipped |
|---|---|---|
| `chatterbox_wasm.wasm` (release, `cargo build --target wasm32-unknown-unknown`) | 585,409 | — |
| `web/pkg/chatterbox_wasm_bg.wasm` (after `wasm-bindgen --target web`, via `wasm-pack build --target web --release`) | 136,683 | 57,279 |
| same, after `wasm-opt -Oz` (binaryen 130, extracted with `curl` — see below) | 121,012 | 55,869 |

Well under budget (up from v0.2's 125,291 / 53,495 as the GPT-2 T3,
BPE tokenizer, meanflow and Turbo pipeline landed). `wasm-pack`'s
built-in wasm-opt step is disabled in
`crates/chatterbox-wasm/Cargo.toml`
(`[package.metadata.wasm-pack.profile.release] wasm-opt = false`)
because `wasm-pack` cannot download binaryen on this VM (GitHub
releases blocked by the egress proxy; `curl` works — binaryen 130 was
extracted to a scratch dir, used once, then removed). The extracted
`wasm-opt` needs `--enable-bulk-memory` on this output (the wasm
uses `memory.copy`/`memory.fill` but `strip = true` drops the
`target_features` section that would declare it). Run it as:
`wasm-opt --enable-bulk-memory -Oz web/pkg/chatterbox_wasm_bg.wasm`.
Levers: no framework, `opt-level=3` + `lto="fat"` + `codegen-units=1` +
`strip=true`, `panic="abort"` on wasm, minimal wasm deps.

## Quick start

```sh
# CPU (default)
cargo test --workspace
cargo run -p chatterbox-rs -- info
cargo run -p chatterbox-rs -- download --dry-run

# CUDA (compile check only here; needs libcuda + GPU at runtime)
cargo check -p chatterbox-core --features cuda

# wasm32
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
python3 -m http.server --directory web 8000   # open http://localhost:8000
```

Requires Rust 1.99.1 stable. `wasm-pack build --target web --release`
works (v0.3) but its built-in wasm-opt step fails downloading binaryen
on this VM — it is disabled via
`[package.metadata.wasm-pack.profile.release] wasm-opt = false` in the
wasm crate; run the extracted `wasm-opt --enable-bulk-memory -Oz`
manually (see "Wasm size budget"). `wasm-bindgen` CLI 0.2.130 must
match the crate version.

## Weights

```sh
chatterbox-rs download          # ~3.19 GB into ./weights (cached, resumable note)
chatterbox-rs download --dry-run
```

Files (HF `ResembleAI/chatterbox`): `t3_cfg.safetensors` (2,129,653,744 B),
`s3gen.safetensors` (1,056,484,620 B), `ve.safetensors` (5,695,784 B),
`tokenizer.json` (25,470 B). `conds.pt` is intentionally NOT used — it is
a torch pickle of built-in voices; v0.1 takes a reference WAV instead.

```sh
chatterbox-rs synthesize --text "Hello world" --voice ref.wav --out out.wav
```

Without weights, `synthesize` fails with a clear error telling you to run
`download` — it never produces fake audio.

### Turbo / Nano (`--model turbo|nano`)

```sh
chatterbox-rs download --model turbo   # ~3.9 GB into ./weights-turbo
chatterbox-rs download --model nano    # ~3.0 GB into ./weights-nano
chatterbox-rs synthesize --model turbo --text "Hello world" \
    --voice ref.wav --out out.wav      # ref MUST be > 5 s
```

Turbo files (HF `ResembleAI/chatterbox-turbo`, all sizes verified on
download Dec 2, 2026): `t3_turbo_v1.safetensors` (1,915,480,052 B),
`s3gen_meanflow.safetensors` (1,064,875,036 B),
`s3gen.safetensors` (1,056,484,620 B, same blob as standard),
`ve.safetensors` (5,695,784 B), `vocab.json` (999,186 B),
`merges.txt` (456,318 B), `tokenizer_config.json` (3,878 B),
`conds.pt` (169,454 B, downloaded, never parsed). Nano replaces only
the T3 file with `t3_nano_v1.safetensors` (869,899,204 B, HF
`ResembleAI/chatterbox-nano`) and reuses the Turbo meanflow + S3Gen +
voice-encoder files. `download --model turbo --dry-run` lists the set
without fetching; the CLI's own `download` uses ureq/rustls and fails
on this VM (egress-proxy MITM CA not trusted) — use `curl`, or the
`download-turbo.sh` script in the repo root, which downloads with
`curl -C -` and verifies sizes. Turbo conditioning: the reference is
loudness-normalized to −27 LUFS (RMS approximation, see
`crates/chatterbox-core/src/turbo.rs`), truncated to 15 s / 375 prompt
tokens, and must be longer than 5 s — a shorter clip fails with
`Audio prompt must be longer than 5 seconds!`. `cfg_weight` /
`emotion_adv` / `min_p` are warned about and forced to 0 in the Turbo
path, matching upstream (`tts_turbo.py` warns they are unsupported).

**Correction to the v0.3 task note:** the Turbo conditioning prefix is
up to **376 tokens**, not 1 — 1 speaker token + up to 375 raw prompt
embeddings (`tts_turbo.py:prepare_conditionals` + `cond_enc.py`);
the "1 token" in `docs/UPSTREAM.md` §3.3 means 1 speaker token plus
the prompt. Implemented as 376.

## What works in v0.2

- **Configs** — serde configs matching upstream hyperparams (T3 hidden
  1024 / 30 layers / 16 heads, RoPE-llama3 theta 500k factor 8, S3Gen
  512-d Conformer, HiFT upsample [8,5,3], generation defaults).
- **Tokenizer** — HF `tokenizers` 1.0.0-rc.5, with the two gotchas handled:
  upstream ships a v1.0 `tokenizer.json` (canonicalized 1.0→2.0 on load)
  and the slim JSON reader rejects the `WordLevel` decoder (stripped on
  load — decode joins token strings itself; `[SPACE]` is a special token
  and must not be skipped). `punc_norm` matches upstream.
- **T3** — full Llama decoder forward (RoPE-llama3, KV cache, learned
  positional embedding, 8194-logit head), autoregressive `generate` with
  CFG batch-2 (uncond row = zeroed text), EOS 6562 stop, max-token cap.
  Weight loading from safetensors with the `"model"`-key wrapper fallback.
- **Conditioning** — VoiceEncoder (3-layer LSTM, 40-bin mel @16 kHz,
  partial-frame splitting, mean-pool, L2 norm, loads `ve.safetensors`)
  and Perceiver resampler (32 learned queries; v0.2 corrects v0.1 to
  upstream's single shared `AttentionBlock2` applied twice, with the
  real LayerNorm gamma/beta and projection biases — see
  `docs/ARCHITECTURE.md` for the head-count caveat, which upstream
  redacts) — real forwards.
- **CAMPPlus** — FCM head, TDNN, 3 CAMDenseTDNN blocks, stats pooling →
  192-d x-vector, plus the Kaldi-style 80-bin fbank frontend; loads
  `speaker_encoder.*` from `s3gen.safetensors`. Wired into
  `RefDict::from_ref_wav` (`embed_ref`).
- **S3 tokenizer** — FSQ encode/decode (levels [3;8], 3^8 = 6561) real,
  plus the full `AudioEncoderV2` conv encoder (2 strided convs + 6
  FSMN attention blocks with rotate-half RoPE + `project_down`).
- **S3Gen** — `UpsampleConformerEncoder` (6 Conformer layers, ×2
  upsample, second 4-layer stack — the v0.1 "512-d × 6" note understated
  it), ESPnet rel-pos attention, `ConditionalDecoder` U-Net (1 down +
  12 mid + 1 up blocks × 4 transformers), and the full `tokens_to_mel`
  flow (mu/conds/spks build + 10-step cosine Euler + CFG 0.7). Cosine
  time remap, Euler loop, CFG combine `(1+0.7)·cond − 0.7·uncond` — real.
- **Audio** — WAV read/write (hound), three mel frontends (40-bin power
  mel, 128-bin log-mel, 80-bin S3Gen mel), hand-rolled FFT (radix-2 +
  Bluestein for the non-power-of-two 400/1920-point STFTs), iSTFT.
- **Vocoder** — full `HiFTGenerator`: conv-transpose upsample stack
  [8,5,3], ResBlocks (Snake + dilated convs), `ConvRNNF0Predictor`,
  `SourceModuleHnNSF` (per-harmonic phase, 9 sine rows, unvoiced-is-noise
  — three v0.1 deviations corrected), NSF + iSTFT to 24 kHz WAV. Weight
  loading handles the checkpoint's `parametrizations` weight-norm
  format (legacy `weight_g`/`weight_v` as fallback); the shared
  `weights::get_weight_norm_fused` helper was taught the same format.
- **Sampling** — temperature / top-p / min-p / top-k / repetition penalty
  in upstream order, CFG combine.
- **Quant** — Q8 (group-128 symmetric) + Q4 (group-64) quantize/dequantize
  with dequantize-as-reference; the loader does not yet use quantized
  storage (v0.2).
- **Backends** — CPU reference (full), cudarc cuBLAS SGEMM + NVRTC
  elementwise kernels (`add`/`mul`/`rmsnorm`; `CudaBackend::new` now
  fails cleanly instead of panicking when `libcuda` is absent, so the
  CLI's CPU fallback actually works), wgpu WGSL matmul/add/mul/rmsnorm
  (real dispatches; sync readback native-only, async readback on wasm32
  via `map_async` + a std-only future — no new deps).
- **CLI** — `synthesize` / `download` (ureq, progress, dry-run) / `info`.

## What works in v0.3 (Turbo)

- **GPT-2 T3** (`t3_gpt2.rs`) — GPT-2-medium (Turbo: hidden 1024, 24
  layers, 16 heads) and GPT-2-small (Nano: 768, 12 layers, 12 heads),
  fused QKV `c_attn` + `c_proj`, GELU-new, learned `wpe` positions
  (no RoPE, no Perceiver, no CFG in T3), `text_emb`/`speech_emb`,
  `speech_head` with bias, `cond_enc.spkr_enc`. Weight keys verified
  against the real `t3_turbo_v1.safetensors` header (299 keys):
  `c_attn`/`c_fc`/`c_proj` weights are stored **transposed** (`[in,
  out]`, Conv1D convention) and are transposed at load; `speech_head`
  / `text_head` / `spkr_enc` are standard `[out, in]`. `tfmr.wte`
  exists in the file but is never loaded (deleted upstream).
  `generate_turbo` mirrors `inference_turbo` (`models/t3/t3.py:393`):
  raw BPE text tokens (no markers), SOS, KV-cached steps, stop on EOS
  6562, filter `>= 6561`, append 3× `S3GEN_SIL` (4299),
  `max_gen_len` 1000. Sampling is temperature → top-k → top-p →
  repetition penalty, no min_p (`sampling.rs`).
- **GPT-2 BPE tokenizer** (`tokenizer.rs`) — hand-rolled, no new deps:
  `vocab.json` + `merges.txt` + `added_tokens.json`, GPT-2
  byte-to-unicode map, regex-approximating pre-tokenizer, BPE by rank.
  Verified against the real Turbo vocab: `"Hello world."` →
  `[15496, 995, 13]`, round-trip decode. Turbo `punc_norm` matches
  `tts_turbo.py` exactly (including the double space after `…` →
  `, `, which upstream does not re-collapse).
- **Meanflow S3Gen** (`s3gen.rs`) — `time_embed_mixer`
  (`Linear(2048→1024, bias=False)`, `[I|0]` init per
  `utils/intmeanflow.py`) loaded from
  `flow.decoder.estimator.time_embed_mixer.weight` `[1024, 2048]`
  (verified in the real `s3gen_meanflow.safetensors` header, 2,491
  keys; the only other meanflow-only key is the `tokenizer.window`
  buffer, ignored). `basic_euler`: 2 steps, `t_span` linspace(0,1,3),
  **no cosine** in meanflow mode, `x += (r−t)·dxdt`. The standard
  10-step cosine Euler + CFG path is unchanged and still tested.
- **Turbo pipeline** (`turbo.rs`) — `prepare_conditionals` from a
  reference WAV (> 5 s enforced, 16 kHz / 24 kHz resampling, −27 LUFS
  RMS-approx normalization, first 15 s → ≤ 375 S3 prompt tokens,
  VoiceEncoder over the full clip, `emotion_adv` 0.0), then
  `generate` → `tokens_to_mel` (meanflow) → HiFT → `trim_fade`.
- **Weights + CLI** (`weights.rs`, `main.rs`) — `--model
  standard|turbo|nano` on `download` / `synthesize` / `info`;
  `--weights` defaults to `weights` / `weights-turbo` /
  `weights-nano`; `download` verifies byte counts against the
  manifest and bails on mismatch.
- **KV-cache bug fix** (`nn.rs`) — `k_tensor()`/`v_tensor()` returned
  the cache declared as `[batch, heads, seq, head_dim]` while appends
  are stored `[seq, batch, heads, head_dim]`, swapping time and head
  axes. Caught by the GPT-2 prefill/step equivalence test (layer-0
  outputs differed by 0.0175 between a 5-token and a 4-token prefill);
  after the transpose fix, agreement is exact. **This also affected
  v0.2's Llama path** — standard generation before v0.3 attended to
  mixed head/time keys. All v0.2 probe numbers were measured with the
  bug present; v0.3's Turbo probe numbers below are post-fix.

## What is still stubbed (and why)

| Piece | Status | Why / next step |
|---|---|---|
| `conds.pt` built-in voices | not parsed | torch pickle; use a reference WAV |
| Perth watermark | omitted | separate model; outputs are unwatermarked |
| wasm `synthesize` weight-fetch path | stub | weights are 3.19 GB (standard) / 3.9 GB (turbo); needs URL-prefix fetch + IndexedDB/OPFS caching (v0.3). The async readback it would use is implemented; native `synthesize` works with downloaded weights. |
| Nano real-weights run | run Dec 2, 2026 | `t3_nano_v1.safetensors` (869,899,204 B) probed with a real voice: 74 tokens at 0.93 s/token, EOS, 3.06 s intelligible audio; S3Gen/vocoder shared with Turbo dominate the ~6.5 min total (see `VERIFICATION.md`) |
| Long-audio tokenizer sliding window (>30 s) | truncates | `tokenize_wav` truncates to `max_len`; upstream's mixed-batch sliding window is not ported |
| Quantized weight storage | loader not wired | `quant.rs` exists; future work |
| Padded-batch / chunk masks | all-ones no-ops | B=1 exact-length is upstream's only inference path |

Every remaining stub fails with `ChatterboxError::NotImplemented`
naming the piece. There is no silent random-output synthesis anywhere
in the tree.

## Tests

```sh
cargo test --workspace   # 132 passed, 1 ignored (real-weights e2e)
```

- 107 unit tests in core (FFT vs naive DFT, mel shapes, FSQ bounds, Q8
  round-trip, T3 prefill/logits shapes, CFG generate termination,
  Conformer / rel-pos / U-Net / HiFT / CAMPPlus / Perceiver shapes,
  GPT-2 block + prefill/step agreement + `generate_turbo`
  termination, BPE round-trip + Turbo `punc_norm`, meanflow mixer
  identity + 2-step `basic_euler`, Turbo conditioning incl. > 5 s
  enforcement and 375-token truncation, …).
- Integration: tokenizer fixture round-trip (tiny synthetic WordLevel
  `tokenizer.json`), config fixture deserialization, module shape tests,
  golden WAV-header test (RIFF bytes + hound round-trip), CLI `--help`
  smoke tests + no-weights failure test.
- `synthesize_real_weights` is `#[ignore]`d: needs `chatterbox-rs
  download` + `CHATTERBOX_WEIGHTS` / `CHATTERBOX_REF_WAV` set.
  Run with `cargo test -- --ignored`. The standard pipeline was proven
  end-to-end against the real weights on Dec 2, 2026 and the Turbo
  pipeline the same day (see `VERIFICATION.md`): Turbo stage probe
  loads in 18 s, prepares conditionals, generates tokens (5.9 s/token
  on the naive CPU engine), runs meanflow S3Gen (2 steps) + HiFT and
  emits finite audio. Full CLI `synthesize` of a short phrase is a
  ~10–15 min job on this VM; a real-voice phrase was synthesized and
  transcribed Dec 2, 2026 (Turbo: 78 tokens + EOS, 3.22 s; Nano: 74
  tokens + EOS, 3.06 s) and judged intelligible by Whisper transcript
  — see `VERIFICATION.md`. Both were re-synthesized Dec 5, 2026 after
  the noise fix (Turbo 2.96 s, Nano 71 tokens, 2.96 s; gap floor
  −76.5/−77.5 dBFS, phrase still intelligible). No human has listened yet.

## Layout

```
crates/chatterbox-core/   model + inference (tensor, nn, t3, t3_gpt2,
                          turbo, conditioning, s3tokenizer, s3gen,
                          vocoder, sampling, audio, fft, weights, quant,
                          backend, shaders, pipeline)
crates/chatterbox-cli/    `chatterbox-rs` binary (synthesize/download/info)
                          + examples/stage_probe_turbo.rs
crates/chatterbox-wasm/   wasm-bindgen crate (cdylib+rlib, webgpu default)
docs/UPSTREAM.md          upstream research (architecture, dims, weights)
docs/ARCHITECTURE.md      engine decisions (why no Burn, backend split)
docs/REUSE.md             fastvideo-rs / fastwan-rs reuse inventory
web/                      static demo page (loads web/pkg build)
VERIFICATION.md           commands + measured results
```

## License

MIT, matching upstream. Copyright (c) 2025 Resemble AI (see `LICENSE`).
CosyVoice-derived parts (S3Gen/HiFT) are Apache 2.0 upstream; this
re-implementation keeps that lineage noted in `docs/UPSTREAM.md`.
