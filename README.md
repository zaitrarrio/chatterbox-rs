# chatterbox-rs

A **lean Rust port** of [Chatterbox TTS](https://github.com/resemble-ai/chatterbox)
(Resemble AI, MIT, retired/unmaintained Aug 2026). English text-to-speech
with zero-shot voice cloning: text → T3 (Llama-520M) → speech tokens
(25 tok/s) → S3Gen (Conformer + conditional flow matching) → 80-bin mel →
HiFT vocoder → 24 kHz WAV.

> **v0.2 implements every stubbed module from v0.1.** Conformer encoder
> (ESPnet rel-pos attention), Conditional CFM U-Net decoder, S3TokenizerV2
> conv/attention encoder, HiFT upsample stack, CAMPPlus x-vector, wasm
> async WebGPU readback, and cudarc elementwise kernels are all real
> forwards now, tested on CPU with tiny random weights and with their
> weight keys verified against the live checkpoint headers. The full
> `synthesize` path with real weights is runnable end-to-end (see
> "Verification"); remaining stubs are listed below and fail loudly,
> never fake audio.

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

**Target: < 3 MB gzipped.** Measured v0.2 (Dec 2, 2026):

| Artifact | Bytes | Gzipped |
|---|---|---|
| `chatterbox_wasm.wasm` (release, `cargo build --target wasm32-unknown-unknown`) | 572,399 | — |
| `web/pkg/chatterbox_wasm_bg.wasm` (after `wasm-bindgen --target web`) | 125,291 | 53,495 |

Well under budget (up from v0.1's 107,638 / 46,948 as the Conformer,
U-Net, HiFT, CAMPPlus and async-backend modules landed). `wasm-opt` is
unavailable on this VM (`wasm-pack build` fails downloading binaryen —
GitHub releases blocked by the egress proxy), so the `-Oz` number is not
yet measured — CI installs it and reports both; the budget check in CI
gates on the gzipped `_bg.wasm`.)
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

Requires Rust 1.99.1 stable. `wasm-pack` is broken against cargo 1.99 —
do not use it; build wasm with `cargo build` + the `wasm-bindgen` CLI
(0.2.130, must match the crate version).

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

## What is still stubbed (and why)

| Piece | Status | Why / next step |
|---|---|---|
| `conds.pt` built-in voices | not parsed | torch pickle; use a reference WAV |
| Perth watermark | omitted | separate model; outputs are unwatermarked |
| wasm `synthesize` weight-fetch path | stub | weights are 3.19 GB; needs URL-prefix fetch + IndexedDB/OPFS caching (v0.3). The async readback it would use is implemented; native `synthesize` works with downloaded weights. |
| Meanflow / Turbo mode | not implemented | separate 2-step no-CFG inference mode in upstream; out of v0.2 scope |
| Long-audio tokenizer sliding window (>30 s) | truncates | `tokenize_wav` truncates to `max_len`; upstream's mixed-batch sliding window is not ported |
| Quantized weight storage | loader not wired | `quant.rs` exists; future work |
| Padded-batch / chunk masks | all-ones no-ops | B=1 exact-length is upstream's only inference path |

Every remaining stub fails with `ChatterboxError::NotImplemented`
naming the piece. There is no silent random-output synthesis anywhere
in the tree.

## Tests

```sh
cargo test --workspace   # 113 passed, 1 ignored (real-weights e2e)
```

- 90 unit tests in core (FFT vs naive DFT, mel shapes, FSQ bounds, Q8
  round-trip, T3 prefill/logits shapes, CFG generate termination,
  Conformer / rel-pos / U-Net / HiFT / CAMPPlus / Perceiver shapes, …).
- Integration: tokenizer fixture round-trip (tiny synthetic WordLevel
  `tokenizer.json`), config fixture deserialization, module shape tests,
  golden WAV-header test (RIFF bytes + hound round-trip), CLI `--help`
  smoke tests + no-weights failure test.
- `synthesize_real_weights` is `#[ignore]`d: needs `chatterbox-rs
  download` + `CHATTERBOX_WEIGHTS` / `CHATTERBOX_REF_WAV` set.
  Run with `cargo test -- --ignored`. The pipeline itself was proven
  end-to-end against the real weights on Dec 2, 2026 (see
  `VERIFICATION.md`): stage probe loads in 16 s, prepares
  conditionals, generates tokens (17 s/token on the naive CPU engine),
  runs S3Gen + HiFT and emits finite audio. Full CLI `synthesize` of a
  short phrase is a ~10–15 min job on this VM; audio quality is still
  unverified (nobody has listened to a real-voice phrase yet).

## Layout

```
crates/chatterbox-core/   model + inference (tensor, nn, t3, conditioning,
                          s3tokenizer, s3gen, vocoder, sampling, audio,
                          fft, weights, quant, backend, shaders, pipeline)
crates/chatterbox-cli/    `chatterbox-rs` binary (synthesize/download/info)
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
