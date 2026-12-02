# chatterbox-rs

A **lean Rust port** of [Chatterbox TTS](https://github.com/resemble-ai/chatterbox)
(Resemble AI, MIT, retired/unmaintained Aug 2026). English text-to-speech
with zero-shot voice cloning: text → T3 (Llama-520M) → speech tokens
(25 tok/s) → S3Gen (Conformer + conditional flow matching) → 80-bin mel →
HiFT vocoder → 24 kHz WAV.

> **v0.1 is a faithful, compiling, tested skeleton.** The pipeline, configs,
> tokenizer, sampling, and the T3 / CFM / mel / vocoder math are real and
> tested on CPU with tiny random weights. The Conformer encoder, U-Net
> decoder, and HiFT upsample stack are honest stubs (`NotImplemented`) —
> they fail loudly, never fake audio. No real-audio output is possible in
> v0.1. See "What works / what is stubbed".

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

**Target: < 3 MB gzipped.** Measured v0.1 (Dec 2, 2026):

| Artifact | Bytes | Gzipped |
|---|---|---|
| `chatterbox_wasm.wasm` (release, `cargo build --target wasm32-unknown-unknown`) | 551,571 | 130,032 |
| `web/pkg/chatterbox_wasm_bg.wasm` (after `wasm-bindgen --target web`) | 107,638 | 46,871 |

Well under budget. (`wasm-opt`/`wasm-strip` were not installed on the
build VM, so the `-Oz` number is not yet measured — CI installs them and
reports both; the budget check in CI gates on the gzipped `_bg.wasm`.)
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

## What works in v0.1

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
  partial-frame splitting, mean-pool, L2 norm) and Perceiver resampler
  (32 learned queries, cross + self attention) — real forwards.
- **S3 tokenizer** — FSQ encode/decode (levels [3;8], 3^8 = 6561) real.
- **S3Gen CFM** — cosine time remap, Euler loop (10 steps), CFG combine
  `(1+0.7)·cond − 0.7·uncond` — real.
- **Audio** — WAV read/write (hound), three mel frontends (40-bin power
  mel, 128-bin log-mel, 80-bin S3Gen mel), hand-rolled FFT (radix-2 +
  Bluestein for the non-power-of-two 400/1920-point STFTs), iSTFT.
- **Vocoder pieces** — Snake activation, SineGen source harmonics,
  weight-norm fusion in the loader, iSTFT from mel — real.
- **Sampling** — temperature / top-p / min-p / top-k / repetition penalty
  in upstream order, CFG combine.
- **Quant** — Q8 (group-128 symmetric) + Q4 (group-64) quantize/dequantize
  with dequantize-as-reference; the loader does not yet use quantized
  storage (v0.2).
- **Backends** — CPU reference (full), cudarc cuBLAS SGEMM (real GEMM;
  elementwise ops host-fallback in v0.1), wgpu WGSL matmul/add/mul
  (real dispatches; sync readback native-only).
- **CLI** — `synthesize` / `download` (ureq, progress, dry-run) / `info`.

## What is stubbed (and why)

| Piece | Status | Why / next step |
|---|---|---|
| S3TokenizerV2 conv/attention encoder | stub | needs the CosyVoice-style conv stack; v0.2 |
| S3Gen Conformer encoder (ESPnet rel-pos attention) | stub | the awkward v0.2 item; no off-the-shelf Rust Conformer |
| ConditionalDecoder (U-Net) | stub | v0.2 |
| CAMPPlus x-vector | stub | v0.2 (or drop — upstream uses it only as a ref feature) |
| HiFT upsample stack | stub | v0.2 (Snake + iSTFT already real) |
| `conds.pt` built-in voices | not parsed | torch pickle; use a reference WAV |
| Perth watermark | omitted | separate model; outputs are unwatermarked |
| wasm async WebGPU readback | stub | WebGPU completion is browser-event-loop driven; needs a `JsFuture` promise bridge + async model forward (v0.2). The v0.1 wasm build runs the model on CPU. |
| cudarc elementwise kernels | host fallback | NVRTC kernels are v0.2; GEMM is on-GPU now |
| Quantized weight storage | loader not wired | `quant.rs` exists; v0.2 |

Every stub fails with `ChatterboxError::NotImplemented` naming the piece
and the version that adds it. There is no silent random-output synthesis
anywhere in the tree.

## Tests

```sh
cargo test --workspace   # 68 passed, 1 ignored (real-weights e2e)
```

- 46 unit tests in core (FFT vs naive DFT, mel shapes, FSQ bounds, Q8
  round-trip, T3 prefill/logits shapes, CFG generate termination, …).
- Integration: tokenizer fixture round-trip (tiny synthetic WordLevel
  `tokenizer.json`), config fixture deserialization, module shape tests,
  golden WAV-header test (RIFF bytes + hound round-trip), CLI `--help`
  smoke tests + no-weights failure test.
- `synthesize_real_weights` is `#[ignore]`d: needs `chatterbox-rs
  download` + `CHATTERBOX_WEIGHTS` / `CHATTERBOX_REF_WAV` set.
  Run with `cargo test -- --ignored`.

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
