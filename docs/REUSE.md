# Reuse inventory — fastvideo-rs / fastwan-rs

What was reused from the user's earlier Rust inference projects, what was
*not* reused, and how. Sources were inspected read-only via the GitHub API
(file listings + file contents); **no code was copied, cloned, or vendored
into this repo** — see "Vendoring status" below.

## Sources inspected

- `zaitrarrio/fastvideo-rs` (public, Apache 2.0, updated Nov 26, 2026) —
  "Rust inference port of FastVideo for Wan/FastWan, running on Burn,
  Candle, or Luminal." 9,103 files at `main` (`e0e812f`).
- `zaitrarrio/fastwan-rs` (public, updated Nov 25, 2026) — "FastWan
  text-to-video on desktop GPUs, NVIDIA or AMD, in Rust. A lean
  re-implementation of the Wan path of fastvideo-rs, scoped to one model
  and written for consumer hardware instead of a datacenter." 229 files
  at `main` (`7180c86`).

## What transfers (design + patterns, reimplemented here)

| Item | Source | Where it lands here |
|---|---|---|
| **mmap safetensors loader** | `fastwan-core` (`memmap2` 0.9.12 + `safetensors` 0.8.0, 4 deps total: `half`, `memmap2`, `safetensors`, `thiserror`); `fastvideo-loader` (`lib.rs`, `lazy.rs`, `raw.rs`, `stream.rs`, `prefetch.rs`, `pth.rs`, `writer.rs` — HF Diffusers raw mmap / lazy stores) | `weights.rs` — `MmapWeights` (memmap2 + safetensors, header index, F32/F16/BF16 → f32). Same dependency choice, own implementation. The lazy/prefetch stages are NOT needed here (3.19 GB, single load). |
| **Backend trait pattern** | `fastwan-core/src/backend.rs` (19.8 KB) — "deliberately fused and deliberately small: each op is one kernel on a GPU… shapes are passed as integers, never stored; buffers are flat and contiguous. Activation precision is the backend's business; upload/download convert at the boundary; an output buffer never aliases an input." `fastvideo-rs` ADR-0001 (`TensorBackend` over Burn/Candle/Luminal/cudarc; cudarc-primary; trait retired 2026-10-24, plan B6) | `backend.rs` — `Backend` trait (matmul/add/mul/rmsnorm), `DeviceKind::{Cpu, Cuda, WebGpu}`, CPU reference + cudarc + wgpu implementations. Same philosophy, own trait (smaller vocab: TTS needs no conv2d/pack). |
| **WGSL kernels** | `fastwan-wgpu/src/shaders/` — 27 shaders (`attention`, `flash`/`flash3`/`flash3h`/`flash_h`, `linear`/`linear2`/`linear3`/`linear4` (+`h` variants), `norm`, `kv`, `fq8`, `pack`, `memory`, `common`, `elementwise`, `conv`, `head_split`); wgpu 30.0.1, `pollster` for blocking init | `shaders.rs` — tiled 16×16 matmul, elementwise add/mul, RMSNorm WGSL, written fresh for this repo (not copied). Same one-shader-per-fused-op pattern, same wgpu 30 + pollster stack. |
| **Q8/Q4 quant with dequantize-as-reference** | `fastwan-core/src/quant.rs` (22.5 KB) — symmetric round-to-nearest, one f32 scale per group of 128 columns (`Q8_GROUP`), `w ≈ q·s`, `q ∈ [-127, 127]`; Q4 with HQQ; `WeightQuant::for_key` decides per-linear; "every backend computes `Σ x·(q·s)` with `q·s` formed in f32, so `Q8::dequantize` is the exact reference the GPU kernels are checked against." CLI: `--weights int8`, `fastwan quantize --weights int4-hqq-g64-ffn` | `quant.rs` — Q8 group-128 + Q4 group-64, same math, own code; dequantize is the reference. Loader does not yet *use* quantized storage (v0.2). |
| **wasm32 edge crate pattern** | `fastwan-web` (cdylib+rlib, `wasm-bindgen =0.2.127`, `wasm-bindgen-futures`, `console_error_panic_hook`, web-sys `HtmlCanvasElement`); `fastvideo-edge` (cdylib+rlib, wasm-bindgen pinned `=0.2.129`, "the wasm-bindgen CLI and the crate version must match exactly") | `chatterbox-wasm` — cdylib+rlib, wasm-bindgen 0.2.130 (matches the installed CLI), `console_error_panic_hook`, no `wasm-bindgen-futures` in v0.1 (no async API yet). |
| **CUDA via cudarc directly** | `fastwan-cuda` (`kernels.cu`, 58 KB; cuBLAS GEMMs, tensor-core attention + VSA, bf16); `fastvideo-cudarc` (cuBLAS + NVRTC, device-resident dense SDPA; "cudarc is the sole generate path we optimize"; "no CUDA toolkit needed to build") | `backend.rs` (`cuda_backend`) — `CudaDevice::new` + cuBLAS `Gemm` (SGEMM), host fallback for elementwise ops in v0.1. Same "no CUDA toolkit needed to build" property. |
| **CPU reference backend** | `fastwan-cpu` (rayon-based; "the reference every backend is checked against") | `CpuBackend` (plain Rust loops, no rayon in v0.1 — rayon is a v0.2 option for matmul parallelism). |
| **Golden / parity test discipline** | `fastwan`: `fastwan check` — "every kernel vs the CPU reference, on your GPU"; `fastvideo-rs`: `tests/validate_parity.rs`, `resolve_golden.rs`, `gold-check.yml` workflow | `tests/shapes.rs` + per-module unit tests (exact shapes on CPU with tiny random weights); `tests/wav_header.rs` (golden WAV header); weight-dependent e2e test `#[ignore]`d with instructions. Full golden-audio parity is v0.2 (needs real weights). |

## What does NOT transfer (DiT-specific — must be written fresh for TTS)

fastwan-rs is DiT-specific. None of this exists in Chatterbox and none of
it was reused:

- Wan DiT transformer blocks, DMD sampling steps (`[1000, 757, 522]`),
  no-CFG flow, TAEHV VAE decode, UMT5 text encoder, VSA sparse attention,
  `pack_rgba8`, conv2d, Real-ESRGAN upscaler.
- Video geometry (832×480×81 clips, frame packing, pixel shuffle).

What TTS needs instead (all written fresh in this repo):

- **Causal attention + KV cache + autoregressive decode** (`nn.rs`,
  `t3.rs`) — DiT is non-causal, full-sequence, no cache.
- **Autoregressive sampling** — temperature / top-p / min-p / top-k /
  repetition penalty / CFG (`sampling.rs`). DiT has no token sampling.
- **RoPE-llama3 scaling** (`nn.rs`) — Wan uses different positional
  encodings (MemRoPE); the llama3 per-band scaling is TTS-specific.
- **FSQ quantization** (`s3tokenizer.rs`) — pure arithmetic, 3^8 codebook.
- **Conformer encoder with ESPnet rel-pos attention** (`s3gen.rs`) —
  the awkward v0.2 item; neither repo has a Conformer.
- **CFM Euler loop with cosine schedule** (`s3gen.rs`) — DMD steps are a
  different sampler.
- **HiFT vocoder: Snake activation, SineGen source, iSTFT, weight-norm
  fusion** (`vocoder.rs`, `tensor.rs`, `weights.rs`).
- **Three mel frontends** (40-bin power mel, 128-bin log-mel, 80-bin
  S3Gen mel) + hand-rolled FFT/Bluestein (`audio.rs`, `fft.rs`).
- **Voice encoder LSTM + Perceiver resampler** (`conditioning.rs`).

## Vendoring status — IMPORTANT

**No fastvideo-rs / fastwan-rs code was vendored or copied into this
repo.** The inspection was read-only (GitHub API); the clone step was
stopped before completion on a system execution-risk check, and the
task's "vendor/copy reusable files" step is therefore **not done**.

What this means in practice:

- The reuse in this repo is **design-level** (trait shape, shader
  organization, quant math, loader dependency choices, test discipline),
  reimplemented from scratch in `chatterbox-core`. Nothing is a copy.
- If the user wants literal vendoring (e.g. the `fastvideo-loader`
  lazy-store, or a WGSL shader verbatim), that needs an explicit go-ahead
  from the user naming the file(s) — after the execution-risk check is
  cleared — plus an attribution + license header (Apache 2.0 for
  fastvideo-rs; fastwan-rs license to be confirmed from its repo root)
  and an adaptation note. Until then, do not copy files in.
- The `upstream-research/` directory holds only the Chatterbox clone
  (`chatterbox/`) for reference; fastvideo-rs / fastwan-rs are NOT
  present locally (they are `.gitignore`d if ever added).

## Licenses of the sources

- fastvideo-rs: Apache License 2.0 (per its GitHub listing).
- fastwan-rs: license not confirmed from the listing read (repo root
  LICENSE file not inspected); confirm before any vendoring.
- Chatterbox upstream: MIT (Resemble AI, 2025) — this repo's LICENSE.
  CosyVoice-derived parts (S3Gen/HiFT) are Apache 2.0 upstream; a
  re-implementation keeps the Apache-2.0 notice (see LICENSES below).
