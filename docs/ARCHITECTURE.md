# Architecture — chatterbox-rs

Lean Rust port of upstream Chatterbox TTS (Resemble AI, MIT, retired Aug 2026;
pinned to commit `ab55923`). See `docs/UPSTREAM.md` for the full upstream
research. This doc explains the *engine* choices; `docs/REUSE.md` explains
what was reused from fastvideo-rs / fastwan-rs.

## Decision log

### 1. No Burn (Dec 1, 2026 — user pivot)

Burn 0.22.1 was evaluated first and **dropped the same day**. Reasons:

- **Wasm size.** Burn pulls CubeCL + the whole tensor framework; the wasm
  binary is many MB before any model code. The user's primary constraint is
  a *tiny* wasm.
- **Slow codegen.** CubeCL JIT-compiles kernels at runtime; on wasm that
  means a slow first-run codegen step on the user's phone.
- **Heavy deps.** Burn's feature graph (burn-tensor, burn-nn, burn-store,
  burn-dispatch, …) is the opposite of the lean goal.
- **We don't need a framework.** Chatterbox inference is a fixed graph:
  one Llama decoder, one Conformer encoder, one small U-Net, one vocoder.
  A minimal f32 tensor engine + hand-written kernels covers it.

What Burn *would* have given (and what replaces it):

| Burn provided | Replacement here |
|---|---|
| `Tensor<B, D>` + autodiff | `tensor::Tensor` (row-major f32, plain Rust) — inference only, no autodiff needed |
| `Device::flex()` CPU | `CpuBackend` (plain loops) |
| `Device::cuda(i)` (CubeCL/cudarc) | `CudaBackend` — cudarc **directly** (user prefers cudarc; no CubeCL layer) |
| `Device::webgpu` (wgpu) | `WgpuBackend` — wgpu **directly** + hand-written WGSL |
| `burn-store` safetensors | `weights::MmapWeights` (memmap2 + safetensors crate) |
| `burn-nn` Linear/RMSNorm | `nn.rs` (own Linear/Embedding/RMSNorm/RoPE/KV-cache) |

Burn facts that still stand (from the 20:47 check): Burn does NOT require
CUDA — CPU via NdArray/flex and WebGPU via wgpu need none; CUDA only via
the CubeCL/cudarc backend. The framework choice changed, not that fact.

### 2. Backend split (explicit — no generic `gpu` flag)

| Backend | Runs on | How | Feature |
|---|---|---|---|
| CPU | anywhere | plain Rust loops, no BLAS | `cpu` (default) |
| CUDA | NVIDIA, native only | cudarc directly: driver API + cuBLAS SGEMM | `cuda` (opt-in) |
| WebGPU | browsers + native GPUs | wgpu + hand-written WGSL | `webgpu` |

- **Native GPU = cudarc/CUDA.** The user's preference ("I prefer rust on
  cudarc"). `CudaBackend` opens the device with `CudaDevice::new`, uploads
  with `memcpy_htod`, runs GEMMs with cuBLAS `Gemm` (column-major trick for
  row-major tensors), downloads with `memcpy_dtoh`. Elementwise ops run
  on-GPU since v0.2 (inline NVRTC kernels `cb_add` / `cb_mul` /
  `cb_rmsnorm`, compiled at backend creation; `libnvrtc` absent at
  runtime → host fallback, GEMM stays on cuBLAS). `CudaBackend::new`
  catches cudarc's `libcuda`-missing panic and returns a `Gpu` error,
  so the CLI's CPU fallback works. Compiles without a GPU or CUDA
  toolkit (cudarc loads `libcuda` at runtime); runtime needs both.
- **Web GPU = WebGPU/wgpu.** `WgpuBackend` requests a high-performance
  adapter and dispatches WGSL compute shaders (`shaders.rs`: tiled 16×16
  matmul, elementwise add/mul, RMSNorm). On native targets the calls are
  synchronous (poll-wait). On wasm32 the sync readback still returns
  `NotImplemented` (a sync call cannot block for the browser event loop)
  — but v0.2 adds the async path: `readback_async` / `matmul_async` /
  `add_async` / `mul_async` / `rmsnorm_async`, driven by a std-only
  `MapReady` future over `map_async` (no new deps), exposed to JS as
  `webgpu_add` / `webgpu_selftest`. The wasm model forward itself is
  still CPU in v0.2 (async forward is a later item).
- **CPU = reference.** Every GPU kernel is checked against the CPU
  implementation (the fastwan `check` discipline). The CPU engine is the
  behavioral oracle, not a fallback of last resort.

### 3. Tensor engine

One struct: `Tensor { shape: Vec<usize>, data: Vec<f32> }`, row-major.
Ops: matmul (cache-blocked naive SGEMM), bmm, transpose, slice, reshape,
elementwise, softmax/silu/gelu/snake, `matmul_last` (batched row multiply).
No BLAS, no ndarray, no SIMD intrinsics in v0.1 (a hand-written SIMD
matmul via `std::simd` once stable is a v0.2 option).

Dtypes: weights load as F32/F16/BF16 → f32 host tensors. Q8 (int8,
group-128 symmetric) and Q4 (4-bit, group-64) quantize/dequantize exist
in `quant.rs` with dequantize-as-reference; the loader does not yet use
quantized storage (v0.2).

### 4. Module map (upstream → Rust)

| Upstream | Rust | v0.1 status |
|---|---|---|
| `EnTokenizer` + `punc_norm` | `tokenizer.rs` | real (tokenizers 1.0.0-rc.5) |
| T3 Llama-520M + learned pos emb | `t3.rs`, `nn.rs` | real forward + KV-cache generate + CFG sampling |
| Perceiver resampler | `conditioning.rs` | real (v0.2: single shared `AttentionBlock2`, real LN + biases; head count 4 assumed — upstream redacts the default, see below) |
| VoiceEncoder (GE2E LSTM) | `conditioning.rs` | real (LSTM cells, partials, L2 norm) + `from_weights` (`ve.safetensors`) |
| S3TokenizerV2 encoder | `s3tokenizer.rs` | real (conv stack + FSMN attention + FSQ) |
| S3TokenizerV2 mel (128-bin) | `audio.rs` | real |
| S3Gen Conformer encoder | `s3gen.rs` | real (6 + 4 layers, ESPnet rel-pos attention) |
| CFM Euler loop + CFG | `s3gen.rs` | real (cosine schedule, batch-doubled CFG) |
| ConditionalDecoder U-Net | `s3gen.rs` | real (1 down + 12 mid + 1 up × 4 transformers) |
| CAMPPlus x-vector | `conditioning.rs` | real (FCM + TDNN + stats pool → 192-d) |
| HiFT vocoder | `vocoder.rs` | real (upsample stack + ResBlocks + F0 predictor + NSF + iSTFT) |
| Sampling (temp/top-p/min-p/rep) | `sampling.rs` | real, upstream order |
| Weight loading (safetensors) | `weights.rs` | real (mmap, F32/F16/BF16, weight-norm fuse, `model`-wrapper) |
| `conds.pt` built-in voice | — | not parsed (torch pickle); reference wav required |
| Perth watermark | — | omitted (separate model; outputs unwatermarked) |

### 5. Where Burn was impractical (and what was used instead)

- **RoPE-llama3 scaling**: hand-rolled in `nn.rs` (`rope_freqs_llama3`)
  — a framework would not have saved work; the formula is 20 lines.
- **KV-cache CFG sampling**: hand-rolled in `t3.rs` — the loop keeps the
  last hidden for both CFG rows alongside the caches.
- **FSQ**: pure arithmetic in `s3tokenizer.rs` — no framework needed.
- **ESPnet rel-pos attention / causal U-Net / weight-norm**: hand-rolled
  in v0.2 (`s3gen.rs`, `vocoder.rs`); no framework has them off the shelf
  either (candle has no Conformer; Burn has no ESPnet rel-pos attention).
- **iSTFT / mel frontends**: hand-rolled FFT (radix-2 + Bluestein for the
  non-power-of-two 400/1920-point STFTs) in `fft.rs`.

### 6. Wasm size budget

Target: **< 3 MB gzipped** for the `chatterbox-wasm` binary (measured
with `wasm-opt -Oz` + `wasm-strip`; see `VERIFICATION.md` for the
measured number each release). Levers, in order of effect:

1. No framework (the whole point of the pivot).
2. `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = true`
   (workspace release profile).
3. `panic = "abort"` on the wasm target (no unwinding tables).
4. Minimal deps in the wasm build: core + wgpu/web-sys/wasm-bindgen
   only (no tokio, no ureq, no clap in the wasm crate).
5. `wasm-opt -Oz` + `wasm-strip` in CI (measured, not just hoped).

### 7. What is NOT in v0.2 (honest stubs + known caveats)

See README.md "What is still stubbed". The rule: a stub fails loudly
with `NotImplemented` naming the missing piece and the version that adds
it — never a silent random-output synthesis, never a stub that returns
plausible audio.

Known caveats (v0.2 integration, Dec 2, 2026):
- **Perceiver head count is assumed, not verified.** Upstream redacts
  the `Perceiver.__init__` defaults in the published source, and the
  checkpoint (`cond_enc.perceiver.attn.*`, single [1024, 1024] matrices)
  does not pin the head count. This port uses 4 heads × 256 dim (the
  v0.1 choice). If real-weight audio is wrong, 1 head (the
  `AttentionBlock2` default) is the first thing to try.
- **CAMPPlus fbank frontend is not numerically verified vs torchaudio**
  (not installed on the build VM): implemented from documented Kaldi
  defaults; judgement calls (whole-signal DC removal before framing,
  log floor `ln(max(e, 1e-10))`) are documented in code.
- **`istft_from_post` length**: returns `480·T_mel` samples, matching
  upstream `torch.istft(center=True)` (trims `n_fft/2 = 8` samples from
  each end of the overlap-add output). The trim also removes the
  under-normalized edge samples that produced a deterministic
  0.21-amplitude end-click in every pre-round-2 file (round-2
  measurement §11).
- **`fft::stft_mag` right reflect-pad was reversed in v0.1** (ascending
  instead of descending); fixed in v0.2 — it shifted the last
  center=True STFT frame by one sample.
- **`weights::get_weight_norm_fused` now understands the checkpoint's
  `parametrizations` weight-norm format** (v0.1 looked only for legacy
  `weight_g`/`weight_v`, which do not exist in `s3gen.safetensors`).

### 8. Turbo (v0.3) — GPT-2 T3 + meanflow S3Gen + GPT-2 BPE

Upstream: `tts_turbo.py`, `models/t3/t3.py` (`inference_turbo`, line
393), `models/t3/modules/cond_enc.py`, `models/s3gen/flow_matching.py`
(`basic_euler`), `models/s3gen/utils/intmeanflow.py`
(`get_intmeanflow_time_mixer`). The `t3_turbo_v1.yaml` training dump
is NOT trusted (it says `speech_cond_prompt_len` 250; the code says
375).

- **GPT-2 T3** (`t3_gpt2.rs`): GPT-2-medium for Turbo, GPT-2-small for
  Nano. Fused QKV `c_attn`, learned `wpe` positions, pre-norm blocks,
  GELU-new, `speech_head` with bias. No RoPE, no Perceiver, no CFG in
  T3, no `min_p`, no emotion. The checkpoint stores Conv1D weights
  transposed (`c_attn` `[1024, 3072]`, `c_fc` `[1024, 4096]`,
  `mlp.c_proj` `[4096, 1024]` = `[in, out]`); the loader transposes
  the four block weights — the square `c_proj` `[1024, 1024]` would
  otherwise load silently transposed. `tfmr.wte` is present in the
  file but never loaded (deleted upstream). Decoding is KV-cached
  single-step with an absolute-position offset: `nn::sdpa(causal=true)`
  only masks within the query block, so a 1-token query against a
  380-token cache needs the offset mask (`causal_attn_offset`).
- **Conditioning prefix is 376 tokens** (1 speaker + ≤ 375 raw prompt
  embeddings, un-resampled, no perceiver, no emotion) — not 1, as the
  v0.3 task note paraphrased it. `tts_turbo.py:prepare_conditionals`
  + `cond_enc.py` are authoritative.
- **BPE tokenizer** (`tokenizer.rs`): hand-rolled GPT-2 BPE, no new
  deps. The pre-tokenizer approximates the GPT-2 regex with char-class
  scans; Rust Unicode letter/number classes vs the regex engine's are
  identical for ASCII and may diverge on exotic Unicode. Verified:
  `"Hello world."` → `[15496, 995, 13]` against the real Turbo vocab.
- **Meanflow** (`s3gen.rs`): `time_embed_mixer` is
  `Linear(2048→1024, bias=False)` initialized `[I|0]`; `basic_euler`
  runs 2 steps over `t_span = linspace(0, 1, 3)` with **no cosine**
  transform (cosine is the non-meanflow path only) and
  `x += (r−t)·dxdt`. The standard 10-step cosine + CFG path is
  untouched. The mixer is loaded only if present in the checkpoint
  (`contains` check) — the standard `s3gen.safetensors` lacks it and
  must not count it as missing; the Turbo loader errors if the
  meanflow checkpoint lacks it.
- **Loudness normalization is an RMS approximation** (`turbo.rs`):
  loudness ≈ `20·log10(RMS) − 0.691`, gain to −27 LUFS. pyloudnorm
  exactness is not required by the spec; the approximation is
  documented in code. Silent / non-finite input is returned unchanged.
- **KV-cache time/head bug (fixed in v0.3, `nn.rs`)**: `k_tensor()` /
  `v_tensor()` declared the cache `[batch, heads, seq, head_dim]`
  while appends store `[seq, batch, heads, head_dim]`. This swapped
  time and head axes — v0.2's Llama generation attended to mixed
  head/time keys. Found by the GPT-2 prefill/step equivalence test
  (0.0175 diff at layer 0); fixed by transposing in the accessors,
  agreement now exact. All v0.2 probe numbers were measured with the
  bug present.
