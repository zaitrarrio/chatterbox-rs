# VERIFICATION.md

Commands run and their measured results. The coordinator extends this file.
All commands run from `~/workspace/chatterbox-rs` with
`export PATH="$HOME/.cargo/bin:$PATH"` unless noted. Toolchain: cargo/rustc
**1.99.1** stable. Date: **Dec 2, 2026**.

## Noise fix — mel-scale correction (Dec 5, 2026, cargo/rustc 1.99.1)

Root cause (isolated Dec 5, full analysis in `docs/noise-isolation.md`):
the mel filterbank omitted librosa's Slaney area normalization, so every
mel was +3.1…+5.6 log units too high; HiFT's `exp()` then over-drove into
the ±0.99 clamp. No denoiser / noise gate / low-pass was added — the fix
is at the design level only. The pre-fix outputs are preserved locally
(gitignored weights dirs) as `weights-turbo/synth_real_v03_noisy.wav`
and `weights-nano/probe_nano_v03_noisy.wav`; pre-fix metrics JSONs as
`docs/noise-spectrograms/metrics_v03_before.json` /
`metrics_followup_v03_before.json`.

### Fixes (files:lines)

- `crates/chatterbox-core/src/audio.rs:131-160` — `mel_filterbank` now
  multiplies each triangular row by Slaney `enorm = 2/(f_hi − f_lo)`
  (librosa default, all three upstream call sites). Covers the 80-bin
  S3Gen, 128-bin tokenizer, and 40-bin voice-encoder frontends, plus the
  CAMPPlus 80-bin fbank in `conditioning.rs` (same shared function).
- `crates/chatterbox-core/src/audio.rs:210-227` — `log_mel_80_s3gen`
  reflect-pads (720, 720) before the `center=False` STFT (upstream
  `mel.py`: `(n_fft − hop)/2`); new helper `reflect_pad`. 10 s now yields
  500 frames / 250 prompt tokens (was 497 / 248).
- `crates/chatterbox-core/src/vocoder.rs:1316` — `istft_from_post`
  clips magnitude at 100 before the iSTFT (upstream `hifigan.py:412`).
- `crates/chatterbox-core/src/tensor.rs:279-282` — `Tensor::gelu` is now
  exact-erf (HF GPT-2 default) instead of the tanh approximation; the
  Abramowitz–Stegun `erf_f32` moved here from `s3gen.rs` so both GELU
  paths share it. Small numerical deviation, not a noise cause.
- `crates/chatterbox-core/src/t3.rs` — new Llama prefill/step agreement
  test (the GPT-2 path already had one; the Llama path had none).
- New tests: `mel_filterbank_is_slaney_normalized` (row peaks at
  `enorm`, 0.044 → 0.0038, not 1.0), `s3gen_mel_10s_is_500_frames`,
  `gelu_exact_erf_spot_values`; `mel_shapes` updated 47 → 50 frames
  for 1 s (the correct upstream value).

NOT done (deliberately out of scope): loading the checkpoint's stored
`tokenizer._mel_filters` instead of recomputing the 128-bin bank
(`docs/noise-isolation.md` §8 item 3 — the recomputed Slaney bank is
close, but the stored bank's exact provenance could not be reproduced
from the librosa formula alone); the atrophied F0 predictor /
`m_source.l_linear` (checkpoint property, audibly inert — see the
isolation doc §3, do not chase).

### Mel-scale check — PASS (temporary probe, deleted after the run)

Prompt mel on `weights-turbo/ref_real.wav` (full 12 s, 600 frames):
mean **−5.02**, median −5.03, range [−11.50, +1.29], band 0 −5.58,
band 79 −8.34. Isolation doc's upstream-faithful Slaney numbers were
mean −4.94, band 0 −5.55, band 79 −8.33 (10 s truncation) — match.
Before the fix: mean −0.60, band 79 −2.76.

### CPU tests — PASS (136 passed, 1 ignored)

`cargo test --workspace`: 136 passed, 0 failed, 1 ignored (real-weights
e2e), re-run after the final formatting fixes. (Was 132 in v0.3; +4 new
tests: Slaney normalization, 500-frame mel, GELU spot values, Llama
prefill/step agreement. The Llama agreement test passes, confirming the
v0.3 KV-cache fix in that path too.)

### Lint / checks — PASS

- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets`: **0 warnings**.
- `cargo check -p chatterbox-core --features cuda`: compiles
  (runtime NOT verified — no GPU on this VM).
- `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm size: `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm`
  **585,409 B raw, 143,530 B gzipped** — under the <3 MB budget.
  (Raw cargo output; the wasm-pack/binding output measured in v0.3 was
  136,683 B / 57,279 B gzipped.)

### Full CLI Turbo synth, same voice + text — COMPLETE, NOISE GONE

```sh
./target/release/chatterbox-rs synthesize --model turbo \
  --text "Hello world, this is a test of the Turbo voice." \
  --voice weights-turbo/ref_real.wav --out weights-turbo/synth_real.wav \
  --max-tokens 120
# log: weights-turbo/synth_real.log
# wrote weights-turbo/synth_real.wav (71056 samples @ 24 kHz, 2.96s)
```

Wall ~12.7 min (launched 13:33, wrote 13:46). Output: 71,056 samples,
2.96 s, finite, **peak 0.2511, RMS 0.0254** (was 0.9900 / 0.4135),
**0.0% samples ≥ 0.999** (was ~9% at ±0.99), crest factor **9.87**
(was 2.39; reference recording: 9.74). Token count is not printed by
the CLI; duration 2.96 s ≈ 71 tokens at ~24 tok/s (Nano probe below:
71 tokens).

**Transcript (whisper-tiny-int8, same local tooling):** *"Hello world,
this is a test of the turbo voice."* recovered verbatim at the start,
then Whisper tiny's usual short-audio hallucination loop continues.
**Verdict: intelligible** — and cleaner than the v0.3 transcript, which
misheard "Hello" as "How" and "Turbo" as "turtle / Turbobo".

### Nano probe re-run — COMPLETE, NOISE GONE

```sh
./target/release/examples/stage_probe_turbo --model nano --weights weights-nano \
  --voice weights-turbo/ref_real.wav \
  --text "Hello world, this is a test of the Turbo voice." \
  --max-tokens 120 --out weights-nano/probe_nano.wav
# log: weights-nano/probe_nano.log
```

- load 14.47 s; prepare_conditionals 89.85 s (emb `[1, 301, 768]`,
  **prompt tokens 250** — was 248, confirming the reflect pad)
- T3 generate **59.30 s for 71 tokens (0.84 s/token)**, EOS; all 71
  valid (< 6561), incl. 1 × 4299 silence mid-phrase (was 74 tokens)
- S3Gen meanflow (2 steps) 130.53 s, mel `[1, 148, 80]` (was `[1, 153, 80]`)
- vocoder 182.96 s, **71,056 samples (2.96 s)**, finite, **peak 0.3757,
  RMS 0.0527** (was 0.9900 / 0.4428)
- **Total ≈ 478 s (8.0 min)** vs 393 s in v0.3 (S3Gen/vocoder slower
  this run; T3 faster — run-to-run wall-clock variance, not a code
  change in those stages)
- **Transcript (whisper-tiny-int8):** *"and the world, this is a test
  of the turbo voice. This is a tests of the turbobo voice…"* — phrase
  recovered, same tiny-model mishearings/repetition loop as v0.3.
  **Verdict: intelligible.**

### Before / after noise metrics (same scripts, `docs/measure_noise*.py`)

`docs/noise-spectrograms/metrics.json` / `metrics_followup.json` now
hold the after numbers; `docs/noise-measurement.md` §11 records the
after table. `probe_real.wav` in the tables below is still the v0.3
stage probe (not re-run — the CLI synth is the Turbo evidence now).

| metric | Turbo before (v0.3) | Turbo after | Nano before (v0.3) | Nano after | ref_real |
|---|---|---|---|---|---|
| Overall RMS | 0.4135 | **0.0254** | 0.4427 | **0.0527** | 0.0467 |
| Peak | 0.9900 | **0.2511** | 0.9900 | **0.3757** | 0.4552 |
| Crest factor | 2.39 | **9.87** | 2.24 | 7.13 | 9.74 |
| Samples ≥ 0.999 | 0.0%* | **0.0%** | 0.0%* | **0.0%** | 0.0% |
| Quietest-decile 10 ms RMS | 0.00296 (−50.6 dBFS) | **0.000149 (−76.5 dBFS)** | 0.00507 (−45.9 dBFS) | **0.000133 (−77.5 dBFS)** | 0.00030 (−70.4 dBFS) |
| Gap flatness | 0.388 | **0.064** | 0.384 | **0.092** | 0.068 |
| Gap spectral centroid | 4028 Hz | **1969 Hz** | 3677 Hz | **2190 Hz** | 1672 Hz |
| Gap energy > 4 kHz | 50.5% | **9.7%** | 39.9% | **2.9%** | 5.1% |
| Gap energy > 8 kHz | 13.1% | **4.1%** | 13.3% | **0.7%** | 0.0% |
| Gap slope 1–8 kHz | −3.1 dB/dec | **−16.7 dB/dec** | −7.2 dB/dec | **−38.5 dB/dec** | −33.1 dB/dec |
| Gap below speech (level-norm.) | 47.7 dB | **48.6 dB** | 43.5 dB | **57.1 dB** | 48.7 dB |
| Quiet frames < 0.005 (10 ms) | 12.4% | **37.5%** | 5.6% | **31.1%** | 31.0% |
| Quiet frames < 0.02 (10 ms) | 22.7% | **56.4%** | 18.0% | **50.7%** | 47.6% |
| Trailing 10×10 ms frames | steady ~0.0040 hiss | **all 0.0001** | steady ~0.005 | **all 0.0001** | — |
| Min 50 ms frame RMS | 0.00136 | **0.00011** | 0.00459 | **0.00010** | 0.00022 |

\* v0.3 "0.0% ≥ 0.999" is the 16-bit quantization view: samples sat at
±0.99 (the `audio_limit` clamp), i.e. ~9% of samples were clamped, not
hard-clipped at 1.0. After the fix nothing reaches the clamp at all.

Reading the after column: the floor is now **at or below the reference
recording's own floor** (−76.5 / −80 dBFS vs −70.4 dBFS), its spectrum is
low-frequency room-tone-like (flatness 0.06–0.09 vs ref 0.068; slope
−17/−38 dB/dec vs ref −33), and the file ends in true silence. The
reported noise is fixed. No human has listened yet — the numbers say
the hiss is gone, a listen is still the final confirmation.

### Still open (not verified on this VM)

- Human listen of a fixed real-voice phrase (numbers + Whisper
  transcript only so far).
- Full CLI Nano `synthesize` (Nano stage probe done, see above; CLI path
  is the same `generate()` the probe exercises).
- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (compile-checked only).

## Round-2 fixes — frontend power placement, HiFT phase, end-click (Dec 5, 2026, cargo/rustc 1.99.1)

Root causes (round-2 audits, full analysis in
`docs/noise-measurement-2.md`): the two 16 kHz frontends fed |X| where
upstream squares before the mel, HiFT confused `sin(phase)` with
`sin(x)`, and the iSTFT kept 16 under-normalized edge samples that
clicked. No denoiser / gate / compressor / loudness stage was added.

### Fixes (files:lines)

- `crates/chatterbox-core/src/audio.rs` — `power_mel_40`: STFT
  magnitudes are now squared **before** `apply_mel` (upstream
  `melspec.py:38-39,42`, `mel_power=2.0`); the post-mel square is
  gone. `log_mel_128`: magnitudes squared before the mel (upstream
  `s3tokenizer.py:161`, `stft.abs()**2`) and the last STFT frame is
  dropped (`[..., :-1]`; absorbed by `tokenize_wav`'s `max_len * 4`
  truncation for the 6 s prompt — 601 → 600 frames). `log_mel_80_s3gen`
  is deliberately NOT squared: upstream Matcha-TTS `mel_spectrogram`
  is a magnitude mel (`sqrt(spec.pow(2).sum(-1) + 1e-9)`), documented
  in the function comment so nobody "fixes" it later.
- `crates/chatterbox-core/src/vocoder.rs:1302-1345` — new
  `mag_phase_to_complex`: `phase = sin(x)`, `real = mag·cos(phase)`,
  `imag = mag·sin(phase)` (upstream `hifigan.py:440,404-413`); the old
  `mag·√(1−sin²x)` (`|cos x|` where `cos(sin x)` is needed) is gone.
  `istft_from_post` now trims `n_fft/2 = 8` samples from each end of
  the overlap-add output, matching upstream `torch.istft(center=True)`,
  so output is exactly `480·T_mel` samples (was `480·T_mel + 16`). The
  trim removes the edge samples whose Hann envelope is ~0.0015 and
  whose normalization amplified the final frame ~26× into the 0.21
  end-click. Length-dependent tests updated: `istft_from_post_shape`
  52 → 36, full-vocoder 1456 → 1440 / 976 → 960, `shapes.rs`
  1936 → 1920.
- `crates/chatterbox-core/src/t3_gpt2.rs:532,550` — the T3 progress
  log printed the step index (`generated 0 tokens` at step 0, then
  nothing for a 71-token run); it now logs `generated.len()` every
  100 steps plus a final total. The log now reads `generated 79
  tokens` (Turbo) / `generated 67 tokens` (Nano).
- New tests: `power_mel_40_squares_before_mel`,
  `log_mel_128_squares_before_mel` (independent reference from
  `stft_mag` + filterbank; the old placement fails by ~52×),
  `phase_reconstruction_spot_values` (`mag·e^{i·sin x}` values +
  magnitude preservation), `istft_from_post_has_no_end_click`
  (DC-only final frame: untrimmed it clamps at ±0.99, trimmed peak
  < 0.2). `mel_shapes` now asserts `log_mel_128` is exactly 100
  frames for 1 s (101 STFT frames minus the dropped last one).
- `docs/ARCHITECTURE.md` — the `istft_from_post` length note now
  records the center trim and the click mechanism.

### CPU tests — PASS (140 passed, 1 ignored)

`cargo test --workspace`: 140 passed, 0 failed, 1 ignored
(real-weights e2e). Core lib 115, shapes 12, cli_help 5 (1 ignored),
tokenizer_fixture 4, config_fixture 2, wav_header 2. Was 136; +4 new
tests, all listed above.

### Lint / checks — PASS

- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets`: **0 warnings** (one
  `needless_range_loop` in the new end-click test was fixed by
  filling the channel slice instead of indexing it).
- `cargo check -p chatterbox-core --features cuda`: compiles
  (runtime NOT verified — no GPU on this VM).
- `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm size: `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm`
  **585,409 B raw, 143,530 B gzipped** — byte-identical to round 2,
  under the <3 MB budget.

### Full CLI Turbo synth, same voice + text — COMPLETE, LEVEL FIXED, CLICK GONE

```sh
./target/release/chatterbox-rs synthesize --model turbo \
  --text "Hello world, this is a test of the Turbo voice." \
  --voice weights-turbo/ref_real.wav --out weights-turbo/synth_real.wav \
  --max-tokens 120
# log: weights-turbo/synth_real.log
# turbo t3: generated 79 tokens
# wrote weights-turbo/synth_real.wav (78720 samples @ 24 kHz, 3.28s)
```

Wall ~14.2 min (850 s). Note: the first attempt was killed by a VM
runtime restart at ~11.5 min (after T3, before any output was
written; the old file was untouched). The re-run is deterministic —
same 79 tokens. Output: 78,720 samples = 480 × 164 mel frames,
**peak 0.4131, RMS 0.0528, −23.8 LUFS** (round 2: 0.2511 / 0.0254 /
−30.5 LUFS; reference: 0.4552 / 0.0467 / −24.4 LUFS). Speech-frame
RMS **0.1003** (round 2: 0.0435; ref 0.0822); gap floor **−76.9
dBFS** (round 2: −75.8; ref −70.4); speech-vs-gap SNR **57.0 dB**
(round 2: 48.6; ref 48.7). Gain to match ref speech: **−1.7 dB**
(round 2: +5.5 dB). End-click: **gone** — last-16 LSB are ±1 count,
max |last 32| 0.0001 (round 2: 0.2082).

**Transcript (whisper-tiny-int8, same local tooling):** *"Hello world,
this is a test of the turbo voice."* recovered verbatim at the start,
then Whisper tiny's usual short-audio hallucination loop continues.
**Verdict: intelligible.**

### Nano probe re-run — COMPLETE

```sh
cargo build --release -p chatterbox-cli --examples
./target/release/examples/stage_probe_turbo --model nano --weights weights-nano \
  --voice weights-turbo/ref_real.wav \
  --text "Hello world, this is a test of the Turbo voice." \
  --max-tokens 120 --out weights-nano/probe_nano.wav
# log: weights-nano/probe_nano.log
```

- load 14.70 s; prepare_conditionals 124.24 s (emb `[1, 300, 768]`,
  **prompt tokens 250** — emb is 300 not 301 this round: the dropped
  last 128-bin mel frame)
- T3 generate **56.09 s for 67 tokens (0.84 s/token)**, EOS; all 67
  valid (< 6561), incl. 1 × 4299 silence mid-phrase (round 2: 71 tokens)
- S3Gen meanflow (2 steps) 123.59 s, mel `[1, 140, 80]` (was `[1, 148, 80]`)
- vocoder 167.67 s, **67,200 samples (2.80 s)** = 480 × 140 exactly,
  finite, **peak 0.2895, RMS 0.0487, −25.0 LUFS** (round 2: 0.3757 /
  0.0527 / −24.5 LUFS; ref −24.4 LUFS)
- **Total ≈ 487 s (8.1 min)**. Caveat: the first Nano run of this
  round used a stale pre-fix example binary (71,056 samples, old
  `generated 0 tokens` log, byte-identical token list to round 2) and
  was discarded; the numbers above are from the re-run after
  `cargo build --release --examples`.
- **Transcript (whisper-tiny-int8):** *"Hello world, this is a test
  of the turbo voice."* recovered verbatim at the start, then the
  usual loop. **Verdict: intelligible.**

### Round-3 metrics (same script family, `docs/measure_noise_round3.py`)

Full table + plots in `docs/noise-measurement-3.md`,
`docs/noise-spectrograms/metrics_round3.json`. Round-2 files preserved
as `weights-turbo/synth_real_r2.wav` / `.log` and
`weights-nano/probe_nano_r2.wav` / `.log`.

| metric | Turbo r3 | Turbo r2 | Nano r3 | Nano r2 | ref_real |
|---|---|---|---|---|---|
| Overall RMS | 0.0528 | 0.0254 | 0.0487 | 0.0527 | 0.0467 |
| Peak | 0.4131 | 0.2511 | 0.2894 | 0.3757 | 0.4552 |
| Integrated loudness (LUFS) | **−23.8** | −30.5 | −25.0 | −24.5 | −24.4 |
| Speech RMS, top quartile | 0.1003 | 0.0435 | 0.0882 | 0.0971 | 0.0822 |
| Gap floor (dBFS) | −76.9 | −75.8 | −75.8 | −77.3 | −70.4 |
| Speech-vs-gap SNR | 57.0 dB | 48.6 dB | 54.8 dB | 57.1 dB | 48.7 dB |
| HNR, median voiced frame | **3.4 dB** | 3.9 dB | **4.9 dB** | 1.9 dB | 9.1 dB |
| Voiced fraction | 0.76 | 0.70 | 0.93 | 0.77 | 0.94 |
| End-click, max \|last 32\| | **0.0001** | 0.2082 | **0.0002** | 0.2076 | 0.0923 (speech) |
| Gain to match ref speech | −1.7 dB | +5.5 dB | −0.6 dB | −1.5 dB | — |
| Gain to −16 LUFS | +7.8 dB (peak 1.01) | +14.5 dB (peak 1.34) | +9.0 dB (peak 0.82) | +8.5 dB (peak 1.00) | +8.4 dB (peak 1.20) |

S3Gen mel vs prompt mel (speech frames, output-audio mel, log units):
Turbo overall −4.06 vs prompt −4.13 (was −4.62); mid-band deficit
roughly halved (bands 40–70: −0.63/−0.16 vs −1.16/−0.91), but the top
band overshot (+1.23 vs +0.58) and band 10–25 went hot (+0.62 vs
+0.09). Nano overall/bands essentially unchanged from round 2.

**HNR, reported honestly: Nano recovered (voiced 1.9 → 4.9 dB,
voiced fraction 0.93, near the reference's 0.94); Turbo did NOT
(voiced 3.9 → 3.4 dB, median 2.2 → 1.4 dB), and Turbo's
speech-frame flatness rose (0.0002 → 0.0058) while Nano's stayed at
0.0003.** The two models emitted different token sequences this
round, so HNR is confounded with token content. Since Nano shares
the vocoder and recovered, the remaining Turbo breathiness is now
isolated to the Turbo path's tokens/mel, not the shared vocoder.
Next investigation: vocode the reference's mel (round-2 §13
follow-up 1) to separate vocoder from tokens/mel.

### Still open after round 3

- Turbo voiced HNR (3.4 dB vs ref 9.1 dB) — the one remaining
  quality gap.
- Human listen of a round-3 real-voice phrase (numbers + Whisper
  transcript only so far).
- CUDA runtime (no GPU on this VM); WebGPU in a real browser
  (compile-checked only).

## v0.3 — Turbo (Dec 2, 2026, cargo/rustc 1.99.1)

### CPU tests — PASS (132 passed, 1 ignored)

```
cargo test --workspace
```

- chatterbox-core lib: **107 passed, 0 failed** (was 90 in v0.2; new:
  GPT-2 block shapes + prefill/step agreement + `generate_turbo`
  termination, Conv1D-transpose load test, BPE fixture round-trip +
  Turbo `punc_norm`, meanflow mixer identity + 2-step `basic_euler` +
  `forward_meanflow` == `forward` with identity mixer, Turbo
  conditioning incl. > 5 s enforcement and 375-token truncation,
  KV-cache transpose fix)
- tokenizer_fixture: 4 passed; config_fixture: 2 passed
- shapes: **12 passed**; wav_header: 2 passed; cli_help: 5 passed,
  **1 ignored** (`synthesize_real_weights` — see below)
- **Total: 132 passed, 0 failed, 1 ignored.**

### Lint — PASS

```
cargo fmt --all --check   # clean
cargo clippy --workspace --all-targets   # 0 warnings
```

### CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

No GPU / `nvidia-smi` on this VM (compile-only).

### wasm32 — BUILDS, size measured (v0.3)

```
cargo check -p chatterbox-wasm --target wasm32-unknown-unknown   # clean
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-pack build --target web --release --out-dir crates/web/pkg-test
binaryen-version_130/bin/wasm-opt --enable-bulk-memory -Oz \
    crates/web/pkg-test/chatterbox_wasm_bg.wasm -o ...opt.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 585,409 | — |
| `chatterbox_wasm_bg.wasm` (wasm-pack / wasm-bindgen output) | **136,683** | **57,279** |
| same, after `wasm-opt -Oz` | **121,012** | **55,869** |

Budget: **< 3 MB gzipped — met** (57,279 gzipped unoptimized,
55,869 after `-Oz`). `wasm-pack build` itself now works on this VM
(v0.2's "wasm-pack is broken" note is stale); only its built-in
wasm-opt step still fails (binaryen 130 download from GitHub releases
blocked by the egress proxy), so it is disabled in
`crates/chatterbox-wasm/Cargo.toml`
(`[package.metadata.wasm-pack.profile.release] wasm-opt = false`).
Binaryen 130 was downloaded with `curl`, extracted to a scratch dir
(`binaryen-version_130/`, removed after use), and run manually.
Two gotchas, both recorded: (1) wasm-opt on the wasm-pack output
fails validation without `--enable-bulk-memory` — the module uses
`memory.copy`/`memory.fill` but `strip = true` drops the
`target_features` section that would declare bulk-memory; (2)
`wasm-pack --out-dir` resolves relative to the crate dir, so the
first v0.3 run landed in `crates/web/pkg-test/` (removed after
measuring) — the shipped demo still uses `web/pkg/`.

### Turbo weights — DOWNLOADED, sizes verified, keys verified

Downloaded with `curl -L --fail --retry 3 -C -` via
`download-turbo.sh` (the CLI's own `download` fails on this VM:
`ureq`/rustls does not trust the egress proxy's MITM CA — same
known quirk as v0.2). `s3gen.safetensors` was hardlinked from
`weights/` (same blob). All byte counts match the manifest exactly:

| File | Bytes | Expected |
|---|---|---|
| `t3_turbo_v1.safetensors` | 1,915,480,052 | 1,915,480,052 |
| `s3gen_meanflow.safetensors` | 1,064,875,036 | 1,064,875,036 |
| `s3gen.safetensors` | 1,056,484,620 | 1,056,484,620 |
| `ve.safetensors` | 5,695,784 | 5,695,784 |
| `vocab.json` | 999,186 | 999,186 |
| `merges.txt` | 456,318 | 456,318 |
| `tokenizer_config.json` | 3,878 | 3,878 |
| `conds.pt` | 169,454 | 169,454 |

Key verification (safetensors header parses, no full load):
- `t3_turbo_v1.safetensors`: **299 keys** — 24 layers × 12 + 11
  top-level. `c_attn.weight` `[1024, 3072]`, `c_fc.weight`
  `[1024, 4096]`, `mlp.c_proj.weight` `[4096, 1024]` — Conv1D
  `[in, out]`, transposed at load. `speech_head` `[6563, 1024]`,
  `text_head` `[50276, 1024]`, `spkr_enc` `[1024, 256]` standard
  `[out, in]`. `wte` present but never loaded (deleted upstream).
- `s3gen_meanflow.safetensors`: **2,491 keys**; mixer key
  `flow.decoder.estimator.time_embed_mixer.weight` exists with shape
  `[1024, 2048]` (matches `Linear(2048→1024, bias=False)`). The only
  other meanflow-only key vs the standard checkpoint is the
  `tokenizer.window` buffer (ignored by the loader).

### BPE — VERIFIED against the real Turbo vocab

The stage probe encodes `"Hello world."` (after Turbo `punc_norm`)
as `[15496, 995, 13]` — the canonical GPT-2 ids (`Hello` 15496,
` world` 995, `.` 13) — and decodes back. The unit-test fixture
(`"Hello world"` → `[11, 16]` in a mini vocab) covers the merge
machinery without the weights.

### Real-weights Turbo probe — PIPELINE PROVEN END-TO-END

`crates/chatterbox-cli/examples/stage_probe_turbo.rs`, release,
`--weights weights-turbo --voice weights/ref6.wav --text "Hello world"
--max-tokens 8 --out weights-turbo/probe_out.wav`
(log `weights-turbo/probe.log`):

- load OK in **18.05 s** (GPT-2 T3 + meanflow S3Gen + S3Gen + VE +
  BPE tokenizer, all `from_weights` loaders pass against the real
  files)
- prepare_conditionals OK **+42.07 s**: prompt emb `[1, 151, 1024]`,
  prompt tokens 148 (6 s ref → 148 tokens, under the 375 cap)
- BPE: `"Hello world."` → `[15496, 995, 13]`
- T3 generate 9 tokens (1 prefill + 8 steps) **+53.49 s
  (5.94 s/token)**: `[757, 109, 3961, 4540, 4834, 5830, 4372, 3644,
  716]` — all valid (< 6561), no EOS in 8 capped tokens
- S3Gen `tokens_to_mel` (meanflow, 2 steps) OK **+35.79 s**, mel
  `[1, 23, 80]` (23 generated frames)
- vocoder OK **+21.58 s**: 11,056 samples (0.46 s audio),
  finite=true, peak=0.2609, rms=0.0795
- wrote `weights-turbo/probe_out.wav`
- **Total ~2.9 min for 8 capped tokens.**

Comparison vs v0.2 (standard Llama path, same VM, same naive CPU
engine): T3 **5.94 s/token vs 17.1 s/token** — but the v0.2 number
was measured with the KV-cache time/head bug present (see below), so
it is not a clean apples-to-apples speedup; the Turbo number is
post-fix and includes the ~380-token prefill amortized over 9 tokens.
CFM: meanflow **2 steps in 35.79 s** for 23 mel frames vs v0.2's
10-step cosine Euler + CFG (123.5 s for 9 mel frames, batch-doubled
CFG) — again not directly comparable (different token counts and
CFG), but the 2-step path is real and measured.

**No real human voice reference exists in this repo.** The probe
reference `weights/ref6.wav` is a **6 s, 440 Hz sine tone** (24 kHz
mono, created as a probe fixture, gitignored) — the Turbo pipeline
requires > 5 s, and the standard `weights/ref.wav` is only 3 s.
The probe therefore proves the pipeline runs + its timing, NOT
voice quality; EOS/babbling behaviour against a sine tone is
expected to be poor (no EOS in the 8 capped tokens). Nobody has
listened to a real-voice phrase yet.

### KV-cache bug — found by a v0.3 test, fixed, affects v0.2

`nn.rs`: `KvCache` appends store `[seq, batch, heads, head_dim]`,
but `k_tensor()`/`v_tensor()` returned the raw bytes declared as
`[batch, heads, seq, head_dim]` — time and head axes swapped. The
GPT-2 prefill/step equivalence test caught it (layer-0 outputs for
tokens 0..3 differed by 0.0175 between a 5-token and a 4-token
prefill, last token agreed). Fixed by transposing in the accessors;
prefill/step agreement is now exact (diff 0). **This also affected
v0.2's Llama path** — standard generation before v0.3 attended to
mixed head/time keys, so all v0.2 real-weights numbers (17.1 s/token,
the detached `synthesize` babbling) were measured with wrong
attention. The fix is in `nn.rs` (shared by both T3 backends) and is
covered by the prefill/step tests.

### CLI smoke — PASS

```
./target/release/chatterbox-rs --help   # exit 0, 3 subcommands
./target/release/chatterbox-rs info --model turbo --json
#   prints turbo config (text 50276, speech 6563, cond prompt 375, GPT-2 1024/24/16)
./target/release/chatterbox-rs download --model turbo --dry-run
#   "all turbo weights present in weights-turbo"
./target/release/chatterbox-rs download --model nano --dry-run
#   lists 7 files (t3_nano_v1.safetensors 869,899,204 B + turbo meanflow/s3gen/ve/tokenizer)
./target/release/chatterbox-rs synthesize --model turbo --text "Hello world" \
    --voice weights/ref.wav --out weights-turbo/err.wav
#   -> Error: audio error: Audio prompt must be longer than 5 seconds! (got 3.00s)
./target/release/chatterbox-rs synthesize --model turbo --text "Hello" \
    --voice weights/ref6.wav --out weights-turbo/err2.wav --weights /nonexistent
#   -> Error: weights not found: missing 7 in /nonexistent: ... Run `chatterbox-rs download --model turbo`.
```

### Still open (not verified on this VM)

- Full CLI Nano `synthesize` (Nano stage probe done, see follow-up below;
  CLI path is the same `generate()` the probe exercises, so this is a
  formality, not a new code path).
- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (compile-checked only).
- Human listen of a real-voice phrase (intelligibility is established by
  Whisper transcript below, not by ear).

### v0.3 follow-up — real-voice Turbo synth + Nano probe (Dec 2, 2026)

#### Real voice — SOURCED + VERIFIED SPEECH

- Source: LibriVox solo recording **"Pride and Prejudice (version 2)"**,
  Jane Austen, read by **Annie Coleman**, 2006-01-23, archive.org item
  `solo_pride_librivox`, file
  `prideandprejudice_01-04_austen_apc_64kb.mp3` (27:08, 64 kbps MP3,
  22.05 kHz stereo). Direct URL:
  `https://archive.org/download/solo_pride_librivox/prideandprejudice_01-04_austen_apc_64kb.mp3`
  License: **public domain** (LibriVox recordings are public domain).
- Segment used: **60–72 s** of the chapters 1–4 file (early Chapter 1
  narration, single speaker), converted with ffmpeg to 16 kHz mono WAV:
  `weights-turbo/ref_real.wav` (gitignored), **12.000 s**, 192,000
  samples, RMS 0.0467, peak 0.4552, ffmpeg volumedetect mean −26.6 dB.
  (Two other windows measured: 30–42 s mean −30.3 dB, 120–132 s mean
  −23.1 dB; 60–72 s chosen as clean mid-level narration.)
- Verified as speech by local transcription (whisper-tiny-int8 via the
  fixed whisper.apr **v3** bundle — the v2 bundle traps on the
  `Instant::now` wasm timer bug; helper script saved outside the repo
  at `~/workspace/transcribe-whisper.mjs`): the first sentences come
  back correctly as the *Pride and Prejudice* opening — *"My dear Mr.
  Bennett said his lady to him one day, 'Have you heard that Netherfield
  Park is let at last?'"* (Whisper tiny then hallucinates repetitions;
  the opening is unambiguous). LibriSpeech was tried first and is NOT
  usable from this VM: the Hugging Face `librispeech_asr` rows API
  returns 401 (gated dataset).
- `prepare_conditionals` accepts the 16 kHz mono ref as-is (any sample
  rate; resampled internally to 24 kHz / 16 kHz). 12 s → prompt tokens
  248 (under the 375 cap), prompt emb `[1, 301, 1024]`.

#### Full CLI Turbo synthesize — COMPLETE, EOS, INTELLIGIBLE

```sh
./target/release/chatterbox-rs synthesize --model turbo \
  --text "Hello world, this is a test of the Turbo voice." \
  --voice weights-turbo/ref_real.wav --out weights-turbo/synth_real.wav \
  --max-tokens 120
# log: weights-turbo/synth_real.log
# wrote weights-turbo/synth_real.wav (77296 samples @ 24 kHz, 3.22s)
```

- Wall ~13 min (launched 13:23, wrote 13:36). Cap `--max-tokens 120`;
  default is 1000, which would have been ~80 min at Turbo CPU speed —
  always cap on this VM.
- Output: `weights-turbo/synth_real.wav`, **77,296 samples @ 24 kHz,
  3.22 s**, finite=true, **peak 0.9900, RMS 0.4135**, 98.7% nonzero.
  Peak 0.99 is the HiFT vocoder's by-design `audio_limit` clamp
  (`vocoder.rs:1327`); ~9% of samples sit at ±0.99 (model saturation,
  not a port bug). Final 0.22 s fades to RMS 0.024 (`trim_fade`).
- **Tokens: 78 + EOS.** The CLI does not print the token count; the
  number comes from the stage probe below, run with the identical
  text/voice/cap/seed (0) — 78 tokens, stopped on EOS before the 120
  cap. 78 tokens ≈ 3.22 s audio ≈ 24 tok/s, matching the ~25 tok/s
  design rate.
- **Transcript (whisper-tiny-int8, same local tooling):** first
  repetitions — *"How the world, this is a test of the turtle voice.
  Hello world! This is A Test Of The Turtle voice! Hello world, This
  Is A TEST OF THE Turbobo Voice."* The target phrase is recovered in
  full; Whisper tiny mishears the rare word "Turbo" as "turtle /
  Turbobo / Turbbo" (and repeats the phrase — its known short-audio
  hallucination loop). **Verdict: intelligible.** Metrics prove the
  pipeline runs; this transcript is what proves it sounds right. No
  human has listened yet.

#### Turbo stage probe, real voice — per-stage timings

```sh
./target/release/examples/stage_probe_turbo --weights weights-turbo \
  --voice weights-turbo/ref_real.wav \
  --text "Hello world, this is a test of the Turbo voice." \
  --max-tokens 120 --out weights-turbo/probe_real.wav
# log: weights-turbo/probe_real.log
```

- load **16.64 s**; prepare_conditionals **77.00 s** (emb `[1, 301,
  1024]`, 248 prompt tokens — vs 42.07 s / 148 tokens for the 6 s sine
  ref); BPE `"Hello world, this is a test of the Turbo voice."` →
  `[15496, 995, 11, 428, 318, 257, 1332, 286, 262, 22278, 3809, 13]`
- T3 generate **390.47 s for 78 tokens (5.01 s/token)**, EOS reached
  (78 < 120 cap); all 78 valid (< 6561), incl. 2 × 4299 silence
  mid-phrase
- S3Gen meanflow (2 steps) **98.22 s**, mel `[1, 161, 80]`
- vocoder **149.52 s**, 77,296 samples (3.22 s), finite=true,
  peak 0.9900, rms 0.4279; wrote `weights-turbo/probe_real.wav`
- **Total ≈ 732 s (12.2 min).**
- First probe attempt was killed by a service/VM restart mid-run
  (prepare had finished: 78.14 s, 248 prompt tokens); re-run completed
  cleanly. `/tmp` does not survive a restart — the transcribe helper
  now lives under `~/workspace/`.
- **Non-bit-reproducibility, NOT a bug:** `synth_real.wav` vs
  `probe_real.wav` differ in 74,760 / 77,296 samples (same length,
  same 77,296-sample count) despite identical tokens/seed — because
  `S3Gen::tokens_to_mel` seeds its flow-matching starting noise from
  `SystemTime::now()` (`s3gen.rs:2178-2184`), matching upstream's
  fresh-noise behaviour. T3 tokens are seed-deterministic; the
  mel/vocoder stage is not bit-reproducible run-to-run. The probe
  output transcribes as the same phrase (*"Honey World, this is a
  test at the turbo voice. … Hello world! This has attached it to
  Turbo Voice?"*), confirming content is stable across noise draws.
  A `--seed` for S3Gen would be needed for full determinism (not
  implemented; no code change made for this run).

#### Nano real-weights probe — COMPLETE, EOS, INTELLIGIBLE, 5.4× faster T3

- Download: `curl` (CLI `download` fails on this VM — rustls does not
  trust the egress-proxy MITM CA, known quirk).
  `t3_nano_v1.safetensors` **869,899,204 B exact** from
  `https://huggingface.co/ResembleAI/chatterbox-nano/resolve/main/t3_nano_v1.safetensors`
  (~3.5 min at ~4 MB/s). The other 6 manifest files are the Turbo
  files, **hardlinked** from `weights-turbo/` (no re-download):
  `s3gen_meanflow.safetensors`, `s3gen.safetensors`, `ve.safetensors`,
  `vocab.json`, `merges.txt`, `tokenizer_config.json` (plus
  `special_tokens_map.json`, `added_tokens.json`, `conds.pt`).
  `weights-nano/` is gitignored.
- Probe (same voice/text/cap 120, `--model nano`,
  log `weights-nano/probe_nano.log`):

```sh
./target/release/examples/stage_probe_turbo --model nano --weights weights-nano \
  --voice weights-turbo/ref_real.wav \
  --text "Hello world, this is a test of the Turbo voice." \
  --max-tokens 120 --out weights-nano/probe_nano.wav
```

- load **9.07 s** (vs Turbo 16.64 s); prepare_conditionals **75.39 s**
  (emb `[1, 301, 768]` — GPT-2-small 768-dim — 248 prompt tokens)
- T3 generate **68.98 s for 74 tokens (0.93 s/token)** — **5.4× faster
  than Turbo's 5.01 s/token**; EOS reached (74 < 120 cap)
- S3Gen meanflow (2 steps) **94.62 s**, mel `[1, 153, 80]`; vocoder
  **144.80 s**, **73,456 samples (3.06 s)**, finite=true,
  peak 0.9900, rms 0.4428; wrote `weights-nano/probe_nano.wav`
- **Total ≈ 393 s (6.5 min)** vs Turbo 12.2 min. S3Gen/vocoder dominate
  both (shared weights); Nano's win is entirely the smaller T3.
- **Transcript (whisper-tiny-int8):** *"Bam world, this is a test of
  the turboboice. … This is a Test of the Turbobois. The World! This
  Is A Test Of The Turbo Voice."* — same phrase, intelligible; same
  tiny-model mishearings ("Hello" → "Bam", "Turbo" → "turbobo").
- **No Nano-specific failures.** No code changes were needed for any
  run in this follow-up, so **no push** (local tree = remote main
  `13927a62` content; verified identical trees before starting).

### Coordinator re-verification — v0.3 (Dec 2, 2026, cargo/rustc 1.99.1, independent re-run)

- `cargo test --workspace`: **132 passed, 0 failed, 1 ignored** — matches
  the implementer's report exactly (core lib 107, shapes 12, fixtures 6,
  wav_header 2, cli_help 5 + 1 ignored).
- `cargo fmt --all -- --check`: clean. `cargo clippy --workspace
  --all-targets`: **0 warnings** (grep count 0).
- `cargo check -p chatterbox-core --features cuda`: clean (compile-only).
  `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm rebuilt independently with `wasm-pack build crates/chatterbox-wasm
  --target web --out-dir ../../web/pkg --no-opt`: `web/pkg/
  chatterbox_wasm_bg.wasm` **136,683 B raw** (exact match with the
  implementer's number), **57,156 B gzipped** (implementer: 57,279 B;
  trivial gzip variance) — under the <3 MB budget.
- CLI smoke re-run: `--help`, `info --model turbo`, `download --model
  turbo --dry-run` ("all turbo weights present"), `download --model nano
  --dry-run` (7 files) all pass. Turbo synthesize with the 3 s ref errors
  exactly as documented: `Audio prompt must be longer than 5 seconds!
  (got 3.00s)`, no output file written.
- Probe log `weights-turbo/probe.log` read back: load 18.05 s,
  prepare_conditionals +42.07 s, T3 9 tokens +53.49 s (5.94 s/token),
  meanflow tokens_to_mel +35.79 s, vocoder +21.58 s, 11,056 samples,
  finite=true, peak 0.2609 — matches the implementer's report.
- Remote tip re-checked before push: `7d9a74c7`, unchanged since v0.2.

## v0.2 — coordinator re-verification (Dec 2, 2026, cargo/rustc 1.99.1)

### CPU tests — PASS (113 passed, 1 ignored)

```
cargo test --workspace
```

- chatterbox-core lib: **90 passed, 0 failed** (was 46 in v0.1; new:
  Conformer/rel-pos/U-Net, S3TokenizerV2 encoder, HiFT, CAMPPlus,
  Perceiver shared-attn, weight-norm parametrizations format,
  `add_row_bias` 3-D generalization)
- tokenizer_fixture: 4 passed; config_fixture: 2 passed
- shapes: **12 passed** (was 9; new: HiFT ResBlock/upsample/full-vocoder,
  CAMPPlus shape+embed)
- wav_header: 2 passed; cli_help: 5 passed, **1 ignored**
  (`synthesize_real_weights` — see "Real-weights e2e" below)
- **Total: 113 passed, 0 failed, 1 ignored.**

### Lint — PASS

```
cargo fmt --all -- --check   # clean
cargo clippy --workspace --all-targets   # 0 warnings
```

The workers' code initially had 1 clippy error (`approx_constant` in
`s3gen.rs`) + 30 warnings; all fixed in integration (real fixes for the
loops/precision/`is_multiple_of`/`div_ceil` cases, scoped
`#[allow(clippy::too_many_arguments)]` on the 9-arg `from_weights`
constructors). One real bug found by a test during integration:
`Tensor::add_row_bias` was 2-D-only and the corrected Perceiver's 3-D
`[1, 32, 1024]` projections failed on it — generalized to last-dim
broadcast for any ndim ≥ 2.

### CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

- No GPU / `nvidia-smi` on this VM (compile-only). NVRTC elementwise
  kernels (`cb_add` / `cb_mul` / `cb_rmsnorm`) are compile-checked only;
  runtime needs a CUDA machine with the toolkit (for NVRTC).

### wasm32 — BUILDS, size measured (v0.2)

```
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 572,399 | — |
| `web/pkg/chatterbox_wasm_bg.wasm` (wasm-bindgen output) | **125,291** | **53,495** |
| `web/pkg/chatterbox_wasm.js` (glue) | 20,700 | — |

Budget: **< 3 MB gzipped — met** (53,495 gzipped, up from v0.1's 46,948
as the new modules landed). `wasm-opt` is still unavailable on this VM:
`wasm-pack build` compiles and runs wasm-bindgen fine but fails
downloading binaryen (`failed to download ... binaryen-version_130 ...
tar.gz` — GitHub releases blocked by the egress proxy), so no `-Oz`
number yet; CI installs it and gates on gzipped `_bg.wasm`.
`wasm-bindgen` CLI 0.2.130 was already installed (matches the crate).
Note: `strip = true` makes wasm-bindgen warn about the missing
`target_features` section; benign.

### Real-weights e2e — PIPELINE PROVEN END-TO-END (see below)

- Weights downloaded with `curl` (the CLI's own `download` fails on
  this VM: `ureq`/rustls does not trust the egress proxy's MITM CA —
  `io: invalid peer certificate: UnknownIssuer`. Known VM quirk, same
  as the `reqwest`/rustls note in the workspace AGENTS.md. `curl`
  works; all 5 files landed with exact expected sizes:
  `t3_cfg.safetensors` 2,129,653,744 B, `s3gen.safetensors`
  1,056,484,620 B, `ve.safetensors` 5,695,784 B, `tokenizer.json`
  25,470 B, `conds.pt` 107,374 B).
- Stage probe (`crates/chatterbox-core/examples/stage_probe.rs`,
  release, detached `nohup`, 3 s sine-tone reference):
  - load OK in **16.0 s** (all `from_weights` loaders pass against the
    real files — this is what caught the v0.1 T3 key-name bug, below)
  - prepare_conditionals OK **+24.1 s**: prompt_tokens=73,
    prompt_mel_frames=147, emb=[1, 192]
  - T3 generate 5 tokens **+85.5 s (17.1 s/token)**:
    `[2731, 1747, 1751, 4168, 1984]`
  - tokens_to_mel OK **+123.5 s**, mel shape `[1, 9, 80]`
  - vocoder OK **+8.1 s**: 4,336 samples (0.18 s audio),
    finite=true, peak=0.9900
  - **Total ~4.3 min for 5 tokens.** No errors, finite audio out.
- Full CLI `synthesize --text "Hello world"` (release, detached,
  pid 2533, log `weights/synth.log`, output `weights/out.wav`):
  STILL RUNNING at push time (~10 min CPU, no output — the CLI prints
  nothing until the end). At 17 s/token it is ~35 tokens in with no
  EOS yet, which suggests the model is babbling against the sine-tone
  reference (a real voice may stop sooner) or simply needs longer.
  An earlier foreground run was killed by the exec service at ~59 min
  (SIGTERM, no output — likely ~200 tokens without EOS). The probe
  above is the end-to-end proof; the detached CLI run is left to
  finish and its result should be recorded when it lands. If it is
  still running after ~30 min, kill it and treat "no EOS against a
  sine reference" as the finding, not a product bug, until tested
  with a real voice.
- **T3 key-name bug found + fixed by the real-weights run (v0.2
  integration):** v0.1's `T3::from_weights` assumed HF Llama
  `model.layers.*` / `model.norm.weight` /
  `cond_enc.speaker_proj.weight` / `cond_enc.emotion_proj.weight`.
  The real checkpoint uses `tfmr.layers.*` / `tfmr.norm.weight` /
  `cond_enc.spkr_enc.{weight,bias}` (with bias — v0.1 dropped it) /
  `cond_enc.emotion_adv_fc.weight`. Load failed with "missing 273
  required tensors" until fixed; after the fix, load passes in 16 s.
  `tfmr.embed_tokens.weight` [8, 1024] exists in the file but is unused
  by upstream's forward and is ignored (documented in `t3.rs`).
- `/tmp` was wiped mid-run by an exec-service restart (the first
  reference wav vanished); reference audio now lives at
  `weights/ref.wav` (gitignored). Do not rely on `/tmp` for artifacts.

### CLI smoke — PASS

```
./target/release/chatterbox-rs --help   # exit 0, 3 subcommands
./target/release/chatterbox-rs info     # v0.2 text (Conformer 6+4, CAMPPlus, shared-attn Perceiver)
./target/release/chatterbox-rs synthesize --text hello --voice no.wav --out /tmp/o.wav --weights /tmp/no-weights
# -> Error: weights not found ... (unchanged from v0.1)
```

## Push (v0.2, Dec 2, 2026)

- Remote tip checked first: `a4aeac6a` (unchanged since v0.1), remote
  tree 45 blobs / 60 entries; local file set 46 (all 45 remote files
  + new `examples/stage_probe.rs`), no deletions — safe to push.
- `ghapi push-local` → commit **`64de3e7607889f1114bfb4315d4c4fb9c93e3c4b`**,
  parent `a4aeac6a`, 46 files, 593,719 bytes.
- Verified by authenticated read-back: remote tip is `64de3e76`,
  tree `afe2c7e0`, **46 blobs / 61 entries, exact match with local**
  (no missing, no extra). Local commit `99ac531` holds the same content.

## Still open (not verified on this VM)

- Full CLI `synthesize` completion + audio quality judgement (running
  detached, pid 2533; probe proves the path end-to-end, CLI run pending).
  **Audio quality is unverified**: the probe's output is 0.18 s of
  sine-reference speech — finite and shaped correctly, but nobody has
  listened to a real-voice phrase yet. The Perceiver head-count
  assumption (4 heads; upstream redacts the default) is the prime
  suspect if it sounds wrong.
- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (`webgpu_selftest()` needs a browser
  with WebGPU; compile-checked only).
- `wasm-opt -Oz` size (binaryen download blocked on this VM).

## CPU tests — PASS

```
cargo test --workspace
```

- chatterbox-core lib: **46 passed, 0 failed**
- tokenizer_fixture: 4 passed (load/vocab, encode "hello world" → [4,3,5],
  unknown → [UNK], decode round-trip)
- config_fixture: 2 passed
- shapes: 9 passed (T3 prefill/logits, CFG generate, Perceiver, VoiceEncoder,
  Linear/Embedding, mel frontends, FSQ bounds, CFM loop, Q8 round-trip,
  config defaults)
- wav_header: 2 passed (RIFF header bytes, hound round-trip)
- cli_help: 5 passed, **1 ignored** (`synthesize_real_weights` — needs the
  ~3.19 GB download; run `cargo test -- --ignored` with
  `CHATTERBOX_WEIGHTS` / `CHATTERBOX_REF_WAV` set)
- chatterbox-cli / chatterbox-wasm lib: 0 tests each

**Total: 68 passed, 0 failed, 1 ignored.**

## Lint — PASS

```
cargo fmt --all            # clean (no diff)
cargo clippy --workspace --all-targets   # 0 warnings
```

## CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

- `nvidia-smi` is **not present** on this VM; there is **no GPU and no
  CUDA runtime** here. The check is compile-only. Runtime (cuBLAS SGEMM,
  upload/download) is unverified — needs a CUDA machine.
- Two cudarc 0.17.8 API facts found by compiling (not guessing):
  `CudaDevice` is `CudaContext` in 0.17, and `DriverError`/`CublasError`
  are Debug-only (use `{:?}`). The crate also needs the
  `dynamic-loading` + a CUDA-version feature (`cuda-12080`) — see
  `crates/chatterbox-core/Cargo.toml`.

## wasm32 — BUILDS, size measured

```
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 551,571 | 130,032 |
| `web/pkg/chatterbox_wasm_bg.wasm` (wasm-bindgen output) | 107,638 | 46,871 |
| `web/pkg/chatterbox_wasm.js` (glue) | 18,411 | — |

Budget: **< 3 MB gzipped — met** (46,871 gzipped for the deployable
`_bg.wasm`). `wasm-opt` and `wasm-strip` are **not installed** on this VM,
so no `-Oz` measurement yet — CI installs them and reports the optimized
size; the CI budget check gates on the gzipped `_bg.wasm`.
Note: `strip = true` in the release profile makes wasm-bindgen warn that
the `target_features` custom section is missing; benign for v0.1.

## CLI smoke — PASS

```
cargo run -q -p chatterbox-cli -- --help        # exit 0, lists 3 subcommands
cargo run -q -p chatterbox-cli -- info          # prints pipeline + backends
cargo run -q -p chatterbox-cli -- download --dry-run   # lists 5 files + sizes + URLs
cargo run -q -p chatterbox-cli -- synthesize --text hello --voice no.wav \
    --out /tmp/o.wav --weights /tmp/no-weights
# -> Error: weights not found: missing 4 in /tmp/no-weights: ... Run `chatterbox-rs download` first.
#    (conds.pt is downloaded but not required — see weights.rs)
cargo run -q -p chatterbox-core --example config_print   # prints default config JSON
```

## Tokenizer findings (verified by test, not assumed)

- `tokenizers` 1.0.0-rc.5 is a rewrite: `Tokenizer::from_file` /
  `get_ids` do not exist; the API is `canonicalize_file` + `from_json`
  + `pipeline::Tokenizer::encode` with `EncodeOptions::default()`.
- Upstream ships a **v1.0** `tokenizer.json`; 1.0 only reads v2.0, so the
  loader canonicalizes 1.0 → 2.0 first.
- The 1.0 slim JSON reader **does not support the `WordLevel` decoder**
  (no `config` feature exists on the facade to enable a full reader), so
  the loader strips the `decoder` key before parsing — encode never uses
  it, and `decode()` joins token strings itself.
- `[SPACE]` is a special token: `decode_tokens(..., skip_special_tokens:
  true)` drops it, so decode uses `false`.

## Not verified (needs other machines / v0.2)

- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (the `web/` page loads, but no live
  browser check was run from this subagent).
- Real-audio synthesis (needs weights + the v0.2 Conformer/U-Net/HiFT
  stack; the `#[ignore]`d e2e test is the hook for it).
- `wasm-opt -Oz` size (tool not installed on this VM).

## Coordinator re-verification (Dec 2, 2026, cargo/rustc 1.99.1, independent re-run)
- `cargo test --workspace`: 68 passed, 0 failed, 1 ignored (real-weights e2e) — matches implementer's report.
- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets`: 0 warnings.
- `cargo check -p chatterbox-core --features cuda`: compiles. CUDA runtime NOT verified — no `nvidia-smi`, no GPU on this VM (compile-only).
- `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm size re-measured: `web/pkg/chatterbox_wasm_bg.wasm` 107,638 B raw, 46,948 B gzipped — under the <3 MB budget. `wasm-opt`/`wasm-strip` not installed on this VM, so no `-Oz` number yet (CI gates on gzipped size).
- CLI smoke: `--help`, `info` pass; `synthesize` without `--voice` correctly errors on missing args (no fake audio path).
