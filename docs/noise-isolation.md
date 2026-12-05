# Noise isolation — Turbo/Nano generated audio (Dec 5, 2026)

**Symptom (user report, Dec 5):** significant noise in generated audio.
Turbo `synth_real.wav`: 3.22 s, RMS 0.4135, peak clamped 0.99, only ~19–27%
quiet frames. Nano shows the same pattern. A 440 Hz sine-tone probe is much
quieter (RMS 0.0795).

**Verdict in one line:** the noise is a **mel-scale error, not a vocoder
bug**. Rust's mel filterbank omits librosa's Slaney area normalization, so
every mel the pipeline computes is **+3.1…+5.6 log units too high**
(mean +4.34 measured on the real reference). That corrupts the S3Gen prompt
conditioning, the generated mel comes out ~+2.7 too high with a flattened
high-frequency roll-off, and HiFT's `exp()` magnitude then overdrives into
the ±0.99 clamp (8.4% of samples clipped on the S3Gen mel; 41% when vocoding
Rust-scale prompt mel directly). The vocoder itself is **clean**: fed
correctly-scaled (Slaney) mel of the same voice it outputs RMS 0.0415 with
0.0000 clipped fraction.

A second, independent dead path was found in the F0 predictor (outputs ~0 Hz
on any mel scale), but it is **audibly inert**: the checkpoint's
`m_source.l_linear` weights are ~0.001, so the noise-only NSF excitation is
attenuated ~1000× before it reaches anything. It is a real defect to record,
not the cause of this noise.

## How this was established

Torch is **not installed** on this VM (`python3 -c "import torch"` →
`ModuleNotFoundError`), and per the task budget no install was attempted.
Upstream Python was therefore not run. Isolation was done by:

1. Code comparison of every stage against
   `upstream-research/chatterbox/src/chatterbox/` (cited per stage below).
2. A temporary diagnostic probe (`crates/chatterbox-cli/examples/mel_probe.rs`,
   **deleted after the run — no source was modified**) that, with real
   weights and the known 78 probe tokens, dumped per-stage stats:
   Rust prompt mel vs an upstream-faithful Slaney mel recomputed in the
   probe, S3Gen mel stats, F0 stats, and vocoder output on ground-truth mel
   vs Rust mel vs S3Gen mel. Full log: `/tmp/melprobe.log`;
   outputs: `/tmp/melprobe_slaney.wav`, `/tmp/melprobe_rustmel.wav`,
   `/tmp/melprobe_s3gen.wav`.
3. Independent numpy cross-checks (no torch): a librosa-formula Slaney mel
   replica (reproduces the probe's Slaney mel exactly: mean −4.944, 500
   frames) and a torch-faithful numpy simulation of the F0 predictor using
   the checkpoint weights.
4. Direct inspection of the `s3gen.safetensors` header/weights
   (`tokenizer._mel_filters`, F0-predictor and `m_source` weights).

Prior work reused: `weights-turbo/probe_real.log`, `weights-turbo/synth_real.wav`,
`weights-nano/probe_nano.log`, `docs/noise-spectrograms/metrics*.json`
(gap/speech analysis — see §6).

## 1. The smoking gun: mel filterbank has no Slaney normalization

`crates/chatterbox-core/src/audio.rs:131-160` (`mel_filterbank`) builds
plain triangular filters with peak 1.0. Upstream builds every mel filterbank
with librosa, whose default is `norm="slaney"`: each row is multiplied by
`enorm = 2 / (f_hi − f_lo)` (mel points `f_lo…f_hi` in Hz). Three independent
upstream call sites confirm the convention:

- S3Gen 80-bin mel: `models/s3gen/utils/mel.py` —
  `librosa.filters.mel(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=8000)`
  (defaults: `norm="slaney"`).
- S3 tokenizer 128-bin mel: `models/s3tokenizer/s3tokenizer.py:39` —
  `librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)`, and the result is
  stored in the checkpoint as `tokenizer._mel_filters [128, 201]`.
- Voice-encoder 40-bin mel: `models/voice_encoder/melspec.py:11` —
  `librosa.filters.mel(...)` (defaults).

All three Rust frontends share the one unnormalized `mel_filterbank`
(`power_mel_40` audio.rs:177, `log_mel_128` audio.rs:190,
`log_mel_80_s3gen` audio.rs:210), so **one missing normalization corrupts
all three**.

Measured on the real reference (`ref_real.wav`, 10 s @ 24 kHz, −27 LUFS):

| mel | mean | median | range | b0 | b79 |
|---|---|---|---|---|---|
| Rust `log_mel_80_s3gen` | −0.60 | −0.63 | [−6.69, +4.84] | −2.43 | −2.76 |
| Slaney (upstream-faithful) | −4.94 | −4.91 | [−11.45, +1.34] | −5.55 | −8.33 |
| **Rust − upstream** | **+4.34** | **+4.28** | — | **+3.12** | **+5.57** |

The per-band offsets match the analytic prediction from the filterbank
geometry exactly: `ln(1/enorm)` ranges +3.11 (lowest band, bw ≈ 45 Hz) to
+5.57 (highest band, bw ≈ 524 Hz). The stored `tokenizer._mel_filters`
confirms the scale independently: its row peaks are 0.005–0.037
(Slaney-scale, ≪ 1), while Rust's triangles peak at 1.0 — a 27–200×
magnitude error on the 128-bin bank (22–262× on the 80-bin bank).

Two further mel deviations in the same function (minor, same fix site):

- `log_mel_80_s3gen` omits upstream's `(720, 720)` reflect pad before the
  STFT (`mel.py`: `F.pad(y, (720, 720), mode="reflect")`, then
  `center=False`). Rust produces **497 frames for 10 s vs 500 upstream**,
  with frames misaligned by 15 ms; this also truncates prompt tokens
  250 → 248 (`s3gen.rs:1974-1977`, `t_mel // 2`).
- `stft_mag` (`fft.rs:130`) returns `|X|` with no `+1e-9` inside the
  magnitude (upstream: `sqrt(re²+im²+1e-9)`). Negligible — the `1e-5`
  log floor dominates — noted only for completeness.

## 2. Stage verdicts

### (a) T3 tokens — CLEAN

78 tokens + EOS for "Hello world, this is a test of the Turbo voice."
(`weights-turbo/probe_real.log`):

```
[839, 1325, 2065, 4299, 4299, 6486, 6405, 4218, 3894, 5832, 3654, 5600,
 4880, 4744, 4851, 5830, 2157, 3641, 1190, 1649, 3836, 1163, 572, 2717,
 4973, 5014, 2058, 1974, 2031, 2040, 2049, 2175, 63, 2246, 4504, 4753,
 4428, 5905, 5652, 3231, 65, 1923, 303, 2202, 5848, 5918, 2227, 4590,
 4920, 2260, 64, 2001, 74, 957, 2328, 3081, 3827, 3863, 6050, 2160, 1442,
 704, 632, 1370, 6438, 1427, 719, 2822, 2384, 2798, 1016, 4752, 4671,
 5400, 5644, 5646, 3216, 1866]
```

All 78 in range (< 6561), no stuck repetition (the one `4299, 4299` pair is
a legitimate mid-phrase silence token — `S3GEN_SIL = 4299`,
`config.rs:26`), EOS reached under the 120 cap. The earlier Whisper
transcript of the same output was intelligible, which corroborates sane
tokens. Sampling order in `sampling.rs:167-199` (`sample_token_turbo`:
temperature → top-k → top-p → repetition penalty) matches upstream
`t3.py:393-404` (`inference_turbo` LogitsProcessorList order) and the
Turbo defaults match (`config.rs:398-407`: temp 0.8, top-p 0.95, top-k 1000,
rep-penalty 1.2, max 1000). The log line `turbo t3: generated 0 tokens`
is the step-0 progress print (`t3_gpt2.rs:532`), not a failure.

Caveat: the tokens were generated from prompt embeddings computed with the
wrong-scale 128-bin mel (§1), so token *quality* is degraded even though
the sequence is structurally sane — the tokens are a downstream victim of
the mel bug, not an independent cause.

### (b) Mel (S3Gen meanflow output) — GUILTY (as victim of §1)

The meanflow machinery itself is **faithful** to upstream:

- `basic_euler` (`s3gen.rs:2041-2064`): `z ~ N(0,1)`, `t_span =
  linspace(0,1,3)`, 2 steps, `x += (r−t)·dxdt`, no cosine remap, no CFG —
  matches `flow_matching.py:189-260` (`CausalConditionalCFM.forward` with
  `meanflow=True` → `basic_euler`; cosine only in the non-meanflow branch)
  and `s3gen.py:313-322` (`n_cfm_timesteps = 2 if meanflow`).
- `time_embed_mixer` (`s3gen.rs:1550-1556, 1722-1724, 1763-1781`):
  `Linear(2048→1024, bias=False)`, `mixer(cat([t_emb, r_emb]))`, weight
  loaded from the checkpoint — correct. The `[I|0]` init in
  `utils/intmeanflow.py:get_intmeanflow_time_mixer` is only the *initial*
  value; the trained checkpoint weight is what must be used, and it is.
- `sinusoidal_pos_emb` (`s3gen.rs:432-455`): `scale=1000`,
  `log(10000)/(half−1)`, `cat(sin, cos)` — matches
  `matcha/decoder.py:14-29` exactly.
- `TimestepEmbedding` Linear(320→1024) → SiLU → Linear(1024→1024)
  (`s3gen.rs:1749-1758`) matches `matcha/decoder.py:73-98`.
- `CausalResnetBlock1D` / `CausalBlock1D` (`s3gen.rs:1140-1273`): causal
  k3 conv (left-pad k−1) → LayerNorm (eps 1e-5) → Mish, `+ mlp(t_emb)`,
  `+ res_conv(x)` — matches `decoder.py:49-70` +
  `matcha/decoder.py:46-61`.
- Attention is full-context, no mask: upstream has
  `static_chunk_size = 0` (`decoder.py:137`) so `add_optional_chunk_mask`
  returns the plain all-ones mask (`utils/mask.py:148-150`) — Rust's
  mask-less transformer blocks (`s3gen.rs:1873-1919`) match. Masks are
  all-ones no-ops at B=1 exact length throughout.
- `tokens_to_mel` (`s3gen.rs:2198-2286`): x-vector L2-normalize →
  `Linear(192→80)` (`flow.py:151-155`), prompt+generated tokens → encoder
  → `encoder_proj`, `conds` = prompt mel in the first `mel_len1` frames,
  prompt region stripped afterwards (`flow.py:193-194`:
  `feat[:, :, mel_len1:]`) — all match. `z` drawn over the full length
  matches upstream (`flow_matching.py:216-220`: full-length `randn_like`,
  generated part replaced by the pre-drawn `noised_mels` — same
  distribution).
- Wall-clock seeding (`s3gen.rs:2178-2184`, `SystemTime::now()`) matches
  upstream's fresh-`randn`-per-call behaviour (`flow_matching.py:216`,
  `s3gen.py:315-318`). It explains run-to-run non-reproducibility
  (VERIFICATION.md) but injects unit-variance noise, exactly as upstream —
  **not** a noise cause. A too-large noise injection was the hypothesis to
  check; the scale is right (`Rng::next_normal`, Box–Muller,
  `sampling.rs:40-46`).

**But the output mel is wrong**, because its conditioning is wrong:

| mel | mean | median | b0 | b79 | tail (SIL) frame mean |
|---|---|---|---|---|---|
| S3Gen output (78 tok + 3×SIL) | −2.27 | −2.44 | −3.81 | −3.97 | −4.4 |
| Real speech, Slaney scale | −4.94 | −4.91 | −5.55 | −8.33 | ≈ −9…−11.5 (floor) |

The generated mel is ~**+2.7 too high on average**, **+4.4 too high at the
top band** (flattened HF roll-off — this is the 4–8 kHz excess in the
output spectrum: 10.7% of energy vs 0.7% in the reference), and the
3 appended silence frames sit at frame-mean −4.4 instead of the
`ln(1e-5) = −11.5` floor — the model never produces real silence, because
its prompt conditioning never showed it real-scale mel. First generated
frame is hottest (frame mean −1.44, decaying to ≈ −4.5), consistent with
leakage from the over-loud prompt region through the U-Net receptive field.

No mel floor is applied anywhere before the vocoder, and none is needed
upstream — the flow model is supposed to output floor-level mel for
silence by itself. It cannot do so while conditioned on +4.3-shifted mel.

### (c) HiFT vocoder — CLEAN (exonerated by direct test)

Line-by-line audit vs `models/s3gen/hifigan.py` and `f0_predictor.py`
found the implementation faithful; the decisive experiment confirms it:

| vocoder input (same voice, 120 mel frames, fixed seed) | peak | RMS | clipped (≥0.989) |
|---|---|---|---|
| Slaney prompt mel (ground-truth scale) | 0.9900 | **0.0415** | **0.0000** (2/57,616) |
| Rust prompt mel (wrong scale) | 0.9900 | 0.7084 | **0.4137** (23,838/57,616) |
| S3Gen mel, full 161 frames | 0.9900 | 0.3894 | 0.0837 (6,472/77,296) |

Vocoding ground-truth-scale mel gives RMS 0.0415 — essentially the
reference voice's own level (ref RMS 0.0467) with no clipping. Vocoding
Rust-scale mel of the *same audio* gives RMS 0.71 with 41% of samples
slammed at the clamp. The vocoder is a faithful amplifier of whatever mel
it is given; the mel is what's wrong. The S3Gen-mel row reproduces the
reported symptom almost exactly (synth_real RMS 0.4135).

Verified faithful in `vocoder.rs`:

- Weight-norm fusion (`fuse_weight_norm`, `vocoder.rs:430-469`): per
  dim-0 slice `w = g·v/‖v‖`. Correct for Conv1d (norm dim 0 =
  out-channels) **and** ConvTranspose1d (norm dim 0 = in-channels;
  checkpoint `ups.*.original0` is `[512|256|128, 1, 1]` = in-channels).
- `ConvTranspose1d::forward` (`vocoder.rs:360-400`): output length
  `(T−1)·s − 2p + k`, index `li = ti·s + k − p` — matches PyTorch.
  `Conv1d::forward` (`vocoder.rs:230-272`): dilated/padded indexing correct.
- ResBlock padding `(k·d − d)/2` (`vocoder.rs:537`) = upstream
  `d·(k−1)/2`; Snake, dilations [1,3,5], kernels [3,7,11], mean over
  3 kernels (`vocoder.rs:1290-1302`) — all match `hifigan.py:418-436`.
- Source downsample rates [15,3,1] (`vocoder.rs:947-963`) match
  `downsample_cum_rates[::-1]`; source_downs kernels/strides/pads
  (30/15/7, 6/3/1, 1/1/0) match `hifigan.py:351-361`.
- `sine_harmonics` (`vocoder.rs:665-708`): `θ = 2π·(cumsum(f0·(h+1)/sr)
  mod 1)`, per-harmonic uniform phase in (−π, π), fundamental phase 0,
  `sine = 0.1·sin(θ+φ)·uv + noise`, `noise_amp = uv·0.003 +
  (1−uv)·0.1/3`, `uv = f0 > 10` — matches `SineGen.forward`
  (`hifigan.py:201-233`) exactly, including noise-only unvoiced frames.
  The parallel `randn·0.1/3` noise branch and `uv` returned by upstream
  `SourceModuleHnNSF` are never consumed by `decode` — correctly omitted.
- F0 upsample ×480 nearest (`vocoder.rs:1243-1250`) matches
  `torch.nn.Upsample(scale_factor=480)` (`hifigan.py:329`); the
  reflection pad is applied only after the last upsample
  (`vocoder.rs:1281-1285`, `ReflectionPad1d((1,0))`).
- `stft_complex` center=True reflect STFT of the source and the 18-channel
  real/imag packing (`vocoder.rs:833-930`, `decode` at 1263-1309) match
  `hifigan.py:397-404, 421-429`.
- `istft_from_post` (`vocoder.rs:1312-1333`): magnitude `exp(x[:, :9])`,
  phase `sin(x[:, 9:])`. The `cos = sqrt(1 − sin²)` reconstruction is
  **correct**, not a bug: the phase argument is already `sin(·) ∈ [−1, 1]`,
  so `cos(phase) ≥ cos(1) > 0` and `|cos| = cos`. The `istft` itself
  (`fft.rs:180-214`) applies the window once and divides by the
  Σwindow² envelope — matching `torch.istft` scaling (the
  `fft_roundtrip_via_istft` test corroborates).
- Leaky-ReLU slopes 0.1 in the upsample loop / 0.01 final
  (`vocoder.rs:1279, 1304`) match `lrelu_slope=0.1` and the default
  `F.leaky_relu(x)` (`hifigan.py:318, 418, 439`).
- `trim_fade` (`vocoder.rs:1335+`) matches upstream (first 20 ms zeroed,
  next 20 ms cosine ramp).

**One real vocoder deviation (secondary):** upstream `_istft`
(`hifigan.py:411-413`) clips magnitude at `1e2` *before* the iSTFT:
`magnitude = torch.clip(magnitude, max=1e2)`. Rust's `istft_from_post`
(`vocoder.rs:1316`) does `mag = post.data[…].exp()` with **no clip**, so
an overdriven `conv_post` output is amplified without bound instead of
being capped at `ln(100) ≈ 4.6`. With correct mel this rarely matters;
with the current +2.7-shifted mel it amplifies the overdrive. Fix
alongside the mel scale (see §7).

**Pre-clamp gain:** there is no explicit gain stage anywhere in the
vocoder — the "gain explosion" is entirely `exp()` of an over-high mel
through `conv_pre` → upsample stack → `conv_post`. The ±0.99 clamp in
`istft_from_post` (`vocoder.rs:1327`) is upstream's `audio_limit = 0.99`
(`hifigan.py:443`), and it *is* hiding the explosion: 8.4% of the S3Gen
output samples sit at the clamp. The clamp is faithful; the mel feeding
it is not.

**F0 predictor — dead path, audibly inert (see §3).**

### (d) Conditioning — CLEAN (matches upstream; no noise injection)

`turbo.rs:prepare_conditionals_from_samples` matches
`tts_turbo.py:241-270`: ref must be > 5 s; loudness-normalize to −27 LUFS
(Rust approximates BS.1770 with `20·log10(RMS) − 0.691` — for this ref the
gain is ≈ +0.25 dB either way, immaterial); 24 kHz ref truncated to 10 s
for S3Gen (`TURBO_DEC_COND_LEN`), 16 kHz ref truncated to 15 s / ≤375
tokens for T3 (`TURBO_ENC_COND_LEN`, `speech_cond_prompt_len = 375`,
`config.rs:29-36, 221`); voice-encoder embedding over the full clip;
`emotion_adv = 0.0` (ignored, as upstream ignores it for Turbo).
The T3 cond prefix is 1 speaker + ≤375 prompt = up to 376 rows
(`t3_gpt2.rs:253-265`); the probe's `prompt emb [1, 301, 1024]` is the
301-row prompt embedding for the 12 s ref (300 tokens at 25 tok/s + 1 —
unexplained ±1, not a noise cause). No evidence of noisy embeddings:
nothing in the conditioning path can inject broadband noise; its only
defects are the shared mel-scale error (§1) and the linear (vs soxr)
resampler, which affects fidelity, not noise.

### (e) Upstream Python comparison — not runnable here

`python3 -c "import torch"` → `ModuleNotFoundError: No module named
'torch'`. No install was attempted (task budget). Substituted with:
numpy replicas of the upstream mel + F0 predictor (both validated against
the probe's own outputs), direct safetensors weight inspection, and the
line-by-line code comparison above. The strongest evidence does not need
torch: vocoding the *same* reference mel at upstream scale is clean
(RMS 0.0415, 0 clipped) while at Rust scale it clips 41%.

### KV-cache transpose fix (v0.3) — VERIFIED CORRECT in both paths

`nn.rs:268-338`: appends store `[seq, batch, heads, head_dim]` (one
`[batch, heads, head_dim]` block per step); `k_tensor()`/`v_tensor()`
transpose time↔head into `[batch, heads, seq, head_dim]` via
`transpose_time_head`. The index math was checked by hand:
stored `[((ti·b + bi)·h + hi)·d + di]` → `[((bi·h + hi)·t + ti)·d + di]`.
Both callers append in the required order:

- GPT-2 (`t3_gpt2.rs:375-389`): per-step `kf`/`vf` built head-major
  `[heads, head_dim]`; prefill appends all positions, steps append one.
  The prefill/step agreement tests pass exactly.
- Llama (`t3.rs:275-289`): identical append convention, same accessors,
  RoPE applied before append.

A residual transpose bug is **ruled out** as a noise cause. Minor notes:
`Tensor::gelu` (`tensor.rs:279-282`) is the tanh approximation while HF
GPT-2 uses exact-erf GELU — a small numerical deviation, not noise.
No prefill/step agreement test exists for the Llama path (only GPT-2);
worth adding, but it is not implicated here (Turbo/Nano both use GPT-2).

## 3. The F0 predictor is dead — in the checkpoint, not (only) in Rust

F0 on the S3Gen mel (`mel_probe`): min 0.0, median 0.1, mean 0.2,
**max 0.9 Hz, 0.00% voiced**. The follow-up run showed the same on
correct-scale mel:

| F0 input | median | max | voiced (>10 Hz) |
|---|---|---|---|
| Slaney prompt mel (ground truth) | 0.2 Hz | 1.0 Hz | 0.00% |
| Rust prompt mel | 0.5 Hz | 0.9 Hz | 0.00% |
| S3Gen mel | 0.1 Hz | 0.9 Hz | 0.00% |

A torch-faithful **numpy** simulation of the predictor (5× WN-Conv1d k3
+ ELU → Linear(512→1) → abs, weights read from `s3gen.safetensors`)
on the Slaney mel gives **median 0.15 Hz, max 0.95 Hz** — identical to
Rust. So the Rust forward is faithful; the shipped checkpoint's F0
predictor is effectively dead upstream too: its classifier weights have
std 0.006 while the final features have std ≈ 0.39, so its output can
only reach ~1 Hz (it would need features ~1000× larger to emit 100–300 Hz).
The architecture matches upstream (`f0_predictor.py`: 5×
`weight_norm(Conv1d)` + ELU → `Linear` → `abs`), and the loaded weights
are healthy-looking (condnet `g` ≈ 0.5–4.0, `v`-norms ≈ 0.6–3.0) — the
atrophy is in the trained values themselves (notably the last condnet
layer's `g` mean 0.109 vs ≈1.1 for earlier layers, and the tiny
classifier).

**Why it doesn't matter audibly:** with F0 ≈ 0 everywhere, every frame is
unvoiced, so `sine_harmonics` emits pure Gaussian noise (std 0.033) on all
9 harmonic rows. But the checkpoint's `m_source.l_linear` weights are
≈ ±0.001–0.002 with bias 0.0059, so the merged excitation is
`tanh(≈0.006) ≈ 0.006` — the noise is attenuated ~1000× before the source
STFT. The NSF source path is therefore inert in this checkpoint, upstream
as well as here. Do **not** "fix" F0 in isolation expecting audible change:
with `l_linear ≈ 0` nothing downstream can hear it. The F0/l_linear
atrophy is a checkpoint property to record, not the noise cause. (If a
future checkpoint revives these weights, the F0 path should be re-tested;
until then it is out of scope.)

## 4. Why the sine-tone probe is quiet

The sine probe (9 tokens, 0.46 s, RMS 0.0795, peak 0.26) never drives the
mel high enough to clip: a pure tone's mel is concentrated in one band,
its T3 output is 9 tokens, and the resulting mel stays in a range the
vocoder renders without overdrive. The noise scales with mel overdrive,
which is content-dependent — exactly what the mel-scale mechanism predicts.
(The sine probe's mel was not dumped; this is the consistent explanation,
not a separately measured fact.)

## 5. Why Nano shows the same pattern

Nano shares the entire S3Gen + vocoder path with Turbo (same
`s3gen.safetensors`, same `s3gen_meanflow.safetensors`, same mel
frontends); only the T3 checkpoint differs. The mel-scale error sits
below the T3 split, so both variants clip the same way (Nano probe:
RMS 0.4428, peak 0.9900).

## 6. What the output actually sounds like, quantitatively

From `docs/noise-spectrograms/metrics*.json` (prior measurement, reused):

- Speech frames are ~9× too loud: speech RMS 0.73–0.76 vs reference
  0.082; 10 ms frame RMS p90 ≈ 0.79, p99 ≈ 0.86 — near-clipping throughout.
- Crest factor 2.3 vs 9.7 for the reference (clamping).
- Gap (quiet-frame) RMS 0.0030 vs the reference's own gaps 0.0003 — the
  noise floor is **10× the reference's**, broadband (gap-band energy spread
  roughly flat across 300 Hz–8 kHz), 47.7 dB below speech (so gaps *are*
  relatively quiet — the dominant perceived noise is the loud, clipped,
  noise-excited speech itself, not a constant hiss).
- Mid-utterance spectrum: 4–8 kHz holds 10.7% of energy vs 0.7% in the
  reference — the flattened HF roll-off of the generated mel (§2b).

## 7. Ranked root-cause hypotheses

1. **Missing Slaney area normalization in `mel_filterbank` — GUILTY.**
   `audio.rs:131-160`. All three frontends (80-bin S3Gen, 128-bin
   tokenizer, 40-bin voice encoder) compute mel 22–262× too large
   (+3.1…+5.6 log units, mean +4.34 measured). Corrupts S3Gen conds →
   generated mel +2.7 too high with flattened HF → HiFT `exp()` overdrive
   → ±0.99 clipping. Fix: multiply each filterbank row by
   `enorm = 2 / (points[m+2] − points[m])` (librosa Slaney), using the
   same mel points already computed in the function. For the 128-bin
   tokenizer path, the most faithful fix is to load the checkpoint's
   stored `tokenizer._mel_filters [128, 201]` instead of recomputing
   (note `s3tokenizer.rs:384` currently declines to use it — and the
   stored bank's exact provenance could not be reproduced from the
   librosa formula alone, so prefer the stored buffer over a recomputed
   one for that path).
2. **Missing reflect pad in `log_mel_80_s3gen` — CONTRIBUTING (same site).**
   `audio.rs:210-227`. Upstream pads (720, 720) reflect before a
   `center=False` STFT; Rust pads nothing (497 vs 500 frames, 15 ms
   misalignment, prompt tokens 248 vs 250). Small on its own, but it
   shifts every cond frame and costs 2 prompt tokens. Fix in the same
   edit as (1).
3. **Missing magnitude clip in `istft_from_post` — AMPLIFIER, not cause.**
   `vocoder.rs:1316`. Add `mag = mag.clamp(0.0, 100.0)` (upstream
   `hifigan.py:412`: `torch.clip(magnitude, max=1e2)`). Bounds the damage
   from any future mel overdrive; does not fix the mel.
4. **F0 predictor + `m_source.l_linear` atrophied in the checkpoint —
   REAL, AUDIBLY INERT.** `vocoder.rs:833-930` (F0 predictor) is faithful;
   numpy simulation proves upstream would output the same ~0 Hz. No Rust
   fix exists for this; do not chase it as the noise cause. Re-test only
   if a new checkpoint ships with revived weights.
5. **KV-cache residual transpose — RULED OUT.** Verified correct in both
   Llama and GPT-2 paths (§2, end).
6. **Meanflow / time-mixer / wall-clock noise — RULED OUT.** All verified
   against `flow_matching.py` / `decoder.py` / `intmeanflow.py` (§2b).
   The wall-clock seed is upstream-parity behaviour, not excess noise.

## 8. Exact fix locations

| # | File:line | Change |
|---|---|---|
| 1 | `crates/chatterbox-core/src/audio.rs:131-160` | `mel_filterbank`: apply Slaney `enorm = 2/(points[m+2]-points[m])` per row. Covers `power_mel_40` (:177), `log_mel_128` (:190), `log_mel_80_s3gen` (:210). |
| 2 | `crates/chatterbox-core/src/audio.rs:210-227` | `log_mel_80_s3gen`: reflect-pad (720, 720) before `stft_mag(..., center=false)` (upstream `mel.py`). Expect 500 frames / 10 s and 250 prompt tokens. |
| 3 | `crates/chatterbox-core/src/s3tokenizer.rs:384` (+ loader) | Prefer the checkpoint's stored `tokenizer._mel_filters` for the 128-bin frontend instead of recomputing (exact upstream bank). |
| 4 | `crates/chatterbox-core/src/vocoder.rs:1316` | `istft_from_post`: clip magnitude to max 100 before iSTFT (upstream `hifigan.py:412`). |
| — | `crates/chatterbox-core/src/tensor.rs:279-282` | Optional: exact-erf GELU for the GPT-2 path (currently tanh approx). Small numerical deviation; not a noise cause. |
| — | `crates/chatterbox-core/src/t3.rs` | Optional: add a Llama prefill/step agreement test (GPT-2 has one; Llama does not). Not implicated. |

**Verification after the fix (recommended):** re-run the temporary probe
pattern — prompt-mel mean should be ≈ −4.9 (not −0.6); S3Gen mel mean
≈ −5 with SIL-tail frames near −11; vocoded S3Gen mel should show
clipped fraction ≈ 0.000 and RMS ≈ 0.04–0.08; F0 will *still* read ~0 Hz
(expected — checkpoint property, §3) and the output should be judged by
listening, since Whisper intelligibility alone did not catch this bug.

## Appendix: evidence files

- Probe log: `/tmp/melprobe.log` (temporary; also quoted in §2)
- Probe outputs: `/tmp/melprobe_slaney.wav` (clean, RMS 0.0415),
  `/tmp/melprobe_rustmel.wav` (clipped 41%), `/tmp/melprobe_s3gen.wav`
  (reproduces symptom, RMS 0.3894)
- Probe source: temporary `mel_probe.rs`, deleted after the run; no
  repository source was modified by this audit
- Prior measurements: `weights-turbo/probe_real.log`,
  `weights-turbo/synth_real.wav`, `weights-nano/probe_nano.log`,
  `docs/noise-spectrograms/metrics.json`,
  `docs/noise-spectrograms/metrics_followup.json`
