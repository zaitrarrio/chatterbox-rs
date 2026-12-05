# Noise measurement — chatterbox-rs Turbo output (`synth_real.wav`)

Date: 2026-12-05. Question: the user reports significant noise in the Turbo
generated audio `weights-turbo/synth_real.wav`
("Hello world, this is a test of the Turbo voice.", real voice reference).
This doc quantifies the noise; it does not re-transcribe (transcription
passing does not clear a noise bug).

Method: python3 + numpy 1.26.4 + matplotlib, no new deps.
Scripts: `docs/measure_noise.py`, `docs/measure_noise2.py`,
`docs/measure_noise3.py` (kept alongside this doc).
Frame RMS: 10 ms and 50 ms non-overlapping frames.
Spectra: 50 ms Hann frames, 25 ms hop, FFT power.
"Gap" frames: two definitions are used and both are reported —
(a) absolute RMS < 0.02, and (b) level-normalized bottom decile of each
file's own 10 ms frame-RMS distribution (speech = top quartile).
Definition (b) is the fair cross-file comparison, because the files differ
by ~19 dB in overall level (see §4).
Raw numbers: `docs/noise-spectrograms/metrics.json`,
`docs/noise-spectrograms/metrics_followup.json`;
per-frame series: `docs/noise-spectrograms/<file>_frames.npz`.

## 1. Headline conclusion

**The noise is a constant, broadband, HF-weighted hiss floor at about
−50 dBFS, present in every inter-word gap from ~20 ms into the file to the
last sample. It is not hum, not clipping, not gain explosion, and not
inherited from the reference recording. During speech it is masked; in gaps
it is fully exposed.**

> **Update, Dec 5, 2026 — FIXED, see §11.** The cause was the missing
> librosa Slaney normalization in the mel filterbank (plus a missing
> reflect pad and magnitude clip); `docs/noise-isolation.md` is the
> isolation record. After the fix the floor is −76.5 dBFS (Turbo) /
> −77.5 dBFS (Nano) — at or below the reference's own −70.4 dBFS floor.
> §§1–10 below are the pre-fix measurement, kept as the before record.

Supporting numbers:

- Quietest-decile (10 ms) frame RMS: **synth 0.00296 (−50.6 dBFS)** vs
  reference 0.00030 (−70.4 dBFS) — the synth's floor is **~20 dB higher in
  absolute terms**.
- Gap spectrum is near-white: spectral flatness in gaps **0.388** (synth)
  vs **0.068** (reference); spectral slope 1–8 kHz **−3.1 dB/decade** vs
  **−33.1 dB/decade**; gap spectral centroid **4028 Hz** vs **1672 Hz**.
- **50.5% of the synth's gap energy sits above 4 kHz** (20.2% 4–6 kHz,
  17.2% 6–8 kHz, 8.3% 8–10 kHz, 4.8% 10–12 kHz); **13.1% is above 8 kHz**.
  The reference has 5.1% above 4 kHz and essentially nothing above 8 kHz.
- The floor is stationary: leading 200 ms RMS 0.0037, trailing 10×10 ms
  frames steady ~0.0040–0.0050, minimum 50 ms frame 0.00136. The first two
  10 ms frames are exactly 0.0000, then the floor switches on and never
  switches off — consistent with noise generated inside the model/vocoder,
  not added post-hoc (and not present in the conditioning reference, whose
  own gaps are −70 dBFS and low-frequency).
- No 50/60 Hz hum (60 Hz peak in gaps is *below* the median 100–300 Hz
  level, ratio 0.76; 45–65 Hz band is 0.36% of gap energy). No clipping
  (peak 0.9900, zero samples ≥ 0.999). DC offset −0.0045, negligible.

One nuance, stated plainly: **relative to each file's own speech level the
gap depth is almost the same** (gap ~47.7 dB below speech for synth vs
48.7 dB for the reference; level-normalized the reference's gap RMS scales
to 0.0027 vs synth's 0.0030). So the synth is not "noisier relative to its
speech" than a real recording. What makes it *sound* noisy is the
combination of (a) spectral character — broadband hiss peaking in the
2–5 kHz region where hearing is most sensitive, where the reference has
only low-frequency room tone — and (b) absolute level: the synth is
mastered ~19 dB hotter (overall RMS 0.4135 vs 0.0467), so its −50 dBFS
floor lands well above the audibility threshold at normal playback, while
the reference's −70 dBFS floor does not. Both facts matter; neither alone
explains the report.

## 2. Overall level table (all files, 24 kHz mono except ref 16 kHz)

| file | dur | RMS | peak | crest (peak/RMS) | DC offset | samples ≥0.999 |
|---|---|---|---|---|---|---|
| `weights-turbo/synth_real.wav` | 3.22 s | 0.4135 (−7.7 dBFS) | 0.9900 | 2.39 | −0.0045 | 0.0% |
| `weights-turbo/probe_real.wav` | 3.22 s | 0.4278 | 0.9900 | 2.31 | −0.0080 | 0.0% |
| `weights-nano/probe_nano.wav` | 3.06 s | 0.4427 | 0.9900 | 2.24 | −0.0096 | 0.0% |
| `weights-turbo/probe_out.wav` (sine probe) | 0.46 s | 0.0795 | 0.2608 | 3.28 | −0.0004 | 0.0% |
| `weights-turbo/ref_real.wav` (LibriVox ref) | 12.00 s | 0.0467 (−26.6 dBFS) | 0.4552 | 9.74 | −0.0001 | 0.0% |

The three TTS outputs are all extremely hot/compressed (crest ~2.3 vs 9.7
for the real recording) with peaks at 0.99 but no hard clipping. The sine
probe is clean (flatness 0.00006, centroid 583 Hz, 99.86% of energy in
300 Hz–4 kHz), so the WAV-writing path itself is not the noise source.

## 3. Frame-RMS distribution and quiet-frame fraction

10 ms frame-RMS percentiles:

| file | p1 | p5 | p10 | p25 | p50 | p90 | p99 |
|---|---|---|---|---|---|---|---|
| synth_real | 0.00125 | 0.00322 | 0.00414 | 0.0284 | 0.177 | 0.788 | 0.861 |
| probe_real | 0.00096 | 0.00162 | 0.00424 | 0.0310 | 0.174 | 0.795 | 0.857 |
| probe_nano | 0.00413 | 0.00495 | 0.00649 | 0.0676 | 0.237 | 0.805 | 0.899 |
| ref_real | 0.00022 | 0.00029 | 0.00041 | 0.00188 | 0.0227 | 0.0798 | 0.123 |

Quiet-frame fraction (10 ms frames below threshold):

| threshold | synth_real | probe_real | probe_nano | ref_real |
|---|---|---|---|---|
| < 0.005 | 12.4% | 13.7% | 5.6% | 31.0% |
| < 0.01 | 19.3% | 18.9% | 15.4% | 38.1% |
| < 0.02 | 22.7% | 23.6% | 18.0% | 47.6% |
| < 0.05 | 29.8% | 29.5% | 23.2% | 68.6% |
| < 0.10 | 37.0% | 38.2% | 30.7% | 96.9% |

(50 ms frames < 0.02: synth 18.8%, ref 39.6%.) The synth has far fewer
truly quiet frames than the reference at every threshold — its floor never
drops to the reference's level. Longest quiet stretch (< 0.02): synth
300 ms, ref 1200 ms.

## 4. The noise floor, quantified

| metric | synth_real | probe_real | probe_nano | ref_real |
|---|---|---|---|---|
| Quietest-decile 10 ms RMS | **0.00296** | 0.00235 | **0.00507** | **0.00030** |
| same, dBFS | −50.6 | −52.6 | −45.9 | −70.4 |
| Gap RMS, abs. def. (< 0.02) | 0.0075 | 0.0069 | 0.0077 | 0.0072 |
| Speech RMS, abs. def. (≥ 0.10) | 0.520 | 0.544 | 0.531 | 0.119 |
| Gap below speech, level-normalized (decile/quartile) | 47.7 dB | 49.9 dB | 43.5 dB | 48.7 dB |
| Leading 200 ms RMS | 0.0037 | 0.0040 | 0.7551* | 0.0662† |
| Trailing 200 ms RMS | 0.0167 | 0.0168 | 0.0166 | 0.0613† |
| Minimum 50 ms frame RMS | 0.00136 | 0.00102 | 0.00459 | 0.00022 |

\* probe_nano starts with loud speech (first 200 ms RMS 0.76, no leading
silence at all) — a separate oddity, not a floor measurement.
† ref_real starts/ends mid-speech, so its lead/trail values are speech,
not silence; its floor is measured from the quietest decile instead.

Notes:

- The absolute-definition gap RMS (~0.007 for all files) is misleading:
  it is dominated by frames just under the 0.02 threshold. The
  quietest-decile RMS is the honest floor metric, and there the synth is
  10× (20 dB) above the reference.
- Level-normalized, ref gap RMS scaled +19.0 dB to match synth speech
  level is 0.0027 vs synth's 0.0030 — i.e. the *relative* gap depth is
  essentially equal. The audible difference is character + absolute level
  (§1), not relative depth.
- **Nano is worse than Turbo**: quietest-decile floor 0.00507 vs 0.00296
  (+4.7 dB), gap 43.5 dB below speech vs 47.7 dB, minimum 50 ms frame
  0.00459 vs 0.00136.
- `probe_real` is near-identical to `synth_real` on every metric (same
  phrase/voice, stage-probe vs final output) — the noise is reproducible
  and present at the probe stage, not introduced by a final
  post-processing step.

## 5. Spectral character of the gaps

Mean power-spectrum band shares **in gap frames** (level-normalized
bottom-decile frames):

| band | synth_real | probe_real | probe_nano | ref_real |
|---|---|---|---|---|
| 0–100 Hz | 2.3% | 2.4% | 1.3% | 6.8% |
| 100–300 Hz | 2.0% | 1.6% | 2.5% | 15.3% |
| 300–1000 Hz | 14.2% | 9.3% | 18.3% | 40.1% |
| 1–2 kHz | 12.9% | 11.7% | 19.6% | 20.3% |
| 2–4 kHz | 18.1% | 19.6% | 18.4% | 12.3% |
| 4–6 kHz | 20.2% | 21.0% | 13.7% | 3.7% |
| 6–8 kHz | 17.2% | 20.3% | 12.9% | 1.4% |
| 8–10 kHz | 8.3% | 8.8% | 8.7% | 0.0% |
| 10–12 kHz | 4.8% | 5.3% | 4.6% | n/a (16 kHz file) |
| **> 4 kHz total** | **50.5%** | **55.4%** | **39.9%** | **5.1%** |
| **> 8 kHz total** | **13.1%** | **14.1%** | **13.3%** | **0.0%** |

| spectral metric (gaps) | synth_real | probe_real | probe_nano | ref_real |
|---|---|---|---|---|
| Spectral flatness | 0.388 | 0.363 | 0.384 | 0.068 |
| Spectral centroid | 4028 Hz | 4019 Hz | 3677 Hz | 1672 Hz |
| Slope 1–8 kHz | −3.1 dB/dec | −2.6 dB/dec | −7.2 dB/dec | −33.1 dB/dec |
| 45–65 Hz share of gap energy | 0.36% | 0.26% | 0.44% | 0.15% |
| 60 Hz peak / median 100–300 Hz (gaps) | 0.76 | 0.43 | 0.75 | 0.011 |

Interpretation: the synth's gap energy is spread almost evenly from
300 Hz to 12 kHz — near-white noise, slightly HF-weighted, peaking in the
4–6 kHz band. The reference's gap energy is low-frequency room tone /
breath that falls off steeply (−33 dB/decade) and is gone above 4 kHz.
Flatness 0.39 vs 0.07 confirms noise-like vs tonal. No mains hum in any
file (the 60 Hz "peak" sits below the surrounding band level).

For contrast, in **speech** frames the synth's flatness is 0.030 (vs
0.0002 for the reference's speech frames) and its 8–10 kHz / 10–12 kHz
absolute power is 395×/323× the gap level in those bands — i.e. during
speech the HF bands are dominated by real speech (fricatives), so the
floor is masked while speaking and only exposed between words. This is a
gap-noise problem, not a during-speech distortion problem.

## 6. Stationarity / time structure

- synth_real first 10×10 ms frames:
  `0.0000, 0.0000, 0.0038, 0.0083, 0.0082, 0.0063, 0.0045, 0.0042, 0.0028, 0.0022`
  — 20 ms of exact digital zero, then the floor is on.
- synth_real last 10×10 ms frames:
  `0.0040, 0.0038, 0.0036, 0.0044, 0.0040, 0.0043, 0.0044, 0.0046, 0.0050, 0.0040`
  — the file ends on a steady ~0.004 RMS hiss, not decaying to silence.
- Gap-frame total power by third of file: synth 1.41 / (no bottom-decile
  frames in middle third) / 1.98; ref 0.128 / 0.112 / 0.101 — the floor is
  present throughout, not a localized burst.
- The bottom-decile frames cluster in only 3 of 10 320 ms blocks in the
  synth (gaps are short inter-word pauses); in the reference they spread
  over 18 of 37 blocks.

## 7. Spectrograms (visual confirmation)

`docs/noise-spectrograms/`:

- `synth_real_spectrogram.png` — gaps show a uniform wash across the full
  0–12 kHz band at ~−30 dB relative to speech peaks; speech is dense to
  ~8 kHz. The gap floor is visibly non-black at all frequencies.
- `ref_real_spectrogram.png` — clean harmonic stacks; pauses go
  essentially black above ~1 kHz.
- `probe_real_spectrogram.png`, `probe_nano_spectrogram.png`,
  `probe_out_spectrogram.png` — same pattern as synth; probe_out shows a
  single clean tone line.
- `*_frame_rms.png` — per-10 ms frame RMS (dBFS) traces with −34 dBFS
  (0.02) and −20 dBFS (0.10) guides.
- `*_frames.npz` — per-frame RMS/peak/spectral series for re-analysis.

## 8. What this rules out / does not show

- **Not hum**: no 50/60 Hz line (see §5).
- **Not clipping**: peak 0.99, zero samples ≥ 0.999, crest 2.39 is
  compression/loudness, not squared-off samples.
- **Not gain explosion of the signal itself**: speech frames are clean
  and harmonic; the floor is additive and constant, masked during speech.
- **Not inherited from the voice reference**: `ref_real.wav`'s own gaps
  are −70 dBFS, low-frequency, flatness 0.068. The synth's floor is
  generated downstream of the conditioning.
- **Not the WAV writer**: the sine probe (`probe_out.wav`) is spectrally
  pure (flatness 6e-05).
- **Not a one-off**: `probe_real.wav` reproduces `synth_real.wav`
  almost exactly on every metric.

## 9. Caveats

- `ref_real.wav` is 16 kHz, so bands above 8 kHz are not comparable for
  it (reported as 0.0 / n/a, not as "clean above 8 kHz"). All comparisons
  that matter are made on bands ≤ 8 kHz or on shape metrics.
- The `e>12k` field in `metrics.json` is 0.0 for every file by
  construction (the band is empty at the 12 kHz Nyquist); the 10–12 kHz
  shares in §5 (from `measure_noise3.py`) supersede it.
- Absolute-threshold gap/speech splits are not comparable across files
  with a 19 dB level difference; the level-normalized (percentile) split
  in §4 is the fair comparison.
- "Gap" here means lowest-energy frames, identified from the frame-RMS
  series — no forced alignment to the word boundaries was available, so
  some "gap" frames include speech onsets/offsets. This biases gap RMS
  *upward*, i.e. the true inter-word floor is at or below the numbers
  quoted (the quietest-decile and leading/trailing measurements agree
  with them).

## 10. Bottom line for the fix

The defect to chase is a **constant broadband noise floor generated in
the Turbo (and, worse, Nano) synthesis path, ~−50 dBFS RMS, flat to
12 kHz** — audible in every pause because the output is mastered very hot
(RMS −7.7 dBFS) and the noise sits in the most sensitive hearing band.
Likely suspects, in order of what the measurements support: (1) vocoder /
flow-matching output noise (constant, present from the first generated
frames, identical in probe and final output); (2) missing or ineffective
silence gating / noise suppression on low-energy frames. A spectral
gate keyed on the measured floor (~0.003–0.004 RMS) or reducing the floor
at the vocoder would address the reported symptom; turning the master
down alone would not fix the character, only the absolute level.

## 11. After the fix (Dec 5, 2026) — noise gone

Fix: Slaney area normalization in `mel_filterbank`
(`crates/chatterbox-core/src/audio.rs`), (720, 720) reflect pad in
`log_mel_80_s3gen`, magnitude clip at 100 in `istft_from_post`, plus
exact-erf GELU (`Tensor::gelu`). No denoiser / gate / low-pass was
added. Same voice, same text, same `--max-tokens 120`; re-measured
with the same scripts (`docs/measure_noise*.py`). Raw after numbers:
`docs/noise-spectrograms/metrics.json` / `metrics_followup.json`
(pre-fix numbers preserved as `metrics_v03_before.json` /
`metrics_followup_v03_before.json`); full before/after table in
`VERIFICATION.md` ("Noise fix" section).

| metric | Turbo before | Turbo after | Nano before | Nano after | ref_real |
|---|---|---|---|---|---|
| Overall RMS | 0.4135 | **0.0254** | 0.4427 | **0.0527** | 0.0467 |
| Peak | 0.9900 | **0.2511** | 0.9900 | **0.3757** | 0.4552 |
| Crest factor | 2.39 | **9.87** | 2.24 | 7.13 | 9.74 |
| Quietest-decile 10 ms RMS | 0.00296 (−50.6 dBFS) | **0.000149 (−76.5 dBFS)** | 0.00507 (−45.9 dBFS) | **0.000133 (−77.5 dBFS)** | 0.00030 (−70.4 dBFS) |
| Gap flatness | 0.388 | **0.064** | 0.384 | **0.092** | 0.068 |
| Gap centroid | 4028 Hz | **1969 Hz** | 3677 Hz | **2190 Hz** | 1672 Hz |
| Gap energy > 4 kHz | 50.5% | **9.7%** | 39.9% | **2.9%** | 5.1% |
| Gap energy > 8 kHz | 13.1% | **4.1%** | 13.3% | **0.7%** | 0.0% |
| Gap slope 1–8 kHz | −3.1 dB/dec | **−16.7 dB/dec** | −7.2 dB/dec | **−38.5 dB/dec** | −33.1 dB/dec |
| Gap below speech (level-norm.) | 47.7 dB | **48.6 dB** | 43.5 dB | **57.1 dB** | 48.7 dB |
| Quiet frames < 0.02 (10 ms) | 22.7% | **56.4%** | 18.0% | **50.7%** | 47.6% |
| Trailing 10×10 ms frames | steady ~0.0040 hiss | **all 0.0001** | steady ~0.005 | **all 0.0001** | — |
| Min 50 ms frame RMS | 0.00136 | **0.00011** | 0.00459 | **0.00010** | 0.00022 |

Notes on the after numbers:

- The output is no longer hot: no 10 ms frame reaches the old
  absolute speech threshold (0.10 RMS), so `measure_noise.py` reports
  `speech_frames: 0` / `speech_rms: NaN` for the new Turbo file — the
  level-normalized (top-quartile / bottom-decile) split in
  `measure_noise2.py` is the fair comparison, and there the gap depth
  is unchanged (48.6 dB) while the floor itself fell ~26 dB.
- The floor is now **quieter than the reference recording's own
  floor** (−76.5 / −77.5 vs −70.4 dBFS), its spectrum is low-frequency
  room-tone-like (flatness 0.06–0.09, matching the ref's 0.068), and
  both files end in true silence (last 10 frames all 0.0001 RMS).
- §10's suspected remedies are moot: no spectral gate was needed, and
  the vocoder was exonerated by the isolation probe (vocoding
  correctly-scaled mel was already clean). The defect was the mel
  scale feeding it.
- Whisper transcripts of both after-files recover the phrase
  ("Hello world, this is a test of the turbo voice.") — see
  `VERIFICATION.md`. No human has listened yet; that remains the final
  confirmation.
