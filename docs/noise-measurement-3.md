# Noise measurement, round 3 — chatterbox-rs after the frontend / phase / end-click fixes

Date: 2026-12-05. Question: after the round-2 fixes (squared-before-mel
frontends, HiFT phase reconstruction, `torch.istft(center=True)` trim),
is the speech level back, is the end-click gone, and did the voiced
harmonicity (HNR) recover?

Method: same script family as round 2 (`docs/measure_noise_round3.py`,
a copy of `measure_noise_round2.py` with the file set re-pointed).
Raw numbers: `docs/noise-spectrograms/metrics_round3.json`;
per-frame series: `docs/noise-spectrograms/round3_<file>_frames.npz`.
Frame RMS, spectra, HNR, BS.1770 loudness definitions are identical to
round 2 (`docs/noise-measurement-2.md`); only the files changed.

## 1. Headline conclusion

**The level is fixed and the click is gone. The HNR story is split:
Nano improved a lot, Turbo did not.**

- Turbo is now **−23.8 LUFS** (round 2: −30.5; reference: −24.4) with
  speech-frame RMS **0.1003** (round 2: 0.0435; reference: 0.0822).
  It needs **−1.7 dB** to match the reference's speech level (round 2:
  +5.5 dB). No gain stage was added — the level came back from the
  frontend fixes alone, as the gain audit predicted.
- The gap floor stayed below the reference's in both models (Turbo
  −76.9 dBFS, Nano −75.8 dBFS, reference −70.4 dBFS). Speech-vs-gap SNR
  is 57.0 dB (Turbo) / 54.8 dB (Nano) vs 48.7 dB reference.
- The deterministic end-click is **gone in both files**: last-16 LSB
  are ±1–3 counts (max |last 32| 0.0001 Turbo / 0.0002 Nano) vs the
  byte-identical 0.208 click in round 2. Output length is now exactly
  `480·T_mel` (Turbo 78,720 samples for mel [1, 164, 80]; Nano 67,200
  for mel [1, 140, 80]).
- HNR (voiced frames): **Nano 4.9 dB (round 2: 1.9 dB, voiced fraction
  0.93 vs 0.77) — a real improvement. Turbo 3.4 dB (round 2: 3.9 dB,
  voiced fraction 0.76 vs 0.70) — no improvement**, still far from the
  reference's 9.1 dB / 0.94. The phase fix and frontend fixes did not
  fix Turbo's breathiness. See §5.

## 2. File verification (measured file = the NEW round-3 file)

| file | size | sha256 (first 12) | dur | sr |
|---|---|---|---|---|
| `weights-turbo/synth_real.wav` (round 3 Turbo) | 157,484 | `0e5fadd3e3ab` | 3.280 s | 24 kHz |
| `weights-turbo/synth_real_r2.wav` (round-2 copy) | 142,156 | `789d8760689a` | 2.961 s | 24 kHz |
| `weights-nano/probe_nano.wav` (round 3 Nano) | 134,444 | `337fbd5e960d` | 2.800 s | 24 kHz |
| `weights-nano/probe_nano_r2.wav` (round-2 copy) | 142,156 | `a82fb7c9d24d` | 2.961 s | 24 kHz |
| `weights-turbo/ref_real.wav` (LibriVox ref) | 384,152 | `942936e2fe93` | 12.000 s | 16 kHz |

Round-2 files were copied to `*_r2.wav` / `*_r2.log` before the
round-3 runs overwrote them, so the before/after comparison is on the
same script. The Turbo CLI log now reads `turbo t3: generated 79
tokens` (round 2: `generated 0 tokens` — the step-0 progress print);
the Nano probe log reads `generated 67 tokens`. T3 emitted new tokens
after the frontend fixes, as expected (Turbo 79 vs 71; Nano 67 vs 71)
— compare distributions/levels, not token IDs.

Provenance note: the first round-3 Turbo run was killed by a VM
runtime restart at ~11.5 min in (after T3, before any output was
written; the old file was untouched). The re-run completed and is
deterministic: it produced the same 79 tokens. The first Nano probe
run used a stale pre-fix example binary (71,056 samples, old token
log) and was discarded and re-run after rebuilding the examples.

## 3. Master metric table

| metric | Turbo r3 | Turbo r2 | Nano r3 | Nano r2 | ref_real |
|---|---|---|---|---|---|
| Duration / sample rate | 3.28 s / 24 kHz | 2.96 s / 24 kHz | 2.80 s / 24 kHz | 2.96 s / 24 kHz | 12.00 s / 16 kHz |
| Overall RMS (dBFS) | 0.0528 (−25.5) | 0.0254 (−31.9) | 0.0487 (−26.2) | 0.0527 (−25.6) | 0.0467 (−26.6) |
| Peak (dBFS) | 0.4131 (−7.7) | 0.2511 (−12.0) | 0.2894 (−10.8) | 0.3757 (−8.5) | 0.4552 (−6.8) |
| Crest factor | 7.82 | 9.87 | 5.94 | 7.13 | 9.74 |
| Integrated loudness (LUFS) | **−23.8** | −30.5 | −25.0 | −24.5 | −24.4 |
| Max momentary loudness (LUFS) | −19.0 | −28.4 | −22.0 | −20.0 | −19.8 |
| Gap RMS, bottom decile (dBFS) | 0.00014 (−76.9) | 0.00016 (−75.8) | 0.00016 (−75.8) | 0.00014 (−77.3) | 0.00030 (−70.4) |
| Speech RMS, top quartile (dBFS) | 0.1003 (−20.0) | 0.0435 (−27.2) | 0.0882 (−21.1) | 0.0971 (−20.3) | 0.0822 (−21.7) |
| Speech-vs-gap SNR, level-norm. | **57.0 dB** | 48.6 dB | **54.8 dB** | 57.1 dB | **48.7 dB** |
| Speech-vs-gap SNR, peak-relative | 55.4 dB | 46.4 dB | 52.7 dB | 55.0 dB | 46.4 dB |
| HNR, median speech frame (Hann) | 1.4 dB | 2.2 dB | 4.9 dB | 1.1 dB | 8.6 dB |
| HNR, median voiced frame | **3.4 dB** | 3.9 dB | **4.9 dB** | 1.9 dB | 9.1 dB |
| Voiced fraction of speech frames | 0.76 | 0.70 | 0.93 | 0.77 | 0.94 |
| Median F0, voiced frames | 333 Hz | 308 Hz | 270 Hz | 270 Hz | 239 Hz |
| Gap spectral flatness (mean-of-frames) | 0.050 | 0.092 | 0.039 | 0.046 | 0.096 |
| Gap spectral centroid (mean-of-frames) | 1013 Hz | 1505 Hz | 910 Hz | 998 Hz | 1178 Hz |
| Gap energy > 4 kHz / > 8 kHz | 2.5% / 0.6% | 13.2% / 2.0% | 1.8% / 0.4% | 2.3% / 0.6% | 5.4% / 0.0% |
| Pure-tail floor RMS (dBFS) | 0.00046 (−67.2) | 0.00042 (−67.6) | 0.00040 (−68.7) | 0.00042 (−67.5) | 0.00054 (−65.3) |
| Pure-tail flatness / centroid | 0.032 / 973 Hz | 0.052 / 797 Hz | 0.155 / 3116 Hz† | 0.075 / 1261 Hz | 0.241 / 1363 Hz |
| Speech-frame flatness (mean-of-frames) | 0.0058 | 0.0002 | 0.0003 | 0.0004 | 0.0006 |
| Speech-frame centroid (mean-of-frames) | 782 Hz | 687 Hz | 617 Hz | 759 Hz | 729 Hz |
| Speech-frame slope 1–8 kHz | −55.5 dB/dec | −60.4 dB/dec | −56.8 dB/dec | −63.7 dB/dec | −66.3 dB/dec |
| Speech band 100–300 Hz / 300–1000 Hz / 2–4 kHz | 0.2% / 83.4% / 1.5% | 0.5% / 84.7% / 1.2% | 0.7% / 89.1% / 0.7% | 0.3% / 81.7% / 2.9% | 14.0% / 67.8% / 5.5% |
| In-speech SNR 4–6 kHz band (pure-tail floor) | 40 dB | 27 dB | 26 dB† | 33 dB | 31 dB |
| In-speech SNR 8–10 kHz band | 32 dB | 16 dB | 13 dB† | 26 dB | 18 dB |
| In-speech SNR 10–12 kHz band | 34 dB | 17 dB | 21 dB† | 28 dB | n/a (16 kHz file) |
| Gain to match ref speech RMS | **−1.7 dB** | +5.5 dB | −0.6 dB | −1.5 dB | — |
| Gap floor after that gain | −78.7 dBFS | −70.3 dBFS | −76.5 dBFS | −78.8 dBFS | — |
| Peak after that gain | 0.339 | 0.474 | 0.270 | 0.318 | — |
| Gain to −16 LUFS (podcast) | +7.8 dB | +14.5 dB | +9.0 dB | +8.5 dB | +8.4 dB |
| Peak after −16 LUFS gain | 1.01 (clips) | 1.34 (clips) | 0.82 | 1.00 (clips) | 1.20 (clips) |
| Gap floor after −16 LUFS gain | −69.2 dBFS | −61.3 dBFS | −66.8 dBFS | −68.8 dBFS | −62.0 dBFS |
| Hiss-band (2–5 kHz) gap level | −88.1 dBFS | −80.1 dBFS | −87.6 dBFS | −84.0 dBFS | −77.1 dBFS |
| End-click, max \|sample\| in last 32 | **0.0001** | 0.2082 | **0.0002** | 0.2076 | 0.0923 (speech) |
| Leading 200 ms RMS / trailing 200 ms RMS | 0.0005 / 0.00078 | 0.02556 / 0.00377 | 0.0264 / 0.00022 | 0.09196 / 0.00372 | 0.06620 / 0.06133 |

† Nano round-3 pure-tail set (n=16) has an odd HF-heavy frame in it
(flatness 0.155, centroid 3116 Hz, slope −6.3 dB/dec vs −25.6 in
round 2) — a fricative tail leaking into the pure-tail set, not a
floor change (its pure-tail RMS is still −68.7 dBFS). The Nano
HF-band SNRs marked † are depressed by that one frame; do not read
them as an HF regression. The bottom-decile gap numbers (flatness
0.039, >4 kHz 1.8%) are the cleaner Nano floor read this round.

## 4. Loudness: fixed, with no gain stage

Turbo went from −30.5 to −23.8 LUFS and from speech RMS 0.0435 to
0.1003 — now slightly *above* the reference on both (−24.4 LUFS /
0.0822). The fix was entirely in the frontends: the squared-before-mel
correction re-tilted the conditioning mels, T3 emitted different tokens
(79 vs 71), and S3Gen's output came out at reference level. No
denoiser, gate, compressor, or loudness normalization was added. The
+14.5 dB-to-podcast problem is now +7.8 dB (peak 1.01 after that gain
— still clips without a limiter, but the file no longer needs a
listener to add 15–25 dB of playback gain to hear it).

## 5. HNR: Nano recovered, Turbo did not — reported as measured

- Nano: median HNR 1.1 → **4.9 dB**, voiced 1.9 → **4.9 dB**, voiced
  fraction 0.77 → **0.93** (reference 0.94). The breathiness inside
  words is largely gone for Nano.
- Turbo: median HNR 2.2 → **1.4 dB**, voiced 3.9 → **3.4 dB**, voiced
  fraction 0.70 → 0.76. Within frame-selection noise of round 2, and
  slightly worse on the median. Turbo's speech-frame flatness also
  rose (0.0002 → 0.0058) while Nano's stayed at 0.0003 — the Turbo
  utterance this round is rougher/noisier inside words than its
  round-2 version, despite being twice as loud.
- The two models emitted different token sequences this round (Turbo
  79 tokens / mel 164 frames; Nano 67 tokens / mel 140 frames), so
  HNR is confounded with token content: the phase fix and frontend
  fixes changed *what* was said as well as *how*. No HNR fix is
  claimed for Turbo. The round-2 follow-up still stands: vocode the
  reference's mel and compare harmonic structure to separate a
  vocoder defect from a token/mel defect.

## 6. S3Gen mel vs prompt mel (secondary check, output-audio mel)

Python re-implementation of Rust `log_mel_80_s3gen` (reflect pad,
n_fft 1920, hop 480, Slaney, `ln(max(x, 1e-5))`) applied to the prompt
(`ref_real.wav` resampled 16 k → 24 k) and to each synth wav, speech
frames only (top-quartile 50 ms RMS). Log units, band means:

| band | prompt | Turbo r3 | Turbo r2 | Nano r3 | Nano r2 |
|---|---|---|---|---|---|
| overall | −4.13 | **−4.06** | −4.62 | −4.35 | −4.32 |
| 0–10 | −3.66 | −4.62 | −4.90 | −5.05 | −4.82 |
| 10–25 | −2.18 | −1.56 | −2.09 | −2.06 | −2.08 |
| 25–40 | −3.12 | −2.76 | −3.31 | −3.07 | −3.11 |
| 40–55 | −3.62 | −4.25 | −4.78 | −4.52 | −4.26 |
| 55–70 | −5.42 | −5.58 | −6.33 | −5.67 | −5.58 |
| 70–80 | −7.87 | −6.64 | −7.29 | −6.74 | −7.22 |

Turbo's overall mel level is now exact vs the prompt (−4.06 vs
−4.13, was −4.62), and the mid-band deficit roughly halved (bands
40–70: −0.63/−0.16 vs −1.16/−0.91). But the top band overshot
(+1.23 vs +0.58) and band 10–25 went hot (+0.62 vs +0.09). Nano's
overall level and bands are essentially unchanged from round 2.
Caveats: this is the *output audio's* mel, downstream of the vocoder
— not the generated mel the gain audit compared — and the prompt was
resampled with scipy `resample_poly` while Rust uses linear
resampling, so treat the second decimal as indicative, not exact.

## 7. End-click: fixed by the center trim

Both round-3 files end in ±1–3 LSB silence (last-16 values all
|v| ≤ 3). The fix was the upstream-faithful one: `istft_from_post`
now trims `n_fft/2 = 8` samples from each end of the overlap-add
output, matching `torch.istft(center=True)`. The removed samples are
exactly the ones where the Hann envelope is ~0.0015 and the
normalization divides by it, amplifying the final frame ~26×. The
unit test (`istft_from_post_has_no_end_click`, DC-only final frame)
reproduces the old failure mode: untrimmed, that frame's last sample
hits the ±0.99 clamp; trimmed, the tail peak is < 0.2.

## 8. Transcripts (whisper-tiny-int8, same local tooling)

Both files resampled 24 k → 16 k for Whisper; the phrase is recovered
verbatim at the start, then Whisper tiny's usual short-audio
hallucination loop continues (same pattern as round 2).

- Turbo: *"Hello world, this is a test of the turbo voice."*
  (then the loop: "Hello world! This is a Test of the Turbo Voice…")
- Nano: *"Hello world, this is a test of the turbo voice."*
  (then the loop, with tiny-model mishearings "Turbobo / TERVO".)

Verdict: **intelligible**, both models.

## 9. Plots and artifacts

`docs/noise-spectrograms/` (all prefixed `round3_`):

- `round3_speech_gap_spectra.png`, `round3_puretail_spectra.png`,
  `round3_band_snr.png`, `round3_hnr.png`,
  `round3_<file>_spectrogram.png`, `round3_<file>_frame_rms.png`,
  `round3_<file>_frames.npz`, `metrics_round3.json`.
- `docs/measure_noise_round3.py` — the script that produced them.
- Round-2 files are untouched; round-2 wavs/logs are preserved as
  `weights-turbo/synth_real_r2.wav` / `.log` and
  `weights-nano/probe_nano_r2.wav` / `.log`.

## 10. Bottom line

**Level: fixed (Turbo −23.8 LUFS, at reference). Hiss: still absent
(floor below the reference's, SNR 55–57 dB). End-click: gone. HNR:
Nano fixed (4.9 dB voiced), Turbo not (3.4 dB voiced) — the one
remaining quality gap, now isolated to the Turbo path's tokens/mel
rather than the shared vocoder, since Nano shares the vocoder and
recovered.** What is still not needed: any denoiser, gate, or
loudness stage. Next investigation for Turbo HNR: vocode the
reference's mel (round-2 §13 follow-up 1) to separate vocoder from
tokens/mel.
