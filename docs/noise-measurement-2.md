# Noise measurement, round 2 — chatterbox-rs post-Slaney-fix output

Date: 2026-12-05. Question: after the Slaney mel-scale fix
(`docs/noise-measurement.md` §11, `docs/noise-isolation.md`), is the
reported hiss actually gone — or is it still there, proportionally loud
relative to speech (poor in-speech SNR), or is the speech now simply too
quiet? This doc re-measures the fixed files independently (new script,
new metrics: HNR, in-speech spectra, per-band in-speech SNR, BS.1770
loudness, gain analysis) and corrects one round-1 claim.

Method: python3 + numpy 1.26.4 + scipy 1.11.4 + matplotlib.
Script: `docs/measure_noise_round2.py` (kept alongside this doc).
Raw numbers: `docs/noise-spectrograms/metrics_round2.json`;
per-frame series: `docs/noise-spectrograms/round2_<file>_frames.npz`.
Frame RMS: 10 ms and 50 ms non-overlapping frames.
Spectra: 50 ms Hann frames, 25 ms hop, FFT power.
Classes (level-normalized, same as round 1): gap = bottom decile of the
file's own 10 ms frame RMS; speech = top quartile. A second,
peak-relative speech definition (frames within 20 dB of the file's
loudest 10 ms frame) is reported alongside and agrees.
HNR: autocorrelation on Hann-windowed 50 ms speech frames, f0 search
50–400 Hz; "voiced" = autocorrelation peak r > 0.5.
Pure-tail floor: 50 ms windows whose own (unwindowed) RMS is < 0.001 —
windows silent over their whole length, not just centred on a quiet
10 ms slice (see §9 for why this distinction matters).
Loudness: BS.1770-4 K-weighting, gated integrated LUFS, max momentary
(400 ms). Files < 3 s have no 3 s short-term block, so max short-term
and LRA are n/a for the two Turbo/Nano fixed files.

## 1. Headline conclusion

**The hiss is fixed. The speech is too quiet. Those are now two
separate facts, and only the second one still needs fixing.**

- The gap floor fell **25 dB**: fixed Turbo −75.8 dBFS (quietest decile
  −76.5 dBFS) vs old Turbo −50.5 dBFS — and is now **quieter than the
  reference recording's own floor** (−70.4 dBFS). Nano post-fix is
  −77.3 dBFS.
- Speech-vs-gap SNR is **48.6 dB for fixed Turbo vs 48.7 dB for the
  reference** (peak-relative definition: 46.4 dB vs 46.4 dB — identical).
  Per-band in-speech SNR vs the pure-tail floor is 16–44 dB, tracking
  the reference's 16–50 dB in every band. There is no hidden hiss
  *during* speech either.
- But the fixed Turbo file is **−30.5 LUFS integrated, 6 dB quieter
  than the reference (−24.4 LUFS) and 25 dB quieter than the old file
  (−5.4 LUFS)**. Speech-frame RMS is 0.0435 vs the reference's 0.0822.
  It needs +5.5 dB to match the reference's speech level and +14.5 dB
  to reach −16 LUFS podcast loudness — and at +14.5 dB the peak would
  be 1.34, i.e. **gain alone is not viable; it needs a limiter /
  normalizer**. At that gain the floor rises to −61.3 dBFS, still fine.
- Two real defects remain, both smaller than the old hiss: (a) voiced
  frames are **~6 dB less harmonic than real speech** (Hann HNR, voiced
  frames: Turbo 3.9 dB, Nano 1.9 dB, reference 9.1 dB) — the voice is
  breathy/noisy *inside* the words; (b) **every file the pipeline
  writes ends with an identical deterministic 0.21-amplitude click in
  its final 2 samples** (§8) — including the Dec 2 sine probe, so it
  predates the Slaney fix and is unrelated to it.

## 2. File verification (measured file = the NEW fixed file)

| file | size | sha256 (first 12) | mtime (UTC) | dur | sr |
|---|---|---|---|---|---|
| `weights-turbo/synth_real.wav` (fixed Turbo) | 142,156 | `789d8760689a` | Dec 5 13:46:16 | 2.961 s | 24 kHz |
| `weights-turbo/synth_real_v03_noisy.wav` (old Turbo) | 154,636 | `7b2235dfe045` | Dec 5 13:33:33 | 3.221 s | 24 kHz |
| `weights-nano/probe_nano.wav` (Nano post-fix) | 142,156 | `a82fb7c9d24d` | Dec 5 13:55:50 | 2.961 s | 24 kHz |
| `weights-nano/probe_nano_v03_noisy.wav` (old Nano) | 146,956 | `8c5d4b72b3d4` | Dec 5 13:33:33 | 3.061 s | 24 kHz |
| `weights-turbo/ref_real.wav` (LibriVox ref) | 384,152 | `942936e2fe93` | Dec 2 13:21:10 | 12.000 s | 16 kHz |
| `weights-turbo/probe_out.wav` (sine probe) | 22,156 | `0255afee2d2c` | Dec 2 13:06:55 | 0.461 s | 24 kHz |

Confirmation the fixed file is the NEW one: distinct hash from the old
file; mtime 13:46, thirteen minutes after the old file's 13:33; size
142,156 B (not the old 154,636 B); RMS 0.0254 / peak 0.2511 exactly as
the task brief stated. Nano `probe_nano.wav` **was re-run post-fix**:
mtime Dec 5 13:55:50 (after the Turbo fix run), log
`weights-nano/probe_nano.log` shows the full post-fix stage timings,
71 valid speech tokens, peak 0.3757 / RMS 0.0527. The sine probe was
**not** re-run post-fix (Dec 2); its numbers below are a pipeline
sanity check only, not a post-fix measurement.

Provenance anomaly, flagged not concluded: `weights-turbo/synth_real.log`
(and the old file's log) both read `turbo t3: generated 0 tokens`,
while the Nano log shows 71 valid speech tokens for its 2.96 s of
audio. The acoustic measurements stand on the files themselves, but
whoever owns the Turbo CLI should check what that counter counts.

Reproduction check vs round 1 §11: this independent re-run reproduces
the §11 after-numbers to the reported precision — RMS 0.0254 / 0.0527,
peak 0.2511 / 0.3757, crest 9.87 / 7.13, quietest decile −76.5 /
−77.5 dBFS, speech/gap SNR 48.6 / 57.1 dB, quiet frames < 0.02
56.4% / 50.7%. What is new in round 2 is everything below that
§11 did not measure: HNR, in-speech spectra, per-band in-speech SNR,
loudness/gain, the pure-tail floor, and the end-click.

## 3. Master metric table

`*` Sine-probe "gap"/"speech" classes are the tone's fade-in/out, not
speech vs silence — shown for pipeline sanity only.
`†` The reference starts/ends mid-speech, so its lead/trail values are
speech, not silence. `n/a` = no 50 ms window meets the criterion
(old files: the floor never drops below 0.001 RMS in any 50 ms window).

| metric | fixed Turbo | old noisy Turbo | Nano post-fix | ref_real | sine probe |
|---|---|---|---|---|---|
| Duration / sample rate | 2.96 s / 24 kHz | 3.22 s / 24 kHz | 2.96 s / 24 kHz | 12.00 s / 16 kHz | 0.46 s / 24 kHz |
| Overall RMS (dBFS) | 0.0254 (−31.9) | 0.4135 (−7.7) | 0.0527 (−25.6) | 0.0467 (−26.6) | 0.0795 (−22.0) |
| Peak (dBFS) | 0.2511 (−12.0) | 0.9900 (−0.1) | 0.3757 (−8.5) | 0.4552 (−6.8) | 0.2608 (−11.7) |
| Crest factor (peak/RMS) | 9.87 | 2.39 | 7.13 | 9.74 | 3.28 |
| DC offset | −0.00006 | −0.00453 | −0.00016 | −0.00005 | −0.00036 |
| Samples ≥ 0.999 | 0.0% | 0.0% (but hits 0.99 repeatedly — clamp-limited) | 0.0% | 0.0% | 0.0% |
| Integrated loudness (LUFS) | −30.5 | −5.4 | −24.5 | −24.4 | −21.0 |
| Max momentary loudness (LUFS) | −28.4 | −1.2 | −20.0 | −19.8 | −21.0 |
| 10 ms RMS p50 / p90 / p99 | 0.0116 / 0.0426 / 0.0608 | 0.1768 / 0.7876 / 0.8605 | 0.0163 / 0.0880 / 0.1593 | 0.0227 / 0.0798 / 0.1228 | 0.0569 / 0.1294 / 0.1552 |
| 50 ms RMS p50 / p90 | 0.0192 / 0.0397 | 0.2245 / 0.7272 | 0.0342 / 0.0806 | 0.0331 / 0.0752 | 0.0705 / 0.1282 |
| Gap RMS, bottom decile (dBFS) | 0.00016 (−75.8) | 0.00300 (−50.5) | 0.00014 (−77.3) | 0.00030 (−70.4) | 0.00533* |
| Speech RMS, top quartile (dBFS) | 0.0435 (−27.2) | 0.7314 (−2.7) | 0.0971 (−20.3) | 0.0822 (−21.7) | 0.1296* |
| Speech-vs-gap SNR, level-norm. | **48.6 dB** | 47.7 dB | **57.1 dB** | **48.7 dB** | 27.7 dB* |
| Speech-vs-gap SNR, peak-relative | **46.4 dB** | 44.8 dB | 55.0 dB | **46.4 dB** | 24.2 dB* |
| Quietest-decile 10 ms RMS (dBFS) | 0.00015 (−76.5) | 0.00296 (−50.6) | 0.00013 (−77.5) | 0.00030 (−70.4) | 0.00345* |
| Quiet frames < 0.02 (10 ms) | 56.4% | 22.7% | 50.7% | 47.6% | 26.1%* |
| Quiet frames < 0.01 (10 ms) | 48.6% | 19.3% | 41.6% | 38.1% | 10.9%* |
| HNR, median speech frame (Hann) | 2.2 dB | 1.3 dB | 1.1 dB | 8.6 dB | 11.3 dB (pure tone) |
| HNR, median voiced frame | 3.9 dB | 4.7 dB | 1.9 dB | 9.1 dB | 11.3 dB |
| Voiced fraction of speech frames | 0.70 | 0.56 | 0.77 | 0.94 | 1.00 |
| Median F0, voiced frames | 308 Hz | 278 Hz | 270 Hz | 239 Hz | 289 Hz (tone ~580 Hz; octave ambiguity) |
| Gap spectral flatness (mean-of-frames) | 0.092 | 0.432 | 0.046 | 0.096 | 0.000 |
| Gap spectral centroid (mean-of-frames) | 1505 Hz | 4423 Hz | 998 Hz | 1178 Hz | 591 Hz |
| Gap energy > 4 kHz / > 8 kHz | 13.2% / 2.0% | 52.9% / 14.5% | 2.3% / 0.6% | 5.4% / 0.0% | 0.0% / 0.0% |
| Pure-tail floor RMS (dBFS) | 0.00042 (−67.6) | n/a (0 frames) | 0.00042 (−67.5) | 0.00054 (−65.3) | n/a (0 frames) |
| Pure-tail flatness / centroid | 0.051 / 909 Hz | n/a | 0.044 / 1078 Hz | 0.090 / 1230 Hz | n/a |
| Pure-tail slope 1–8 kHz | −26.9 dB/dec | n/a | −25.6 dB/dec | −26.3 dB/dec | n/a |
| Pure-tail energy > 4 kHz / > 8 kHz | 3.2% / 0.6% | n/a | 2.7% / 0.5% | 5.2% / 0.0% | n/a |
| Speech-frame flatness (mean-of-frames) | 0.0002 | 0.0196 | 0.0004 | 0.0006 | 0.0000 |
| Speech-frame centroid (mean-of-frames) | 687 Hz | 974 Hz | 759 Hz | 729 Hz | 573 Hz |
| Speech-frame slope 1–8 kHz | −60.4 dB/dec | −32.0 dB/dec | −63.7 dB/dec | −66.3 dB/dec | −10.5 dB/dec |
| Speech-frame energy > 4 kHz / > 8 kHz | 0.04% / 0.00% | 1.38% / 0.10% | 0.07% / 0.00% | 0.23% / 0.00% | 0.0% / 0.0% |
| Speech band 100–300 Hz / 300–1000 Hz / 2–4 kHz | 0.5% / 84.7% / 1.2% | 2.6% / 65.1% / 8.2% | 0.3% / 81.7% / 2.9% | 14.0% / 67.8% / 5.5% | 0.3% / 99.7% / 0.0% |
| In-speech SNR 4–6 kHz band | 27.0 dB | 33.4 dB | 33.2 dB | 31.0 dB | — |
| In-speech SNR 8–10 kHz band | 16.3 dB | 25.9 dB | 25.6 dB | 18.3 dB | — |
| In-speech SNR 10–12 kHz band | 17.2 dB | 25.1 dB | 28.2 dB | n/a (16 kHz file) | — |
| Gain to match ref speech RMS | **+5.5 dB** | −19.0 dB | −1.5 dB | — | — |
| Gap floor after that gain | −70.3 dBFS | −69.4 dBFS | −78.8 dBFS | — | — |
| Peak after that gain | 0.474 | 0.111 | 0.318 | — | — |
| Gain to −16 LUFS (podcast) | **+14.5 dB** | −10.6 dB | +8.5 dB | +8.4 dB | +5.0 dB |
| Peak after −16 LUFS gain | **1.34 (clips)** | 0.291 | 1.00 (clips) | 1.20 (clips) | 0.463 |
| Gap floor after −16 LUFS gain | −61.3 dBFS | −61.1 dBFS | −68.8 dBFS | −62.0 dBFS | −40.5 dBFS* |
| Gain to −23 LUFS (broadcast) | +7.5 dB | −17.6 dB | +1.5 dB | +1.4 dB | −2.0 dB |
| Gap floor after −23 LUFS gain | −68.3 dBFS | −68.1 dBFS | −75.8 dBFS | −69.0 dBFS | −47.5 dBFS* |
| Hiss-band (2–5 kHz) gap level | −80.1 dBFS | −56.8 dBFS | −84.0 dBFS | −77.1 dBFS | −87.1 dBFS* |
| End-click, max \|sample\| in last 32 | 0.2082 | 0.9900 (clamp) | 0.2076 | 0.0923 (speech)† | 0.2088 |
| Leading 200 ms RMS / trailing 200 ms RMS | 0.02556 / 0.00377 | 0.00368 / 0.01665 | 0.09196 / 0.00372 | 0.06620† / 0.06133† | 0.09282* / 0.04098* |
| Minimum 50 ms frame RMS | 0.00011 | 0.00136 | 0.00010 | 0.00022 | 0.01176* |

## 4. Frame-RMS distribution: the file is quiet, not noisy

The fixed Turbo file's 10 ms frame RMS sits far below the old file at
every percentile (p50 0.0116 vs 0.1768, p90 0.0426 vs 0.7876, p99
0.0608 vs 0.8605) — a ~15× level drop, uniform across the file, not a
change in the shape of the distribution. 56.4% of its 10 ms frames are
below 0.02 RMS (old: 22.7%; reference: 47.6%). The loudest speech
frame (p99 0.0608 RMS) is quieter than the reference's median speech
frame. First 10×10 ms frames: `0.0000, 0.0000, 0.0009, 0.0034, 0.0033,
0.0032, 0.0056, 0.0046, 0.0039, 0.0056` — speech fades in from digital
zero over ~100 ms. Last 10×10 ms frames: all 0.0001 RMS — but see §8:
the frame analysis drops the file's final 16 samples, which contain a
click.

## 5. Speech-vs-gap SNR: fixed, and equal to the reference

Level-normalized SNR (top-quartile speech RMS / bottom-decile gap RMS):
fixed Turbo 48.6 dB, old Turbo 47.7 dB, Nano post-fix 57.1 dB,
reference 48.7 dB. The old file's SNR was never the problem either —
its speech was just as far above its floor; its floor was 25 dB higher
in absolute terms. The peak-relative definition gives the same verdict
(fixed 46.4 dB, reference 46.4 dB, Nano 55.0 dB). Nano post-fix is now
the best of the three on this metric, reversing round 1's "Nano is
worse than Turbo" (pre-fix Nano SNR was 43.5 dB).

## 6. HNR: the remaining quality gap is inside the voiced frames

Hann-windowed autocorrelation HNR over top-quartile speech frames:

| | fixed Turbo | old Turbo | Nano post-fix | old Nano | ref_real | sine |
|---|---|---|---|---|---|---|
| median HNR, all speech frames | 2.2 dB | 1.3 dB | 1.1 dB | 5.1 dB | 8.6 dB | 11.3 dB |
| median HNR, voiced frames (r > 0.5) | 3.9 dB | 4.7 dB | 1.9 dB | 6.4 dB | 9.1 dB | 11.3 dB |
| voiced fraction | 0.70 | 0.56 | 0.77 | 0.84 | 0.94 | 1.00 |
| HNR p10–p90 | −1.5…9.0 dB | −2.8…7.4 dB | −1.6…6.0 dB | −1.1…9.3 dB | 2.8…11.7 dB | 5.1…14.0 dB |
| median F0, voiced | 308 Hz | 278 Hz | 270 Hz | 221 Hz | 239 Hz | — |

The synth's voiced frames carry ~5–7 dB less harmonicity than the
reference's (voiced median 3.9 / 1.9 dB vs 9.1 dB), and a quarter to a
third of its nominally-loud frames are not periodic at all (voiced
fraction 0.70–0.77 vs 0.94). The Slaney fix did **not** move this: old
Turbo was 1.3 dB median, fixed Turbo 2.2 dB — within frame-selection
noise. (Old Nano's 5.1 dB is not comparable: the pre-fix files are
clamp-saturated at ±0.99, and hard limiting a harmonic signal toward a
square wave inflates autocorrelation periodicity. The valid comparison
is post-fix vs reference, same method, no saturation.) The sine probe
scores 11.3 dB with voiced fraction 1.00, confirming the method
detects a truly periodic signal. Median F0 is higher in the synth
(270–308 Hz vs 239 Hz), which explains the speech band-share
difference at 100–300 Hz (§7) — it is a voice-pitch difference, not a
missing-fundamental defect.

Interpretation: the vocoder/T3 output is breathy — noise mixed with
the harmonic signal inside voiced segments. If the user still hears
something "noisy" at matched volume, this is the most likely residue:
it is in the words, not between them, so no gate or denoiser keyed on
silence would touch it.

## 7. In-speech spectra: clean, tonal, and slightly dark

Speech-frame (top-quartile) spectra, mean-of-per-frame shares:

- Flatness: fixed Turbo 0.0002, Nano 0.0004, reference 0.0006 — all
  essentially pure tone stacks. Old Turbo was 0.0196, old Nano 0.0191:
  **~50–100× flatter**, i.e. the old files' speech frames really did
  contain broadband noise mixed with the speech (the hiss was audible
  during speech too, partly masked). The fix removed that.
- Centroid: fixed 687 Hz, Nano 759 Hz, reference 729 Hz — the fixed
  files match the reference; the old files sat at ~960–974 Hz (HF
  hiss pulling the centroid up).
- Slope 1–8 kHz: fixed −60.4, Nano −63.7, reference −66.3 dB/decade;
  old files −29 to −32 dB/decade (flat = noisy).
- Band shares: fixed Turbo puts 84.7% of speech energy in 300–1000 Hz
  and only 1.2% in 2–4 kHz, vs the reference's 67.8% / 5.5%. Nano is
  between (81.7% / 2.9%). The synth vowels are slightly dark / lacking
  2–4 kHz presence relative to real speech, but the absolute HF speech
  energy is tiny in both (speech > 4 kHz: fixed 0.04%, reference 0.23%).

## 8. Per-band in-speech SNR: no HF hiss during speech

Speech-band power / floor-band power per band (floor = pure-tail
silence where available, bottom-decile gap otherwise):

| band | fixed Turbo | old Turbo | Nano post-fix | ref_real |
|---|---|---|---|---|
| 0–100 Hz | 15.4 dB | 45.5 dB | 24.5 dB | 18.2 dB |
| 100–300 Hz | 34.1 dB | 47.8 dB | 35.5 dB | 44.5 dB |
| 300–1000 Hz | 43.7 dB | 51.3 dB | 51.7 dB | 46.1 dB |
| 1–2 kHz | 44.4 dB | 47.1 dB | 47.4 dB | 42.6 dB |
| 2–4 kHz | 36.6 dB | 43.4 dB | 40.8 dB | 38.2 dB |
| 4–6 kHz | 27.0 dB | 33.4 dB | 33.2 dB | 31.0 dB |
| 6–8 kHz | 24.6 dB | 29.2 dB | 21.5 dB | 16.2 dB |
| 8–10 kHz | 16.3 dB | 25.9 dB | 25.6 dB | 18.3 dB |
| 10–12 kHz | 17.2 dB | 25.1 dB | 28.2 dB | n/a |

Two readings matter. First, the fixed files track the reference band
for band, including the HF bands (16–17 dB at 8–12 kHz vs the
reference's 16–18 dB) — the in-speech HF noise floor is at reference
level. Second, the old files score *higher* on this table in every
band — because the ratio is dominated by their enormous speech power,
not by a clean floor. The absolute floor is the discriminator (§3),
and there the old files are 25 dB worse. Do not read this table as
"the old files had better in-speech SNR": their speech was 17× louder
and their floor was 19× louder; the ratio happens to be similar.
(The 0–100 Hz column is low everywhere — DC/very-low-frequency
content, not audible hiss.)

## 9. The floor itself, and a correction to round 1's gap spectrum

The pure-tail floor (12 frames Turbo, 19 Nano, 68 ref) is
low-frequency room-tone-like in all three files: flatness 0.051 /
0.044 / 0.090, centroid 909 / 1078 / 1230 Hz, slope −26.9 / −25.6 /
−26.3 dB/decade, > 4 kHz share 3.2% / 2.7% / 5.2%, > 8 kHz 0.6% /
0.5% / 0.0%. The old files have **zero** pure-tail frames — their
floor never drops below 0.001 RMS in any 50 ms window, which is
itself a measurement of the old defect.

Why §3 reports gap > 4 kHz as 13.2% for fixed Turbo while round 1 §11
reported 9.7%: the bottom-decile "gap" set in a 3-second file is
heterogeneous — it contains the decaying final /s/ of "voice" (a
50 ms frame at 2.675 s whose spectrum peaks at 4.9 kHz and carries
62% of the gap set's total power) and a quiet /s/ at ~1.5 s. Two
aggregation choices then diverge: share-of-mean (dominated by that
one frame) gives > 4 kHz = 49.9%, mean-of-per-frame-shares (round-1
convention, used in §3) gives 13.2%. The pure-tail measurement above
is the honest floor: 3.2%. The fricative frames are speech, not hiss.
Lesson for future measurements: in files this short, quote the
pure-tail floor, not the bottom-decile gap spectrum, for HF content.

## 10. Loudness and gain: the file is too quiet, and gain alone clips

- Fixed Turbo: RMS −31.9 dBFS, integrated −30.5 LUFS, max momentary
  −28.4 LUFS. Reference: −26.6 dBFS, −24.4 LUFS. Nano post-fix:
  −25.6 dBFS, −24.5 LUFS — Nano is already at reference loudness;
  Turbo is 6 dB below it.
- To match the reference's speech level: **+5.5 dB** (peak becomes
  0.474, gap floor −70.3 dBFS, 2–5 kHz hiss band −74.6 dBFS — still
  inaudible). Nano needs −1.5 dB.
- To reach −23 LUFS (broadcast): +7.5 dB (peak 0.60, floor −68.3 dBFS).
- To reach −16 LUFS (podcast): **+14.5 dB, but the peak would be
  1.34 — it clips**. The file needs a limiter/normalizer, not a
  volume knob. At +14.5 dB the floor lands at −61.3 dBFS (LF-dominated,
  §9) — acceptable, but it is the ceiling: any louder and the floor
  starts to matter.
- Context: the old file was −5.4 LUFS with peak 0.9900 and crest 2.39
  — absurdly hot and clamp-limited. The fix swung the level 25 dB the
  other way. A listener who plays the new file at the volume they used
  for the old one hears almost nothing, turns it up ~15–25 dB, and
  lifts the −76 dBFS floor to −61…−51 dBFS — which is exactly how a
  "fixed" file can still sound noisy in practice. The fix for that is
  mastering, not more denoising.

## 11. New finding: a deterministic end-click in every file the pipeline writes

The literal last 16 samples of the fixed Turbo file (LSB):
`[0, 0, -1, 0, 0, -1, -2, 0, 436, 281, -881, -200, -1146, -1191, 6822, 4779]`
— ~250 ms of 0.0001-RMS silence, then a jump from −0.036 to +0.208 in
one sample, in the final 2 samples. The same pattern, within a few
LSB, appears in Nano post-fix
`[…, 437, 284, -877, -192, -1137, -1189, 6801, 4607]` (max 0.2076)
and in the **Dec 2 sine probe** `[…, 440, 276, -883, -187, -1172,
-1145, 6843, 4942]` (max 0.2088). Three different contents, two
models, two dates — one identical transient. It is a
content-independent end-of-file artifact of the pipeline (final iSTFT
frame / overlap-add edge is the prime suspect), not speech and not
related to the Slaney fix. The old files end differently: their last
sample is 32439 LSB = 0.9900, i.e. they end mid-waveform at the clamp.

Correction to round 1 §11: "both files end in true silence (last 10
frames all 0.0001 RMS)" is true of the analyzed 10 ms frames — the
frame code drops the final 16 samples (71056 = 296×240 + 16) — but
the literal file ends with the 0.21 click above. The fixed Turbo
file's true speech peak (−0.2511 at 1.8775 s) is real speech, not the
click; the click is the second-loudest event in the file. Audible as a
tick at end of playback; trivial to fix by trimming/fading the last
~10 samples or fixing the final-frame edge.

## 12. Plots and artifacts

`docs/noise-spectrograms/` (all prefixed `round2_`):

- `round2_speech_gap_spectra.png` — mean speech- and gap-frame spectra
  for all five files. Speech panel: fixed Turbo tracks the reference
  closely to ~2 kHz, slightly below it above 4 kHz; old files sit
  ~40 dB higher (level, not shape). Gap panel: old files flat at
  ~−20 dB across the band (white hiss); Nano post-fix falls steeply
  above 2 kHz to −70 dB; fixed Turbo is jagged (few gap frames, one
  fricative-dominated — see §9).
- `round2_puretail_spectra.png` — pure-tail floor spectra (fixed
  Turbo, Nano, reference): all three fall steeply with frequency.
- `round2_band_snr.png` — per-band in-speech SNR bars (§8).
- `round2_hnr.png` — median HNR per file with p10–p90 whiskers (§6).
- `round2_<file>_spectrogram.png`, `round2_<file>_frame_rms.png` —
  per-file spectrograms and 10 ms frame-RMS traces.
- `round2_<file>_frames.npz` — per-file 10 ms / 50 ms frame-RMS series.
- `metrics_round2.json` — all numbers in this doc.
- `docs/measure_noise_round2.py` — the script that produced them.
- Round-1 files (`docs/noise-measurement.md`,
  `docs/noise-spectrograms/metrics*.json`, `*_frames.npz`,
  `*_spectrogram.png`) are untouched.

## 13. Bottom line, and the single best hypothesis for what to fix next

**Plainly: the hiss is not proportionally loud relative to speech
anymore — the in-speech SNR matches the reference in every band, and
the gap floor is quieter than the reference's. The speech is too
quiet: −30.5 LUFS, 6 dB below the reference and 25 dB below the old
file. It is the level, not the noise, that still needs fixing.**

Single best hypothesis for the next fix: **the pipeline needs an
output loudness-normalization stage (a calibrated gain plus peak
limiter, targeting ≈ −23 LUFS broadcast / −16 LUFS podcast)**.
Supporting numbers: fixed Turbo needs +5.5 dB to match the
reference's speech level and +14.5 dB to reach −16 LUFS, but +14.5 dB
drives the peak to 1.34 (clipping), so a plain gain is not viable —
only a limiter/normalizer closes the gap. At the normalized level the
floor sits at −61.3 dBFS (LF-dominated), so normalizing does not
re-expose the hiss; leaving the file at −30.5 LUFS does, because every
listener compensates with playback gain that lifts the floor 1:1.
Nano post-fix already sits at reference loudness (−24.5 LUFS), so the
Turbo/Nano level split (6 dB) also points at a missing calibration in
the Turbo path specifically, not at the vocoder.

Two follow-ups, in order: (1) the voiced-frame harmonicity deficit
(HNR 3.9 dB Turbo / 1.9 dB Nano vs 9.1 dB reference on voiced frames;
voiced fraction 0.70–0.77 vs 0.94) — the leading quality
investigation if anything still sounds noisy at matched volume;
isolate it the way round 1 isolated the mel bug (vocode the
reference's mel and compare harmonic structure: if the harmonics are
in the mel but lost in HiFT, the vocoder is the suspect; if they are
absent from the S3Gen mel already, the suspect is upstream). (2) The
deterministic 0.21 end-click (§11) — trim/fade the last ~10 samples
or fix the final iSTFT frame edge. What is **not** needed: any
denoiser, spectral gate, or low-pass — the floor is already below the
reference's, and gating would only risk the breathy voiced frames
that are the actual remaining quality gap.
