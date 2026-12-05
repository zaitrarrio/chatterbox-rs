#!/usr/bin/env python3
"""Follow-up: level-normalized gap/speech comparison, gap spectrum shape,
leading/trailing silence floor, spectral slope of gap noise."""
import os, wave
import numpy as np

BASE = os.path.expanduser("~/workspace/chatterbox-rs")
FILES = {
    "synth_real": "weights-turbo/synth_real.wav",
    "probe_real": "weights-turbo/probe_real.wav",
    "probe_nano": "weights-nano/probe_nano.wav",
    "ref_real": "weights-turbo/ref_real.wav",
}

def load(path):
    with wave.open(path, "rb") as w:
        n, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr

def db(x): return 20 * np.log10(x + 1e-12)

def frames(x, sr, ms=10):
    n = int(sr * ms / 1000)
    nf = len(x) // n
    fr = x[:nf * n].reshape(nf, n)
    return np.sqrt(np.mean(fr ** 2, axis=1)), n

BANDS = [(0, 100), (100, 300), (300, 1000), (1000, 2000), (2000, 4000),
         (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000)]

def gap_spectrum(x, sr, gap_mask10):
    """Mean power spectrum over gap frames (50 ms Hann, 25 ms hop), in dB per band."""
    win = int(sr * 0.05); hop = win // 2
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    # spec frame i starts at i*hop; map to 10ms frame index of its centre
    P = []
    for s in range(0, len(x) - win + 1, hop):
        seg = x[s:s + win] * w
        P.append(np.abs(np.fft.rfft(seg)) ** 2)
    P = np.array(P)
    centre10 = np.clip(((np.arange(len(P)) * hop + win // 2) // int(sr * 0.01)).astype(int), 0, len(gap_mask10) - 1)
    gm = gap_mask10[centre10]
    Pg = P[gm]
    out = {}
    tot = Pg.sum(axis=1, keepdims=True) + 1e-30
    Pn = Pg / tot
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        out[f"{lo}-{hi}"] = float(np.mean(Pn[:, m].sum(axis=1))) if m.any() else float("nan")
    # spectral slope 1-8 kHz: fit log10(mean power) vs log10(freq)
    m = (freqs >= 1000) & (freqs <= 8000)
    Pm = Pg[:, m].mean(axis=0)
    f = freqs[m]
    slope = float(np.polyfit(np.log10(f), np.log10(Pm + 1e-30), 1)[0])
    out["slope_1-8k_dB_per_decade"] = slope * 10
    # mean gap power spectrum (raw, for shape): peak freq in gap spectrum
    out["gap_spec_peak_freq_Hz"] = float(freqs[np.argmax(Pg.mean(axis=0))])
    return out, float(np.sqrt(np.mean(Pg.sum(axis=1))))  # not used as RMS

print(f"{'file':12s} {'speechRMS':>9s} {'gapRMS(rel)':>11s} {'gap/speech':>10s} {'q10/speech':>10s} {'lead200ms':>9s} {'trail200ms':>10s}")
res = {}
for name, rel in FILES.items():
    x, sr = load(os.path.join(BASE, rel))
    r10, _ = frames(x, sr, 10)
    # percentile-based, level-normalized classes
    lo = np.quantile(r10, 0.10)
    hi = np.quantile(r10, 0.75)
    gap = r10 <= lo
    speech = r10 >= hi
    gap_rms = float(np.sqrt(np.mean(r10[gap] ** 2)))
    speech_rms = float(np.sqrt(np.mean(r10[speech] ** 2)))
    q10_rms = float(np.sqrt(np.mean(np.sort(r10)[:len(r10)//10] ** 2)))
    # leading / trailing 200 ms RMS (purest silence sample)
    n200 = int(sr * 0.2)
    lead = float(np.sqrt(np.mean(x[:n200] ** 2)))
    trail = float(np.sqrt(np.mean(x[-n200:] ** 2)))
    # also first/last 50 ms
    n50 = int(sr * 0.05)
    lead50 = float(np.sqrt(np.mean(x[:n50] ** 2)))
    trail50 = float(np.sqrt(np.mean(x[-n50:] ** 2)))
    # min sustained: lowest 50 ms frame RMS
    r50, _ = frames(x, sr, 50)
    min50 = float(np.min(r50))
    spec, _ = gap_spectrum(x, sr, gap)
    res[name] = dict(speech_rms=speech_rms, gap_rms=gap_rms,
                     gap_below_speech_db=float(db(speech_rms) - db(gap_rms)),
                     q10_below_speech_db=float(db(speech_rms) - db(q10_rms)),
                     lead200=lead, trail200=trail, lead50=lead50, trail50=trail50,
                     min50=min50, gap_bands=spec)
    print(f"{name:12s} {speech_rms:9.4f} {gap_rms:11.4f} {db(speech_rms)-db(gap_rms):9.1f}dB {db(speech_rms)-db(q10_rms):9.1f}dB {lead:9.4f} {trail:10.4f}")
    print(f"   lead50={lead50:.5f} trail50={trail50:.5f} min50ms={min50:.5f} "
          f"gap/speech={db(speech_rms)-db(gap_rms):.1f}dB q10/speech={db(speech_rms)-db(q10_rms):.1f}dB")
    print("   gap band shares:", {k: round(v, 3) for k, v in spec.items() if '-' in k})
    print(f"   gap slope 1-8k: {spec['slope_1-8k_dB_per_decade']:.1f} dB/decade, gap spec peak: {spec['gap_spec_peak_freq_Hz']:.0f} Hz")

# Level-normalized comparison: scale ref to synth speech level, compare absolute floors
s = res["synth_real"]["speech_rms"]; r = res["ref_real"]["speech_rms"]
scale = s / r
print(f"\nLevel-normalized: ref speech {r:.4f} -> scale x{scale:.2f} (+{db(scale):.1f} dB) to match synth speech {s:.4f}")
print(f"  ref gap RMS scaled: {res['ref_real']['gap_rms']*scale:.4f} vs synth gap {res['synth_real']['gap_rms']:.4f}")
print(f"  ref q10 (quietest decile, from metrics) scaled: {0.00030037917150758264*scale:.4f} vs synth 0.002958")
print(f"  ref lead200 scaled: {res['ref_real']['lead200']*scale:.4f} vs synth {res['synth_real']['lead200']:.4f}")
print(f"  ref trail200 scaled: {res['ref_real']['trail200']*scale:.4f} vs synth {res['synth_real']['trail200']:.4f}")
print(f"  ref min50ms scaled: {res['ref_real']['min50']*scale:.4f} vs synth {res['synth_real']['min50']:.4f}")
import json
json.dump(res, open(os.path.join(BASE, "docs/noise-spectrograms/metrics_followup.json"), "w"), indent=2)
