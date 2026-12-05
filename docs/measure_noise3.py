#!/usr/bin/env python3
"""Follow-up 2: absolute band power in gaps vs speech (is the HF floor
additive/constant during speech?), floor stationarity over time, tail shape."""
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
        n, sr = w.getnframes(), w.getframerate()
        raw = w.readframes(n)
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0, sr

def db(x): return 20 * np.log10(x + 1e-12)

BANDS = [(300, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000),
         (8000, 10000), (10000, 12000)]

for name, rel in FILES.items():
    x, sr = load(os.path.join(BASE, rel))
    win = int(sr * 0.05); hop = win // 2
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    P, t = [], []
    for s in range(0, len(x) - win + 1, hop):
        P.append(np.abs(np.fft.rfft(x[s:s + win] * w)) ** 2)
        t.append((s + win / 2) / sr)
    P = np.array(P); t = np.array(t)
    tot = P.sum(axis=1)
    # classify spec frames by total power percentile (level-normalized)
    lo = np.quantile(tot, 0.10); hi = np.quantile(tot, 0.75)
    gap = tot <= lo; speech = tot >= hi
    print(f"==== {name} (sr={sr})")
    print(f"  {'band':>12s} {'gap_abs_P':>12s} {'speech_abs_P':>13s} {'ratio_sp/gap':>11s} {'gap_share':>9s} {'sp_share':>9s}")
    for blo, bhi in BANDS:
        m = (freqs >= blo) & (freqs < bhi)
        if not m.any():
            print(f"  {blo}-{bhi:>5d}  n/a (above Nyquist)")
            continue
        gp = P[gap][:, m].sum(axis=1).mean()
        sp = P[speech][:, m].sum(axis=1).mean()
        print(f"  {blo}-{bhi:>5d}Hz {gp:12.3e} {sp:13.3e} {sp/gp:10.1f}x {gp/tot[gap].mean():8.3f} {sp/tot[speech].mean():8.3f}")
    # floor stationarity: gap-frame total power in thirds of the file
    thirds = []
    for a, b in [(0, 1/3), (1/3, 2/3), (2/3, 1)]:
        m = gap & (t >= a * t[-1]) & (t < b * t[-1])
        if m.any():
            thirds.append(float(np.sqrt(np.mean(tot[m]))))
        else:
            thirds.append(float("nan"))
    print(f"  gap-frame total-power RMS by third: {[f'{v:.5f}' for v in thirds]}")
    # tail: last 10 x 10ms frame RMS values, and first 10
    n10 = int(sr * 0.01)
    nf = len(x) // n10
    r10 = np.sqrt(np.mean(x[:nf*n10].reshape(nf, n10) ** 2, axis=1))
    print(f"  first 10 x10ms RMS: {[f'{v:.4f}' for v in r10[:10]]}")
    print(f"  last  10 x10ms RMS: {[f'{v:.4f}' for v in r10[-10:]]}")
    # where are the quietest frames? (time of bottom-decile frames)
    q = np.argsort(r10)[:len(r10)//10]
    print(f"  quietest-decile frame times: min {q.min()*0.01:.2f}s max {q.max()*0.01:.2f}s spread across file: {len(np.unique(q//32))} of {len(r10)//32} 320ms blocks contain one")
