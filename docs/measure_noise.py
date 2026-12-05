#!/usr/bin/env python3
"""Noise measurement for chatterbox-rs generated audio.
Reads WAVs (24 kHz mono except ref_real.wav 16 kHz), computes per-file
frame stats, gap vs speech energy, spectral content, and spectrogram PNGs.
No new deps: numpy + matplotlib only.
"""
import json, math, os, wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.expanduser("~/workspace/chatterbox-rs")
FILES = {
    "synth_real":  "weights-turbo/synth_real.wav",
    "probe_real":  "weights-turbo/probe_real.wav",
    "probe_nano":  "weights-nano/probe_nano.wav",
    "probe_out":   "weights-turbo/probe_out.wav",
    "ref_real":    "weights-turbo/ref_real.wav",
}
OUTDIR = os.path.join(BASE, "docs", "noise-spectrograms")
os.makedirs(OUTDIR, exist_ok=True)

def load(path):
    with wave.open(path, "rb") as w:
        n, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr

def db(x):
    return 20 * np.log10(x + 1e-12)

def frame_stats(x, sr, win_ms):
    n = int(sr * win_ms / 1000)
    nf = len(x) // n
    fr = x[:nf * n].reshape(nf, n)
    rms = np.sqrt(np.mean(fr ** 2, axis=1))
    peak = np.max(np.abs(fr), axis=1)
    return rms, peak, n

def spectral(x, sr):
    """Per-frame FFT metrics (50 ms Hann frames, 50% overlap)."""
    win = int(sr * 0.05)
    hop = win // 2
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    frames = []
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start:start + win] * w
        mag = np.abs(np.fft.rfft(seg))
        p = mag ** 2
        frames.append(p)
    P = np.array(frames)  # (F, bins)
    tot = P.sum(axis=1) + 1e-30
    # band energies
    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return P[:, m].sum(axis=1) / tot
    # spectral flatness (geometric/arithmetic mean of power)
    geo = np.exp(np.mean(np.log(P + 1e-30), axis=1))
    arith = np.mean(P, axis=1) + 1e-30
    flat = geo / arith
    # 50/60 Hz hum: energy in 45-65 Hz band vs total, and peak bin in that band
    hum = band(45, 65)
    # spectral centroid
    cent = (P * freqs).sum(axis=1) / tot
    return dict(freqs=freqs, P=P, flat=flat, cent=cent,
                e_above8k=band(8000, sr / 2), e_above12k=band(12000, sr / 2),
                e_8k12k=band(8000, 12000), e_below300=band(0, 300),
                e_300_4k=band(300, 4000), e_4k_8k=band(4000, 8000),
                hum=hum, tot=tot)

def classify_gaps(rms10, sr):
    """Gap frames = lowest-energy stretches. Use threshold: frames with RMS
    below (max of 10th percentile and 0.02 absolute) are 'gap'; speech = RMS > 0.1.
    Also compute quietest-decile RMS directly."""
    q10 = np.quantile(rms10, 0.10)
    gap_mask = rms10 <= max(q10, 0.02)
    speech_mask = rms10 >= 0.10
    return gap_mask, speech_mask, q10

results = {}
for name, rel in FILES.items():
    path = os.path.join(BASE, rel)
    x, sr = load(path)
    dur = len(x) / sr
    rms_all = float(np.sqrt(np.mean(x ** 2)))
    peak_all = float(np.max(np.abs(x)))
    crest = peak_all / rms_all if rms_all > 0 else float("inf")
    rms10, peak10, _ = frame_stats(x, sr, 10)
    rms50, peak50, _ = frame_stats(x, sr, 50)
    # quiet-frame fractions at several thresholds
    qf = {}
    for thr in (0.005, 0.01, 0.02, 0.05, 0.1):
        qf[f"<{thr}"] = float(np.mean(rms10 < thr))
    qf["<0.02 (50ms)"] = float(np.mean(rms50 < 0.02))
    # percentiles of 10ms RMS
    pct = {f"p{p}": float(np.quantile(rms10, p / 100)) for p in (1, 5, 10, 25, 50, 75, 90, 99)}
    gap_mask, speech_mask, q10 = classify_gaps(rms10, sr)
    # RMS of gap / speech frames from frame energies
    gap_rms = float(np.sqrt(np.mean(rms10[gap_mask] ** 2))) if gap_mask.any() else float("nan")
    speech_rms = float(np.sqrt(np.mean(rms10[speech_mask] ** 2))) if speech_mask.any() else float("nan")
    quiet10_rms = float(np.sqrt(np.mean(np.sort(rms10)[:max(1, len(rms10) // 10)] ** 2)))
    # spectral
    sp = spectral(x, sr)
    # map 50ms-frame spectral arrays onto 10ms gap/speech masks by resampling
    n50 = len(sp["flat"])
    # 10ms frame index -> 50ms spectral frame index (hop 25ms -> each 10ms frame ~ index*0.4)
    idx10 = np.clip((np.arange(len(rms10)) * 0.01 / 0.025).astype(int), 0, n50 - 1)
    gap50 = gap_mask[idx10] if False else None
    # Use 50ms RMS to classify spectral frames directly (align: 50ms frame i covers 25ms-hop window starting i*25ms)
    rms50_full = frame_stats(x, sr, 50)[0]
    # spectral frame count vs 50ms frame count differ (overlap); align by time: spec frame i centre ~ (i*0.025+0.025)s
    spec_t = (np.arange(n50) * 0.025 + 0.025)
    rms50_t = (np.arange(len(rms50_full)) * 0.05 + 0.025)
    rms_at_spec = np.interp(spec_t, rms50_t, rms50_full)
    gap_spec = rms_at_spec <= max(np.quantile(rms_at_spec, 0.10), 0.02)
    speech_spec = rms_at_spec >= 0.10

    def agg(arr, mask, label):
        return float(np.mean(arr[mask])) if mask.any() else float("nan")
    spec = {
        "flat_all": float(np.mean(sp["flat"])),
        "flat_gap": agg(sp["flat"], gap_spec, "gap"),
        "flat_speech": agg(sp["flat"], speech_spec, "speech"),
        "cent_all": float(np.mean(sp["cent"])),
        "cent_gap": agg(sp["cent"], gap_spec, "gap"),
        "cent_speech": agg(sp["cent"], speech_spec, "speech"),
        "e>8k_all": float(np.mean(sp["e_above8k"])),
        "e>8k_gap": agg(sp["e_above8k"], gap_spec, "gap"),
        "e>8k_speech": agg(sp["e_above8k"], speech_spec, "speech"),
        "e>12k_all": float(np.mean(sp["e_above12k"])),
        "e>12k_gap": agg(sp["e_above12k"], gap_spec, "gap"),
        "e<300_all": float(np.mean(sp["e_below300"])),
        "hum45-65_all": float(np.mean(sp["hum"])),
        "hum45-65_gap": agg(sp["hum"], gap_spec, "gap"),
        "e300-4k_all": float(np.mean(sp["e_300_4k"])),
        "e4k-8k_all": float(np.mean(sp["e_4k_8k"])),
    }
    # 50/60 Hz line check: peak magnitude in 40-70 Hz vs median magnitude in 100-300 Hz, on gap frames
    def hum_ratio(mask):
        if not mask.any():
            return float("nan"), float("nan")
        Pmean = np.mean(sp["P"][mask], axis=0)
        f = sp["freqs"]
        hum_band = Pmean[(f >= 45) & (f <= 65)]
        ref_band = Pmean[(f >= 100) & (f <= 300)]
        return float(np.max(hum_band) / (np.median(ref_band) + 1e-30)), float(np.argmax((f >= 45) & (f <= 65)) and f[(f >= 45) & (f <= 65)][np.argmax(hum_band)])
    hr_gap, f_gap = hum_ratio(gap_spec)
    hr_all, f_all = hum_ratio(np.ones(n50, dtype=bool))
    spec["hum_peak_ratio_gap"] = hr_gap
    spec["hum_peak_freq_gap"] = f_gap
    spec["hum_peak_ratio_all"] = hr_all
    spec["hum_peak_freq_all"] = f_all

    # DC offset / clipping
    dc = float(np.mean(x))
    clip_frac = float(np.mean(np.abs(x) >= 0.999))
    # longest gap stretch (consecutive 10ms frames below 0.02)
    below = rms10 < 0.02
    longest, cur = 0, 0
    for b in below:
        cur = cur + 1 if b else 0
        longest = max(longest, cur)
    results[name] = dict(
        file=rel, sr=sr, dur_s=round(dur, 3), n_samples=len(x),
        rms=rms_all, peak=peak_all, crest=crest, dc_offset=dc,
        clip_frac_ge0999=clip_frac,
        rms10_pct=pct, quiet_frac=qf,
        gap_frames=int(gap_mask.sum()), speech_frames=int(speech_mask.sum()),
        n_frames10=len(rms10),
        gap_rms=gap_rms, speech_rms=speech_rms, quietest10_rms=quiet10_rms,
        gap_speech_db=float(db(speech_rms) - db(gap_rms)) if gap_rms > 0 else float("nan"),
        longest_quiet_stretch_ms=longest * 10,
        spec=spec,
    )
    # save per-frame series for the doc / later analysis
    np.savez(os.path.join(OUTDIR, f"{name}_frames.npz"),
             rms10=rms10, peak10=peak10, rms50=rms50, peak50=peak50,
             spec_flat=sp["flat"], spec_cent=sp["cent"],
             spec_e8k=sp["e_above8k"], spec_e12k=sp["e_above12k"], spec_hum=sp["hum"])
    # spectrogram PNG (log magnitude, dB, 0..sr/2)
    P = sp["P"]
    S = 10 * np.log10(P.T + 1e-12)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(S, aspect="auto", origin="lower",
                   extent=[0, dur, 0, sr / 2000],  # Nyquist = sr/2 Hz = sr/2000 kHz
                   vmin=np.percentile(S, 5), vmax=np.percentile(S, 99.5),
                   cmap="magma")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (kHz)")
    ax.set_title(f"{name} — log-magnitude spectrogram (sr={sr} Hz)")
    fig.colorbar(im, ax=ax, label="dB (rel)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"{name}_spectrogram.png"), dpi=120)
    plt.close(fig)
    # frame-RMS trace plot
    t10 = np.arange(len(rms10)) * 0.01
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(t10, db(rms10), lw=0.6)
    ax.axhline(db(0.02), color="r", ls="--", lw=0.8, label="RMS 0.02 (-34 dBFS)")
    ax.axhline(db(0.10), color="g", ls="--", lw=0.8, label="RMS 0.10 (-20 dBFS)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("10 ms frame RMS (dBFS)")
    ax.set_title(f"{name} — per-10ms frame RMS")
    ax.legend(fontsize=8); ax.set_ylim(-90, 5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"{name}_frame_rms.png"), dpi=120)
    plt.close(fig)
    print(f"{name}: sr={sr} dur={dur:.2f}s rms={rms_all:.4f} peak={peak_all:.4f} "
          f"gap_rms={gap_rms:.4f} speech_rms={speech_rms:.4f} q10={quiet10_rms:.4f} "
          f"flat_gap={spec['flat_gap']:.3f} e>8k_gap={spec['e>8k_gap']:.3f}")

with open(os.path.join(OUTDIR, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2)
print("saved metrics.json + PNGs in", OUTDIR)
