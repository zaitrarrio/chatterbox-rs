#!/usr/bin/env python3
"""Round-3 noise measurement for chatterbox-rs (post frontend/phase/click fixes).

Extends docs/measure_noise{,2,3}.py with the round-2 questions:
  * HNR per voiced frame (autocorrelation-based)
  * spectral flatness / centroid / band shares / 1-8 kHz slope INSIDE speech
    frames (not just gaps), and per-band in-speech SNR (speech power /
    gap power per band -- the additive-noise test)
  * loudness (BS.1770 K-weighted integrated / momentary / short-term),
    crest, and the gain question: how much gain is needed to hear the
    speech at normal volume, and how far does that lift the hiss?
Files measured (all verified by sha256/size/mtime before running):
  fixed_turbo  weights-turbo/synth_real.wav            (round 3, post frontend/phase/click fixes)
  r2_turbo     weights-turbo/synth_real_r2.wav         (round 2, pre-round-3-fixes copy)
  nano_fixed   weights-nano/probe_nano.wav             (round 3)
  r2_nano      weights-nano/probe_nano_r2.wav          (round 2 copy)
  ref_real     weights-turbo/ref_real.wav               (LibriVox, 16 kHz)
  sine_probe   weights-turbo/probe_out.wav              (Dec 2, NOT re-run post-fix)
"""
import json, math, os, wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter

BASE = os.path.expanduser("~/workspace/chatterbox-rs")
FILES = {
    "fixed_turbo": "weights-turbo/synth_real.wav",
    "r2_turbo":    "weights-turbo/synth_real_r2.wav",
    "nano_fixed":  "weights-nano/probe_nano.wav",
    "r2_nano":     "weights-nano/probe_nano_r2.wav",
    "ref_real":    "weights-turbo/ref_real.wav",
    "sine_probe":  "weights-turbo/probe_out.wav",
}
OUTDIR = os.path.join(BASE, "docs", "noise-spectrograms")
os.makedirs(OUTDIR, exist_ok=True)

def load(path):
    with wave.open(path, "rb") as w:
        n, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr

def db(x): return 20 * np.log10(x + 1e-12)
def db10(x): return 10 * np.log10(x + 1e-30)

def frame_rms(x, sr, ms):
    n = int(sr * ms / 1000)
    nf = len(x) // n
    fr = x[:nf * n].reshape(nf, n)
    return np.sqrt(np.mean(fr ** 2, axis=1))

def spectra(x, sr):
    """50 ms Hann frames, 25 ms hop. Returns freqs, P (frames x bins)."""
    win = int(sr * 0.05); hop = win // 2
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    P = []
    for s in range(0, len(x) - win + 1, hop):
        P.append(np.abs(np.fft.rfft(x[s:s + win] * w)) ** 2)
    return freqs, np.array(P)

BANDS = [(0, 100), (100, 300), (300, 1000), (1000, 2000), (2000, 4000),
         (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000)]

def band_shares(freqs, Pmean, Pframes=None):
    """Band shares of a mean power spectrum (share-of-mean). If Pframes is
    given, also return mean-of-per-frame-shares (round-1 convention:
    each frame normalized by its own total, then averaged -- robust when
    one frame dominates total power)."""
    tot = Pmean.sum() + 1e-30
    out = {}
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        out[f"{lo}-{hi}"] = float(Pmean[m].sum() / tot) if m.any() else float("nan")
    def gt(thr):
        return float(sum(v for k, v in out.items()
                         if k.split("-")[0].isdigit() and int(k.split("-")[0]) >= thr
                         and not np.isnan(v)))
    out[">4k"] = gt(4000)
    out[">8k"] = gt(8000)
    if Pframes is not None:
        tot_f = Pframes.sum(axis=1, keepdims=True) + 1e-30
        Pn = Pframes / tot_f
        mos = {}
        for lo, hi in BANDS:
            m = (freqs >= lo) & (freqs < hi)
            mos[f"{lo}-{hi}"] = float(np.mean(Pn[:, m].sum(axis=1))) if m.any() else float("nan")
        mos[">4k"] = float(sum(v for k, v in mos.items()
                               if k.split("-")[0].isdigit() and int(k.split("-")[0]) >= 4000
                               and not np.isnan(v)))
        mos[">8k"] = float(sum(v for k, v in mos.items()
                               if k.split("-")[0].isdigit() and int(k.split("-")[0]) >= 8000
                               and not np.isnan(v)))
        return out, mos
    return out

def spec_shape(freqs, Pmean):
    """Flatness, centroid, 1-8 kHz slope of a mean power spectrum."""
    tot = Pmean.sum() + 1e-30
    flat = float(np.exp(np.mean(np.log(Pmean + 1e-30))) / (np.mean(Pmean) + 1e-30))
    cent = float((Pmean * freqs).sum() / tot)
    m = (freqs >= 1000) & (freqs <= 8000)
    slope = float(np.polyfit(np.log10(freqs[m]),
                             np.log10(Pmean[m] + 1e-30), 1)[0]) * 10
    return flat, cent, slope

def hnr_frames(x, sr, mask50):
    """Autocorrelation HNR per 50 ms frame, Hann-windowed (the unwindowed
    variant underestimates periodicity). mask50 selects frames to test
    (speech frames). f0 search 50-400 Hz. Returns list of (r, hnr, f0)."""
    win = int(sr * 0.05)
    hop = win // 2
    w = np.hanning(win)
    lo_lag = max(2, int(sr / 400)); hi_lag = int(sr / 50)
    out = []
    idx = 0
    for s in range(0, len(x) - win + 1, hop):
        if idx < len(mask50) and mask50[idx]:
            seg = x[s:s + win].astype(np.float64)
            seg = (seg - seg.mean()) * w
            nfft = 1 << int(np.ceil(np.log2(2 * win)))
            ac = np.fft.irfft(np.abs(np.fft.rfft(seg, nfft)) ** 2)[:hi_lag + 1]
            r0 = ac[0] + 1e-30
            r = ac[lo_lag:hi_lag + 1] / r0
            k = int(np.argmax(r))
            rpk = float(np.clip(r[k], 0.01, 0.999))
            out.append((rpk, float(10 * np.log10(rpk / (1 - rpk))),
                        float(sr / (lo_lag + k))))
        idx += 1
    return out

def k_weighted_loudness(x, sr):
    """BS.1770-4 K-weighting (mono) + gated integrated loudness, plus
    max momentary (400 ms) and max short-term (3 s). No scipy dependency
    beyond lfilter. Returns dict."""
    # Stage 1: high shelf
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585])
    # Stage 2: high-pass
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621])
    y = lfilter(b2, a2, lfilter(b1, a1, x))
    # 400 ms blocks, 75% overlap (100 ms hop)
    blk = int(sr * 0.4); hop = int(sr * 0.1)
    ms = []
    for s in range(0, len(y) - blk + 1, hop):
        ms.append(np.mean(y[s:s + blk] ** 2))
    ms = np.array(ms)
    if len(ms) == 0:
        return dict(integrated_lufs=float("nan"), max_momentary_lufs=float("nan"),
                    max_shortterm_lufs=float("nan"), lra_db=float("nan"))
    def lufs(m):
        return -0.691 + 10 * np.log10(m + 1e-30)
    z = lufs(ms)
    # absolute gate -70 LUFS, then relative gate -10 LU below ungated mean
    keep = z > -70
    if keep.any():
        ungated = -0.691 + 10 * np.log10(np.mean(ms[keep]) + 1e-30)
        keep2 = keep & (z > ungated - 10)
        integ = -0.691 + 10 * np.log10(np.mean(ms[keep2]) + 1e-30) if keep2.any() else ungated
    else:
        integ = float("nan")
    # short-term: 3 s blocks, 1 s hop (mean of momentary mean-squares)
    sblk = int(sr * 3.0); shop = int(sr * 1.0)
    st = []
    for s in range(0, len(y) - sblk + 1, shop):
        st.append(np.mean(y[s:s + sblk] ** 2))
    st = np.array(st)
    lra = float(np.percentile(lufs(st), 95) - np.percentile(lufs(st), 10)) if len(st) >= 2 else float("nan")
    return dict(integrated_lufs=float(integ), max_momentary_lufs=float(np.max(z)),
                max_shortterm_lufs=float(np.max(lufs(st))) if len(st) else float("nan"),
                lra_db=lra)

results = {}
mean_spectra = {}  # name -> (freqs, speech_mean_P, gap_mean_P)
pure_tail_P = {}   # name -> (freqs, pure-tail mean P)
for name, rel in FILES.items():
    path = os.path.join(BASE, rel)
    x, sr = load(path)
    dur = len(x) / sr
    rms_all = float(np.sqrt(np.mean(x ** 2)))
    peak_all = float(np.max(np.abs(x)))
    crest = peak_all / rms_all
    r10 = frame_rms(x, sr, 10)
    r50 = frame_rms(x, sr, 50)
    pct10 = {f"p{p}": float(np.quantile(r10, p / 100)) for p in (1, 5, 10, 25, 50, 75, 90, 99)}
    pct50 = {f"p{p}": float(np.quantile(r50, p / 100)) for p in (1, 5, 10, 25, 50, 75, 90, 99)}
    # Level-normalized classes (same as round 1 followup): gap = bottom
    # decile, speech = top quartile of 10 ms RMS.
    gap10 = r10 <= np.quantile(r10, 0.10)
    speech10 = r10 >= np.quantile(r10, 0.75)
    gap_rms = float(np.sqrt(np.mean(r10[gap10] ** 2)))
    speech_rms = float(np.sqrt(np.mean(r10[speech10] ** 2)))
    q10_rms = float(np.sqrt(np.mean(np.sort(r10)[:len(r10) // 10] ** 2)))
    snr_norm_db = float(db(speech_rms) - db(gap_rms))
    # Peak-relative speech definition: frames within 20 dB of the loudest
    # 10 ms frame (RMS >= 0.1 * max frame RMS).
    peak_rel = r10 >= 0.1 * np.max(r10)
    speech_pr_rms = float(np.sqrt(np.mean(r10[peak_rel] ** 2))) if peak_rel.any() else float("nan")
    snr_peakrel_db = float(db(speech_pr_rms) - db(gap_rms))
    # Spectra, classified by 50 ms RMS percentiles (gap bottom decile,
    # speech top quartile) aligned to spec-frame centres.
    freqs, P = spectra(x, sr)
    spec_t = (np.arange(len(P)) * 0.025 + 0.025)
    r50_t = (np.arange(len(r50)) * 0.05 + 0.025)
    rms_at_spec = np.interp(spec_t, r50_t, r50)
    gap_sp = rms_at_spec <= np.quantile(rms_at_spec, 0.10)
    speech_sp = rms_at_spec >= np.quantile(rms_at_spec, 0.75)
    Pg = P[gap_sp].mean(axis=0); Ps = P[speech_sp].mean(axis=0)
    mean_spectra[name] = (freqs, Ps, Pg)
    flat_g, cent_g, slope_g = spec_shape(freqs, Pg)
    flat_s, cent_s, slope_s = spec_shape(freqs, Ps)
    # Mean-of-per-frame flatness/centroid (robust to one loud frame
    # dominating the mean spectrum -- see doc section 3).
    def mos_flat_cent(Pf):
        geo = np.exp(np.mean(np.log(Pf + 1e-30), axis=1))
        fl = geo / (np.mean(Pf, axis=1) + 1e-30)
        ce = (Pf * freqs).sum(axis=1) / (Pf.sum(axis=1) + 1e-30)
        return float(np.mean(fl)), float(np.mean(ce))
    flat_g_mos, cent_g_mos = mos_flat_cent(P[gap_sp])
    flat_s_mos, cent_s_mos = mos_flat_cent(P[speech_sp])
    # Band shares: mean-of-per-frame-shares is the PRIMARY (round-1
    # convention); share-of-mean is kept for reference. They diverge when
    # one gap frame dominates total power (see doc §3).
    bands_g, bands_g_mos = band_shares(freqs, Pg, P[gap_sp])
    bands_s, bands_s_mos = band_shares(freqs, Ps, P[speech_sp])
    # Per-band in-speech SNR vs the bottom-decile gap set (round-1 style).
    band_snr = {}
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            band_snr[f"{lo}-{hi}"] = float("nan"); continue
        gp = float(Pg[m].sum()); sp = float(Ps[m].sum())
        band_snr[f"{lo}-{hi}"] = float(db10(sp / (gp + 1e-30)))
    # PURE-TAIL floor: spec frames whose own (unwindowed) 50 ms RMS is
    # < 0.001 -- windows that are silent over their whole length, not just
    # centred on a quiet 10 ms slice. This is the cleanest floor estimate;
    # the bottom-decile gap set can include decaying fricatives (/s/),
    # which inflates HF gap power. Files with no such frame (old files:
    # floor never drops that low) report n/a.
    win50 = int(sr * 0.05); hop50 = win50 // 2
    own_rms = np.array([np.sqrt(np.mean(x[s:s + win50] ** 2))
                        for s in range(0, len(x) - win50 + 1, hop50)])
    pure = own_rms < 0.001
    if pure.sum() >= 3:
        Ppure = P[pure].mean(axis=0)
        pure_tail_P[name] = (freqs, Ppure)
        flat_p, cent_p, slope_p = spec_shape(freqs, Ppure)
        flat_p_mos, cent_p_mos = mos_flat_cent(P[pure])
        _, bands_p_mos = band_shares(freqs, Ppure, P[pure])
        pure_rms = float(np.sqrt(np.mean(own_rms[pure] ** 2)))
        band_snr_pure = {}
        for lo, hi in BANDS:
            m = (freqs >= lo) & (freqs < hi)
            if not m.any():
                band_snr_pure[f"{lo}-{hi}"] = float("nan"); continue
            band_snr_pure[f"{lo}-{hi}"] = float(db10(float(Ps[m].sum()) / (float(Ppure[m].sum()) + 1e-30)))
        pure_tail = dict(n_frames=int(pure.sum()), rms=pure_rms,
                         rms_dbfs=float(db(pure_rms)), flat=flat_p, cent_hz=cent_p,
                         flat_mos=flat_p_mos, cent_mos_hz=cent_p_mos,
                         slope_1_8k=slope_p, bands_mos=bands_p_mos,
                         band_snr_db=band_snr_pure)
    else:
        pure_tail = dict(n_frames=int(pure.sum()), rms=float("nan"),
                         rms_dbfs=float("nan"), flat=float("nan"), cent_hz=float("nan"),
                         slope_1_8k=float("nan"), bands_mos={},
                         band_snr_db={})
    # HNR on speech frames (50 ms frames, top-quartile energy)
    h = hnr_frames(x, sr, speech_sp)
    rvals = np.array([a for a, _, _ in h]); hvals = np.array([b for _, b, _ in h])
    f0vals = np.array([c for _, _, c in h])
    voiced = rvals > 0.5
    hnr = dict(n_speech_frames=int(len(h)), voiced_frac=float(np.mean(voiced)) if len(h) else float("nan"),
               median_r=float(np.median(rvals)) if len(h) else float("nan"),
               median_hnr_db=float(np.median(hvals)) if len(h) else float("nan"),
               p10_hnr_db=float(np.quantile(hvals, 0.10)) if len(h) else float("nan"),
               p90_hnr_db=float(np.quantile(hvals, 0.90)) if len(h) else float("nan"),
               median_hnr_voiced_db=float(np.median(hvals[voiced])) if voiced.any() else float("nan"),
               median_f0_voiced_hz=float(np.median(f0vals[voiced])) if voiced.any() else float("nan"),
               f0_voiced_p10_hz=float(np.quantile(f0vals[voiced], 0.10)) if voiced.any() else float("nan"),
               f0_voiced_p90_hz=float(np.quantile(f0vals[voiced], 0.90)) if voiced.any() else float("nan"))
    # End-click fingerprint: max |sample| in the last/first 32 samples, peak
    # excluding the last 32, and the literal last-16 sample values (LSB).
    # A content-independent end transient shows up identically in unrelated files.
    end_click = dict(max_abs_last32=float(np.max(np.abs(x[-32:]))),
                     max_abs_first32=float(np.max(np.abs(x[:32]))),
                     peak_excl_last32=float(np.max(np.abs(x[:-32]))),
                     last16_lsb=[int(v) for v in np.round(x[-16:] * 32768)])
    # Loudness
    loud = k_weighted_loudness(x, sr)
    # Gain analysis: gain to match ref speech RMS is computed later in the
    # cross-file section; here store per-file gain to -16 and -23 LUFS.
    gain_to_m16 = -16.0 - loud["integrated_lufs"]
    gain_to_m23 = -23.0 - loud["integrated_lufs"]
    peak_after_m16 = peak_all * 10 ** (gain_to_m16 / 20)
    gap_after_m16_db = db(gap_rms) + gain_to_m16
    gap_after_m23_db = db(gap_rms) + gain_to_m23
    # Leading/trailing floor, min 50 ms frame, first/last 10 frames
    n200 = int(sr * 0.2)
    lead200 = float(np.sqrt(np.mean(x[:n200] ** 2)))
    trail200 = float(np.sqrt(np.mean(x[-n200:] ** 2)))
    first10 = [float(v) for v in r10[:10]]
    last10 = [float(v) for v in r10[-10:]]
    # Gap-band absolute level 2-5 kHz (hearing-sensitive hiss band):
    # equivalent RMS of gap power in 2-5 kHz, relative to full-scale.
    # P is sum of squared magnitudes over the window; convert per-band
    # power to an RMS by comparing with total power and overall RMS.
    tot_g = float(Pg.sum())
    def band_rms(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        share = float(Pg[m].sum() / (tot_g + 1e-30))
        return float(gap_rms * np.sqrt(share))  # approx: gap RMS * sqrt(share)
    hiss_2_5k_rms = band_rms(2000, 5000)
    results[name] = dict(
        file=rel, sr=sr, dur_s=round(dur, 3), n_samples=len(x),
        rms=rms_all, rms_dbfs=float(db(rms_all)), peak=peak_all,
        peak_dbfs=float(db(peak_all)), crest=crest,
        dc_offset=float(np.mean(x)), clip_frac=float(np.mean(np.abs(x) >= 0.999)),
        rms10_pct=pct10, rms50_pct=pct50,
        gap_rms_norm=gap_rms, gap_dbfs=float(db(gap_rms)),
        speech_rms_norm=speech_rms, speech_dbfs=float(db(speech_rms)),
        snr_norm_db=snr_norm_db, quietest10_rms=q10_rms,
        quietest10_dbfs=float(db(q10_rms)),
        speech_peakrel_rms=speech_pr_rms, snr_peakrel_db=snr_peakrel_db,
        n_gap_frames10=int(gap10.sum()), n_speech_frames10=int(speech10.sum()),
        n_frames10=len(r10),
        spec_gap=dict(flat=flat_g, cent_hz=cent_g, slope_1_8k=slope_g,
                      flat_mos=flat_g_mos, cent_mos_hz=cent_g_mos,
                      bands=bands_g_mos, bands_share_of_mean=bands_g),
        spec_speech=dict(flat=flat_s, cent_hz=cent_s, slope_1_8k=slope_s,
                         flat_mos=flat_s_mos, cent_mos_hz=cent_s_mos,
                         bands=bands_s_mos, bands_share_of_mean=bands_s),
        band_snr_db=band_snr,
        pure_tail=pure_tail,
        end_click=end_click,
        hnr=hnr, loudness=loud,
        gain_to_minus16_lufs_db=float(gain_to_m16),
        gain_to_minus23_lufs_db=float(gain_to_m23),
        peak_after_gain_to_m16=float(peak_after_m16),
        gap_dbfs_after_gain_to_m16=float(gap_after_m16_db),
        gap_dbfs_after_gain_to_m23=float(gap_after_m23_db),
        lead200_rms=lead200, trail200_rms=trail200,
        min50_rms=float(np.min(r50)),
        first10_rms=first10, last10_rms=last10,
        hiss_2_5k_gap_rms=hiss_2_5k_rms, hiss_2_5k_gap_dbfs=float(db(hiss_2_5k_rms)),
        quiet_frac_lt002=float(np.mean(r10 < 0.02)),
        quiet_frac_lt001=float(np.mean(r10 < 0.01)),
    )
    np.savez(os.path.join(OUTDIR, f"round3_{name}_frames.npz"),
             rms10=r10, rms50=r50)
    print(f"{name:12s} rms={rms_all:.4f} ({db(rms_all):.1f} dBFS) peak={peak_all:.4f} "
          f"crest={crest:.2f} gap={gap_rms:.5f} ({db(gap_rms):.1f} dBFS) "
          f"speech={speech_rms:.4f} SNR={snr_norm_db:.1f} dB "
          f"HNRmed={hnr['median_hnr_db']:.1f} dB LUFS={loud['integrated_lufs']:.1f}")

# Cross-file: gain to match ref speech level, and what it does to the floor.
ref = results["ref_real"]
for name in ("fixed_turbo", "r2_turbo", "nano_fixed", "r2_nano"):
    r = results[name]
    g = float(db(ref["speech_rms_norm"]) - db(r["speech_rms_norm"]))
    r["gain_to_match_ref_speech_db"] = g
    r["gap_dbfs_after_gain_to_match_ref"] = float(db(r["gap_rms_norm"]) + g)
    r["peak_after_gain_to_match_ref"] = float(r["peak"] * 10 ** (g / 20))
    r["hiss_2_5k_dbfs_after_gain_to_match_ref"] = float(db(r["hiss_2_5k_gap_rms"]) + g)
    print(f"{name}: gain to match ref speech {g:+.1f} dB -> gap {r['gap_dbfs_after_gain_to_match_ref']:.1f} dBFS, "
          f"peak {r['peak_after_gain_to_match_ref']:.3f}, hiss 2-5k {r['hiss_2_5k_dbfs_after_gain_to_match_ref']:.1f} dBFS")

with open(os.path.join(OUTDIR, "metrics_round3.json"), "w") as f:
    json.dump(results, f, indent=2)

# ---- Plots (round3_*) ----
# 1. Mean speech and gap spectra, absolute dB (per-bin mean power, same
#    window/FFT scaling for all files, so levels are comparable; ref is
#    16 kHz so its bins stop at 8 kHz).
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
order = ["fixed_turbo", "r2_turbo", "nano_fixed", "r2_nano", "ref_real"]
for ax, key, title in ((axes[0], 1, "mean SPEECH-frame spectrum (top-quartile 50 ms frames)"),
                       (axes[1], 2, "mean GAP-frame spectrum (bottom-decile 50 ms frames)")):
    for name in order:
        freqs, Ps, Pg = mean_spectra[name]
        P = Ps if key == 1 else Pg
        # scale to dBFS/Hz-ish: power per bin, normalised by window sum
        ax.plot(freqs / 1000, db10(P / (len(P) and 1) + 1e-30) - 0,
                lw=1.1, label=name)
    ax.set_ylabel("mean bin power (dB, rel)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
axes[1].set_xlabel("frequency (kHz)")
axes[1].set_xlim(0, 12)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "round3_speech_gap_spectra.png"), dpi=120)
plt.close(fig)

# 1b. Pure-tail floor spectra (only windows silent over their whole 50 ms).
fig, ax = plt.subplots(figsize=(12, 4.5))
for name in ["fixed_turbo", "nano_fixed", "ref_real"]:
    if name in pure_tail_P:
        freqs, Pp = pure_tail_P[name]
        ax.plot(freqs / 1000, db10(Pp + 1e-30), lw=1.1, label=name)
ax.set_xlabel("frequency (kHz)")
ax.set_ylabel("mean bin power (dB, rel)")
ax.set_title("Pure-tail floor spectrum (50 ms windows with own RMS < 0.001)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.25)
ax.set_xlim(0, 12)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "round3_puretail_spectra.png"), dpi=120)
plt.close(fig)

# 2. Per-band in-speech SNR bars vs the PURE-TAIL floor (fixed files) and
#    vs the bottom-decile gap (old files / ref, which have no pure-tail
#    frames). This is the additive-noise test: low HF values = hiss
#    audible during speech.
bands = [f"{lo}-{hi}" for lo, hi in BANDS if hi <= 12000]
fig, ax = plt.subplots(figsize=(12, 4.5))
xpos = np.arange(len(bands)); wdt = 0.18
for i, name in enumerate(["fixed_turbo", "r2_turbo", "nano_fixed", "ref_real"]):
    src = results[name]["pure_tail"]["band_snr_db"] or results[name]["band_snr_db"]
    vals = [src.get(b, np.nan) for b in bands]
    ax.bar(xpos + (i - 1.5) * wdt, vals, wdt, label=name)
ax.set_xticks(xpos); ax.set_xticklabels([b + " Hz" for b in bands], fontsize=8)
ax.set_ylabel("speech / floor power per band (dB)")
ax.set_title("In-speech SNR per band (floor = pure-tail silence where available)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "round3_band_snr.png"), dpi=120)
plt.close(fig)

# 3. Median HNR per file (+ p10/p90 whiskers)
fig, ax = plt.subplots(figsize=(9, 4))
names = ["fixed_turbo", "r2_turbo", "nano_fixed", "r2_nano", "ref_real", "sine_probe"]
med = [results[n]["hnr"]["median_hnr_db"] for n in names]
p10 = [results[n]["hnr"]["p10_hnr_db"] for n in names]
p90 = [results[n]["hnr"]["p90_hnr_db"] for n in names]
ax.errorbar(range(len(names)), med,
            yerr=[np.array(med) - np.array(p10), np.array(p90) - np.array(med)],
            fmt="o", capsize=5)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("HNR per speech frame (dB)")
ax.set_title("Autocorrelation HNR, speech frames (median, p10-p90)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "round3_hnr.png"), dpi=120)
plt.close(fig)

# 4. Frame-RMS traces + spectrograms (round3_ prefix, same style as round 1)
for name, rel in FILES.items():
    x, sr = load(os.path.join(BASE, rel))
    dur = len(x) / sr
    r10 = frame_rms(x, sr, 10)
    t10 = np.arange(len(r10)) * 0.01
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(t10, db(r10), lw=0.6)
    ax.axhline(db(0.02), color="r", ls="--", lw=0.8, label="RMS 0.02 (-34 dBFS)")
    ax.axhline(db(0.10), color="g", ls="--", lw=0.8, label="RMS 0.10 (-20 dBFS)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("10 ms frame RMS (dBFS)")
    ax.set_title(f"{name} — per-10ms frame RMS (round 2)")
    ax.legend(fontsize=8); ax.set_ylim(-90, 5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"round3_{name}_frame_rms.png"), dpi=120)
    plt.close(fig)
    freqs, P = spectra(x, sr)
    S = 10 * np.log10(P.T + 1e-12)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(S, aspect="auto", origin="lower",
                   extent=[0, dur, 0, sr / 2000],
                   vmin=np.percentile(S, 5), vmax=np.percentile(S, 99.5), cmap="magma")
    ax.set_xlabel("time (s)"); ax.set_ylabel("frequency (kHz)")
    ax.set_title(f"{name} — log-magnitude spectrogram, round 2 (sr={sr} Hz)")
    fig.colorbar(im, ax=ax, label="dB (rel)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"round3_{name}_spectrogram.png"), dpi=120)
    plt.close(fig)

print("saved metrics_round3.json + round3_* PNGs in", OUTDIR)
