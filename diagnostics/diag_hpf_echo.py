"""Sensitivity analysis for NOIZEUS HPF (50 Hz), Echo (50 ms, 5%), and MUSDB18 FlippSample."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, cheby1, ellip, firwin, lfilter, sosfilt, sosfiltfilt, filtfilt

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
sys.path.insert(0, str(ROOT))
from fireflywm import audio as A, watermark as W

payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
cal_v2 = {r["file"]: float(r["alpha"]) for r in csv.DictReader((ROOT / "results/v2_firefly/calibration.csv").open()) if r["dataset"] == "noizeus"}
items = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] == "noizeus"]


def rc_highpass(x, rate, cutoff):
    rc = 1.0 / (2.0 * math.pi * cutoff)
    dt = 1.0 / rate
    a = rc / (rc + dt)
    # y[n] = a * (y[n-1] + x[n] - x[n-1])
    return lfilter([a, -a], [1.0, -a], x)


def hpf_variants(x, rate):
    out = {}
    # 1. Current: causal 2nd-order Butterworth 50 Hz
    sos2 = butter(2, 50, "highpass", fs=rate, output="sos")
    out["butter2_causal_50Hz"] = sosfilt(sos2, x)
    # 2. Zero-phase 2nd-order Butterworth 50 Hz (filtfilt -> effective 4th order, zero phase!)
    out["butter2_filtfilt_50Hz"] = sosfiltfilt(sos2, x)
    # 3. 1st-order Butterworth causal & filtfilt
    sos1 = butter(1, 50, "highpass", fs=rate, output="sos")
    out["butter1_causal_50Hz"] = sosfilt(sos1, x)
    out["butter1_filtfilt_50Hz"] = sosfiltfilt(sos1, x)
    # 4. 1st-order RC high-pass
    out["rc1_causal_50Hz"] = rc_highpass(x, rate, 50)
    # 5. Higher-order Butterworth causal (4th, 6th)
    out["butter4_causal_50Hz"] = sosfilt(butter(4, 50, "highpass", fs=rate, output="sos"), x)
    # 6. Linear-phase FIR (MATLAB highpass-like, zero-phase)
    taps = firwin(101, 50, pass_zero=False, fs=rate)
    out["fir101_filtfilt_50Hz"] = filtfilt(taps, [1.0], x)
    out["fir101_causal_50Hz"] = lfilter(taps, [1.0], x)
    # 7. Causal 2nd-order Butterworth at higher cutoffs (just in case)
    out["butter2_causal_100Hz"] = sosfilt(butter(2, 100, "highpass", fs=rate, output="sos"), x)
    out["butter2_causal_200Hz"] = sosfilt(butter(2, 200, "highpass", fs=rate, output="sos"), x)
    out["butter2_filtfilt_100Hz"] = sosfiltfilt(butter(2, 100, "highpass", fs=rate, output="sos"), x)
    return out


def echo_variants(x, rate):
    out = {}
    d = round(rate * 0.05)  # 400 samples at 8 kHz
    # 1. Current: FIR feedforward x[n] + 0.05 * x[n-d]
    y = x.copy(); y[d:] += 0.05 * x[:-d]
    out["fir_50ms_5pct"] = y
    # 2. Normalized FIR: (x[n] + 0.05 * x[n-d]) / 1.05
    out["fir_50ms_5pct_norm"] = y / 1.05
    # 3. IIR feedback echo: y[n] = x[n] + 0.05 * y[n-d]
    a_iir = np.zeros(d + 1); a_iir[0] = 1.0; a_iir[d] = -0.05
    out["iir_50ms_5pct"] = lfilter([1.0], a_iir, x)
    # 4. Stronger decay (50% = 0.5, in case "5%" was typo or 0.5 decay? Just check!)
    y50 = x.copy(); y50[d:] += 0.5 * x[:-d]
    out["fir_50ms_50pct"] = y50
    out["fir_50ms_50pct_norm"] = y50 / 1.5
    # 5. Circular / rolled echo
    out["circular_50ms_5pct"] = x + 0.05 * np.roll(x, d)
    # 6. Pre-delay (shift signal by d? No, echo adds delayed copy; what if padded then truncated from end vs start?)
    y_pad = np.concatenate([x, np.zeros(d)])
    y_pad[d:] += 0.05 * x
    out["fir_50ms_5pct_tailcut"] = y_pad[:len(x)]  # identical to #1
    # 7. What if 0.5 s vs 0.05 s or 50 ms with 20% decay?
    y20 = x.copy(); y20[d:] += 0.2 * x[:-d]
    out["fir_50ms_20pct"] = y20
    # 8. What if delay is 50 samples instead of 50 ms?
    y50s = x.copy(); y50s[50:] += 0.05 * x[:-50]
    out["fir_50samples_5pct"] = y50s
    return out


for mode in ("firefly_v2", "snr21"):
    print(f"\n================ NOIZEUS MODE: {mode} ================")
    res_hpf = defaultdict(lambda: defaultdict(list))
    res_echo = defaultdict(lambda: defaultdict(list))
    for item in items:
        rate = int(item["rate_hz"])
        cover = A.read_channel(ROOT / item["file"], int(item["stream"]))
        plan = W.prepare(cover, rate, "speech", payload)
        if mode == "firefly_v2":
            alpha = cal_v2[item["file"]]
        else:
            ce, de = W.power(plan.samples), W.power(plan.delta.ravel())
            alpha = min(0.1, math.sqrt(ce / (de * 10 ** (21.0 / 10))))
        marked, key = W.embed(plan, alpha)
        for name, att in hpf_variants(marked, rate).items():
            offs, win = W.frame_offsets(att, rate, "speech")
            r_res = W.detect(att, key, offs, win, "block")
            r_sto = W.detect(att, key, key.offsets, win, "block")
            res_hpf[name]["ber_sto"].append(W.ber(payload, r_sto.payload) * 100)
            res_hpf[name]["ber_res"].append(W.ber(payload, r_res.payload) * 100)
            res_hpf[name]["snr_cov"].append(W.snr(cover, att))
            res_hpf[name]["snr_mkd"].append(W.snr(marked, att))
            res_hpf[name]["matched"].append(r_res.matched_slots)
        for name, att in echo_variants(marked, rate).items():
            offs, win = W.frame_offsets(att, rate, "speech")
            r_res = W.detect(att, key, offs, win, "block")
            r_sto = W.detect(att, key, key.offsets, win, "block")
            res_echo[name]["ber_sto"].append(W.ber(payload, r_sto.payload) * 100)
            res_echo[name]["ber_res"].append(W.ber(payload, r_res.payload) * 100)
            res_echo[name]["snr_cov"].append(W.snr(cover, att))
            res_echo[name]["matched"].append(r_res.matched_slots)

    print("\n--- HPF Variants (Paper Table 3 SNR=20.55 dB, Table 4 BER=0.40 ± 2.19%) ---")
    print(f"{'Variant':26s} {'SNR(cov)':>9s} {'SNR(mkd)':>9s} {'BER_sto%':>9s} {'BER_res%':>10s} {'SD_res%':>8s} {'Match/43':>8s}")
    for name, d in res_hpf.items():
        print(f"{name:26s} {np.mean(d['snr_cov']):9.2f} {np.mean(d['snr_mkd']):9.2f} "
              f"{np.mean(d['ber_sto']):9.2f} {np.mean(d['ber_res']):10.2f} {np.std(d['ber_res'], ddof=1):8.2f} {np.mean(d['matched']):8.1f}")

    print("\n--- Echo Variants (Paper Table 4 BER=0.84 ± 3.22%) ---")
    print(f"{'Variant':26s} {'SNR(cov)':>9s} {'BER_sto%':>9s} {'BER_res%':>10s} {'SD_res%':>8s} {'Match/43':>8s}")
    for name, d in res_echo.items():
        print(f"{name:26s} {np.mean(d['snr_cov']):9.2f} "
              f"{np.mean(d['ber_sto']):9.2f} {np.mean(d['ber_res']):10.2f} {np.std(d['ber_res'], ddof=1):8.2f} {np.mean(d['matched']):8.1f}")
