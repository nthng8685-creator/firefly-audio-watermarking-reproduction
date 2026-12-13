"""Check literal Section 3.1.1 Firefly objective: SNR computed AFTER attacks instead of on clean marked audio."""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev
import numpy as np

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
sys.path.insert(0, str(ROOT))
from fireflywm import audio as A, watermark as W

payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
items = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] == "noizeus"]

# Test on all 30 NOIZEUS recordings across both stored and reselect selection modes,
# using post-attack SNR(cover, attacked) in Eq. 13 (literal wording of Section 3.1.1).
# Calibration channel: AWGN 20 dB + HPF 50 Hz + Requantization + Jitter + Echo 50 ms
# (and also single-attack AWGN 20 dB alone to isolate the effect of post-attack SNR).
for label, selection, attacks in [
    ("post_attack_snr_awgn20_stored", "stored", ("I",)),
    ("post_attack_snr_awgn20_reselect", "reselect", ("I",)),
    ("post_attack_snr_multi_reselect", "reselect", ("I", "C", "B", "L", "M")),
]:
    alphas, clean_snrs, att_snrs = [], [], []
    for idx, item in enumerate(items):
        rate = int(item["rate_hz"])
        cover = A.read_channel(ROOT / item["file"], int(item["stream"]))
        plan = W.prepare(cover, rate, "speech", payload)
        sseq = np.random.SeedSequence([37032, idx])
        ff_seed, fit_seed = map(int, sseq.generate_state(2))
        noise = A.standard_noise(cover, np.random.default_rng(fit_seed))

        def make_channels():
            ch = []
            for k, code in enumerate(attacks):
                seed = int(np.random.SeedSequence([fit_seed, k + 1]).generate_state(1)[0])
                if code == "I":
                    def fn(alpha, _n=noise):
                        marked = cover.copy()
                        marked[plan.indices] += alpha * plan.delta
                        return A.awgn(marked, 20, _n)
                else:
                    def fn(alpha, _c=code, _s=seed):
                        marked = cover.copy()
                        marked[plan.indices] += alpha * plan.delta
                        return A.speech_attack(_c, marked, rate, _s)
                ch.append(fn)
            return ch

        channels = make_channels()

        def objective(alpha):
            key = W.key_for(plan, alpha)
            bers, snrs = [], []
            for ch in channels:
                att = ch(alpha)
                det = W.extract(att, key, selection, "block")
                bers.append(W.ber(payload, det.payload))
                s = W.snr(cover, att)
                if s is not None and s > 0:
                    snrs.append(s)
            if not snrs:
                return float("inf")
            mean_snr = sum(snrs) / len(snrs)
            if mean_snr <= 0:
                return float("inf")
            return 0.6 * (sum(bers) / len(bers)) + 0.4 / mean_snr

        alpha, _ = W.firefly(objective, ff_seed, population=10, generations=20)
        marked, _ = W.embed(plan, alpha)
        alphas.append(alpha)
        clean_snrs.append(W.snr(cover, marked))
        att_snrs.append(W.snr(cover, A.awgn(marked, 20, noise)))

    floor_n = sum(a <= 1.0001e-4 for a in alphas)
    print(f"{label:34s}: floor={floor_n:2d}/30  alpha={mean(alphas):.5f}±{stdev(alphas):.5f} "
          f"(min={min(alphas):.5f}, max={max(alphas):.5f})  clean_SNR={mean(clean_snrs):.2f} dB  awgn20_SNR={mean(att_snrs):.2f} dB")
