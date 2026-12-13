"""Diagnostic: fixed-alpha runs (target embedding SNR) on speech corpora."""
import csv, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
sys.path.insert(0, str(ROOT))
from fireflywm import audio as A, bch, watermark as W

payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
expected = bch.encode(payload)
items = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] != "musdb18"]
targets = [float(t) for t in sys.argv[1].split(",")]
datasets = sys.argv[2].split(",")
attacks = "0ABCDFGHIJKLMN"

stats = defaultdict(list)
for k, item in enumerate(items):
    if item["dataset"] not in datasets:
        continue
    rate = int(item["rate_hz"])
    cover = A.read_channel(ROOT / item["file"], int(item["stream"]))
    plan = W.prepare(cover, rate, "speech", payload)
    ce, de = W.power(plan.samples), W.power(plan.delta.ravel())
    for T in targets:
        alpha = math.sqrt(ce / (de * 10 ** (T / 10)))
        if alpha > 0.1:
            stats[(item["dataset"], T, "alpha>0.1")].append(1)
            alpha = 0.1
        marked, key = W.embed(plan, alpha)
        stats[(item["dataset"], T, "alpha")].append(alpha)
        stats[(item["dataset"], T, "esnr")].append(W.snr(cover, marked))
        extra = list(attacks) + (["R"] if rate == 8000 else [])
        for code in extra:
            seed = 1000 + k
            if code == "R":  # 8k->16k->8k (lossless-ish) resampling variant
                att = np.asarray(A.resample(marked, rate, 16000))
            elif code == "C2":
                continue
            else:
                att = A.speech_attack(code, marked, rate, seed)
            if att is None:
                continue
            offs, win = W.frame_offsets(att, rate, "speech")
            res = W.detect(att, key, offs, win, "block")
            sto = W.detect(att, key, key.offsets, win, "block")
            stats[(item["dataset"], T, code, "ber")].append(W.ber(payload, res.payload) * 100)
            stats[(item["dataset"], T, code, "sto")].append(W.ber(payload, sto.payload) * 100)
            s = W.snr(cover, att)
            if s is not None:
                stats[(item["dataset"], T, code, "snr")].append(s)
    print("done", item["file"], flush=True)

print("\n==== RESULTS ====")
for ds in datasets:
    for T in targets:
        print(f"\n{ds} target embed SNR {T} dB: mean alpha={np.mean(stats[(ds,T,'alpha')]):.5f} "
              f"max={np.max(stats[(ds,T,'alpha')]):.4f} mean esnr={np.mean(stats[(ds,T,'esnr')]):.2f} "
              f"clipped_at_0.1={len(stats.get((ds,T,'alpha>0.1'),[]))}")
        for code in attacks + "R":
            if (ds, T, code, "ber") in stats:
                b = stats[(ds, T, code, "ber")]; s = stats[(ds, T, code, "sto")]
                sn = stats.get((ds, T, code, "snr"), [])
                print(f"  {code}: BER reselect {np.mean(b):.2f}%  stored {np.mean(s):.2f}%  SNR(cover,att) {np.mean(sn) if sn else float('nan'):.2f}")
