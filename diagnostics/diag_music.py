"""Diagnostic: fixed-alpha runs on MUSDB18 with StirMark, plus attack-parameter variants."""
import csv, math, sys, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
sys.path.insert(0, str(ROOT))
from fireflywm import audio as A, bch, watermark as W

BIN = "/home/fengyixiao/miniconda3/envs/audio-reproduction/bin/smfa2"
payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
items = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] == "musdb18"]
targets = [float(t) for t in sys.argv[1].split(",")]
variants = dict(A.STIRMARK_ARGS)
variants.update({
    "O300": ("--ZeroCross", "300"), "O100": ("--ZeroCross", "100"), "O30": ("--ZeroCross", "30"),
    "Abit": ("--BitChanger", "1", "99.99"),
    "Acopy": ("--CopySample", "10000", "2000", "6000"),
    "H50": ("--RC_HighPass", "50"),
})

def attack(code, pcm):
    out = A.command([BIN, "-s", "44100", "-c", "2", "-b", "16", *variants[code]], pcm, timeout=120)
    return np.frombuffer(out, dtype="<i2")[::2].astype(np.float32) / 32768

stats = defaultdict(list)
for k, item in enumerate(items):
    rate, ch = A.read_audio(ROOT / item["file"], int(item["stream"]))
    cover, right = np.asarray(ch[0]), np.asarray(ch[1])
    plan = W.prepare(cover, rate, "music", payload)
    ce, de = W.power(plan.samples), W.power(plan.delta.ravel())
    for T in targets:
        alpha = min(0.1, math.sqrt(ce / (de * 10 ** (T / 10))))
        marked, key = W.embed(plan, alpha)
        stats[(T, "alpha")].append(alpha)
        stats[(T, "esnr")].append(W.snr(cover, marked))
        pcm = A.stereo_pcm(marked, right)
        for code in variants:
            att = attack(code, pcm)
            offs, win = W.frame_offsets(att, rate, "music")
            res = W.detect(att, key, offs, win, "block")
            sto = W.detect(att, key, key.offsets, win, "block")
            stats[(T, code, "ber")].append(W.ber(payload, res.payload) * 100)
            stats[(T, code, "sto")].append(W.ber(payload, sto.payload) * 100)
            stats[(T, code, "m")].append(res.matched_slots)
            s = W.snr(cover, att)
            if s is not None and np.isfinite(s):
                stats[(T, code, "snr")].append(s)
    print("done", item["file"], item["stem"], flush=True)

print("\n==== RESULTS ====")
for T in targets:
    print(f"\nmusic target embed SNR {T} dB  mean alpha={np.mean(stats[(T,'alpha')]):.4f}  min={np.min(stats[(T,'alpha')]):.4f} max={np.max(stats[(T,'alpha')]):.4f} mean esnr={np.mean(stats[(T,'esnr')]):.1f}")
    for code in variants:
        b, s, m = stats[(T, code, "ber")], stats[(T, code, "sto")], stats[(T, code, "m")]
        sn = stats.get((T, code, "snr"), [])
        print(f"  {code:6s} {' '.join(variants[code]):28s} BER reselect {np.mean(b):6.2f}%  stored {np.mean(s):6.2f}%  matched {np.mean(m):4.1f}/43  SNR {np.mean(sn) if sn else float('nan'):6.2f}")
