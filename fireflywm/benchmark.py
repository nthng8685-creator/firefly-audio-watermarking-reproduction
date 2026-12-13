"""Run the dataset and attack combinations from Tables 1–7."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
import platform
import shutil
from statistics import mean, stdev

import numpy as np
import scipy

from . import bch
from .audio import (MUSIC, SPEECH, STIRMARK_ARGS, add_noise, awgn, command, read_channel,
                    read_stereo, speech_attack, standard_noise, stereo_pcm, stirmark, uniform_noise)
from .watermark import (AffineCalibration, ber, correlation, decode_singular_values, detect,
                        embed, extract, frame_offsets, hamming, power, prepare, snr, tune)

# Extra calibration attacks beyond the clean channel and the noise channel. The paper's Firefly
# loop embeds, applies attacks, and extracts, so BER is measured under attack. Speech: high-pass,
# requantization, jitter, short echo (cheap, deterministic given a seed). Music: StirMark Zero
# Cross, RC high-pass and Smooth, run on an excerpt around the embedded frames.
SPEECH_CALIBRATION = ("C", "B", "L", "M")
MUSIC_CALIBRATION = ("O", "H", "J")


class StirmarkExcerpt:
    """StirMark attack on a short excerpt around the embedded subframes (position-preserving)."""

    def __init__(self, plan, cover, code, binary, margin=44100):
        size = plan.rate // 100
        self.plan, self.code, self.binary, self.size = plan, code, binary, size
        self.low = max(0, (int(plan.offsets.min()) // size) * size - margin)  # margin % size == 0
        high = min(len(cover), (int(plan.offsets.max()) // size + 1) * size + margin)
        self.cover = cover[self.low:high].copy()
        self.indices = plan.indices - self.low

    def __call__(self, alpha, key, selection, threshold):
        marked = self.cover.copy()
        marked[self.indices] += alpha * self.plan.delta
        attacked = stirmark(self.code, stereo_pcm(marked, marked), self.binary)
        window = hamming(self.size)
        if selection == "stored":
            offsets = key.offsets - self.low
        else:
            offsets, window = frame_offsets(attacked, self.plan.rate, self.plan.kind)
        return detect(attacked, key, offsets, window, threshold)


def inspect_audio(item, payload, args):
    dataset, path = item["dataset"], item["file"]
    rate, stream = int(item["rate_hz"]), int(item["stream"])
    kind = "music" if dataset == "musdb18" else "speech"
    sample_seed = np.random.SeedSequence([args.seed, item["index"]])
    firefly_seed, fit_seed, test_seed = map(int, sample_seed.generate_state(3))
    stereo = read_stereo(path, stream) if kind == "music" else None
    cover = stereo[:, 0].copy() if stereo is not None else read_channel(path, stream)
    plan = prepare(cover, rate, kind, payload)
    if args.alpha_mode == "snr":
        # Fixed strength giving the target embedding SNR (Equation 29), capped at the paper's 0.1.
        alpha = min(0.1, sqrt(power(plan.samples) / (power(plan.delta.ravel())
                                                     * 10 ** (args.target_snr / 10))))
        history = []
    else:
        clean = AffineCalibration(plan, 1, cover.copy())
        channels = [clean]
        if kind == "music":
            scale = 1 - 300 / 32768
            noise = uniform_noise(cover, np.random.default_rng(fit_seed))
            channels.append(AffineCalibration(plan, scale, add_noise(cover, 300, noise)))
            del noise
            channels += [StirmarkExcerpt(plan, cover, code, args.stirmark)
                         for code in MUSIC_CALIBRATION]
        else:
            noise = standard_noise(cover, np.random.default_rng(fit_seed))

            def noisy(alpha, key, selection, threshold):
                marked = cover.copy()
                marked[plan.indices] += alpha * plan.delta
                return extract(awgn(marked, 20, noise), key, selection, threshold)

            def attacked_channel(code, seed):
                def channel(alpha, key, selection, threshold):
                    marked = cover.copy()
                    marked[plan.indices] += alpha * plan.delta
                    return extract(speech_attack(code, marked, rate, seed), key, selection,
                                   threshold)
                return channel

            channels.append(noisy)
            for number, code in enumerate(SPEECH_CALIBRATION):
                seed = int(np.random.SeedSequence([fit_seed, number + 1]).generate_state(1)[0])
                channels.append(attacked_channel(code, seed))
        alpha, history = tune(plan, payload, tuple(channels), firefly_seed, args.population,
                              args.generations, args.selection, args.threshold)
        del channels, clean
    marked, key = embed(plan, alpha)
    pcm = stereo_pcm(marked, stereo[:, 1]) if stereo is not None else None
    del stereo
    clean_snr = snr(cover, marked)
    attack_map = MUSIC if kind == "music" else SPEECH
    expected = bch.encode(payload)
    rows = []
    control = extract(cover, key, args.selection, args.threshold)
    synthetic_spectrum = np.tile((4.0, 3.0, 2.0, 1.0), (len(key.offsets), 1))
    key_only, _, key_only_raw = decode_singular_values(key, synthetic_spectrum, args.threshold)
    sensitivity = extract(marked, key, args.selection,
                          "global" if args.threshold == "block" else "block")
    for number, (code, label) in enumerate(attack_map.items()):
        if pcm is not None:
            attacked = stirmark(code, pcm, args.stirmark)
        else:
            seed = int(np.random.SeedSequence([test_seed, number]).generate_state(1)[0])
            attacked = speech_attack(code, marked, rate, seed)
        row = {"dataset": dataset, "file": path, "stream": stream, "stem": item["stem"],
               "rate_hz": rate, "sample_count": len(cover), "attack": code, "description": label,
               "status": "ok" if attacked is not None else "nyquist", "alpha": alpha,
               "clean_snr_db": clean_snr}
        if attacked is not None:
            offsets, window = frame_offsets(attacked, rate, kind)
            reselect = detect(attacked, key, offsets, window, args.threshold)
            stored = detect(attacked, key, key.offsets, window, args.threshold)
            result = stored if args.selection == "stored" else reselect
            row.update(ber=ber(payload, result.payload), nc=correlation(payload, result.payload),
                       raw_ber=ber(expected, result.raw), bch_corrected=result.corrected,
                       bch_failed=result.corrected is None, detected_slots=result.slots,
                       matched_slots=result.matched_slots, stored_ber=ber(payload, stored.payload),
                       reselect_ber=ber(payload, reselect.payload),
                       reselect_matched_slots=reselect.matched_slots,
                   attacked_sample_count=len(attacked),
                       cover_to_attack_snr_db=snr(cover, attacked),
                       marked_to_attack_snr_db=snr(marked, attacked))
        rows.append(row)
    record = {"dataset": dataset, "file": path, "stream": stream, "stem": item["stem"],
              "alpha": alpha, "clean_snr_db": clean_snr,
              "cover_control_ber": ber(payload, control.payload),
              "cover_control_raw_ber": ber(expected, control.raw),
              "cover_control_nc": correlation(payload, control.payload),
              "cover_control_bch_failed": control.corrected is None,
              "key_only_ber": ber(payload, key_only),
              "key_only_raw_ber": ber(expected, key_only_raw),
              "alternate_threshold_clean_ber": ber(payload, sensitivity.payload),
              "firefly_seed": firefly_seed, "calibration_seed": fit_seed, "evaluation_seed": test_seed,
              "history": history}
    return rows, record


def average(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def sd_ber(rows):
    values = [row["ber"] * 100 for row in rows]
    return stdev(values) if len(values) > 1 else (0.0 if values else None)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percent(fraction):
    return None if fraction is None else 100 * fraction


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["attack"])].append(row)
    output = []
    for (dataset, attack), entries in sorted(groups.items()):
        measured = [entry for entry in entries if entry["status"] == "ok"]
        output.append({
            "dataset": dataset, "attack": attack, "description": entries[0]["description"],
            "attempted": len(entries), "measured": len(measured),
            "mean_ber": average(measured, "ber"), "mean_ber_percent": percent(average(measured, "ber")),
            "sd_ber_percent": sd_ber(measured), "mean_nc": average(measured, "nc"),
            "mean_raw_ber": average(measured, "raw_ber"),
            "mean_stored_ber_percent": percent(average(measured, "stored_ber")),
            "mean_reselect_ber_percent": percent(average(measured, "reselect_ber")),
            "bch_failures": sum(row["bch_failed"] for row in measured),
            "zero_ber_count": sum(row["ber"] == 0 for row in measured),
            "mean_matched_slots": average(measured, "matched_slots"),
            "mean_clean_snr_db": average(entries, "clean_snr_db"),
            "mean_cover_to_attack_snr_db": average(measured, "cover_to_attack_snr_db"),
            "mean_marked_to_attack_snr_db": average(measured, "marked_to_attack_snr_db"),
        })
    return output


def write_tables(root, rows):
    table = {(row["dataset"], row["attack"]): row for row in rows}
    reported_snr = dict(zip("ABCDHIJK", (21.13, 20.28, 20.55, 20.64, 20.00, 17.16, 20.04, 20.05)))
    write_csv(root / "table3_noizeus_snr.csv", [
        {"attack": a, "reported_snr_db": reported, "measured_cover_to_attack_snr_db":
         table["noizeus", a]["mean_cover_to_attack_snr_db"],
         "measured_marked_to_attack_snr_db": table["noizeus", a]["mean_marked_to_attack_snr_db"],
         "n": table["noizeus", a]["measured"]}
        for a, reported in reported_snr.items() if ("noizeus", a) in table
    ])
    deviations = {"C": (0.4, 2.19), "L": (0.73, 2.8), "M": (0.84, 3.22)}
    write_csv(root / "table4_speech_ber.csv", [
        {"dataset": dataset, "attack": a, "reported_mean_ber_percent": paper_value[0],
         "reported_sd_ber_percent": paper_value[1], "measured_mean_ber_percent": row["mean_ber_percent"],
         "measured_sd_ber_percent": row["sd_ber_percent"],
         "measured_reselect_mean_ber_percent": row["mean_reselect_ber_percent"], "n": row["measured"]}
        for (dataset, a), row in sorted(table.items()) if dataset != "musdb18" and a != "E"
        for paper_value in [deviations.get(a, (0, 0)) if dataset == "noizeus" else (0, 0)]
    ])
    # Comparator columns are published reference values from the paper.
    comparison5 = {
        "A": (0, 0, .02, .33, 0), "B": (0, 3.26, 2.99, .31, 0), "D": (0, 0, 5.75, None, 0),
        "E": (None, None, 5.21, None, None), "F": (0, 0, .18, 0, 0),
        "G": (None, 0, .02, None, 0), "H": (0, .40, .25, None, 0),
        "I": (.99, 3.86, .31, .22, 1.75), "J": (None, 0, None, None, None),
        "K": (None, 0, None, None, None), "L": (0, None, 1.91, None, .33),
        "M": (.49, None, 1.89, None, .13), "N": (None, .26, None, None, None),
    }
    names5 = ("FFT-PVNM", "TFJF-SSVR", "HATSAS", "FLT-SVD", "DWT-IAMM")
    write_csv(root / "table5_timit_comparison.csv", [
        {"attack": a, "proposed_reported_ber_percent": 0,
         "proposed_measured_ber_percent": table["timit", a]["mean_ber_percent"],
         "proposed_measured_reselect_ber_percent": table["timit", a]["mean_reselect_ber_percent"],
         "n": table["timit", a]["measured"], **dict(zip(names5, values))}
        for a, values in comparison5.items() if ("timit", a) in table
    ])
    write_csv(root / "table6_musdb18_ber_nc.csv", [
        {"attack": a, "reported_mean_ber": 0, "reported_mean_nc": 1,
         "measured_mean_ber": row["mean_ber"], "measured_mean_nc": row["mean_nc"],
         "measured_reselect_mean_ber": row["mean_reselect_ber_percent"] / 100
         if row["mean_reselect_ber_percent"] is not None else None, "n": row["measured"]}
        for (dataset, a), row in sorted(table.items()) if dataset == "musdb18"
    ])
    comparison7 = {
        "A": (0, 0, 0, 0, .0034), "B": (.0241, 0, 0, 0, 0),
        "C": (.0321, 0, 0, 0, 0), "E": (.0344, None, None, 0, 0),
        "F": (.0338, None, None, 0, 0), "G": (None, 4.21, 2.78, None, None),
        "J": (.0253, .86, .67, 0, 0), "K": (None, None, None, 1.2016, None),
        "L": (.0248, .05, .01, 0, 0), "N": (.0326, 0, 0, None, 0),
        "O": (.0310, None, None, .27, .0305),
    }
    names7 = ("FWCP-SVD", "FSVC", "FE Based", "Cheb-SVD", "GSO-STDM")
    write_csv(root / "table7_musdb18_comparison.csv", [
        {"attack": a, "proposed_reported_ber": 0,
         "proposed_measured_ber_fraction": table["musdb18", a]["mean_ber"],
         "proposed_measured_ber_percent": table["musdb18", a]["mean_ber_percent"],
         "n": table["musdb18", a]["measured"],
         **{name + "_as_reported": value for name, value in zip(names7, values)}}
        for a, values in comparison7.items() if ("musdb18", a) in table
    ])


def run(args):
    with args.manifest.open(encoding="utf-8", newline="") as source:
        items = list(csv.DictReader(source))
    for i, item in enumerate(items):
        item["index"] = i
    items = [item for item in items if args.dataset is None or item["dataset"] in args.dataset]
    if args.limit is not None:
        items = items[:args.limit]
    if not items:
        raise ValueError("Manifest selection contains no audio")
    stirmark_info = None
    if any(item["dataset"] == "musdb18" for item in items):
        args.stirmark = shutil.which(args.stirmark)
        if args.stirmark is None:
            raise RuntimeError("StirMark is required for MUSDB18. Run fetch_stirmark.py in this environment.")
        with open(args.stirmark, "rb") as binary:
            stirmark_info = {"path": args.stirmark, "sha256": hashlib.file_digest(binary, "sha256").hexdigest(),
                             "attacks": STIRMARK_ARGS}
    payload = tuple(map(int, "".join(args.watermark.read_text(encoding="utf-8").split())))
    bch.encode(payload)
    args.output.mkdir(exist_ok=True, parents=True)
    all_rows, records, failures = {}, {}, []
    print(f"Running {len(items)} audio streams with {args.workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        pending = {workers.submit(inspect_audio, item, payload, args): item for item in items}
        for count, future in enumerate(as_completed(pending), 1):
            item = pending[future]
            try:
                observed, record = future.result()
            except Exception as exc:
                failures.append({"dataset": item["dataset"], "file": item["file"],
                                 "stream": item["stream"], "error": repr(exc)})
                print(f"  Failed {item['file']} stream {item['stream']}: {exc}", flush=True)
            else:
                all_rows[item["index"]], records[item["index"]] = observed, record
            if count % 5 == 0 or count == len(items):
                print(f"  Finished {count}/{len(items)} streams", flush=True)

    rows = [row for index in sorted(all_rows) for row in all_rows[index]]
    details = [records[index] for index in sorted(records)]
    aggregate = summary(rows)
    write_csv(args.output / "per_recording.csv", rows)
    write_csv(args.output / "summary.csv", aggregate)
    write_csv(args.output / "calibration.csv", [{k: v for k, v in record.items() if k != "history"}
                                               for record in details])
    settings = {
        "manifest": str(args.manifest), "watermark": str(args.watermark), "seed": args.seed,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "watermark_sha256": hashlib.sha256(args.watermark.read_bytes()).hexdigest(),
        "population": args.population, "generations": args.generations, "gamma": 1, "beta0": 1,
        "selection": args.selection, "threshold": args.threshold,
        "alpha_mode": args.alpha_mode, "target_snr_db": args.target_snr,
        "speech_calibration_attacks": ["clean", "AWGN 20 dB", *SPEECH_CALIBRATION],
        "music_calibration_attacks": ["clean", "AddNoise 300 (affine)", *MUSIC_CALIBRATION],
        "attempted_streams": len(items), "successful_streams": len(details),
        "failures": failures, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "ffmpeg": command(["ffmpeg", "-version"]).decode().splitlines()[0],
        "stirmark": stirmark_info,
        "calibration_attacks": {"speech": ["clean", "seeded measured-power 20 dB AWGN"],
                                "music": ["clean", "seeded uniform noise at 300 PCM units"]},
    }
    (args.output / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    with (args.output / "firefly_history.json").open("w", encoding="utf-8") as history:
        json.dump(details, history, indent=2)
    write_tables(args.output, aggregate)
    print(f"Saved {len(rows)} attack trials in {args.output}", flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--watermark", type=Path, default=Path("assets/watermark.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/primary"))
    parser.add_argument("--dataset", choices=("noizeus", "librispeech", "timit", "musdb18"),
                        action="append")
    parser.add_argument("--seed", type=int, default=37032)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--selection", choices=("reselect", "stored"), default="stored",
                        help="Frame positions: stored (kept with the key, default) or re-derived")
    parser.add_argument("--alpha-mode", choices=("firefly", "snr"), default="firefly",
                        help="firefly optimizes alpha; snr fixes it to reach --target-snr")
    parser.add_argument("--target-snr", type=float, default=21.0,
                        help="Embedding SNR (dB) for --alpha-mode snr; alpha is capped at 0.1")
    parser.add_argument("--threshold", choices=("block", "global"), default="block")
    parser.add_argument("--stirmark", default="smfa2", help="Path or executable name for StirMark for Audio")
    args = parser.parse_args()
    if min(args.population, args.generations, args.workers) < 1 or args.seed < 0:
        parser.error("Population, generations and workers must be positive; seed must be nonnegative")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
