"""Aggregate multi-seed v2_firefly benchmark runs (mean ± SD across seeds)."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
RUNS = [
    ("37032", ROOT / "results/v2_firefly"),
    ("37033", ROOT / "results/v2_firefly_multiseed/seeds/v2_firefly_s37033"),
    ("37034", ROOT / "results/v2_firefly_multiseed/seeds/v2_firefly_s37034"),
    ("37035", ROOT / "results/v2_firefly_multiseed/seeds/v2_firefly_s37035"),
    ("37036", ROOT / "results/v2_firefly_multiseed/seeds/v2_firefly_s37036"),
]


def parse(v):
    return None if v in ("", None) else float(v)


def main():
    out_dir = ROOT / "results/v2_firefly_multiseed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibration stats per seed & dataset
    cal_by_ds = defaultdict(lambda: defaultdict(list))
    for seed, path in RUNS:
        rows = list(csv.DictReader((path / "calibration.csv").open()))
        by_ds = defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)
        for ds, entries in by_ds.items():
            alphas = [float(x["alpha"]) for x in entries]
            snrs = [float(x["clean_snr_db"]) for x in entries]
            cal_by_ds[ds]["floor_count"].append(sum(a <= 1.0001e-4 for a in alphas))
            cal_by_ds[ds]["mean_alpha"].append(mean(alphas))
            cal_by_ds[ds]["mean_snr"].append(mean(snrs))
            cal_by_ds[ds]["cover_fail"].append(sum(float(x["cover_control_ber"]) > 0 for x in entries))

    print("=== Calibration across 5 seeds ===")
    for ds in ("noizeus", "librispeech", "timit", "musdb18"):
        d = cal_by_ds[ds]
        print(f"  {ds:11s}  floor={mean(d['floor_count']):.1f}±{stdev(d['floor_count']):.1f}  "
              f"alpha={mean(d['mean_alpha']):.5f}±{stdev(d['mean_alpha']):.5f}  "
              f"clean_SNR={mean(d['mean_snr']):.2f}±{stdev(d['mean_snr']):.2f} dB  "
              f"cover_ctl_fail={mean(d['cover_fail']):.1f}±{stdev(d['cover_fail']):.1f}")

    # 2. Summary stats across seeds
    groups = defaultdict(lambda: defaultdict(list))
    meta = {}
    for seed, path in RUNS:
        for r in csv.DictReader((path / "summary.csv").open()):
            key = (r["dataset"], r["attack"])
            meta[key] = (r["description"], int(r["attempted"]), int(r["measured"]))
            for field in ("mean_ber_percent", "mean_reselect_ber_percent", "mean_nc",
                          "mean_cover_to_attack_snr_db", "bch_failures"):
                v = parse(r.get(field))
                if v is not None:
                    groups[key][field].append(v)

    agg_rows = []
    print("\n=== Non-zero or notable conditions across 5 seeds (stored / reselect BER %) ===")
    for key in sorted(meta):
        ds, att = key
        desc, attempted, measured = meta[key]
        g = groups[key]
        def m_sd(field):
            vals = g.get(field, [])
            if not vals:
                return None, None
            return mean(vals), (stdev(vals) if len(vals) > 1 else 0.0)
        b_m, b_s = m_sd("mean_ber_percent")
        r_m, r_s = m_sd("mean_reselect_ber_percent")
        nc_m, nc_s = m_sd("mean_nc")
        snr_m, snr_s = m_sd("mean_cover_to_attack_snr_db")
        bf_m, bf_s = m_sd("bch_failures")
        row = {
            "dataset": ds, "attack": att, "description": desc,
            "seeds": len(RUNS), "measured_per_seed": measured,
            "stored_ber_mean_percent": b_m, "stored_ber_sd_across_seeds": b_s,
            "stored_ber_per_seed": ";".join(f"{v:.4f}" for v in g.get("mean_ber_percent", [])),
            "reselect_ber_mean_percent": r_m, "reselect_ber_sd_across_seeds": r_s,
            "reselect_ber_per_seed": ";".join(f"{v:.4f}" for v in g.get("mean_reselect_ber_percent", [])),
            "nc_mean": nc_m, "nc_sd_across_seeds": nc_s,
            "cover_to_attack_snr_mean_db": snr_m, "cover_to_attack_snr_sd_db": snr_s,
            "bch_failures_mean": bf_m,
        }
        agg_rows.append(row)
        if (b_m or 0) > 0 or (r_m or 0) > 0:
            print(f"  {ds:11s} {att:2s} {desc:28s}  stored={b_m:5.2f}±{b_s:4.2f}% [{row['stored_ber_per_seed']}]"
                  f"  reselect={r_m:5.2f}±{r_s:4.2f}%")

    fields = list(agg_rows[0].keys())
    with (out_dir / "summary_5seeds.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(agg_rows)
    print(f"\nWrote {out_dir / 'summary_5seeds.csv'}")


if __name__ == "__main__":
    main()
