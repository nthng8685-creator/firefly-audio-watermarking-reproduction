"""Supplement Table 3 with a 4 kHz Butterworth filter applied at 16 kHz."""

import csv
from pathlib import Path
from statistics import mean

from scipy.signal import resample_poly

from .audio import butterworth, read_channel
from .benchmark import write_csv
from .watermark import embed, prepare, snr


def main():
    primary = Path("results/primary")
    with (primary / "calibration.csv").open(newline="", encoding="utf-8") as source:
        recordings = [row for row in csv.DictReader(source) if row["dataset"] == "noizeus"]
    if len(recordings) != 30:
        raise ValueError("Expected 30 NOIZEUS calibration records")
    payload = tuple(map(int, "".join(Path("assets/watermark.txt").read_text().split())))
    rows = []
    for entry in recordings:
        cover = read_channel(entry["file"], int(entry["stream"]))
        marked, _ = embed(prepare(cover, 8000, "speech", payload), float(entry["alpha"]))
        upsampled = resample_poly(marked, 2, 1)
        filtered = butterworth(upsampled, 16000, 4000, highpass=False)
        attacked = resample_poly(filtered, 1, 2)
        resampling_only = resample_poly(upsampled, 1, 2)
        rows.append({
            "file": entry["file"],
            "alpha": float(entry["alpha"]),
            "cover_to_lpf_snr_db": snr(cover, attacked),
            "marked_to_lpf_snr_db": snr(marked, attacked),
            "cover_to_resampling_only_snr_db": snr(cover, resampling_only),
            "marked_to_resampling_only_snr_db": snr(marked, resampling_only),
        })

    output = Path("results/table3_lpf_supplement")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_recording.csv", rows)
    aggregate = {field: mean(row[field] for row in rows) for field in rows[0] if field.endswith("_db")}
    write_csv(output / "summary.csv", [{"attack": "D", "n": len(rows),
                                         "reported_snr_db": 20.64, **aggregate}])
    print(f"Measured {len(rows)} recordings")
    for field, value in aggregate.items():
        print(f"{field}: {value:.4f}")


if __name__ == "__main__":
    main()
