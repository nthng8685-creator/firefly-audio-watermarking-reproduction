"""Embed or extract the 150-bit watermark in a single audio file."""

import argparse
from pathlib import Path

import numpy as np

from . import bch
from .audio import read_audio, write_wave
from .watermark import DetectionKey, MATRICES, BITS_PER_MATRIX, embed, extract, prepare, snr


def embed_file(args):
    if args.output.exists() or args.key.exists() or args.output.resolve() == args.key.resolve():
        raise ValueError("Use two distinct, new output paths")
    payload = tuple(map(int, "".join(args.watermark.read_text(encoding="utf-8").split())))
    rate, channels = read_audio(args.input, args.stream)
    cover = np.asarray(channels[0])
    kind = args.kind or ("music" if rate == 44100 else "speech")
    plan = prepare(cover, rate, kind, payload)
    marked, key = embed(plan, args.alpha)
    write_wave(args.output, rate, [marked, *channels[1:]])
    with args.key.open("xb") as output:
        np.savez_compressed(output, rate=key.rate, kind=key.kind, offsets=key.offsets, weights=key.weights)
    print(f"Wrote {args.output} and {args.key} with {snr(cover, marked):.2f} dB embedding SNR")


def load_key(path):
    with np.load(path, allow_pickle=False) as data:
        key = DetectionKey(int(data["rate"]), str(data["kind"]), data["offsets"], data["weights"])
    if (key.offsets.shape != (MATRICES,) or key.weights.shape != (MATRICES, BITS_PER_MATRIX, 4)
            or not np.issubdtype(key.offsets.dtype, np.integer) or np.any(key.offsets < 0)
            or not np.isfinite(key.weights).all()):
        raise ValueError("Detection key has invalid offsets or weights")
    return key


def extract_file(args):
    key = load_key(args.key)
    rate, channels = read_audio(args.input, args.stream)
    if rate != key.rate:
        raise ValueError("Audio sample rate differs from the detection key")
    result = extract(channels[0], key, args.selection, args.threshold)
    print(f"BCH status: {result.corrected if result.corrected is not None else 'correction failed'}")
    encoded = "".join(map(str, result.payload))
    with args.output.open("x", encoding="utf-8") as output:
        for start in range(0, bch.PAYLOAD, 15):
            output.write(encoded[start:start + 15] + "\n")
    return int(result.corrected is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    embed_parser = commands.add_parser("embed")
    extract_parser = commands.add_parser("extract")
    for action in (embed_parser, extract_parser):
        action.add_argument("input", type=Path)
        action.add_argument("output", type=Path)
        action.add_argument("--key", type=Path, required=True)
        action.add_argument("--stream", type=int, default=0)
    embed_parser.add_argument("--alpha", type=float, required=True,
                              help="Embedding strength, available per stream in benchmark calibration.csv")
    embed_parser.add_argument("--watermark", type=Path, default=Path("assets/watermark.txt"))
    embed_parser.add_argument("--kind", choices=("speech", "music"))
    extract_parser.add_argument("--selection", choices=("reselect", "stored"), default="reselect")
    extract_parser.add_argument("--threshold", choices=("block", "global"), default="block")
    args = parser.parse_args()
    try:
        status = embed_file(args) if args.command == "embed" else extract_file(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
