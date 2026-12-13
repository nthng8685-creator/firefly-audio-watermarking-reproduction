"""Acquire the official clean NOIZEUS files used by Pai et al."""

import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlretrieve
import wave
from zipfile import BadZipFile, ZipFile

URL = "https://ecs.utdallas.edu/loizou/speech/noizeus/clean.zip"
NAMES = {f"sp{index:02}.wav" for index in range(1, 31)}


def read_recordings(archive):
    recordings = {}
    with ZipFile(archive) as source:
        for entry in source.infolist():
            name = PurePosixPath(entry.filename.replace("\\", "/")).name.lower()
            if entry.is_dir() or name not in NAMES:
                continue
            if name in recordings:
                raise ValueError(f"Duplicate recording {name}")
            contents = source.read(entry)
            with wave.open(io.BytesIO(contents)) as clip:
                if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (8000, 1, 2):
                    raise ValueError(f"Unexpected WAV format for {name}")
                count = clip.getnframes()
                if not count or len(clip.readframes(count)) != 2 * count:
                    raise ValueError(f"Empty or truncated recording {name}")
            recordings[name] = contents
    missing = NAMES.difference(recordings)
    if missing:
        raise ValueError(f"Archive lacks required recordings: {', '.join(sorted(missing))}")
    return recordings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official clean.zip")
    parser.add_argument("--output", type=Path, default=Path("data/noizeus"),
                        help="Output directory (default: data/noizeus)")
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as scratch:
            archive = args.archive
            if archive is None:
                archive = Path(scratch) / "clean.zip"
                print(f"Downloading {URL}", flush=True)
                urlretrieve(URL, archive)
            recordings = read_recordings(archive)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as staging:
                prepared = Path(staging) / "noizeus"
                prepared.mkdir()
                for name, contents in sorted(recordings.items()):
                    (prepared / name).write_bytes(contents)
                (prepared / "source.txt").write_text(
                    f"Official source: {URL}\nArchive SHA-256: {digest}\n", encoding="utf-8")
                if args.output.exists():
                    raise ValueError(f"Output already exists: {args.output}")
                prepared.rename(args.output)
    except (OSError, URLError, BadZipFile, EOFError, ValueError, wave.Error) as exc:
        parser.exit(1, f"NOIZEUS acquisition failed: {exc}\n")
    print(f"Prepared {len(recordings)} recordings in {args.output}")


if __name__ == "__main__":
    main()
