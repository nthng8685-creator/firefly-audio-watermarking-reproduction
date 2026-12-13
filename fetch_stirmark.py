"""Install the verified StirMark for Audio 1.3.2 binary in the project Conda environment."""

import argparse
import hashlib
import io
from pathlib import Path
import sys
import tarfile
from urllib.request import urlopen

SOURCE = ("https://master.dl.sourceforge.net/project/stirmark/stirmark/Linux%20binaries%20v1.3.2/"
          "stirmark_for_audio_v1.3.2.tar.bz2")
ARCHIVE_SHA256 = "f67062bf1e6819f077c53ba0aadd5b83b83edd49851e40e564f725f9d641b989"
BINARY_SHA256 = "0d1dab4bcca6a48e7dac5853030fca0f26fdd24126e14fb137316391cd6fb8da"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Already downloaded official archive")
    args = parser.parse_args()
    prefix = Path(sys.prefix)
    if prefix.name != "audio-reproduction" or not (prefix / "conda-meta").is_dir():
        parser.error("Run this installer in the audio-reproduction Conda environment")
    if args.archive is None:
        with urlopen(SOURCE, timeout=30) as source:
            data = source.read(4_000_000)
    else:
        data = args.archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        parser.error("Archive SHA-256 does not match SourceForge")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
        with archive.extractfile("StirMark_for_Audio/smfa2") as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != BINARY_SHA256:
        parser.error("StirMark binary SHA-256 does not match")
    binary = prefix / "bin" / "smfa2"
    try:
        with binary.open("xb") as output:
            output.write(data)
    except FileExistsError:
        if hashlib.sha256(binary.read_bytes()).hexdigest() != BINARY_SHA256:
            parser.error(f"An unrelated binary already exists at {binary}")
    binary.chmod(0o755)
    print(binary)


if __name__ == "__main__":
    main()
