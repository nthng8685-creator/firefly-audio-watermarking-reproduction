"""Select reproducible subsets of the corpora used by Pai et al."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from random import Random
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

SEED = 37032
LIBRISPEECH_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
LIBRISPEECH_SOURCE = "https://www.openslr.org/12/"
LIBRISPEECH_ARCHIVE = "https://openslr.magicdatatech.com/resources/12/test-clean.tar.gz"
TIMIT_SOURCE = (
    "https://huggingface.co/datasets/kimetsu/Timit/resolve/"
    "76dc6d02ccc4bdd30038ea55ddfd94971fd9887c/TIMIT.zip"
)
MUSDB18_SOURCE = "https://zenodo.org/records/1117372"
MUSDB18_REPOSITORY = "artemisweb/MUSDB18"
MUSDB18_REVISION = "8b5c9fa0cdcdf0058e2c8bb347fdff1db45ce0c7"
MUSDB18_MIRROR = f"https://huggingface.co/datasets/{MUSDB18_REPOSITORY}/resolve/{MUSDB18_REVISION}"
MUSDB18_EXCERPTS = (
    "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip"
)
STEMS = ("mixture", "drums", "bass", "other", "vocals")


def retry(operation):
    for attempt in range(5):
        try:
            return operation()
        except OSError as exc:
            if attempt == 4 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in {408, 429}):
                raise
            sleep(0.5 * (attempt + 1))


def download_file(url, path):
    with urlopen(url, timeout=35) as source, path.open("wb") as target:
        shutil.copyfileobj(source, target, 1024 * 1024)


class RemoteZip(io.RawIOBase):
    """Seekable HTTP ZIP input that downloads only requested byte ranges."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.start, self.buffer, self.length = self.fetch("bytes=-65536")

    def fetch(self, range_header):
        request = Request(self.url, headers={"Range": range_header, "Accept-Encoding": "identity"})
        return retry(lambda: self.read_range(request))

    @staticmethod
    def read_range(request):
        with urlopen(request, timeout=35) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise OSError("Archive server did not honor the byte-range request")
            start, end, length = map(int, match.groups())
            contents = response.read(end - start + 1)
            if len(contents) != end - start + 1:
                raise OSError("Archive server returned an incomplete byte range")
            return start, contents, length

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = max(0, (0, self.position, self.length)[whence] + offset)
        return self.position

    def read(self, size=-1):
        available = self.length - self.position
        count = max(0, available if size < 0 else min(available, size))
        if count == 0:
            return b""
        start = self.position
        end = start + count
        if not self.start <= start <= end <= self.start + len(self.buffer):
            stop = min(self.length, max(end, start + 131072))
            self.start, self.buffer, length = self.fetch(f"bytes={start}-{stop - 1}")
            if length != self.length or self.start != start or len(self.buffer) < count:
                raise OSError("Archive server returned a different byte range")
        self.position = end
        return self.buffer[start - self.start:end - self.start]


def media_metadata(path):
    response = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
        "stream=codec_name,sample_rate,channels,duration:format=duration", "-of", "json", str(path),
    ])
    return json.loads(response)


def verified_media(path, rate, channels, stream_count):
    metadata = media_metadata(path)
    streams = metadata["streams"]
    if len(streams) != stream_count or any(
        int(s["sample_rate"]) != rate or s["channels"] != channels for s in streams
    ):
        raise ValueError(f"Unexpected audio layout in {path}")
    return metadata


def librispeech(archive, output):
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != LIBRISPEECH_MD5:
        raise ValueError("LibriSpeech test-clean MD5 does not match OpenSLR")
    by_speaker = defaultdict(list)
    random = Random(SEED)
    with tarfile.open(archive, "r:gz") as source:
        for item in source.getmembers():
            parts = PurePosixPath(item.name).parts
            if item.isfile() and len(parts) == 5 and parts[1] == "test-clean" and parts[-1].endswith(".flac"):
                by_speaker[parts[2]].append(item)
        speakers = sorted(random.sample(sorted(by_speaker), 10))
        selection = [item for speaker in speakers for item in random.sample(
            sorted(by_speaker[speaker], key=lambda entry: entry.name), 2)]
        entries = []
        for item in sorted(selection, key=lambda entry: entry.offset_data):
            name = PurePosixPath(item.name).name
            with source.extractfile(item) as audio, (output / name).open("wb") as destination:
                shutil.copyfileobj(audio, destination)
            entries.append((name, item.name))
    return sorted(entries)


def timit(source, output):
    by_speaker = defaultdict(dict)
    pattern = re.compile(r"(?:^|/)TEST/(DR[1-8])/([^/]+)/(S[IX]\d+)\.WAV$", re.I)
    for item in sorted(source.namelist()):
        match = pattern.search(item)
        if match:
            dialect, speaker, sentence = (part.upper() for part in match.groups())
            by_speaker[(dialect, speaker)].setdefault(sentence, item)
    random = Random(SEED)
    chosen = []
    for dialect in sorted({dialect for dialect, _ in by_speaker}):
        speakers = sorted(key for key in by_speaker if key[0] == dialect)
        chosen.extend(random.sample(speakers, 2))
    if len(chosen) < 20:
        remaining = sorted(set(by_speaker).difference(chosen))
        chosen.extend(random.sample(remaining, 20 - len(chosen)))
    entries = []
    for dialect, speaker in sorted(chosen):
        options = by_speaker[dialect, speaker]
        sentence = random.choice(sorted(options))
        member = options[sentence]
        name = f"{dialect}-{speaker}-{sentence}.wav"
        (output / name).write_bytes(source.read(member))
        entries.append((name, member))
    return entries


def musdb18(source, output):
    entries = []
    for member in music_selection(source.namelist()):
        name = PurePosixPath(member).name
        with source.open(member) as audio, (output / name).open("wb") as destination:
            shutil.copyfileobj(audio, destination)
        entries.append((name, member))
    return entries


def music_selection(paths):
    eligible = sorted(item for item in paths if "/test/" in f"/{item}" and item.endswith(".stem.mp4")
                      and not PurePosixPath(item).name.startswith("._"))
    return sorted(Random(SEED).sample(eligible, 3))


def mirror_tracks(output):
    index_url = f"https://huggingface.co/api/datasets/{MUSDB18_REPOSITORY}/tree/{MUSDB18_REVISION}/test"

    def read_index():
        with urlopen(index_url, timeout=25) as source:
            return json.load(source)

    files = {entry["path"]: entry for entry in retry(read_index)}

    def download(member):
        name = PurePosixPath(member).name
        path = output / name
        url = f"{MUSDB18_MIRROR}/{quote(member)}"

        def transfer():
            download_file(url, path)
            if path.stat().st_size != files[member]["size"]:
                raise OSError(f"Incomplete download for {name}")
            with path.open("rb") as source:
                file_hash = hashlib.file_digest(source, "sha256").hexdigest()
            if file_hash != files[member]["lfs"]["oid"]:
                raise OSError(f"SHA-256 mismatch for {name}")

        retry(transfer)
        return name, member

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(download, music_selection(files)))


def prepare(corpus, archive, root):
    folder, rate, channels, streams, url, selection = {
        "librispeech": ("librispeech", 16000, 1, 1, LIBRISPEECH_SOURCE,
                        "OpenSLR test-clean; two utterances per speaker from ten speakers"),
        "timit": ("timit", 16000, 1, 1, TIMIT_SOURCE,
                  "TIMIT TEST; one SI/SX utterance per speaker from twenty speakers"),
        "musdb18": ("musdb18", 44100, 2, 5, MUSDB18_SOURCE,
                    "MUSDB18 test; three full-length songs, five audio streams each"),
        "musdb18-excerpts": ("musdb18_excerpts", 44100, 2, 5, MUSDB18_EXCERPTS,
                            "Official MUSDB18-7 test excerpts; three songs, five audio streams each"),
    }[corpus]
    root.mkdir(exist_ok=True, parents=True)
    destination = root / folder
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    with TemporaryDirectory(dir=root) as staging:
        output = Path(staging) / folder
        output.mkdir()
        if corpus == "librispeech":
            items = librispeech(archive, output)
        elif corpus == "musdb18" and archive is None:
            items = mirror_tracks(output)
        else:
            with ZipFile(archive) as bundle:
                items = timit(bundle, output) if corpus == "timit" else musdb18(bundle, output)
        expected = 20 if corpus in {"timit", "librispeech"} else 3
        if len(items) != expected:
            raise ValueError(f"Expected {expected} files, selected {len(items)}")

        records = []
        for name, member in items:
            path = output / name
            metadata = verified_media(path, rate, channels, streams)
            if corpus == "musdb18" and float(metadata["format"]["duration"]) < 30:
                raise ValueError(f"Expected a full-length MUSDB18 track in {name}")
            with path.open("rb") as audio:
                digest = hashlib.file_digest(audio, "sha256").hexdigest()
            for stream, info in enumerate(metadata["streams"]):
                records.append({
                    "file": name, "archive_member": member, "stream": stream,
                    "stem": STEMS[stream] if streams == 5 else None,
                    "rate_hz": rate, "channels": channels, "codec": info["codec_name"],
                    "seconds": float(info.get("duration", metadata["format"]["duration"])),
                    "sha256": digest,
                })
        manifest = {"dataset": corpus, "source": url, "selection": selection,
                    "seed": SEED, "recordings": records}
        if corpus == "musdb18" and archive is None:
            manifest["mirror"] = MUSDB18_MIRROR
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Prepared {len(items)} files ({len(records)} audio streams) in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["librispeech", "timit", "musdb18", "musdb18-excerpts"])
    parser.add_argument("--archive", type=Path, help="Use a local archive instead of downloading.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.archive:
        prepare(args.corpus, args.archive, args.data)
    elif args.corpus == "librispeech":
        with TemporaryDirectory() as scratch:
            archive = Path(scratch) / "test-clean.tar.gz"
            retry(lambda: download_file(LIBRISPEECH_ARCHIVE, archive))
            prepare(args.corpus, archive, args.data)
    elif args.corpus == "timit":
        with RemoteZip(TIMIT_SOURCE) as source:
            prepare(args.corpus, source, args.data)
    elif args.corpus == "musdb18":
        prepare(args.corpus, None, args.data)
    else:
        with TemporaryDirectory() as scratch:
            archive = Path(scratch) / "MUSDB18-7-STEMS.zip"
            retry(lambda: download_file(MUSDB18_EXCERPTS, archive))
            prepare(args.corpus, archive, args.data)


if __name__ == "__main__":
    main()
