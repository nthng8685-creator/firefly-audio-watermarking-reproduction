"""Audio I/O and the signal-processing and StirMark-style test channels."""

from array import array
from math import sqrt
from pathlib import Path
from subprocess import PIPE, run
from sys import byteorder
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import butter, sosfilt

SPEECH = dict(zip("0ABCDEFGHIJKLMN", (
    "No attack", "Resampling", "Requantization (16–8–16)", "HPF (50 Hz)",
    "LPF (4 kHz)", "LPF (8 kHz)", "Amplitude scaling (0.9)",
    "Amplitude scaling (1.1)", "AWGN (30 dB)", "AWGN (20 dB)", "MP3 (64 kbps)",
    "MP3 (128 kbps)", "Jitter", "Echo (50 ms, 5%)", "Echo (500 ms, 20%)",
)))
MUSIC = dict(zip("0ABCDEFGHIJKLMNO", (
    "Nothing", "Flip Sample", "LSB Zero", "Invert", "AddNoise 100",
    "AddNoise 300", "AddBrumm 100", "AddBrumm 10100", "RC Highpass",
    "RC Lowpass", "Smooth 1", "Smooth 2", "Exchange", "Stat1", "FFT Invert",
    "Zero Cross",
)))
# Supplementary rows: the paper describes Flip Sample as flipping sample bits, which is closer to
# StirMark's BitChanger than to its FlippSample (which swaps sample groups); Zero Cross
# threshold is unspecified, so a milder threshold is also reported.
MUSIC["A2"] = "Flip bits (BitChanger)"
MUSIC["O2"] = "Zero Cross (threshold 300)"


def command(args, data=None, timeout=None):
    result = run(args, input=data, stdout=PIPE, stderr=PIPE, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"{args[0]} failed")
    return result.stdout


def ffmpeg(args, data=None):
    return command(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *args], data)


def pack(samples):
    data = array("f", samples)
    if byteorder != "little":
        data.byteswap()
    return data.tobytes()


def unpack(data):
    samples = array("f")
    samples.frombytes(data)
    if byteorder != "little":
        samples.byteswap()
    return samples


def raw_input(rate, channels):
    return ["-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0"]


def read_audio(path, stream=0, seconds=None):
    mapping = f"a:{stream}"
    meta = command(["ffprobe", "-v", "error", "-select_streams", mapping,
                    "-show_entries", "stream=sample_rate,channels",
                    "-of", "csv=p=0", str(path)]).decode().splitlines()
    if len(meta) != 1:
        raise ValueError(f"Missing audio stream {stream} in {path}")
    rate, channels = map(int, meta[0].split(","))
    duration = ["-t", str(seconds)] if seconds is not None else []
    data = ffmpeg(["-i", str(path), "-map", f"0:{mapping}", *duration, "-f", "f32le", "pipe:1"])
    interleaved = unpack(data)
    return rate, [interleaved[channel::channels] for channel in range(channels)]


def write_wave(path, rate, channels):
    if Path(path).suffix.lower() != ".wav":
        raise ValueError("Watermarked output must use a .wav extension")
    pcm = pack(x for frame in zip(*channels, strict=True) for x in frame)
    ffmpeg([*raw_input(rate, len(channels)), "-y", "-c:a", "pcm_f32le", str(path)], pcm)


def read_channel(path, stream=0):
    """Decode the first channel of a selected audio stream without downmixing."""
    pcm_data = ffmpeg(["-i", str(path), "-map", f"0:a:{stream}", "-af", "pan=mono|c0=c0",
                       "-f", "f32le", "pipe:1"])
    return np.frombuffer(pcm_data, dtype="<f4")


def resample(x, rate, intermediate):
    output = ffmpeg([*raw_input(rate, 1),
                     "-af", f"aresample={intermediate},aresample={rate}",
                     "-f", "f32le", "pipe:1"], pack(x))
    return unpack(output)[:len(x)]


def mp3(x, rate, kbps):
    # A seekable MP3 preserves encoder padding/delay via the LAME/Xing tag.
    # MPEG-2.5 at 8 kHz cannot represent 128 kbps, so encode at 16 kHz.
    codec_rate = max(rate, 16000) if kbps == 128 else rate
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "attack.mp3")
        ffmpeg([*raw_input(rate, 1), "-ar", str(codec_rate), "-c:a", "libmp3lame",
                "-b:a", f"{kbps}k", path], pack(x))
        return unpack(ffmpeg(["-i", path, "-ar", str(rate), "-f", "f32le", "pipe:1"]))[:len(x)]


def pcm(samples, bits=16):
    limit = 1 << (bits - 1)
    return np.clip(np.rint(samples * limit), -limit, limit - 1).astype(np.int16)


def butterworth(x, rate, cutoff, highpass):
    if cutoff >= rate / 2:
        return None
    return sosfilt(butter(2, cutoff, "highpass" if highpass else "lowpass", fs=rate, output="sos"), x)


def echo(x, rate, seconds, decay):
    delay = round(rate * seconds)
    output = x.copy()
    output[delay:] += decay * x[:-delay]
    return output


def jitter(x, random):
    blocks, tail = divmod(len(x), 100)
    positions = random.integers(0, 100, size=blocks)
    insert = random.integers(0, 2, size=blocks).astype(bool)
    keep = np.ones(len(x), dtype=bool)
    indices = np.arange(blocks) * 100 + positions
    keep[indices[~insert]] = False
    counts = keep.astype(np.int8)
    counts[indices[insert]] = 2
    return np.repeat(x, counts)


def standard_noise(x, random):
    dtype = np.float32 if x.dtype == np.float32 else np.float64
    return random.standard_normal(len(x), dtype=dtype)


def uniform_noise(x, random):
    dtype = np.float32 if x.dtype == np.float32 else np.float64
    return random.random(len(x), dtype=dtype) * 2 - 1


def wave_power(x):
    return float(np.einsum("i,i->", x, x, dtype=np.float64))


def awgn(x, db, noise):
    scale = sqrt(wave_power(x) / wave_power(noise)) * 10**(-db / 20)
    return x + scale * noise


def speech_attack(code, x, rate, seed):
    x = np.asarray(x)
    if code == "0":
        return x
    if code == "A":
        # Table 1: down to 8 kHz and back up. An 8 kHz source cannot be downsampled to 8 kHz,
        # so it makes the round trip through 16 kHz (this reproduces the paper's Table 3 SNR).
        return np.asarray(resample(x, rate, 8000 if rate == 16000 else 16000))
    if code == "B":
        return pcm(pcm(x) / 32768, 8) / 128
    if code in "CDE":
        return butterworth(x, rate, {"C": 50, "D": 4000, "E": 8000}[code], code == "C")
    if code in "FG":
        return (0.9 if code == "F" else 1.1) * x
    if code in "HI":
        return awgn(x, 30 if code == "H" else 20, standard_noise(x, np.random.default_rng(seed)))
    if code in "JK":
        return np.asarray(mp3(x, rate, 64 if code == "J" else 128))
    if code == "L":
        return jitter(x, np.random.default_rng(seed))
    if code in "MN":
        delay, gain = (0.05, 0.05) if code == "M" else (0.5, 0.2)
        return echo(x, rate, delay, gain)
    raise ValueError(f"Unknown speech attack {code}")


def add_noise(x, strength, noise):
    return x * (1 - strength / 32768) + strength * noise / 32768


# The paper gives noise and hum settings. The other parameterized attacks
# use the defaults printed by StirMark for Audio 1.3.2.
STIRMARK_ARGS = dict(zip("0ABCDEFGHIJKLMNO", (
    ("--Nothing",), ("--FlippSample", "10000", "2000", "6000"), ("--LSBZero",),
    ("--Invert",), ("--AddNoise", "100"), ("--AddNoise", "300"),
    ("--AddBrumm", "100", "50"), ("--AddBrumm", "10", "100"),
    ("--RC_HighPass", "150"), ("--RC_LowPass", "15000"), ("--Smooth",),
    ("--Smooth2",), ("--Exchange",), ("--Stat1",), ("--FFT_Invert", "1024"),
    ("--ZeroCross", "1000"),
)))
STIRMARK_ARGS["A2"] = ("--BitChanger", "1", "99.99")
STIRMARK_ARGS["O2"] = ("--ZeroCross", "300")


def stereo_pcm(left, right):
    stereo = np.empty((len(left), 2), dtype="<i2")
    stereo[:, 0] = pcm(left)
    stereo[:, 1] = pcm(right)
    return stereo.tobytes()


def read_stereo(path, stream=0):
    data = ffmpeg(["-i", str(path), "-map", f"0:a:{stream}", "-f", "f32le", "pipe:1"])
    return np.frombuffer(data, dtype="<f4").reshape(-1, 2)


def stirmark(code, stereo, binary):
    """Apply the official stereo benchmark and return the embedded channel."""
    attacked = command([binary, "-s", "44100", "-c", "2", "-b", "16", *STIRMARK_ARGS[code]],
                       stereo, timeout=90)
    if not attacked or len(attacked) % 4:
        raise ValueError(f"StirMark returned an invalid stereo PCM stream for {code}")
    left = np.frombuffer(attacked, dtype="<i2")[::2].astype(np.float32)
    return left / 32768
