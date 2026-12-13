"""Unit and sanity tests for core fireflywm building blocks."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fireflywm import audio, bch, transforms, watermark

PAYLOAD = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text(encoding="utf-8").split())))


class TestTransforms(unittest.TestCase):
    def test_forward_inverse_identity(self):
        rng = np.random.default_rng(42)
        subframes = rng.standard_normal((25, transforms.SIZE))
        reconstructed = transforms.inverse(transforms.forward(subframes))
        max_err = float(np.max(np.abs(subframes - reconstructed)))
        self.assertLess(max_err, 1e-12, f"DCT-DHT roundtrip error too large: {max_err}")

    def test_orthogonality_scaling(self):
        # FORWARD = DHT @ DCT; DCT is orthonormal, unnormalized DHT has DHT^T @ DHT = N * I.
        gram = transforms.FORWARD.T @ transforms.FORWARD
        np.testing.assert_allclose(gram, transforms.SIZE * np.eye(transforms.SIZE), atol=1e-12)


class TestBCH(unittest.TestCase):
    def test_encode_decode_clean(self):
        self.assertEqual(len(PAYLOAD), bch.PAYLOAD)
        cw = bch.encode(PAYLOAD)
        self.assertEqual(len(cw), bch.N)
        decoded, corrected = bch.decode(cw)
        self.assertEqual(decoded, PAYLOAD)
        self.assertEqual(corrected, 0)

    def test_corrects_up_to_46_errors(self):
        cw = list(bch.encode(PAYLOAD))
        rng = np.random.default_rng(123)
        for n_err in (1, 15, 30, bch.T):
            corrupted = cw.copy()
            for pos in rng.choice(bch.N, size=n_err, replace=False):
                corrupted[pos] ^= 1
            decoded, corrected = bch.decode(tuple(corrupted))
            self.assertEqual(decoded, PAYLOAD, f"Failed to recover {n_err} errors")
            self.assertEqual(corrected, n_err)

    def test_fails_beyond_t_errors(self):
        cw = list(bch.encode(PAYLOAD))
        # Flip 60 well-separated bits (well past t=46 bounded-distance radius)
        rng = np.random.default_rng(999)
        for pos in rng.choice(bch.N, size=60, replace=False):
            cw[pos] ^= 1
        _, corrected = bch.decode(tuple(cw))
        self.assertIsNone(corrected)


class TestWatermarkEndToEnd(unittest.TestCase):
    def setUp(self):
        self.sample_wav = ROOT / "data/noizeus/sp01.wav"
        self.cover = audio.read_channel(self.sample_wav, 0)

    def test_embed_extract_stored_and_reselect(self):
        plan = watermark.prepare(self.cover, 8000, "speech", PAYLOAD)
        marked, key = watermark.embed(plan, 0.01)
        self.assertGreater(watermark.snr(self.cover, marked), 20.0)
        for mode in ("stored", "reselect"):
            det = watermark.extract(marked, key, selection=mode, threshold="block")
            self.assertEqual(det.payload, PAYLOAD)
            self.assertEqual(det.corrected, 0)

    def test_key_leakage_control_reproducible(self):
        plan = watermark.prepare(self.cover, 8000, "speech", PAYLOAD)
        _, key = watermark.embed(plan, 0.0001)
        # Unwatermarked original audio + detection key still recovers full payload
        det_cover = watermark.extract(self.cover, key, selection="stored", threshold="block")
        self.assertEqual(det_cover.payload, PAYLOAD)
        # Audio-free synthetic singular values [4, 3, 2, 1]
        synthetic = np.tile((4.0, 3.0, 2.0, 1.0), (len(key.offsets), 1))
        payload_syn, _, _ = watermark.decode_singular_values(key, synthetic, "block")
        self.assertEqual(payload_syn, PAYLOAD)

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_wav = tmp_path / "marked.wav"
            key_npz = tmp_path / "key.npz"
            out_txt = tmp_path / "extracted.txt"
            subprocess.run(
                [sys.executable, "-m", "fireflywm.cli", "embed",
                 str(self.sample_wav), str(out_wav), "--key", str(key_npz), "--alpha", "0.01"],
                cwd=ROOT, check=True, capture_output=True,
            )
            subprocess.run(
                [sys.executable, "-m", "fireflywm.cli", "extract",
                 str(out_wav), str(out_txt), "--key", str(key_npz)],
                cwd=ROOT, check=True, capture_output=True,
            )
            recovered = tuple(map(int, "".join(out_txt.read_text(encoding="utf-8").split())))
            self.assertEqual(recovered, PAYLOAD)


if __name__ == "__main__":
    unittest.main(verbosity=2)
