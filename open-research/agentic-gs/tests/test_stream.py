"""CPU regression tests for the Agentic GS Stream release."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from variants.stream.clip import FRAMES, LENGTH, RATES, mbps, packets
from variants.stream.n3dv import H, W, load_rig
from variants.stream.player.lgs import HEADER, MAX_PACKET, parse
from variants.stream.reference import summarize, verify
from variants.stream.sender.lgs_packet import packet

ROOT = Path(__file__).resolve().parents[1]


def seed(**kwargs):
    return packet(0, 2, [0] * 3, [1] * 3, [0] * 12, absolute=bytes(20), **kwargs)


class StreamTest(unittest.TestCase):
    def test_offline_reproduction(self):
        result = verify()
        self.assertEqual(set(result), {str(rate) for rate in RATES})
        self.assertEqual(sum(r["frames"] for r in result.values()), 12600)
        self.assertAlmostEqual(result["100"]["psnr"], 33.021908137)
        self.assertAlmostEqual(result["100"]["actual_mbps"], 99.9974928)
        self.assertAlmostEqual(result["10"]["lpips"], 0.111466661)
        self.assertLess(result["100"]["worst_after_first_ms"], 1000 / 30)
        cmd = [sys.executable, "-B", "-S", ROOT / "agentic_gs.py", "stream", "--reference"]
        self.assertEqual(result, json.loads(subprocess.check_output(cmd)))

    def test_rate_and_individual_deadlines(self):
        rows = [
            dict(
                frame=t,
                payload_bytes=140,
                fit_ns=10_000_000,
                encode_ns=100_000,
                decode_ns=200_000,
                render_ns=300_000,
                psnr=30,
                ssim=0.9,
                lpips=0.1,
            )
            for t in range(FRAMES)
        ]
        rows[0]["fit_ns"] = 199_900_000
        self.assertEqual(summarize(rows, 10)["first_sender_ms"], 200)
        rows[1]["fit_ns"] = 33_233_334
        with self.assertRaisesRegex(ValueError, "deadline"):
            summarize(rows, 10)
        rows[1]["fit_ns"] = 33_233_333
        rows[1]["decode_ns"] = 6_000_000
        with self.assertRaisesRegex(ValueError, "Player"):
            summarize(rows, 10)
        self.assertEqual(mbps(125_000_000, FRAMES), 100)
        for row in rows:
            row["payload_bytes"] = 42_000
        with self.assertRaisesRegex(ValueError, "budget"):
            summarize(rows, 10)

    def test_packet_and_recording(self):
        for compression in (0, 6):
            blob = seed(compression=compression)
            _, body = parse(blob, 0)
            self.assertEqual(body, bytes(20))
            with self.assertRaises(ValueError):
                parse(blob, 1)
            with self.assertRaises(ValueError):
                parse(blob + b"x", 0)
            recording = LENGTH.pack(len(blob)) + blob
            self.assertEqual(list(packets(io.BytesIO(recording))), [(0, blob)])
            for bad in (b"", recording[:-1], recording + b"x", LENGTH.pack(MAX_PACKET + 1)):
                with self.assertRaises(ValueError):
                    list(packets(io.BytesIO(bad)))
        self.assertEqual(HEADER.size, 116)
        with self.assertRaises(ValueError):
            parse(seed(network=[float("nan")] * 91), 0)
        with self.assertRaises(ValueError):
            parse(seed(delta=bytes(10)), 0)

    def test_sorted_camera_rows_and_spinach_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "cook_spinach"
            scene.mkdir()
            pose = np.array([[0, 1, 0, 0, H * 2], [1, 0, 0, 0, W * 2], [0, 0, -1, 0, 1400.0]])
            rows = np.tile(np.r_[pose.ravel(), 1.0, 100.0], (21, 1))
            for i in range(21):
                (scene / f"cam{i:02d}.mp4").touch()
                rows[i, 3] = i
            np.save(scene / "poses_bounds.npy", rows)
            rig = load_rig(scene)
            self.assertEqual([p.stem for p in rig.files[1:]], [f"cam{i:02d}" for i in range(1, 20)])
            np.testing.assert_array_equal(rig.w2c[0], np.eye(4))
            self.assertEqual(rig.K[0, 0, 0], 700)
            scene = scene.rename(scene.with_name("cut_roasted_beef"))
            (scene / "cam04.mp4").unlink()
            with self.assertRaises(ValueError):
                load_rig(scene)
            np.save(scene / "poses_bounds.npy", np.delete(rows, 4, axis=0))
            rig = load_rig(scene)
            self.assertEqual(rig.files[4].stem, "cam05")
            self.assertEqual(rig.w2c[4, 0, 3], -5)
