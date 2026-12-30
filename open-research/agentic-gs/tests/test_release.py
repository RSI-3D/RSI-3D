"""Offline integrity and protocol regression checks. No model or GPU required."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

import agentic_gs as app
import benchmark as bench
import dataset
import rsi_package


class SceneTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sparse = self.root / "sparse/0"
        self.sparse.mkdir(parents=True)
        frames = self.root / "images"
        frames.mkdir()
        # Deliberately downscale the photos without editing the intrinsics.
        (self.sparse / "cameras.bin").write_bytes(
            struct.pack("<QiiQQ4d", 1, 1, 1, 32, 24, 18.0, 18.0, 16.0, 12.0)
        )
        with (self.sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 10))
            for i in reversed(range(10)):
                name = f"view{i:02d}.png"
                Image.new("RGB", (16, 12)).save(frames / name)
                f.write(struct.pack("<i7di", i + 1, 1, 0, 0, 0, i, 0, 0, 1))
                f.write(name.encode() + bytes(9))
        with (self.sparse / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", 6))
            for i, views in enumerate([[1], [9], [1, 2], [3], [4], [5]]):
                f.write(struct.pack("<QdddBBBdQ", i, i, 0.0, 1.0, 1, 2, i, 0.0, len(views)))
                for v in views:
                    f.write(struct.pack("<ii", v, 0))

    def test_split_and_round_trip(self):
        train, held = dataset.scene_split(self.root)
        self.assertEqual([c["id"] for c in held], [1, 9])
        self.assertEqual(len(train), 8)
        self.assertEqual(held, json.loads(json.dumps(held)))
        self.assertEqual(
            [held[0][k] for k in ("width", "height", "render_width", "render_height")], [32, 24, 16, 12]
        )
        all_views, none = dataset.scene_split(self.root, True)
        self.assertEqual((len(all_views), none), (10, []))

    def test_tracks(self):
        train, held = dataset.scene_split(self.root)
        xyz, rgb = dataset.cloud(self.sparse, {v["id"] for v in train})
        self.assertEqual(xyz[:, 0].tolist(), [2, 3, 4, 5])
        self.assertEqual(rgb[:, 2].tolist(), [2, 3, 4, 5])
        more, _ = dataset.cloud(self.sparse, {v["id"] for v in train + held})
        self.assertEqual(len(more), 6)
        old = dataset.cloud_hash(xyz, rgb)
        rgb[1, 0] = 6
        self.assertNotEqual(old, dataset.cloud_hash(xyz, rgb))

    def test_reject_distorted_camera(self):
        (self.sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ", 1, 1, 4, 32, 24))
        with self.assertRaisesRegex(ValueError, "Undistort"):
            dataset.read_cameras(self.sparse)


class PackageTest(unittest.TestCase):
    def test_binary_size_and_count(self):
        d = dict(
            format=rsi_package.VERSION, fields={"x": ["float16", [4, 3]]}, counts={"x": 1}, metadata={}
        )
        raw = json.dumps(d, separators=(",", ":")).encode()
        self.assertEqual(rsi_package.parse(raw).count, 3)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "manifest.json").write_bytes(raw)
            (model / "data.bin").write_bytes(bytes(24))
            self.assertEqual(rsi_package.inspect_package(model).size, 24)
            for k in (23, 25):
                (model / "data.bin").write_bytes(bytes(k))
                with self.assertRaises(ValueError):
                    rsi_package.inspect_package(model)

    def test_bad_payload_hash_fails_before_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model").mkdir()
            (d / "model/scene.bin").write_bytes(b"test")
            (d / "fit.json").write_text(
                json.dumps(dict(profile="light", hashes={"scene.bin": "wrong"}))
            )
            with self.assertRaisesRegex(ValueError, "checksum"):
                app.model_path(d, None)


class ScoresTest(unittest.TestCase):
    def test_log_area_and_gaps(self):
        rows = [
            dict(model_bytes=k, psnr=20 + i)
            for i, k in enumerate([500000, 1000000, 2000000, 4000000, 8000000])
        ]
        self.assertEqual(bench.areas(rows)["psnr"], 22)
        self.assertIsNone(bench.areas(rows[:-1]))
        self.assertIsNone(bench.areas(rows[:2] + rows[3:]))

    def test_reference(self):
        rows = bench.archived()
        self.assertEqual(len(rows), 13 * 14)
        self.assertEqual(sum(c["held_views"] for c in bench.SCENES.values()), 378)
        versions = json.loads((bench.REF / "versions.json").read_text())
        for r in rows:
            self.assertEqual(r["trial"], versions[r["profile"]]["trial"])
            self.assertEqual(r["views"], bench.SCENES[r["scene"]]["held_views"])
            if r["profile"] == "light":
                self.assertGreater(r["model_bytes"], 0)
                if r["target_bytes"] != 10_000_000:
                    self.assertLessEqual(r["model_bytes"], r["target_bytes"])
        over = [(r["scene"],r["model_bytes"]) for r in rows if r["profile"] == "light"
                and r["model_bytes"] > r["target_bytes"]]
        self.assertEqual(over, [("garden",10_063_181)])
        for s in bench.SCENES:
            self.assertEqual(
                sorted(r["target_bytes"] for r in rows if r["scene"] == s and r["profile"] == "light"),
                list(app.RATES),
            )
        summary = bench.summarize(rows)
        for k, score in (
            ("0.5s", 37.48150307033),
            ("1s", 50.91587445139),
            ("10s", 55.49390178717),
            ("rd", 85.63759575953404),
        ):
            self.assertAlmostEqual(summary[k]["score"], score, places=8)

    def test_light_sweep_and_source_alias(self):
        def reference(profile, *selection):
            output = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    app.ROOT / "benchmark.py",
                    "--reference",
                    "--profiles",
                    profile,
                    *selection,
                ]
            )
            return json.loads(output)

        light = reference("light")
        self.assertEqual(set(light), {"rd"} | {f"light-{cap}" for cap in app.RATES})
        self.assertEqual(sum(light[f"light-{cap}"]["scenes"] for cap in app.RATES), 143)
        self.assertAlmostEqual(light["rd"]["score"], 85.63759575953404, places=8)
        self.assertEqual(light, reference("solo17"))
        subset = reference("light", "--scenes", "garden", "--rates", "500000", "4000000")
        self.assertEqual(set(subset), {"light-500000", "light-4000000", "rd"})
        self.assertIsNone(subset["rd"]["score"])

    def test_overrun_is_visible(self):
        row = next(x for x in bench.archived() if x["profile"] == "1s")
        row.update(seconds=1.01, on_time=False)
        summary = bench.summarize([row])["1s"]
        self.assertIsNone(summary["score"])
        self.assertEqual(summary["over_budget"], [row["scene"]])
        self.assertEqual(summary["max_seconds"], 1.01)


if __name__ == "__main__":
    unittest.main()
