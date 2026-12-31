"""Offline contract checks for native reconstruction from unposed photos."""

import csv
import hashlib
import json
import subprocess
import sys
import unittest

import agentic_gs as app
from pose_benchmark import ARCHIVE, summary
from profiles import POSE_FREE, COMPACT_SEEDS, check_codec


class PoseFreeTest(unittest.TestCase):
    def test_source_overlay(self):
        base = app.ROOT / "variants/pose-free"
        ref = app.ROOT / "reference"
        versions = json.loads((ref / "versions.json").read_text())
        with (ref / "pose-free-sources.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(POSE_FREE, {"pose-free-1s": 143, "pose-free-10s": 134})
        for name, trial in POSE_FREE.items():
            self.assertEqual(versions[name]["trial"], trial)
            files = {}
            for layer in ["common", name.removeprefix("pose-free-")]:
                root = base / layer
                for src in root.rglob("*"):
                    if src.is_file() and "__pycache__" not in src.parts:
                        key = src.relative_to(root).as_posix()
                        self.assertNotIn(key, files)
                        files[key] = src
            archived = [r for r in rows if r["profile"] == name]
            self.assertEqual(len(archived), len(files))
            for row in archived:
                src = files.pop(row["destination"])
                self.assertEqual(app.ROOT / row["path"], src)
                self.assertEqual(int(row["trial"]), trial)
                self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), row["sha256"])
            self.assertFalse(files)

    def test_scene_coverage(self):
        scenes = json.loads((ARCHIVE.parent / "scenes.json").read_text())
        with ARCHIVE.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 104)
        points = summary(rows, POSE_FREE, scenes, COMPACT_SEEDS)
        self.assertEqual([r["on_time"] for r in points], [52, 52])
        self.assertEqual([round(r["psnr"], 3) for r in points], [29.090, 29.699])
        self.assertEqual([round(r["seconds"], 3) for r in points], [0.911, 9.666])
        self.assertEqual([round(r["fps"]) for r in points], [1269, 1570])
        for bad in [rows[1:], rows + rows[:1], [dict(rows[0], registered=0), *rows[1:]]]:
            with self.assertRaises(ValueError):
                summary(bad, POSE_FREE, scenes, COMPACT_SEEDS)

    def test_cli_and_profile_isolation(self):
        cmd = [sys.executable, "-B", app.ROOT / "benchmark.py", "--reference",
               "--scenes", "garden", "--profiles", "pose-free-1s"]
        self.assertEqual(json.loads(subprocess.check_output(cmd))[0]["fits"], 4)
        self.assertEqual(json.loads(subprocess.check_output(cmd + ["--seed", "0"]))[0]["fits"], 1)
        for extra in (["--rates", "4000000"], ["compact"], ["fast"], ["--seed", "3"]):
            self.assertNotEqual(subprocess.run(cmd + extra, capture_output=True).returncode, 0)
        with self.assertRaises(ValueError):
            check_codec("pose-free-1s", 134)
