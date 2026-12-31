"""Compact regression tests. No GPU, external image data or pycolmap needed."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import agentic_gs as app
from compact import photo_split
from compact_benchmark import read_archive, summary
from profiles import COMPACT, COMPACT_RATES, COMPACT_SEEDS, check_codec


class CompactTest(unittest.TestCase):
    def test_pinned_sources(self):
        ref = app.ROOT / "reference"
        versions = json.loads((ref / "versions.json").read_text())
        with (ref / "compact-sources.csv").open() as f:
            manifest = list(csv.DictReader(f))
        files = set()
        targets = set()
        for r in manifest:
            profile = r["profile"]
            self.assertEqual(int(r["trial"]), COMPACT[profile])
            self.assertEqual(versions[profile]["trial"], COMPACT[profile])
            layer = Path(r["path"])
            self.assertEqual(layer.parts[:2], ("variants", "compact"))
            self.assertIn(layer.parts[2], ("common", profile[8:]))
            self.assertEqual(layer.relative_to(*layer.parts[:3]).as_posix(), r["destination"])
            self.assertNotIn((profile, r["destination"]), targets)
            targets.add((profile, r["destination"]))
            self.assertEqual(sha256((app.ROOT / layer).read_bytes()).hexdigest(), r["sha256"])
            files.add(app.ROOT / layer)
        self.assertEqual(files, {p for p in (app.ROOT / "variants/compact").rglob("*")
                                 if p.is_file() and "__pycache__" not in p.parts})
        for profile in COMPACT:
            for f in ("front/solve.py", "gs/independent.py", "gs/build.py", "gs/inference.cu"):
                self.assertIn((profile, f), targets)

    def test_grid_and_retries(self):
        ref = app.ROOT / "reference"
        scenes = json.loads((ref / "scenes.json").read_text())
        rows = read_archive()
        self.assertEqual(len(rows), 780)
        self.assertEqual(sum(int(r["views"]) for r in rows), 22680)
        self.assertEqual(sum(int(r["attempts"]) for r in rows), 781)
        for r in rows:
            self.assertEqual(int(r["views"]), scenes[r["scene"]]["held_views"])
            self.assertEqual(len(r["model_sha256"]), 64)
            self.assertAlmostEqual(float(r["file_s"]), sum(float(r[k]) for k in
                                   ("upload_s", "geometry_s", "fit_encode_s")))
        means = summary(rows, scenes, COMPACT_SEEDS)
        self.assertEqual(len(means), len(COMPACT) * len(COMPACT_RATES))
        with (ref / "compact-summary.csv").open() as f:
            expected = list(csv.DictReader(f))
        self.assertEqual({(r["profile"], int(r["target_bytes"])) for r in expected},
                         {(n, b) for n in COMPACT for b in COMPACT_RATES})
        for r in means:
            e, = [a for a in expected if a["profile"] == r["profile"]
                  and int(a["target_bytes"]) == r["target_bytes"]]
            for k in r.keys() - {"profile"}:
                self.assertAlmostEqual(float(e[k]), r[k])
            self.assertEqual(r["seeds_in_limits"], 3 if (r["trial"], r["target_bytes"]) ==
                             (89, 4000000) else 4)
        with self.assertRaises(ValueError):
            summary(rows[1:], scenes, COMPACT_SEEDS)
        with self.assertRaises(ValueError):
            summary(rows + rows[:1], scenes, COMPACT_SEEDS)

    def test_split_keeps_held_views_and_ignores_colmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for i in range(19):
                (root / "images" / f"view_{i:02}.jpg").touch()
            orders = set()
            for seed in COMPACT_SEEDS:
                mapping, names, train, held = photo_split(root, seed)
                orders.add(tuple(mapping[n] for n in names))
                self.assertEqual([mapping[n] for n in held], ["view_00.jpg", "view_08.jpg", "view_16.jpg"])
                self.assertTrue(set(held).isdisjoint(train))
                self.assertEqual(set(names), set(held) | set(train))
                self.assertEqual(photo_split(root, seed, True)[2], names)
            self.assertEqual(len(orders), 4)

    def test_decoder_selection(self):
        with self.assertRaises(ValueError):
            check_codec("compact-1s", 131)
        with tempfile.TemporaryDirectory() as tmp:
            stream = Path(tmp) / "scene.bin"
            stream.write_bytes(b"AGS1")
            with self.assertRaisesRegex(ValueError, "Compact decoder"):
                app.model_path(stream, None)

    def test_reference_subset(self):
        base = [sys.executable, "-B", app.ROOT / "benchmark.py", "--reference", "--profiles",
                "compact-0.5s", "--scenes", "garden", "--rates", "8000000"]
        point, = json.loads(subprocess.check_output([*base, "--four-seeds"]))
        self.assertEqual(point["files"], 4)
        self.assertIsNone(point["seeds_in_limits"])
        for extra in (["--seed", "3"], ["--rates", "400000"], ["--four-seeds", "--seed", "0"]):
            self.assertNotEqual(subprocess.run(base + extra, capture_output=True).returncode, 0)
