"""Public distribution checks use only the standard library and never request downloads."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assets
import local_inputs as inputs
from suite import TASKS
from track_paths import ROOT, BASELINES, DOCS, H, PUBLISHED, RESOURCES


class ResearchEdition(unittest.TestCase):
    def test_plan_all_tasks(self):
        space = io.StringIO()
        with (
            contextlib.redirect_stdout(space),
            patch("urllib.request.urlopen", side_effect=AssertionError),
        ):
            inputs.plan(TASKS)
        for key, links in inputs.SOURCES.items():
            self.assertIn(key, assets.needed(TASKS))
            for entry in links:
                self.assertTrue(entry["url"].startswith("https://"))
                self.assertIn(entry["url"], space.getvalue())
        planned = {n for k in assets.needed(TASKS) for n in inputs.carried(k)}
        self.assertEqual(planned, set(inputs.BUNDLED))
        self.assertEqual(len(planned), 21)

    def test_bundled_scope(self):
        self.assertFalse((BASELINES / "dynamic/omg4/source/train.py").exists())
        self.assertFalse(
            (BASELINES / "tttlrm/upstream/data/dl3dv_eval_download.py").exists()
        )
        for name in inputs.BUNDLED:
            self.assertTrue(name.startswith(("weights/", "n3dv/")))
            self.assertNotIn("alexnet-owt", name)
            self.assertNotIn("vgg16-397", name)
        f = RESOURCES
        extras = {
            p.relative_to(f).as_posix() for p in f.rglob("*") if p.is_file()
        } - set(inputs.BUNDLED)
        self.assertTrue(extras <= {"README.md", ".gitignore"}, extras)
        for name in (
            "tttlrm/LICENSE.md",
            "freetimegs-training/LICENSE",
            "dependencies/Neural_3D_Video/LICENSE",
            "perf-gs-quality/NVIDIA-STBN/License.txt",
        ):
            self.assertGreater((DOCS / "notices" / name).stat().st_size, 500)

    def test_license_boundary(self):
        folder = ROOT / "LICENSES"
        scopes = json.loads((folder / "scope.json").read_text())
        titles = {
            "Apache-2.0": "Apache License",
            "CC-BY-4.0": "Attribution 4.0 International",
        }
        self.assertEqual(scopes.keys(), titles.keys())
        code, content = set(scopes["Apache-2.0"]), set(scopes["CC-BY-4.0"])
        self.assertTrue(code.isdisjoint(content))
        excluded = {"baselines", "assets", "native", "solutions", "third_party", "variants"}
        for license_id, paths in scopes.items():
            text = (folder / (license_id + ".txt")).read_text()
            self.assertTrue(text.lstrip().startswith(titles[license_id]))
            self.assertEqual(paths, sorted(set(paths)))
            for name in paths:
                path = ROOT / name
                self.assertTrue(path.is_file() and path.resolve().is_relative_to(ROOT))
                self.assertTrue(excluded.isdisjoint(path.relative_to(ROOT).parts), name)
        self.assertIn("rsi", code)
        self.assertIn("bench/custom/main.py", code)
        self.assertIn("README.md", content)
        for task in TASKS:
            base = f"bench/tasks/gaussian-splatting/{task}/"
            self.assertIn(base + "instruction.md", content)
            self.assertIn(base + "task.json", content)

    def test_notices_preserve_evaluated_source(self):
        rows = json.loads((PUBLISHED / "notice-map.json").read_text())
        restored = 0
        for name, expected in rows.items():
            path = ROOT / name
            data = path.read_bytes()
            if expected.get("notice") == "inria-2023":
                task, agent, changes, *rel = path.relative_to(PUBLISHED / "solutions").parts
                self.assertEqual(changes, "changes")
                baseline = (PUBLISHED / "solutions" / task / "baseline").joinpath(*rel)
                header, body = data.split(b"\n\n", 1)
                self.assertEqual(
                    header.splitlines(),
                    [line.rstrip() for line in baseline.read_bytes().splitlines()[:10]],
                    f"Incorrect attribution for {task}/{agent}",
                )
                self.assertNotIn(b"Copyright (C) 2023, Inria", body)
                restored += 1
            else:
                header, body = data.split(b"\n", 1)
                self.assertIn(b"Modified for RSI-3D Bench v1", header)
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected["distributed"])
            self.assertEqual(hashlib.sha256(body).hexdigest(), expected["original"])
        self.assertEqual(restored, 6)

    def test_wrong_weights_and_unsafe_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "source"
            src.write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "Wrong checkpoint digest"):
                inputs.take(src, folder / "copied", "0" * 64)
            scene = json.loads((H / "conf/posed-dev.json").read_text())[0]
            base = folder / "posed" / scene
            base.mkdir(parents=True)
            dest = folder / "out"
            dest.mkdir()
            ids = [i for i in range(24) if i % 8][:16]
            (base / "opencv_cameras.json").write_text(
                json.dumps(
                    dict(
                        fold_8_kmeans_16_input=ids,
                        frames=[{"file_path": "../../source"}] * 24,
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "Invalid image path"):
                inputs.posed(folder / "posed", dest)

    def test_local_checkpoint_changes_identity(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(assets, "HOME", Path(tmp)),
        ):
            dest = Path(tmp) / "dev/fastgs"
            dest.mkdir(parents=True)
            f = dest / "model.ply"
            f.write_bytes(b"a")
            assets.stamp_local("fastgs", dest)
            a = assets.identity("fastgs")
            self.assertEqual(a, assets.local_hash(dest))
            self.assertNotEqual(a, assets.inventory()["fastgs"]["sha256"])
            f.write_bytes(b"b")
            self.assertNotEqual(a, assets.local_hash(dest))
            assets.stamp_local("fastgs", dest)
            self.assertNotEqual(a, assets.identity("fastgs"))
