import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assets
import suite
from baseline_stats import statistics_for
from dev_requests import InvalidRequest, consume
from evaluation import assemble, render_summary
from perf_clock import TimingFault
from perf_repeat import selection
from runtime import read, save
from scene_inputs import static_views
from submission import checkout, freeze_request
from suite import CARDS, TASKS, split

from track_paths import PUBLISHED
from rsi3d.scoring import evaluate



class Core(unittest.TestCase):
    def test_task_metadata(self):
        self.assertEqual(len(TASKS), 8)
        self.assertEqual(sum(s["hours"] for s in CARDS.values()), 19)
        for t, s in CARDS.items():
            self.assertEqual(s["version"], "v1")
            self.assertTrue(set(s["artifacts"]) <= set(suite.packages(t)))
            self.assertEqual(
                len(split(t, "dev")),
                {"static": 3, "dynamic": 2, "feedforward": 15}[suite.SPEC[t][2]],
            )
            self.assertEqual(split(t, "dev"), split(t, "replay"))

    def test_split_and_holdout(self):
        for n, want in [(311, (272, 39)), (185, (161, 24)), (251, (219, 32))]:
            a, b = static_views([f"img{i:04}.jpg" for i in range(n)])
            self.assertEqual((len(a), len(b)), want)
            self.assertFalse(set(a) & set(b))
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(suite, "HOME", Path(d)),
        ):
            path = Path(d) / "test/split.json"
            with self.assertRaises(ValueError):
                split("fastgs-training", "test")
            path.parent.mkdir()
            for bad in [["room", "a"], ["a", "a"], ["../a", "b"], ["x"]]:
                save(path, {"static": bad})
                with self.assertRaises(ValueError):
                    split("fastgs-training", "test")
            save(path, {"static": ["a", "b"]})
            self.assertEqual(split("fastgs-training", "test"), ["a", "b"])

    def test_immutable_pin_and_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t = "tttlrm-inference"
            checkout(t, d / "src")
            f = d / "src/model.py"
            original = f.read_bytes()
            self.assertEqual(
                freeze_request(t, d / "src", d / "frozen"),
                CARDS[t]["baseline_source_sha256"],
            )
            f.write_text("pass\n")
            self.assertEqual((d / "frozen/model.py").read_bytes(), original)
            (d / "src/bad.so").touch()
            with self.assertRaises(ValueError):
                freeze_request(t, d / "src", d / "invalid")

    def test_archive_and_full_final_path(self):
        files = list((PUBLISHED / "data/paired").glob("*/*.json"))
        self.assertEqual(len(files), 88)
        with (PUBLISHED / "data/results.csv").open(encoding="utf-8-sig") as f:
            scores = list(csv.DictReader(f))
        with (PUBLISHED / "data/index.csv").open() as f:
            index = list(csv.DictReader(f))
        saved = {(r["task"], r["agent"]): v for r, v in zip(index, scores, strict=True)}
        for p in files:
            record = read(p)
            expected = evaluate(record)
            row = saved[(record["task"], record["agent"])]
            self.assertAlmostEqual(expected["objective"], float(row["Hidden test mean"]), places=6)
            self.assertEqual(expected["passed"], bool(int(row["Passed hidden test"])))
            scenes = [f"scene{i}" for i in range(len(record["seeds"][0]["pairs"]))]
            task = record["task"]
            refs = [None]
            runs = []
            for s in record["seeds"]:

                def rows(role):
                    return [
                        dict(scene=scene, **pair[role])
                        for scene, pair in zip(scenes, s["pairs"])
                    ]

                refs.append(dict(rows=rows("baseline")))
                runs.append(
                    dict(
                        revision=s["source_sha256"],
                        gpu="local",
                        seed=s["seed"],
                        rows=rows("candidate"),
                    )
                )
            result = assemble(task, "test", scenes, refs, runs, {})
            for k, x in expected.items():
                self.assertEqual(result[k], x)
            if not result["passed"]:
                self.assertEqual(result["strict_points"], 0)

    def test_dev_replay_and_diagnostic(self):
        scenes = ["a", "b", "c"]
        t = "fastgs-training"

        def sample(seed, who, seconds):
            return dict(
                task=t,
                split="dev",
                seed=seed,
                revision=who,
                gpu="local",
                rows=[
                    dict(
                        scene=s,
                        views=3,
                        psnr=28,
                        ssim=0.90,
                        lpips=0.05,
                        seconds=seconds,
                    )
                    for s in scenes
                ],
            )

        refs = [sample(i, "control", 2.0) for i in range(5)]
        stats = statistics_for(t, scenes, refs)
        self.assertRaises(ValueError, statistics_for, t, scenes, refs[:4])
        r = assemble(t, "dev", scenes, refs, [sample(0, "code", 1.0)], stats)
        self.assertTrue(r["eligible"])
        self.assertEqual(r["score"], 2)
        self.assertEqual(r["scene_objectives"]["a"], 2)
        diagnostic = sample(0, "code", 1.0)
        diagnostic["rows"] = diagnostic["rows"][:1]
        self.assertFalse(
            assemble(t, "dev", ["a"], refs, [diagnostic], stats, True)["eligible"]
        )
        runs = [sample(i, "code", 1.0) for i in [1, 2, 3]]
        final = assemble(t, "replay", scenes, refs, runs, stats)
        self.assertEqual(final["objective"], 2)
        self.assertEqual(final["points"], 50)
        self.assertRaises(ValueError, evaluate, final["paired"])
        runs[0]["revision"] = "wrong"
        self.assertRaises(ValueError, assemble, t, "replay", scenes, refs, runs, stats)

    def test_sampling_policy(self):
        items = [dict(seconds=x, major_faults=0) for x in [1.01, 1, 1.02]]
        self.assertEqual(selection(items), 0)
        items[0]["seconds"] = 3
        self.assertIsNone(selection(items))
        self.assertRaises(
            TimingFault, selection, items + [dict(seconds=3, major_faults=0)] * 2
        )
        rows = [
            dict(rows=[dict(scene="a", ms_per_frame=i, setup_GiB=i, setup_seconds=i)])
            for i in range(1, 6)
        ]
        r = render_summary(rows)["rows"][0]
        self.assertEqual(
            (r["ms_per_frame"], r["setup_seconds"], r["setup_GiB"]), (3, 3, 5)
        )

    def test_request_validation(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "abc.json"
            save(q, dict(id="abc", scene="truck"))
            self.assertEqual(consume(q, "x", ["truck"], "abc"), ("abc", "truck"))
            save(q, dict(id="abc", scene="hidden"))
            with self.assertRaises(InvalidRequest):
                consume(q, "x", ["truck"], "abc")

    @unittest.skipUnless(
        shutil.which("zstd") and shutil.which("tar"), "requires archive tools"
    )
    def test_offline_install_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "input"
            src.mkdir()
            (src / "a").write_bytes(b"v1\n")
            file = d / "test.tar.zst"
            subprocess.run(["tar", "--zstd", "-cf", file, "-C", src, "."], check=True)
            e = dict(
                filename=file.name,
                root="dev/a",
                bytes=3,
                size=file.stat().st_size,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
            with (
                mock.patch.object(assets, "HOME", d / "data"),
                mock.patch.object(assets, "needed", return_value=["a"]),
                mock.patch.object(assets, "inventory", return_value={"a": e}),
            ):
                assets.install([], str(d))
                assets.install([], str(d))
                self.assertTrue(assets.installed("a", e))
                self.assertEqual((d / "data/dev/a/a").read_bytes(), b"v1\n")
                file.write_bytes(b"bad")
                self.assertRaises(ValueError, assets.install, [], str(d), True)


if __name__ == "__main__":
    unittest.main()
