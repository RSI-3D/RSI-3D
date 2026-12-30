"""Offline regression checks. Editor tests use Bubblewrap but no GPU, network or model."""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

CUSTOM = Path(__file__).resolve().parents[1]
ROOT = CUSTOM.parents[1]
sys.path[:0] = [str(CUSTOM), str(CUSTOM.parent / "harness/gaussian-splatting")]
from judge import assess, bindings, summarize
from source import snapshot
from task import definition, validate


class CustomTasks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.task = self.home / "research"

    def cli(self, *args, fail=False):
        p = subprocess.run(
            [ROOT / "rsi", "custom", *args],
            cwd=self.home,
            env=dict(
                os.environ, RSI_HOME=str(self.home / "empty"), EDITOR_ONLY="local-test"
            ),
            capture_output=True,
            text=True,
            timeout=35,
        )
        if bool(p.returncode) != fail:
            logs = [
                (f.name, f.read_text(errors="replace")[-500:])
                for f in self.home.rglob("*.log")
            ]
            logs += [
                (f.name, f.read_text(errors="replace")[-700:])
                for f in self.home.rglob("agent.jsonl")
            ]
            self.fail((p.stdout, p.stderr, logs))
        return p.stdout

    def test_tttlrm(self):
        self.cli("init", self.task, "--scene-count", "2")
        self.cli("validate", self.task)
        spec, ids = definition(self.task)
        self.assertEqual(len(spec["scenes"]), 2)
        self.assertEqual(spec["engine"], "tttlrm")
        self.assertEqual(
            ids["baseline"],
            json.loads(
                (
                    ROOT / "bench/tasks/gaussian-splatting/tttlrm-inference/task.json"
                ).read_text()
            )["baseline_source_sha256"],
        )
        compare = runpy.run_path(str(self.task / "evaluate.py"))["evaluate"]
        row = dict(seconds=2, psnr=26, ssim=0.8, lpips=0.12, peak_GiB=16)
        x, y = spec["scenes"]
        request = dict(
            scenes=[x, y],
            reference={x: row, y: row},
            candidate={x: dict(row, seconds=1), y: dict(row, seconds=0.5)},
        )
        report = compare(request)
        self.assertEqual(report["metrics"]["speedup"], 3)
        request["candidate"][x]["psnr"] = 25
        bad = assess(spec, [x, y], 0, compare(request))
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["margins"][x]["delta_psnr.min"], -0.9)
        for change in (
            dict(scenes=["../../etc"]),
            dict(scenes=[x, x]),
            dict(replay_seeds=[1, 1]),
            dict(minutes=0),
            dict(constraints={"ms": {"min": 2, "max": 1}}),
        ):
            with self.assertRaises(ValueError):
                validate(dict(spec, **change))
        self.cli("init", self.task, fail=True)

    def test_all_gs_profiles(self):
        for name in ("0.5s", "1s", "10s", "light"):
            folder = self.home / name
            self.cli("init", folder, "--template", "agentic-gs", "--profile", name)
            spec, ids = definition(folder)
            self.assertEqual(len(spec["scenes"]), 13)
            self.assertEqual(spec["parameters"]["profile"], name)
            self.assertTrue((folder / "baseline/rsi_model.py").is_file())
            self.assertTrue((folder / "support/benchmark.py").is_file())
            self.assertFalse(any(folder.rglob("*.so")))
            self.assertTrue(ids["support"])

    def test_scene_mount_keeps_python_visible(self):
        args = SimpleNamespace(
            venv=Path("/data/lab/runtime/static"), data=self.home, vgg=None
        )
        ro, env = bindings(args, self.home, None, 0)
        destinations = {str(dst) for _, dst in ro}
        self.assertEqual(env["RSI_DATA"], "/dev-data")
        self.assertIn("/dev-data", destinations)
        self.assertIn(str(args.venv), destinations)
        self.assertNotIn("/data", destinations)
        args.venv = Path("/opt/python")
        ro, _ = bindings(args, self.home, None, 0)
        self.assertIn("/data", {str(dst) for _, dst in ro})

    def test_named_scene_pilot(self):
        flags = ["--template", "agentic-gs", "--profile", "1s", "--scene", "garden"]
        self.cli("init", self.task, *flags)
        self.assertEqual(definition(self.task)[0]["scenes"], ["garden"])
        self.cli("init", self.home / "bad", *flags, "--scene", "unknown", fail=True)
        self.cli("init", self.home / "both", *flags, "--scene-count", "1", fail=True)

    def test_solo17_is_the_light_template(self):
        for name in ("light", "Solo17"):
            self.cli(
                "init", self.home / name, "--template", "agentic-gs", "--profile", name
            )
        cfg, identity = definition(self.home / "Solo17")
        self.assertEqual((cfg, identity), definition(self.home / "light"))
        self.assertEqual(cfg["objective"], "rd_score")
        self.assertEqual(cfg["parameters"]["profile"], "light")
        self.assertEqual(cfg["constraints"], {"coverage": {"min": 1}})
        self.assertIn("Solo17", (self.home / "light/instruction.md").read_text())
        self.assertTrue((self.home / "Solo17/baseline/prob.cpp").is_file())
        self.assertFalse((self.home / "light/baseline/entropy.cpp").exists())

    def test_validate_does_not_run_user_code(self):
        self.cli("init", self.task, "--scene-count", "1")
        (self.task / "evaluate.py").write_text("raise RuntimeError('not a runner')")
        checked = json.loads(self.cli("validate", self.task))
        self.assertEqual(checked["objective"], "speedup")
        self.assertEqual(checked["replay_seeds"], [1, 2, 3])
        self.assertEqual(checked["device"], "cuda")
        (self.task / "evaluate.py").write_text("def broken(")
        self.cli("validate", self.task, fail=True)

    @unittest.skipUnless(
        shutil.which("bwrap"), "Bubblewrap is required for the local runner"
    )
    def test_failed_constraint_stops_before_replay(self):
        source = self.home / "src"
        source.mkdir()
        (source / "model.py").write_text("pass")
        evaluator = self.home / "measure.py"
        evaluator.write_text("""import json,sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
assert request["seed"] == 0
Path(sys.argv[2]).write_text(json.dumps({"metrics":{"score":4},"scenes":{"dev":{"psnr":26.9}}}))
""")
        self.cli(
            "init",
            self.task,
            "--template",
            "python",
            "--baseline",
            source,
            "--evaluator",
            evaluator,
        )
        spec = json.loads((self.task / "task.json").read_text())
        spec["constraints"] = {"psnr": {"min": 27.0}}
        (self.task / "task.json").write_text(json.dumps(spec))
        out = self.home / "attempt"
        self.cli(
            "run",
            self.task,
            "--agent",
            "baseline",
            "--offline",
            "--out",
            out,
            fail=True,
        )
        receipt = json.loads(next((out / "dev/responses").glob("*.json")).read_text())
        self.assertFalse(receipt["eligible"])
        self.assertAlmostEqual(receipt["runs"][0]["margins"]["dev"]["psnr.min"], -0.1)
        self.assertFalse((out / "dev/nomination").exists())
        self.assertFalse((out / "final").exists())

    def test_snapshot(self):
        self.task.mkdir()
        f = self.task / "model.py"
        f.write_text("ok = 1")
        stored = self.home / "frozen"
        sha = snapshot(self.task, stored)
        f.write_text("ok = 2")
        self.assertEqual(snapshot(stored), sha)
        self.assertNotEqual(snapshot(self.task), sha)
        (self.task / "bad").symlink_to(stored)
        with self.assertRaises(ValueError):
            snapshot(self.task)

    def test_incomplete_measurements(self):
        cfg = dict(
            id="measure",
            objective="ms",
            direction="min",
            constraints={"size": {"max": 2}},
            dev_seed=0,
            replay_seeds=[1, 2],
        )

        def measure(seed, ms):
            return assess(
                cfg,
                ["one"],
                seed,
                dict(metrics=dict(ms=ms), scenes=dict(one=dict(size=1))),
            )

        for value in (None, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                measure(0, value)
        with self.assertRaises(ValueError):
            assess(
                cfg, ["a", "b"], 0, dict(metrics={"ms": 2}, scenes={"a": {"size": 0}})
            )
        with self.assertRaises(ValueError):
            summarize(cfg, [measure(1, 1)], "abc", "replay", None)
        result = summarize(cfg, [measure(1, 1), measure(2, 3)], "abc", "replay", None)
        self.assertEqual(result["objective"], 2)
        self.assertEqual(result["score"], -2)
        self.assertFalse(result["eligible"])

    @unittest.skipUnless(
        shutil.which("bwrap"), "Bubblewrap is required for the local runner"
    )
    def test_editor_freeze_selection_and_replay(self):
        baseline = self.home / "starter"
        baseline.mkdir()
        (baseline / "v.txt").write_text("5")
        measure = self.home / "measure.py"
        measure.write_text("""import sys,os,json
from pathlib import Path
assert "EDITOR_ONLY" not in os.environ
assert not Path("/dev/nvidiactl").exists()
req=json.loads(Path(sys.argv[1]).read_text())
assert Path(os.environ["RSI_DATA"], "v.txt").read_text()=="5"
v=int(Path("/src/v.txt").read_text())
Path(sys.argv[2]).write_text(json.dumps(dict(metrics=dict(score=v+req["seed"]),scenes={k:dict(loss=v) for k in req["scenes"]})))
""")
        self.cli(
            "init",
            self.task,
            "--template",
            "python",
            "--baseline",
            baseline,
            "--evaluator",
            measure,
        )
        cfg = json.loads((self.task / "task.json").read_text())
        cfg.update(scenes=["a", "b"], constraints={"loss": {"min": 2}}, direction="min")
        (self.task / "task.json").write_text(json.dumps(cfg))
        script = self.home / "edit.sh"
        script.write_text("""set -eu
test "$EDITOR_ONLY" = local-test
test -f /references/v.txt
test -f "$RSI_DATA/v.txt"
test ! -e /dev/nvidiactl
python /tools/check_submission.py
echo 1 >src/v.txt
python /tools/request.py
echo 2 >src/v.txt
python /tools/request.py a
echo 3 >src/v.txt
python /tools/request.py
echo 4 >src/v.txt
python /tools/request.py
echo 8 >src/v.txt
""")
        out = self.home / "out"
        self.cli(
            "run",
            self.task,
            "--out",
            out,
            "--agent",
            "script",
            "--script",
            script,
            "--references",
            baseline,
            "--data",
            baseline,
            "--pass-env",
            "EDITOR_ONLY",
            "--offline",
            "--minutes",
            "1",
        )
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["dev"]["attempt"], 3)
        self.assertEqual(summary["dev"]["objective"], 3)
        self.assertEqual(summary["dev"]["direction"], "min")
        self.assertEqual(summary["replay"]["objective"], 5)
        self.assertEqual(
            summary["replay"]["source_sha256"], summary["dev"]["source_sha256"]
        )
        self.assertEqual((out / "dev/nomination/v.txt").read_text().strip(), "3")
        self.assertNotIn("local-test", (out / "dev/run.json").read_text())
        self.cli(
            "evaluate",
            self.task,
            "--repo",
            out / "dev/nomination",
            "--data",
            baseline,
            "--out",
            self.home / "eval",
        )
        self.assertEqual(
            json.loads((self.home / "eval/result.json").read_text())["objective"], 3
        )
