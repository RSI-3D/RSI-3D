"""Regression and negative checks. Run with python3 -m unittest discover -s tests."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi3d.archive import ROOT, lookup, paired, rebuild, table
from rsi3d.findings import study
from rsi3d.scoring import evaluate, points
from rsi3d.sources import checkout, filemap, revision


class Results(unittest.TestCase):
    def test_snapshot(self):
        leaderboard, details = rebuild()
        self.assertEqual((len(leaderboard), len(details)), (11, 88))
        self.assertEqual(sum(d["passed"] for d in details), 84)
        self.assertEqual(len(table("trajectories")), 1763)
        winner = max(leaderboard, key=lambda x: x["score"])
        self.assertEqual(winner["model"], "GPT-6.3 Astra")
        self.assertAlmostEqual(winner["score"], 76.53, places=2)
        self.assertEqual(sum(r["score"] > r["strict"] for r in leaderboard), 4)

    def test_outcome(self):
        got = study()
        self.assertEqual(got["same_order_all"], [429, 440])
        self.assertEqual(got["same_order_passing"], [391, 402])
        self.assertEqual(
            got["tttLRM_agents_with_expected_tradeoff_on_all_30_pairs"], 10
        )
        self.assertEqual(
            got["at_least_2x_and_three_quality_gains_on_every_scene"],
            [["Gemini 4 Carbon", "tttlrm-inference"]],
        )

    def test_normalization(self):
        self.assertEqual(points("fastgs-training", 2), 50)
        self.assertEqual(points("tttlrm-memory", 4), 75)
        self.assertAlmostEqual(points("perf-gs-quality", 1), 20.56717652757)

    def test_failure_counts(self):
        d = evaluate(paired(lookup("perf-gs-quality", "gemini-helium-xhigh")))
        self.assertFalse(d["passed"])
        self.assertTrue(any(t.endswith("time_budget") for t in d["failed"]))
        self.assertGreater(points("perf-gs-quality", d["objective"]), 0)

    def test_quality_spread(self):
        base = paired(lookup("fastgs-training", "gpt-6.3-astra"))
        for spread, tol in [(0.0, 0.10), (0.25, 0.75)]:
            rec = deepcopy(base)
            for i, s in enumerate(rec["seeds"]):
                for pair in s["pairs"]:
                    pair["baseline"]["psnr"] = 25 + (i - 1) * spread
                    pair["candidate"]["psnr"] = 25 - tol
            out = evaluate(rec)
            self.assertAlmostEqual(out["tolerance"]["psnr"], tol)
            self.assertNotIn("psnr", out["failed"])
            rec["seeds"][1]["pairs"][0]["candidate"]["psnr"] -= 0.01
            self.assertIn("psnr", evaluate(rec)["failed"])

    def test_broken_inputs(self):
        original = paired(lookup("fastgs-training", "gpt-6.3-astra"))
        for change in ("revision", "duplicate", "missing", "nan", "scene"):
            record = deepcopy(original)
            seed = record["seeds"][1]
            if change == "revision":
                seed["source_sha256"] = "different"
            if change == "duplicate":
                seed["seed"] = 1
            if change == "missing":
                record["seeds"].pop()
            if change == "nan":
                seed["pairs"][0]["candidate"]["psnr"] = float("nan")
            if change == "scene":
                seed["pairs"][1]["scene"] = 1
            with self.assertRaises(ValueError):
                evaluate(record)

    @unittest.skipUnless((ROOT / "solutions").is_dir(), "source edition only")
    def test_inria_header_is_kept_on_export(self):
        row = lookup("fastgs-training", "kimi-k3.2-flash")
        with TemporaryDirectory() as d:
            target = Path(d) / "export"
            checkout(ROOT, row, "effective", target)
            files = filemap(target)
            path = files[Path("train.py")]
            data = path.read_bytes()
            self.assertTrue(data.startswith(b"#\n# Copyright (C) 2023, Inria\n"))
            self.assertEqual(revision(files), row["source_sha256"])
            self.assertNotEqual(revision(files, archival=False), row["source_sha256"])
            # Neither altered attribution nor a modified body can use the registered digest.
            for altered in (data.replace(b"Inria", b"changed", 1), data + b"# edit\n"):
                path.write_bytes(altered)
                self.assertNotEqual(revision(files), row["source_sha256"])

    @unittest.skipUnless((ROOT / "solutions").is_dir(), "source edition only")
    def test_sources(self):
        rebuild(verify_sources=True)
        # The submitted overlay can omit files a frozen judge inherits from the baseline.
        row = next(r for r in table("index") if int(r["inherited_files"]))
        with TemporaryDirectory() as d:
            out = Path(d) / "code"
            digest = checkout(ROOT, row, "effective", out)
            self.assertEqual(digest, row["source_sha256"])
            self.assertEqual(revision(filemap(out)), digest)
            with self.assertRaises(ValueError):
                checkout(ROOT, row, "effective", out)
            src = Path(d) / "overlay"
            checkout(ROOT, row, "submitted", src)
            self.assertEqual(len(filemap(src)), int(row["submission_files"]))


if __name__ == "__main__":
    unittest.main()
