"""Check the public prompt, feedback and clock without GPU or model access."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import stdev
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import broker
from baseline_stats import statistics_for
from cards import reference_tables, task_card
from evaluation import assemble
from perf_clock import checked_fit, credited_seconds
from runtime import save
from suite import CARDS, split


def calibration(task):
    scenes = split(task, "dev")
    records = []
    for seed in range(5):
        rows = []
        for i, scene in enumerate(scenes):
            row = dict(scene=scene, views=5, psnr=30 + seed * 0.01, ssim=0.9, lpips=0.1)
            if task.endswith("-rendering"):
                row.update(ms_per_frame=1.0 + i, setup_seconds=1.0, setup_GiB=1.2)
            else:
                row.update(seconds=10.0 + i + seed, gaussians=12345)
                if task.startswith("tttlrm-"):
                    row.update(peak_GiB=4.0)
            rows.append(row)
        records.append(dict(task=task, split="dev", seed=seed, gpu="unit",
                            revision=CARDS[task]["baseline_source_sha256"], rows=rows,
                            private_host_field="PRIVATE_METADATA"))
    return scenes, records, statistics_for(task, scenes, records)


class Cards(unittest.TestCase):
    def test_all_live_cards(self):
        for task in CARDS:
            with self.subTest(task=task):
                scenes, refs, stats = calibration(task)
                tables = reference_tables(task, refs[0], stats)
                prompt = task_card(task, CARDS[task]["hours"] * 3600, tables)
                preview = task_card(task, CARDS[task]["hours"] * 3600)
                self.assertIn("Previous Dev measurements", preview)
                self.assertIn("Seed-0 Dev reference measurements", preview)
                self.assertNotIn("Previous Dev measurements", prompt)
                self.assertIn("RSI-3D Bench v1", prompt)
                self.assertNotIn("v3.", prompt)
                self.assertNotIn("PRIVATE_METADATA", prompt)
                self.assertNotIn("Calibration pending", prompt)
                self.assertEqual(prompt.count("Seed-0 Dev reference measurements"), 1)
                self.assertIn("max(0.10 dB, 3σ)", prompt)
                self.assertIn("failed_constraints", prompt)
                self.assertIn("three_seed_preview", prompt)
                for scene in scenes:
                    self.assertIn(scene + " 5 ", tables)
                self.assertEqual(tables.count("30.020000 ± 0.015811"),
                                 1 if task.startswith("tttlrm-") else len(scenes))
                if task == "perf-gs-quality":
                    self.assertIn("room 1.58113883 11.581138830084", tables)
                if task.endswith("-rendering"):
                    self.assertIn("2.00 ms/frame", tables)
                if task.startswith("tttlrm-"):
                    self.assertIn("peak_GiB", tables)
                    self.assertIn("all  30.020000", tables)
                self.assertNotIn("Seed-0 Dev reference measurements",
                                 task_card(task, 60, probe=True))

    def test_reject_wrong_split_or_seed(self):
        task = "fastgs-training"
        scenes, refs, stats = calibration(task)
        for patch in (dict(split="test"), dict(seed=1), dict(rows=refs[0]["rows"][:1])):
            with self.assertRaises(ValueError):
                reference_tables(task, {**refs[0], **patch}, stats)
        with self.assertRaises(ValueError):
            reference_tables(task, refs[0], dict(stats, calibration_seeds=[0, 1, 2]))

    def test_failed_and_passing_dev_feedback(self):
        task = "fastgs-training"
        scenes, refs, stats = calibration(task)
        for shift, valid in [(-0.08, False), (-0.02, True)]:
            rows = [dict(r, psnr=r["psnr"] + shift, seconds=r["seconds"] / 2)
                    for r in refs[0]["rows"]]
            run = dict(refs[0], revision="edited", rows=rows)
            reply = assemble(task, "dev", scenes, refs, [run], stats)
            self.assertEqual(reply["eligible"], valid)
            self.assertEqual(reply["paired_baseline"]["room"], refs[0]["rows"][0])
            self.assertEqual(reply["scene_objectives"]["room"], 2)
            self.assertEqual(reply["failed_constraints"], [] if valid else [
                dict(scene=s, metric="psnr", margin=reply["margins"][s]["psnr"])
                for s in scenes])
            preview = reply["three_seed_preview"]
            self.assertTrue(preview["diagnostic_only"])
            self.assertAlmostEqual(preview["estimated_quality_margins"]["room"]["psnr"],
                                   stdev([30.01, 30.02, 30.03]) + shift)
            self.assertAlmostEqual(reply["margins"]["room"]["psnr"], 0.05 + shift)
            self.assertEqual(reply["performance"]["eligible"], valid)
        diag = assemble(task, "dev", scenes[:1], refs, [dict(run, rows=rows[:1])],
                        stats, diagnostic=True)
        self.assertEqual(list(diag["paired_baseline"]), scenes[:1])
        self.assertNotIn("three_seed_preview", diag)
        self.assertFalse(diag["eligible"])


class DevClock(unittest.TestCase):
    def test_perf_credits_survive_worker_cleanup(self):
        def launch(dest, control):
            i = 1 if control else 2 if dest.name.endswith("-retry") else 0
            return dict(seconds=[9, 12, 8][i], major_faults=[128, 0, 0][i],
                        pressure_seconds={})
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp)
            credit = seed / "clock-credit-room.json"
            with tempfile.TemporaryDirectory(dir=tmp) as worker:
                dest, report = checked_fit(Path(worker), "room", launch, 10, 1.5, credit)
                self.assertEqual(dest.name, "room-retry")
                self.assertEqual(report["seconds"], 8)
            self.assertAlmostEqual(credited_seconds(seed), 1.5 + report["credit_seconds"])
            self.assertGreaterEqual(credited_seconds(seed), 10.5)

    def test_judge_credit_crosses_original_deadline(self):
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("judge", 0.1), 0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder / "clock-credit-room.json", dict(earned=0, started=40))
            with mock.patch.object(broker.time, "monotonic", side_effect=[40, 40, 41]):
                broker.wait_for_judge(proc, 40.1, folder)
            self.assertEqual(proc.wait.call_count, 2)
            with mock.patch.object(broker.time, "monotonic", side_effect=[40, 41]):
                with self.assertRaises(TimeoutError):
                    broker.wait_for_judge(proc, 40.1)
