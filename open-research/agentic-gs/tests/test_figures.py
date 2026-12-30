"""Check project-page chart values against the released scene records on CPU."""

import csv
from statistics import fmean
import unittest

import benchmark as bench


def plot_data(name):
    with (bench.REF / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class ChartTest(unittest.TestCase):
    def test_published_points(self):
        snapshots = bench.archived()
        speed = plot_data("training-comparison.csv")
        light = plot_data("size-comparison.csv")
        datasets = {
            "All 13 scenes": "",
            "Mip-NeRF 360": "mip_nerf360/",
            "Tanks & Temples": "tandt/",
            "Deep Blending": "db/",
        }
        for label, folder in datasets.items():
            scenes = [s for s, info in bench.SCENES.items() if info["path"].startswith(folder)]
            records = [r for r in snapshots if r["scene"] in scenes]
            for profile in bench.PROFILES:
                with self.subTest(dataset=label, profile=profile):
                    (point,) = [
                        r
                        for r in speed
                        if r["dataset"] == label and r["method"] == f"Agentic GS Fast ({profile[:-1]} s)"
                    ]
                    source = [r for r in records if r["profile"] == profile]
                    self.assertEqual(len(source), int(point["scenes"]))
                    self.assertEqual(point["submission"], f"#{bench.TRIAL[profile]}")
                    for field, column in (
                        ("seconds", "mean_training_seconds"),
                        ("psnr", "mean_psnr_db"),
                        ("ssim", "mean_ssim"),
                        ("lpips", "mean_lpips"),
                        ("gaussians", "mean_gaussians"),
                    ):
                        self.assertAlmostEqual(
                            fmean(r[field] for r in source), float(point[column]), places=9
                        )
            series = [r for r in light if r["dataset"] == label and r["method"] == "Agentic GS Light"]
            self.assertEqual([round(float(r["setting"]) * 1e6) for r in series], list(bench.RATES))
            for point, cap in zip(series, bench.RATES):
                with self.subTest(dataset=label, cap=cap):
                    source = [r for r in records if r.get("target_bytes") == cap]
                    self.assertEqual(len(source), len(scenes))
                    self.assertAlmostEqual(
                        fmean(r["model_bytes"] for r in source) / 1e6, float(point["size_MB"]), places=9
                    )
                    for key in bench.METRICS:
                        self.assertAlmostEqual(
                            fmean(r[key] for r in source), float(point[key]), places=9
                        )
