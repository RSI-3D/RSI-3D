"""Control reuse and cold-start behavior with a deterministic worker double."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluation
from runtime import read, save
from suite import CARDS, VERSION


class Calibration(unittest.TestCase):
    def test_resume_and_gpu_isolation(self):
        calls = []

        def fake(task, source, path, gpu, uuid, seed, scenes, which):
            calls.append((uuid, which, seed))
            path.mkdir(parents=True, exist_ok=True)
            result = dict(
                version=VERSION,
                task=task,
                revision=CARDS[task]["baseline_source_sha256"],
                seed=seed,
                split=which,
                gpu=uuid,
                rows=[
                    dict(
                        scene=s,
                        seconds=2 + seed,
                        views=4,
                        psnr=28.0,
                        ssim=0.9,
                        lpips=0.1,
                    )
                    for s in scenes
                ],
            )
            save(path / "result.json", result)
            return result

        with (
            tempfile.TemporaryDirectory() as temp,
            mock.patch.object(evaluation, "HOME", Path(temp)),
            mock.patch.object(evaluation, "fingerprint", return_value="test-stamp"),
            mock.patch.object(evaluation, "per_seed", fake),
        ):
            t = "fastgs-training"
            self.assertRaises(
                FileNotFoundError, evaluation.refs, t, "dev", 0, "A", False
            )
            main, _, stats = evaluation.refs(t, "dev", 0, "A")
            self.assertEqual([c[-1] for c in calls], list(range(5)))
            self.assertEqual(stats["means"]["room"]["seconds"], 4.0)
            self.assertEqual(evaluation.refs(t, "replay", 0, "A")[0], main)
            (main / "seed-2.json").unlink()
            evaluation.refs(t, "dev", 0, "A")
            self.assertEqual(len(calls), 5)
            (main / "seed-2.json").unlink()
            (main / "seed-2/rep-0/result.json").unlink()
            evaluation.refs(t, "dev", 0, "A")
            self.assertEqual(calls[-1], ("A", "dev", 2))
            self.assertEqual(len(calls), 6)
            self.assertNotEqual(evaluation.refs(t, "dev", 1, "B")[0], main)
            self.assertEqual(len(calls), 11)
            f = main / "seed-0.json"
            record = read(f)
            record["gpu"] = "B"
            save(f, record)
            self.assertRaises(ValueError, evaluation.refs, t, "dev", 0, "A")
            perf = "perf-gs-quality"
            self.assertNotEqual(
                evaluation.refs(perf, "dev", 0, "A")[0],
                evaluation.refs(perf, "replay", 0, "A")[0],
            )
            self.assertEqual(len(calls), 21)
