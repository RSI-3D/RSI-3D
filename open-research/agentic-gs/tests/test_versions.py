"""Release identities, CLI selectors and shared-fit behavior."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark as bench
import profiles


class ReleaseTest(unittest.TestCase):
    def test_source_manifest(self):
        versions = json.loads((bench.REF / "versions.json").read_text())
        with (bench.REF / "source-files.csv").open() as handle:
            entries = list(csv.DictReader(handle))
        paths = set()
        for entry in entries:
            name = entry["profile"]
            path = Path(entry["path"])
            self.assertNotIn(path, paths)
            paths.add(path)
            self.assertEqual(path.parent, Path("variants") / name)
            self.assertEqual(int(entry["trial"]), profiles.TRIAL[name])
            self.assertEqual(versions[name]["trial"], profiles.TRIAL[name])
            self.assertEqual(
                sha256((bench.ROOT / path).read_bytes()).hexdigest(), entry["sha256"]
            )
        self.assertEqual(len(paths), 122)
        self.assertEqual(sum(p.parent.name == "light" for p in paths), 51)
        light = versions["light"]
        self.assertEqual(light["implementation"], "Solo17")
        self.assertEqual(light["starting_trial"], versions["1s"]["trial"])
        self.assertEqual(light["mode"], "shared")

    def test_fast_group_and_legacy_codec(self):
        cmd = [
            sys.executable,
            "-B",
            str(bench.ROOT / "benchmark.py"),
            "--reference",
            "--profiles",
        ]
        fast = json.loads(subprocess.check_output(cmd + ["fast"]))
        explicit = json.loads(subprocess.check_output(cmd + list(profiles.PROFILES)))
        self.assertEqual(fast, explicit)
        self.assertEqual(set(fast), {"0.5s", "1s", "10s"})
        self.assertNotEqual(
            subprocess.run(cmd + ["fast", "1s"], capture_output=True).returncode, 0
        )
        for profile, trial in [("d6", 6), ("light", 6), ("light", None)]:
            with self.assertRaisesRegex(ValueError, "archived decoder"):
                profiles.check_codec(profile, trial)
        profiles.check_codec(profiles.canonical_profile("Solo17"), 17)

    def test_one_fit_for_eleven_streams(self):
        def fake_fit(*cmd):
            self.assertEqual(cmd[:2], ("compress", "--rates"))
            self.assertEqual(cmd[2 : cmd.index("--scene")], profiles.RATES)
            group = cmd[cmd.index("--out") + 1]
            for target in profiles.RATES:
                (group / f"light-{target}").mkdir(parents=True)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench, "cli", side_effect=fake_fit) as run,
        ):
            args = SimpleNamespace(
                out=Path(tmp), data=Path(tmp), summarize_only=False, seed=0
            )
            bench.fit_rates(args, "garden", profiles.RATES)
            self.assertEqual(len(list((args.out / "garden").iterdir())), 11)
            bench.fit_rates(args, "garden", profiles.RATES)
            run.assert_called_once()
