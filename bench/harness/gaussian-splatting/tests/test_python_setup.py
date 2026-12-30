"""Build plans and offline prerequisite checks for a fresh checkout."""

import unittest
from unittest.mock import patch

import python_setup as setup
from track_paths import BASELINES
from suite import TASKS


class RuntimeChoice(unittest.TestCase):
    def test_select_needed_profiles(self):
        for name in (
            "fastgs-rendering",
            "scaffold-rendering",
            "perf-gs-quality",
            "fastgs-training",
        ):
            self.assertEqual(setup.required_profiles([name]), ["static"])
        self.assertEqual(
            setup.required_profiles(["tttlrm-inference"]), ["static", "feedforward"]
        )
        self.assertEqual(
            setup.required_profiles(["omg4-pruning"]), ["static", "dynamic"]
        )
        self.assertEqual(setup.required_profiles(TASKS), list(setup.PROFILES))

    def test_shared_knn_native_sources(self):
        fast = BASELINES / "fastgs-train/submodules/simple-knn"
        scaffold = BASELINES / "Scaffold-GS/submodules/simple-knn"

        def names(root):
            return {
                p.name
                for p in root.iterdir()
                if p.suffix in {".cu", ".h", ".cpp", ".py"}
            }

        self.assertSetEqual(names(fast), names(scaffold))
        for name in names(fast):
            self.assertEqual(
                (fast / name).read_bytes().replace(b"#include <cfloat>\n", b""),
                (scaffold / name).read_bytes().replace(b"#include <cfloat>\n", b""),
            )
        self.assertIn(b"#include <cfloat>", (fast / "simple_knn.cu").read_bytes())

    def test_host_without_headers_or_venv(self):
        with (
            patch.object(setup, "system_issues", return_value=["missing Python.h"]),
            patch.object(setup.shutil, "which", return_value=None),
        ):
            with self.assertRaisesRegex(ValueError, "python3.10-dev"):
                setup.choose_provider("3.10", "auto")
        with (
            patch.object(setup, "system_issues", return_value=["venv cannot seed pip"]),
            patch.object(setup.shutil, "which", return_value="/bin/uv"),
        ):
            self.assertEqual(setup.choose_provider("3.12", "auto"), "uv")
            with self.assertRaisesRegex(ValueError, "python3.12-venv"):
                setup.choose_provider("3.12", "system")

    def test_existing_runtimes_do_not_need_rebuilding(self):
        with (
            patch.object(setup, "installed", return_value=True),
            patch.object(setup, "choose_provider", side_effect=AssertionError),
        ):
            self.assertEqual(setup.check_build(["static"]), {})
