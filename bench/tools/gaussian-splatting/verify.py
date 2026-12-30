"""Offline integrity and historical result checks. No CUDA or external packages."""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from runtime import digest
from track_paths import ROOT, BASELINES, CARDS_DIR, DOCS, H, PUBLISHED, TOOLS
from submission import checkout, snapshot
from suite import CARDS


def verify():
    repo = ROOT
    file = repo / "SHA256SUMS"
    if not file.exists():
        raise ValueError("Missing code manifest")
    names = set()
    for line in file.read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = repo / name
        if (
            name in names
            or not p.resolve().is_relative_to(repo)
            or p.is_symlink()
            or not p.is_file()
            or digest(p) != expected
        ):
            raise ValueError(f"Source lock mismatch in {name}")
        names.add(name)
    for root in (BASELINES, CARDS_DIR, H, TOOLS, DOCS / "notices"):
        for f in root.rglob("*"):
            if (
                f.is_file()
                and "__pycache__" not in f.parts
                and str(f.relative_to(repo)) not in names
            ):
                raise ValueError(f"Unexpected file {f}")
    from local_inputs import BUNDLED, verify_bundle

    print("Verified", verify_bundle(BUNDLED), "in-tree resources.", flush=True)
    for task, spec in CARDS.items():
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            checkout(task, d / "editable")
            _, sha = snapshot(task, d / "editable", d)
            if sha != spec["baseline_source_sha256"]:
                raise ValueError(f"Baseline mismatch {task}")
    print(
        f"Verified {len(names)} files and {len(CARDS)} editable baseline identities.",
        flush=True,
    )
    subprocess.run(
        [sys.executable, "-B", "-m", "rsi3d", "verify", "--sources"],
        cwd=PUBLISHED,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        cwd=H,
        check=True,
    )


if __name__ == "__main__":
    verify()
