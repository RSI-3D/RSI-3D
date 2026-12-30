"""Offline build of the inference-only rasterizer extension.

Runs once per seed inside the replay sandbox. Failures are non-fatal: the
renderer falls back to the stock extension when this build is unavailable.
"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/fastgs_torch_extensions")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

try:
    subprocess.check_call(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=os.path.join(here, "fastgs_mini"),
    )
except Exception as exc:  # pragma: no cover - depends on sandbox state
    print("fastgs_mini build skipped:", exc)
