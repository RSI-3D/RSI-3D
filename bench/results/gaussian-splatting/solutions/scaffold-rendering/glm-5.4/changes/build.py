"""Build the submitted CUDA rasterizer into the snapshot's source tree."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
package = root / "submodules" / "diff-gaussian-rasterization"
env = os.environ.copy()
env.setdefault("MAX_JOBS", "4")
subprocess.check_call(
    [sys.executable, str(package / "setup.py"), "build_ext", "--inplace"],
    cwd=package,
    env=env,
)
