"""Standalone equivalent of ./rsi download. Requires only Python 3.10+ on Linux."""

import os
from pathlib import Path
import sys

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    cli = here.parents[1] / "harness" / here.name / "cli.py"
    os.execv(
        sys.executable, [sys.executable, "-IB", str(cli), "download", *sys.argv[1:]]
    )
