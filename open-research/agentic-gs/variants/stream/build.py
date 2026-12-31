# Modified for Agentic GS Stream by RSI-3D. See NOTICE.md for FreeTimeGS++ terms.
"""Build both CUDA libraries without linking the PyTorch C++ API."""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build_stream(arch, jobs):
    flags = ["nvcc", "-std=c++17", "--use_fast_math", f"-arch=sm_{arch}", "-Xcompiler=-fPIC"]
    sender = ROOT / "sender"
    player = ROOT / "player"
    units = {
        "SORT": "fit_ops.cu",
        "SCAN": "fit_ops.cu",
        "MAIN": "fit_ops.cu",
        "SWEEP": "sweep.cu",
        "CODEC": "codec.cu",
    }
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".compile-") as tmp:
        scratch = Path(tmp)

        def compile_unit(unit):
            obj = scratch / (unit + ".o")
            subprocess.run(
                flags
                + [
                    "-O0",
                    "--split-compile=8",
                    "-DBUILD_" + unit,
                    "-c",
                    sender / units[unit],
                    "-o",
                    obj,
                ],
                check=True,
            )
            return obj

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            objects = list(pool.map(compile_unit, units))
        fit = scratch / "fit_ops.so"
        display = scratch / "player.so"
        subprocess.run(flags + ["--shared", *objects, "-o", fit], check=True)
        subprocess.run(
            flags + ["-O3", "--shared", player / "player.cu", player / "display.cu", "-o", display],
            check=True,
        )
        fit.replace(sender / fit.name)
        display.replace(player / display.name)
    print(f"Built Agentic GS Stream sender and player for SM {arch}.")
