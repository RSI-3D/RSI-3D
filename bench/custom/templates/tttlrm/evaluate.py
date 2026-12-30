"""Run after the host judge measures both implementations. No candidate imports."""

import json
from pathlib import Path
from statistics import fmean
import sys


def compare(reference, candidate):
    # The host clock ends at sealed FP32 delivery, before quality evaluation.
    return {
        "speedup": reference["seconds"] / candidate["seconds"],
        "seconds": candidate["seconds"],
        "peak_GiB": candidate["peak_GiB"],
        "delta_psnr": candidate["psnr"] - reference["psnr"],
        "delta_ssim": candidate["ssim"] - reference["ssim"],
        "delta_lpips": candidate["lpips"] - reference["lpips"],
    }


def evaluate(request):
    scenes = {
        key: compare(request["reference"][key], request["candidate"][key])
        for key in request["scenes"]
    }
    # Change this aggregation for another objective, e.g. worst-scene speedup.
    metrics = {
        key: fmean(row[key] for row in scenes.values())
        for key in next(iter(scenes.values()))
    }
    return {"metrics": metrics, "scenes": scenes}


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(evaluate(request), allow_nan=False))
