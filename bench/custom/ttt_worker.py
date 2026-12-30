"""Invoke the frozen feedforward evaluator. Only the worker child loads model.py."""

import sys
from pathlib import Path

H = Path(__file__).resolve().parents[1] / "harness/gaussian-splatting"
sys.path.insert(0, str(H))
from runtime import assigned_gpu, read
from evaluation import per_seed


def main():
    request, source, out = map(Path, sys.argv[1:])
    spec = read(request)
    gpu = spec["gpu"]
    with assigned_gpu(gpu) as uuid:
        if uuid != spec["uuid"]:
            raise ValueError("GPU identity changed")
        item = per_seed(
            "tttlrm-inference",
            source,
            out,
            gpu,
            uuid,
            spec["seed"],
            spec["scenes"],
            "dev",
        )
    if item["revision"] != spec["source_sha256"]:
        raise ValueError("Worker received a different source snapshot")


if __name__ == "__main__":
    main()
