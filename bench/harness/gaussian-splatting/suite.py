"""RSI-3D Bench v1 task definitions and split resolver."""

from runtime import HOME, STATIC, read
from track_paths import CARDS_DIR, H

VERSION = "RSI-3D-Bench-v1"
CALIBRATION_SEEDS = (0, 1, 2, 3, 4)
EVALUATION_SEEDS = {"dev": (0,), "replay": (1, 2, 3), "test": (1, 2, 3)}
FLOORS = {"psnr": 0.05, "ssim": 0.001, "lpips": 0.002}
DL = {"tttlrm"}
SPEC = {
    "fastgs-training": ("fastgs", "seconds", "static", ["static"]),
    "freetimegs-training": ("freetimegs", "seconds", "dynamic", ["coffee", "beef"]),
    "perf-gs-quality": ("balanced", "psnr", "static", ["static"]),
    "scaffold-rendering": (
        "scaffold",
        "ms_per_frame",
        "static",
        ["static", "scaffold"],
    ),
    "fastgs-rendering": ("render", "ms_per_frame", "static", ["static", "fastgs"]),
    "omg4-pruning": ("omg4", "gaussians", "dynamic", ["coffee", "beef"]),
    "tttlrm-inference": (
        "tttlrm",
        "seconds",
        "feedforward",
        ["posed", "ttt-model", "ff-support"],
    ),
    "tttlrm-memory": (
        "tttlrm",
        "peak_GiB",
        "feedforward",
        ["posed", "ttt-model", "ff-support"],
    ),
}
CARDS = {t: read(CARDS_DIR / t / "task.json") for t in SPEC}
TASK_SPECS = TASKS = {
    t: (m, metric, CARDS[t]["hours"], STATIC / CARDS[t]["source"])
    for t, (m, metric, _, _) in SPEC.items()
}


def packages(task):
    return list(
        dict.fromkeys(
            ["env-static", "env-" + SPEC[task][2], "perceptual", *SPEC[task][3]]
        )
    )


def python_root(task):
    return HOME / "runtime" / SPEC[task][2]


def dev_scenes(method):
    if method in DL:
        ids = HOME / "dev/posed/ids.json"
        frozen = read(H / "conf/posed-dev.json")
        if ids.exists() and read(ids) != frozen:
            raise ValueError("Wrong DL3DV Dev manifest")
        return frozen
    if method in ("omg4", "freetimegs"):
        return ["coffee", "beef"]
    return ["room", "garden", "truck"]


def split(task, which):
    import re

    m = TASKS[task][0]
    if which not in EVALUATION_SEEDS:
        raise ValueError(which)
    default = dev_scenes(m)
    if which == "test":
        spec = HOME / "test/split.json"
        if not spec.is_file():
            raise ValueError(
                "Test needs an independent local split. See bench/docs/gaussian-splatting/DATA.md. For a three-seed Dev replay use --split replay."
            )
        family = {"feedforward": "posed", "static": "static", "dynamic": "dynamic"}[
            SPEC[task][2]
        ]
        names = read(spec).get(family)
        if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            raise ValueError(f"Provide a list under {family} in test/split.json")
        if len(names) != CARDS[task]["test_scenes"] or {n.lower() for n in names} & {
            n.lower() for n in default
        }:
            raise ValueError(
                "Test must be disjoint from Dev and have the declared scene count"
            )
    else:
        names = default
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in names
    ):
        raise ValueError("Invalid scene IDs")
    return names
