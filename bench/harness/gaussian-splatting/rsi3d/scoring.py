"""Scoring for one paired GS Track submission. Standard library only."""

import math
from statistics import mean, stdev

QUALITY = {"psnr": 0.10, "ssim": 0.002, "lpips": 0.002}
FIELDS = {
    "fastgs-training": "seconds",
    "freetimegs-training": "seconds",
    "perf-gs-quality": "psnr",
    "scaffold-rendering": "ms_per_frame",
    "fastgs-rendering": "ms_per_frame",
    "omg4-pruning": "gaussians",
    "tttlrm-inference": "seconds",
    "tttlrm-memory": "peak_GiB",
}
EPS = 1e-12


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def points(task, value):
    """Normalize a task mean, before any optional penalty for missing a gate."""
    field = FIELDS[task]
    require(math.isfinite(value), "non-finite objective")
    if field == "psnr":
        return 100 * (1 - 10 ** (-value / 10))
    require(value > 0, "non-positive ratio")
    return 100 * (1 - 1 / value)


def evaluate(record, *, scene_count=None):
    """Compute objectives, signed margins, and the hidden verdict from paired data."""
    task, seeds = record["task"], record["seeds"]
    field = FIELDS[task]
    n = (
        scene_count
        if scene_count is not None
        else (10 if task.startswith("tttlrm-") else 2)
    )
    require(type(n) is int and n > 0, "empty split")
    require(
        [s["seed"] for s in seeds] == [1, 2, 3], "expected seeds 1, 2 and 3 in order"
    )
    require(
        all(s["source_sha256"] == record["source_sha256"] for s in seeds),
        "mixed revisions",
    )
    for seed in seeds:
        pairs = seed["pairs"]
        require(
            [p["scene"] for p in pairs] == list(range(1, n + 1)),
            "incomplete scene pairs",
        )
        for pair in pairs:
            for key in ("baseline", "candidate"):
                row = pair[key]
                for metric, val in row.items():
                    require(
                        type(val) in (int, float) and math.isfinite(val),
                        f"invalid {metric}",
                    )
                    if metric in ("seconds", "ms_per_frame", "peak_GiB", "gaussians"):
                        require(val > 0, f"non-positive {metric}")
                    if metric in ("setup_seconds", "setup_GiB", "lpips", "ssim"):
                        require(val >= 0, f"negative {metric}")

    def series(who, metric, idx=None):
        if idx is None:
            return [mean(p[who][metric] for p in s["pairs"]) for s in seeds]
        return [s["pairs"][idx][who][metric] for s in seeds]

    def objective(pairs):
        if field == "psnr":
            return mean(p["candidate"][field] - p["baseline"][field] for p in pairs)
        if field == "peak_GiB":
            return max(p["baseline"][field] for p in pairs) / max(
                p["candidate"][field] for p in pairs
            )
        return mean(p["baseline"][field] / p["candidate"][field] for p in pairs)

    values = [objective(s["pairs"]) for s in seeds]
    margins, deltas, tolerances = {}, {}, {}
    for metric, floor in QUALITY.items():
        baseline = series("baseline", metric)
        delta = mean(series("candidate", metric)) - mean(baseline)
        tolerance = max(floor, 3 * stdev(baseline))
        deltas[metric] = delta
        tolerances[metric] = tolerance
        margins[metric] = tolerance + (-delta if metric == "lpips" else delta)

    for i in range(n):
        key = f"scene-{i + 1}/"
        if task.startswith("tttlrm-"):
            margins[key + "psnr_guard"] = (
                mean(series("candidate", "psnr", i))
                - mean(series("baseline", "psnr", i))
                + 0.30
            )
        if field not in ("ms_per_frame", "psnr"):
            ratio = mean(objective([s["pairs"][i]]) for s in seeds)
            margins[key + "minimum_ratio"] = ratio - 0.95
        if field in ("psnr", "gaussians", "peak_GiB"):
            b = series("baseline", "seconds", i)
            if field == "psnr":
                cap = mean(b) + max(stdev(b), 0.05 * mean(b))
            else:
                cap = mean(b) * (1.20 if field == "gaussians" else 1.25)
            margins[key + "time_budget"] = cap - mean(series("candidate", "seconds", i))
        if field == "ms_per_frame":
            for metric, extra, cap in (
                ("setup_seconds", 10, 180),
                ("setup_GiB", 2, 20),
            ):
                b = series("baseline", metric, i)
                c = series("candidate", metric, i)
                margins[key + metric] = min(cap, mean(b) + extra) - mean(c)
                margins[key + metric + "_max"] = cap - max(c)

    failed = [key for key, margin in margins.items() if margin < -EPS]
    return dict(
        seed_objectives=values,
        objective=mean(values),
        delta=deltas,
        tolerance=tolerances,
        margins=margins,
        failed=failed,
        passed=not failed,
    )
