import math
from statistics import mean

from suite import DL, FLOORS, TASK_SPECS


def value(row, key):
    v = row[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"Invalid {key}")
    if key in ("seconds", "peak_GiB", "gaussians", "ms_per_frame", "views") and v <= 0:
        raise ValueError(f"Invalid {key}")
    if key in ("ssim", "lpips", "setup_seconds", "setup_GiB") and v < 0:
        raise ValueError(f"Invalid {key}")
    return v


def perf_time_budget(ref, deviation):
    """Both splits use the paired time and the current calibration's timing SD."""
    seconds = value(ref, "seconds")
    sd = deviation.get("seconds", 0)
    if type(sd) not in (int, float) or not math.isfinite(sd) or sd < 0:
        raise ValueError("Invalid time standard deviation")
    return seconds + max(sd, 0.05 * seconds)


def index(rows, expected):
    result = {r["scene"]: r for r in rows}
    if len(rows) != len(result) or set(result) != set(expected) or not rows:
        raise ValueError("Incomplete, extra or repeated scene rows")
    return result


def score(
    task,
    reference,
    measured,
    scenes,
    deviations=None,
):
    method, objective, *_ = TASK_SPECS[task]
    refs = index(reference, scenes)
    runs = index(measured, scenes)
    margins = {}

    def margin(scene, name, v):
        margins.setdefault(scene, {})[name] = v

    def deviation(scene):
        return (deviations or {}).get(scene, {})

    def quality(scene, ref, obs):
        sd = deviation(scene)
        for key, floor in FLOORS.items():
            sigma = sd.get(key, 0)
            if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
                raise ValueError(f"Invalid {key} standard deviation")
            tol = max(floor, sigma)
            sign = -1 if key == "lpips" else 1
            margin(scene, key, tol + sign * (value(obs, key) - value(ref, key)))

    ratios = []
    for scene in scenes:
        ref, obs = refs[scene], runs[scene]
        if ref.get("timing_protocol") != obs.get("timing_protocol"):
            raise ValueError(f"Different measurement clocks for {scene}")
        if objective == "ms_per_frame" and ref.get("delivery_protocol") != obs.get(
            "delivery_protocol"
        ):
            raise ValueError(f"Different render timing protocols for {scene}")
        if ref.get("input_sha256") != obs.get("input_sha256"):
            raise ValueError(f"Different FastGS checkpoints for {scene}")
        if value(ref, "views") != value(obs, "views"):
            raise ValueError(f"View count mismatch for {scene}")
        if method in DL:
            margin(scene, "psnr_guard", 0.3 + value(obs, "psnr") - value(ref, "psnr"))
        else:
            quality(scene, ref, obs)
        if objective == "psnr":
            time_cap = perf_time_budget(ref, (deviations or {}).get(scene, {}))
            ratios.append(value(obs, "psnr") - value(ref, "psnr"))
            margin(scene, "time_budget", time_cap - value(obs, "seconds"))
        else:
            ratio = value(ref, objective) / value(obs, objective)
            ratios.append(ratio)
            if objective != "ms_per_frame":
                margin(scene, "minimum_ratio", ratio - 0.95)
        if objective in ("peak_GiB", "gaussians"):
            factor = {"gaussians": 1.20, "peak_GiB": 1.25}[objective]
            margin(
                scene,
                "time_budget",
                factor * value(ref, "seconds") - value(obs, "seconds"),
            )
        if objective == "gaussians":
            updates = obs["updates"]
            if type(updates) is not int or updates < 0:
                raise ValueError("Invalid update count")
            # An optimizer hook observes framework calls, not arbitrary numerical updates.
            # The host-measured fitting time above applies to every implementation.
        if objective == "ms_per_frame":
            margin(
                scene,
                "setup_seconds",
                min(180, value(ref, "setup_seconds") + 10)
                - value(obs, "setup_seconds"),
            )
            margin(
                scene,
                "setup_GiB",
                min(20, value(ref, "setup_GiB") + 2) - value(obs, "setup_GiB"),
            )
    if method in DL:
        rmean = {k: mean(value(r, k) for r in refs.values()) for k in FLOORS}
        omean = {k: mean(value(r, k) for r in runs.values()) for k in FLOORS}
        quality("all", rmean, omean)
    result = mean(ratios)
    if method == "tttlrm" and objective == "peak_GiB":
        result = max(value(r, objective) for r in refs.values()) / max(
            value(r, objective) for r in runs.values()
        )
    passed = all(v >= -1e-12 for row in margins.values() for v in row.values())
    return dict(
        passed=passed,
        score=result if passed else None,
        margins=margins,
        scene_objectives=dict(zip(scenes, ratios)),
    )
