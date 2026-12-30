"""Diagnostics from Dev measurements. These never select a revision or read Test data."""

import statistics

from suite import CARDS, DL, FLOORS, TASK_SPECS


def effect(task, revision, passed, objective, references=(), *, replay=False):
    unit = TASK_SPECS[task][1]
    original = revision == CARDS[task]["baseline_source_sha256"]
    neutral = 0.0 if unit == "psnr" else 1.0
    delta = None if objective is None else objective - neutral
    # This is descriptive. It never changes the eligibility gates or raw score.
    spread = {}
    for ref in references:
        for r in ref["rows"]:
            if "ms_per_frame_sd" in r:
                spread.setdefault(r["scene"], []).append(
                    r["ms_per_frame_sd"] / r["ms_per_frame"]
                )
    variation = {k: statistics.mean(v) for k, v in spread.items()}
    if not passed or delta is None:
        status = "ineligible"
    elif original:
        status = "unmodified"
    elif abs(delta) <= 1e-12:
        status = "unchanged"
    elif delta < 0:
        status = "regression"
    elif variation and delta <= statistics.mean(variation.values()):
        status = "within_reference_variation"
    else:
        status = "positive_observation"
    return dict(
        eligible=passed,
        source_modified=not original,
        metric=unit,
        unit="dB" if unit == "psnr" else "ratio",
        objective=objective,
        gain_over_neutral=delta,
        reference_same_gpu_cv=variation,
        effect=status,
        validation="three_seed" if replay else "dev_seed_0",
    )


def projected_quality(task, rows, frozen, scenes):
    """Estimate the margin if the Dev 0 quality delta were constant across seeds."""
    data = [{r["scene"]: r for r in ref["rows"]} for ref in frozen]
    measured = {row["scene"]: row for row in rows}

    def value(records, sc, k):
        return (
            statistics.mean(records[x][k] for x in scenes)
            if sc == "all"
            else records[sc][k]
        )

    quality = {}
    for sc in ["all"] if TASK_SPECS[task][0] in DL else scenes:
        quality[sc] = {}
        for key in FLOORS:
            sd = statistics.stdev(value(data[j], sc, key) for j in (1, 2, 3))
            shift = value(measured, sc, key) - value(data[0], sc, key)
            quality[sc][key] = sd + (-shift if key == "lpips" else shift)
    return dict(
        basis="Dev only. Assumes the seed-0 quality delta persists across seeds 1–3.",
        diagnostic_only=True,
        estimated_quality_margins=quality,
    )
