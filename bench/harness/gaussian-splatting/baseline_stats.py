"""v1 Dev calibration: five independent baseline seeds, separate submission seeds."""

from statistics import mean, stdev

from scoring import index, value
from suite import CALIBRATION_SEEDS, FLOORS, TASK_SPECS


def statistics_for(task, scenes, records):
    if sorted(p["seed"] for p in records) != list(CALIBRATION_SEEDS):
        raise ValueError("Calibration requires seeds 0 through 4 exactly once")
    if (
        len({p["revision"] for p in records}) != 1
        or len({p["split"] for p in records}) != 1
    ):
        raise ValueError("Inconsistent calibration revision or split")
    if any(p["task"] != task for p in records):
        raise ValueError("Mixed calibration tasks")
    data = [index(p["rows"], scenes) for p in records]
    timing = "ms_per_frame" if TASK_SPECS[task][1] == "ms_per_frame" else "seconds"
    keys = (*FLOORS, timing)
    averages = {}
    deviations = {}
    for scene in scenes:
        if len({value(rows[scene], "views") for rows in data}) != 1:
            raise ValueError("Mismatched view counts across calibration seeds")
        columns = {k: [value(rows[scene], k) for rows in data] for k in keys}
        averages[scene] = {k: mean(v) for k, v in columns.items()}
        deviations[scene] = {k: stdev(v) for k, v in columns.items()}
    # DL3DV scores the scene average for each seed, then measures variation across seeds.
    all_values = {
        k: [mean(rows[s][k] for s in scenes) for rows in data] for k in FLOORS
    }
    averages["all"] = {k: mean(v) for k, v in all_values.items()}
    deviations["all"] = {k: stdev(v) for k, v in all_values.items()}
    return dict(
        calibration_seeds=list(CALIBRATION_SEEDS), means=averages, deviations=deviations
    )


def check_statistics(task, scenes, records):
    expected = statistics_for(task, scenes, records)
    for p in records:
        if any(p.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "Frozen summary differs from the five baseline observations"
            )
