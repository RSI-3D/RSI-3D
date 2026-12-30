"""Independent full Vulkan processes. Always judge the process at the median time."""

import math
import time

from perf_clock import TimingFault
from runtime import save

CLOCK = "perf-process-wall-ram-median-v3"
SPREAD = 0.05
FAULT_BURST = 32


def selection(samples):
    """Return the middle sample index, or None to collect two more observations."""
    if len(samples) not in (3, 5):
        raise ValueError("Expected three or five complete fits")
    elapsed = [x["seconds"] for x in samples]
    if not all(math.isfinite(v) and v > 0 for v in elapsed):
        raise ValueError("Invalid wall-clock sample")
    order = sorted(range(len(samples)), key=lambda j: elapsed[j])
    if len(order) == 3:
        if elapsed[order[-1]] > elapsed[order[0]] * (1 + SPREAD) or any(
            s["major_faults"] >= FAULT_BURST for s in samples
        ):
            return None
    elif (
        elapsed[order[3]] > elapsed[order[1]] * (1 + SPREAD)
        or sum(s["major_faults"] >= FAULT_BURST for s in samples) >= 3
    ):
        raise TimingFault("Unstable PERF-GS measurement after five repeats")
    return order[len(order) // 2]


def repeated_fit(folder, scene, launch, stage_s):
    report = dict(
        policy=CLOCK,
        stage_seconds=stage_s,
        attempts=[],
        spread_limit=SPREAD,
        fault_burst=FAULT_BURST,
        credit_seconds=0.0,
    )
    samples = report["attempts"]
    log = folder / f"host-{scene}.json"
    credit = folder / f"clock-credit-{scene}.json"
    for i in range(5):
        dest = folder / (scene if i == 0 else f"{scene}-repeat-{i + 1}")
        if i:
            save(
                credit,
                dict(
                    earned=stage_s + report["credit_seconds"], started=time.monotonic()
                ),
            )
        stats = launch(dest, False)
        stats["directory"] = dest.name
        samples.append(stats)
        if i:
            report["credit_seconds"] += stats["seconds"]
            save(credit, dict(earned=stage_s + report["credit_seconds"]))
        save(log, report)
        if len(samples) not in (3, 5):
            continue
        try:
            picked = selection(samples)
        except TimingFault:
            report["invalidated"] = True
            save(log, report)
            raise
        if picked is not None:
            winner = samples[picked]
            report.update(
                selected=winner["directory"],
                selected_index=picked,
                seconds=winner["seconds"],
            )
            save(log, report)
            return folder / winner["directory"], report
    raise TimingFault("No stable measurement")
