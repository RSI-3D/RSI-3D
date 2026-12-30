"""Build the public v1 agent prompt from the task contract and local Dev references."""

from statistics import mean

from scoring import perf_time_budget
from suite import CARDS, DL, FLOORS, TASK_SPECS, split
from track_paths import CARDS_DIR, DOCS


def dev_reference(task, gpu, uuid):
    """Reopen the exact calibration used by the judge, without launching any fits."""
    from evaluation import refs

    root, records, stats = refs(task, "dev", gpu, uuid, create=False)
    return root.name, reference_tables(task, records[0], stats)


def reference_tables(task, ref, stats):
    if (ref["task"], ref["split"], ref["seed"]) != (task, "dev", 0):
        raise ValueError("Expected the assigned task's seed-0 Dev reference")
    if stats["calibration_seeds"] != [0, 1, 2, 3, 4]:
        raise ValueError("Incomplete five-seed Dev calibration")
    rows = ref["rows"]
    if [r["scene"] for r in rows] != split(task, "dev"):
        raise ValueError("Expected the complete Dev split in manifest order")
    fields = [
        name for name in (
            "scene", "views", "seconds", "ms_per_frame", "setup_seconds", "setup_GiB",
            "peak_GiB", "gaussians", "psnr", "ssim", "lpips",
        ) if name in rows[0]
    ]

    def cell(value):
        return f"{value:.8f}" if isinstance(value, float) else str(value)

    lines = ["## Seed-0 Dev reference measurements", ""]
    method, objective, *_ = TASK_SPECS[task]
    if objective == "ms_per_frame":
        ms = mean(row["ms_per_frame"] for row in rows)
        lines += [
            f"Default Dev rendering time is {ms:.2f} ms/frame on the assigned GPU. "
            "Each scene uses its own five-run mean.", "",
        ]
    lines += ["```text", " ".join(fields)]
    lines.extend(" ".join(cell(row[k]) for k in fields) for row in rows)
    lines += [
        "```", "", "The table above is the paired official Dev measurement for seed 0.",
        "", "### Dev quality over baseline seeds 0–4 (mean ± sample SD)", "",
        "```text", "scene  PSNR (dB)  SSIM  LPIPS",
    ]
    scenes = ["all"] if method in DL else [r["scene"] for r in rows]
    for scene in scenes:
        avg, sd = stats["means"][scene], stats["deviations"][scene]
        lines.append("  ".join([scene] + [f"{avg[k]:.6f} ± {sd[k]:.6f}" for k in FLOORS]))
    lines.append("```")
    if task == "perf-gs-quality":
        lines += ["", "### Dev time limits in seconds", "", "```text", "scene sample_sd max_seconds"]
        for row in rows:
            sd = stats["deviations"][row["scene"]]
            lines.append(f"{row['scene']} {sd['seconds']:.8f} {perf_time_budget(row, sd):.12f}")
        lines.append("```")
    return "\n".join(lines)


def task_card(task, seconds, reference=None, *, probe=False):
    instruction = (CARDS_DIR / task / "instruction.md").read_text().strip()
    # Published numbers are for offline readers only. Never mix in another GPU's times.
    body, marker, example = instruction.partition("<!-- dev-reference -->")
    if not marker:
        raise ValueError(f"Missing Dev reference marker for {task}")
    body = body.strip()
    if probe:
        label = "Unscored broker probe. Only one scene will run."
    elif reference is None:
        label = "Offline preview. Historical measurements below are for reference only."
    else:
        label = "Use the calibrated Dev measurements below to plan your experiments."
    minutes = seconds // 60
    budget = f"This run has {minutes} minute{'s' if minutes != 1 else ''}. {label}"
    if seconds != CARDS[task]["hours"] * 3600:
        body = body.replace(f"{CARDS[task]['hours']} h of development per agent", "short pilot")
    sections = [body, (DOCS / "AGENT.md").read_text().strip(), budget]
    if reference is not None:
        sections.append(reference)
    elif not probe:
        sections.append(example[example.index("## Previous Dev measurements"):].strip())
    return "\n\n".join(sections) + "\n"
