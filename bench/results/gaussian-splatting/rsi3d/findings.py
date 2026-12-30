"""Check pairwise rankings and reproduce the descriptive results on the website."""

from collections import defaultdict
from itertools import combinations
from statistics import mean, median

from .archive import paired, table
from .scoring import FIELDS, evaluate, require


def study():
    trials = defaultdict(list)
    for row in table("trajectories"):
        trials[row["Task"], row["Agent"]].append(row)
    groups = defaultdict(list)
    histories = table("results")
    for row in histories:
        key = row["Task"], row["Agent"]
        first = next(
            float(t["Measured value"]) for t in trials[key] if t["Status"] == "ok"
        )
        groups[row["Task"]].append(
            (
                first,
                float(row["Dev result"]),
                float(row["Hidden test mean"]),
                row["Passed hidden test"] == "1",
            )
        )
    counts = [0, 0, 0, 0]
    for ref in table("findings"):
        values = groups[ref["Task"]]
        for passing, prefix in (
            (False, "Selected Dev vs hidden"),
            (True, "Selected Dev vs hidden - passing only"),
        ):
            chosen = [row for row in values if row[3] or not passing]
            pairs = list(combinations(chosen, 2))
            matched = sum((a[1] - b[1]) * (a[2] - b[2]) > 0 for a, b in pairs)
            require(
                matched == int(ref[prefix + " - same order"])
                and len(pairs) == int(ref[prefix + " - pairs"]),
                "ranking counts differ",
            )
            counts[2 * passing] += matched
            counts[2 * passing + 1] += len(pairs)
    speeds = [row for row in histories if row["Metric"].endswith("speedup")]
    evidence = {(r["Agent"], r["Task"]): r for r in table("evidence")}
    paired_ttt = defaultdict(dict)
    breadth = defaultdict(list)
    joint = 0
    per_scene = []
    for item in table("index"):
        task = item["task"]
        agent = item["model"]
        data = paired(item)
        if task.startswith("tttlrm"):
            paired_ttt[agent][task] = [
                p["candidate"] for s in data["seeds"] for p in s["pairs"]
            ]
        if FIELDS[task] not in ("seconds", "ms_per_frame"):
            continue
        result = evaluate(data)
        f = FIELDS[task]
        runs = [seed["pairs"] for seed in data["seeds"]]
        ratios = [
            pair["baseline"][f] / pair["candidate"][f] for run in runs for pair in run
        ]
        breadth[agent].append(result["passed"] and min(ratios) >= 2)

        def better(d):
            return d["psnr"] > 0 and d["ssim"] > 0 and d["lpips"] < 0

        if not (
            result["passed"]
            and min(result["seed_objectives"]) >= 2
            and better(result["delta"])
        ):
            continue
        joint += 1

        def scene_ok(scene):
            return mean(
                z["baseline"][f] / z["candidate"][f] for z in scene
            ) >= 2 and better(
                {
                    key: mean(z["candidate"][key] - z["baseline"][key] for z in scene)
                    for key in result["delta"]
                }
            )

        if all(scene_ok(scene) for scene in zip(*runs)):
            per_scene.append([agent, task])
    both = 0
    for model, versions in paired_ttt.items():
        fast = versions["tttlrm-inference"]
        lean = versions["tttlrm-memory"]
        faster = sum(a["seconds"] < b["seconds"] for a, b in zip(fast, lean))
        smaller = sum(a["peak_GiB"] > b["peak_GiB"] for a, b in zip(fast, lean))
        row = evidence[model, "tttLRM inference"]
        require(
            faster == int(row["Pairs with faster inference version"])
            and smaller == int(row["Pairs with smaller memory version"]),
            "tttLRM pairing differs",
        )
        both += faster == smaller == 30
    return dict(
        tttLRM_agents_with_expected_tradeoff_on_all_30_pairs=both,
        speed_submissions=len(speeds),
        median_speedup_dev=median(float(r["Dev result"]) for r in speeds),
        median_speedup_hidden=median(float(r["Hidden test mean"]) for r in speeds),
        same_order_all=counts[:2],
        same_order_passing=counts[2:],
        agents_passing_and_at_least_2x_on_all_54_measurements=sum(
            all(v) for v in breadth.values()
        ),
        at_least_2x_each_seed_with_three_mean_quality_gains=joint,
        at_least_2x_and_three_quality_gains_on_every_scene=per_scene,
    )
