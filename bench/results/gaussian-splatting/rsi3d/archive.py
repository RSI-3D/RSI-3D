"""Rebuild the leaderboard and audit the archived numbers without importing a model."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

from .scoring import FIELDS, evaluate, points, require
from .sources import load_source

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data"
TOKENS = ("Uncached input", "Cache reads", "Output incl. reasoning", "Usage records")


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(stem):
    with (RESULTS / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label, tol=1e-8):
    require(
        math.isclose(float(actual), float(expected), abs_tol=tol, rel_tol=0),
        f"{label}: {actual} vs {expected}",
    )


def lookup(task, agent):
    match = [r for r in table("index") if (r["task"], r["agent"]) == (task, agent)]
    require(len(match) == 1, "unknown task or agent, see data/index.csv")
    return match[0]


def paired(item):
    task, agent = item["task"], item["agent"]
    raw = load_json(RESULTS / "paired" / task / (agent + ".json"))
    for k in ("task", "agent", "source_sha256"):
        require(raw[k] == item[k], f"{task}/{agent}: wrong {k}")
    return raw


def costs():
    rates = load_json(RESULTS / "rates.json")
    models = {r["name"]: r for r in rates["models"]}
    paid, usage = defaultdict(Decimal), defaultdict(Counter)
    tasks = set()
    for row in table("costs"):
        agent, tier, task = row["Agent"], row["Price tier"], row["Task"]
        model = models[agent]
        prices = [Decimal(str(n)) for n in model[tier]]
        require(
            row["Rate snapshot"] == model.get("asof", rates["asof"]),
            "rate date mismatch",
        )
        for price, col in zip(prices, ("Uncached", "Cache", "Output")):
            require(price == Decimal(row[col + " USD per M"]), "rate mismatch")
        usage[agent].update({key: int(row[key]) for key in TOKENS})
        subtotal = (
            sum(int(row[key]) * price for key, price in zip(TOKENS[:3], prices))
            / 1000000
        )
        close(subtotal, row["Estimated tier USD"], f"{agent}/{task}: cost", 1e-9)
        paid[agent] += subtotal
        tasks.add((agent, task))
    return paid, usage, tasks


def check_trajectory(row, trials):
    require(len(trials) == int(row["Dev requests"]), "Dev request count mismatch")
    nominated = [trial for trial in trials if trial["Selected"] == "1"]
    require(
        len(nominated) == 1 and nominated[0]["Status"] == "ok", "invalid Dev nomination"
    )
    n = nominated[0]
    label = ("resumed " if n["Resumed segment"] == "1" else "") + n["Trial ID"]
    require(label == row["Selected Dev trial"], "Dev trial mismatch")
    best = max(
        float(trial["Measured value"]) for trial in trials if trial["Status"] == "ok"
    )
    close(best, n["Measured value"], "Dev selection")
    close(best, row["Dev result"], "Dev score", 1e-6)


def check_hashes(root):
    manifest = root / "SHA256SUMS"
    seen = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(),
            "unsafe path",
        )
        require(name not in seen, "duplicate manifest record")
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"digest mismatch in {name}",
        )
        seen.add(name)
    return len(seen)


def rebuild(verify_sources=False):
    tasks = {task: load_json(ROOT / "archive" / task / "metadata.json") for task in FIELDS}
    expected = {(row["Agent"], row["Task"]): row for row in table("results")}
    trials = defaultdict(list)
    for trial in table("trajectories"):
        trials[trial["Agent"], trial["Task"]].append(trial)
    dollars, usage, priced = costs()
    index = table("index")
    require(len(index) == len(expected) == 88, "expected 88 nominations")
    require(priced == trials.keys() == expected.keys(), "incomplete task coverage")
    by_agent, details, seen = defaultdict(list), [], set()
    for item in index:
        task = item["task"]
        spec = tasks[task]
        key = model, name = item["model"], spec["name"]
        require(key not in seen, "duplicate nomination")
        seen.add(key)
        pub = expected[key]
        check_trajectory(pub, trials[key])
        require(
            int(pub["Selected Dev trial"].split()[-1])
            == int(item["dev_trial"].split("-")[-1]),
            "Dev selection mismatch",
        )
        require(
            pub["Unit"] == spec["unit"]
            and int(pub["Nominal hours"]) == spec["hours"]
            and item["test_version"] == spec["test_edition"],
            "task manifest mismatch",
        )
        digest = item["dev_card_sha256"]
        card = ROOT / "archive" / task / "cards" / (digest[:16] + ".txt")
        require(
            hashlib.sha256(card.read_bytes()).hexdigest() == digest,
            "wrong development instructions",
        )
        rec = paired(item)
        require(
            len(rec["seeds"][0]["pairs"]) == spec["test_scenes"], "wrong scene count"
        )
        ev = evaluate(rec)
        if verify_sources:
            load_source(ROOT, item)
        for i, val in enumerate(ev["seed_objectives"], 1):
            close(val, pub[f"Hidden test seed {i}"], key, 5.01e-7)
        for q, col in (
            ("psnr", "Delta PSNR dB"),
            ("ssim", "Delta SSIM"),
            ("lpips", "Delta LPIPS"),
        ):
            close(ev["delta"][q], pub[col], key, 5.01e-7)
        # Website snapshot rounds task means to 7 decimal places before normalization.
        observed = round(ev["objective"], 7)
        close(observed, pub["Hidden test mean"], key, 1e-10)
        require(
            ev["passed"] == bool(int(pub["Passed hidden test"])),
            f"verdict mismatch: {key}",
        )
        result = dict(
            agent=model,
            task=name,
            raw_mean=observed,
            passed=int(ev["passed"]),
            points=points(task, observed),
            failures=" ".join(ev["failed"]),
        )
        by_agent[model].append(result)
        details.append(result)
    require(seen == expected.keys() and len(by_agent) == 11, "missing model")
    chart = {row["Agent"]: row for row in table("frontier")}
    require(chart.keys() == by_agent.keys(), "model list mismatch")
    leaderboard = []
    for model, rows in by_agent.items():
        require(len(rows) == len(tasks), "incomplete agent")
        score = mean(r["points"] for r in rows)
        strict = mean(r["points"] if r["passed"] else 0 for r in rows)
        passed = sum(r["passed"] for r in rows)
        saved = chart[model]
        for row in rows:
            close(row["points"], saved[row["task"]], model)
        close(score, saved["Score (all measurements)"], model)
        close(strict, saved["Score (failed tasks zero)"], model)
        close(dollars[model], saved["Estimated token USD"], model, 1e-9)
        require(passed == int(saved["Constraints passed"]), "pass count mismatch")
        require(
            all(usage[model][col] == int(saved[col]) for col in TOKENS),
            "token mismatch",
        )
        leaderboard.append(
            dict(
                model=model,
                score=score,
                strict=strict,
                passed=passed,
                estimated_usd=float(dollars[model]),
            )
        )
    for key, column in (
        ("score", "Pareto frontier"),
        ("strict", "Frontier (failed tasks zero)"),
    ):
        for x in leaderboard:
            frontier = not any(
                y["estimated_usd"] <= x["estimated_usd"]
                and y[key] >= x[key]
                and (y["estimated_usd"] < x["estimated_usd"] or y[key] > x[key])
                for y in leaderboard
            )
            require(int(chart[x["model"]][column]) == frontier, "frontier mismatch")
            x[key + "_frontier"] = int(frontier)
    return leaderboard, details
