"""Offline consistency checks linking benchmark nominations, the first case and the site."""

import csv
from decimal import Decimal
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "open-research/tools"))
import catalog
import research_index
import forms

CASE = ROOT / "open-research/agentic-gs"
BENCH = ROOT / "bench/results/gaussian-splatting/data"
STUDY = CASE / "study"
REFERENCE = CASE / "reference"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, key):
    result = {}
    for row in rows:
        ident = key(row)
        check(ident not in result, f"Duplicate measurement {ident}")
        result[ident] = row
    return result


def verify_start():
    summary = read(STUDY / "benchmark.csv")
    check(
        len(summary) == 1 and summary[0] in read(BENCH / "results.csv"),
        "The case starting revision disagrees with the benchmark",
    )
    record = summary[0]
    check(
        (record["Task"], record["Agent"], record["Selected Dev trial"])
        == ("FastGS training", "GPT-6.3 Astra", "101"),
        "Unexpected initial submission",
    )
    trace = [
        r
        for r in read(BENCH / "trajectories.csv")
        if r["Task"] == record["Task"] and r["Agent"] == record["Agent"]
    ]
    expected = [
        dict(
            request=r["Trial ID"],
            minutes=r["Elapsed minutes"],
            speedup=r["Measured value"],
            status=r["Status"],
        )
        for r in trace
    ]
    check(
        len(expected) == 101 and expected == read(STUDY / "benchmark-dev.csv"),
        "The case and the benchmark disagree on the FastGS trajectory",
    )
    check(
        any(r["Trial ID"] == "101" and r["Selected"] == "1" for r in trace),
        "FastGS trial 101 was not selected",
    )
    print("Matched the FastGS nomination and its 101 development requests.")


def verify_scene_evidence():
    scenes = json.loads((REFERENCE / "scenes.json").read_text())
    check(
        len(scenes) == 13 and sum(s["held_views"] for s in scenes.values()) == 378,
        "Unexpected study views",
    )
    versions = json.loads((REFERENCE / "versions.json").read_text())
    fit = indexed(
        read(REFERENCE / "reconstruction.csv"),
        lambda row: (row["profile"], row["scene"]),
    )
    site_fit = indexed(
        (r for r in read(STUDY / "final-rsi-scenes.csv") if r["role"] == "final"),
        lambda row: (row["budget"], row["scene"]),
    )
    check(
        fit.keys()
        == site_fit.keys()
        == {(s, n) for s in ("0.5s", "1s", "10s") for n in scenes},
        "Unexpected reconstruction coverage",
    )
    for (budget, scene), row in fit.items():
        other = site_fit[budget, scene]
        check(
            row["seed"] == "0"
            and int(row["views"]) == scenes[scene]["held_views"]
            and int(row["trial"]) == versions[budget]["trial"],
            f"Wrong fit {budget}/{scene}",
        )
        for field, value in row.items():
            if field not in ("profile", "scene"):
                check(
                    Decimal(value) == Decimal(other[field]),
                    f"Mismatch {budget}/{scene}/{field}",
                )
    rates = indexed(
        read(REFERENCE / "compression.csv"),
        lambda r: (int(r["target_bytes"]), r["scene"]),
    )
    site_rates = indexed(
        (
            r
            for r in read(STUDY / "compression-scenes.csv")
            if r["arm"] == "S" and r["trial"] == "trial-00017"
        ),
        lambda r: (Decimal(r["target_MB"]) * 1000000, r["scene"]),
    )
    caps = {k[0] for k in rates}
    check(
        len(caps) == 11
        and rates.keys()
        == site_rates.keys()
        == {(target, n) for target in caps for n in scenes},
        "Unexpected compression coverage",
    )
    for (target, scene), row in rates.items():
        other = site_rates[target, scene]
        check(
            row["seed"] == other["seed"] == "0"
            and row["profile"] == "light"
            and int(row["trial"]) == versions["light"]["trial"] == 17
            and int(row["views"]) == scenes[scene]["held_views"] == int(other["views"])
            and 0 < int(row["model_bytes"]) == int(other["actual_bytes"])
            and (target == 10_000_000 or int(row["model_bytes"]) <= target)
            and int(other["stream_bytes"]) == int(row["model_bytes"])
            and int(other["side_bytes"]) == 0
            and other["mode"] == "shared",
            f"Wrong compression result {target}/{scene}",
        )
        for metric in ("psnr", "ssim", "lpips"):
            check(
                Decimal(row[metric]) == Decimal(other[metric]),
                f"Mismatch {target}/{scene}/{metric}",
            )
    print(
        f"Matched {len(fit)} reconstruction and {len(rates)} compression measurements across 13 development scenes."
    )


def verify_public_inputs():
    registry = catalog.load()
    cases = [r for _, _, r in catalog.entries(registry)]
    done = {r["id"] for r in cases if r["stage"] == "results"}
    check({"real-time-3d", "pose-free", "agentic-gs-light", "agentic-gs-stream", "agentic-gs-compact"} <= done, "Missing Agentic GS case")
    for path, content in research_index.outputs():
        check(
            path.read_text() == content,
            f"Regenerate {path.name} with python3 open-research/tools/research_index.py",
        )
    for path, content in forms.outputs():
        check(
            path.read_text() == content,
            f"Regenerate {path.name} with python3 open-research/tools/forms.py",
        )
    web = ROOT / "website"
    frozen = {
        k: v
        for v, k in (
            line.split("  ", 1)
            for line in (web / "reference.sha256").read_text().splitlines()
        )
    }
    for key in [k for k in frozen if k.endswith(".csv")]:
        name = Path(key).name
        source = BENCH / name
        if key.startswith("agentic-gs/data/"):
            source = (
                CASE / "docs" if name in ("replay.csv", "reproduction.csv") else STUDY
            ) / name
        if key in ("agentic-gs/data/pose-free.csv", "agentic-gs/data/compact.csv", "agentic-gs/data/compact-summary.csv"):
            source = REFERENCE / name
        check(
            hashlib.sha256(source.read_bytes()).hexdigest() == frozen[key],
            f"Website data mismatch {key}",
        )
    print(
        f"Verified the website measurements and community forms. {len(done)} project results, {len(cases) - len(done)} open problems."
    )


def verify_workflows():
    """Check public entry points with no assets, credentials, GPU or model calls."""

    def cli(*args):
        return subprocess.check_output([ROOT / "rsi", *args], text=True)

    plan = cli("setup", "--tasks", "fastgs-rendering", "--plan")
    check(
        "static Python" in plan and "feedforward Python" not in plan,
        "Unexpected static runtime plan",
    )
    archive = json.loads(
        cli("open-research", "agentic-gs", "--reference", "--profiles", "fast", "light")
    )
    check(
        all(
            archive[key]["scenes"] == 13
            for key in ("0.5s", "1s", "10s", "light-8000000")
        ),
        "Agentic GS archive does not cover 13 scenes",
    )
    stream = json.loads(cli("open-research", "agentic-gs", "stream", "--reference"))
    check(
        set(stream) == {"10", "16", "25", "30", "45", "70", "100"}
        and all(r["scenes"] == 6 and r["frames"] == 1800 for r in stream.values()),
        "Agentic GS Stream archive does not cover all 42 recordings",
    )
    native = json.loads(cli("open-research", "agentic-gs", "--reference", "--profiles", "pose-free"))
    check({r["profile"]: r["trial"] for r in native} == {"pose-free-1s": 143, "pose-free-10s": 134}
          and all(r["scenes"] == 13 and r["on_time"] == r["fits"] == 52 for r in native),
          "Incomplete Pose-Free measurements")
    compact = json.loads(cli("open-research", "agentic-gs", "--reference",
                             "--profiles", "compact"))
    expected = read(REFERENCE / "compact-summary.csv")
    check(len(compact) == len(expected) == 15, "Incomplete Compact results")
    for point, archived in zip(compact, expected):
        check(point["profile"] == archived["profile"] and point["files"] == 52
              and all(abs(float(point[k])-float(archived[k])) < 1e-8
                      for k in archived if k != "profile"), "Compact data mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        for template, scene, objective in [
            ("tttlrm", ("--scene-count", "1"), "speedup"),
            ("agentic-gs", ("--scene", "garden"), "score"),
        ]:
            task = Path(tmp) / template
            cli("custom", "init", task, "--template", template, *scene)
            report = json.loads(cli("custom", "validate", task))
            check(
                report["scenes"] == 1 and report["objective"] == objective,
                "Invalid task template",
            )
    print(
        "Checked the static setup plan, both custom templates and Agentic GS reference tables."
    )


if __name__ == "__main__":
    try:
        verify_start()
        verify_scene_evidence()
        verify_public_inputs()
        verify_workflows()
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"RSI-3D verification failed. {err}")
