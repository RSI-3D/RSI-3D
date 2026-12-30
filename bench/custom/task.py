"""Local task definitions. Loading a task never imports its evaluator or model."""

import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from runtime import digest, read, save
from source import snapshot
from track_paths import BASELINES, H, ROOT

HERE = Path(__file__).resolve().parent
GS = ROOT / "open-research/agentic-gs"
TTT = "tttlrm-inference"
SCENES = read(H / "conf/posed-dev.json")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(spec):
    required = {
        "id",
        "engine",
        "device",
        "minutes",
        "timeout_seconds",
        "scenes",
        "dev_seed",
        "replay_seeds",
        "objective",
        "direction",
        "constraints",
    }
    check(isinstance(spec, dict), "task.json must contain an object")
    check(required <= spec.keys(), f"Missing fields {sorted(required - spec.keys())}")
    check(
        not spec.keys() - required - {"parameters"},
        "Unknown task fields. Put custom settings in parameters.",
    )
    check(
        spec["engine"] in ("tttlrm", "python") and spec["device"] in ("cuda", "cpu"),
        "Choose engine tttLRM (tttlrm) or python, and device cuda or cpu",
    )
    check(spec["direction"] in ("min", "max"), "Expected direction min or max")

    def name(s):
        return isinstance(s, str) and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", s
        )

    check(
        name(spec["id"]) and name(spec["objective"]), "Invalid task ID or metric name"
    )
    for k in ("minutes", "timeout_seconds"):
        check(
            type(spec[k]) is int and spec[k] > 0, f"Expected a positive integer for {k}"
        )
    check(isinstance(spec.get("parameters", {}), dict), "parameters must be an object")
    json.dumps(spec, allow_nan=False)
    scenes = spec["scenes"]
    check(
        isinstance(scenes, list)
        and scenes
        and all(name(s) for s in scenes)
        and len(scenes) == len(set(scenes)),
        "Choose distinct, nonempty scene IDs",
    )
    if spec["engine"] == "tttlrm":
        check(
            spec["device"] == "cuda" and set(scenes) <= set(SCENES),
            "tttlrm requires CUDA and a subset of the published DL3DV Dev IDs",
        )
    seeds = spec["replay_seeds"]
    check(
        isinstance(seeds, list)
        and seeds
        and all(type(i) is int and 0 <= i < 2**32 for i in [spec["dev_seed"], *seeds])
        and len(set(seeds)) == len(seeds),
        "Expected a Dev seed and distinct replay seeds in [0, 2^32)",
    )
    check(isinstance(spec["constraints"], dict), "constraints must be an object")
    for key, bounds in spec["constraints"].items():
        check(
            name(key)
            and isinstance(bounds, dict)
            and bounds
            and bounds.keys() <= {"min", "max"}
            and all(number(v) for v in bounds.values())
            and bounds.get("min", -math.inf) <= bounds.get("max", math.inf),
            f"Invalid constraint {key}",
        )
    return spec


def definition(path, dest=None):
    files = ("task.json", "instruction.md", "evaluate.py")
    for name in files:
        f = path / name
        check(
            f.is_file() and not f.is_symlink() and f.stat().st_size <= 1024 * 1024,
            f"Missing or invalid {name}",
        )
    spec = validate(read(path / "task.json"))
    compile((path / "evaluate.py").read_bytes(), "evaluate.py", "exec")
    check((path / "instruction.md").read_text().strip(), "Empty task instructions")
    if dest:
        dest.mkdir()
        for name in files:
            shutil.copyfile(path / name, dest / name)
    # Bind the recorded identity to the bytes used by the evaluator.
    ids = {n: digest((dest or path) / n) for n in files}
    ids["baseline"] = snapshot(
        path / "baseline",
        dest / "baseline" if dest else None,
        model_only=spec["engine"] == "tttlrm",
    )
    if spec.get("parameters", {}).get("template") == "agentic-gs":
        params = spec["parameters"]
        check(
            spec["engine"] == "python" and spec["device"] == "cuda",
            "Agentic GS uses the CUDA Python evaluator",
        )
        check(
            params.get("profile") in ("0.5s", "1s", "10s", "light"),
            "Choose an Agentic GS profile at initialization",
        )
        check(
            (path / "support/benchmark.py").is_file()
            and (path / "support/reference/scenes.json").is_file(),
            "Missing the Agentic GS evaluation support directory",
        )
        check(
            set(spec["scenes"]) <= set(read(path / "support/reference/scenes.json")),
            "Unknown Agentic GS scene",
        )
    if (path / "support").exists():
        ids["support"] = snapshot(path / "support", dest / "support" if dest else None)
    return spec, ids


def init(args):
    target = args.path
    check(
        not target.exists() and not target.is_symlink(),
        "Use a fresh directory for init",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    template = HERE / "templates" / args.template
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        d = Path(temp) / "task"
        d.mkdir()
        base = d / "baseline"
        if args.template == "tttlrm":
            check(
                not args.profile and not args.evaluator,
                "Use --profile only for Agentic GS and --evaluator only for python",
            )
            spec = read(template / "task.json")
            spec["scenes"] = SCENES
            if args.baseline:
                snapshot(args.baseline, base, model_only=True)
            else:
                base.mkdir()
                shutil.copyfile(BASELINES / "tttlrm/model.py", base / "model.py")
            shutil.copyfile(template / "instruction.md", d / "instruction.md")
            shutil.copyfile(template / "evaluate.py", d / "evaluate.py")
        elif args.template == "agentic-gs":
            check(not args.evaluator, "The Agentic GS template supplies evaluate.py")
            profile = "light" if args.profile == "solo17" else (args.profile or "1s")
            light = profile == "light"
            spec = read(template / "task.json")
            spec.update(
                id="my-agentic-gs-" + profile,
                scenes=list(read(GS / "reference/scenes.json")),
                parameters={"template": "agentic-gs", "profile": profile, "arch": "89"},
            )
            if light:
                spec.update(objective="rd_score", constraints={"coverage": {"min": 1}})
            else:
                spec["constraints"]["seconds"]["max"] = float(profile[:-1])
            support = d / "support"
            support.mkdir()
            for name in ("engine", "third_party", "reference"):
                shutil.copytree(
                    GS / name,
                    support / name,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "*.so", "*.o", "*.pyc"
                    ),
                )
            for name in (
                "build.py",
                "profiles.py",
                "benchmark.py",
                "agentic_gs.py",
                "LICENSE.md",
                "NOTICE.md",
            ):
                shutil.copyfile(GS / name, support / name)
            if args.baseline:
                snapshot(args.baseline, base)
            else:
                shutil.copytree(
                    GS / "variants" / profile,
                    base,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "*.so", "*.o", "*.pyc"
                    ),
                )
            body = (template / ("light.md" if light else "instruction.md")).read_text()
            (d / "instruction.md").write_text(body.replace("{{PROFILE}}", profile))
            shutil.copyfile(template / "evaluate.py", d / "evaluate.py")
        else:
            check(
                args.baseline and args.evaluator and not args.profile,
                "For python supply --baseline DIR --evaluator FILE",
            )
            snapshot(args.baseline, base)
            shutil.copyfile(args.evaluator, d / "evaluate.py")
            (d / "instruction.md").write_text(
                "Improve the supplied implementation. Keep the input and output contract fixed.\n"
            )
            spec = dict(
                id="my-task",
                engine="python",
                device="cuda" if args.cuda else "cpu",
                minutes=60,
                timeout_seconds=600,
                dev_seed=0,
                replay_seeds=[1, 2, 3],
                objective="score",
                direction="max",
                constraints={},
                scenes=["dev"],
                parameters={},
            )
        if args.scene:
            if args.template != "python":
                check(
                    set(args.scene) <= set(spec["scenes"]),
                    "Choose scenes from the template's development set",
                )
            spec["scenes"] = args.scene
        if args.scene_count is not None:
            check(1 <= args.scene_count <= len(spec["scenes"]), "Invalid scene count")
            spec["scenes"] = spec["scenes"][: args.scene_count]
        save(d / "task.json", spec)
        definition(d)
        d.rename(target)
    print(
        f"Created {target} ({len(spec['scenes'])} scenes). Review task.json, instruction.md, baseline/ and evaluate.py."
    )
