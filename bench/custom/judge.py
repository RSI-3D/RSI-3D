"""Local measurements. Only the host computes eligibility and chooses a revision."""

import contextlib
import json
import os
from pathlib import Path
import stat
import subprocess
from statistics import fmean
import tempfile
import time

import broker
from gpu_lock import exclusive_gpu_lock, gpu_lock_path
from runtime import CUDA, TORCH, environment, read, sandbox, save
from task import HERE, check, number


def finite(row, name):
    check(
        isinstance(row, dict) and number(row.get(name)),
        f"Missing or non-finite metric {name}",
    )
    return row[name]


def assess(spec, scenes, seed, report):
    check(
        isinstance(report, dict) and isinstance(report.get("scenes"), dict),
        "Expected metrics and scenes objects",
    )
    rows = report["scenes"]
    check(set(rows) == set(scenes), "Scene coverage differs from the requested scenes")
    metrics = report.get("metrics")
    objective = finite(metrics, spec["objective"])
    check(all(number(v) for v in metrics.values()), "Expected finite numeric metrics")
    margins = {}
    for scene in scenes:
        row = rows[scene]
        check(
            isinstance(row, dict) and row and all(number(v) for v in row.values()),
            f"Expected finite numeric measurements for {scene}",
        )
        margins[scene] = {}
        for name, bounds in spec["constraints"].items():
            value = finite(row, name)
            for side, limit in bounds.items():
                gap = value - limit if side == "min" else limit - value
                check(number(gap), "Non-finite margin")
                margins[scene][f"{name}.{side}"] = gap
    passed = all(m >= 0 for gaps in margins.values() for m in gaps.values())
    return dict(
        seed=seed,
        objective=objective,
        passed=passed,
        metrics=metrics,
        scenes=rows,
        margins=margins,
    )


def summarize(spec, runs, sha, split, scene):
    expected = [spec["dev_seed"]] if split == "dev" else spec["replay_seeds"]
    check([r["seed"] for r in runs] == expected, "Incomplete seed coverage")
    value = fmean(r["objective"] for r in runs)
    check(number(value), "Non-finite objective")
    passing = all(r["passed"] for r in runs)
    return dict(
        local=True,
        task=spec["id"],
        source_sha256=sha,
        split=split,
        scene=scene,
        metric=spec["objective"],
        direction=spec["direction"],
        objective=value,
        score=value if spec["direction"] == "max" else -value,
        passed=passing,
        eligible=passing and split == "dev" and scene is None,
        runs=runs,
    )


def bindings(args, definition, uuid, seed):
    ro = []
    env = environment(uuid or "", seed)
    env["PATH"] = f"{CUDA}/bin:/usr/bin:/bin"
    env.pop("TORCH_HOME", None)
    if args.venv:
        ro.append((args.venv, args.venv))
        env.update(VIRTUAL_ENV=str(args.venv), PATH=f"{args.venv}/bin:{env['PATH']}")
    if args.data:
        # A venv under /data can be shadowed by the scene bind. Keep the
        # benchmark's stable input path independent of the host layout.
        env["RSI_DATA"] = "/dev-data"
        ro.append((args.data, env["RSI_DATA"]))
        if not any(
            str(dst) == "/data" or str(dst).startswith("/data/") for _, dst in ro
        ):
            ro.append((args.data, "/data"))  # Earlier Python tasks.
    if args.vgg:
        ro.append((args.vgg, "/weights/hub/checkpoints/vgg16-397923af.pth"))
        env["TORCH_HOME"] = "/weights"
    if (definition / "support").is_dir():
        ro.append((definition / "support", "/support"))
    return ro, env


def load_report(path):
    fd = os.open(path, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fp:
        check(stat.S_ISREG(os.fstat(fd).st_mode), "Expected regular metrics.json file")
        raw = fp.read(1024 * 1024 + 1)
    check(len(raw) <= 1024 * 1024, "metrics.json exceeds 1 MiB")
    obj = json.loads(raw)
    json.dumps(obj, allow_nan=False)
    return obj


class Judge:
    def __init__(self, args, definition, spec, ids, uuid, root):
        self.args = args
        self.definition = definition
        self.spec = spec
        self.ids = ids
        self.uuid = uuid
        self.root = root
        self.ttt = spec["engine"] == "tttlrm"

    def ttt_rows(self, source, sha, out, scenes, seed, deadline):
        out.mkdir(parents=True)
        request = out / "request.json"
        save(
            request,
            dict(
                gpu=self.args.gpu,
                uuid=self.uuid,
                source_sha256=sha,
                scenes=scenes,
                seed=seed,
            ),
        )
        broker.judge(
            ["-IBu", HERE / "ttt_worker.py", request, source, out / "measurement"],
            out / "worker.log",
            deadline,
            launcher=TORCH / "bin/python",
        )
        item = read(out / "measurement/result.json")
        check(
            item["revision"] == sha
            and item["seed"] == seed
            and item["gpu"] == self.uuid
            and [r["scene"] for r in item["rows"]] == scenes,
            "Mismatched tttLRM result",
        )
        return {row["scene"]: row for row in item["rows"]}

    def prepare(self, seeds, scenes):
        self.reference = {}
        if not self.ttt:
            return
        for seed in seeds:
            print(
                f"Measure tttLRM reference on {len(scenes)} scene(s), seed {seed}",
                flush=True,
            )
            self.reference[seed] = self.ttt_rows(
                self.definition / "baseline",
                self.ids["baseline"],
                self.root / "reference" / f"seed-{seed}",
                scenes,
                seed,
                time.monotonic() + self.spec["timeout_seconds"],
            )

    def measure(self, source, sha, folder, seed, scenes, until):
        folder.mkdir()
        req = dict(seed=seed, scenes=scenes, parameters=self.spec.get("parameters", {}))
        gpu = self.args.gpu
        if self.ttt:
            req["reference"] = {s: self.reference[seed][s] for s in scenes}
            req["candidate"] = self.ttt_rows(
                source, sha, folder / "tttlrm", scenes, seed, until
            )
            # A custom reduction never runs inside the GPU host's Python process.
            gpu = None
            ro, env = [], dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME="/tmp")
        else:
            ro, env = bindings(self.args, self.definition, self.uuid, seed)
            ro.append((source, "/src"))
        save(folder / "request.json", req)
        ro += [
            (folder / "request.json", "/request.json"),
            (self.definition / "evaluate.py", "/evaluate.py"),
        ]
        lock = (
            exclusive_gpu_lock(
                gpu_lock_path(self.uuid), "a", "Release the GPU before submitting."
            )
            if gpu is not None
            else contextlib.nullcontext()
        )
        with tempfile.TemporaryDirectory(dir=folder) as tmp, lock:
            if gpu is not None:
                busy = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=gpu_uuid",
                        "--format=csv,noheader",
                    ],
                    text=True,
                )
                check(
                    self.uuid not in busy.splitlines(),
                    "Release the GPU before submitting.",
                )
            work = Path(tmp)
            (work / "cache").mkdir()
            cmd = sandbox(
                gpu, ro, [(work, "/out"), (work / "cache", "/cache")], env, "/out"
            )
            broker.judge(
                [
                    *cmd[1:],
                    "python3",
                    "-B",
                    "/evaluate.py",
                    "/request.json",
                    "/out/metrics.json",
                ],
                folder / "evaluator.log",
                until,
                launcher=cmd[0],
            )
            report = load_report(work / "metrics.json")
        row = assess(self.spec, scenes, seed, report)
        save(folder / "result.json", row)
        return row

    def evaluate(self, source, sha, folder, scene=None, split="dev", deadline=None):
        folder.mkdir()
        scenes = [scene] if scene else self.spec["scenes"]
        seeds = [self.spec["dev_seed"]] if split == "dev" else self.spec["replay_seeds"]
        runs = []
        for seed in seeds:
            until = time.monotonic() + self.spec["timeout_seconds"]
            if deadline is not None:
                until = min(until, deadline)
            check(time.monotonic() < until, "Development budget expired")
            runs.append(
                self.measure(source, sha, folder / f"seed-{seed}", seed, scenes, until)
            )
            check(time.monotonic() <= until, "Request exceeded the available time")
        result = summarize(self.spec, runs, sha, split, scene)
        save(folder / "result.json", result)
        return result
