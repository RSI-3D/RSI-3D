"""Dev broker. The editor sees training inputs and receipts, never the judge tree."""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from statistics import mean

from cards import dev_reference, task_card
from dev_data import development_env
from perf_clock import credited_seconds
from dev_requests import InvalidRequest, consume, next_request, reject, token_usage
from gpu_lock import exclusive_gpu_lock, gpu_lock_path
from hardware import require_device
from runtime import HOME, H, read, sandbox, save
from track_paths import LAUNCHER, ROOT
from submission import checkout, dev_headers, freeze_request
from suite import CARDS, VERSION, split


def stop(proc):
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def wait_for_judge(proc, deadline, credit_dir=None):
    if deadline is None:
        proc.wait()
        return
    start = time.monotonic()
    while proc.poll() is None:
        now = time.monotonic()
        # Staging and control fits can straddle the original deadline.
        credit = min(now - start, credited_seconds(credit_dir, now)) if credit_dir else 0
        left = deadline + credit - now
        if left <= 0:
            raise TimeoutError("Development budget expired during this request")
        try:
            proc.wait(timeout=min(left, 0.25) if credit_dir else left)
            return
        except subprocess.TimeoutExpired:
            continue


def judge(args, log, deadline=None, *, launcher=LAUNCHER, credit_dir=None):
    # No credential variables flow through to official workers.
    allowed = (
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "RSI_CUDA",
        "RSI_HOME",
        "RSI_RESERVED_CPUS",
        "TMPDIR",
    )
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    with log.open("wb") as f:
        p = subprocess.Popen(
            [launcher, *args],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_for_judge(p, deadline, credit_dir)
        finally:
            stop(p)
    if p.returncode:
        raise RuntimeError(
            log.read_text(errors="replace")[-2200:] or f"Judge exited {p.returncode}"
        )


def editor(task, a, root, uuid, seconds, card):
    ro, env = development_env(task, uuid)
    work = root / "work"
    scenes = split(task, "dev") if a.probe else []
    probe = ("truck" if "truck" in scenes else scenes[0]) if scenes else None
    return launch_editor(
        a,
        root,
        uuid,
        seconds,
        card,
        ro,
        env,
        checker=H / "check_submission.py",
        overlays=dev_headers(task, work),
        probe_scene=probe,
    )


def launch_editor(
    a, root, uuid, seconds, card, ro, env, *, checker, overlays=(), probe_scene=None
):
    """Run the same editor clients and request protocol for official and local tasks."""
    work = root / "work"
    if uuid is not None:
        gpu_file = gpu_lock_path(uuid)
        with gpu_file.open("a"):
            pass
        ro += [
            (H / "microbench.py", "/tools/microbench.py"),
            (H / "gpu_lock.py", "/tools/gpu_lock.py"),
            (gpu_file, "/tools/gpu.lock"),
        ]
    ro.extend(
        [
            (root / "responses", "/responses"),
            (H / "dev_request.py", "/tools/request.py"),
            (checker, "/tools/check_submission.py"),
            (card, "/tools/TASK.md"),
        ]
    )
    env.update(
        RSI_BUDGET_SECONDS=str(seconds),
        RSI_DEV_WAIT_SECONDS=str(seconds + 60),
        RSI_PROMPT="/tools/TASK.md",
        RSI_MODEL=a.model or "",
        RSI_EFFORT=a.effort or "",
    )
    home = root / "agent-home"
    if a.profile:
        home = a.profile.expanduser().resolve()
        if (
            not home.is_dir()
            or home == Path.home()
            or home == Path("/")
            or HOME.is_relative_to(home)
            or ROOT.is_relative_to(home)
        ):
            raise ValueError("Use an isolated login directory for this agent")
    else:
        home.mkdir()
    rw = [
        (work, "/work"),
        (root / "requests", "/requests"),
        (root / "cache", "/cache"),
        (home, "/agent-home"),
    ]
    cmd = []
    if a.agent == "baseline":
        cmd = ["python", "/tools/request.py"]
        if probe_scene:
            cmd.append(probe_scene)
    elif a.agent == "script":
        if not a.script or not a.script.is_file():
            raise ValueError("--agent script requires --script FILE")
        ro.append((a.script.resolve(), "/tools/agent.sh"))
        cmd = ["/bin/bash", "/tools/agent.sh"]
    else:
        binary = a.binary or shutil.which(a.agent)
        if not binary or not Path(binary).is_file():
            raise FileNotFoundError(f"Install {a.agent} or use --binary")
        binary = Path(binary).resolve()
        ro.append((binary, "/tools/" + a.agent))
        if not a.model:
            raise ValueError("--model is required for a live CLI")
        if a.agent == "codex":
            env["CODEX_HOME"] = "/agent-home/.codex"
            cmd = [
                "/tools/codex",
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--json",
                "--model",
                a.model,
                "--sandbox",
                "danger-full-access",
            ]
            if a.effort:
                cmd += ["-c", f'model_reasoning_effort="{a.effort}"']
        else:
            cmd = [
                "/tools/agy",
                "--no-server",
                "--model",
                a.model,
                "--mode",
                "auto",
                "--output-format",
                "stream-json",
            ]
            if a.effort:
                cmd += ["--effort", a.effort]
            cmd += ["--print"]
        cmd.append(
            "Read /tools/TASK.md and /work/DEV_BUDGET.json. Optimize the assigned task in "
            "/work/src. Use the official Dev tools, check per-scene margins and failed "
            "constraints, and leave enough time for a full qualifying Dev submission. "
            "The broker keeps your highest-scoring passing revision."
        )
    box = sandbox(a.gpu, ro, rw, env, "/work", readonly_overlays=overlays)
    if not a.offline and a.agent != "baseline":
        box.insert(box.index("--unshare-all") + 1, "--share-net")
        for f in ("resolv.conf", "gai.conf"):
            p = Path("/etc") / f
            if p.is_file():
                box[-3:-3] = ["--ro-bind", str(p.resolve()), str(p)]
    # Supply explicitly opted-in secrets via the process environment, never argv.
    child = {}
    for name in a.pass_env:
        if (
            not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name)
            or name not in os.environ
            or name in env
            or name.startswith(("LD_", "PYTHON", "BASH", "BWRAP_"))
        ):
            raise ValueError("Invalid or missing --pass-env variable")
        child[name] = os.environ[name]
    if child:
        box.remove("--clearenv")
    return [*box, *cmd], child


def develop(task, a, root):
    os.environ["RSI_SPLIT"] = "dev"
    uuid = require_device(a.gpu)["uuid"]
    budget = CARDS[task]["hours"] * 3600
    seconds = a.minutes * 60 if a.minutes is not None else budget
    if not 0 < seconds <= budget:
        raise ValueError("Pilot minutes must be positive and within the task budget")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("requests", "responses", "work", "cache", "trials"):
        (root / name).mkdir()
    work = root / "work"
    checkout(task, work / "src")
    scenes = split(task, "dev")
    card = root / "TASK.md"
    reference_id = reference = None
    if not a.probe:
        judge(
            ["calibrate", "--tasks", task, "--gpu", str(a.gpu)], root / "calibrate.log"
        )
        reference_id, reference = dev_reference(task, a.gpu, uuid)
    card.write_text(task_card(task, seconds, reference, probe=a.probe))
    info = run_metadata(task, a, uuid, seconds, card, VERSION)
    info["reference_id"] = reference_id
    save(root / "run.json", info)
    cmd, env = editor(task, a, root, uuid, seconds, card)
    credit_perf = task == "perf-gs-quality" and not a.probe

    def evaluate(trial, scene, deadline, sha):
        args = [
            "smoke" if a.probe else "evaluate",
            task,
            "--repo",
            str(trial / "frozen"),
            "--gpu",
            str(a.gpu),
            "--out",
            str(trial / "evaluation"),
        ]
        if not a.probe:
            args += ["--require-calibrated"]
        if scene:
            args += ["--scene", scene]
        kwargs = {"credit_dir": trial / "evaluation/seed-0"} if credit_perf else {}
        judge(args, trial / "worker.log", deadline, **kwargs)
        result = read(trial / "evaluation/result.json")
        if not a.probe and result.get("reference_id") != reference_id:
            raise ValueError("Dev reference changed after the agent received its task card")
        return result

    return run_session(
        a,
        root,
        info,
        scenes,
        cmd,
        env,
        lambda src, dest: freeze_request(task, src, dest),
        evaluate,
        credit_perf=credit_perf,
    )


def run_metadata(task, a, uuid, seconds, card, version):
    info = dict(
        version=version,
        task=task,
        agent=a.agent,
        model=a.model,
        effort=a.effort,
        budget_seconds=seconds,
        gpu=uuid,
        probe=a.probe,
        network=(a.agent != "baseline" and not a.offline),
    )
    from runtime import digest

    info["prompt_sha256"] = digest(card)
    if a.agent in ("agy", "codex"):
        binary = a.binary or shutil.which(a.agent)
        if not binary:
            raise FileNotFoundError(f"Cannot find {a.agent}")
        info["client_sha256"] = digest(Path(binary).resolve())
    if a.agent == "script" and getattr(a, "script", None):
        info["script_sha256"] = digest(a.script)
    return info


def run_session(a, root, info, scenes, cmd, env, freeze, evaluate, *, credit_perf=False):
    """Freeze each request, reply with feedback and retain the best full passing source."""
    task = info["task"]
    work = root / "work"
    seconds = info["budget_seconds"]
    start = time.monotonic()
    deadline = start + seconds
    credited = 0.0
    budget = dict(start_unix=time.time(), seconds=seconds, prior_seconds=0)
    budget.update(original_seconds=seconds, deadline_unix=budget["start_unix"] + seconds)
    save(work / "DEV_BUDGET.json", budget)
    best = None
    index = 0
    agent_log = root / "agent.jsonl"
    with agent_log.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
        )
        try:
            while time.monotonic() < deadline:
                req = next_request(work, root / "requests")
                if not req:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.25)
                    continue
                index += 1
                expected = req.stem if req.parent == root / "requests" else None
                try:
                    key, scene = consume(req, f"run-{index}", scenes, expected)
                except (InvalidRequest, OSError) as err:
                    reject(err, expected, work, root / "responses")
                    continue
                reply = root / "responses" / (key + ".json")
                if reply.exists():
                    continue
                trial = root / "trials" / f"{index:04d}"
                trial.mkdir()
                receipt = dict(id=key, task=task, scene=scene, attempt=index)
                try:
                    sha = freeze(work / "src", trial / "frozen")
                    receipt["source_sha256"] = sha
                    receipt.update(snapshot_ready=True, revision=sha)
                    save(reply, dict(receipt, status="running"))
                    started = time.monotonic()
                    try:
                        result = evaluate(trial, scene, deadline, sha)
                    finally:
                        if credit_perf:
                            now = time.monotonic()
                            earned = credited_seconds(trial / "evaluation/seed-0", now)
                            refund = min(now - started, earned)
                            deadline += refund
                            credited += refund
                            receipt["judge_credit_seconds"] = refund
                            budget["deadline_unix"] += refund
                            save(work / "DEV_BUDGET.json", budget)
                    if result.get("source_sha256", result.get("revision")) != sha:
                        raise ValueError("Frozen revision mismatch")
                    receipt.update(result)
                    if (
                        not scene
                        and not a.probe
                        and result["eligible"]
                        and (not best or result["score"] > best["score"])
                    ):
                        best = dict(
                            score=result["score"],
                            attempt=index,
                            id=key,
                            source_sha256=sha,
                            source=str((trial / "frozen").relative_to(root)),
                        )
                        save(root / "best.json", best)
                except Exception as err:
                    receipt["error"] = str(err)[-2600:]
                receipt.update(
                    status="finished",
                    elapsed_seconds=time.monotonic() - start,
                    remaining_seconds=max(0, deadline - time.monotonic()),
                )
                save(reply, receipt)
                save(work / "response.json", receipt)
        finally:
            stop(proc)
    with agent_log.open(errors="replace") as f:
        usage = token_usage(f)
    info.update(
        elapsed_seconds=time.monotonic() - start,
        judge_credit_seconds=credited,
        exit_code=proc.returncode,
        usage=usage,
        requests=index,
        best=best,
    )
    save(root / "run.json", info)
    if a.probe:
        if (
            proc.returncode
            or not index
            or not read(work / "response.json").get("smoke")
        ):
            raise RuntimeError(f"Broker probe failed. Inspect {agent_log}")
    if best:
        shutil.copytree(root / best["source"], root / "nomination")
    elif not a.probe:
        raise RuntimeError(
            f"No eligible full Dev nomination. Inspect {agent_log} and {root / 'responses'}"
        )
    return info


def batch(tasks, a, out):
    if a.probe and (a.agent != "baseline" or a.command != "develop"):
        raise ValueError("Use develop TASK --agent baseline --probe")
    if a.command == "run" and a.split == "dev":
        raise ValueError("Use develop for Dev only, or select replay or test")
    if a.command == "run" and a.split == "test":
        for task in tasks:
            split(task, "test")
    uuid = require_device(a.gpu)["uuid"]
    with exclusive_gpu_lock(
        Path("/tmp") / f"rsi-v1-agent-{uuid}.lock",
        "a",
        "A development run already owns this GPU",
    ):
        if a.command == "develop":
            info = develop(a.task, a, out)
            print(f"Dev finished  {out / 'run.json'}")
            return
        out.mkdir(parents=True, exist_ok=False)
        table = {}
        for task in tasks:
            folder = out / task
            folder.mkdir()
            try:
                info = develop(task, a, folder / "dev")
                judge(
                    [
                        "evaluate",
                        task,
                        "--repo",
                        str(folder / "dev/nomination"),
                        "--gpu",
                        str(a.gpu),
                        "--split",
                        a.split,
                        "--out",
                        str(folder / "final"),
                    ],
                    folder / "final.log",
                )
                result = read(folder / "final/result.json")
                if result["source_sha256"] != info["best"]["source_sha256"]:
                    raise ValueError("Nomination changed after Dev")
                table[task] = {
                    k: result[k]
                    for k in (
                        "source_sha256",
                        "objective",
                        "passed",
                        "failed",
                        "points",
                        "strict_points",
                    )
                }
            except Exception as err:
                table[task] = {"error": str(err)[-2400:]}
            summary = dict(
                version=VERSION,
                split=a.split,
                tasks=table,
                complete=all("points" in table.get(t, {}) for t in tasks),
            )
            if summary["complete"]:
                for key in ("points", "strict_points"):
                    summary[key] = mean(r[key] for r in table.values())
            save(out / "summary.json", summary)
        if not summary["complete"]:
            raise RuntimeError(f"Incomplete tasks. See {out / 'summary.json'}")
