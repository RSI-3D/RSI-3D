"""Portable v1 CLI. Bootstrapping and result verification only need system Python."""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assets import install, inventory, needed, require_assets
from runtime import HOME, TORCH, INPUTS
from track_paths import PUBLISHED, TOOLS
from suite import CARDS, EVALUATION_SEEDS, TASKS, VERSION


def selector(value):
    result = list(TASKS) if value == "all" else value.split(",")
    if any(t not in TASKS for t in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError(
            "Expected all or comma-separated unique task IDs. Run ./rsi list."
        )
    return result


def agent_options(q):
    q.add_argument(
        "--agent", choices=["baseline", "script", "codex", "agy"], required=True
    )
    q.add_argument(
        "--script", type=Path, help="standalone shell script for --agent script"
    )
    q.add_argument("--binary", type=Path, help="standalone CLI executable")
    q.add_argument("--model")
    q.add_argument("--effort")
    q.add_argument(
        "--pass-env",
        action="append",
        default=[],
        metavar="NAME",
        help="pass this variable only to the editor",
    )
    q.add_argument(
        "--profile",
        type=Path,
        help="dedicated writable agent home, never your main home",
    )
    q.add_argument(
        "--offline", action="store_true", help="disable the editor network too"
    )
    q.add_argument(
        "--minutes", type=int, help="shorten the published budget for a pilot"
    )


def arguments():
    p = argparse.ArgumentParser(
        prog="./rsi", description="RSI-3D Bench v1 · Gaussian Splatting Track"
    )
    p.add_argument("--version", action="version", version=VERSION)
    commands = p.add_subparsers(dest="command", required=True)
    for name, about in [
        ("list", "Show tasks and budgets"),
        ("card", "Print the agent task card, optionally with existing Dev calibration"),
        ("leaderboard", "Reproduce the archived leaderboard offline"),
        ("findings", "Recompute the archived research comparisons offline"),
        ("verify", "Verify the source release and archived leaderboard on CPU"),
        ("download", "Fetch, import or verify the selected track assets"),
        ("prepare", "Prepare authorized inputs from the local cache"),
        ("doctor", "Check host prerequisites and packages"),
        ("checkout", "Create an editable baseline or archived nomination"),
        ("check", "Validate source without running it"),
        ("smoke", "Run one Dev scene, unscored"),
        ("calibrate", "Create or resume a five-seed reference"),
        ("evaluate", "Test a source directory against the local reference"),
        ("develop", "Launch one agent for Dev"),
        ("run", "Calibrate, develop, freeze and retest each selected task"),
    ]:
        q = commands.add_parser(name, help=about, description=about)
        if name == "verify":
            q.add_argument(
                "--assets",
                action="store_true",
                help="also check the eight external resources cached by ./rsi download",
            )
        if name in ("list", "verify", "leaderboard", "findings"):
            continue
        if name in ("run", "prepare", "download", "doctor", "calibrate"):
            q.add_argument(
                "--tasks",
                type=selector,
                default="all",
                metavar="TASK[,TASK...]",
                help="default all",
            )
        else:
            q.add_argument("task", choices=TASKS)
        if name == "card":
            q.add_argument("--gpu", type=int, help="include this GPU's cached Dev reference")
            continue
        if name == "download":
            from downloads import options

            options(q)
            continue
        if name == "prepare":
            q.add_argument(
                "--packs",
                default=None,
                help="optional existing, authorized private v1 pack cache",
            )
            q.add_argument(
                "--inputs",
                type=Path,
                default=None,
                help="recipient data root, defaults to RSI_INPUTS or RSI_HOME/inputs",
            )
            q.add_argument("--verify-only", action="store_true")
            q.add_argument(
                "--plan",
                action="store_true",
                help="show required inputs without downloading",
            )
            continue
        if name == "checkout":
            q.add_argument("--out", type=Path, required=True)
            q.add_argument("--from-agent", metavar="AGENT_ID")
            continue
        if name == "check":
            q.add_argument("--repo", type=Path, required=True)
            continue
        q.add_argument("--gpu", type=int, default=0, help="physical nvidia-smi index")
        if name == "doctor":
            q.add_argument("--host-only", action="store_true")
            continue
        if name in ("evaluate", "calibrate", "run"):
            q.add_argument(
                "--split",
                choices=("replay", "test") if name == "run" else EVALUATION_SEEDS,
                default="replay" if name == "run" else "dev",
                help="replay uses Dev scenes with seeds 1–3 (run default), test requires independent inputs"
                     if name == "run" else "dev uses seed 0, replay uses seeds 1–3 on Dev, test requires independent inputs",
            )
        if name == "calibrate":
            continue
        if name in ("evaluate", "smoke"):
            q.add_argument("--repo", type=Path, required=name == "evaluate")
            q.add_argument("--scene", help="single Dev diagnostic")
            q.add_argument(
                "--keep", action="store_true", help="retain large intermediate exports"
            )
            if name == "evaluate":
                q.add_argument(
                    "--require-calibrated",
                    action="store_true",
                    help="fail if references are missing",
                )
        q.add_argument(
            "--out", type=Path, help="fresh directory, default under RSI_HOME/runs"
        )
        if name in ("develop", "run"):
            agent_options(q)
            q.add_argument(
                "--probe",
                action="store_true",
                help="exercise the broker on one scene with the baseline adapter, unscored",
            )
    return p.parse_args()


def workdir(a):
    if a.out:
        return a.out.expanduser().resolve()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return HOME / "runs" / f"{stamp}-{a.command}-{getattr(a, 'task', 'batch')}"


def main():
    a = arguments()
    if a.command == "card":
        from cards import dev_reference, task_card

        reference = None
        if a.gpu is not None:
            from hardware import require_device

            os.environ["RSI_SPLIT"] = "dev"
            _, reference = dev_reference(a.task, a.gpu, require_device(a.gpu)["uuid"])
        print(task_card(a.task, CARDS[a.task]["hours"] * 3600, reference), end="")
        return
    if a.command == "list":
        for t, c in CARDS.items():
            print(f"{t:24} {c['hours']} h  {c['metric']}")
        return
    if a.command in ("leaderboard", "findings"):
        subprocess.run(
            [sys.executable, "-B", "-m", "rsi3d", a.command],
            cwd=PUBLISHED,
            check=True,
        )
        return
    if a.command == "verify":
        if a.assets:
            from downloads import EXTERNAL, checked

            for key in EXTERNAL:
                checked(key)
            print("Verified", len(EXTERNAL), "external resources.", flush=True)
        subprocess.run([sys.executable, "-B", str(TOOLS / "verify.py")], check=True)
        return
    tasks = a.tasks if hasattr(a, "tasks") else [a.task]
    if a.command == "download":
        from downloads import run

        return run(tasks, a)
    if a.command == "prepare":
        if a.packs and a.inputs:
            raise ValueError("Select either --inputs or --packs")
        if not a.packs:
            from local_inputs import plan, install_local

            if a.plan:
                return plan(tasks)
            path = a.inputs or INPUTS
            return install_local(tasks, path.expanduser().resolve(), a.verify_only)
        if a.plan:
            items = inventory()
            for field in ("size", "bytes"):
                total = sum(items[k][field] for k in needed(tasks))
                print(
                    f"{'Packs' if field == 'size' else 'Installed'}  {total / 1e9:.2f} GB"
                )
            print(*needed(tasks), sep="\n")
        else:
            install(tasks, a.packs, a.verify_only)
        return
    if a.command == "checkout":
        from submission import checkout

        if a.from_agent:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "rsi3d",
                    "checkout",
                    a.task,
                    a.from_agent,
                    str(a.out.resolve()),
                ],
                cwd=PUBLISHED,
                check=True,
            )
        else:
            checkout(a.task, a.out)
        return
    if a.command == "check":
        import tempfile

        from submission import snapshot

        with tempfile.TemporaryDirectory() as d:
            _, revision = snapshot(a.task, a.repo.resolve(), Path(d))
            print(revision)
        return
    if a.command == "doctor":
        from preflight import doctor

        if a.host_only:
            doctor(tasks, a.gpu, True)
        else:
            from runtime import assigned_gpu

            with assigned_gpu(a.gpu):
                doctor(tasks, a.gpu, False)
        return
    require_assets(tasks)
    exe = TORCH / "bin/python"
    if Path(sys.executable).resolve() != exe.resolve():
        os.execv(
            str(exe), [str(exe), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]]
        )
    os.environ["PATH"] = f"{TORCH}/bin:{os.environ['PATH']}"
    from evaluation import run_eval

    which = getattr(a, "split", "dev")
    os.environ["RSI_SPLIT"] = which
    if which == "test":
        sys.path.insert(0, str(TOOLS))
        from prepare_data import validate

        validate(tasks)
    if a.command == "calibrate":
        for task in tasks:
            run_eval(task, a.gpu, which, None, only_calibrate=True)
        return
    out = workdir(a)
    print(f"Output  {out}", flush=True)
    if a.command in ("evaluate", "smoke"):
        run_eval(
            a.task,
            a.gpu,
            which,
            out,
            a.repo.resolve() if a.repo else None,
            a.scene,
            a.command == "smoke",
            a.keep,
            not getattr(a, "require_calibrated", False),
        )
        return
    from broker import batch

    batch(tasks, a, out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as err:
        print(f"RSI v1  {err}", file=sys.stderr)
        raise SystemExit(1)
