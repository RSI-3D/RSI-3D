"""Offline command line for the RSI-3D Bench results edition."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .archive import ROOT, check_hashes, lookup, paired, rebuild, table
from .scoring import evaluate
from .sources import checkout


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(prog="python3 -m rsi3d", description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    check = actions.add_parser(
        "verify",
        help="check the archive, measurements, Dev selections, scores and costs",
    )
    check.add_argument(
        "--sources",
        action="store_true",
        help="also verify all source trees in the source edition",
    )
    board = actions.add_parser(
        "leaderboard", help="recompute all results and list the agent ranking"
    )
    board.add_argument(
        "--strict",
        action="store_true",
        help="give failed tasks zero points and retain all weights",
    )
    board.add_argument(
        "--out",
        type=Path,
        help="write leaderboard.csv and scores.csv to a new directory",
    )
    actions.add_parser("findings", help="recompute the main research comparisons")
    actions.add_parser("list", help="list task and agent IDs")
    for name, desc in (
        ("inspect", "show an individual result and signed margins"),
        ("checkout", "restore the editable files of a submission without running code"),
    ):
        cmd = actions.add_parser(name, help=desc)
        cmd.add_argument("task")
        cmd.add_argument("agent")
        if name == "checkout":
            cmd.add_argument("destination", type=Path)
            cmd.add_argument(
                "--variant",
                default="effective",
                choices=["effective", "submitted", "changes", "baseline"],
            )
    args = parser.parse_args()
    if args.command == "findings":
        from .findings import study

        rebuild()
        print(json.dumps(study(), indent=2))
        return
    if args.command == "list":
        index = table("index")
        for task in dict.fromkeys(i["task"] for i in index):
            print(task)
        print()
        for agent, model in dict.fromkeys((i["agent"], i["model"]) for i in index):
            print(f"{agent:<25} {model}")
        return
    if args.command in ("inspect", "checkout"):
        item = lookup(args.task, args.agent)
        if args.command == "inspect":
            print(
                json.dumps(
                    {**item, **evaluate(paired(item))}, indent=2, allow_nan=False
                )
            )
        else:
            sha = checkout(ROOT, item, args.variant, args.destination)
            print(
                f"Restored {args.variant} files to {args.destination}\nHistorical source SHA-256 {sha}"
            )
        return
    if args.command == "verify":
        checked = check_hashes(ROOT)
        if args.sources:
            checked += check_hashes(ROOT / "solutions")
        models, rows = rebuild(args.sources)
        passed = sum(row["passed"] for row in rows)
        print(
            f"Verified {checked} file digests, {len(models)} agents, {len(rows)} submissions, "
            f"{3 * len(rows)} seed records and {len(table('trajectories'))} Dev requests."
        )
        print(
            f"Hidden checks passed for {passed}/{len(rows)} submissions. Both scoring policies agree with the website."
        )
        if args.sources:
            print(
                "Verified every original submission digest and effective source revision."
            )
        return
    models, rows = rebuild()
    key = "strict" if args.strict else "score"
    models.sort(key=lambda x: -x[key])
    print(f"{'Rank':>4}  {'Agent':<22} {'Score':>7}  {'Passed':>6}  {'Est. USD':>9}")
    for pos, entry in enumerate(models, 1):
        print(
            f"{pos:>4}  {entry['model']:<22} {entry[key]:>7.2f}  {entry['passed']:>4}/8  {entry['estimated_usd']:>9.2f}"
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        write_rows(args.out / "leaderboard.csv", models)
        write_rows(args.out / "scores.csv", rows)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ArithmeticError,
    ) as exc:
        sys.exit(f"rsi3d: {exc}")
