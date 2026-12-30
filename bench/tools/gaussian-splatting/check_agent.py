"""Check a local CLI inside a credential-free, offline sandbox. Never start a model call."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from runtime import sandbox


def verify(agent, binary):
    path = binary or shutil.which(agent)
    if not path or not Path(path).is_file():
        raise ValueError(f"Missing standalone {agent} binary")
    cli = Path(path).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        box = sandbox(
            -1,
            [(cli, "/tools/" + agent)],
            [(tmp, "/agent-home")],
            dict(PATH="/usr/bin:/bin", HOME="/agent-home", LANG="C.UTF-8"),
            "/tmp",
        )
        opt = ["exec", "--help"] if agent == "codex" else ["--help"]
        check = subprocess.run(
            [*box, "/tools/" + agent, *opt], capture_output=True, text=True, timeout=90
        )
        output = check.stdout + check.stderr
        flags = (
            ["--model", "--skip-git-repo-check", "--ephemeral", "--json", "--sandbox"]
            if agent == "codex"
            else [
                "--model",
                "--no-server",
                "--print",
                "--effort",
                "--mode",
                "--output-format",
            ]
        )
        if check.returncode or not all(x in output for x in flags):
            raise RuntimeError(
                f"{agent} CLI did not expose the expected switches. {output[-300:]}"
            )
        print(f"{agent}  CLI executable and required flags verified offline")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("agent", choices=["codex", "agy"])
    p.add_argument("--binary", type=Path)
    a = p.parse_args()
    verify(a.agent, a.binary)
