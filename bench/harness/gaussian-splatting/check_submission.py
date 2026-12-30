"""Run python /tools/check_submission.py in the development container."""

import ast
import json
import os
from pathlib import Path

EXTENSIONS = {
    ".py",
    ".cu",
    ".cuh",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".slang",
    ".glsl",
    ".c",
}
PROTECTED = {
    "worker.py",
    "score.py",
    "fastgs_quality.py",
    "seeded_entry.py",
    "check_dev.py",
    "evaluate_rgb.py",
    "native_mask.py",
}


def admissible(task, p):
    if (
        p.suffix not in EXTENSIONS
        or p.name in PROTECTED
        or any(part.startswith(".") for part in p.parts)
    ):
        return False
    if task in {"tttlrm-inference", "tttlrm-memory"}:
        return str(p) == "model.py"
    if str(p) == "build.py":
        return True
    if task.startswith("perf-gs"):
        return p.parts[0] in {"src", "shaders"}
    if task == "omg4-pruning":
        return p.name in {"gradients.py", "native_recovery.py"}
    if task == "scaffold-rendering":
        return p.parts[0] in {"gaussian_renderer", "submodules"}
    return True


def glm_header(path):
    # These files are present for local compilation, never part of an overlay.
    return ("third_party", "glm", "glm") in zip(
        path.parts, path.parts[1:], path.parts[2:]
    ) and path.suffix in {".inl", ".hpp", ".h"}


def protected_source(task):
    if Path(__file__).parent == Path("/tools"):
        return Path("/tools/frozen")
    from suite import TASKS

    return TASKS[task][3]


def problems(task, repo):
    if not repo.is_dir() or repo.is_symlink():
        yield "Submission must be a real directory"
        return
    for f in sorted(repo.rglob("*")):
        p = f.relative_to(repo)
        if ".git" in p.parts:
            continue
        if f.is_symlink():
            yield f"Symlink is outside the submission interface: {p}"
        elif f.is_dir():
            continue
        elif glm_header(p) and f.is_file():
            original = protected_source(task) / p
            if (
                not original.is_file()
                or f.stat().st_size != original.stat().st_size
                or f.read_bytes() != original.read_bytes()
            ):
                yield f"Frozen GLM header differs or is unknown: {p}"
        elif not f.is_file() or not admissible(task, p):
            yield f"Protected or unsupported path: {p}"
        else:
            try:
                if p.suffix == ".py":
                    code = f.read_bytes()
                    ast.parse(code, filename=str(p))
            except (SyntaxError, ValueError, TypeError, OSError) as err:
                yield f"{p}: {err}"


if __name__ == "__main__":
    task = os.environ["RSI_DEV_TASK"]
    errors = list(problems(task, Path("/work/src")))
    print(json.dumps(dict(task=task, ok=not errors, errors=errors), indent=2))
    raise SystemExit(int(bool(errors)))
