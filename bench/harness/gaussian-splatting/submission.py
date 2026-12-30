"""A submission is a source overlay. Drivers, scene commands and weights stay frozen."""

import hashlib
import shutil
from pathlib import Path

from check_submission import admissible, glm_header, problems
from general_method import check
from runtime import digest
from suite import TASK_SPECS


def freeze_request(task, repo, pin):
    """Publish a host-owned overlay before a request can enter the GPU queue."""
    import tempfile

    pin.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pin.parent) as temp:
        root = Path(temp)
        _, rev = snapshot(task, repo, root)
        (root / "submission").rename(pin)
    return rev


def checkout(task, dest):
    base = TASK_SPECS[task][3]
    dest.mkdir(parents=True, exist_ok=False)
    if base.is_file():
        shutil.copyfile(base, dest / "model.py")
    else:
        for f in sorted(base.rglob("*")):
            p = f.relative_to(base)
            if (
                f.is_file()
                and not f.is_symlink()
                and (admissible(task, p) or glm_header(p))
            ):
                (dest / p).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(f, dest / p)
                if glm_header(p):
                    (dest / p).chmod(0o444)


def snapshot(task, repo, dest):
    base = TASK_SPECS[task][3]
    identity = hashlib.sha256()
    staged = dest / "source"
    if base.is_file():
        staged.mkdir()
        shutil.copyfile(base, staged / "model.py")
    else:
        shutil.copytree(
            base,
            staged,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", ".git"),
        )
    overlay = dest / "submission"
    overlay.mkdir()
    if repo:
        errors = list(problems(task, repo))
        if errors:
            raise ValueError("\n".join(errors))
        for f in sorted(repo.rglob("*")):
            p = f.relative_to(repo)
            if ".git" in p.parts:
                continue
            if f.is_symlink():
                raise ValueError(f"Symlink is outside the submission interface: {p}")
            if f.is_dir():
                continue
            if glm_header(p):
                # problems() verified it; always use the judge copy in staged.
                continue
            if not f.is_file() or not admissible(task, p):
                raise ValueError(f"Protected or unsupported path: {p}")
            dst = staged / p
            if not dst.resolve().is_relative_to(staged.resolve()):
                raise ValueError(f"Invalid destination: {p}")
            frozen = overlay / p
            frozen.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, frozen)
            check(task, dst, frozen)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(frozen, dst)
    for f in sorted(staged.rglob("*")):
        if f.is_file() and admissible(task, f.relative_to(staged)):
            identity.update(
                str(f.relative_to(staged)).encode() + b"\0" + digest(f).encode() + b"\0"
            )
    return (staged / "model.py" if base.is_file() else staged), identity.hexdigest()


def dev_headers(task, work):
    """Mount the frozen header directories last, above the writable work mount."""
    base = TASK_SPECS[task][3]
    if not base.is_dir():
        return []
    mounts = []
    for d in base.glob("**/third_party/glm/glm"):
        rel = d.relative_to(base)
        if (work / "src" / rel).is_dir():
            mounts.extend(
                [
                    (d, Path("/tools/frozen") / rel),
                    (work / "src" / rel, Path("/work/src") / rel),
                ]
            )
    return mounts
