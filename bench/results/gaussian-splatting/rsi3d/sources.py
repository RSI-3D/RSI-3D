"""Recover the submitted files and the effective editable tree without executing them."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .scoring import require


def filemap(root):
    require(root.is_dir() and not root.is_symlink(), f"missing source folder {root}")
    tracks = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), f"unexpected symlink {path}")
        if path.is_file():
            tracks[path.relative_to(root)] = path
    return tracks


_NOTICES = json.loads(
    (Path(__file__).resolve().parents[1] / "notice-map.json").read_text()
)
_NOTICES_BY_DIGEST = {r["distributed"]: r for r in _NOTICES.values()}


def _historical_digest(data, record):
    """Validate the registered distribution prefix and hash the exact evaluated body."""
    kind = record.get("notice", "freetimegs++")
    if kind == "inria-2023":
        header, separator, body = data.partition(b"\n\n")
        lines = header.splitlines()
        require(
            separator
            and len(lines) == 10
            and lines[1] == b"# Copyright (C) 2023, Inria"
            and all(line.startswith(b"#") for line in lines),
            "bad Inria attribution",
        )
    else:
        require(kind == "freetimegs++", "unknown distribution notice")
        header, separator, body = data.partition(b"\n")
        require(
            separator and b"Modified for RSI-3D Bench v1" in header,
            "bad modification notice",
        )
    original = hashlib.sha256(body).hexdigest()
    require(original == record["original"], "invalid historical bytes")
    return original


def revision(files, *, archival=True):
    # Same Path order and NUL delimiters as harness/submission.py.
    out = hashlib.sha256()
    for name, path in sorted(files.items()):
        data = path.read_bytes()
        hexdigest = hashlib.sha256(data).hexdigest()
        if archival and hexdigest in _NOTICES_BY_DIGEST:
            hexdigest = _historical_digest(data, _NOTICES_BY_DIGEST[hexdigest])
        out.update(name.as_posix().encode() + b"\0" + hexdigest.encode() + b"\0")
    return out.hexdigest()


def load_source(root, index, variant="effective"):
    task = index["task"]
    base = root / "solutions" / task
    candidate = base / index["agent"]
    require(base.is_dir(), "The source edition is required for checkout")
    original = filemap(base / "baseline")
    spec = json.loads((root / "archive" / task / "metadata.json").read_text(encoding="utf8"))
    require(revision(original) == spec["baseline_source_sha256"], "wrong baseline")
    layout = json.loads((candidate / "layout.json").read_text(encoding="utf8"))
    edits = filemap(candidate / "changes")
    require(
        sorted(p.as_posix() for p in edits) == layout["added_or_modified"],
        "unexpected changes",
    )
    inherited = {Path(name) for name in layout["inherited_only"]}
    require(
        inherited <= original.keys() and inherited.isdisjoint(edits),
        "invalid inherited path",
    )
    effective = {**original, **edits}
    submitted = {
        name: path for name, path in effective.items() if name not in inherited
    }
    for key, count in (
        ("changed_files", len(edits)),
        ("submission_files", len(submitted)),
        ("inherited_files", len(inherited)),
    ):
        require(count == int(index[key]), f"wrong {key}")
    require(
        revision(submitted) == layout["submission_sha256"], "wrong submission digest"
    )
    require(
        revision(effective) == index["source_sha256"],
        "source does not match tested revision",
    )
    return {
        "effective": effective,
        "submitted": submitted,
        "baseline": original,
        "changes": edits,
    }[variant]


def checkout(root, index, variant, dest):
    files = load_source(root, index, variant)
    require(
        not dest.exists() and not dest.is_symlink(),
        f"destination already exists: {dest}",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "tree"
        stage.mkdir()
        for rel, path in files.items():
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / rel)
        out = revision(filemap(stage))
        require(
            out == revision(files)
            and revision(filemap(stage), archival=False)
            == revision(files, archival=False),
            "copy mismatch",
        )
        require(not dest.exists() and not dest.is_symlink(), "destination changed")
        stage.rename(dest)
    return out
