"""Bounded source snapshots and the editor's local preflight."""

import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

EXTENSIONS = {
    ".py",
    ".cu",
    ".cuh",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".glsl",
    ".slang",
    ".sh",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".txt",
    ".md",
    ".csv",
}
MAX_BYTES = 32 * 1024 * 1024


def snapshot(root, dest=None, *, model_only=False):
    """Read regular files through directory descriptors. Never follow links."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a source directory")
    files = {}
    total = 0

    def fail(error):
        raise error

    for folder, dirs, names, directory in os.fwalk(root, onerror=fail):
        for name in dirs:
            if not stat.S_ISDIR(
                os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
            ):
                raise ValueError(f"Unexpected link {name}")
        dirs[:] = [n for n in dirs if n not in (".git", "__pycache__")]
        for name in names:
            path = (Path(folder) / name).relative_to(root)
            if any(part.startswith(".") for part in path.parts) or (
                path.suffix not in EXTENSIONS and not path.name.startswith("LICENSE")
            ):
                raise ValueError(
                    f"Keep build outputs and private files outside src. Unsupported file {path}"
                )
            if model_only and path.as_posix() != "model.py":
                raise ValueError("tttLRM accepts only model.py")
            fd = os.open(
                name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory
            )
            with os.fdopen(fd, "rb") as f:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError(f"Expected a regular file at {path}")
                body = f.read(MAX_BYTES - total + 1)
            total += len(body)
            if total > MAX_BYTES or len(files) >= 4096:
                raise ValueError("Source exceeds 32 MiB or 4096 files")
            if path.suffix == ".py":
                ast.parse(body, filename=str(path))
            files[path] = body
    if not files:
        raise ValueError("Empty source tree")
    identity = hashlib.sha256()
    for name, body in sorted(files.items()):
        identity.update(
            name.as_posix().encode()
            + b"\0"
            + hashlib.sha256(body).hexdigest().encode()
            + b"\0"
        )
    if dest is not None:
        dest = Path(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "src"
            for name, body in files.items():
                (staged / name).parent.mkdir(parents=True, exist_ok=True)
                (staged / name).write_bytes(body)
            staged.rename(dest)
    return identity.hexdigest()


if __name__ == "__main__":
    try:
        print(
            json.dumps(
                {
                    "ok": True,
                    "source_sha256": snapshot(
                        "/work/src",
                        model_only=os.getenv("RSI_CUSTOM_ENGINE") == "tttlrm",
                    ),
                }
            )
        )
    except (ValueError, OSError, SyntaxError) as error:
        sys.exit(str(error))
