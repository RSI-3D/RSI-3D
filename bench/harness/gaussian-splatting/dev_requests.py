"""Bounded Dev-only request and diagnostic records."""

import json
import os
import re
import stat


def valid_id(identifier):
    return (
        isinstance(identifier, str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", identifier) is not None
    )


class InvalidRequest(ValueError):
    def __init__(self, message, identifier=None):
        super().__init__(message)
        self.identifier = identifier


def next_request(work, inbox):
    entries = []
    for path in inbox.glob("*.json"):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            entries.append((info.st_mtime_ns, path.name, path))
    legacy = work / "request"
    try:
        info = legacy.lstat()
        if not stat.S_ISDIR(info.st_mode):
            entries.append((info.st_mtime_ns, legacy.name, legacy))
    except FileNotFoundError:
        pass
    return min(entries)[2] if entries else None


def consume(path, default_id, scenes, expected_id=None):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
                raise InvalidRequest("Invalid Dev request file")
            raw = f.read(4097)
    finally:
        path.unlink(missing_ok=True)
    if expected_id is not None and not valid_id(expected_id):
        raise InvalidRequest("Invalid request filename")
    if len(raw) > 4096:
        raise InvalidRequest("Oversized Dev request", expected_id)
    try:
        obj = json.loads(raw) if raw.strip() else {}
    except (ValueError, RecursionError) as exc:
        raise InvalidRequest("Invalid Dev request JSON", expected_id) from exc
    if not isinstance(obj, dict):
        raise InvalidRequest("Expected a Dev request object")
    identifier = obj.get("id", expected_id or default_id)
    if not valid_id(identifier):
        raise InvalidRequest("Invalid request ID")
    if expected_id is not None and identifier != expected_id:
        raise InvalidRequest("Request ID must match its filename", expected_id)
    if set(obj) - {"id", "scene"}:
        raise InvalidRequest("Expected {id, scene?}", identifier)
    scene = obj.get("scene")
    if scene is not None and scene not in scenes:
        raise InvalidRequest("Choose a scene from the Dev card", identifier)
    return identifier, scene


def reject(error, expected_id, work, responses):
    import uuid

    from runtime import read, save

    identifier = (
        expected_id if valid_id(expected_id) else getattr(error, "identifier", None)
    )
    if not valid_id(identifier):
        identifier = "invalid-" + uuid.uuid4().hex
    record = responses / (identifier + ".json")
    value = dict(id=identifier, status="finished", error=str(error))
    if record.exists():
        value = read(record)
    else:
        save(record, value)
    save(work / "response.json", value)


def token_usage(lines):
    totals = {}
    steps = {}

    def add(values):
        for k, v in values.items():
            totals[k] = totals.get(k, 0) + v

    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        if item.get("type") == "turn.completed":
            usage = item.get("usage")
            if isinstance(usage, dict):
                add({k: v for k, v in usage.items() if type(v) is int and v >= 0})
        if item.get("event") == "step_update":
            step = item.get("step_update")
            if not isinstance(step, dict) or not isinstance(step.get("usage"), dict):
                continue
            conv, idx = (
                step.get("conversation_id", item.get("conversation_id")),
                step.get("step_index"),
            )
            if not isinstance(conv, str) or type(idx) is not int:
                continue
            counts = {
                k: v for k, v in step["usage"].items() if type(v) is int and v >= 0
            }
            steps.setdefault((conv, idx), {}).update(counts)
    for counts in steps.values():
        add(counts)
    return dict(reported=bool(totals), tokens=totals)


def attempt_log_tail(path, start):
    """Read at most the last 12 lines and 4096 bytes written by this launch."""
    with path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        stream.seek(max(start, end - 4096))
        lines = stream.read(4096).decode(errors="replace").splitlines()
    return "\n".join(lines[-12:]).strip()


def log_tails(folder, limit=4):
    trial = folder / "seed-0"
    logs = [
        p
        for p in trial.rglob("*.log")
        if p.is_file()
        and not p.is_symlink()
        and p.resolve().is_relative_to(trial)
        and p.name
        in {
            "build.log",
            "fit.log",
            "fit-0.log",
            "fit-1.log",
            "train.log",
            "stage1.log",
            "stage2.log",
            "prepare.log",
            "infer.log",
            "judge.log",
            "draw.log",
            "render.log",
        }
    ]
    result = {}
    for path in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 2048))
            result[str(path.relative_to(trial))] = f.read(2048).decode(errors="replace")
    return result
