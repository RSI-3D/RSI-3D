"""Install selected, digest-pinned artifacts into a private local data root."""

import fcntl
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from runtime import HOME, H, digest, read, save
from suite import packages

LOCK = H / "conf" / "artifacts.json"


def inventory():
    return read(LOCK)["packages"]


def needed(tasks):
    return list(dict.fromkeys(key for task in tasks for key in packages(task)))


def installed(key, entry):
    root = HOME / entry["root"]
    stamp = root / ".rsi-artifact.json"
    if root.is_symlink() or not stamp.is_file() or stamp.is_symlink():
        return False
    data = read(stamp)
    return data == entry or (
        data.get("origin") == "local-v1"
        and data.get("key") == key
        and data.get("root") == entry["root"]
        and isinstance(data.get("sha256"), str)
        and len(data["sha256"]) == 64
    )


def local_hash(folder):
    import hashlib

    h = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if (
            f == folder / ".rsi-artifact.json"
            or "__pycache__" in f.parts
            or f.suffix == ".pyc"
        ):
            continue
        if f.is_symlink():
            content = "link " + str(f.readlink())
        elif f.is_file():
            content = digest(f)
        else:
            continue
        h.update(
            f.relative_to(folder).as_posix().encode() + b"\0" + content.encode() + b"\0"
        )
    return h.hexdigest()


def stamp_local(key, folder):
    save(
        folder / ".rsi-artifact.json",
        dict(
            origin="local-v1",
            key=key,
            root=inventory()[key]["root"],
            sha256=local_hash(folder),
        ),
    )


def identity(key):
    entry = inventory()[key]
    if not installed(key, entry):
        raise ValueError("Missing package " + key)
    return read(HOME / entry["root"] / ".rsi-artifact.json")["sha256"]


def require_assets(tasks):
    items = inventory()
    missing = [k for k in needed(tasks) if k not in items or not installed(k, items[k])]
    for task, model in (
        ("freetimegs-training", "init.pt"),
        ("omg4-pruning", "gaussians.pt"),
    ):
        if task in tasks:
            for scene in ("coffee", "beef"):
                target = HOME / "dev" / scene / model
                if target.is_symlink() or not target.is_file():
                    missing.append(f"{scene}/{model}")
    if missing:
        raise ValueError(
            "Missing or mismatched artifacts. Run ./rsi prepare --plan and follow bench/docs/gaussian-splatting/DATA.md. Missing "
            + ", ".join(missing)
        )


def locate(source, entry):
    name = entry["filename"]
    if Path(name).name != name:
        raise ValueError("Bad artifact name")
    if source.startswith(("https://", "http://")):
        cache = HOME / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        final = cache / name
        if (
            final.is_file()
            and final.stat().st_size == entry["size"]
            and digest(final) == entry["sha256"]
        ):
            return final
        temp = cache / (name + ".part")
        url = source.rstrip("/") + "/" + urllib.parse.quote(name)
        n = temp.stat().st_size if temp.exists() else 0
        if n >= entry["size"]:
            n = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={n}-"} if n else {})
        with urllib.request.urlopen(req, timeout=90) as r:
            partial = n and r.status == 206
            if partial and not r.headers.get("Content-Range", "").startswith(
                f"bytes {n}-"
            ):
                raise ValueError("Bad resume range")
            with temp.open("ab" if partial else "wb") as f:
                for buf in iter(lambda: r.read(2**20), b""):
                    f.write(buf)
                    if f.tell() > entry["size"]:
                        raise ValueError("Package exceeds manifest size")
        if temp.stat().st_size != entry["size"] or digest(temp) != entry["sha256"]:
            raise ValueError(f"Download verification failed for {name}. Inspect {temp}")
        temp.replace(final)
        return final
    path = Path(source).expanduser() / name
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Package verification failed for {name}")
    return path.resolve()


def install(tasks, source, check_only=False):
    items = inventory()
    keys = needed(tasks)
    HOME.mkdir(parents=True, exist_ok=True)
    with (HOME / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for key in keys:
            e = items[key]
            dest = HOME / e["root"]
            if not dest.resolve().is_relative_to(HOME) or dest.is_symlink():
                raise ValueError("Unsafe install path")
            if installed(key, e) and not check_only:
                print(f"Present  {key}")
                continue
            print(f"Verify   {key}  {e['size'] / 1e9:.2f} GB", flush=True)
            path = locate(source, e)
            if check_only:
                continue
            if dest.exists():
                raise FileExistsError(
                    f"Directory not managed by this release. Use a fresh RSI_HOME. {dest}"
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(dest.parent).free < e["bytes"]:
                raise OSError(f"Insufficient free space for {key}")
            with tempfile.TemporaryDirectory(
                dir=dest.parent, prefix=".install-"
            ) as tmp:
                stage = Path(tmp) / "payload"
                stage.mkdir()
                # These archives are authored by the maintainers and verified against the release lock above.
                subprocess.run(
                    [
                        "tar",
                        "--zstd",
                        "--no-same-owner",
                        "--no-same-permissions",
                        "-xf",
                        path,
                        "-C",
                        stage,
                    ],
                    check=True,
                )
                total = 0
                for p in stage.rglob("*"):
                    if p.is_symlink() or not (p.is_file() or p.is_dir()):
                        raise ValueError(f"Invalid archive member {p.name}")
                    if p.is_file():
                        total += p.stat().st_size
                if total != e["bytes"]:
                    raise ValueError(f"Unpacked size mismatch for {key}")
                save(stage / ".rsi-artifact.json", e)
                stage.rename(dest)
            print(f"Ready    {key}", flush=True)
