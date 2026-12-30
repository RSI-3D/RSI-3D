"""Pinned, explicit downloads for the Gaussian Splatting track. No GPU dependencies."""

import fcntl
import http.client
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from runtime import HOME, digest, read
from track_paths import ROOT, H

CONFIG = read(H / "conf/downloads.json")
EXTERNAL = CONFIG["files"]
METRICS = {
    r["path"]: dict(r, origin="metrics")
    for r in read(H / "conf/sources.json")["perceptual"]
}
CACHE = HOME / "downloads" / "gaussian-splatting-v1"
BLOCK = 4 << 20


def options(parser):
    parser.add_argument(
        "--only",
        choices=("upstream", "checkpoints", "metrics"),
        help="default: upstream files and project checkpoints. Metric networks are opt-in",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="import a local resource tree or folder of official downloads",
    )
    parser.add_argument(
        "--checkpoints",
        default=os.getenv("RSI_CHECKPOINTS") or CONFIG.get("checkpoint_base"),
        metavar="DIR|ZIP|HTTPS",
        help="local checkpoint directory, local ZIP or HTTPS repository resolve base",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=os.getenv("HF_ENDPOINT") or "https://huggingface.co",
        help="optional mirror for the two public Hugging Face weights",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="print the selected files without writing or downloading",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="check the selected files in the cache offline",
    )
    mode.add_argument(
        "--offline", action="store_true", help="use only cached or supplied local files"
    )


def selected(tasks, only=None):
    if only == "metrics":
        return METRICS
    kinds = {
        None: {"upstream", "checkpoint"},
        "upstream": {"upstream"},
        "checkpoints": {"checkpoint"},
    }[only]
    return {
        name: r
        for name, r in EXTERNAL.items()
        if r["origin"] in kinds and set(tasks).intersection(r["tasks"])
    }


def path_for(name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or str(rel) != name or not rel.parts:
        raise ValueError("Unsafe resource name")
    if CACHE.resolve().is_relative_to(ROOT):
        raise ValueError("Choose RSI_HOME outside the repository")
    f = CACHE / rel
    if f.is_symlink() or not f.resolve().is_relative_to(CACHE.resolve()):
        raise ValueError(f"Unsafe cache path for {name}")
    return f


def matches(f, r):
    return (
        f.is_file()
        and not f.is_symlink()
        and f.stat().st_size == r["size"]
        and digest(f) == r["sha256"]
    )


def checked(name):
    f = path_for(name)
    if not matches(f, EXTERNAL[name]):
        hint = (
            " --checkpoints DIR_OR_ZIP"
            if EXTERNAL[name]["origin"] == "checkpoint"
            else ""
        )
        raise ValueError(
            f"Missing or invalid {name}. Run ./rsi download --tasks {EXTERNAL[name]['tasks'][0]}{hint}"
        )
    return f


def https_base(value):
    parts = urllib.parse.urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "Expected an HTTPS base URL without credentials, query or fragment"
        )
    return value.rstrip("/")


def source_for(name, record, opts):
    if record["origin"] == "checkpoint" and opts.checkpoints:
        base = opts.checkpoints
        if "://" in base:
            return https_base(base) + "/" + name
        folder = Path(base).expanduser()
        if folder.is_file():
            return folder
        return folder / name
    if opts.source is not None:
        folder = opts.source.expanduser()
        f = folder / name
        if not f.exists() and record["origin"] != "checkpoint":
            return folder / f.name
        return f
    if record["origin"] == "checkpoint":
        return None
    url = record["url"]
    if url.startswith("https://huggingface.co/"):
        url = https_base(opts.hf_endpoint) + url[len("https://huggingface.co") :]
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Only HTTPS downloads are supported")
    return url


def copy_bytes(reader, part, total, append=False):
    n = part.stat().st_size if append else 0
    with part.open("ab" if append else "wb") as out:
        while True:
            buf = reader.read(BLOCK)
            if not buf:
                break
            if n + len(buf) > total:
                raise ValueError("Resource exceeds the pinned size")
            out.write(buf)
            n += len(buf)
    return n


def local_file(src, name, part, record):
    if not src.is_file():
        raise FileNotFoundError(f"No local source at {src}")
    if record["origin"] == "checkpoint" and src.suffix.lower() == ".zip":
        # Only read the exact pinned member. No extraction to caller-controlled names.
        with zipfile.ZipFile(src) as archive:
            found = [m for m in archive.infolist() if m.filename == name]
            if len(found) != 1 or found[0].file_size != record["size"]:
                raise ValueError(f"Missing, duplicate or wrong-size ZIP member {name}")
            with archive.open(found[0]) as reader:
                copy_bytes(reader, part, record["size"])
    else:
        if src.stat().st_size != record["size"]:
            raise ValueError(f"Wrong file size for {src}")
        with src.open("rb") as reader:
            copy_bytes(reader, part, record["size"])


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing non-HTTPS download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_file(url, part, record):
    size = record["size"]
    opener = urllib.request.build_opener(SecureRedirect)
    for attempt in range(3):
        n = part.stat().st_size if part.exists() else 0
        if n >= size:
            if matches(part, record):
                return
            part.unlink()
            n = 0
        headers = {"User-Agent": "RSI-3D-Bench/v1", "Accept-Encoding": "identity"}
        if n:
            headers["Range"] = f"bytes={n}-"
        try:
            with opener.open(
                urllib.request.Request(url, headers=headers), timeout=90
            ) as response:
                if response.status == 206:
                    expected = f"bytes {n}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError("Invalid partial download range")
                elif response.status != 200:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                received = copy_bytes(
                    response, part, size, append=(response.status == 206 and n > 0)
                )
            if received == size:
                if n and not matches(part, record):
                    # A stale prefix can be repaired by a full request.
                    part.unlink()
                    if attempt == 2:
                        raise ValueError("SHA-256 mismatch after resuming")
                else:
                    return
        except urllib.error.HTTPError as err:
            if err.code == 416 and n:
                part.unlink(missing_ok=True)
            elif err.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise ValueError(
                    f"HTTP {err.code} from {urllib.parse.urlsplit(url).hostname}"
                ) from None
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ) as err:
            if attempt == 2:
                raise ValueError(
                    f"Transfer interrupted ({type(err).__name__}). Retry to resume."
                ) from None
        if attempt != 2:
            time.sleep(2**attempt)
    raise ValueError("Incomplete download. Run the same command to resume.")


def obtain(name, record, opts):
    dest = path_for(name)
    if matches(dest, record):
        return "Verified"
    if opts.verify_only:
        raise ValueError("Missing or mismatched cached file")
    src = source_for(name, record, opts)
    if src is None:
        raise ValueError(
            "Project checkpoints are separate. Use --checkpoints DIR_OR_ZIP or set RSI_CHECKPOINTS."
        )
    if opts.offline and isinstance(src, str):
        raise ValueError(
            "Missing in offline mode. Provide a local --source or --checkpoints."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.is_symlink() or (
        part.exists() and (not part.is_file() or part.stat().st_nlink != 1)
    ):
        raise ValueError("Unsafe partial file")
    if dest.exists() and not dest.is_file():
        raise ValueError("Cache destination must be a file")
    if isinstance(src, Path):
        if src.resolve() == part.resolve():
            raise ValueError("Source and staging paths coincide")
        print("Import   " + name, flush=True)
        local_file(src, name, part, record)
    else:
        print("Download " + name, flush=True)
        http_file(src, part, record)
    if not matches(part, record):
        part.unlink(missing_ok=True)
        raise ValueError(
            "Size or SHA-256 mismatch. The existing cache entry was left unchanged."
        )
    part.replace(dest)
    return "Ready"


def run(tasks, opts):
    items = selected(tasks, opts.only)
    print(f"Cache    {CACHE}")
    if not items:
        print(
            "No matching large files. See ./rsi prepare --plan for scene access and --only metrics for feature networks."
        )
        return
    print(f"{len(items)} files, {sum(v['size'] for v in items.values()) / 1e6:,.2f} MB")
    for name in items:
        path_for(name)
    if opts.plan:
        for name, r in items.items():
            src = source_for(name, r, opts)
            print(
                f"{name}  {r['size'] / 1e6:.2f} MB  {src or 'local --checkpoints DIR_OR_ZIP required'}"
            )
        print(
            "No download requested. Review the component terms in bench/docs/gaussian-splatting/DATA.md before use."
        )
        return
    errors = []

    def process():
        for name, r in items.items():
            try:
                print(f"{obtain(name, r, opts):8} {name}", flush=True)
            except (ValueError, OSError, zipfile.BadZipFile, RuntimeError) as err:
                errors.append(f"{name} — {err}")

    if opts.verify_only:
        process()
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / ".download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            process()
    if errors:
        raise ValueError(
            f"{len(errors)} of {len(items)} resources unavailable\n" + "\n".join(errors)
        )
    print(f"All {len(items)} files passed byte count and SHA-256 checks.")
