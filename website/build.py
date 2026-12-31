"""Rebuild the bilingual RSI-3D Lite site from this checkout and a local media pack."""

import argparse
import base64
import csv
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import fmean, harmonic_mean
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASE = ROOT / "open-research/agentic-gs"
sys.path[:0] = [str(HERE), str(ROOT / "open-research/tools")]
import catalog
import forms
from blog_page import write_blog
from project_links import add_links
from directory.build_directory import build, homepage_examples


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


def pose_free_rows(path):
    """Render native results directly from the published scene measurements."""
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    parts = []
    for profile, budget in (("pose-free-1s", 1), ("pose-free-10s", 10)):
        group = [r for r in rows if r["profile"] == profile]
        if len(group) != 52 or len({(r["scene"], r["seed"]) for r in group}) != 52:
            raise ValueError(f"Incomplete Pose-Free measurements for {profile}")

        def mean(metric):
            return fmean(float(r[metric]) for r in group)

        fps = harmonic_mean(float(r["fps"]) for r in group)
        parts.append(
            f'<tr><th scope="row">{budget} s</th><td>{mean("camera_s"):.3f} s</td>'
            f'<td>{mean("seconds"):.3f} s</td><td>{mean("model_bytes") / 1e6:.2f} MB</td>'
            f'<td>{mean("psnr"):.3f}</td><td>{mean("ssim"):.4f}</td>'
            f'<td>{mean("lpips"):.4f}</td><td>{fps:.0f}</td></tr>'
        )
    return "".join(parts)


def copy_media(source, target):
    records = json.loads((HERE / "media.json").read_text())
    with ExitStack() as stack:
        archive = None
        if source.is_file():
            archive = stack.enter_context(zipfile.ZipFile(source))
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError("Duplicate file in the media ZIP")
        elif not source.is_dir():
            raise ValueError(
                "Use the local media ZIP or a directory with its contents."
            )
        for name, row in records.items():
            dest = target / name
            if Path(name).is_absolute() or ".." in Path(name).parts or dest.exists():
                raise ValueError(f"Unexpected media path {name}")
            if archive:
                if archive.getinfo(name).file_size != row["bytes"]:
                    raise ValueError(f"Unexpected size for {name}")
                stream = archive.open(name)
            else:
                path = source / name
                if (
                    not path.resolve().is_relative_to(source)
                    or path.stat().st_size != row["bytes"]
                ):
                    raise ValueError(f"Invalid media source for {name}")
                stream = path.open("rb")
            digest = hashlib.sha256()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with stream, dest.open("xb") as out:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Media checksum failed for {name}")
    print(f"Verified {len(records)} media files.")


def assemble(target, source, repository, *, pages=False):
    registry = catalog.load()
    shutil.copytree(
        HERE / "src", target, ignore=shutil.ignore_patterns(".*", "__pycache__")
    )
    copy_media(source, target)
    results = ROOT / "bench/results/gaussian-splatting/data"
    for name in (
        "costs",
        "evidence",
        "findings",
        "frontier",
        "results",
        "trajectories",
    ):
        shutil.copyfile(results / f"{name}.csv", target / f"{name}.csv")
    data = target / "agentic-gs/data"
    data.mkdir()
    for file in sorted((CASE / "study").glob("*.csv")):
        shutil.copyfile(file, data / file.name)
    for name in ("reproduction.csv", "replay.csv"):
        shutil.copyfile(CASE / "docs" / name, data / name)
    # Both RGB variants use the same public scene measurements as the offline CLI.
    for name in ("pose-free.csv", "compact.csv", "compact-summary.csv"):
        shutil.copyfile(CASE / "reference" / name, data / name)
    with (data / "compact-summary.csv").open() as handle:
        points = list(csv.DictReader(handle))
    if len(points) != 15 or any(int(r["files"]) != 52 for r in points):
        raise ValueError("Incomplete Compact release grid")
    page = target / "agentic-gs/index.html"
    payload = compact(points).replace("<", "\\u003c")
    native = pose_free_rows(data / "pose-free.csv")
    page.write_text(page.read_text().replace("<!--pose-free-rows-->", native)
                    .replace("<!--compact-data-->", payload))
    for name in forms.FORMS:
        shutil.copyfile(ROOT / "open-research/submissions" / f"{name}.md", target / f"{name}.md")
    guides = {}
    for name in ("CONTRIBUTING.md", "CONTRIBUTING.zh-CN.md"):
        shutil.copyfile(ROOT / name, target / name)
        guides[name] = (
            "data:text/markdown;charset=utf-8;base64,"
            + base64.b64encode((ROOT / name).read_bytes()).decode()
        )
    topics = build(target, registry)
    index = target / "index.html"
    index.write_text(homepage_examples(target, index.read_text(), topics))
    write_blog(target, pages=pages)
    add_links(target, repository)
    if pages:
        (target / ".nojekyll").touch()
    records = target / "assets/records.js"
    with records.open("a") as out:
        for key, obj in [
            ("OPEN_TOPICS", topics),
            ("FORMS", forms.drafts(repository)),
            ("GUIDES", guides),
        ]:
            out.write(f"const {key}={compact(obj)};\n")


def verify(target):
    expected = {
        name: sha
        for sha, name in (
            row.split("  ", 1)
            for row in (HERE / "reference.sha256").read_text().splitlines()
        )
    }
    actual = {
        f.relative_to(target).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in target.rglob("*")
        if f.is_file()
    }
    changed = sorted(
        k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
    )
    if changed:
        raise ValueError("Files differing from the preview\n" + "\n".join(changed))
    print(f"All {len(actual)} files match the archived Lite site.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--media", required=True, type=Path, help="local media ZIP or directory"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "dist/site", help="new output directory"
    )
    parser.add_argument(
        "--repository",
        default="",
        help="optional https://github.com/owner/repository for issue links",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare the unmodified preview with its SHA-256 manifest",
    )
    parser.add_argument(
        "--pages",
        action="store_true",
        help="serve blog media as cacheable files and add .nojekyll for GitHub Pages",
    )
    opts = parser.parse_args()
    if opts.pages and opts.verify:
        parser.error("--verify expects the portable blog. Omit it for --pages.")
    if opts.repository:
        if not re.fullmatch(
            r"https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*",
            opts.repository,
        ):
            parser.error("Expected https://github.com/owner/repository")
        if opts.verify:
            parser.error(
                "--verify checks the original preview with no configured repository"
            )
    dest = opts.out.expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        parser.error("Choose a new output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "site"
        assemble(stage, opts.media.expanduser().resolve(), opts.repository, pages=opts.pages)
        if opts.verify:
            verify(stage)
        stage.rename(dest)
    print(dest / "index.html")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"Build failed. {exc}")
