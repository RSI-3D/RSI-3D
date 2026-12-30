"""Build local runtimes below RSI_HOME. No prebuilt developer environments are distributed."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from runtime import HOME, CUDA
from track_paths import BASELINES, H
from assets import stamp_local, installed, inventory

from python_setup import PROFILES, check_build, required_profiles
from suite import TASKS

FAST = BASELINES / "fastgs-train/submodules"
EXT = "diff-gaussian-rasterization_fastgs"


def install(profile, plan, provider=None):
    version, pt, tv, cu = PROFILES[profile]
    dest = HOME / "runtime" / profile
    key = "env-" + profile
    req = H / "conf" / ("requirements-" + profile + ".txt")
    print(profile, "Python", version, "torch", pt, cu, req.name, flush=True)
    if plan:
        print(req.read_text().strip())
        return
    if installed(key, inventory()[key]):
        print("Present", dest)
        return
    if (
        dest.is_symlink()
        or not dest.resolve().is_relative_to(HOME)
        or (dest.exists() and not (dest / ".building-v1").is_file())
    ):
        raise ValueError(f"Unmanaged destination {dest}. Use a fresh RSI_HOME.")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / ".building-v1").touch()
    env = dict(
        os.environ,
        CUDA_HOME=str(CUDA),
        PATH=f"{dest}/bin:{CUDA}/bin:" + os.environ["PATH"],
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TORCH_CUDA_ARCH_LIST="8.9",
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.setdefault("MAX_JOBS", "4")
    py = dest / "bin/python"

    def run(*args, cwd=dest):
        subprocess.run(list(map(str, args)), env=env, cwd=cwd, check=True)

    if provider == "uv":
        # The same prefix is bound into the offline worker. A venv symlink
        # into the editor's home directory would break at evaluation time.
        prefix = dest / ".python"
        run("uv", "python", "install", version, "--install-dir", prefix, "--no-bin")
        matches = [
            p
            for p in prefix.glob("cpython-*/bin/python" + version)
            if p.is_file() and not p.parents[1].is_symlink()
        ]
        if len(matches) != 1 or not matches[0].resolve().is_relative_to(prefix):
            raise ValueError(f"Expected one local Python {version} in {prefix}")
        run(matches[0], "-Im", "venv", dest)
    else:
        run("/usr/bin/python" + version, "-Im", "venv", "--copies", dest)

    def pip(*args):
        run(py, "-m", "pip", "install", "--disable-pip-version-check", *args)

    pip("pip>=24", "setuptools>=69,<81", "wheel", "ninja", "packaging")
    pip(
        "torch==" + pt + "+" + cu,
        "torchvision==" + tv + "+" + cu,
        "--extra-index-url",
        "https://download.pytorch.org/whl/" + cu,
    )
    pip("-r", req)

    def build(src, where):
        # setup.py is run in a disposable copy. Never edit the pinned sources.
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            work = Path(temp) / "module"
            shutil.copytree(src, work)
            # Git and ZIP do not preserve empty package directories. Let
            # setuptools create extension namespaces under its own build root.
            lib = Path(temp) / "lib"
            run(py, "setup.py", "build_ext", "--build-lib", lib, cwd=work)
            so = list(lib.rglob("*.so"))
            if not so:
                raise ValueError(f"No compiled module in {src}")
            for f in so:
                dst = where / f.relative_to(lib)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
            if where.name != EXT:
                for f in work.rglob("*.py"):
                    if (
                        len(f.relative_to(work).parts) < 2
                        or "build" in f.relative_to(work).parts
                    ):
                        continue
                    dst = where / f.relative_to(work)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst)

    if profile == "static":
        pip(
            "torch-scatter==2.1.2+pt24cu121",
            "--only-binary=:all:",
            "--no-deps",
            "--no-index",
            "-f",
            "https://data.pyg.org/whl/torch-2.4.0+cu121.html",
        )
        for name in ("extra/env_hac", "extra/env_deps", "extra/venv_packages", "perf"):
            (dest / name).mkdir(parents=True, exist_ok=True)
        build(FAST / "simple-knn", dest / "native")
        build(FAST / "fused-ssim", dest / "native")
        build(
            BASELINES / "Scaffold-GS/submodules/diff-gaussian-rasterization",
            dest / "extra/venv_packages",
        )
        # Both upstream modules use the same kernels. Only the FastGS copy
        # includes <cfloat>, which CUDA 12.6 needs for FLT_MAX. Compile once.
        shutil.copytree(
            dest / "native/simple_knn",
            dest / "extra/venv_packages/simple_knn",
            dirs_exist_ok=True,
        )
        for family in ("fastgs-train", "fastgs-render"):
            rel = Path(family) / "submodules" / EXT
            build(BASELINES / rel, dest / "extensions" / rel)
    else:
        # Either a precompiled wheel or the local JIT build can provide gsplat.csrc.
        ver = "1.5.3" if profile == "dynamic" else "1.5.0"
        env["BUILD_NO_CUDA"] = "1"
        pip("--no-build-isolation", "gsplat==" + ver)
        lib = dest / "lib" / ("python" + version) / "site-packages"
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            env["TORCH_EXTENSIONS_DIR"] = tmp
            run(
                py,
                "-c",
                """from gsplat.cuda._backend import _C
import pathlib,shutil,sys
p=pathlib.Path(sys.argv[1])
assert _C is not None
if _C.__name__.split('.')[-1]=='gsplat_cuda':
    shutil.copyfile(_C.__file__,p/'gsplat_cuda.so')
else:
    (p/'gsplat_cuda.py').write_text('import sys\\nfrom gsplat import csrc\\nsys.modules[__name__]=csrc\\n')
""",
                lib,
            )
            del env["TORCH_EXTENSIONS_DIR"]
        run(
            py,
            "-c",
            "import torch,gsplat,gsplat_cuda; gsplat.csrc=gsplat_cuda; from gsplat.cuda._backend import _C; assert _C is gsplat_cuda",
        )
        if profile == "dynamic":
            for m in ("fixed", "ssim-a800"):
                build(H / "native/dynamic" / m, dest / "native" / m)
            build(FAST / "simple-knn", dest / "native")
    (dest / ".building-v1").unlink()
    stamp_local(key, dest)
    print("Ready", dest)


def main():
    parser = argparse.ArgumentParser(prog="./rsi setup", description=__doc__)
    parser.add_argument(
        "profiles",
        nargs="*",
        metavar="PROFILE",
        help="static, dynamic, feedforward or all",
    )
    parser.add_argument(
        "--tasks", help="Resolve the runtimes for comma-separated task names or all"
    )
    parser.add_argument(
        "--python-provider",
        choices=("auto", "system", "uv"),
        default="auto",
        help="Prefer complete system Python, otherwise use uv if available",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check build prerequisites without downloading",
    )
    mode.add_argument(
        "--plan", action="store_true", help="List versions without installing"
    )
    args = parser.parse_args()
    if args.tasks is not None:
        if args.profiles:
            parser.error("Choose profiles or --tasks")
        tasks = list(TASKS) if args.tasks == "all" else args.tasks.split(",")
        if any(t not in TASKS for t in tasks):
            parser.error("Unknown task. Use ./rsi list")
        names = required_profiles(tasks)
    else:
        if not args.profiles or any(n not in (*PROFILES, "all") for n in args.profiles):
            parser.error(
                "Specify --tasks NAME or one or more of static, dynamic, feedforward, all"
            )
        names = (
            list(PROFILES)
            if "all" in args.profiles
            else list(dict.fromkeys(args.profiles))
        )
    providers = {} if args.plan else check_build(names, args.python_provider)
    if args.check:
        print("Build prerequisites passed. No packages installed.")
        return
    for name in names:
        install(name, args.plan, providers.get(name))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup failed. {exc}")
