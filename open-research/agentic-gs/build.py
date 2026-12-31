"""Build Agentic GS from source. Run from any directory with the evaluation Python."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from profiles import COMPACT, POSE_FREE, UNPOSED, TRIAL, canonical_profile, expand_profiles

ROOT = Path(__file__).resolve().parent
BOOT = ROOT / "engine/bootstrap"
KNN = ROOT / "third_party/simple-knn"
VARIANTS = tuple(TRIAL)


def build_unposed(profile, arch, jobs):
    """Assemble a private copy of the exact front end and GS kernels for one trial."""
    family = "pose-free" if profile in POSE_FREE else "compact"
    base = ROOT / "variants" / family
    dest = ROOT / "build" / profile
    dest.parent.mkdir(exist_ok=True)
    if dest.is_symlink() or (dest.exists() and not (dest / ".compact-build").is_file()):
        raise ValueError(f"Refusing to replace an unrecognized build directory: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".compile-") as tmp:
        tree = Path(tmp) / "stage"
        for layer in ("common", profile.removeprefix(family + "-")):
            shutil.copytree(base / layer, tree, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.o", "*.so"))
        # The frozen recipes compile sm_89 with six jobs by default. Only adjust
        # the temporary recipe, leaving the archived sources unchanged.
        recipe = tree / "gs" / "build.py"
        command = recipe.read_text().replace("-arch=sm_89", "-arch=sm_" + arch)
        command = command.replace("ThreadPoolExecutor(6)", f"ThreadPoolExecutor({jobs})")
        recipe.write_text(command)
        subprocess.run([sys.executable, "-B", recipe], check=True)
        if profile in POSE_FREE:
            subprocess.run(
                ["nvcc", "-arch=sm_" + arch, "-O3", "-std=c++17", "-Xcompiler=-fPIC",
                 "-I", KNN, "--shared", KNN / "simple_knn.cu", BOOT / "knn.cu",
                 "-o", tree / "gs/knn.so"], check=True
            )
        extra = "knn.so" if profile in POSE_FREE else "libentropy.so"
        for lib in ("fit.so", "inference.so", extra, "libflashsfm.so"):
            if not (tree / "gs" / lib).is_file():
                raise RuntimeError(f"Missing {lib} for {profile}")
        (tree / ".compact-build").write_text(profile + "\n")
        if dest.exists():
            dest.rename(Path(tmp) / "previous")
        tree.rename(dest)
        print(f"Built {profile}", flush=True)


def build():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--only",
        type=canonical_profile,
        choices=(*VARIANTS, "fast", "stream", "compact", "pose-free", *UNPOSED),
        help="Select Fast, Light, Pose-Free, Compact or Stream. By default build Fast and Light.",
    )
    p.add_argument("--arch", default="89", help="CUDA SM, e.g. 89 for RTX 4090")
    p.add_argument("-j", "--jobs", default=2, type=int, help="parallel compiler processes")
    args = p.parse_args()
    if not args.arch.isdigit() or args.jobs < 1:
        p.error("supply a numeric --arch and a positive -j")
    for tool in ("nvcc", "gcc", "g++"):
        if not shutil.which(tool):
            p.error(f"missing {tool} on PATH")
    if args.only == "stream":
        from variants.stream.build import build_stream

        return build_stream(args.arch, args.jobs)
    spec = importlib.util.find_spec("torch")
    if not spec:
        p.error("Install CUDA-enabled PyTorch first")
    torch = Path(spec.origin).parent
    if not (torch / "lib/libtorch_cuda.so").exists():
        p.error("The selected Python has a CPU-only PyTorch installation")
    families = {"compact": COMPACT, "pose-free": POSE_FREE}
    if args.only in UNPOSED or args.only in families:
        for profile in families.get(args.only, [args.only]):
            build_unposed(profile, args.arch, args.jobs)
        return
    nvcc = ["nvcc", "-arch=sm_" + args.arch, "-O3", "-std=c++17", "-Xcompiler=-fPIC"]
    host = ["g++", "-std=c++17", "-fPIC"]
    targets = expand_profiles([args.only]) if args.only else VARIANTS
    directories = [BOOT] + [ROOT / "variants" / v for v in targets]

    def run(cmd, cwd):
        subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)

    # Never import a model or initialize CUDA while compiling.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".compile-") as tmp:
        scratch = Path(tmp)
        sort = scratch / "sort.o"
        run(host + ["-O1", "-I", torch / "include", "-c", BOOT / "sort.cpp", "-o", sort], scratch)
        jobs = []
        binaries = []
        for src in directories:
            stage = scratch / src.name
            stage.mkdir()
            for f in src.iterdir():
                if f.suffix in (".cu", ".cuh", ".cpp", ".h", ".py"):
                    shutil.copyfile(f, stage / f.name)
            if src.name == "0.5s":
                run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "import vector_codes, prefix; vector_codes.write(); prefix.write()",
                    ],
                    stage,
                )

            def fit_job(cwd=stage):
                run(
                    nvcc
                    + ["--use_fast_math", "--split-compile=4", "-c", "kernels.cu", "-o", "kernels.o"],
                    cwd,
                )
                run(
                    [
                        "nvcc",
                        "--shared",
                        "kernels.o",
                        sort,
                        "-L",
                        torch / "lib",
                        "-ltorch_cuda",
                        "-o",
                        "fit.so",
                    ],
                    cwd,
                )

            jobs.append((src.name, fit_job))
            binaries.append((src, "fit.so"))
            if src == BOOT:
                cmd = nvcc + ["-I", KNN, "--shared", KNN / "simple_knn.cu", "knn.cu", "-o", "knn.so"]
                jobs.append(("simple-knn", lambda cmd=cmd, cwd=stage: run(cmd, cwd)))
                binaries.append((src, "knn.so"))
            else:
                cmd = nvcc + ["--use_fast_math", "--shared", "inference.cu", "-o", "inference.so"]
                jobs.append((src.name + " renderer", lambda cmd=cmd, cwd=stage: run(cmd, cwd)))
                binaries.append((src, "inference.so"))
            if src.name == "light":
                jobs.append(
                    (
                        "range coder",
                        lambda cwd=stage: run(
                            host + ["-O3", "-march=native", "--shared", "prob.cpp", "-o", "libprob.so"], cwd
                        ),
                    )
                )
                binaries.append((src, "libprob.so"))
        with ThreadPoolExecutor(args.jobs) as pool:
            tasks = [(name, pool.submit(job)) for name, job in jobs]
            for name, task in tasks:
                task.result()
                print(f"Built {name}", flush=True)
        for src, lib in binaries:
            os.replace(scratch / src.name / lib, src / lib)
    print("Ready:", ", ".join(targets))


if __name__ == "__main__":
    build()
