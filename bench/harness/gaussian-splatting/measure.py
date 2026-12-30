"""One immutable revision evaluated on one GPU for a single seed."""

import os
import shutil

from runtime import RUNTIME, TORCH, dataset, direct, environment, execute, sandbox, save
from submission import snapshot
from suite import TASKS, python_root


def stage(task, src, folder, gpu, uuid, seed):
    tree, sha = snapshot(task, src, folder)
    method = TASKS[task][0]
    rt = python_root(task)
    if method in ("fastgs", "render"):
        shutil.copytree(
            TORCH
            / "extensions"
            / ("fastgs-train" if method == "fastgs" else "fastgs-render"),
            tree,
            dirs_exist_ok=True,
        )
    build_s = 0.0
    if tree.is_dir() and (tree / "build.py").is_file():
        from static_eval import anchor_paths, perf_paths
        from training import dynamic_paths

        cache = folder / "build-cache"
        cache.mkdir()
        env = environment(uuid, seed)
        env.update(PATH=f"{rt}/bin:{env['PATH']}", PYTHONPATH=f"/source:{TORCH}/native")
        ro = [rt]
        if method == "balanced":
            env.update(
                PYTHONPATH=perf_paths("/source/src"),
                VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json",
            )
        if method == "scaffold":
            env.update(PYTHONPATH=f"/source:{anchor_paths()}")
        if rt == RUNTIME:
            paths = dynamic_paths()
            env.update(PYTHONPATH=os.pathsep.join(map(str, paths)))
            ro.append(paths[0])
        box = sandbox(
            gpu, direct(ro), [(tree, "/source"), (cache, "/cache")], env, "/source"
        )
        build_s = execute(
            box + [rt / "bin/python", "/source/build.py"],
            folder / "build.log",
            timeout=180,
        )
    return tree, sha, build_s


def measure(task, tree, out, gpu, uuid, seed, scenes, reference=None, paired=False, *, credit_dir=None):
    out.mkdir()
    args = (tree, out, gpu, uuid, seed, scenes)
    if task == "fastgs-training":
        from training import static_fit

        rows = static_fit(task, *args)
    elif task in ("freetimegs-training", "omg4-pruning"):
        from training import dynamic

        rows = dynamic(task, *args)
    elif task == "perf-gs-quality":
        from static_eval import perf

        rows = perf(*args, reference, median=paired, credit_dir=credit_dir)
    elif task.endswith("-rendering"):
        from static_eval import rendering

        rows = rendering(task, *args)
    else:
        from feedforward import inference

        manifest = out / "manifest.json"
        save(
            manifest,
            [
                str(dataset() / "posed" / scene / "opencv_cameras.json")
                for scene in scenes
            ],
        )
        rows = inference("tttlrm", tree, out, gpu, uuid, seed, manifest)
    if [r["scene"] for r in rows] != scenes:
        raise ValueError("Incomplete or unordered scene coverage")
    save(out / "measurements.json", rows)
    return rows
