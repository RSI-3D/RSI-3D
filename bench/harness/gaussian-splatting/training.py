import importlib.util
import os
import shutil
from pathlib import Path

from runtime import (
    DYNAMIC,
    RUNTIME,
    STATIC,
    TORCH,
    WEIGHTS,
    H,
    dataset,
    digest,
    direct,
    environment,
    execute,
    prepared,
    read,
    sandbox,
    save,
)
from scene_inputs import build_once, dynamic_input, static_input, static_views

DATA = dataset() / "static"
EXT = "submodules/diff-gaussian-rasterization_fastgs"
SEEDS = STATIC / "common/seeded_entry.py"
QUALITY = STATIC / "common/fastgs_quality.py"


def renderer():
    frozen = prepared() / "renderer"
    with build_once(frozen) as temp:
        if temp:
            shutil.copytree(STATIC / "fastgs-render", temp, dirs_exist_ok=True)
            shutil.copytree(
                TORCH / "extensions/fastgs-render", temp, dirs_exist_ok=True
            )
    return frozen


def names(raw):
    spec = importlib.util.spec_from_file_location(
        "colmap", STATIC / "fastgs-train/scene/colmap_loader.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [
        Path(c.name).name
        for c in module.read_extrinsics_binary(raw / "sparse/0/images.bin").values()
    ]


def safe_export(folder, path):
    if (
        not path.resolve().is_relative_to(folder.resolve())
        or not path.is_file()
        or path.is_symlink()
    ):
        raise ValueError(f"Invalid model artifact {path}")
    return path


def static_fit(task, tree, folder, index, uuid, seed, scenes):
    rows = []
    for scene in scenes:
        d = folder / scene
        d.mkdir()
        out = d / "model"
        cache = d / "cache"
        cache.mkdir()
        out.mkdir()
        raw = DATA / scene
        view_names = names(raw)
        train = static_input(raw, view_names)
        train_ids, judge_ids = static_views(view_names)
        env = environment(uuid, seed)
        render = renderer()
        shared = TORCH / "native"
        env["PYTHONPATH"] = os.pathsep.join(map(str, [tree / EXT, tree, shared]))
        ro = direct([TORCH, tree, SEEDS, shared, H / "refinement.py"])
        ro += [(train, "/scene")]
        rw = [(out, "/output"), (cache, "/cache")]
        base = [TORCH / "bin/python", SEEDS, seed]
        cmd = read(STATIC / "fastgs-train/commands.json")[
            scene
            if scene in ("room", "garden", "truck")
            else ("truck" if scene == "train" else "room")
        ]
        cmd.remove("--eval")  # The mount is already train-only.
        cmd[cmd.index("-s") + 1] = "/scene"
        cmd[cmd.index("-m") + 1] = "/output"
        seconds = execute(
            sandbox(index, ro, rw, env, tree) + base + cmd, d / "train.log"
        )
        exports = sorted(
            out.glob("point_cloud/iteration_*/point_cloud.ply"),
            key=lambda p: int(p.parent.name.split("_")[-1]),
        )
        ply = safe_export(out, exports[-1])
        env.update(PYTHONPATH=f"{render / EXT}:{render}:{shared}")
        env["TORCH_HOME"] = str(WEIGHTS)
        execute(
            [
                TORCH / "bin/python",
                QUALITY,
                raw,
                ply,
                d / "quality.json",
                "--mult",
                ".7" if scene in ("truck", "train") else ".5",
            ],
            d / "judge.log",
            dict(os.environ, **env),
            render,
        )
        q = read(d / "quality.json")
        if set(q["per_view"]) != {Path(n).stem for n in judge_ids}:
            raise ValueError("Judge did not evaluate the registered held-out views")
        rows.append(
            dict(
                scene=scene,
                seconds=seconds,
                gaussians=q["gaussians"],
                views=len(q["per_view"]),
                train_views=len(train_ids),
                sha256=digest(ply),
                **{k.lower(): v for k, v in q["mean"].items()},
            )
        )
        save(folder / "progress.json", rows)
    return rows


def dynamic_paths():
    return [
        DYNAMIC / "freetimegs/source",
        RUNTIME / "native/fixed",
        RUNTIME / "native/ssim-a800",
        RUNTIME / "native",
        *[
            RUNTIME / "deps" / name
            for name in ("local-corr-rebuild", "memfof", "UFM", "UFM/UniCeption")
        ],
    ]


def dynamic(task, tree, folder, index, uuid, seed, scenes):
    rows = []
    is_train = task == "freetimegs-training"
    method = "freetimegs" if is_train else "omg4"
    for scene in scenes:
        d = folder / scene
        d.mkdir()
        out = d / "export"
        out.mkdir()
        cache = d / "cache"
        cache.mkdir()
        color = "mean_training" if is_train or scene == "beef" else "raw"
        source = dataset() / scene
        raw = source / "memmap"
        safe = dynamic_input(raw)
        py = RUNTIME / "bin/python"
        official = direct([RUNTIME, WEIGHTS, DYNAMIC / "freetimegs/source"])
        ro = official + [
            (safe, "/inputs/memmap"),
            (source / "config.toml", "/config.toml"),
        ]
        env = environment(uuid, seed)
        paths = dynamic_paths()
        env.update(
            PYTHONPATH=":".join(map(str, paths)),
            FTGS_BALANCED_SAMPLER="1",
            FTGS_TAIL_AVERAGE="1",
            FTGSPP_SEED=str(seed),
            FTGS_PRUNING_SEED=str(seed),
            FTGS_RECOVERY_STEPS="10000",
            FTGSPP_VARIANT="fastgs",
            TORCH_HOME=str(WEIGHTS),
            FTGS_RUN_DIR="/results",
        )
        export = Path("/results") / scene
        stage = DYNAMIC / method / "source"
        if is_train:
            ro.append((tree, stage / "ftgspp/train"))
            ro += direct([DYNAMIC / method / "run_seeded.py"])
            commands = [
                [
                    py,
                    DYNAMIC / method / "run_seeded.py",
                    "ftgspp.train",
                    "/config.toml",
                    export,
                ]
            ]
        else:
            ro += [(tree, stage)]
            for f in ["config.toml", "gaussians.pt", "color_correctors.pt"]:
                ro.append((source / f, DYNAMIC / "omg4/weights" / scene / f))
            ro += direct([H / "refinement.py"])
            env.update(RSI_STEP_RECORD=str(export / "updates.json"))
            commands = [
                [py, stage / "gradients.py", scene],
                [py, H / "refinement.py", stage / "native_recovery.py", scene],
            ]
        ro += direct([H / "dynamic_start.py"])
        commands = [[py, H / "dynamic_start.py", *cmd[1:]] for cmd in commands]
        # Bind the immutable initialization after the writable export directory.
        box = sandbox(index, ro, [(out, export), (cache, "/cache")], env, "/tmp")
        if is_train:
            box[-3:-3] = ["--ro-bind", str(source / "init.pt"), str(export / "init.pt")]
        elapsed = sum(
            execute(box + cmd, d / f"fit-{i}.log") for i, cmd in enumerate(commands)
        )
        if is_train:
            # Build a separate scoring directory. Its config is always the frozen scene configuration.
            judge = d / "judge"
            judge.mkdir()
            shutil.copyfile(source / "config.toml", judge / "config.toml")
            for name in ["gaussians.pt", "color_correctors.pt"]:
                shutil.copyfile(safe_export(out, out / name), judge / name)
            script = DYNAMIC / "freetimegs/evaluate_rgb.py"
            cmd = [py, script, judge, "--fast"] + (
                ["--mean-training-color"] if color == "mean_training" else []
            )
            metric = judge / (
                "metrics_mean_training_color.json"
                if color == "mean_training"
                else "metrics.json"
            )
            artifact = judge / "gaussians.pt"
        else:
            judge = d / "judge"
            judge.mkdir()
            for name in ("native_recovered.pt", "scores.pt"):
                shutil.copyfile(safe_export(out, out / name), judge / name)
            artifact = judge / "native_recovered.pt"
            cmd = [py, H / "omg_judge.py", scene, "--recover"]
            metric = judge / "native_recovered_metrics.json"
        # The judge never imports from a cache written by a candidate.
        judge_cache = folder / "judge-cache"
        judge_cache.mkdir(exist_ok=True)
        jenv = dict(env, FTGS_RUN_DIR="/results", PYTHONPATH=env["PYTHONPATH"])
        cmd = [py, H / "dynamic_judge.py", *cmd[1:]]
        jro = official + direct([H / "dynamic_judge.py"]) + [(raw, "/inputs/memmap")]
        if is_train:
            jro += direct([script])
            writable = [(judge, judge)]
        else:
            jenv["RSI_DYNAMIC"] = str(DYNAMIC)
            jenv["RSI_COLOR"] = color
            jro += direct([H / "omg_judge.py", stage]) + [
                (source, DYNAMIC / "omg4/weights" / scene)
            ]
            writable = [(judge, export)]
        execute(
            sandbox(index, jro, writable + [(judge_cache, "/cache")], jenv, "/tmp")
            + cmd,
            d / "judge.log",
        )
        q = read(metric)
        if not is_train:
            q = q["decoded"]
        rows.append(
            dict(
                scene=scene,
                seconds=elapsed,
                views=300,
                sha256=digest(artifact),
                **{key: q[key] for key in ("psnr", "ssim", "lpips")},
            )
        )
        if not is_train:
            rows[-1]["gaussians"] = q["points"]
            rows[-1]["updates"] = read(out / "updates.json")
        save(folder / "progress.json", rows)
    return rows
