import json
import os
import shutil
from pathlib import Path

from runtime import (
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
from scene_inputs import build_once, static_views
from training import DATA, EXT, names, renderer, safe_export, static_input

RENDER_INPUT = prepared() / "render"
PINPUT = prepared() / "perf-full"
PERF = TORCH
EXTRA = TORCH / "extra"


def perf_paths(path):
    return f"{path}:{TORCH / 'perf'}:{EXTRA / 'venv_packages'}"


def anchor_paths():
    return f"{H}:{EXTRA / 'env_deps'}:{EXTRA / 'env_hac'}:{EXTRA / 'venv_packages'}"


def prepare_data(scene, uuid, perf=False):
    raw = DATA / scene
    dest = (PINPUT if perf else RENDER_INPUT) / scene
    with build_once(dest) as temp:
        if temp:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
            if perf:
                env["PYTHONPATH"] = perf_paths(STATIC / "perf-balanced/train/src")
                sizes = {
                    "room": [1600, 1066],
                    "garden": [1600, 1036],
                    "truck": [979, 546],
                }
                if scene not in sizes:
                    sizes = read(dataset() / "split.json")["sizes"]
                execute(
                    [
                        TORCH / "bin/python",
                        H / "perf_prepare.py",
                        temp,
                        raw,
                        *sizes[scene],
                    ],
                    temp / "prepare.log",
                    env,
                )
            else:
                frozen = renderer()
                env["PYTHONPATH"] = f"{frozen / EXT}:{frozen}:{TORCH / 'native'}"
                execute(
                    [TORCH / "bin/python", H / "render_prepare.py", raw, temp],
                    temp / "prepare.log",
                    env,
                    frozen,
                )
    return dest


def perf_training_input(raw, originals):
    from scene_inputs import build_once, static_views

    files = names(raw)
    filtered = static_input(raw, files)
    dst = prepared() / "perf" / raw.name
    with build_once(dst) as temp:
        if temp:
            env = dict(
                os.environ, PYTHONPATH=perf_paths(STATIC / "perf-balanced/train/src")
            )
            execute(
                [
                    PERF / "bin/python",
                    H / "perf_train_inputs.py",
                    filtered,
                    originals,
                    temp,
                ],
                temp / "prepare.log",
                env,
            )
    if read(dst / "ready")["names"] != static_views(files)[0]:
        raise ValueError("Mismatched training cameras")
    return filtered, dst


def perf(tree, folder, index, uuid, seed, scenes, reference=None, *, median=False, credit_dir=None):
    import time

    from perf_clock import checked_fit, measure, resident_inputs

    base = STATIC / "perf-balanced"
    env = environment(uuid, seed)
    env.update(
        PYTHONPATH=perf_paths(tree / "src"),
        XDG_CACHE_HOME="/results/cache",
        VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json",
    )
    inputs = PINPUT
    env["RSI_PERF_INPUT"] = str(inputs)
    paths = [TORCH, H / "perf_worker.py", base / "native", WEIGHTS]
    rows = []
    for scene in scenes:
        src = prepare_data(scene, uuid, True)
        raw = DATA / scene
        training, prepared = perf_training_input(raw, src)
        location = Path("/targets") / scene
        start = time.monotonic()
        credit_file = (credit_dir or folder) / f"clock-credit-{scene}.json"
        save(credit_file, dict(earned=0, started=start))
        with resident_inputs(training, src, prepared) as (resident, tracks):
            stage_s = time.monotonic() - start
            save(credit_file, dict(earned=stage_s))

            def launch(dest, control):
                dest.mkdir()
                code = base / "train" if control else tree
                scoped = direct([*paths, code]) + [
                    (training, "/training"),
                    (tracks, "/training/sparse"),
                    (resident, location),
                ]
                fit_env = dict(
                    env,
                    PYTHONPATH=perf_paths(code / "src"),
                    XDG_CACHE_HOME="/results/cache",
                    RSI_PERF_INPUT="/targets",
                    RSI_SIZES=json.dumps({scene: read(prepared / "ready")["size"]}),
                )
                box = sandbox(index, scoped, [(dest, "/results")], fit_env, code)
                return measure(
                    box
                    + [
                        PERF / "bin/python",
                        H / "perf_worker.py",
                        "train",
                        "/results",
                        code,
                        scene,
                    ],
                    dest / "fit.log",
                    uuid,
                )

            paired = next(
                (
                    r["seconds"]
                    for r in (reference or {}).get("rows", [])
                    if r["scene"] == scene
                ),
                None,
            )
            if median:
                from perf_repeat import repeated_fit

                work, record = repeated_fit(folder, scene, launch, stage_s)
            else:
                work, record = checked_fit(folder, scene, launch, paired, stage_s, credit_file)
            selected = record["attempts"][record.get("selected_index", -1)]
            wall = record["seconds"]
        rd = work / scene
        ply = safe_export(work, rd / "output.ply")
        judge = folder / ("judge-" + scene)
        judge.mkdir()
        shutil.copyfile(ply, judge / "output.ply")
        rd = judge
        judge_env = dict(
            env,
            PYTHONPATH=perf_paths(base / "native/src"),
            RSI_RAW=str(raw),
            RSI_SIZES=json.dumps({scene: read(prepared / "ready")["size"]}),
            XDG_CACHE_HOME=str(folder / "judge-cache"),
            TORCH_HOME=str(WEIGHTS),
        )
        execute(
            [PERF / "bin/python", H / "perf_worker.py", "render", rd, scene],
            rd / "render.log",
            dict(os.environ, **judge_env),
            base / "native",
        )
        raw = DATA / scene
        judge_env["RSI_APPROVED_VIEWS"] = json.dumps(
            [Path(n).stem for n in static_views(names(raw))[1]]
        )
        execute(
            [TORCH / "bin/python", H / "perf_score.py", raw, rd],
            rd / "judge.log",
            dict(os.environ, **judge_env),
            base,
        )
        q = read(rd / "quality_native.json")
        rows.append(
            dict(
                scene=scene,
                seconds=wall,
                timing_protocol=record["policy"],
                **(
                    {
                        "fit_seconds": [a["seconds"] for a in record["attempts"]],
                        "fit_index": record["selected_index"],
                    }
                    if median
                    else {}
                ),
                stage_seconds=stage_s,
                host_major_faults=selected["major_faults"],
                cpu_seconds=selected["cpu_seconds"],
                train_views=len(read(prepared / "ready")["names"]),
                sha256=digest(ply),
                views=len(q["per_view"]),
                **{k.lower(): v for k, v in q["mean"].items()},
            )
        )
    return rows


def rendering(task, tree, folder, index, uuid, seed, scenes):
    from frame_judge import packets, run_sweeps

    rows = []
    for scene in scenes:
        d = folder / scene
        d.mkdir()
        work = d / "export"
        work.mkdir()
        cache = d / "cache"
        cache.mkdir()
        env = environment(uuid, seed)
        env["PYTHONUNBUFFERED"] = "1"
        if task == "fastgs-rendering":
            model = (
                dataset()
                / "fastgs"
                / scene
                / (
                    (f"seed-{seed}/model.ply")
                    if os.environ.get("RSI_SPLIT") == "test"
                    else "model.ply"
                )
            )
            input_sha256 = digest(model)
            inputs = prepare_data(scene, uuid)
            env.update(
                RSI_RENDER_INPUT=str(inputs),
                RSI_RENDER_MULT=".7" if scene in ("truck", "train") else ".5",
            )
            frozen = renderer()
            ro = direct(
                [
                    TORCH,
                    tree,
                    frozen,
                    H / "fast_render.py",
                    TORCH / "native",
                    model,
                ]
            )
            ro.extend(
                (Path(__file__).with_name(n), H / n)
                for n in ("frame_wire.py", "cuda_ipc.py")
            )
            env.update(
                PYTHONPATH=f"{tree / EXT}:{tree}:{TORCH / 'native'}",
                AUDIT_PLY=str(model),
            )
            cmd = [TORCH / "bin/python", H / "fast_render.py"]

            def command(channel, rd):
                return (
                    sandbox(
                        index,
                        ro + [(channel, "/channel")],
                        [(rd / "cache", "/cache")],
                        env,
                        tree,
                    )
                    + cmd
                    + ["draw", scene, tree, "/tmp"]
                )

            timing = run_sweeps(
                packets(inputs / "cameras.pt"), True, command, work, uuid, seed, index
            )
            env.update(
                PYTHONPATH=f"{frozen / EXT}:{frozen}:{TORCH / 'native'}",
                TORCH_HOME=str(WEIGHTS),
            )
            judge = d / "judge"
            judge.mkdir()
            shutil.copyfile(safe_export(work, work / "rgb.pt"), judge / "rgb.pt")
            execute(
                cmd + ["score", scene, frozen, judge],
                d / "judge.log",
                dict(os.environ, **env),
                frozen,
            )
            q = read(judge / "quality.json")
            row = dict(
                views=len(q["per_view"]),
                **timing,
                input_sha256=input_sha256,
                **{m.lower(): q[m] for m in ("PSNR", "SSIM", "LPIPS")},
            )
        else:
            frozen = STATIC / "Scaffold-GS"
            data = DATA / scene
            train, held = static_views(names(data))
            ck = dataset() / "scaffold" / scene
            assets = {
                str(f): digest(f)
                for f in (ck / "point_cloud/iteration_30000").iterdir()
                if f.is_file()
            }
            if len(assets) < 4:
                raise ValueError("Incomplete Scaffold checkpoint")
            cmd = [TORCH / "bin/python", H / "scaffold_eval.py", seed, scene]
            env.update(
                RSI_CK=str(ck),
                RSI_TRAIN_VIEWS=str(len(train)),
                RSI_VIEWS=str(len(held)),
                RSI_ASSET_HASHES=json.dumps(assets),
                PYTHONPATH=anchor_paths(),
                RSI_TREE=str(tree),
                RSI_DATA="/scene",
            )
            ro = direct(
                [
                    TORCH,
                    tree,
                    ck,
                    H / "scaffold_eval.py",
                    H / "benchmark_anchor_cache.py",
                ]
            )
            host_env = dict(os.environ, **env)
            host_env.update(RSI_TREE=str(frozen), RSI_DATA=str(data))
            camera_file = d / "cameras.pt"
            execute(cmd + [camera_file, "cameras"], d / "cameras.log", host_env, frozen)
            ro.extend(
                (Path(__file__).with_name(n), H / n)
                for n in ("frame_wire.py", "cuda_ipc.py")
            )

            def command(channel, rd):
                return (
                    sandbox(
                        index,
                        ro + [(channel, "/channel")],
                        [(rd / "cache", "/cache")],
                        env,
                        tree,
                    )
                    + cmd
                    + ["/tmp", "draw"]
                )

            timing = run_sweeps(
                packets(camera_file), False, command, work, uuid, seed, index
            )
            judge = d / "judge"
            judge.mkdir()
            shutil.copyfile(safe_export(work, work / "rgb.pt"), judge / "rgb.pt")
            env.update(
                RSI_TREE=str(frozen),
                RSI_DATA=str(data),
                TORCH_HOME=str(WEIGHTS),
            )
            execute(
                cmd + [judge, "judge"], d / "judge.log", dict(os.environ, **env), frozen
            )
            row = dict(
                **read(judge / "quality.json"),
                **timing,
                views=len(names(data)[::8]),
            )
        rows.append(dict(scene=scene, sha256=digest(work / "rgb.pt"), **row))
        (work / "rgb.pt").unlink()
        (judge / "rgb.pt").unlink()
        save(folder / "progress.json", rows)
    return rows
