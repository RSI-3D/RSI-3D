import contextlib
import os
from pathlib import Path

from runtime import (
    depth_checkpoint,
    ASSETS,
    FF,
    FFPY,
    HOME,
    WEIGHTS,
    H,
    deliver_file,
    digest,
    direct,
    environment,
    execute,
    measure_reconstruction,
    read,
    sandbox,
    save,
)


def inference(method, model, folder, index, uuid, seed, manifest, limit=None):
    paths = read(manifest)
    rows = []
    if method != "tttlrm":
        raise ValueError(method)
    src = FF / "tttlrm/upstream"
    weights = HOME / "shared/ttt-model/dl3dv_full.pt"
    support = HOME / "runtime/ff-support"
    paths_lib = [src, H, support]
    driver = H / "dl3dv.py"
    extra = []
    env = environment(uuid, seed)
    env.update(
        RSI_HOST_TIMER="1",
        RSI_FF=str(FF),
        RSI_WEIGHTS=str(weights),
        PYTHONPATH=os.pathsep.join(map(str, paths_lib)),
        TORCH_HOME=str(WEIGHTS),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        NCCL_SOCKET_IFNAME="lo",
    )
    host_env = dict(os.environ, **env, HOME_HOST=str(Path.home()))
    cache = folder / "cache"
    cache.mkdir()
    judge_cache = folder / "judge-cache"
    judge_cache.mkdir()
    for k in (
        "XDG_CACHE_HOME",
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        host_env[k] = env[k].replace("/cache", str(judge_cache))
    for i, p in enumerate(paths[:limit]):
        d = folder / Path(p).parent.name
        d.mkdir()
        work = d / "export"
        work.mkdir()
        cmd = [FFPY, driver]
        execute(
            cmd
            + [
                "prepare",
                method,
                d,
                "--manifest",
                manifest,
                "--index",
                i,
                "--seed",
                seed,
            ],
            d / "prepare.log",
            host_env,
        )
        mounts = direct(
            [ASSETS, WEIGHTS, support, src, weights, driver, H / "gpu_meter.py", *extra]
        )
        mounts.append(
            (
                depth_checkpoint(),
                src / "depth_anything_v2/depth_anything_vits.pth",
            )
        )
        mounts += direct([H / "gaussian_wire.py"])
        delivery = d / "delivery"
        delivery.mkdir()
        scene_cache = d / "candidate-cache"
        scene_cache.mkdir()
        mounts += [(model, "/candidate/" + "model.py"), (delivery, "/delivery")]
        box = sandbox(
            index, mounts, [(work, "/output"), (scene_cache, "/cache")], env, src
        )
        meter = measure_reconstruction
        scratch = contextlib.nullcontext(d)
        with scratch as snapshot:
            observed = meter(
                box + cmd + ["infer", method, "/output", "--seed", seed],
                d / "infer.log",
                uuid,
                delivery,
                lambda: deliver_file(d / "input.pt", delivery, "input.pt"),
                method=method,
            )
            artifact = "gaussians.bin"
            for name in ("timing.json",):
                file = work / name
                if file.is_symlink() or not file.is_file():
                    raise ValueError(f"Invalid export {name}")
                file.rename(d / name)
            judge_env = host_env
            execute(
                cmd + ["judge", method, d, "--seed", seed], d / "judge.log", judge_env
            )
            views = read(d / "views.json")
            timing = read(d / "timing.json")
            timing = {
                k: timing[k]
                for k in ("seconds", "peak_GiB", "input_load_seconds")
                if k in timing
            }
            timing["inner_seconds"] = timing["seconds"]
            timing.update(observed)
            if "peak_GiB" in timing:
                timing["peak_GiB"] = max(timing["peak_GiB"], observed["nvml_GiB"])
            save(d / "host-timing.json", timing)
            rows.append(
                dict(
                    scene=views["scene"],
                    views=len(views["targets"]),
                    **read(d / "quality.json"),
                    **timing,
                    sha256=digest(Path(snapshot) / artifact),
                )
            )
            save(folder / "progress.json", rows)
            (delivery / "input.pt").unlink()
            (Path(snapshot) / artifact).unlink()
            for name in ("input.pt", "target.pt"):
                (d / name).unlink()
    return rows
