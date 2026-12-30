"""Pinned timing boundary for an upstream or candidate PERF-GS checkout."""

import enum
import gc
import json
import os
import pickle
import runpy
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import slangpy as spy

if not hasattr(enum, "StrEnum"):

    class StrEnum(str, enum.Enum):
        __str__ = str.__str__

    enum.StrEnum = StrEnum

# This worker can be mounted alone, without the host-side harness.
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "baselines" / HERE.name / "perf-balanced"
SIZES = {"room": (1600, 1066), "garden": (1600, 1036), "truck": (979, 546)}


def data_path(scene):
    return Path(os.environ.get("RSI_RAW", "/training"))


def make_device(shaders):
    luid = list(
        uuid.UUID(os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")).bytes
    )
    assert any(
        list(a.luid) == luid
        for a in spy.Device.enumerate_adapters(spy.DeviceType.vulkan)
    )
    device = spy.create_device(
        type=spy.DeviceType.vulkan,
        adapter_luid=luid,
        enable_debug_layers=False,
        include_paths=[shaders],
    )
    assert "4090" in device.info.adapter_name
    return device


def native_render(folder, scene):
    """Only run with the canonical reference package and its original shader sources."""
    from PIL import Image
    from trainer.backend.compute.device import SHADERS_DIR
    from trainer.backend.render.pipeline import TrainingPipeline
    from trainer.common.sh import sh_degree_from_rest_floats
    from trainer.config.config import AppearanceConfig
    from trainer.config.resolve import shader_specialization
    from trainer.data.ply import load_ply
    from trainer.frontend.cli import parse_args
    from trainer.frontend.factory import SlangSessions

    data = load_ply(folder / "output.ply")
    cloud = pickle.loads(
        (Path(os.environ["RSI_PERF_INPUT"]) / scene / "scene.pkl").read_bytes()
    )
    device = make_device(SHADERS_DIR)
    n = len(data["means"])
    degree = (
        sh_degree_from_rest_floats(data["features_rest"].shape[1])
        if data.get("features_rest") is not None
        else 0
    )
    defaults = parse_args(
        ["--preset", "balanced", "--scene", str(data_path(scene)), "--no-viewer"]
    )
    session = SlangSessions(device).session_for(shader_specialization(defaults))
    pipeline = TrainingPipeline(
        device=device,
        width=cloud.images[0].camera.image_size[0],
        height=cloud.images[0].camera.image_size[1],
        max_splats=n,
        appearance_config=AppearanceConfig(sh_degree=degree),
        max_sort_pairs=24000000,
        slang_session=session,
        initial_state=data,
        viewer_only=True,
    )
    pipeline.set_active_sh_degree(data.get("active_sh_degree", degree))
    rows = []
    out = folder / "native_views"
    out.mkdir(exist_ok=True)
    for i, entry in enumerate(cloud.images):
        if i % 8:
            continue
        pipeline.render(entry.camera)
        rgb = pipeline.read_output_image()[..., :3]
        assert np.isfinite(rgb).all()
        name = f"cam_{i:04d}.png"
        Image.fromarray((rgb.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(
            out / name, compress_level=1
        )
        rows.append({"image_name": entry.image_name, "render_png": name})
    assert len(rows) == len(cloud.images[::8])
    (folder / "native_views.json").write_text(json.dumps(rows))
    if int(pipeline.buffers.sort.stats.to_numpy().view(np.uint32)[1]) != 0:
        raise RuntimeError("Frozen renderer exceeded its tile-pair buffer")


def train_group(tree, dest, scenes):
    # Language bindings and the plain Vulkan device are a shared environment resource.
    # Importing the candidate and loading its shader programs happens inside the benchmark.
    mask_assets = BASE / "native/.stbn/assets"
    mask_dir = dest / "cache/stbn"
    mask_dir.mkdir(parents=True, exist_ok=True)
    (mask_dir / "assets").symlink_to(mask_assets, target_is_directory=True)
    device = make_device(tree / "shaders")
    shared_start = time.perf_counter()
    import subprocess

    from trainer.backend.memory import budget
    from trainer.frontend import app as mod

    def audit_device_memory(_name):
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        return tuple(int(v.strip()) * 1024**2 for v in line.split(","))

    budget.query_video_memory = audit_device_memory

    from trainer.backend.compute.kernels import KernelLibrary
    from trainer.backend.render import stbn_table
    from trainer.data.targets import TargetDataset
    from trainer.frontend import scene as scene_mod
    from trainer.frontend.cli import parse_args
    from trainer.frontend.factory import SlangSessions

    stbn_table.default_cache_dir = lambda: mask_dir
    dataset_loader = scene_mod.load_scene_context
    kernel_function = KernelLibrary.kernel
    sessions = SlangSessions(device)
    registry = {}
    compile_cost = {}
    uses = {}
    active = None

    def shared_kernel(self, path, entry):
        key = (self.session, path, entry)
        if key not in registry:
            start = time.perf_counter()
            registry[key] = kernel_function(self, path, entry)
            compile_cost[key] = (active, time.perf_counter() - start)
        uses.setdefault(key, set()).add(active)
        return registry[key]

    KernelLibrary.kernel = shared_kernel

    def prepare_device(self):
        self.device = device
        self.slang_sessions = sessions
        self.gpu_lock = None

    mod.TrainingApplication._create_device = prepare_device
    startup = time.perf_counter() - shared_start
    raw = {}
    common = {}
    for scene in scenes:
        active = scene
        folder = dest / scene
        folder.mkdir(parents=True, exist_ok=True)
        w, h = tuple(
            json.loads(os.environ.get("RSI_SIZES", "{}")).get(
                scene, SIZES.get(scene, ())
            )
        )
        # Baseline-loaded COLMAP and decoded training images have no candidate-side transforms.
        if not (Path(os.environ["RSI_PERF_INPUT"]) / scene / "ready").exists():
            raise RuntimeError(f"Standard input preparation incomplete: {scene}")
        cloud = pickle.loads(
            (Path(os.environ["RSI_PERF_INPUT"]) / scene / "scene.pkl").read_bytes()
        )
        source = Path(os.environ["RSI_PERF_INPUT"]) / scene
        image_data = np.load(source / "train.npy", mmap_mode="r")
        rgba_data = np.asarray(np.load(source / "rgba.npy", mmap_mode="c"))
        ids = list(range(len(cloud.images)))
        if len(ids) != len(image_data) or len(ids) != len(rgba_data):
            raise ValueError("Training images and cameras differ")
        target = TargetDataset.__new__(TargetDataset)
        target._scene = cloud
        target._width = w
        target._height = h
        target._srgb = list(image_data)
        target._linear_cache = {}
        target._use_alpha = False
        packed = {}
        gpu_targets = {}
        # Every candidate-specific transfer takes place inside the host wall clock.
        # Upload only for an explicitly resident recipe; stream is the upstream Balanced default.
        t0 = time.perf_counter()
        custom = []
        fixed = [
            "--scene",
            "/training",
            "--preset",
            "balanced",
            "--eval",
            "0",
            "--eval-holdout-stride",
            "8",
            "--no-viewer",
            "--no-evaluation",
            "--eval-every",
            "0",
            "--save-ply",
            "--run-name",
            str(folder),
            "--width",
            str(w),
            "--height",
            str(h),
            "--downsample",
            "1",
            "--seed",
            os.environ["AUDIT_SEED"],
            "--backend",
            "vulkan",
        ]
        args = parse_args(custom + fixed)
        configure_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        for i in ids:
            rgba = rgba_data[i]
            packed[i] = rgba
            if args.image_residency != "stream":
                tex = device.create_texture(
                    type=spy.TextureType.texture_2d,
                    format=spy.Format.rgba8_unorm,
                    width=w,
                    height=h,
                    usage=spy.TextureUsage.shader_resource
                    | spy.TextureUsage.unordered_access,
                    label="target_image_cached",
                )
                tex.copy_from_numpy(rgba)
                gpu_targets[i] = tex
        device.wait_for_idle()
        common[scene] = time.perf_counter() - t0

        def prepare_targets(self, target=target):
            self.targets = target

        def prepare_textures(self, packed=packed, gpu_targets=gpu_targets):
            self.target_textures = packed if self._stream_targets else gpu_targets
            self.structure_textures = self._structure_fields()

        mod.TrainingApplication._prepare_target_dataset = prepare_targets
        mod.TrainingApplication._prepare_textures = prepare_textures
        mod.load_scene_context = (
            lambda args, prepared=None, cloud=cloud: dataset_loader(args, cloud)
        )
        t0 = time.perf_counter()
        application = mod.TrainingApplication(args)
        application.prepare_training_context()
        result = application.build_training_loop().launch_training_loop()
        device.wait_for_idle()
        raw[scene] = time.perf_counter() - t0 + configure_time
        # The timed export path is always the canonical serializer.
        serializer = BASE / "native/src/trainer"
        save_ply = runpy.run_path(str(serializer / "backend/export.py"))["save_ply"]
        save_ply.__globals__["write_gaussian_ply"] = runpy.run_path(
            str(serializer / "data/ply.py")
        )["write_gaussian_ply"]
        save_ply(application._pipeline, folder / "output.ply")
        application._training_runtime.artifacts.close_all()
        (folder / "compute.json").write_text(
            json.dumps(
                {
                    "raw": raw[scene],
                    "target_binding_s": common[scene],
                    "iters": result.iterations,
                    "base_cli": fixed,
                    "extra_cli": custom,
                    "kernel_count": len(registry),
                }
            )
        )
        print("FINISHED", scene, result.iterations, raw[scene], flush=True)
        del mod.TrainingApplication._prepare_target_dataset
        del mod.TrainingApplication._prepare_textures
        mod.load_scene_context = dataset_loader
        del prepare_targets, prepare_textures
        del (
            application,
            result,
            cloud,
            target,
            packed,
            gpu_targets,
            rgba_data,
            image_data,
            rgba,
        )
        gc.collect()
        device.wait_for_idle()
    scored = {s: raw[s] + startup / len(scenes) for s in scenes}
    for key, (owner, seconds) in compile_cost.items():
        scored[owner] -= seconds
        for s in uses[key]:
            scored[s] += seconds / len(uses[key])
    result = {
        "raw_s": raw,
        "diagnostic_s": scored,
        "target_binding_s": common,
        "shared_import_s": startup,
        "kernel_compile_s": sum(v[1] for v in compile_cost.values()),
        "seed": int(os.environ["AUDIT_SEED"]),
        "scenes": scenes,
    }
    (dest / "timing.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode == "render":
        native_render(Path(folder), args[0])
    elif mode == "train":
        tree = Path(args.pop(0))
        train_group(tree, Path(folder), args)
    else:
        raise ValueError(mode)
