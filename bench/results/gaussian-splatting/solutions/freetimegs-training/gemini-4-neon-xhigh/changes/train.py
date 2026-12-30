# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import hashlib
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Mapping, Sequence

import torch
from fused_ssim import fused_ssim
from torch import Tensor, nn
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

from ftgspp.data.utils import MultiViewData
from ftgspp.models import ColorCorrectors, Gaussians, VelocityField
from ftgspp.train.fast_kernels import (
    AsyncMemmapPrefetcher,
    FastAlexLPIPS,
    FastColorCorrectors,
    FastGaussianRasterizer,
    FusedAdamOptimizer,
    FusedLazyGaussianAdam,
    clamp_cc_chw,
    fused_gaussian_prep,
    fused_l1_loss_chw,
    get_lib,
    get_raster_lib,
    inc_visible_steps_fast,
    u8_hwc_crop_to_f32_chw,
    u8_hwc_to_f32_chw,
    u8_hwc_to_f32_chw_down2,
)
from ftgspp.train.optim import (
    FastExponentialLR,
    LRSchedulerCollection,
    OptimizerCollection,
)
from ftgspp.train.phases import PhaseSamples
from ftgspp.train.relocation import grow_gaussians, prune_gaussians, relocate, relocation_binoms
from ftgspp.train.schedule import AccumulatedAdam
from ftgspp.train.state import TrainState
from ftgspp.utils.math import chw, scene_extent

SPARSE_PARAM_NAMES = frozenset(
    {"means", "velocity_model", "quats", "times", "durations", "sh_0", "sh_n"}
)


def _resolve_slices(
    dataset: MultiViewData,
    frames: slice,
    train_cameras: slice | Sequence[int],
):
    zero_frame = int(dataset[0, 0].frame)
    f_start = (frames.start - zero_frame) if (frames is not None and frames.start is not None) else 0
    f_stop = (frames.stop - zero_frame) if (frames is not None and frames.stop is not None) else dataset.num_frames
    f_step = frames.step if (frames is not None and frames.step is not None) else 1
    frame_positions = list(range(f_start, f_stop, f_step))

    zero_camera = int(dataset[0, 0].camera)
    if isinstance(train_cameras, slice):
        c_start = (train_cameras.start - zero_camera) if train_cameras.start is not None else 0
        c_stop = (train_cameras.stop - zero_camera) if train_cameras.stop is not None else dataset.num_cameras
        c_step = train_cameras.step if train_cameras.step is not None else 1
        cam_positions = list(range(c_start, c_stop, c_step))
    else:
        cam_positions = [c - zero_camera for c in train_cameras]

    return frame_positions, cam_positions


def _scale_intrinsic_half(intr: Tensor) -> Tensor:
    k = intr.clone()
    k[0, :] *= 0.5
    k[1, :] *= 0.5
    return k


def train(
    gs: Gaussians,
    color_correctors: ColorCorrectors | None,
    dataset: MultiViewData,
    batch_size: int,
    iterations: int,
    frames: slice,
    train_cameras: slice | Sequence[int],
    eval_cameras: slice | Sequence[int],
    relocation: bool,
    relocation_start: int,
    relocation_every: int,
    relocation_stop: int,
    relocation_opacity_threshold: float,
    relocation_mode: str,
    relocation_score_mode: str,
    relocation_score_mode_start: int,
    color_correction_start: int,
    run_path: Path,
    loss_weights: Mapping[str, float],
    sh_degree_schedule: bool,
    lrs: Mapping[str, float],
    lr_schedules: Mapping[str, float],
    checkpoint_iterations: list[int],
    logger: logging.Logger,
    start_iteration: int = 0,
    velocity_distill: tuple[Tensor, Tensor, Tensor] | None = None,
    velocity_distill_warmup_steps: int = 0,
    velocity_distill_weight: float = 0.0,
    velocity_distill_batch_size: int = 32768,
    frame_model=None,
    deadline=None,
    publication=None,
    fast_updates=False,
    schedule_iterations=None,
):
    print(f"Using {len(gs)} Gaussians")

    frame_positions, cam_positions = _resolve_slices(dataset, frames, train_cameras)
    num_frames = len(frame_positions)
    num_cameras = len(cam_positions)
    image_shape = (dataset.height, dataset.width)

    f_idx_t = torch.tensor(frame_positions, dtype=torch.long)
    c_idx_t = torch.tensor(cam_positions, dtype=torch.long)
    frame_view_cpu = dataset.w2c.index_select(0, f_idx_t).index_select(1, c_idx_t)
    frame_k_cpu = dataset.intrinsic.index_select(0, f_idx_t).index_select(1, c_idx_t)
    frame_time_cpu = dataset.time.index_select(0, f_idx_t).index_select(1, c_idx_t)
    frame_view = frame_view_cpu.cuda().contiguous()
    frame_k = frame_k_cpu.cuda().contiguous()
    frame_time = frame_time_cpu.cuda().contiguous()
    frame_campos = -torch.einsum(
        "...ji,...j->...i", frame_view[..., :3, :3], frame_view[..., :3, 3]
    ).contiguous()
    camera_ids = []
    for fp in frame_positions:
        row_cams = dataset[fp].camera
        camera_ids.append([int(row_cams[cp]) for cp in cam_positions])

    variant = os.environ.get("FTGSPP_VARIANT", "baseline")
    if frame_model is not None and variant not in {"fast_sh16", "fast_schedule"}:
        raise ValueError("Per-frame Gaussian handoff requires the FastGS RGB renderer")

    use_bootstrap = os.environ.get("FTGSPP_BOOTSTRAP") == "1"
    use_fast_path = (
        variant in {"fast_sh16", "fast_schedule", "fastgs"}
        and frame_model is None
        and batch_size == 1
        and isinstance(gs.velocity_model, nn.Parameter)
        and not hasattr(gs, "acceleration")
        and not hasattr(gs, "dc_for_view")
        and not hasattr(gs, "appearance")
        and gs.means.is_cuda
        and not use_bootstrap
    )

    # Experimentation knobs (for local ablations; winning defaults baked in before submission)
    exp_steps = int(os.environ.get("FTGS_EXP_STEPS", "0"))
    if exp_steps > 0 and start_iteration == 0 and iterations >= 10000:
        step_ratio = exp_steps / float(iterations)
        eff_iterations = exp_steps
    else:
        step_ratio = 1.0
        eff_iterations = iterations

    sparse_mode = os.environ.get("FTGS_EXP_SPARSE_MODE", "dense")
    lpips_mode = os.environ.get("FTGS_EXP_LPIPS_MODE", "full")
    lpips_scale_mult = float(os.environ.get("FTGS_EXP_LPIPS_SCALE_MULT", "1.0"))
    lpips_start_frac = float(os.environ.get("FTGS_EXP_LPIPS_START_FRAC", "0.0"))
    lpips_stop_frac = float(os.environ.get("FTGS_EXP_LPIPS_STOP_FRAC", "1.0"))
    lpips_post_mult = float(os.environ.get("FTGS_EXP_LPIPS_POST_MULT", "0.0"))
    lr_anneal_end = float(os.environ.get("FTGS_EXP_LR_ANNEAL_END", "1.0"))
    lr_anneal_start_frac = float(os.environ.get("FTGS_EXP_LR_ANNEAL_START_FRAC", "0.83"))
    lr_mult_all = float(os.environ.get("FTGS_EXP_LR_MULT", "1.0"))
    coarse_frac = float(os.environ.get("FTGS_EXP_COARSE_FRAC", "0.0"))
    crop_frac = float(os.environ.get("FTGS_EXP_CROP_FRAC", "0.0"))
    crop_scale = float(os.environ.get("FTGS_EXP_CROP_SCALE", "0.5"))
    tail_frac = float(os.environ.get("FTGS_EXP_TAIL_FRAC", "0.0833"))
    tail_stride = int(os.environ.get("FTGS_EXP_TAIL_STRIDE", "25"))
    scale_reloc = os.environ.get("FTGS_EXP_SCALE_RELOC", "1") == "1"
    target_n = int(os.environ.get("FTGS_EXP_TARGET_N", "0"))
    grow_mult = float(os.environ.get("FTGS_EXP_GROW_MULT", "1.8"))
    max_n = int(os.environ.get("FTGS_EXP_MAX_N", str(int(round(len(gs) * grow_mult)) if grow_mult > 1.0 else 0)))
    grow_per_reloc = int(os.environ.get("FTGS_EXP_GROW_STEP", str(max(1, int(round(len(gs) * 0.005))))))
    prune_op_thresh = float(os.environ.get("FTGS_EXP_PRUNE_OP_THRESH", "0.0"))
    reg_scale_mult = float(os.environ.get("FTGS_EXP_REG_SCALE_MULT", "1.0"))
    reg_op_mult = float(os.environ.get("FTGS_EXP_REG_OP_MULT", "1.0"))
    sh_wd = float(os.environ.get("FTGS_EXP_SH_WD", "0.0"))
    charb_eps = float(os.environ.get("FTGS_EXP_CHARB_EPS", "0.0"))
    max_sh_deg_cap = int(os.environ.get("FTGS_EXP_MAX_SH_DEG", "3"))
    reloc_every_override = int(os.environ.get("FTGS_EXP_RELOC_EVERY", "0"))
    reloc_stop_override = int(os.environ.get("FTGS_EXP_RELOC_STOP", "0"))
    post_reg_mult = float(os.environ.get("FTGS_EXP_POST_REG_MULT", "1.0"))
    mse_polish = float(os.environ.get("FTGS_EXP_MSE_POLISH", "0.0"))
    use_abs_grad = os.environ.get("FTGS_EXP_ABS_GRAD", "0") == "1"
    train_mult = float(os.environ.get("FTGS_EXP_MULT", "1.0"))
    polish_start_frac = float(os.environ.get("FTGS_EXP_POLISH_START_FRAC", "0.833"))
    polish_start_step = start_iteration + int(round(eff_iterations * polish_start_frac))
    use_custom_raster = (
        use_fast_path
        and os.environ.get("FTGS_EXP_USE_CUSTOM_RASTER", "1") == "1"
        and gs.sh_n.ndim == 3
        and int(gs.sh_n.shape[1]) == 15
    )

    # Scale schedule milestones cleanly when eff_iterations != iterations
    eff_reloc_start = relocation_start
    eff_reloc_every = relocation_every
    eff_reloc_stop = relocation_stop
    eff_cc_start = color_correction_start
    sh_step_interval = 1000
    if step_ratio != 1.0:
        if scale_reloc:
            eff_reloc_start = max(100, int(round(relocation_start * step_ratio)))
            eff_reloc_every = max(25, int(round(relocation_every * step_ratio)))
            eff_reloc_stop = int(round(relocation_stop * step_ratio))
        else:
            eff_reloc_stop = min(relocation_stop, int(round(eff_iterations * 0.83)))
        if color_correction_start < iterations:
            eff_cc_start = int(round(color_correction_start * step_ratio))
        else:
            eff_cc_start = eff_iterations
        sh_step_interval = max(250, int(round(1000 * step_ratio)))
    if reloc_every_override > 0:
        eff_reloc_every = reloc_every_override
    if reloc_stop_override > 0:
        eff_reloc_stop = reloc_stop_override

    coarse_steps = int(round(eff_iterations * coarse_frac)) if (use_fast_path and coarse_frac > 0.0) else 0
    crop_steps = int(round(eff_iterations * crop_frac)) if (use_custom_raster and crop_frac > 0.0) else 0
    lpips_start_step = start_iteration + int(round(eff_iterations * lpips_start_frac))
    lpips_stop_step = start_iteration + int(round(eff_iterations * lpips_stop_frac))

    if use_fast_path:
        get_lib()
    custom_raster = FastGaussianRasterizer(len(gs), image_shape) if use_custom_raster else None

    fast_cc = FastColorCorrectors(color_correctors) if color_correctors is not None else None

    sh_interval = int(os.environ.get("FTGS_EXP_SH_INTERVAL", "1"))
    sh_lr_mult = float(os.environ.get("FTGS_EXP_SH_LR_MULT", "1.0"))
    grad_accum = int(os.environ.get("FTGS_EXP_GRAD_ACCUM", "1")) if use_fast_path else 1
    eff_lrs = {k: v * lr_mult_all for k, v in lrs.items()} if lr_mult_all != 1.0 else dict(lrs)
    if sh_lr_mult != 1.0 and "sh_n" in eff_lrs:
        eff_lrs["sh_n"] = eff_lrs["sh_n"] * sh_lr_mult
    eff_lr_schedules = dict(lr_schedules)

    optimizers, schedulers = make_optimizers(
        gs=gs,
        color_correctors=fast_cc if fast_cc is not None else color_correctors,
        lrs=eff_lrs,
        lr_schedules=eff_lr_schedules,
        batch_size=batch_size * grad_accum,
        iterations=schedule_iterations or eff_iterations,
        fused_adam=fast_updates,
        scene_extent=scene_extent(frame_view_cpu[0]),
        use_custom_adam=use_fast_path,
        sparse_mode=sparse_mode if use_fast_path else "dense",
        sh_wd=sh_wd if use_fast_path else 0.0,
    )

    # Save base LRs for optional late cosine annealing on non-scheduled parameter groups
    anneal_targets: list[tuple[FusedAdamOptimizer, float]] = []
    if use_fast_path and lr_anneal_end < 0.9999:
        for name, opt in optimizers.items():
            if name not in eff_lr_schedules and name != "color_correctors" and isinstance(opt, FusedAdamOptimizer):
                anneal_targets.append((opt, float(opt.param_groups[0]["lr"])))
    anneal_start_step = start_iteration + int(round(eff_iterations * lr_anneal_start_frac))
    anneal_span = max(1, start_iteration + eff_iterations - anneal_start_step)

    row_steps = (
        torch.zeros(len(gs), dtype=torch.int32, device="cuda")
        if (use_fast_path and sparse_mode == "sparse_per_row")
        else None
    )

    use_lazy_adam = (
        use_custom_raster
        and os.environ.get("FTGS_EXP_LAZY_ADAM", "1") == "1"
        and sh_interval == 1
        and grad_accum == 1
        and velocity_distill is None
        and lr_anneal_end >= 0.9999
        and sparse_mode == "dense"
        and sh_wd == 0.0
        and not use_bootstrap
        and all(
            k in optimizers
            for k in ("means", "velocity_model", "quats", "scales", "opacities", "sh_0", "sh_n", "times", "durations")
        )
    )
    lazy_adam = (
        FusedLazyGaussianAdam(
            gs=gs,
            optimizers=optimizers,
            max_steps=start_iteration + eff_iterations,
            lr_schedules=eff_lr_schedules,
            w_gate=float(loss_weights["gate"]),
            schedule_iterations=schedule_iterations or eff_iterations,
        )
        if use_lazy_adam
        else None
    )

    # Relocation
    state = None
    binoms = None
    if relocation:
        state = TrainState.new(len(gs))
        binoms = relocation_binoms().cuda()

    # LPIPS
    lpips_fn = None
    fast_lpips = None
    if loss_weights["lpips"] > 0 and lpips_mode != "off":
        lpips_metric = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).cuda()
        if use_fast_path:
            fast_lpips = FastAlexLPIPS(lpips_metric)
        else:
            lpips_fn = lpips_metric
            if os.environ.get("FTGSPP_FAST_LPIPS_BACKWARD") == "1":
                from ftgspp.train.lpips_backward import enable_fast_lpips_backward
                enable_fast_lpips_backward(lpips_fn)

    velocity_distill_xyz = None
    velocity_distill_t = None
    velocity_distill_target = None
    velocity_distill_scale = None
    if velocity_distill is not None:
        velocity_distill_xyz, velocity_distill_t, velocity_distill_target = velocity_distill
        velocity_distill_xyz = velocity_distill_xyz.to(gs.means.device)
        velocity_distill_t = velocity_distill_t.to(gs.means.device)
        velocity_distill_target = velocity_distill_target.to(gs.means.device)
        velocity_distill_scale = torch.linalg.norm(
            velocity_distill_target, dim=-1
        ).mean().clamp(min=1e-6)

    render = gs
    settings_cache = None
    settings_cache_mult = None
    settings_cache_half = None
    GaussianRasterizer = None
    camera_settings = None
    half_shape = (image_shape[0] // 2, image_shape[1] // 2)
    if variant in {"fast_sh16", "fast_schedule", "fastgs"} and not use_custom_raster:
        from diff_gaussian_rasterization_fastgs import GaussianRasterizer as _GR
        from ftgspp.models.fast_rgb import camera_settings as _cs, fast_rgb

        GaussianRasterizer = _GR
        camera_settings = _cs
        render = partial(fast_rgb, gs)
        if (
            torch.equal(frame_view_cpu, frame_view_cpu[:1].expand_as(frame_view_cpu))
            and torch.equal(frame_k_cpu, frame_k_cpu[:1].expand_as(frame_k_cpu))
        ):
            settings_cache = {}
            settings_cache_mult = {} if train_mult < 0.999 else None
            settings_cache_half = {} if coarse_steps > 0 else None
            for j, camera_id in enumerate(camera_ids[0]):
                view0 = frame_view[0, j]
                intr0 = frame_k[0, j]
                intr0_half = _scale_intrinsic_half(intr0) if coarse_steps > 0 else None
                for degree in (
                    (gs.sh_degree,)
                    if fast_updates and not sh_degree_schedule
                    else range(gs.sh_degree + 1)
                ):
                    st_full = camera_settings(view0, intr0, image_shape, degree)
                    settings_cache[int(camera_id), degree] = st_full
                    if settings_cache_mult is not None:
                        settings_cache_mult[int(camera_id), degree] = st_full._replace(mult=train_mult)
                    if settings_cache_half is not None:
                        settings_cache_half[int(camera_id), degree] = camera_settings(
                            view0, intr0_half, half_shape, degree
                        )

    if use_bootstrap:
        from ftgspp.models.bootstrap import static_candidates
        if gs.means.device.type != "cuda" or variant != "fast_sh16" or num_frames != 30:
            raise ValueError("Bootstrap needs a 30-frame FastGS training interval")
        mask = static_candidates(gs, dataset, cam_positions)
        gs.register_buffer("static_mask", mask)
        logger.info("Initial static candidates %d/%d", int(mask.sum()), len(gs))
        render = partial(fast_rgb, gs, static_dropout=0.1)

    updates = AccumulatedAdam(optimizers, variant, sh_interval=sh_interval, base_interval=grad_accum)
    view_rng = random.Random(int(os.environ.get("FTGSPP_SEED", "42")))
    sample_hash = hashlib.sha256()

    balanced_sampler = os.environ.get("FTGS_BALANCED_SAMPLER") == "1"
    if balanced_sampler:
        assert batch_size == 1
        stride = max(1, round(num_cameras * 0.61803398875))
        while math.gcd(stride, num_cameras) != 1:
            stride -= 1
        bins = min(20, num_frames)

    schedule_local: list[tuple[int, list[int]]] = []
    schedule_memmap: list[tuple[int, list[int]]] = []
    for it in range(start_iteration, start_iteration + eff_iterations):
        if balanced_sampler:
            sweep, slot = divmod(it, num_cameras)
            cam = (stride * slot + sweep) % num_cameras
            stratum = (sweep + cam * 7) % bins
            frame = view_rng.randrange(
                stratum * num_frames // bins,
                (stratum + 1) * num_frames // bins,
            )
            batch_idxs = [cam]
        else:
            frame = view_rng.randrange(num_frames)
            batch_idxs = view_rng.choices(range(num_cameras), k=batch_size)
        sample_hash.update(bytes([frame // 256, frame % 256, *batch_idxs]))
        schedule_local.append((frame, batch_idxs))
        schedule_memmap.append((frame_positions[frame], [cam_positions[j] for j in batch_idxs]))

    prefetcher = AsyncMemmapPrefetcher(
        dataset.rgb,
        schedule_memmap,
        image_shape,
        batch_size=batch_size,
        num_workers=12,
        queue_size=32,
    )

    zero = torch.zeros((), device="cuda", dtype=torch.float32)
    w_l1 = float(loss_weights["l1"])
    w_ssim = float(loss_weights["ssim"])
    w_lpips_base = float(loss_weights["lpips"])
    w_lpips = w_lpips_base * lpips_scale_mult
    w_reg_op = float(loss_weights["reg_opacity"]) * reg_op_mult
    w_reg_scale = float(loss_weights["reg_scale"]) * reg_scale_mult
    w_gate = float(loss_weights["gate"])
    w_cc = float(loss_weights["color_correctors"])

    # Pre-allocated reusable CHW image & CC reduction buffers
    H, W = image_shape
    gt_chw_buf = torch.empty((1, 3, H, W), device="cuda", dtype=torch.float32) if use_fast_path else None
    pred_chw_buf = torch.empty((1, 3, H, W), device="cuda", dtype=torch.float32) if use_fast_path else None
    if fast_lpips is not None and pred_chw_buf is not None and gt_chw_buf is not None:
        fast_lpips.bind_buffers(pred_chw_buf, gt_chw_buf)
    gt_half_buf = (
        torch.empty((1, 3, half_shape[0], half_shape[1]), device="cuda", dtype=torch.float32)
        if (use_fast_path and coarse_steps > 0)
        else None
    )
    crop_h = max(64, (int(round(H * crop_scale)) // 16) * 16)
    crop_w = max(64, (int(round(W * crop_scale)) // 16) * 16)
    gt_crop_buf = (
        torch.empty((1, 3, crop_h, crop_w), device="cuda", dtype=torch.float32)
        if crop_steps > 0
        else None
    )
    crop_rng = random.Random(int(os.environ.get("FTGSPP_SEED", "42")) + 1337)
    cc_partial_buf = (
        torch.empty(((H * W + 255) // 256, 12), device="cuda", dtype=torch.float32)
        if use_fast_path
        else None
    )

    # Quadrant crop geometry (exact native pixel scale, 1/4 area)
    q_h = H // 2
    q_w = W // 2
    quad_coords = [(0, 0), (0, W - q_w), (H - q_h, 0), (H - q_h, W - q_w)]
    lpips_quad_idx = 0

    # Tail averaging (SWA) schedule
    tail_sum = None
    tail_count = 0
    tail_average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    tail_window = max(500, int(round(eff_iterations * tail_frac)))
    if tail_stride > 0:
        eff_tail_stride = tail_stride
    else:
        eff_tail_stride = max(10, tail_window // 40)
    tail_start_step = max(eff_reloc_stop + 1, start_iteration + eff_iterations - tail_window)

    sampled_losses = []
    phases = PhaseSamples()

    torch.cuda.synchronize()
    started = time.perf_counter()

    it = start_iteration - 1
    max_deg_seen = 0
    try:
        for step_idx, it in enumerate(range(start_iteration, start_iteration + eff_iterations)):
            phases.begin(it + 1)

            frame, batch_idxs = schedule_local[step_idx]
            index = slice(batch_idxs[0], batch_idxs[0] + 1) if batch_size == 1 else batch_idxs
            view = frame_view[frame, index]
            intr = frame_k[frame, index]
            t = frame_time[frame, batch_idxs[0]]
            cams = [camera_ids[frame][j] for j in batch_idxs]
            rgb = prefetcher.get(step_idx)

            phases.mark("sample_and_transfer")
            degree = min(it // sh_step_interval, gs.sh_degree, max_sh_deg_cap) if sh_degree_schedule else min(gs.sh_degree, max_sh_deg_cap)
            if degree > max_deg_seen:
                max_deg_seen = degree
            in_coarse = coarse_steps > 0 and (it - start_iteration) < coarse_steps
            in_crop = (not in_coarse) and crop_steps > 0 and (it - start_iteration) < crop_steps
            cur_reg_mult = post_reg_mult if it >= eff_reloc_stop else 1.0
            cur_w_reg_op = w_reg_op * cur_reg_mult
            cur_w_reg_scale = w_reg_scale * cur_reg_mult
            cur_w_mse = -charb_eps if charb_eps > 0.0 else (mse_polish if (mse_polish > 0.0 and it >= polish_start_step) else 0.0)

            if use_fast_path:
                if use_custom_raster:
                    view_mat = frame_view[frame, batch_idxs[0]]
                    intr_mat = frame_k[frame, batch_idxs[0]]
                    campos_vec = frame_campos[frame, batch_idxs[0]]
                    cur_mult = train_mult if it < polish_start_step else 1.0
                    if in_coarse:
                        cur_H, cur_W = half_shape
                        intr_use = _scale_intrinsic_half(intr_mat)
                    elif in_crop:
                        cur_H, cur_W = crop_h, crop_w
                        cy0 = crop_rng.randint(0, H - crop_h)
                        cx0 = crop_rng.randint(0, W - crop_w)
                        intr_use = intr_mat.clone()
                        intr_use[0, 2] -= float(cx0)
                        intr_use[1, 2] -= float(cy0)
                    else:
                        cur_H, cur_W = H, W
                        intr_use = intr_mat
                    image, radii = custom_raster(
                        gs,
                        t,
                        view_mat,
                        intr_use,
                        campos_vec,
                        cur_H,
                        cur_W,
                        degree,
                        cur_mult,
                        cur_w_reg_op,
                        cur_w_reg_scale,
                        w_gate,
                        use_abs_grad=use_abs_grad,
                        state_obj=state if relocation else None,
                        lazy_adam=lazy_adam,
                        step_t=it + 1,
                    )
                    aux = {"fast_radii": radii}
                else:
                    if in_coarse:
                        settings = (
                            settings_cache_half[int(cams[0]), degree]
                            if settings_cache_half is not None
                            else camera_settings(view[0], _scale_intrinsic_half(intr[0]), half_shape, degree)
                        )
                    elif it < polish_start_step and settings_cache_mult is not None:
                        settings = settings_cache_mult[int(cams[0]), degree]
                    else:
                        settings = (
                            settings_cache[int(cams[0]), degree]
                            if settings_cache is not None
                            else camera_settings(view[0], intr[0], image_shape, degree)
                        )
                        if it < polish_start_step and settings_cache is None and train_mult < 0.999:
                            settings = settings._replace(mult=train_mult)
                    radii_box: list[Tensor] = []
                    means_t, op_t, scales_exp, quats_norm = fused_gaussian_prep(
                        gs, t, radii_box, cur_w_reg_op, cur_w_reg_scale, w_gate
                    )
                    screen = view.new_zeros((len(gs), 4), requires_grad=True)
                    image, radii, _, _ = GaussianRasterizer(settings)(
                        means3D=means_t,
                        means2D=screen,
                        opacities=op_t,
                        dc=gs.sh_0,
                        shs=gs.sh_n,
                        scales=scales_exp,
                        rotations=quats_norm,
                    )
                    radii_box.append(radii)
                    aux = {"means2d": screen, "fast_radii": radii}

                phases.mark("gaussians_and_raster_forward")

                if in_coarse:
                    gt_chw = u8_hwc_to_f32_chw_down2(rgb, gt_half_buf)
                elif in_crop:
                    gt_chw = u8_hwc_crop_to_f32_chw(rgb, cy0, cx0, crop_h, crop_w, gt_crop_buf)
                else:
                    gt_chw = u8_hwc_to_f32_chw(rgb, gt_chw_buf)

                p_out_buf = pred_chw_buf if (not in_coarse and not in_crop) else None
                if fast_cc is not None and it > eff_cc_start:
                    mat_e, vec_e = fast_cc.get_effective_affine(cams[0])
                    pred_chw = clamp_cc_chw(image, mat_e, vec_e, cc_partial_buf, p_out_buf)
                else:
                    pred_chw = clamp_cc_chw(image, None, None, cc_partial_buf, p_out_buf)

                loss_l1 = fused_l1_loss_chw(pred_chw, gt_chw, w_l1, zero, weight_mse=cur_w_mse)
                loss_ssim = w_ssim * (1.0 - fused_ssim(pred_chw, gt_chw, padding="valid"))
                phases.mark("color_l1_ssim")

                loss_lpips = zero
                if fast_lpips is not None and it >= lpips_start_step:
                    cur_lpips_mult = 1.0 if it < lpips_stop_step else lpips_post_mult
                    if cur_lpips_mult <= 0.0:
                        pass
                    elif in_coarse or in_crop:
                        if (step_idx & 1) == 0:
                            loss_lpips = (2.0 * w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "full":
                        loss_lpips = (w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "every4_then_full":
                        if it >= polish_start_step:
                            loss_lpips = (w_lpips_base * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                        elif (step_idx & 3) == 0:
                            loss_lpips = (4.0 * w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "every2_full":
                        if (step_idx & 1) == 0:
                            loss_lpips = (2.0 * w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "every4_full":
                        if (step_idx & 3) == 0:
                            loss_lpips = (4.0 * w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "every6_full":
                        if (step_idx % 6) == 0:
                            loss_lpips = (6.0 * w_lpips * cur_lpips_mult) * fast_lpips(pred_chw, gt_chw)
                    elif lpips_mode == "quad":
                        y0, x0 = quad_coords[lpips_quad_idx & 3]
                        lpips_quad_idx += 1
                        p_crop = pred_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                        g_crop = gt_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                        loss_lpips = (w_lpips * cur_lpips_mult) * fast_lpips(p_crop, g_crop)
                    elif lpips_mode == "every2_quad":
                        if (step_idx & 1) == 0:
                            y0, x0 = quad_coords[lpips_quad_idx & 3]
                            lpips_quad_idx += 1
                            p_crop = pred_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            g_crop = gt_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            loss_lpips = (2.0 * w_lpips * cur_lpips_mult) * fast_lpips(p_crop, g_crop)
                    elif lpips_mode == "every3_quad":
                        if (step_idx % 3) == 0:
                            y0, x0 = quad_coords[lpips_quad_idx & 3]
                            lpips_quad_idx += 1
                            p_crop = pred_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            g_crop = gt_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            loss_lpips = (3.0 * w_lpips * cur_lpips_mult) * fast_lpips(p_crop, g_crop)
                    elif lpips_mode == "every4_quad":
                        if (step_idx & 3) == 0:
                            y0, x0 = quad_coords[lpips_quad_idx & 3]
                            lpips_quad_idx += 1
                            p_crop = pred_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            g_crop = gt_chw[:, :, y0 : y0 + q_h, x0 : x0 + q_w]
                            loss_lpips = (4.0 * w_lpips * cur_lpips_mult) * fast_lpips(p_crop, g_crop)
                phases.mark("lpips_forward")

                loss_reg = zero
                loss_gate = zero
                if fast_cc is not None and w_cc > 0.0 and it > eff_cc_start:
                    loss_color_correctors = w_cc * fast_cc.regularize()
                else:
                    loss_color_correctors = zero
                loss_velocity_distill = zero
            else:
                render_options = (
                    {}
                    if settings_cache is None
                    else {"settings": settings_cache[int(cams[0]), degree]}
                )
                renderer = (
                    render
                    if frame_model is None
                    else partial(fast_rgb, frame_model(gs, frame))
                )
                pred_, _, aux = renderer(
                    t=t,
                    w2c=view,
                    intrinsic=intr,
                    shape=image_shape,
                    sh_degree=degree,
                    **render_options,
                )
                if relocation or not fast_updates:
                    aux["means2d"].retain_grad()
                radii = aux.get("fast_radii")

                phases.mark("gaussians_and_raster_forward")
                if fast_cc is not None and it > eff_cc_start:
                    pred = fast_cc.forward_batch(cams, pred_)
                else:
                    pred = pred_

                gt = rgb.float().mul_(1.0 / 255.0)
                loss_l1 = w_l1 * nn.functional.l1_loss(pred, gt)
                loss_ssim = w_ssim * (1.0 - fused_ssim(chw(pred), chw(gt), padding="valid"))
                phases.mark("color_l1_ssim")

                if lpips_fn is not None:
                    pred_lpips = pred.clamp(0, 1)
                    gt_lpips = gt.clamp(0, 1)
                    loss_lpips = w_lpips * lpips_fn(chw(pred_lpips), chw(gt_lpips))
                    lpips_fn.reset()
                else:
                    loss_lpips = zero
                phases.mark("lpips_forward")

                loss_reg_opacity = w_reg_op * torch.mean(
                    gs.opacities.sigmoid() * gs.temporal_opacity(t).detach()
                )
                loss_reg_scale = w_reg_scale * gs.scales.exp().mean()
                loss_reg = loss_reg_opacity + loss_reg_scale
                loss_gate = w_gate * torch.mean(1.0 - gs.gate())
                if fast_cc is not None and w_cc > 0.0 and it > eff_cc_start:
                    loss_color_correctors = w_cc * fast_cc.regularize()
                else:
                    loss_color_correctors = zero

                loss_velocity_distill = zero
                if (
                    velocity_distill_xyz is not None
                    and velocity_distill_t is not None
                    and velocity_distill_target is not None
                    and velocity_distill_scale is not None
                    and velocity_distill_weight > 0
                    and velocity_distill_warmup_steps > 0
                    and (it - start_iteration) < velocity_distill_warmup_steps
                    and isinstance(gs.velocity_model, VelocityField)
                ):
                    n_total = len(velocity_distill_target)
                    n_sample = min(velocity_distill_batch_size, n_total)
                    sample_idxs = torch.randint(
                        0, n_total, (n_sample,), device=velocity_distill_target.device
                    )
                    pred_velocity = gs.velocity_model(
                        velocity_distill_xyz[sample_idxs],
                        velocity_distill_t[sample_idxs],
                    )
                    target_velocity = velocity_distill_target[sample_idxs]
                    warmup_ratio = 1 - (it - start_iteration) / velocity_distill_warmup_steps
                    loss_velocity_distill = (
                        velocity_distill_weight
                        * warmup_ratio
                        * nn.functional.smooth_l1_loss(
                            pred_velocity / velocity_distill_scale,
                            target_velocity / velocity_distill_scale,
                        )
                    )

            loss = (
                loss_l1
                + loss_ssim
                + loss_lpips
                + loss_reg
                + loss_gate
                + loss_color_correctors
                + loss_velocity_distill
            )

            phases.mark("regularization_and_loss")
            loss.backward()
            phases.mark("backward")

            if row_steps is not None and radii is not None:
                inc_visible_steps_fast(radii, row_steps)

            will_relocate = (
                relocation
                and it % eff_reloc_every == 0
                and eff_reloc_start < it < eff_reloc_stop
            )
            last_timed_step = False
            if deadline is not None:
                torch.cuda.synchronize()
                last_timed_step = time.perf_counter() >= deadline - 0.10
            if lazy_adam is not None:
                cc_opt = optimizers.get("color_correctors") if hasattr(optimizers, "get") else (
                    optimizers["color_correctors"] if "color_correctors" in optimizers else None
                )
                if cc_opt is not None:
                    cc_opt.step()
                    cc_opt.zero_grad(set_to_none=True)
            else:
                updates.step(
                    it + 1,
                    flush=will_relocate or last_timed_step or it + 1 == start_iteration + eff_iterations,
                    radii=radii,
                    row_steps=row_steps,
                )
            schedulers.step()
            if anneal_targets and it >= anneal_start_step:
                prog = (it - anneal_start_step + 1) / float(anneal_span)
                mult = lr_anneal_end + 0.5 * (1.0 - lr_anneal_end) * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for opt, base_lr in anneal_targets:
                    opt.param_groups[0]["lr"] = base_lr * mult
            phases.mark("adam_and_scheduler")

            if relocation:
                assert state is not None
                assert binoms is not None
                with torch.no_grad():
                    if not use_custom_raster:
                        state.update_(aux)

                    if will_relocate:
                        if lazy_adam is not None:
                            lazy_adam.flush(it + 1, max_deg_seen)
                        relocated, is_all_dead, row_steps = relocate_gaussians(
                            state=state,
                            gs=gs,
                            opacity_threshold=relocation_opacity_threshold,
                            mode=relocation_mode,
                            score_mode=relocation_score_mode,
                            score_mode_start=relocation_score_mode_start,
                            optimizers=optimizers,
                            binoms=binoms,
                            it=it,
                            logger=logger,
                            row_steps=row_steps,
                            target_n=target_n,
                            prune_op_thresh=prune_op_thresh,
                            max_n=max_n,
                            grow_per_reloc=grow_per_reloc,
                            lazy_adam=lazy_adam,
                        )
                        state.zero_()
                        if is_all_dead:
                            logger.warning(
                                "Stopping early at iteration %d: all Gaussians are dead "
                                "(threshold=%.6f).",
                                it,
                                relocation_opacity_threshold,
                            )
                            if fast_cc is not None:
                                fast_cc.sync_to_orig()
                            return gs

            if tail_average and it + 1 >= tail_start_step and ((it + 1 - tail_start_step) % eff_tail_stride == 0 or it + 1 == start_iteration + eff_iterations):
                if lazy_adam is not None:
                    lazy_adam.flush(it + 1, max_deg_seen)
                with torch.no_grad():
                    parameters = list(gs.parameters()) + (
                        list(fast_cc.parameters()) if fast_cc is not None else []
                    )
                    if tail_sum is None:
                        tail_sum = [v.detach().clone() for v in parameters]
                    else:
                        torch._foreach_add_(tail_sum, parameters)
                    tail_count += 1
            phases.mark("relocation_statistics_and_update")

            if (it + 1) % 500 == 0 or it == start_iteration:
                sampled_losses.append([it + 1, float(loss.detach())])
                logger.info("step=%d training_loss=%.7f", it + 1, sampled_losses[-1][1])
                if (it + 1) % 5000 == 500:
                    phases.snapshot(run_path / "phases_latest.json")

            if last_timed_step:
                break
    finally:
        prefetcher.close()

    if lazy_adam is not None and it >= start_iteration:
        lazy_adam.flush(it + 1, max_deg_seen)

    if tail_average and tail_count > 0:
        with torch.no_grad():
            parameters = list(gs.parameters()) + (
                list(fast_cc.parameters()) if fast_cc is not None else []
            )
            for value, total in zip(parameters, tail_sum):
                value.copy_(total.div_(tail_count))

    if fast_cc is not None:
        fast_cc.sync_to_orig()

    torch.cuda.synchronize()
    ready = time.perf_counter()
    elapsed = ready - started
    if publication is not None:
        publication.update(ready=ready, steps=it - start_iteration + 1)
    done_steps = it - start_iteration + 1
    phases.save(run_path / "phases.json")
    (run_path / "timing.json").write_text(
        json.dumps(
            {
                "seconds": elapsed,
                "steps": done_steps,
                "ms_per_step": 1000 * elapsed / done_steps,
                "variant": variant,
                "sample_sha256": sample_hash.hexdigest(),
                "loss": sampled_losses,
            },
            indent=2,
        )
    )
    return gs


def relocate_gaussians(
    state: TrainState,
    gs: Gaussians,
    opacity_threshold: float,
    mode: str,
    score_mode: str,
    score_mode_start: int,
    optimizers: OptimizerCollection,
    binoms: Tensor,
    it: int,
    logger: logging.Logger,
    row_steps: Tensor | None = None,
    target_n: int = 0,
    prune_op_thresh: float = 0.0,
    max_n: int = 0,
    grow_per_reloc: int = 5000,
    lazy_adam=None,
) -> tuple[int, bool, Tensor | None]:
    opacities = torch.sigmoid(gs.opacities).flatten()

    # Optional adaptive pruning of dead/low-opacity Gaussians when above target_n
    if target_n > 0 and len(gs) > target_n:
        eff_thresh = prune_op_thresh if prune_op_thresh > 0.0 else opacity_threshold
        cand_dead = opacities <= eff_thresh
        n_cand = int(cand_dead.sum().item())
        if n_cand > 0:
            n_excess = len(gs) - target_n
            if n_cand <= n_excess:
                # Prune all dead candidates (leave at least 1 alive!)
                if n_cand < len(gs):
                    row_steps = prune_gaussians(gs, optimizers, state, ~cand_dead, row_steps=row_steps, lazy_adam=lazy_adam)
                    logger.debug("Pruned %d dead Gaussians (remaining=%d)", n_cand, len(gs))
                    return n_cand, False, row_steps
            else:
                # Prune the lowest-opacity n_excess dead Gaussians, then relocate the rest
                cand_idx = cand_dead.nonzero(as_tuple=True)[0]
                _, order = torch.topk(opacities[cand_idx], k=n_excess, largest=False)
                drop_idx = cand_idx[order]
                keep_mask = torch.ones(len(gs), dtype=torch.bool, device=opacities.device)
                keep_mask[drop_idx] = False
                row_steps = prune_gaussians(gs, optimizers, state, keep_mask, row_steps=row_steps, lazy_adam=lazy_adam)
                logger.debug("Pruned %d excess dead Gaussians (remaining=%d)", n_excess, len(gs))
                opacities = torch.sigmoid(gs.opacities).flatten()

    opacities_probs = opacities / opacities.sum()
    grad2d = state.grad2d_acc()
    grad2d_probs = grad2d / grad2d.sum()
    probs = opacities_probs + grad2d_probs

    if score_mode == "gate_included":
        gate_scores = 1 - gs.gate().flatten()
        if score_mode_start <= it:
            gate_probs = gate_scores / gate_scores.sum()
            probs += gate_probs
    if not torch.isfinite(probs).all():
        probs = torch.ones_like(probs)

    dead_mask = opacities <= opacity_threshold
    n_gs = int(dead_mask.sum().item())
    n_alive = int((~dead_mask).sum().item())
    if n_gs > 0 and n_alive == 0:
        logger.warning(
            "Relocation skipped: alive Gaussian count is zero (dead=%d, total=%d).",
            n_gs,
            len(gs),
        )
        return n_gs, True, row_steps
    if n_gs > 0:
        logger.debug(
            "Relocation trigger mode=%s score_mode=%s dead=%d",
            mode,
            score_mode,
            n_gs,
        )
        relocate(
            gs,
            optimizers=optimizers,
            probs=probs,
            state=asdict(state),
            mask=dead_mask,
            binoms=binoms,
            min_opacity=opacity_threshold,
            mode=mode,
            row_steps=row_steps,
        )
        logger.debug("Relocation applied relocated=%d", n_gs)

    if max_n > 0 and len(gs) < max_n and it >= 1000 and it <= 18000:
        n_add = min(max_n - len(gs), grow_per_reloc)
        if n_add > 0:
            row_steps = grow_gaussians(
                gs=gs,
                optimizers=optimizers,
                state_obj=state,
                probs=probs,
                binoms=binoms,
                n_add=n_add,
                min_opacity=opacity_threshold,
                row_steps=row_steps,
                lazy_adam=lazy_adam,
                step_t=it + 1,
            )
            logger.debug("MCMC grew +%d Gaussians (total=%d)", n_add, len(gs))

    return n_gs, False, row_steps


def make_optimizers(
    gs: Gaussians,
    color_correctors: ColorCorrectors | FastColorCorrectors | None,
    *,
    lrs: Mapping[str, float],
    lr_schedules: Mapping[str, float],
    batch_size: int,
    iterations: int,
    scene_extent: float,
    fused_adam: bool = False,
    use_custom_adam: bool = False,
    sparse_mode: str = "dense",
    sh_wd: float = 0.0,
) -> tuple[OptimizerCollection, LRSchedulerCollection]:
    betas = (0.9**batch_size, 0.999**batch_size)
    eps = 1e-15 / batch_size**0.5
    lr_mult = batch_size**0.5

    optimizers = {}
    for name, param in gs.named_parameters(recurse=False):
        if name in lrs and param.requires_grad:
            lr = lrs[name] * lr_mult
            if name in ("means", "velocity_model", "acceleration", "jerk"):
                lr *= scene_extent
            if use_custom_adam:
                use_sparse = (sparse_mode in ("sparse_global", "sparse_per_row")) and (
                    name in SPARSE_PARAM_NAMES
                )
                use_per_row = use_sparse and (sparse_mode == "sparse_per_row")
                optimizers[name] = FusedAdamOptimizer(
                    [param],
                    lr=lr,
                    betas=betas,
                    eps=eps,
                    name=name,
                    sparse=use_sparse,
                    per_row_step=use_per_row,
                    weight_decay=sh_wd if name == "sh_n" else 0.0,
                )
            else:
                optimizers[name] = torch.optim.Adam(
                    [{"params": param, "lr": lr, "name": name}],
                    fused=True if fused_adam else None,
                    eps=eps,
                    betas=betas,
                )

    for name, module in gs.named_modules():
        if name in lrs and any(p.requires_grad for p in module.parameters()):
            lr = lrs[name] * lr_mult
            if name in ("means", "velocity_model", "acceleration", "jerk"):
                lr *= scene_extent
            optimizers[name] = torch.optim.Adam(
                [{"params": module.parameters(), "lr": lr, "name": name}],
                fused=True if fused_adam else None,
                eps=eps,
                betas=betas,
            )

    if "color_correctors" in lrs and color_correctors is not None:
        lr = lrs["color_correctors"] * lr_mult
        if use_custom_adam:
            optimizers["color_correctors"] = FusedAdamOptimizer(
                list(color_correctors.parameters()),
                lr=lr,
                betas=betas,
                eps=eps,
                name="color_correctors",
                sparse=False,
            )
        else:
            optimizers["color_correctors"] = torch.optim.Adam(
                [{"params": color_correctors.parameters(), "lr": lr, "name": "color_correctors"}],
                fused=True if fused_adam else None,
                eps=eps,
                betas=betas,
            )

    lr_schedulers = {}
    for name, schedule in lr_schedules.items():
        if name in optimizers:
            gamma = schedule ** (1 / iterations)
            if use_custom_adam and isinstance(optimizers[name], FusedAdamOptimizer):
                lr_schedulers[name] = FastExponentialLR(optimizers[name], gamma)
            else:
                lr_schedulers[name] = torch.optim.lr_scheduler.ExponentialLR(
                    optimizers[name], gamma
                )

    return OptimizerCollection(optimizers), LRSchedulerCollection(lr_schedulers)
