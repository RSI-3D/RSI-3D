# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import hashlib
import json
import logging
import os
import time
from ftgspp.train.schedule import AccumulatedAdam
from ftgspp.train.phases import PhaseSamples
import random
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import rerun as rr
import torch
from fused_ssim import fused_ssim
from torch import Tensor, nn
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity,
    PeakSignalNoiseRatio,
)
from tqdm import tqdm

from ftgspp.data.utils import FastInfiniteLoader, MultiViewData
from ftgspp.eval import eval_rgb
from ftgspp.models import ColorCorrectors, ExplicitVelocities, Gaussians, VelocityField
from ftgspp.train.optim import (
    LRSchedulerCollection,
    OptimizerCollection,
)
from ftgspp.train.relocation import relocate, relocation_binoms
from ftgspp.train.state import TrainState
from ftgspp.utils import tensor_to_png
from ftgspp.utils.math import chw, scene_extent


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

    # Data
    train_set = dataset.at(frames, train_cameras)
    loader = FastInfiniteLoader[MultiViewData](train_set, None)  # type: ignore

    # Optimizers
    optimizers, schedulers = make_optimizers(
        gs=gs,
        color_correctors=color_correctors,
        lrs=lrs,
        lr_schedules=lr_schedules,
        batch_size=batch_size,
        iterations=schedule_iterations or iterations,
        fused_adam=fast_updates,
        scene_extent=scene_extent(train_set[0].w2c),  # type: ignore
    )

    # Relocation
    state = None
    binoms = None
    if relocation:
        state = TrainState.new(len(gs))
        binoms = relocation_binoms().cuda()

    psnr_fn = PeakSignalNoiseRatio(data_range=1).cuda()
    lpips_fn = None
    if loss_weights["lpips"] > 0:
        lpips_fn = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).cuda()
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

    postfix = {}
    variant = os.environ.get("FTGSPP_VARIANT", "baseline")
    if frame_model is not None and variant not in {"fast_sh16", "fast_schedule"}:
        raise ValueError("Per-frame Gaussian handoff requires the FastGS RGB renderer")
    render = gs
    settings_cache = None
    if variant in {"fast_sh16", "fast_schedule", "fastgs"}:
        from functools import partial
        from ftgspp.models.fast_rgb import camera_settings, fast_rgb
        render = partial(fast_rgb, gs)
        # N3DV is a fixed camera rig. Reuse projection matrices after checking all frames.
        if (torch.equal(train_set.w2c,train_set.w2c[:1].expand_as(train_set.w2c))
                and torch.equal(train_set.intrinsic,train_set.intrinsic[:1].expand_as(train_set.intrinsic))):
            settings_cache = {}
            for j, camera_id in enumerate(train_set[0].camera):
                view=train_set.w2c[0,j].cuda()
                intr=train_set.intrinsic[0,j].cuda()
                for degree in ((gs.sh_degree,) if fast_updates and not sh_degree_schedule else range(gs.sh_degree+1)):
                    settings_cache[int(camera_id),degree]=camera_settings(view,intr,
                                  (train_set.height,train_set.width),degree)
    if os.environ.get("FTGSPP_BOOTSTRAP") == "1":
        from ftgspp.models.bootstrap import static_candidates
        if gs.means.device.type != "cuda" or variant != "fast_sh16" or dataset.at(frames, train_cameras).num_frames != 30:
            raise ValueError("Bootstrap needs a 30-frame FastGS training interval")
        cameras = list(range(dataset.num_cameras))[train_cameras] if isinstance(train_cameras, slice) else train_cameras
        mask = static_candidates(gs, dataset, cameras)
        gs.register_buffer("static_mask", mask)
        logger.info("Initial static candidates %d/%d", int(mask.sum()), len(gs))
        render = partial(fast_rgb, gs, static_dropout=.1)
    updates = AccumulatedAdam(optimizers, variant)
    view_rng = random.Random(int(os.environ.get("FTGSPP_SEED", "42")))
    sample_hash = hashlib.sha256()
    # Keep RGB in its native uint8 memory map. Only small camera geometry/time live on device.
    frame_rgb = train_set.rgb
    frame_view,frame_k,frame_time = train_set.w2c.cuda(),train_set.intrinsic.cuda(),train_set.time.cuda()
    camera_ids = [list(map(int,train_set[i].camera)) for i in range(train_set.num_frames)]
    image_shape = (train_set.height,train_set.width)
    tail_sum = None
    tail_count = 0
    tail_average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    sampled_losses = []
    phases = PhaseSamples()
    torch.cuda.synchronize()
    started = time.perf_counter()

    use_fast_path = (
        os.environ.get("FTGS_DISABLE_FAST", "0") != "1"
        and variant == "fastgs"
        and batch_size == 1
        and frame_model is None
        and deadline is None
        and settings_cache is not None
        and gs.means.device.type == "cuda"
        and isinstance(gs.velocity_model, ExplicitVelocities)
        and not hasattr(gs, "appearance")
        and not hasattr(gs, "static_mask")
        and not hasattr(gs, "acceleration")
        and os.environ.get("FTGSPP_BOOTSTRAP") != "1"
        and velocity_distill is None
        and not checkpoint_iterations
    )
    if use_fast_path:
        elapsed, iterations = _train_fast_loop(
            gs=gs,
            color_correctors=color_correctors,
            train_set=train_set,
            frame_rgb=frame_rgb,
            frame_view=frame_view,
            frame_k=frame_k,
            frame_time=frame_time,
            camera_ids=camera_ids,
            image_shape=image_shape,
            settings_cache=settings_cache,
            optimizers=optimizers,
            schedulers=schedulers,
            lrs=lrs,
            lr_schedules=lr_schedules,
            state=state,
            binoms=binoms,
            lpips_fn=lpips_fn,
            loss_weights=loss_weights,
            relocation=relocation,
            relocation_start=relocation_start,
            relocation_every=relocation_every,
            relocation_stop=relocation_stop,
            relocation_opacity_threshold=relocation_opacity_threshold,
            relocation_mode=relocation_mode,
            relocation_score_mode=relocation_score_mode,
            relocation_score_mode_start=relocation_score_mode_start,
            color_correction_start=color_correction_start,
            sh_degree_schedule=sh_degree_schedule,
            start_iteration=start_iteration,
            iterations=iterations,
            schedule_iterations=schedule_iterations or iterations,
            view_rng=view_rng,
            sample_hash=sample_hash,
            tail_average=tail_average,
            run_path=run_path,
            logger=logger,
            phases=phases,
            variant=variant,
            started=started,
            publication=publication,
        )
        return gs

    for it in (bar := tqdm(range(start_iteration, start_iteration + iterations))):
        phases.begin(it + 1)
        rr.set_time("iteration", sequence=it)

        if os.environ.get("FTGS_BALANCED_SAMPLER") == "1":
            # Cover every camera once per sweep, and every time stratum once per
            # camera in 20 sweeps. Frame jitter uses the actual training seed.
            import math
            count = train_set.num_cameras
            stride = max(1, round(count * 0.61803398875))
            while math.gcd(stride, count) != 1:
                stride -= 1
            assert batch_size == 1
            sweep, slot = divmod(it, count)
            cam = (stride * slot + sweep) % count
            bins = min(20, len(train_set))
            stratum = (sweep + cam * 7) % bins
            frame = view_rng.randrange(stratum * len(train_set) // bins,
                                       (stratum + 1) * len(train_set) // bins)
            batch_idxs = [cam]
        else:
            frame = view_rng.randrange(len(train_set))
            batch_idxs = view_rng.choices(range(train_set.num_cameras), k=batch_size)
        sample_hash.update(bytes([frame // 256, frame % 256, *batch_idxs]))
        index = slice(batch_idxs[0],batch_idxs[0]+1) if batch_size==1 else batch_idxs
        rgb = frame_rgb[frame,index].cuda()
        view, intr = frame_view[frame,index], frame_k[frame,index]
        t = frame_time[frame,batch_idxs[0]]
        cams = [camera_ids[frame][j] for j in batch_idxs]

        phases.mark("sample_and_transfer")
        degree=min(it // 1000, gs.sh_degree) if sh_degree_schedule else gs.sh_degree
        render_options={} if settings_cache is None else {"settings":settings_cache[int(cams[0]),degree]}
        renderer = render if frame_model is None else partial(fast_rgb, frame_model(gs, frame))
        pred_, _, aux = renderer(
            t=t,
            w2c=view,
            intrinsic=intr,
            shape=image_shape,
            sh_degree=degree,
            **render_options,
        )
        phases.mark("gaussians_and_raster_forward")
        if color_correctors is not None and it > color_correction_start:
            cc = color_correctors
            pred = cc(cams, pred_)
        else:
            pred = pred_
        if relocation or not fast_updates:
            aux["means2d"].retain_grad()

        gt = rgb.float() / 255
        zero = torch.zeros((), device=pred.device)
        loss_l1 = loss_weights["l1"] * nn.functional.l1_loss(pred, gt)
        loss_ssim = loss_weights["ssim"] * (
            1 - fused_ssim(chw(pred), chw(gt), padding="valid")
        )
        phases.mark("color_l1_ssim")
        if lpips_fn is not None:
            # Color correction can push RGB slightly outside [0, 1].
            # LPIPS in torchmetrics validates strict input bounds.
            pred_lpips = pred.clamp(0, 1)
            gt_lpips = gt.clamp(0, 1)
            loss_lpips = loss_weights["lpips"] * lpips_fn(chw(pred_lpips), chw(gt_lpips))
        else:
            loss_lpips = zero
        if lpips_fn is not None:
            lpips_fn.reset()
        phases.mark("lpips_forward")
        loss_reg_opacity = loss_weights["reg_opacity"] * torch.mean(
            gs.opacities.sigmoid() * gs.temporal_opacity(t).detach()
        )
        loss_reg_scale = loss_weights["reg_scale"] * gs.scales.exp().mean()
        loss_reg = loss_reg_opacity + loss_reg_scale
        loss_gate = loss_weights["gate"] * torch.mean(1 - gs.gate())
        loss_color_correctors = (
            loss_weights["color_correctors"] * color_correctors.regularize()
            if color_correctors is not None
            else zero
        )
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
                0,
                n_total,
                (n_sample,),
                device=velocity_distill_target.device,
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

        will_relocate = relocation and it % relocation_every == 0 and relocation_start < it < relocation_stop
        last_timed_step = False
        if deadline is not None:
            torch.cuda.synchronize()
            last_timed_step = time.perf_counter() >= deadline - 0.10
        updates.step(it + 1, flush=will_relocate or last_timed_step or it + 1 == start_iteration + iterations)
        schedulers.step()
        phases.mark("adam_and_scheduler")

        if relocation:
            assert state is not None
            assert binoms is not None
            with torch.no_grad():
                state.update_(aux)

                if (
                    it % relocation_every == 0
                    and relocation_start < it < relocation_stop
                ):
                    relocated, is_all_dead = relocate_gaussians(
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
                    )
                    state.zero_()
                    postfix.update({"relocated": f"{relocated}"})
                    if is_all_dead:
                        logger.warning(
                            "Stopping early at iteration %d: all Gaussians are dead "
                            "(threshold=%.6f).",
                            it,
                            relocation_opacity_threshold,
                        )
                        bar.set_postfix(postfix)
                        return gs

        if tail_average and it + 1 > iterations - 2000 and (it + 1) % 50 == 0:
            assert it > relocation_stop and start_iteration == 0 and iterations == 30000
            with torch.no_grad():
                parameters = list(gs.parameters()) + list(color_correctors.parameters())
                if tail_sum is None:
                    tail_sum = [v.detach().clone() for v in parameters]
                else:
                    torch._foreach_add_(tail_sum, parameters)
                tail_count += 1
        phases.mark("relocation_statistics_and_update")
        if (it + 1) % 100 == 0 or it == start_iteration:
            sampled_losses.append([it + 1, float(loss.detach())])
            logger.info("step=%d training_loss=%.7f",it+1,sampled_losses[-1][1])
            if (it+1)%5000 == 500:
                phases.snapshot(run_path/"phases_latest.json")

        if last_timed_step:
            break

    torch.cuda.synchronize()
    ready = time.perf_counter()
    elapsed = ready - started
    if publication is not None:
        publication.update(ready=ready, steps=it-start_iteration+1)
    iterations = it-start_iteration+1
    phases.save(run_path / "phases.json")
    (run_path / "timing.json").write_text(json.dumps({
        "seconds": elapsed, "steps": iterations, "ms_per_step": 1000 * elapsed / iterations,
        "variant": variant, "sample_sha256": sample_hash.hexdigest(), "loss": sampled_losses
    }, indent=2))
    if tail_average:
        assert tail_count == 40
        gs.save(run_path / "last-gaussians.pt")
        torch.save(color_correctors, run_path / "last-color_correctors.pt")
        with torch.no_grad():
            for value, total in zip(parameters, tail_sum):
                value.copy_(total.div_(tail_count))
    return gs


def _copy_cc_to_module(color_correctors: ColorCorrectors, cc_mat: Tensor, cc_vec: Tensor):
    with torch.no_grad():
        for i, corr in enumerate(color_correctors._correctors):
            corr.mat.copy_(cc_mat[i])
            corr.vec.copy_(cc_vec[i])


def _train_fast_loop(
    *,
    gs: Gaussians,
    color_correctors: ColorCorrectors | None,
    train_set: MultiViewData,
    frame_rgb,
    frame_view: Tensor,
    frame_k: Tensor,
    frame_time: Tensor,
    camera_ids: list[list[int]],
    image_shape: tuple[int, int],
    settings_cache: dict,
    optimizers: OptimizerCollection,
    schedulers: LRSchedulerCollection,
    lrs: Mapping[str, float],
    lr_schedules: Mapping[str, float],
    state: TrainState | None,
    binoms: Tensor | None,
    lpips_fn,
    loss_weights: Mapping[str, float],
    relocation: bool,
    relocation_start: int,
    relocation_every: int,
    relocation_stop: int,
    relocation_opacity_threshold: float,
    relocation_mode: str,
    relocation_score_mode: str,
    relocation_score_mode_start: int,
    color_correction_start: int,
    sh_degree_schedule: bool,
    start_iteration: int,
    iterations: int,
    schedule_iterations: int,
    view_rng: random.Random,
    sample_hash,
    tail_average: bool,
    run_path: Path,
    logger: logging.Logger,
    phases: PhaseSamples,
    variant: str,
    started: float,
    publication,
):
    from diff_gaussian_rasterization_fastgs import _C
    import math
    from ftgspp.train.fast_lpips import FastAlexLPIPS
    from ftgspp.train.fast_ops import get_fast_ops
    from ftgspp.train.prefetch import build_prefetcher

    ops = get_fast_ops()
    H, W = image_shape
    N = len(gs)
    device = gs.means.device

    # Adaptive prefetcher: sequential full-frame RAM streamer on cold HDD, else pinned ring.
    balanced = os.environ.get("FTGS_BALANCED_SAMPLER") == "1"
    prefetcher = build_prefetcher(
        frame_rgb=frame_rgb,
        num_frames=len(train_set),
        num_cameras=train_set.num_cameras,
        start_iteration=start_iteration,
        iterations=iterations,
        balanced=balanced,
        view_rng=view_rng,
        image_shape=image_shape,
        logger=logger,
    )

    # Tensorize ColorCorrectors for zero-overhead forward, backward, reg, and Adam.
    has_cc = color_correctors is not None
    cc_mat = cc_vec = cc_m_mat = cc_v_mat = cc_m_vec = cc_v_vec = None
    cc_g_mat = cc_g_vec = ref_idxs_t = eye3 = None
    inv_ref = 0.0
    if has_cc:
        num_cams_total = len(color_correctors)
        cc_mat = torch.stack([c.mat.detach() for c in color_correctors._correctors]).contiguous().to(device)
        cc_vec = torch.stack([c.vec.detach() for c in color_correctors._correctors]).contiguous().to(device)
        cc_g_mat = torch.zeros_like(cc_mat)
        cc_g_vec = torch.zeros_like(cc_vec)
        cc_m_mat = torch.zeros_like(cc_mat)
        cc_v_mat = torch.zeros_like(cc_mat)
        cc_m_vec = torch.zeros_like(cc_vec)
        cc_v_vec = torch.zeros_like(cc_vec)
        eye3 = torch.eye(3, device=device, dtype=torch.float32)
        if color_correctors.reference_views is not None:
            ref_idxs_t = torch.tensor(color_correctors.reference_views, dtype=torch.long, device=device)
            inv_ref = 1.0 / float(len(ref_idxs_t))

    # Initialize Adam state tensors on gs optimizers (so relocate_gaussians stays exact & compatible).
    gs_param_names = [
        name for name, p in gs.named_parameters(recurse=False)
        if name in optimizers and p.requires_grad
    ]
    non_shn_names = [n for n in gs_param_names if n != "sh_n"]
    has_shn = "sh_n" in gs_param_names
    for name in gs_param_names:
        opt = optimizers[name]
        p = gs._parameters[name]
        st = opt.state[p]
        if len(st) == 0:
            st["step"] = torch.tensor(0.0, dtype=torch.float32)
            st["exp_avg"] = torch.zeros_like(p)
            st["exp_avg_sq"] = torch.zeros_like(p)

    # Precompute LR & gammas.
    base_lrs = {name: float(optimizers[name].param_groups[0]["lr"]) for name in gs_param_names}
    gammas = {name: float(lr_schedules[name]) ** (1.0 / schedule_iterations) if name in lr_schedules else 1.0 for name in gs_param_names}
    cc_base_lr = float(lrs["color_correctors"]) if (has_cc and "color_correctors" in lrs) else 0.0
    cc_gamma = float(lr_schedules["color_correctors"]) ** (1.0 / schedule_iterations) if (has_cc and "color_correctors" in lr_schedules) else 1.0

    # Preallocate reusable GPU scratch buffers.
    g_means = torch.empty((N, 3), device=device, dtype=torch.float32)
    g_vel = torch.empty((N, 3), device=device, dtype=torch.float32)
    g_times = torch.empty((N, 1), device=device, dtype=torch.float32)
    g_durations = torch.empty((N, 1), device=device, dtype=torch.float32)
    g_gates = torch.empty((N, 1), device=device, dtype=torch.float32)
    g_opac = torch.empty((N, 1), device=device, dtype=torch.float32)
    g_scales = torch.empty((N, 3), device=device, dtype=torch.float32)
    g_quats = torch.empty((N, 4), device=device, dtype=torch.float32)
    g_dc = torch.empty((N, 1, 3), device=device, dtype=torch.float32)
    g_sh = torch.zeros_like(gs.sh_n)

    pred_cc = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    dL_dpred_cc = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    dL_dpred_raw = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    dm1 = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    dm2 = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    dm3 = torch.empty((H, W, 3), device=device, dtype=torch.float32)
    img_loss_buf = torch.zeros((2,), device=device, dtype=torch.float32)
    cc_partials = torch.empty((128, 12), device=device, dtype=torch.float32)
    cc_out12 = torch.empty((12,), device=device, dtype=torch.float32)

    w_l1 = float(loss_weights["l1"])
    w_ssim = float(loss_weights["ssim"])
    lpips_mult = float(os.environ.get("FTGS_LPIPS_MULT", "1.35"))
    w_lpips = float(loss_weights["lpips"]) * lpips_mult
    w_reg_op = float(loss_weights["reg_opacity"])
    w_reg_sc = float(loss_weights["reg_scale"])
    w_gate = float(loss_weights["gate"])
    w_cc_reg = float(loss_weights["color_correctors"])
    max_dur = float(gs.max_duration)

    fast_lp = FastAlexLPIPS(lpips_fn, (H, W), w_lpips) if (lpips_fn is not None and w_lpips > 0) else None
    lp_s = fast_lp.s if fast_lp is not None else (0.0, 0.0, 0.0)
    lp_o = fast_lp.o if fast_lp is not None else (0.0, 0.0, 0.0)
    dummy_x0 = torch.empty((0,), device=device, dtype=torch.float16)
    dummy_x1 = torch.empty((0,), device=device, dtype=torch.float16)

    # Pre-cache host floats for frame_time so zero GPU-to-CPU sync inside loop.
    frame_times_cpu = frame_time[:, 0, 0].detach().cpu().tolist()
    b1, b2, eps = 0.9, 0.999, 1e-15
    frame_count = 0
    tail_sum = None
    tail_count = 0
    ema_d = float(os.environ.get("FTGS_TAIL_EMA", "0.0"))  # updated every 10 steps (~1000-step window)
    cos_min = float(os.environ.get("FTGS_COS_DECAY_MIN", "1.0"))
    cos_start = int(os.environ.get("FTGS_COS_DECAY_START", str(relocation_stop)))
    curric_lpips = os.environ.get("FTGS_CURRIC_LPIPS", "0") == "1"
    it_half = iterations // 2
    it_mid2 = relocation_stop if relocation else int(iterations * 0.8333)
    dbg_splits = []
    dbg_reloc_s = 0.0
    dbg_reloc_max = 0.0
    dbg_reloc_n = 0
    dbg_pf_s = dbg_fwd_s = dbg_cc_s = dbg_lp_s = dbg_bwd_s = dbg_adam_s = 0.0
    dbg_reloc_dead = 0
    sampled_losses = []
    cur_lrs = dict(base_lrs)
    cur_cc_lr = cc_base_lr
    inv_3hw = 1.0 / float(3 * H * W)
    inv_3hw_val = 1.0 / float(3 * (H - 10) * (W - 10))
    use_sparse_sh = os.environ.get("FTGS_SPARSE_SH", "1") == "1"
    sort_begin_bit = int(os.environ.get("FTGS_SORT_BEGIN_BIT", "0"))
    reloc_grad2d = state.grad2d if (relocation and state is not None) else None
    reloc_count = state.count if (relocation and state is not None) else None
    lpips_every = int(os.environ.get("FTGS_LPIPS_EVERY", "1"))
    if fast_lp is not None and (not curric_lpips) and lpips_every > 1:
        fast_lp = FastAlexLPIPS(lpips_fn, (H, W), w_lpips * float(lpips_every))
        lp_s = fast_lp.s
        lp_o = fast_lp.o

    try:
        for local_idx, it in enumerate(bar := tqdm(range(start_iteration, start_iteration + iterations))):
            phases.begin(it + 1)
            _t0 = time.perf_counter()
            gt_u8, frame, cam_pos = prefetcher.get_sample(local_idx)
            cam_id = camera_ids[frame][cam_pos]
            sample_hash.update(bytes([frame // 256, frame % 256, cam_pos]))
            t_val = frame_times_cpu[frame]
            _t1 = time.perf_counter()
            dbg_pf_s += _t1 - _t0
            phases.mark("sample_and_transfer")

            degree = min(it // 1000, gs.sh_degree) if sh_degree_schedule else gs.sh_degree
            settings = settings_cache[cam_id, degree]
            compute_loss = ((it + 1) % 100 == 0 or it == start_iteration)
            if curric_lpips:
                lp_k = 4 if local_idx < it_half else (2 if local_idx < it_mid2 else 1)
            else:
                lp_k = lpips_every
            do_lpips = (fast_lp is not None) and (it % lp_k == 0)

            # Custom fused FreeTimeGS forward rasterizer (temporal prep + early cull + HWC clamped output).
            num_rendered, pred_in, radii, reg_sums = ops.ftgs_raster_forward(
                H, W, degree, sort_begin_bit, t_val, max_dur, compute_loss,
                gs.means, gs.velocity_model, gs.times, gs.durations,
                gs.marginal_gates, gs.opacities, gs.scales, gs.quats,
                gs.sh_0, gs.sh_n, settings.viewmatrix, settings.projmatrix,
                float(settings.campos[0]), float(settings.campos[1]), float(settings.campos[2]),
                settings.tanfovx, settings.tanfovy,
            )
            _t2 = time.perf_counter()
            dbg_fwd_s += _t2 - _t1
            phases.mark("gaussians_and_raster_forward")

            use_cc = has_cc and it > color_correction_start
            M_eff = b_eff = None
            if use_cc:
                if ref_idxs_t is not None:
                    rm = cc_mat.index_select(0, ref_idxs_t).mean(0)
                    rv = cc_vec.index_select(0, ref_idxs_t).mean(0)
                    M_eff = (eye3 + (cc_mat[cam_id] - rm)).contiguous()
                    b_eff = (cc_vec[cam_id] - rv).contiguous()
                else:
                    M_eff = (eye3 + cc_mat[cam_id]).contiguous()
                    b_eff = cc_vec[cam_id].contiguous()

            write_lp_in = do_lpips and (not fast_lp.use_f32_c1)
            ops.fused_cc_l1_ssim_fwd(
                pred_in, gt_u8, M_eff, b_eff, use_cc, use_cc, write_lp_in, compute_loss,
                pred_cc,
                fast_lp.x0_nhwc if fast_lp is not None else dummy_x0,
                fast_lp.x1_nhwc if fast_lp is not None else dummy_x1,
                dm1, dm2, dm3, img_loss_buf,
                lp_s[0], lp_s[1], lp_s[2], lp_o[0], lp_o[1], lp_o[2],
            )
            _t3 = time.perf_counter()
            dbg_cc_s += _t3 - _t2
            phases.mark("color_l1_ssim")

            # LPIPS fwd+bwd (accumulates directly into dL_dpred_cc after L1+SSIM bwd).
            pred_cc_use = pred_cc if use_cc else pred_in
            ops.fused_l1_ssim_bwd(pred_cc_use, gt_u8, dm1, dm2, dm3, dL_dpred_cc, w_l1, w_ssim)
            lp_loss_val = 0.0
            if do_lpips:
                fast_lp.lpips_weight = w_lpips * float(lp_k)
                lp_buf = fast_lp.forward_backward_into(pred_cc_use, dL_dpred_cc, gt_u8=gt_u8, compute_loss=compute_loss)
                if compute_loss:
                    lp_loss_val = float(lp_buf.item()) / float(lp_k)
            _t4 = time.perf_counter()
            dbg_lp_s += _t4 - _t3
            phases.mark("lpips_forward")

            # Compute scalar loss only on logging steps (every 100 steps).
            cc_loss_val = 0.0
            if has_cc and compute_loss:
                cc_loss_val = w_cc_reg * float((cc_mat.square().sum() + cc_vec.square().sum()).item())
            phases.mark("regularization_and_loss")

            # Backward through color corrector (rasterizer bwd applies forward clamp mask!).
            if has_cc:
                two_w = 2.0 * w_cc_reg
                torch.mul(cc_mat, two_w, out=cc_g_mat)
                torch.mul(cc_vec, two_w, out=cc_g_vec)
            if use_cc:
                ops.cc_bwd(pred_in, dL_dpred_cc, M_eff, dL_dpred_raw, cc_partials, cc_out12)
                dM_eff = cc_out12[:9].view(3, 3)
                db_eff = cc_out12[9:]
                cc_g_mat[cam_id].add_(dM_eff)
                cc_g_vec[cam_id].add_(db_eff)
                if ref_idxs_t is not None:
                    cc_g_mat[ref_idxs_t].sub_(dM_eff, alpha=inv_ref)
                    cc_g_vec[ref_idxs_t].sub_(db_eff, alpha=inv_ref)
                grad_pred_hwc = dL_dpred_raw
            else:
                grad_pred_hwc = dL_dpred_cc
            prefetcher.release(local_idx)

            # Custom fully fused backward rasterizer + cov2D + proj + SH + cov3D + gs_prep + reg + reloc stats!
            update_reloc = relocation and (it < relocation_stop)
            ops.ftgs_raster_backward(
                H, W, degree, t_val, max_dur, w_reg_op, w_reg_sc, w_gate,
                update_reloc, (not use_sparse_sh), grad_pred_hwc,
                gs.means, gs.velocity_model, gs.times, gs.durations,
                gs.marginal_gates, gs.opacities, gs.scales, gs.quats,
                gs.sh_0, gs.sh_n, settings.viewmatrix, settings.projmatrix,
                float(settings.campos[0]), float(settings.campos[1]), float(settings.campos[2]),
                settings.tanfovx, settings.tanfovy,
                g_means, g_vel, g_times, g_durations, g_gates, g_opac, g_scales, g_quats,
                g_dc, g_sh,
                reloc_grad2d if update_reloc else None,
                reloc_count if update_reloc else None,
            )
            _t5 = time.perf_counter()
            dbg_bwd_s += _t5 - _t4
            phases.mark("backward")

            # Fused multi-tensor Adam step (strict IEEE FP32)
            step_num = it + 1
            bc1 = 1.0 - b1 ** step_num
            bc2 = 1.0 - b2 ** step_num
            sqrt_bc2 = math.sqrt(bc2)
            eps_bc2 = eps * sqrt_bc2
            scale_ss = sqrt_bc2 / bc1

            grad_map = {
                "means": g_means,
                "velocity_model": g_vel,
                "times": g_times,
                "durations": g_durations,
                "marginal_gates": g_gates,
                "opacities": g_opac,
                "scales": g_scales,
                "quats": g_quats,
                "sh_0": g_dc,
                "sh_n": g_sh,
            }
            cos_mult = 1.0
            if cos_start >= 0 and cos_min < 1.0 and local_idx >= cos_start:
                prog = (local_idx - cos_start) / max(1, iterations - cos_start)
                cos_mult = cos_min + 0.5 * (1.0 - cos_min) * (1.0 + math.cos(math.pi * prog))

            p_list, g_list, m_list, v_list, ss_list, eps_list = [], [], [], [], [], []
            for name in non_shn_names:
                p = gs._parameters[name]
                st = optimizers[name].state[p]
                p_list.append(p)
                g_list.append(grad_map[name])
                m_list.append(st["exp_avg"])
                v_list.append(st["exp_avg_sq"])
                ss_list.append(cur_lrs[name] * cos_mult * scale_ss)
                eps_list.append(eps_bc2)
            if has_cc:
                p_list.extend([cc_mat, cc_vec])
                g_list.extend([cc_g_mat, cc_g_vec])
                m_list.extend([cc_m_mat, cc_m_vec])
                v_list.extend([cc_v_mat, cc_v_vec])
                ss_val = cur_cc_lr * cos_mult * scale_ss
                ss_list.extend([ss_val, ss_val])
                eps_list.extend([eps_bc2, eps_bc2])
            ops.fused_multi_adam(p_list, g_list, m_list, v_list, ss_list, eps_list, b1, b2, False)

            if has_shn and degree > 0:
                p_sh = gs._parameters["sh_n"]
                st_sh = optimizers["sh_n"].state[p_sh]
                sh_ss = cur_lrs["sh_n"] * cos_mult * scale_ss
                if use_sparse_sh:
                    active_m = ((degree + 1) ** 2 - 1) * 3
                    ops.sparse_adam_sh(
                        p_sh, g_sh, st_sh["exp_avg"], st_sh["exp_avg_sq"],
                        radii, active_m, b1, b2, sh_ss, eps_bc2, False,
                    )
                else:
                    ops.fused_multi_adam(
                        [p_sh], [g_sh], [st_sh["exp_avg"]], [st_sh["exp_avg_sq"]],
                        [sh_ss], [eps_bc2], b1, b2, False,
                    )

            for name in gs_param_names:
                cur_lrs[name] *= gammas[name]
            cur_cc_lr *= cc_gamma
            _t6 = time.perf_counter()
            dbg_adam_s += _t6 - _t5
            phases.mark("adam_and_scheduler")

            if relocation:
                assert state is not None and binoms is not None
                with torch.no_grad():
                    if it % relocation_every == 0 and relocation_start < it < relocation_stop:
                        _tr0 = time.perf_counter()
                        relocated, is_all_dead = relocate_gaussians(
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
                        )
                        state.zero_()
                        _rdt = time.perf_counter() - _tr0
                        dbg_reloc_s += _rdt
                        dbg_reloc_n += 1
                        dbg_reloc_dead += relocated
                        if _rdt > dbg_reloc_max:
                            dbg_reloc_max = _rdt
                        if is_all_dead:
                            logger.warning(
                                "Stopping early at iteration %d: all Gaussians are dead (threshold=%.6f).",
                                it, relocation_opacity_threshold,
                            )
                            return time.perf_counter() - started, it - start_iteration + 1

            if tail_average:
                if ema_d > 0.0:
                    if it + 1 > relocation_stop and (it + 1) % 10 == 0:
                        with torch.no_grad():
                            params_now = list(gs.parameters())
                            if has_cc:
                                params_now.extend([cc_mat, cc_vec])
                            if tail_sum is None:
                                tail_sum = [v.detach().clone() for v in params_now]
                            else:
                                torch._foreach_mul_(tail_sum, ema_d)
                                torch._foreach_add_(tail_sum, params_now, alpha=1.0 - ema_d)
                            tail_count += 1
                elif it + 1 > iterations - 2000 and (it + 1) % 50 == 0:
                    assert it > relocation_stop and start_iteration == 0 and iterations == 30000
                    with torch.no_grad():
                        params_now = list(gs.parameters())
                        if has_cc:
                            params_now.extend([cc_mat, cc_vec])
                        if tail_sum is None:
                            tail_sum = [v.detach().clone() for v in params_now]
                        else:
                            torch._foreach_add_(tail_sum, params_now)
                        tail_count += 1
            phases.mark("relocation_statistics_and_update")

            if compute_loss:
                l1_s, ss_s = img_loss_buf.tolist()
                rop_s, rsc_s, rgt_s = reg_sums.tolist()
                total_loss = (
                    w_l1 * l1_s * inv_3hw
                    + w_ssim * (1.0 - ss_s * inv_3hw_val)
                    + lp_loss_val
                    + w_reg_op * rop_s / N
                    + w_reg_sc * rsc_s / (3 * N)
                    + w_gate * rgt_s / N
                    + cc_loss_val
                )
                sampled_losses.append([it + 1, float(total_loss)])
                logger.info("step=%d training_loss=%.7f", it + 1, total_loss)
                if (it + 1) in (1000, 3500, 5000, 10000, 15000, 20000, 25000, 29000):
                    _el = time.perf_counter() - started
                    dbg_splits.append(f"{(it+1)//1000}k:{_el:.1f}")
                    vis_cnt = int((radii > 0).sum().item())
                    pf_info = prefetcher.summary() if hasattr(prefetcher, "summary") else ""
                    logger.info(
                        "stats step=%d visible=%d rendered=%d elapsed=%.1fs pf=%s",
                        it + 1, vis_cnt, num_rendered, _el, pf_info,
                    )
                    if (it + 1) == 29000:
                        logger.info(
                            "diag cpu=%d load=%.1f splits=%s pf=%.1f fwd=%.1f cc=%.1f lp=%.1f bwd=%.1f adam=%.1f reloc=%.2f(n=%d,max=%.3f,dead=%d)",
                            os.cpu_count() or -1, os.getloadavg()[0], ",".join(dbg_splits),
                            dbg_pf_s, dbg_fwd_s, dbg_cc_s, dbg_lp_s, dbg_bwd_s, dbg_adam_s,
                            dbg_reloc_s, dbg_reloc_n, dbg_reloc_max, dbg_reloc_dead,
                        )
                if (it + 1) % 5000 == 500:
                    phases.snapshot(run_path / "phases_latest.json")
            frame_count += 1
    finally:
        prefetcher.close()

    if has_cc:
        _copy_cc_to_module(color_correctors, cc_mat, cc_vec)

    torch.cuda.synchronize()
    ready = time.perf_counter()
    elapsed = ready - started
    if publication is not None:
        publication.update(ready=ready, steps=frame_count)
    phases.save(run_path / "phases.json")
    (run_path / "timing.json").write_text(json.dumps({
        "seconds": elapsed, "steps": frame_count, "ms_per_step": 1000 * elapsed / max(frame_count, 1),
        "variant": variant, "sample_sha256": sample_hash.hexdigest(), "loss": sampled_losses,
    }, indent=2))
    if tail_average and tail_sum is not None:
        if ema_d <= 0.0:
            assert tail_count == 40
        gs.save(run_path / "last-gaussians.pt")
        if has_cc:
            torch.save(color_correctors, run_path / "last-color_correctors.pt")
        with torch.no_grad():
            params_now = list(gs.parameters())
            if has_cc:
                params_now.extend([cc_mat, cc_vec])
            for value, total in zip(params_now, tail_sum):
                value.copy_(total if ema_d > 0.0 else total.div_(tail_count))
            if has_cc:
                _copy_cc_to_module(color_correctors, cc_mat, cc_vec)
    return elapsed, frame_count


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
) -> tuple[int, bool]:
    opacities = torch.sigmoid(gs.opacities).flatten()
    opacities_probs = opacities / opacities.sum()
    grad2d = state.grad2d_acc()
    grad2d_probs = grad2d / grad2d.sum()
    probs = opacities_probs + grad2d_probs

    if score_mode == "gate_included":
        gate_scores = (1 - gs.gate().flatten())
        if score_mode_start <= it:
            gate_probs = gate_scores / gate_scores.sum()
            probs += gate_probs
    if (not torch.isfinite(probs).all()):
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
        return n_gs, True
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
        )
        logger.debug("Relocation applied relocated=%d", n_gs)

    return n_gs, False


def make_optimizers(
    gs: Gaussians,
    color_correctors: ColorCorrectors | None,
    *,
    lrs: Mapping[str, float],
    lr_schedules: Mapping[str, float],
    batch_size: int,
    iterations: int,
    scene_extent: float,
    fused_adam: bool = False,
) -> tuple[OptimizerCollection, LRSchedulerCollection]:
    optimizers = {
        name: torch.optim.Adam(
            [{"params": param, "lr": lrs[name] * batch_size**0.5, "name": name}],
            fused=True if fused_adam else None,
            eps=1e-15 / batch_size**0.5,
            betas=(0.9**batch_size, 0.999**batch_size),
        )
        for name, param in gs.named_parameters(recurse=False)
        if name in lrs and param.requires_grad
    }
    for name, module in gs.named_modules():
        if name in lrs and any(p.requires_grad for p in module.parameters()):
            optimizers[name] = torch.optim.Adam(
                [
                    {
                        "params": module.parameters(),
                        "lr": lrs[name] * batch_size**0.5,
                        "name": name,
                    }
                ],
                fused=True if fused_adam else None,
                eps=1e-15 / batch_size**0.5,
                betas=(0.9**batch_size, 0.999**batch_size),
            )

    if "color_correctors" in lrs and color_correctors is not None:
        optimizers["color_correctors"] = torch.optim.Adam(
            [
                {
                    "params": color_correctors.parameters(),
                    "lr": lrs["color_correctors"] * batch_size**0.5,
                    "name": "color_correctors",
                }
            ],
            fused=True if fused_adam else None,
            eps=1e-15 / batch_size**0.5,
            betas=(0.9**batch_size, 0.999**batch_size),
        )

    if "means" in optimizers:
        optimizers["means"].param_groups[0]["lr"] *= scene_extent
    if "velocity_model" in optimizers:
        optimizers["velocity_model"].param_groups[0]["lr"] *= scene_extent

    for name in ("acceleration", "jerk"):
        if name in optimizers:
            optimizers[name].param_groups[0]["lr"] *= scene_extent

    lr_schedulers: dict[str, torch.optim.lr_scheduler.LRScheduler] = {
        name: torch.optim.lr_scheduler.ExponentialLR(
            optimizers[name],
            schedule ** (1 / iterations),
        )
        for name, schedule in lr_schedules.items()
        if name in optimizers
    }

    optimizers = OptimizerCollection(optimizers)
    lr_schedulers = LRSchedulerCollection(lr_schedulers)

    return optimizers, lr_schedulers
