# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import hashlib
import json
import logging
import math
import os
import time
from ftgspp.train.schedule import AccumulatedAdam
from ftgspp.train.phases import PhaseSamples
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import rerun as rr
import torch
from fused_ssim import fused_ssim
from torch import Tensor, nn
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

from ftgspp.data.utils import MultiViewData
from ftgspp.models import ColorCorrectors, ExplicitVelocities, Gaussians, VelocityField
from ftgspp.train.camera_colors import TrainingColors
from ftgspp.train.optim import (
    LRSchedulerCollection,
    OptimizerCollection,
)
from ftgspp.train.relocation import relocate, relocation_binoms
from ftgspp.train.state import TrainState
from ftgspp.train.perceptual import TrainingLPIPS
from ftgspp.train.loss_graph import GraphedLoss
from ftgspp.train.pyramid import coarse_shape, image_pyramid_level, resized_intrinsics
from ftgspp.train.view_stream import training_views, view_schedule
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
    colors = TrainingColors(color_correctors) if color_correctors is not None else None

    # Optimizers
    optimizers, schedulers = make_optimizers(
        gs=gs,
        color_correctors=colors,
        lrs=lrs,
        lr_schedules=lr_schedules,
        batch_size=batch_size,
        iterations=schedule_iterations or iterations,
        scene_extent=scene_extent(train_set[0].w2c),  # type: ignore
    )

    # Relocation
    state = None
    binoms = None
    if relocation:
        state = TrainState.new(len(gs))
        binoms = relocation_binoms().cuda()

    lpips_fn = None
    if loss_weights["lpips"] > 0:
        lpips_fn = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).cuda()
        lpips_fn = GraphedLoss(TrainingLPIPS(lpips_fn))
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
    fused_render_inputs = (
        fast_updates and batch_size == 1 and variant == "fastgs" and frame_model is None
        and isinstance(gs.velocity_model, ExplicitVelocities)
        and not any(hasattr(gs, attribute) for attribute in (
            "acceleration", "static_mask", "appearance", "dc_for_view"
        ))
    )
    if fused_render_inputs:
        from ftgspp.train.photometric import photometric_inputs
        from ftgspp.train.render_explicit import render_explicit
    updates = AccumulatedAdam(optimizers, variant)
    sample_hash = hashlib.sha256()
    # Keep RGB in its native uint8 memory map. Only small camera geometry/time live on device.
    frame_rgb = train_set.rgb
    frame_view,frame_k,frame_time = train_set.w2c.cuda(),train_set.intrinsic.cuda(),train_set.time.cuda()
    camera_ids = [list(map(int,train_set[i].camera)) for i in range(train_set.num_frames)]
    full_shape = (train_set.height, train_set.width)
    small_shape = coarse_shape(full_shape)
    use_pyramid = fused_render_inputs and min(small_shape) >= 64
    nominal_steps = schedule_iterations or iterations
    coarse_end = start_iteration + nominal_steps // 3
    if use_pyramid:
        small_k = resized_intrinsics(frame_k, full_shape, small_shape)
        small_cache = None
        if settings_cache is not None:
            small_cache = {
                (camera, degree): camera_settings(
                    frame_view[0, index], small_k[0, index], small_shape, degree
                )
                for index, camera in enumerate(camera_ids[0])
                for degree in range(gs.sh_degree + 1)
            }
    if lpips_fn is not None:
        shapes = (full_shape, small_shape) if use_pyramid else (full_shape,)
        for shape in shapes:
            example = gs.means.new_zeros((batch_size, 3, *shape))
            features = lpips_fn.prepare(example.contiguous(memory_format=torch.channels_last))
            lpips_fn.begin(example, features, loss_weights["lpips"])
    tail_sum = None
    tail_count = 0
    tail_average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    sparse_start = start_iteration + 2 * nominal_steps // 5
    sparse_end = min(relocation_stop, start_iteration + iterations - (2000 if tail_average else 0))
    zero = gs.means.new_zeros(())
    end_step = start_iteration + iterations
    anneal_end = start_iteration + nominal_steps
    anneal_start = max(relocation_stop, anneal_end - nominal_steps // 6)
    sampled_losses = []
    phases = PhaseSamples()
    torch.cuda.synchronize()
    started = time.perf_counter()

    steps = range(start_iteration, start_iteration + iterations)
    samples = view_schedule(
        len(train_set), train_set.num_cameras, batch_size, steps,
        int(os.environ.get("FTGSPP_SEED", "42")),
        os.environ.get("FTGS_BALANCED_SAMPLER") == "1",
    )
    views = training_views(frame_rgb, samples, resident=batch_size == 1)
    for it in (bar := tqdm(steps)):
        phases.begin(it + 1)
        rr.set_time("iteration", sequence=it)

        frame, batch_idxs, index, rgb = next(views)
        sample_hash.update(bytes([frame // 256, frame % 256, *batch_idxs]))
        view, intr = frame_view[frame,index], frame_k[frame,index]
        t = frame_time[frame,batch_idxs[0]]
        cams = [camera_ids[frame][j] for j in batch_idxs]
        image_shape, active_cache = full_shape, settings_cache
        if use_pyramid and it < coarse_end:
            image_shape, active_cache = small_shape, small_cache
            rgb = image_pyramid_level(rgb, image_shape)
            intr = small_k[frame, index]
        perceptual_interval = 2 if sparse_start <= it < sparse_end else 1
        use_perception = lpips_fn is not None and it % perceptual_interval == 0
        if use_perception:
            target = rgb.float().mul_(1.0 / 255) if rgb.dtype == torch.uint8 else rgb
            features = lpips_fn.prepare(chw(target))

        phases.mark("sample_and_transfer")
        degree=min(it // 1000, gs.sh_degree) if sh_degree_schedule else gs.sh_degree
        render_options = {} if active_cache is None else {"settings": active_cache[cams[0], degree]}
        if fused_render_inputs:
            pred_, aux, loss_reg = render_explicit(
                gs, t, view, intr, image_shape, degree,
                loss_weights, render_options.get("settings"),
            )
        else:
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
        correct_colors = colors is not None and it > color_correction_start
        if fused_render_inputs:
            transform = colors.transform(cams[0]) if correct_colors else None
            pred, gt, l1 = photometric_inputs(pred_, rgb, transform)
            loss_l1 = loss_weights["l1"] * l1
        else:
            pred = colors(cams, pred_) if correct_colors else pred_
            gt = rgb.float() / 255
            loss_l1 = loss_weights["l1"] * nn.functional.l1_loss(pred, gt)
            pred, gt = chw(pred), chw(gt)
        if relocation or not fast_updates:
            aux["means2d"].retain_grad()

        if use_perception:
            perceptual = lpips_fn.begin(pred.detach(), features, perceptual_interval * loss_weights["lpips"])
        loss_ssim = loss_weights["ssim"] * (
            1 - fused_ssim(pred, gt, padding="valid")
        )
        phases.mark("color_l1_ssim")
        if use_perception:
            loss_lpips = lpips_fn.finish(pred, perceptual)
        else:
            loss_lpips = zero
        phases.mark("lpips_forward")
        if not fused_render_inputs:
            loss_reg_opacity = loss_weights["reg_opacity"] * torch.mean(
                gs.opacities.sigmoid() * gs.temporal_opacity(t).detach()
            )
            loss_reg_scale = loss_weights["reg_scale"] * gs.scales.exp().mean()
            loss_reg = loss_reg_opacity + loss_reg_scale
            loss_reg = loss_reg + loss_weights["gate"] * torch.mean(1 - gs.gate())
        loss_color_correctors = (
            loss_weights["color_correctors"] * colors.regularize()
            if colors is not None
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
        learning_rate_multiplier = 1.0
        if it > anneal_start:
            progress = (it - anneal_start) / (anneal_end - anneal_start)
            learning_rate_multiplier = 0.25 + 0.375 * (1 + math.cos(math.pi * progress))
        updates.step(
            it + 1, flush=will_relocate or last_timed_step or it + 1 == end_step,
            learning_rate_multiplier=learning_rate_multiplier,
        )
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
                        views.close()
                        if colors is not None:
                            colors.export(color_correctors)
                        return gs

        if tail_average and it + 1 > end_step - 2000 and (end_step - it - 1) % 50 == 0:
            assert it > relocation_stop and start_iteration == 0
            with torch.no_grad():
                parameters = list(gs.parameters())
                if colors is not None:
                    parameters.extend(colors.parameters())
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

    views.close()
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
        with torch.no_grad():
            for value, total in zip(parameters, tail_sum):
                value.copy_(total.div_(tail_count))
        from ftgspp.train.appearance import smooth_appearance
        smooth_appearance(gs, frame_view)
    if colors is not None:
        if tail_average and variant == "fastgs":
            from ftgspp.train.color_refine import refine_colors
            refine_colors(gs, colors, train_set, frame_view, frame_k, frame_time, camera_ids, settings_cache)
        colors.export(color_correctors)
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
    n_alive = len(gs) - n_gs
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
    color_correctors: nn.Module | None,
    *,
    lrs: Mapping[str, float],
    lr_schedules: Mapping[str, float],
    batch_size: int,
    iterations: int,
    scene_extent: float,
    fused_adam: bool = False,
) -> tuple[OptimizerCollection, LRSchedulerCollection]:
    from ftgspp.train.foreach_adam import ForeachAdam32

    def gaussian_optimizer(parameter):
        if (
            not fused_adam and batch_size == 1 and parameter.is_cuda
            and parameter.dtype == torch.float32 and parameter.is_contiguous()
            and parameter.numel() >= 131072
        ):
            return ForeachAdam32
        return torch.optim.Adam

    optimizers = {
        name: gaussian_optimizer(param)(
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
