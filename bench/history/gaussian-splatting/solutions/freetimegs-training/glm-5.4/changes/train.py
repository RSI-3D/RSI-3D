# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import hashlib
import json
import logging
import math
import os
import queue
import threading
import time
from collections import deque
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
from ftgspp.models import ColorCorrectors, Gaussians, VelocityField
from ftgspp.train.optim import (
    LRSchedulerCollection,
    OptimizerCollection,
)
from ftgspp.train.relocation import relocate, relocation_binoms
from ftgspp.train.state import TrainState
from ftgspp.utils import tensor_to_png
from ftgspp.utils.math import chw, scene_extent


class _FramePrefetcher:
    """Copies training frames into pinned staging buffers off the critical path.

    Frame pixels live in a read-only memory map, so the first read of a view is a
    blocking disk access. Running those reads on worker threads while the GPU
    processes earlier steps keeps the training stream busy.
    """

    def __init__(self, frame_rgb, shape, depth, workers):
        self.frame_rgb = frame_rgb
        self.depth = depth
        self.slots = [
            torch.empty(shape, dtype=frame_rgb.dtype).pin_memory() for _ in range(depth)
        ]
        self.ready = [threading.Event() for _ in range(depth)]
        self.free = [threading.Semaphore(1) for _ in range(depth)]
        self.copied = [torch.cuda.Event() for _ in range(depth)]
        self.jobs = queue.Queue()
        self.failure = None
        self.threads = [
            threading.Thread(target=self._worker, daemon=True) for _ in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def close(self):
        """Stop the worker threads.

        The workers are daemon threads: without an explicit stop one of them can
        still be inside a ``copy_`` when the interpreter starts finalising, and
        the forced unwind of that thread then aborts the process *after* the
        run has written all of its outputs.
        """
        for _ in self.threads:
            self.jobs.put(None)
        for event in self.ready:
            event.set()
        for semaphore in self.free:
            semaphore.release()
        for thread in self.threads:
            thread.join(timeout=10)

    def _worker(self):
        while True:
            job = self.jobs.get()
            if job is None:
                self.jobs.task_done()
                return
            slot, frame, index = job
            try:
                self.free[slot].acquire()
                self.copied[slot].synchronize()
                self.slots[slot].copy_(self.frame_rgb[frame, index])
                self.ready[slot].set()
            except BaseException as exc:  # noqa: BLE001 - surfaced in the consumer
                self.failure = exc
                self.ready[slot].set()
            finally:
                self.jobs.task_done()

    def put(self, step, frame, index):
        self.jobs.put((step % self.depth, frame, index))

    def get(self, step):
        slot = step % self.depth
        if not self.ready[slot].is_set():
            self.ready[slot].wait()
        if self.failure is not None:
            raise RuntimeError("Frame prefetch failed") from self.failure
        self.ready[slot].clear()
        frame = self.slots[slot].cuda(non_blocking=True)
        self.copied[slot].record()
        self.free[slot].release()
        return frame


class BatchSampler:
    """Draws the training view sequence and overlaps frame loading with compute."""

    def __init__(
        self,
        frame_rgb,
        *,
        batch_size,
        num_frames,
        num_cameras,
        seed,
        balanced,
        depth=8,
        workers=4,
    ):
        self.frame_rgb = frame_rgb
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.num_cameras = num_cameras
        self.balanced = balanced
        self.rng = random.Random(seed)
        self.sample_hash = hashlib.sha256()
        self.stride = 0
        self.bins = 1
        if balanced:
            count = num_cameras
            stride = max(1, round(count * 0.61803398875))
            while math.gcd(stride, count) != 1:
                stride -= 1
            self.stride = stride
            self.bins = min(20, num_frames)
        self.depth = depth
        self.pending = deque()
        self.prefetcher = (
            _FramePrefetcher(
                frame_rgb,
                (batch_size,) + tuple(frame_rgb.shape[-3:]),
                depth,
                workers,
            )
            if depth > 0 and frame_rgb.device.type == "cpu"
            else None
        )

    def close(self):
        if self.prefetcher is not None:
            self.prefetcher.close()

    def _draw(self, step):
        if self.balanced:
            # Cover every camera once per sweep, and every time stratum once per
            # camera in 20 sweeps. Frame jitter uses the actual training seed.
            sweep, slot = divmod(step, self.num_cameras)
            cam = (self.stride * slot + sweep) % self.num_cameras
            stratum = (sweep + cam * 7) % self.bins
            frame = self.rng.randrange(
                stratum * self.num_frames // self.bins,
                (stratum + 1) * self.num_frames // self.bins,
            )
            batch_idxs = [cam]
        else:
            frame = self.rng.randrange(self.num_frames)
            batch_idxs = self.rng.choices(range(self.num_cameras), k=self.batch_size)
        index = (
            slice(batch_idxs[0], batch_idxs[0] + 1)
            if self.batch_size == 1
            else batch_idxs
        )
        digest = bytes([frame // 256, frame % 256, *batch_idxs])
        return frame, index, digest

    def _fill(self, step):
        while len(self.pending) <= self.depth:
            drawn = step + len(self.pending)
            frame, index, digest = self._draw(drawn)
            self.pending.append((frame, index, digest))
            if self.prefetcher is not None:
                self.prefetcher.put(drawn, frame, index)

    def next(self, step):
        self._fill(step)
        frame, index, digest = self.pending.popleft()
        # Hash only the samples that are actually consumed so the digest covers
        # exactly the training views used, independent of the prefetch depth.
        self.sample_hash.update(digest)
        if self.prefetcher is None:
            return frame, index, self.frame_rgb[frame, index].cuda()
        return frame, index, self.prefetcher.get(step)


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
        lpips_net = lpips_fn.net
        lpips_graph = None
        if os.environ.get("FTGSPP_LPIPS_GRAPH", "1") == "1":
            # The frozen AlexNet LPIPS network is ~170 tiny kernels per step
            # (forward and backward). Replaying the same kernels from two
            # captured graphs removes every per-kernel launch.
            from ftgspp.train.graphed_lpips import GraphedLpips, graph_lpips

            lpips_graph = graph_lpips(
                lpips_fn.net, train_set.height, train_set.width, gs.means.device
            )
            if lpips_graph is None:
                logger.warning("LPIPS graph capture failed; using eager LPIPS")
            else:
                logger.info("LPIPS network captured as CUDA graphs")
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
    # Keep RGB in its native uint8 memory map. Only small camera geometry/time live on device.
    frame_rgb = train_set.rgb
    sampler = BatchSampler(
        frame_rgb,
        batch_size=batch_size,
        num_frames=train_set.num_frames,
        num_cameras=train_set.num_cameras,
        seed=int(os.environ.get("FTGSPP_SEED", "42")),
        balanced=os.environ.get("FTGS_BALANCED_SAMPLER") == "1",
        depth=int(os.environ.get("FTGSPP_PREFETCH_DEPTH", "24")),
        workers=int(os.environ.get("FTGSPP_PREFETCH_WORKERS", "6")),
    )
    # Keep RGB in its native uint8 memory map. Only small camera geometry/time live on device.
    frame_view,frame_k,frame_time = train_set.w2c.cuda(),train_set.intrinsic.cuda(),train_set.time.cuda()
    camera_ids = [list(map(int,train_set[i].camera)) for i in range(train_set.num_frames)]
    image_shape = (train_set.height,train_set.width)
    tail_sum = None
    tail_count = 0
    tail_average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    sampled_losses = []
    phases = PhaseSamples()
    color_corrector_params = (
        [parameter.reshape(-1) for parameter in color_correctors.parameters()]
        if color_correctors is not None
        else None
    )
    torch.cuda.synchronize()
    started = time.perf_counter()

    for it in (bar := tqdm(range(start_iteration, start_iteration + iterations))):
        phases.begin(it + 1)
        rr.set_time("iteration", sequence=it)

        frame, index, rgb = sampler.next(it)
        batch_idxs = (
            [index.start]
            if isinstance(index, slice)
            else list(index)
        )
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
            # The clamps above already guarantee the [0, 1] bounds that
            # torchmetrics checks with four host syncs (min/max per image);
            # call the frozen network directly (or through its captured
            # graphs) so the stream stays asynchronous.
            if lpips_graph is not None and it % 1000 == 0:
                # Cheap periodic proof that the replayed graph still matches
                # the eager network bit for bit (guards against input layouts
                # that change during training).
                if not lpips_graph.check(chw(pred_lpips), chw(gt_lpips)):
                    logger.warning(
                        "LPIPS graph replay is not bit-exact; using eager LPIPS"
                    )
                    lpips_graph = None
            if lpips_graph is not None:
                loss_lpips = loss_weights["lpips"] * GraphedLpips.apply(
                    chw(pred_lpips), chw(gt_lpips), lpips_graph
                ).mean()
            else:
                loss_lpips = loss_weights["lpips"] * lpips_net(
                    chw(pred_lpips), chw(gt_lpips), normalize=True
                ).mean()
        else:
            loss_lpips = zero
        phases.mark("lpips_forward")
        loss_reg_opacity = loss_weights["reg_opacity"] * torch.mean(
            gs.opacities.sigmoid() * gs.temporal_opacity(t).detach()
        )
        loss_reg_scale = loss_weights["reg_scale"] * gs.scales.exp().mean()
        loss_reg = loss_reg_opacity + loss_reg_scale
        loss_gate = loss_weights["gate"] * torch.mean(1 - gs.gate())
        if color_corrector_params is not None:
            # Identical value and gradients to ColorCorrectors.regularize(),
            # computed with one concatenation instead of ~70 tiny kernels.
            loss_color_correctors = loss_weights["color_correctors"] * torch.cat(
                color_corrector_params
            ).square().sum()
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
                        sampler.close()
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

    sampler.close()
    torch.cuda.synchronize()
    ready = time.perf_counter()
    elapsed = ready - started
    if publication is not None:
        publication.update(ready=ready, steps=it-start_iteration+1)
    iterations = it-start_iteration+1
    phases.save(run_path / "phases.json")
    (run_path / "timing.json").write_text(json.dumps({
        "seconds": elapsed, "steps": iterations, "ms_per_step": 1000 * elapsed / iterations,
        "variant": variant, "sample_sha256": sampler.sample_hash.hexdigest(), "loss": sampled_losses
    }, indent=2))
    if tail_average:
        assert tail_count == 40
        gs.save(run_path / "last-gaussians.pt")
        torch.save(color_correctors, run_path / "last-color_correctors.pt")
        with torch.no_grad():
            for value, total in zip(parameters, tail_sum):
                value.copy_(total.div_(tail_count))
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
