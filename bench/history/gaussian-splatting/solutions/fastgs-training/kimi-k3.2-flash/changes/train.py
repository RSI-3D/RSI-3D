#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np
import random, time, math, json
from random import randint
from utils.loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from arguments import ModelParams, PipelineParams, OptimizationParams
from argparse import ArgumentParser, Namespace

from fastgs_opt import get_ext, FastTorchAdam, render_lean, fast_compute_gaussian_score, CombinedLoss
from utils.fast_utils import sampling_cameras

# Single general default configuration (used for all scenes and seeds).
DEFAULT_CFG = {
    "sched_mode": "fastgs",
    "total_iters": 24000,
    "t_main_end": None,             # defaults to densify_until
    "densify_from_iter": None,      # default: opt.densify_from_iter
    "densify_until_iter": None,     # default: opt.densify_until_iter
    "densification_interval": None, # default: opt.densification_interval
    "opacity_reset_interval": None, # default: opt.opacity_reset_interval
    "position_lr_max_steps": 30000.0,
    "sh_interval": 16,              # main-phase f_rest step interval (in iters)
    "sh_tail_interval": 16,         # tail f_rest step interval (0/None -> step with main)
    "sh_lr": 0.0005,                # None -> opt.highfeature_lr / 20.0
    "tail_int1": None,              # tail stage-1 interval (default compressed baseline formula)
    "tail_int2": None,              # tail stage-2 interval
    "stage1_frac": 1.0 / 3.0,
    "final_prune_iters": None,      # explicit list overrides fractions
    "final_prune_fracs": [0.2, 0.4, 0.6, 0.8],
    "min_opacity_densify": 0.005,
    "min_opacity_final": 0.1,
    "use_combined_loss": True,
    "sh_degree_interval": 1000,
    "log_every": 1000,
}


DEFAULT_CFG.update({'total_iters': 30000, 't_main_end': 15000, 'sh_interval': 16, 'sh_tail_interval': 0, 'sh_lr': None, 'position_lr_max_steps': 28500.0, 'final_prune_iters': [18000, 21000, 24000, 27000], 'min_opacity_final': 0.1})


def default_cfg():
    return dict(DEFAULT_CFG)


def _pick(c, key, fallback):
    v = c.get(key, None)
    return fallback if v is None else v


def training_core(dataset, opt, pipe, scene, gaussians, cfg=None, t_start=None):
    c = default_cfg()
    if cfg:
        c.update(cfg)
    env_cfg = os.environ.get("FASTGS_CFG_JSON")
    if env_cfg:
        c.update(json.loads(env_cfg))

    ext = get_ext()
    total_iters = int(c["total_iters"])
    densify_from = int(_pick(c, "densify_from_iter", opt.densify_from_iter))
    densify_until = int(_pick(c, "densify_until_iter", opt.densify_until_iter))
    densify_interval = int(_pick(c, "densification_interval", opt.densification_interval))
    opacity_reset_interval = int(_pick(c, "opacity_reset_interval", opt.opacity_reset_interval))
    t_main_end = int(_pick(c, "t_main_end", densify_until))

    n_init = gaussians.get_xyz.shape[0]
    gaussians.percent_dense = opt.percent_dense
    gaussians.xyz_gradient_accum = torch.zeros((n_init, 1), device="cuda")
    gaussians.xyz_gradient_accum_abs = torch.zeros((n_init, 1), device="cuda")
    gaussians.denom = torch.zeros((n_init, 1), device="cuda")
    gaussians.max_radii2D = torch.zeros(n_init, device="cuda")

    lr_init = opt.position_lr_init * gaussians.spatial_lr_scale
    lr_final = opt.position_lr_final * gaussians.spatial_lr_scale
    lr_max_steps = float(_pick(c, "position_lr_max_steps", opt.position_lr_max_steps))
    log_lr_ratio = math.log(lr_final / lr_init) if (lr_init > 0 and lr_final > 0) else 0.0

    sh_lr = float(_pick(c, "sh_lr", opt.highfeature_lr / 20.0))
    dc_lr = float(opt.lowfeature_lr)
    groups = [
        {'params': [gaussians._xyz], 'lr': lr_init, 'name': 'xyz'},             # 0
        {'params': [gaussians._features_dc], 'lr': dc_lr, 'name': 'f_dc'},      # 1
        {'params': [gaussians._features_rest], 'lr': sh_lr, 'name': 'f_rest'},  # 2
        {'params': [gaussians._opacity], 'lr': float(opt.opacity_lr), 'name': 'opacity'},   # 3
        {'params': [gaussians._scaling], 'lr': float(opt.scaling_lr), 'name': 'scaling'},   # 4
        {'params': [gaussians._rotation], 'lr': float(opt.rotation_lr), 'name': 'rotation'},# 5
    ]
    optimizer = FastTorchAdam(groups, b1=0.9, b2=0.999, eps=1e-15)
    gaussians.optimizer = optimizer
    gaussians.shoptimizer = None
    gaussians.optimizer_type = "default"
    xyz_group = groups[0]

    L_tail = max(1, total_iters - t_main_end)
    stage1_frac = float(c.get('stage1_frac', 1.0 / 3.0))
    stage1_end = t_main_end + int(round(stage1_frac * L_tail))
    int1 = int(c['tail_int1']) if c.get('tail_int1') is not None else max(1, int(round(32.0 * L_tail / 15000.0)))
    int2 = int(c['tail_int2']) if c.get('tail_int2') is not None else max(1, int(round(64.0 * L_tail / 15000.0)))
    fp_list = c.get('final_prune_iters', None)
    if fp_list is not None:
        final_prune_set = set(int(x) for x in fp_list)
    else:
        final_prune_set = set(int(round(t_main_end + f * L_tail)) for f in c.get('final_prune_fracs', [0.2, 0.4, 0.6, 0.8]))

    sh_interval = int(c.get('sh_interval', 16))
    sh_tail_lr = c.get('sh_tail_lr', None)
    sh_tail_lr = float(sh_tail_lr) if sh_tail_lr is not None else None
    sh_t_int = int(c.get('sh_tail_interval') or 0)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    bg = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    lambda_dssim = opt.lambda_dssim
    use_combined_loss = bool(c.get('use_combined_loss', True))
    mult = opt.mult
    min_op_d = float(c['min_opacity_densify'])
    min_op_f = float(c['min_opacity_final'])
    sh_deg_int = int(c.get('sh_degree_interval', 1000))
    log_every = int(c.get('log_every', 1000))

    for iteration in range(1, total_iters + 1):
        if sh_deg_int > 0 and iteration % sh_deg_int == 0:
            gaussians.oneupSHdegree()

        t_lr = min(iteration / lr_max_steps, 1.0)
        xyz_group['lr'] = lr_init * math.exp(log_lr_ratio * t_lr)

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        _ = viewpoint_indices.pop(rand_idx)

        image, viewspace_point_tensor, radii, _ = render_lean(viewpoint_cam, gaussians, pipe, bg, mult, training=True)
        gt_image = viewpoint_cam.original_image
        if use_combined_loss:
            loss = CombinedLoss.apply(image, gt_image, lambda_dssim)
        else:
            Ll1 = l1_loss(image, gt_image)
            ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
            loss = (1.0 - lambda_dssim) * Ll1 + lambda_dssim * (1.0 - ssim_value)
        loss.backward()

        with torch.no_grad():
            if iteration < densify_until:
                ext.densify_stats(gaussians.max_radii2D, radii, viewspace_point_tensor.grad,
                                  gaussians.xyz_gradient_accum, gaussians.xyz_gradient_accum_abs, gaussians.denom)

                if iteration > densify_from and iteration % densify_interval == 0:
                    size_threshold = 20 if iteration > opacity_reset_interval else None
                    camlist = sampling_cameras(scene.getTrainCameras().copy())
                    importance_score, pruning_score = fast_compute_gaussian_score(camlist, gaussians, pipe, bg, opt, DENSIFY=True)
                    gaussians.densify_and_prune_fastgs(max_screen_size=size_threshold,
                                                      min_opacity=min_op_d,
                                                      extent=scene.cameras_extent,
                                                      radii=radii,
                                                      args=opt,
                                                      importance_score=importance_score,
                                                      pruning_score=pruning_score)

                if iteration % opacity_reset_interval == 0 or (dataset.white_background and iteration == densify_from):
                    gaussians.reset_opacity()

            if iteration in final_prune_set:
                camlist = sampling_cameras(scene.getTrainCameras().copy())
                _, pruning_score = fast_compute_gaussian_score(camlist, gaussians, pipe, bg, opt, DENSIFY=False)
                gaussians.final_prune_fastgs(min_opacity=min_op_f, pruning_score=pruning_score)

            if iteration < total_iters:
                if iteration <= t_main_end:
                    sh_now = (sh_interval > 0 and iteration % sh_interval == 0)
                    mask = [True, True, sh_now, True, True, True]
                else:
                    if iteration <= stage1_end:
                        step_now = (iteration % int1 == 0)
                    else:
                        step_now = (iteration % int2 == 0)
                    sh_now = (sh_t_int > 0 and iteration % sh_t_int == 0) if sh_t_int > 0 else step_now
                    mask = [step_now, step_now, sh_now, step_now, step_now, step_now]
                if sh_tail_lr is not None and iteration > t_main_end:
                    optimizer.param_groups[2]['lr'] = sh_tail_lr
                else:
                    optimizer.param_groups[2]['lr'] = sh_lr
                optimizer.step(mask)
                for i, g in enumerate(optimizer.param_groups):
                    if mask[i]:
                        for p in g['params']:
                            p.grad = None

        if log_every > 0 and (iteration % log_every == 0 or iteration == total_iters):
            torch.cuda.synchronize()
            el = (time.monotonic() - t_start) if t_start is not None else 0.0
            print(f"[ITER {iteration}/{total_iters}] loss={loss.item():.6f} N={gaussians._xyz.shape[0]} elapsed={el:.2f}s", flush=True)

    out_iter = opt.iterations if getattr(opt, 'iterations', None) is not None else total_iters
    scene.save(out_iter)
    torch.cuda.synchronize()


def prepare_output_and_logger(args):
    if not args.model_path:
        import uuid
        args.model_path = os.path.join("./output/", str(uuid.uuid4()))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    return None


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets):
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    training_core(dataset, opt, pipe, scene, gaussians, default_cfg(), time.monotonic())


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--websockets", action='store_true', default=False)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args.websockets
    )
    print("\nTraining complete.")
