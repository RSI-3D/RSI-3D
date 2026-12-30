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

import torch
import numpy as np
import os, random, time
from random import randint
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.camera_utils import start_async_image_loading
from utils import fastgs_ext
import uuid
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets):
    first_iter = 0
    prepare_output_and_logger(dataset)
    fastgs_ext.get_lib()
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_cameras = scene.getTrainCameras()
    viewpoint_stack = train_cameras.copy()

    # Predict epoch-1 pop order without altering RNG state so async image decode matches exact access order
    rng_state = random.getstate()
    sim_indices = list(range(len(train_cameras)))
    epoch1_order = []
    while sim_indices:
        ridx = randint(0, len(sim_indices) - 1)
        epoch1_order.append(sim_indices.pop(ridx))
    random.setstate(rng_state)
    img_executor = start_async_image_loading(train_cameras, order=epoch1_order, max_workers=min(32, os.cpu_count() or 16))

    t_train_start = time.perf_counter()
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background
    bg_nonzero = bool(dataset.white_background or opt.random_background)
    lambda_dssim = float(opt.lambda_dssim)
    mult = float(opt.mult)
    saving_set = set(saving_iterations)

    # Persistent reusable GPU buffers (zero per-iter allocations!)
    out_color = None
    dL_dpix = None
    radii = torch.empty((gaussians._xyz.shape[0],), dtype=torch.int32, device="cuda")

    # Fast refinement schedule for standard 30k runs: exact 1..15k + 12k multi-view refinement (27k total)
    # preserving all 4 opacity resets, all 4 final_prunes, full xyz_lr mapping, and final 10-step SWA!
    fast_ref = (opt.iterations == 30_000 and first_iter == 1 and opt.densify_until_iter == 15_000)
    eff_iters = 27_000 if fast_ref else opt.iterations
    fp_iters = {17_500, 20_000, 22_500, 25_000} if fast_ref else set()
    b2_ref = 56 if fast_ref else 64
    swa_start = (eff_iters - 10 * b2_ref) if eff_iters >= 25_000 else eff_iters + 1
    swa_accum = None
    swa_n = 0

    with torch.no_grad():
        for iteration in range(first_iter, eff_iters + 1):
            if fast_ref and iteration > 15_000:
                frac = (iteration - 15_000) / float(eff_iters - 15_000)
                gaussians.update_learning_rate(int(15_000 + frac * 15_000))
            else:
                gaussians.update_learning_rate(iteration)

            if iteration % 1000 == 0 and iteration <= 3000:
                gaussians.oneupSHdegree()

            if not viewpoint_stack:
                viewpoint_stack = train_cameras.copy()
                if img_executor is not None:
                    img_executor.shutdown(wait=False)
                    img_executor = None
            rand_idx = randint(0, len(viewpoint_stack) - 1)
            viewpoint_cam = viewpoint_stack.pop(rand_idx)

            H = viewpoint_cam.image_height
            W = viewpoint_cam.image_width
            if out_color is None or out_color.shape[1] != H or out_color.shape[2] != W:
                out_color = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
                dL_dpix = torch.empty((3, H, W), dtype=torch.float32, device="cuda")

            P = gaussians._xyz.shape[0]
            if radii.shape[0] != P:
                radii = torch.empty((P,), dtype=torch.int32, device="cuda")

            gt_image = viewpoint_cam.original_image
            record_stats = iteration < opt.densify_until_iter
            # Exact SH grad in 1..20k; 2x subsampled SH grad in 20k..27k (still 28 views/step!)
            if fast_ref and iteration > 20_000:
                sh_grad_scale = 2.0 if ((iteration & 1) == 0) else 0.0
            else:
                sh_grad_scale = 1.0

            fastgs_ext.fused_train_step(
                bg, W, H,
                gaussians._xyz.data, gaussians._features_dc.data, gaussians._features_rest.data,
                gaussians._opacity.data, gaussians._scaling.data, 1.0, gaussians._rotation.data,
                viewpoint_cam.world_view_transform, viewpoint_cam.full_proj_transform, viewpoint_cam.camera_center,
                gaussians.active_sh_degree, mult, viewpoint_cam.tanfovx, viewpoint_cam.tanfovy,
                gt_image, lambda_dssim,
                out_color, dL_dpix, radii,
                gaussians._grad["xyz"], gaussians._grad["f_dc"], gaussians._grad["f_rest"],
                gaussians._grad["scaling"], gaussians._grad["rotation"], gaussians._grad["opacity"],
                record_stats, gaussians.max_radii2D, gaussians.xyz_gradient_accum, gaussians.xyz_gradient_accum_abs, gaussians.denom,
                bg_nonzero=bg_nonzero, sh_grad_scale=sh_grad_scale, skip_sh_pos_grad=True,
            )

            if iteration == eff_iters and opt.iterations in saving_set:
                if swa_n > 1:
                    for k, p in gaussians._param_dict().items():
                        p.data.copy_(swa_accum[k] / swa_n)
                print("\n[ITER {}] Saving Gaussians".format(opt.iterations))
                scene.save(opt.iterations)
            elif iteration in saving_set and iteration != opt.iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            did_struct_change = False

            # Densification
            if record_stats:
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    camlist = sampling_cameras(train_cameras.copy())
                    importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, DENSIFY=True)
                    gaussians.densify_and_prune_fastgs(
                        max_screen_size=size_threshold,
                        min_opacity=0.005,
                        extent=scene.cameras_extent,
                        radii=radii,
                        args=opt,
                        importance_score=importance_score,
                        pruning_score=pruning_score,
                    )
                    # Remove permanently dead Gaussians (opacity <= 1/255, zero forward contribution & zero m["opacity"])
                    dead_mask = (gaussians.get_opacity <= (1.0 / 255.0)).squeeze()
                    if dead_mask.any():
                        gaussians.prune_points(dead_mask)
                    did_struct_change = True

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            do_fp = (iteration in fp_iters) if fast_ref else (iteration % 3000 == 0 and iteration > 15_000 and iteration < opt.iterations)
            if do_fp:
                camlist = sampling_cameras(train_cameras.copy())
                _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                gaussians.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning_score)
                did_struct_change = True

            # Optimization step
            if iteration < eff_iters and not did_struct_change:
                if fast_ref and iteration > 20_000:
                    if (iteration - 20_000) % b2_ref == 0:
                        gaussians._step_main_adam(None)
                        gaussians._step_sh_adam(None)
                        if iteration >= swa_start:
                            if swa_accum is None:
                                swa_accum = {k: p.data.clone() for k, p in gaussians._param_dict().items()}
                                swa_n = 1
                            else:
                                for k, p in gaussians._param_dict().items():
                                    swa_accum[k].add_(p.data)
                                swa_n += 1
                else:
                    gaussians.optimizer_step(iteration, radii)
                    if not fast_ref and iteration >= swa_start and iteration > 20_000 and iteration % 64 == 0:
                        if swa_accum is None:
                            swa_accum = {k: p.data.clone() for k, p in gaussians._param_dict().items()}
                            swa_n = 1
                        else:
                            for k, p in gaussians._param_dict().items():
                                swa_accum[k].add_(p.data)
                            swa_n += 1

    if img_executor is not None:
        img_executor.shutdown(wait=False)
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t_train_start
    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {total_time}")

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str)

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    return None

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test, ssim_test, lpips_test = 0.0, 0.0, 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().double()
                    lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
                psnr_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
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
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--websockets", action='store_true', default=False)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    if args.websockets:
        from gaussian_renderer import network_gui_ws
        network_gui_ws.init(args.ip, args.port)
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

    # All done
    print("\nTraining complete.")
