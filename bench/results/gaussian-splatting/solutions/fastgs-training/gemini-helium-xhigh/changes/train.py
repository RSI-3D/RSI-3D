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
from utils.loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from gaussian_renderer import render_fastgs, network_gui_ws
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
TENSORBOARD_FOUND = False

from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from fastgs_opt import (
    is_available as _fast_avail,
    get_lib as _fast_get_lib,
    raster_forward_raw_into as _fast_fwd_raw,
    raster_backward_raw_into as _fast_bwd_raw,
    fused_l1_ssim_grad_into as _fast_l1_ssim_grad_into,
)


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_cams = scene.getTrainCameras()
    viewpoint_stack = train_cams.copy()
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background
    lambda_dssim = opt.lambda_dssim
    one_minus_lambda_dssim = 1.0 - lambda_dssim
    saving_set = set(saving_iterations)
    densify_until = opt.densify_until_iter
    densify_from = opt.densify_from_iter
    densify_interval = opt.densification_interval
    opacity_reset_interval = opt.opacity_reset_interval
    white_bg = dataset.white_background
    max_iters = opt.iterations
    extent = scene.cameras_extent
    opt_type = opt.optimizer_type
    mult = opt.mult

    use_fast_ext = (
        _fast_avail()
        and not pipe.debug
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and gaussians.sh_soa
        and gaussians._use_fast_adam
        and opt_type == "default"
        and not websockets
    )
    if use_fast_ext:
        _fast_get_lib()
        import math
        cam_records = []
        img_bufs = {}
        grad_bufs = {}
        for c in train_cams:
            h = int(c.image_height)
            w = int(c.image_width)
            hw_key = (h, w)
            img_buf = img_bufs.get(hw_key)
            if img_buf is None:
                img_buf = torch.empty((3, h, w), dtype=torch.float32, device="cuda")
                grad_buf = torch.empty((3, h, w), dtype=torch.float32, device="cuda")
                img_bufs[hw_key] = img_buf
                grad_bufs[hw_key] = grad_buf
            else:
                grad_buf = grad_bufs[hw_key]
            gt = c.original_image
            if not gt.is_cuda:
                gt = gt.cuda()
            cam_records.append((
                c.world_view_transform, c.full_proj_transform, c.camera_center,
                gt, h, w, math.tan(c.FoVx * 0.5), math.tan(c.FoVy * 0.5), img_buf, grad_buf
            ))
        n_cams = len(cam_records)
        cam_idx_stack = list(range(n_cams))
        rad_buf = torch.empty((gaussians._xyz.shape[0],), dtype=torch.int32, device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        zero_bg = (not opt.random_background) and (not white_bg)
        gaussians.morton_sort()
        gaussians.ensure_fast_grads()

    t_train0 = time.perf_counter()

    if use_fast_ext:
        with torch.no_grad():
            for iteration in range(first_iter, max_iters + 1):
                gaussians.update_learning_rate(iteration)
                if iteration % 1000 == 0:
                    gaussians.oneupSHdegree()

                if not cam_idx_stack:
                    cam_idx_stack = list(range(n_cams))
                wvt, fpt, cc, gt_image, h, w, tanx, tany, img_buf, grad_buf = cam_records[cam_idx_stack.pop(randint(0, len(cam_idx_stack) - 1))]

                if (iteration - 1) == debug_from:
                    pipe.debug = True

                P = gaussians._xyz.shape[0]
                if rad_buf.shape[0] != P:
                    rad_buf = torch.empty((P,), dtype=torch.int32, device="cuda")

                _fast_fwd_raw(
                    bg, gaussians._xyz, gaussians._features_dc, gaussians._features_rest,
                    gaussians._opacity, gaussians._scaling, gaussians._rotation, 1.0,
                    wvt, fpt, cc, gaussians.active_sh_degree,
                    mult, tanx, tany, h, w, True, img_buf, rad_buf, stream
                )
                _fast_l1_ssim_grad_into(img_buf, gt_image, lambda_dssim, grad_buf, stream)

                accum = (iteration > 15000)
                upd_stats = (iteration < densify_until)
                _fast_bwd_raw(
                    gaussians._xyz, rad_buf, gaussians._scaling, gaussians._rotation, gaussians._opacity,
                    gaussians._features_dc, gaussians._features_rest, bg, 1.0,
                    wvt, fpt, cc, tanx, tany, gaussians.active_sh_degree, grad_buf,
                    gaussians._xyz.grad, gaussians._features_dc.grad, gaussians._features_rest.grad,
                    gaussians._opacity.grad, gaussians._scaling.grad, gaussians._rotation.grad,
                    accum, upd_stats,
                    gaussians.max_radii2D if upd_stats else None,
                    gaussians.xyz_gradient_accum if upd_stats else None,
                    gaussians.xyz_gradient_accum_abs if upd_stats else None,
                    gaussians.denom if upd_stats else None,
                    stream,
                    zero_bg
                )
                gaussians._main_grad_live = True
                gaussians._sh_grad_live = True

                if iteration in saving_set:
                    print("\n[ITER {}] Saving Gaussians".format(iteration))
                    scene.save(iteration)

                if iteration < densify_until:
                    if iteration > densify_from and iteration % densify_interval == 0:
                        size_threshold = 20 if iteration > opacity_reset_interval else None
                        camlist = sampling_cameras(train_cams.copy())
                        importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, DENSIFY=True)
                        do_morton = (iteration == 600 or iteration % 1000 == 0 or iteration == (densify_until - densify_interval))
                        gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold,
                                                    min_opacity = 0.005,
                                                    extent = extent,
                                                    radii=rad_buf,
                                                    args = opt,
                                                    importance_score = importance_score,
                                                    pruning_score = pruning_score,
                                                    do_morton = do_morton)
                        gaussians.ensure_fast_grads()
                    if iteration % opacity_reset_interval == 0 or (white_bg and iteration == densify_from):
                        gaussians.reset_opacity()
                        gaussians.ensure_fast_grads()

                if iteration % 3000 == 0 and iteration > 15_000 and iteration < 30_000:
                    camlist = sampling_cameras(train_cams.copy())
                    _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                    gaussians.final_prune_fastgs(min_opacity = 0.1, pruning_score = pruning_score)
                    gaussians.morton_sort()
                    gaussians.ensure_fast_grads()

                if iteration < max_iters:
                    gaussians.optimizer_step(iteration, stream)
    else:
        for iteration in range(first_iter, max_iters + 1):
            if websockets:
                if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(train_cams):
                    cam = train_cams[network_gui_ws.curr_id]
                    net_image = render_fastgs(cam, gaussians, pipe, background, mult, 1.0)["render"]
                    network_gui_ws.latest_width = cam.image_width
                    network_gui_ws.latest_height = cam.image_height
                    network_gui_ws.latest_result = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

            gaussians.update_learning_rate(iteration)

            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()

            if not viewpoint_stack:
                viewpoint_stack = train_cams.copy()
            rand_idx = randint(0, len(viewpoint_stack) - 1)
            viewpoint_cam = viewpoint_stack.pop(rand_idx)

            if (iteration - 1) == debug_from:
                pipe.debug = True

            render_pkg = render_fastgs(viewpoint_cam, gaussians, pipe, bg, mult)
            image = render_pkg["render"]
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]

            gt_image = viewpoint_cam.original_image
            if not gt_image.is_cuda:
                gt_image = gt_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
            loss = one_minus_lambda_dssim * Ll1 + lambda_dssim * (1.0 - ssim_value)
            loss.backward()

            with torch.no_grad():
                if iteration in saving_set:
                    print("\n[ITER {}] Saving Gaussians".format(iteration))
                    scene.save(iteration)

                if iteration < densify_until:
                    torch.maximum(gaussians.max_radii2D, radii, out=gaussians.max_radii2D)
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if iteration > densify_from and iteration % densify_interval == 0:
                        size_threshold = 20 if iteration > opacity_reset_interval else None
                        camlist = sampling_cameras(train_cams.copy())
                        importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, DENSIFY=True)
                        gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold,
                                                    min_opacity = 0.005,
                                                    extent = extent,
                                                    radii=radii,
                                                    args = opt,
                                                    importance_score = importance_score,
                                                    pruning_score = pruning_score)

                    if iteration % opacity_reset_interval == 0 or (white_bg and iteration == densify_from):
                        gaussians.reset_opacity()

                if iteration % 3000 == 0 and iteration > 15_000 and iteration < 30_000:
                    camlist = sampling_cameras(train_cams.copy())
                    _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                    gaussians.final_prune_fastgs(min_opacity = 0.1, pruning_score = pruning_score)

                if iteration < max_iters:
                    if opt_type == "default":
                        gaussians.optimizer_step(iteration)
                    elif opt_type == "sparse_adam":
                        visible = radii > 0
                        gaussians.optimizer.step(visible, radii.shape[0])
                        gaussians.optimizer.zero_grad(set_to_none = True)

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t_train0
    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {total_time}")
    
def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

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

    if(args.websockets):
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
