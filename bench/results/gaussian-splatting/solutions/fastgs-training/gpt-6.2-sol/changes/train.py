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
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from utils.native_rasterizer import load_native_rasterizer
from utils.training_kernels import accumulate_densification, load_photometric_gradient


@torch.no_grad()
def compression_axes(cameras):
    preferences = []
    for camera in cameras:
        image = camera.original_image
        if min(image.shape[-2:]) <= 1:
            preferences.append(image.new_zeros((), dtype=torch.bool))
            continue
        horizontal = (image[:, ::4, 1:][:, :, ::4] - image[:, ::4, :-1][:, :, ::4]).abs().mean()
        vertical = (image[:, 1:, ::4][:, ::4] - image[:, :-1, ::4][:, ::4]).abs().mean()
        preferences.append(horizontal > vertical)
    return dict(zip(cameras, torch.stack(preferences).tolist()))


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

    viewpoint_stack = scene.getTrainCameras().copy()
    start_time = time.perf_counter()
    photometric_gradient = load_photometric_gradient()
    rasterizer = None
    if not (pipe.debug or pipe.compute_cov3D_python or pipe.convert_SHs_python or debug_from >= 0):
        rasterizer = load_native_rasterizer(background.device)
    axes = compression_axes(viewpoint_stack) if rasterizer is not None else {}
    sampled_phase = {2: {}, 4: {}}

    fit_until = opt.iterations
    shortened_end = opt.iterations - 1792
    if (opt.iterations >= 28000 and opt.optimizer_type == "default" and not checkpoint and not websockets
            and debug_from < 0 and not pipe.debug and shortened_end > opt.densify_until_iter + 10000
            and all(step <= shortened_end or step == opt.iterations for step in saving_iterations)):
        fit_until = shortened_end
    final_prune = min(27000, fit_until - 1976) if fit_until >= 27952 else 27000
    full_resolution_start = fit_until - 3200
    progress_bar = tqdm(range(first_iter, fit_until), desc="Training progress")
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background

    for iteration in range(first_iter, fit_until + 1):

        if websockets:
            if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(scene.getTrainCameras()):
                cam = scene.getTrainCameras()[network_gui_ws.curr_id]
                net_image = render_fastgs(cam, gaussians, pipe, background, opt.mult, 1.0)["render"]
                network_gui_ws.latest_width = cam.image_width
                network_gui_ws.latest_height = cam.image_height
                network_gui_ws.latest_result = net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        rand_idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        compact = False
        compact_axis = 0
        if rasterizer is None:
            render_pkg = render_fastgs(
                viewpoint_cam, gaussians, pipe, bg, opt.mult, return_visibility=False, fused_activations=True,
            )
            image, viewspace_point_tensor, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["radii"]
        else:
            # Retain all training cameras and alternate the sampled pixels
            # once the Gaussian topology is stable.
            sample_stride = 1
            if opt.optimizer_type == "default":
                if 6500 < iteration < min(15000, opt.densify_until_iter):
                    sample_stride = 2
                elif max(15000, opt.densify_until_iter) < iteration < full_resolution_start:
                    sample_stride = 2 if iteration <= 17800 else 4
            phase = iteration % sample_stride
            compact = sample_stride > 1 and photometric_gradient is not None and min(
                viewpoint_cam.image_width, viewpoint_cam.image_height,
            ) >= 2
            if iteration < opt.densify_until_iter and iteration % 3 == 0:
                compact = False
            if compact:
                phases = sampled_phase[sample_stride]
                phase = phases.get(viewpoint_cam, phase)
                phases[viewpoint_cam] = (phase + 1) % sample_stride
                if sample_stride == 2:
                    compact_axis = int(axes[viewpoint_cam])
            image, viewspace_point_tensor, radii = rasterizer.render(
                viewpoint_cam, gaussians, bg, opt.mult, screen_gradient=iteration < opt.densify_until_iter,
                accumulate_sh=True, sample_stride=sample_stride, ray_phase=phase, compact=compact,
                batch_geometry=opt.optimizer_type == "default" and iteration > max(15000, opt.densify_until_iter),
                compact_axis=compact_axis,
            )

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        if compact:
            row_step = 2 if sample_stride == 4 or compact_axis == 1 else 1
            col_step = 2 if sample_stride == 4 or compact_axis == 0 else 1
            row_phase = phase >> 1 if sample_stride == 4 else (phase & 1 if compact_axis == 1 else 0)
            col_phase = phase & 1 if col_step == 2 else 0
            gt_image = gt_image[:, row_phase::row_step, col_phase::col_step].contiguous()
        refinement = min(max(iteration - max(15000, opt.densify_until_iter), 0) / 5000.0, 1.0)
        squared_error_weight = 0.65 * refinement
        ssim_weight = opt.lambda_dssim
        edge_weight = 0.0
        if iteration >= full_resolution_start and refinement == 1.0:
            ssim_weight = min(ssim_weight + 0.09, 1.0)
            squared_error_weight = 1.10
            edge_weight = 0.04
        if photometric_gradient is None or pipe.debug:
            Ll1 = l1_loss(image, gt_image)
            ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
            loss = (1.0 - ssim_weight) * Ll1 + ssim_weight * (1.0 - ssim_value)
            if squared_error_weight:
                loss = loss + squared_error_weight * (image - gt_image).square().mean()
            if edge_weight:
                residual = image - gt_image
                for axis in (1, 2):
                    if residual.shape[axis] > 1:
                        loss = loss + edge_weight * residual.diff(dim=axis).abs().mean()
            loss.backward()
        else:
            image.backward(photometric_gradient(
                image, gt_image, ssim_weight, squared_error_weight,
                sample_stride if compact else 1, compact_axis, edge_weight,
            ))

        with torch.no_grad():
            # Progress bar
            if iteration % 250 == 0:
                progress_bar.set_postfix({"L1": f"{l1_loss(image, gt_image).item():.7f}"}, refresh=False)
                progress_bar.update(250)
            if iteration == fit_until:
                progress_bar.update(max(0, fit_until - first_iter + 1 - progress_bar.n))
                progress_bar.close()

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            
            # Densification
            if iteration < opt.densify_until_iter:
                accumulate_densification(gaussians, radii, viewspace_point_tensor.grad)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    my_viewpoint_stack = scene.getTrainCameras().copy()
                    camlist = sampling_cameras(my_viewpoint_stack)

                    # The multiview consistent densification of fastgs
                    importance_score, pruning_score = compute_gaussian_score_fastgs(
                        camlist, gaussians, pipe, bg, opt, DENSIFY=True, rasterizer=rasterizer,
                    )
                    gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold, 
                                                min_opacity = 0.005, 
                                                extent = scene.cameras_extent, 
                                                radii=radii,
                                                args = opt,
                                                importance_score = importance_score,
                                                pruning_score = pruning_score)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # The multiview consistent pruning of fastgs. We do it every 3k iterations after 15k
            # In this stage, the model converge basically. So we can prune more aggressively without degrading rendering quality.
            # You can check the rendering results of 20K iterations in arxiv version (https://arxiv.org/abs/2511.04283), the rendering quality is already very good.
            if (iteration % 3000 == 0 and 15000 < iteration < 27000) or iteration == final_prune:
                my_viewpoint_stack = scene.getTrainCameras().copy()
                camlist = sampling_cameras(my_viewpoint_stack)

                _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, rasterizer=rasterizer)
                gaussians.final_prune_fastgs(min_opacity = 0.1, pruning_score = pruning_score)
        
            # Optimization step
            if iteration < fit_until:
                if opt.optimizer_type == "default":
                    if rasterizer is not None and iteration > 15000 and iteration % (32 if iteration <= 20000 else 64) == 0:
                        rasterizer.commit_geometry_gradients(gaussians)
                    gaussians.optimizer_step(iteration)
                elif opt.optimizer_type == "sparse_adam":
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)

    if fit_until != opt.iterations and opt.iterations in saving_iterations:
        print(f"\n[ITER {fit_until}] Saving final Gaussians")
        scene.save(opt.iterations)
    torch.cuda.synchronize()
    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {time.perf_counter() - start_time}")
    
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
        from lpipsPyTorch import lpips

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
