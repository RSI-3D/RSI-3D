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
from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from utils.cuda_ext import fastgs_ext


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets, quiet=False):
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
    viewpoint_indices = list(range(len(viewpoint_stack)))

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress", disable=quiet)
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background

    max_sh_rest_coeffs = (dataset.sh_degree + 1) ** 2 - 1
    saving_set = set(saving_iterations)
    use_fused_step = (
        opt.optimizer_type == "default"
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
    )
    late_start = max(15000, opt.densify_until_iter)
    has_mid_late_save = any(late_start < s < opt.iterations for s in saving_set)
    use_consensus_late = (
        use_fused_step
        and not websockets
        and debug_from < 0
        and not pipe.debug
        and gaussians.opacity_activation is torch.sigmoid
        and opt.iterations > late_start
        and not has_mid_late_save
    )
    early_end_iter = late_start if use_consensus_late else opt.iterations

    torch.cuda.synchronize()
    t_train_start = time.perf_counter()
    stream_ptr = torch.cuda.current_stream().cuda_stream
    bg_ptr = bg.data_ptr()
    train_step_raw = fastgs_ext.train_step_raw

    for iteration in range(first_iter, early_end_iter + 1):

        if websockets:
            if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(train_cams):
                cam = train_cams[network_gui_ws.curr_id]
                net_image = render_fastgs(cam, gaussians, pipe, background, opt.mult, 1.0)["render"]
                network_gui_ws.latest_width = cam.image_width
                network_gui_ws.latest_height = cam.image_height
                network_gui_ws.latest_result = net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

        if iteration <= 15000 or (iteration <= 20000 and iteration % 32 == 0) or (iteration % 64 == 0) or not use_fused_step:
            gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = train_cams.copy()
        rand_idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)

        if (iteration - 1) == debug_from:
            pipe.debug = True

        accum_stats = (iteration < opt.densify_until_iter)

        if use_fused_step and not pipe.debug and gaussians.opacity_activation is torch.sigmoid:
            train_step_raw(
                viewpoint_cam.image_width,
                viewpoint_cam.image_height,
                viewpoint_cam.tanfovx,
                viewpoint_cam.tanfovy,
                1.0,
                opt.mult,
                opt.lambda_dssim,
                1.0,
                gaussians.active_sh_degree,
                max_sh_rest_coeffs,
                gaussians._P,
                bg_ptr,
                viewpoint_cam._w2v_ptr,
                viewpoint_cam._proj_ptr,
                viewpoint_cam._center_ptr,
                viewpoint_cam._img_ptr,
                gaussians._xyz_ptr,
                gaussians._dc_ptr,
                gaussians._sh_ptr,
                gaussians._opac_ptr,
                gaussians._scale_ptr,
                gaussians._rot_ptr,
                gaussians._g_xyz_ptr,
                gaussians._g_dc_ptr,
                gaussians._g_sh_ptr,
                gaussians._g_opac_ptr,
                gaussians._g_scale_ptr,
                gaussians._g_rot_ptr,
                accum_stats,
                gaussians._mr_ptr,
                gaussians._ga_ptr,
                gaussians._gaa_ptr,
                gaussians._den_ptr,
                stream_ptr,
            )
            radii = None
            used_fused_this_iter = True
        else:
            render_pkg = render_fastgs(viewpoint_cam, gaussians, pipe, bg, opt.mult)
            image, viewspace_point_tensor, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )
            gt_image = viewpoint_cam.original_image
            Ll1 = l1_loss(image, gt_image)
            ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
            loss.backward()
            used_fused_this_iter = False

        with torch.no_grad():
            if not quiet:
                if iteration % 500 == 0:
                    progress_bar.update(500)
                if iteration == opt.iterations:
                    rem = opt.iterations % 500
                    if rem:
                        progress_bar.update(rem)
                    progress_bar.close()

            if iteration in saving_set:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if accum_stats:
                if not used_fused_this_iter:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                    )
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    my_viewpoint_stack = train_cams.copy()
                    camlist = sampling_cameras(my_viewpoint_stack)

                    importance_score, pruning_score = compute_gaussian_score_fastgs(
                        camlist, gaussians, pipe, bg, opt, DENSIFY=True
                    )
                    gaussians.densify_and_prune_fastgs(
                        max_screen_size=size_threshold,
                        min_opacity=0.005,
                        extent=scene.cameras_extent,
                        radii=radii,
                        args=opt,
                        importance_score=importance_score,
                        pruning_score=pruning_score,
                    )

                if iteration % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and iteration == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

            if iteration % 3000 == 0 and iteration > 15_000 and iteration < 30_000:
                my_viewpoint_stack = train_cams.copy()
                camlist = sampling_cameras(my_viewpoint_stack)

                _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                gaussians.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning_score)

            # Optimization step
            if iteration < opt.iterations:
                if opt.optimizer_type == "default":
                    gaussians.optimizer_step(iteration, stream_ptr=stream_ptr)
                elif opt.optimizer_type == "sparse_adam":
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)

    if use_consensus_late:
        late_span = opt.iterations - late_start
        scale_span = late_span / 15000.0
        # Pure B=32 & B=64 multi-view consensus (g_scale == 1.0 everywhere!)
        raw_stages = [
            (69, 32, 1.37, 1.35, True),
            (46, 32, 1.36, 1.35, False),
            (12, 64, 1.35, 1.33, True),
            (36, 64, 1.33, 1.28, True),
            (38, 64, 1.28, 1.20, True),
            (43, 64, 1.18, 0.96, False),
        ]
        stages = [
            (max(1, int(round(ns * scale_span))), b, ms, me, do_p and (late_start < 30000))
            for (ns, b, ms, me, do_p) in raw_stages
        ]
        base_lrs = list(gaussians._all_lrs)
        tot_travel = sum(ns * 0.5 * (ms + me) for ns, _, ms, me, _ in stages)
        cur_travel = 0.0
        gaussians.active_sh_degree = gaussians.max_sh_degree

        with torch.no_grad():
            for ns, b, ms, me, do_prune in stages:
                for s in range(ns):
                    for _ in range(b):
                        if not viewpoint_stack:
                            viewpoint_stack = train_cams.copy()
                        rand_idx = randint(0, len(viewpoint_stack) - 1)
                        viewpoint_cam = viewpoint_stack.pop(rand_idx)
                        train_step_raw(
                            viewpoint_cam.image_width,
                            viewpoint_cam.image_height,
                            viewpoint_cam.tanfovx,
                            viewpoint_cam.tanfovy,
                            1.0,
                            opt.mult,
                            opt.lambda_dssim,
                            1.0,
                            gaussians.active_sh_degree,
                            max_sh_rest_coeffs,
                            gaussians._P,
                            bg_ptr,
                            viewpoint_cam._w2v_ptr,
                            viewpoint_cam._proj_ptr,
                            viewpoint_cam._center_ptr,
                            viewpoint_cam._img_ptr,
                            gaussians._xyz_ptr,
                            gaussians._dc_ptr,
                            gaussians._sh_ptr,
                            gaussians._opac_ptr,
                            gaussians._scale_ptr,
                            gaussians._rot_ptr,
                            gaussians._g_xyz_ptr,
                            gaussians._g_dc_ptr,
                            gaussians._g_sh_ptr,
                            gaussians._g_opac_ptr,
                            gaussians._g_scale_ptr,
                            gaussians._g_rot_ptr,
                            False,
                            gaussians._mr_ptr,
                            gaussians._ga_ptr,
                            gaussians._gaa_ptr,
                            gaussians._den_ptr,
                            stream_ptr,
                        )
                    frac = s / max(1, ns - 1)
                    mult_lr = ms + (me - ms) * frac
                    cur_travel += mult_lr
                    virt_it = late_start + late_span * min(1.0, cur_travel / max(1e-6, tot_travel))
                    gaussians._all_lrs[0] = gaussians.xyz_scheduler_args(virt_it) * mult_lr
                    for k in range(1, 6):
                        gaussians._all_lrs[k] = base_lrs[k] * mult_lr
                    gaussians._fused_adam_step(True, True, stream_ptr=stream_ptr)

                if do_prune:
                    camlist = sampling_cameras(train_cams.copy())
                    _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                    gaussians.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning_score)

            if not quiet:
                progress_bar.update(late_span)
                progress_bar.close()

            if opt.iterations in saving_set:
                print("\n[ITER {}] Saving Gaussians".format(opt.iterations))
                scene.save(opt.iterations)

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t_train_start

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

    return None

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
        args.websockets,
        args.quiet
    )

    # All done
    print("\nTraining complete.")
