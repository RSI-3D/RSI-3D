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
import os, random, time, math
from random import randint
from utils.photometric import backward_image_loss
from utils import optimizer as fit_optimizer
from utils.stereo import add_stereo_points
from fused_ssim import fused_ssim as fast_ssim
from gaussian_renderer import render_fastgs
from gaussian_renderer.appearance import refit_appearance
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.camera_utils import mip_view, TrainingViews
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras, TrainingScores


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    # The fitting manifest contains only the prescribed training views.
    dataset.eval = False
    scene = Scene(dataset, gaussians)
    opt.densification_interval = max(1, round(0.6 * opt.densification_interval))
    opt.position_lr_init *= 1.18
    opt.scaling_lr *= 1.15
    opt.rotation_lr *= 1.15
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = scene.getTrainCameras().copy()
    views = getattr(viewpoint_stack[0], "_first_sampler", None) or TrainingViews(viewpoint_stack)
    scores=TrainingScores()
    fit_steps = 0
    early_fraction=.5
    coverage_sum=background.new_zeros(())
    coverage_samples=0
    support_ema=None
    coverage_history=[]
    train_start = time.perf_counter()
    print("Training views {}, iterations {}, densify {} to {} every {}, image {}x{}".format(
        len(viewpoint_stack), opt.iterations, opt.densify_from_iter, opt.densify_until_iter,
        opt.densification_interval, viewpoint_stack[0].image_width, viewpoint_stack[0].image_height))
    if websockets:
        from gaussian_renderer import network_gui_ws
    progress_bar = tqdm(total=opt.iterations, initial=first_iter, desc="Training progress")
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background

    for iteration in range(first_iter, opt.iterations + 1):

        refining = iteration > opt.densify_until_iter
        gaussians.fixed_view_batch=refining
        if refining:
            if iteration<=21000:
                take_view=iteration%16 in (0,5,10)
            else:
                take_view=iteration%32 in (0,8,16,24) or iteration%64==12
        else:
            take_view=int(iteration*early_fraction)!=int((iteration-1)*early_fraction)
            take_view |= (iteration%opt.densification_interval==0 or iteration%opt.opacity_reset_interval==0
                          or iteration in (300,900,4200,5100,7500,8700,11700,13500,15000))
        if not take_view and iteration not in saving_iterations:
            continue
        fit_steps += 1

        if websockets:
            if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(scene.getTrainCameras()):
                cam = scene.getTrainCameras()[network_gui_ws.curr_id]
                net_image = render_fastgs(cam, gaussians, pipe, background, opt.mult, 1.0)["render"]
                network_gui_ws.latest_width = cam.image_width
                network_gui_ws.latest_height = cam.image_height
                network_gui_ws.latest_result = net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

        
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration in (900, 4200, 15000):
            gaussians.enable_degree({900:1,4200:2,15000:3}[iteration])

        if iteration == 300:
            with torch.no_grad():
                add_stereo_points(scene, viewpoint_stack, gaussians, pipe, bg, opt.mult, dataset.source_path)
        if iteration in (5100,8700,11700,15000):
            from utils.merge import merge_surface_splats
            extra=iteration in (5100,11700)
            mass=refit_appearance(gaussians,viewpoint_stack[::5 if extra else 3],pipe,bg,opt.mult,sweeps=1)
            merge_surface_splats(gaussians,mass,2 if iteration==15000 else 1,2.0 if extra else 3.2)
        if iteration in (7500, 13500):
            refit_appearance(gaussians, viewpoint_stack[::3], pipe, bg, opt.mult, sweeps=1)

        # Pick a random Camera
        viewpoint_cam = views.next()
        if ((iteration<=3000 and fit_steps%5!=0)
            or (3000<iteration<=7500 and fit_steps%3==0)
            or (refining and fit_steps%4==0)):
            viewpoint_cam=mip_view(viewpoint_cam)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        pattern=0
        if hasattr(viewpoint_cam,"uid") and iteration>3000 and fit_steps%3!=0:
            pattern=1+(fit_steps%2)
        collect=(not refining and iteration>=opt.densify_from_iter-opt.densification_interval
                 and hasattr(viewpoint_cam,"uid") and scores.sample(gaussians))
        online=(viewpoint_cam.original_image.cuda(),opt.loss_thresh) if collect else None
        render_pkg=render_fastgs(viewpoint_cam,gaussians,pipe,bg,opt.mult,indexed_visibility=False,sample_pattern=pattern,score=online,
                manual_fit=opt.optimizer_type=="default" and fit_optimizer.lib is not None)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if collect:
            scores.observe(render_pkg["accum_metric_counts"],render_pkg.get("score_mean"))
        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        report = iteration % 500 == 0 or iteration == opt.iterations
        loss = backward_image_loss(image, gt_image, opt.lambda_dssim, fit_steps, report, render_pkg.get("training_frame"))

        with torch.no_grad():
            if report:
                progress_bar.set_postfix(loss=f"{loss.item():.6f}", points=len(radii))
                progress_bar.update(iteration - progress_bar.n)
            if iteration == opt.iterations:
                progress_bar.close()

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                if iteration == opt.iterations:
                    refit_appearance(gaussians, scene.getTrainCameras(), pipe, bg, opt.mult)
                scene.save(iteration)
            
            
            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                if fit_optimizer.lib:
                    fit_optimizer.accumulate_stats(gaussians, viewspace_point_tensor, radii)
                else:
                    torch.maximum(gaussians.max_radii2D, radii, out=gaussians.max_radii2D)
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if fit_steps%7==0:
                    coverage_sum.add_((viewspace_point_tensor.grad[:,2]!=0).float().mean())
                    coverage_samples+=1
                if iteration%opt.densification_interval==0 and coverage_samples:
                    support=coverage_sum.item()/coverage_samples
                    support_ema=support if support_ema is None else .65*support_ema+.35*support
                    if iteration>=3000:
                        # Keep a typical splat supported by enough distinct camera observations.
                        early_fraction=min(.52,max(.32,.40*math.sqrt(.24/max(.04,support_ema))))
                    coverage_history.append((round(support,3),round(early_fraction,3)))
                    coverage_samples=0
                    coverage_sum.zero_()

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    my_viewpoint_stack = scene.getTrainCameras().copy()
                    camlist = sampling_cameras(my_viewpoint_stack)

                    # The multiview consistent densification of fastgs
                    rolling=scores.result(gaussians)
                    if rolling is None:
                        rolling=compute_gaussian_score_fastgs(camlist,gaussians,pipe,bg,opt,DENSIFY=True)
                    importance_score,pruning_score=rolling
                    scores=TrainingScores()                    
                    gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold, 
                                                min_opacity = 0.005, 
                                                extent = scene.cameras_extent, 
                                                radii=radii,
                                                args = opt,
                                                importance_score = importance_score,
                                                pruning_score = pruning_score)
                    if iteration // opt.densification_interval in (2, 5, 10, 18):
                        add_stereo_points(scene, camlist, gaussians, pipe, bg, opt.mult, dataset.source_path)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # The multiview consistent pruning of fastgs. We do it every 3k iterations after 15k
            # In this stage, the model converge basically. So we can prune more aggressively without degrading rendering quality.
            # You can check the rendering results of 20K iterations in arxiv version (https://arxiv.org/abs/2511.04283), the rendering quality is already very good.
            if iteration % 3000 == 0 and iteration > 15_000 and iteration < 30_000:
                my_viewpoint_stack = scene.getTrainCameras().copy()
                camlist = sampling_cameras(my_viewpoint_stack)

                _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)                    
                gaussians.final_prune_fastgs(min_opacity = 0.085, pruning_score = pruning_score)
        
            # Optimization step
            if iteration < opt.iterations:
                if opt.optimizer_type == "default":
                    gaussians.optimizer_step(iteration, refining, opt,fit_steps=fit_steps)
                elif opt.optimizer_type == "sparse_adam":
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)

    print(f"Gaussian number: {gaussians._xyz.shape[0]}, image {viewpoint_cam.image_width}x{viewpoint_cam.image_height}, configuration {vars(opt)}")
    print("Coverage and sampling fraction by block",coverage_history[::5],"fitted views",fit_steps)
    print(f"Training time: {time.perf_counter() - train_start}")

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
    from lpipsPyTorch import lpips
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
