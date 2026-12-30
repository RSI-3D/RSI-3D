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
import math
from . import native
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer

def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None, indexed_visibility=True, appearance=None, score=None, sample_pattern=0, manual_fit=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Only the shape is used by the autograd bridge.
    screenspace_points = torch.empty((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype,
                                     device=pc.get_xyz.device, requires_grad=torch.is_grad_enabled())

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map==None:
        metric_map=torch.empty(0, dtype=torch.int, device=pc.get_xyz.device)

    if (native.library and pc.get_xyz.numel() and not pipe.debug and not pipe.compute_cov3D_python
            and pc.opacity_activation is torch.sigmoid and not pipe.convert_SHs_python and override_color is None and scaling_modifier == 1.0):
        frame = native.Frame(viewpoint_camera.image_width, viewpoint_camera.image_height,
                             pc.get_xyz.shape[0], pc.active_sh_degree, pc.get_features_rest.shape[1],
                             tanfovx, tanfovy, mult, getattr(viewpoint_camera, "pixel_variance", 0.3),sample_pattern,.0015 if torch.is_grad_enabled() and score is None else .0001)
        if score is None and (not torch.is_grad_enabled() or getattr(pc,"fixed_view_batch",False)):
            stamp=(pc._scaling.data_ptr(),pc._rotation.data_ptr(),pc._scaling._version,pc._rotation._version,
                   getattr(pc,"geometry_updates",0),len(pc._xyz))
            if getattr(pc,"_covariance_stamp",None)!=stamp:
                pc._batch_covariance=pc._xyz.new_empty((len(pc._xyz),6))
                native.library.fit_covariances(len(pc._xyz),pc._scaling.data_ptr(),pc._rotation.data_ptr(),
                    pc._batch_covariance.data_ptr(),torch.cuda.current_stream().cuda_stream)
                pc._covariance_stamp=stamp
            frame.world_covariance=pc._batch_covariance
            frame.covariance=frame.world_covariance.data_ptr()
        if score is not None:
            frame.score=score
        if appearance is not None:
            frame.appearance = (viewpoint_camera.original_image.cuda().contiguous(), *appearance)
        if torch.is_grad_enabled() and getattr(pc, "accumulate_sh", False):
            if pc._features_rest.grad is None:
                pc._features_rest.grad = torch.zeros_like(pc._features_rest)
            frame.sh_grad = pc._features_rest.grad
        args=(screenspace_points, frame, bool(get_flag) or score is not None, pc.get_xyz,
            pc.get_features_dc, pc.get_features_rest, pc._opacity, pc._scaling, pc._rotation,bg_color,
            viewpoint_camera.world_view_transform.contiguous(),viewpoint_camera.full_proj_transform.contiguous(),
            viewpoint_camera.camera_center.contiguous(),metric_map.contiguous())
        tape=None
        if manual_fit:
            if not hasattr(pc,"_workspace"):
                pc._workspace=native.TrainingWorkspace()
            frame.workspace=pc._workspace
            frame.accumulate_batch=getattr(pc,"fixed_view_batch",False)
            tape=native.TrainingFrame()
            with torch.no_grad():
                image,radii,counts=native.Raster.forward(tape,*args)
            screenspace_points=tape
        elif not torch.is_grad_enabled():
            if not hasattr(pc,"_inference_workspace"):
                pc._inference_workspace=native.TrainingWorkspace()
            frame.workspace=pc._inference_workspace
            image,radii,counts=native.Raster.forward(native.TrainingFrame(),*args)
        else:
            image,radii,counts=native.Raster.apply(*args)
        visible = radii > 0
        return {"render": image, "viewspace_points": screenspace_points, "score_computed": score is not None,"score_mean":getattr(frame,"score_mean",None), "training_frame": tape,
                "visibility_filter": visible.nonzero() if indexed_visibility else visible,
                "radii": radii, "accum_metric_counts": counts}

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        mult = mult,
        prefiltered=False,
        debug=pipe.debug,
        get_flag=get_flag,
        metric_map = metric_map
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    dc = None
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            dc, shs = pc.get_features_dc, pc.get_features_rest
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii, accum_metric_counts = rasterizer(
        means3D = means3D,
        means2D = means2D,
        dc = dc,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : (radii > 0).nonzero() if indexed_visibility else (radii > 0),
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}