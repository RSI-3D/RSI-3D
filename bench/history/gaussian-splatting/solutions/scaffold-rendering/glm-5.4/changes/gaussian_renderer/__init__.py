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
import os
import sys
import torch
from einops import repeat

# Prefer the rasterizer built from this submission over a preinstalled copy.
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RASTERIZER_ROOT = os.path.join(_PACKAGE_ROOT, "submodules", "diff-gaussian-rasterization")
if os.path.isdir(_RASTERIZER_ROOT) and _RASTERIZER_ROOT not in sys.path:
    sys.path.insert(0, _RASTERIZER_ROOT)

import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer, _C
from scene.gaussian_model import GaussianModel

def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False):
    ## view frustum filtering for acceleration    
    eval_base = None
    if visible_mask is None:
        feat = pc._anchor_feat
        anchor = pc.get_anchor
        grid_offsets = pc._offset
        grid_scaling = pc.get_scaling
        if not is_training:
            # These tensors depend only on the fixed model, not on the camera.
            # Build them once (normally during warm-up) rather than for every
            # view.  The combined layout below is grid scaling, anchor, offset.
            eval_base = getattr(pc, "_eval_render_base", None)
            if eval_base is None:
                concatenated = torch.cat([grid_scaling, anchor], dim=-1)
                concatenated_repeated = repeat(
                    concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets
                )
                eval_base = torch.cat(
                    [concatenated_repeated, grid_offsets.view(-1, 3)], dim=-1
                )
                pc._eval_render_base = eval_base
    else:
        feat = pc._anchor_feat[visible_mask]
        anchor = pc.get_anchor[visible_mask]
        grid_offsets = pc._offset[visible_mask]
        grid_scaling = pc.get_scaling[visible_mask]

    ## get view properties for anchor
    ob_view = anchor - viewpoint_camera.camera_center
    # dist
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    # view
    ob_view = ob_view / ob_dist

    ## view-adaptive feature
    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1) # [n, 1, 3]

        ## multi-resolution feat
        feat = feat.unsqueeze(dim=-1)
        feat = feat[:,::4, :1].repeat([1,4,1])*bank_weight[:,:,:1] + \
            feat[:,::2, :1].repeat([1,2,1])*bank_weight[:,:,1:2] + \
            feat[:,::1, :1]*bank_weight[:,:,2:]
        feat = feat.squeeze(dim=-1) # [n, c]


    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1) # [N, c+3+1]
    needs_wodist = not (pc.add_opacity_dist and pc.add_color_dist and pc.add_cov_dist)
    if needs_wodist:
        cat_local_view_wodist = torch.cat([feat, ob_view], dim=1) # [N, c+3]
    if pc.appearance_dim > 0:
        camera_indicies = torch.full(
            (anchor.shape[0],), viewpoint_camera.uid, dtype=torch.long, device=ob_dist.device
        )
        # camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * 10
        appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view) # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    if is_training:
        mask = (neural_opacity > 0.0)
    else:
        # Values below the rasterizer's 1/255 alpha cutoff cannot contribute
        # to any pixel because exp(power) <= 1. Keep the training mask exact.
        mask = (neural_opacity >= (1.0 / 255.0))
    mask = mask.view(-1)

    # get offset's color
    if pc.appearance_dim > 0:
        if pc.add_color_dist:
            color = pc.get_color_mlp(torch.cat([cat_local_view, appearance], dim=1))
        else:
            color = pc.get_color_mlp(torch.cat([cat_local_view_wodist, appearance], dim=1))
    else:
        if pc.add_color_dist:
            color = pc.get_color_mlp(cat_local_view)
        else:
            color = pc.get_color_mlp(cat_local_view_wodist)
    color = color.reshape([anchor.shape[0]*pc.n_offsets, 3])# [mask]

    # get offset's cov
    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0]*pc.n_offsets, 7]) # [mask]
    
    # offsets
    # combine for parallel masking
    if eval_base is not None:
        concatenated_all = torch.cat(
            [eval_base, color, scale_rot, neural_opacity], dim=-1
        )
        masked = concatenated_all[mask]
        scaling_repeat, repeat_anchor, offsets, color, scale_rot, opacity = masked.split(
            [6, 3, 3, 3, 7, 1], dim=-1
        )
    else:
        offsets = grid_offsets.view([-1, 3]) # [mask]
        concatenated = torch.cat([grid_scaling, anchor], dim=-1)
        concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
        # Gathering opacity together with the other per-Gaussian properties avoids
        # a second boolean-indexing launch and temporary allocation.
        concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets, neural_opacity], dim=-1)
        masked = concatenated_all[mask]
        scaling_repeat, repeat_anchor, color, scale_rot, offsets, opacity = masked.split([6, 3, 3, 7, 3, 1], dim=-1)
    
    # post-process cov
    scaling = scaling_repeat[:,3:] * torch.sigmoid(scale_rot[:,:3]) # * (1+torch.sigmoid(repeat_dist))
    rot = pc.rotation_activation(scale_rot[:,3:7])
    
    # post-process offsets to get centers for gaussians
    offsets = offsets * scaling_repeat[:,:3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = pc.get_color_mlp.training
        
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    

    if is_training:
        screenspace_points = torch.zeros_like(
            xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda"
        ) + 0
        if retain_grad:
            try:
                screenspace_points.retain_grad()
            except:
                pass
    else:
        # The direct evaluation entry point does not consume means2D.  Avoid
        # allocating and clearing a full per-Gaussian tensor for every view.
        screenspace_points = torch.Tensor([])


    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if is_training:
        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=1,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug
        )

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        
        # Rasterize visible Gaussians to image, obtain their radii (on screen). 
        rendered_image, radii = rasterizer(
            means3D = xyz,
            means2D = screenspace_points,
            shs = None,
            colors_precomp = color,
            opacities = opacity,
            scales = scaling,
            rotations = rot,
            cov3D_precomp = None)
    else:
        # The autograd wrapper only adds argument shuffling and saved-buffer
        # management in evaluation mode.  Call the same extension entry point
        # directly; all tensors and rasterization settings remain identical.
        empty = torch.Tensor([])
        _, rendered_image, radii, _, _, _ = _C.rasterize_gaussians(
            bg_color, xyz, color, opacity, scaling, rot, scaling_modifier, empty,
            viewpoint_camera.world_view_transform, viewpoint_camera.full_proj_transform,
            tanfovx, tanfovy, int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width), empty, 1,
            viewpoint_camera.camera_center, False, pipe.debug, False
        )
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    if is_training:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                "selection_mask": mask,
                "neural_opacity": neural_opacity,
                "scaling": scaling,
                }
    else:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                }


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    means3D = pc.get_anchor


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

    empty = torch.Tensor([])
    # The filter has no differentiable outputs.  Calling the extension
    # directly avoids constructing unused screen-space gradients and wrapper
    # objects on every view, in both training and evaluation.
    radii_pure = _C.rasterize_aussians_filter(
        means3D,
        scales[:, :3] if scales is not None else empty,
        rotations if rotations is not None else empty,
        scaling_modifier,
        cov3D_precomp if cov3D_precomp is not None else empty,
        viewpoint_camera.world_view_transform,
        viewpoint_camera.full_proj_transform,
        tanfovx,
        tanfovy,
        int(viewpoint_camera.image_height),
        int(viewpoint_camera.image_width),
        False,
        pipe.debug,
    )

    return radii_pure > 0
