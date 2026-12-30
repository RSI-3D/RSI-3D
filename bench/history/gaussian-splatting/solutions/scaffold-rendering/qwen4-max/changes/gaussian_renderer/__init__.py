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
from einops import repeat

import math
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

# Prefer the extension built from this checkout over any preinstalled copy.
_so = Path(__file__).resolve().parent.parent / "submodules" / "diff-gaussian-rasterization" / "diff_gaussian_rasterization" / "_C.so"
if _so.is_file():
    _loader = importlib.machinery.ExtensionFileLoader("diff_gaussian_rasterization._C", str(_so))
    _spec = importlib.util.spec_from_loader("diff_gaussian_rasterization._C", _loader)
    _C_local = importlib.util.module_from_spec(_spec)
    _loader.exec_module(_C_local)
    sys.modules["diff_gaussian_rasterization._C"] = _C_local
    import diff_gaussian_rasterization as _dgr
    _dgr._C = _C_local

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel

def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False):
    ## view frustum filtering for acceleration    
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device = pc.get_anchor.device)
    
    if visible_mask is None:
        feat = pc._anchor_feat
        anchor = pc.get_anchor
        visible_indices = None
    else:
        visible_indices = visible_mask.nonzero(as_tuple=True)[0]
        feat = pc._anchor_feat.index_select(0, visible_indices)
        anchor = pc.get_anchor.index_select(0, visible_indices)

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


    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1) # [N, c+3]
    if pc.add_opacity_dist or pc.add_color_dist or pc.add_cov_dist:
        cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1) # [N, c+3+1]
    else:
        cat_local_view = None
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view_wodist[:,0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        # camera_indicies = torch.ones_like(cat_local_view_wodist[:,0], dtype=torch.long, device=ob_dist.device) * 10
        appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view) # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity >= 1.0 / 255.0)
    mask = mask.view(-1)

    # One nonzero compaction; all subsequent gathers use the compacted indices.
    active_indices = mask.nonzero(as_tuple=True)[0]
    anchor_indices = torch.div(active_indices, pc.n_offsets, rounding_mode="floor")
    opacity = neural_opacity.index_select(0, active_indices)

    if pc.appearance_dim == 0 and not pc.add_color_dist and not pc.add_cov_dist:
        color = pc.get_color_mlp(cat_local_view_wodist).reshape(-1, 3).index_select(0, active_indices)
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist).reshape(-1, 7).index_select(0, active_indices)
    else:
        anchor_mask = mask.view(-1, pc.n_offsets).any(dim=1)
        active_mask = mask.view(-1, pc.n_offsets)[anchor_mask].reshape(-1)
        if pc.appearance_dim > 0:
            appearance = appearance[anchor_mask]
            if pc.add_color_dist:
                color = pc.get_color_mlp(torch.cat([cat_local_view[anchor_mask], appearance], dim=1))
            else:
                color = pc.get_color_mlp(torch.cat([cat_local_view_wodist[anchor_mask], appearance], dim=1))
        else:
            if pc.add_color_dist:
                color = pc.get_color_mlp(cat_local_view[anchor_mask])
            else:
                color = pc.get_color_mlp(cat_local_view_wodist[anchor_mask])
        color = color.reshape(-1, 3)[active_mask]
        if pc.add_cov_dist:
            scale_rot = pc.get_cov_mlp(cat_local_view[anchor_mask])
        else:
            scale_rot = pc.get_cov_mlp(cat_local_view_wodist[anchor_mask])
        scale_rot = scale_rot.reshape(-1, 7)[active_mask]

    if visible_indices is None:
        orig_anchor = anchor_indices
    else:
        orig_anchor = visible_indices.index_select(0, anchor_indices)
    offset_local = active_indices - anchor_indices * pc.n_offsets
    global_offset_idx = orig_anchor * pc.n_offsets + offset_local
    scaling_repeat = pc.get_scaling.index_select(0, orig_anchor)
    repeat_anchor = anchor.index_select(0, anchor_indices)
    offsets = pc._offset.view(-1, 3).index_select(0, global_offset_idx)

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
    if not pc.get_color_mlp.training:
        with torch.no_grad():
            return _render_impl(viewpoint_camera, pc, pipe, bg_color, scaling_modifier, visible_mask, retain_grad)
    return _render_impl(viewpoint_camera, pc, pipe, bg_color, scaling_modifier, visible_mask, retain_grad)


def _render_impl(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = pc.get_color_mlp.training
        
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if not is_training:
        from diff_gaussian_rasterization import _C
        empty = torch.empty(0, device=xyz.device)
        _raster_fn = getattr(_C, "rasterize_gaussians_inference", _C.rasterize_gaussians)
        _, rendered_image, radii, _, _, _ = _raster_fn(
            bg_color, xyz, color, opacity, scaling, rot, scaling_modifier,
            empty, viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform, tanfovx, tanfovy,
            int(viewpoint_camera.image_height), int(viewpoint_camera.image_width),
            empty, 1, viewpoint_camera.camera_center, False, pipe.debug)
        return {"render": rendered_image,
                "viewspace_points": xyz.new_empty((0, 3)),
                "visibility_filter": radii > 0,
                "radii": radii}

    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass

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
    rendered_image, radii = rasterizer(
        means3D=xyz, means2D=screenspace_points, shs=None,
        colors_precomp=color, opacities=opacity, scales=scaling,
        rotations=rot, cov3D_precomp=None)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
            "selection_mask": mask,
            "neural_opacity": neural_opacity,
            "scaling": scaling}


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    with torch.no_grad():
        from diff_gaussian_rasterization import _C
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        empty = torch.empty(0, device=pc.get_anchor.device)
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
            scales = empty
            rotations = empty
        else:
            cov3D_precomp = empty
            scales = pc.get_scaling[:, :3]
            rotations = pc.get_rotation
        radii_pure = _C.rasterize_aussians_filter(
            pc.get_anchor, scales, rotations, scaling_modifier, cov3D_precomp,
            viewpoint_camera.world_view_transform, viewpoint_camera.full_proj_transform,
            tanfovx, tanfovy, int(viewpoint_camera.image_height), int(viewpoint_camera.image_width),
            False, pipe.debug)
        return radii_pure > 0
