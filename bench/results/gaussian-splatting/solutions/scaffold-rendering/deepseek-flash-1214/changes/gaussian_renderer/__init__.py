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
from torch.nn import functional as F
from einops import repeat

import math
from .rasterizer import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel

def _mlp_parts(module):
    children = list(module.children())
    linears = [child for child in children if hasattr(child, "weight")]
    if len(linears) != 2:
        raise RuntimeError("Expected a two-layer inference MLP")
    return linears[0], children[1], linears[1], children[-1]

def _activation(module, x):
    name = getattr(module, "original_name", None) or module.__class__.__name__
    if "Tanh" in name:
        return torch.tanh(x)
    if "Sigmoid" in name:
        return torch.sigmoid(x)
    if "LeakyReLU" in name:
        return F.leaky_relu(x)
    if "SiLU" in name:
        return F.silu(x)
    if "ReLU" in name:
        return F.relu(x)
    return x

def _inference_cache(pc):
    cache = getattr(pc, "_rsi_inference_cache", None)
    if cache is not None:
        return cache

    opacity0, opacity1, opacity2, opacity_a = _mlp_parts(pc.get_opacity_mlp)
    color0, color1, color2, color_a = _mlp_parts(pc.get_color_mlp)
    cov0, cov1, cov2, cov_a = _mlp_parts(pc.get_cov_mlp)

    feat = pc._anchor_feat
    anchor = pc.get_anchor
    grid_scaling = pc.get_scaling
    offsets = pc._offset
    feat_dim = feat.shape[1]
    n_offsets = pc.n_offsets

    xyz_all = (anchor[:, None, :] + offsets * grid_scaling[:, None, :3]).reshape(-1, 3).contiguous()
    if pc.use_feat_bank:
        static_opacity = static_color = static_cov = None
    else:
        static_opacity = F.linear(feat, opacity0.weight[:, :feat_dim])
        static_color = F.linear(feat, color0.weight[:, :feat_dim])
        static_cov = F.linear(feat, cov0.weight[:, :feat_dim])

    cache = {
        "xyz_all": xyz_all,
        "scale_upper": grid_scaling[:, 3:].contiguous(),
        "static_opacity": static_opacity.half().contiguous() if static_opacity is not None else None,
        "static_color": static_color.half().contiguous() if static_color is not None else None,
        "static_cov": static_cov.half().contiguous() if static_cov is not None else None,
        "opacity": (opacity0, opacity1, opacity2, opacity_a),
        "color": (color0, color1, color2, color_a),
        "cov": (cov0, cov1, cov2, cov_a),
        "half": {
            role: (
                linear0.weight.half().contiguous(),
                linear0.bias.half().contiguous(),
                linear1.weight.half().contiguous(),
                linear1.bias.half().contiguous(),
                hidden_act,
                output_act,
            )
            for role, (linear0, hidden_act, linear1, output_act) in (
                ("opacity", (opacity0, opacity1, opacity2, opacity_a)),
                ("color", (color0, color1, color2, color_a)),
                ("cov", (cov0, cov1, cov2, cov_a)),
            )
        },
        "feat_dim": feat_dim,
        "n_offsets": n_offsets,
    }
    setattr(pc, "_rsi_inference_cache", cache)
    return cache

def _fast_hidden(cache, role, visible_indices, view_features_half, appearance_proj, add_dist):
    weight0, bias0, _, _, hidden_act, _ = cache["half"][role]
    feat_dim = cache["feat_dim"]
    view_dim = 4 if add_dist else 3
    w0_view = weight0[:, feat_dim:feat_dim + view_dim]
    z = cache["static_" + role].index_select(0, visible_indices)
    z = z + F.linear(view_features_half[:, :view_dim], w0_view)
    if appearance_proj is not None and role == "color":
        app_w = weight0[:, feat_dim + view_dim:]
        z = z + appearance_proj.half() @ app_w.T
    z = z + bias0
    return _activation(hidden_act, z)

def _fast_mlp_output(cache, role, hidden):
    _, _, weight1, bias1, _, output_act = cache["half"][role]
    return _activation(output_act, F.linear(hidden, weight1, bias1))

def _generate_fast_inference(viewpoint_camera, pc, visible_mask):
    cache = _inference_cache(pc)
    anchor = pc.get_anchor
    if visible_mask is None:
        visible_mask = torch.ones(anchor.shape[0], dtype=torch.bool, device=anchor.device)
    visible_indices = visible_mask.nonzero(as_tuple=True)[0]

    anchor_view = anchor.index_select(0, visible_indices)
    ob_view = anchor_view - viewpoint_camera.camera_center
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    ob_view = ob_view / ob_dist

    if pc.use_feat_bank:
        feat = pc._anchor_feat.index_select(0, visible_indices)
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)
        feat = feat.unsqueeze(dim=-1)
        feat = feat[:, ::4, :1].repeat([1, 4, 1]) * bank_weight[:, :, :1] + \
            feat[:, ::2, :1].repeat([1, 2, 1]) * bank_weight[:, :, 1:2] + \
            feat[:, ::1, :1] * bank_weight[:, :, 2:]
        feat = feat.squeeze(dim=-1)
        view_features = torch.cat([feat, ob_view, ob_dist], dim=1)
        view_features_wo_dist = view_features[:, :-1]
        neural_opacity = pc.get_opacity_mlp(
            view_features if pc.add_opacity_dist else view_features_wo_dist)
        if pc.appearance_dim > 0:
            camera_indices = torch.ones_like(feat[:, 0], dtype=torch.long) * viewpoint_camera.uid
            appearance = pc.get_appearance(camera_indices)
        else:
            appearance = None
        if appearance is not None:
            color_input = torch.cat([
                view_features if pc.add_color_dist else view_features_wo_dist,
                appearance,
            ], dim=1)
        else:
            color_input = view_features if pc.add_color_dist else view_features_wo_dist
        color_all = pc.get_color_mlp(color_input)
        scale_rot_all = pc.get_cov_mlp(
            view_features if pc.add_cov_dist else view_features_wo_dist)
    else:
        if pc.appearance_dim > 0:
            camera_index = torch.full((1,), viewpoint_camera.uid, dtype=torch.long, device=anchor.device)
            appearance_proj = pc.get_appearance(camera_index)
        else:
            appearance_proj = None
        needs_dist = pc.add_opacity_dist or pc.add_color_dist or pc.add_cov_dist
        view_features_half = (
            torch.cat([ob_view, ob_dist], dim=1).half() if needs_dist else ob_view.half()
        )
        hidden_opacity = _fast_hidden(
            cache, "opacity", visible_indices, view_features_half, None, pc.add_opacity_dist)
        neural_opacity = _fast_mlp_output(cache, "opacity", hidden_opacity)
        hidden_color = _fast_hidden(
            cache, "color", visible_indices, view_features_half, appearance_proj, pc.add_color_dist)
        color_all = _fast_mlp_output(cache, "color", hidden_color)
        hidden_cov = _fast_hidden(
            cache, "cov", visible_indices, view_features_half, None, pc.add_cov_dist)
        scale_rot_all = _fast_mlp_output(cache, "cov", hidden_cov)

    n_offsets = cache["n_offsets"]
    flat_opacity = neural_opacity.reshape(-1)
    mask = flat_opacity > 0.0
    active_rows = mask.nonzero(as_tuple=True)[0]

    color_all = color_all.reshape(-1, 3)
    scale_rot_all = scale_rot_all.reshape(-1, 7)
    color = color_all.index_select(0, active_rows).float()
    opacity = flat_opacity.index_select(0, active_rows).float().unsqueeze(1)
    scale_rot = scale_rot_all.index_select(0, active_rows).float()

    anchor_indices = visible_indices.index_select(
        0, active_rows.div(n_offsets, rounding_mode="floor"))
    full_rows = anchor_indices * n_offsets + active_rows % n_offsets
    xyz = cache["xyz_all"].index_select(0, full_rows)

    scaling = cache["scale_upper"].index_select(0, anchor_indices) * torch.sigmoid(scale_rot[:, :3])
    rot = pc.rotation_activation(scale_rot[:, 3:7])
    return xyz, color, opacity, scaling, rot

def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False):
    if not is_training and not torch.is_grad_enabled():
        return _generate_fast_inference(viewpoint_camera, pc, visible_mask)

    ## view frustum filtering for acceleration    
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device = pc.get_anchor.device)
    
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
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1) # [N, c+3]
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        # camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * 10
        appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view) # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity>0.0)
    mask = mask.view(-1)

    # select opacity 
    opacity = neural_opacity[mask]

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
    offsets = grid_offsets.view([-1, 3]) # [mask]
    
    # combine for parallel masking
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
    concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)
    masked = concatenated_all[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
    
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
    

    # Screen-space gradient buffers are only needed by the differentiable path.
    if is_training or retain_grad or torch.is_grad_enabled():
        screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
        if retain_grad:
            try:
                screenspace_points.retain_grad()
            except:
                pass
    else:
        screenspace_points = None


    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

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
                "visibility_filter": None,
                "radii": radii,
                }


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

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

    radii_pure = rasterizer.visible_filter(means3D = means3D,
        scales = scales[:,:3],
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return radii_pure > 0
