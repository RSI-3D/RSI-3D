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
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from .native import AnchorFilter, NeuralModel, Rasterizer as InferenceRasterizer

def inference_geometry(pc):
    geometry = getattr(pc, "_render_geometry", None)
    if geometry is None:
        anchor = pc.get_anchor
        scaling = pc.get_scaling.contiguous()
        rotation = pc.get_rotation.contiguous()
        centers = (anchor[:, None, :] + pc._offset * scaling[:, None, :3]).contiguous()
        geometry = (scaling, scaling[:, :3].contiguous(), rotation, centers)
        pc._render_geometry = geometry
        print("Scaffold geometry", anchor.shape, pc.n_offsets, pc.appearance_dim, pc.use_feat_bank,
              "distance inputs", pc.add_opacity_dist, pc.add_cov_dist, pc.add_color_dist,
              "heads", [(name, tuple(t.shape)) for name, t in pc.get_color_mlp.named_parameters()], flush=True)
    return geometry


def inference_gaussians(camera, pc, visible_mask):
    anchor = pc.get_anchor
    scaling, _, _, centers = inference_geometry(pc)
    if visible_mask is None:
        indices = torch.arange(anchor.shape[0], device=anchor.device)
    else:
        indices = visible_mask.nonzero().flatten()
    positions = anchor.index_select(0, indices)
    direction = positions - camera.camera_center
    distance = direction.norm(dim=1, keepdim=True)
    direction = direction / distance
    feat = pc._anchor_feat.index_select(0, indices)
    if pc.use_feat_bank:
        bank = pc.get_featurebank_mlp(torch.cat([direction, distance], dim=1))
        feat = (feat[:, ::4].repeat(1, 4) * bank[:, :1] +
                feat[:, ::2].repeat(1, 2) * bank[:, 1:2] + feat * bank[:, 2:])
    features = torch.cat((feat, direction), dim=1)
    with_dist = torch.cat((features, distance), dim=1) if (
        pc.add_color_dist or pc.add_cov_dist or pc.add_opacity_dist) else features
    opacity = pc.get_opacity_mlp(with_dist if pc.add_opacity_dist else features).flatten()
    color_input = with_dist if pc.add_color_dist else features
    if pc.appearance_dim > 0:
        uid = torch.full((1,), camera.uid, dtype=torch.long, device=anchor.device)
        appearance = pc.get_appearance(uid).expand(features.shape[0], -1)
        color_input = torch.cat((color_input, appearance), dim=1)
    color = pc.get_color_mlp(color_input).reshape(-1, 3)
    cov = pc.get_cov_mlp(with_dist if pc.add_cov_dist else features).reshape(-1, 7)
    active = (opacity >= 1.0 / 255).nonzero().flatten()
    a = indices.index_select(0, active // pc.n_offsets)
    slot = active % pc.n_offsets
    cov = cov.index_select(0, active)
    return (centers[a, slot], color.index_select(0, active), opacity.index_select(0, active)[:, None],
            scaling[a, 3:] * torch.sigmoid(cov[:, :3]), pc.rotation_activation(cov[:, 3:7]))


def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False):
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

class InferenceResult(dict):
    """Materialize compact auxiliary outputs when a caller requests them."""
    def __init__(self, image, radii, visible=None):
        super().__init__(render=image, radii=None, viewspace_points=None, visibility_filter=None)
        self._all_radii = radii
        self._visible = visible

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if value is None:
            if key == "radii":
                radii = self._all_radii if self._visible is None else self._all_radii.view(-1,10)[self._visible].flatten()
                value = radii[radii >= 0]
            elif key == "visibility_filter":
                value = self["radii"] > 0
            elif key == "viewspace_points":
                value = self["render"].new_zeros((self["radii"].numel(), 3))
            self[key] = value
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        return ((key, self[key]) for key in self)

    def values(self):
        return (self[key] for key in self)


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = pc.get_color_mlp.training
        
    if not is_training and not torch.is_grad_enabled() and not pipe.debug:
        if not hasattr(pc, "_native_neural"):
            pc._native_neural = None
            if NeuralModel.supports(pc):
                scales, _, _, centers = inference_geometry(pc)
                pc._native_neural = NeuralModel(pc, centers, scales)
        if pc._native_neural is not None:
            image, radii = pc._native_neural.draw(pc, viewpoint_camera, bg_color,
                                                   scaling_modifier, visible_mask)
            return InferenceResult(image, radii, visible_mask)

    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    elif not torch.is_grad_enabled():
        xyz, color, opacity, scaling, rot = inference_gaussians(viewpoint_camera, pc, visible_mask)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    

    if not is_training and not torch.is_grad_enabled() and not pipe.debug:
        raster = getattr(pc, "_inference_raster", None)
        if raster is None:
            raster = pc._inference_raster = InferenceRasterizer(xyz.device)
        image, radii = raster.draw(viewpoint_camera, bg_color, scaling_modifier,
                                   xyz, color, opacity, scaling, rot)
        return {"render": image, "radii": radii, "visibility_filter": radii > 0,
                "viewspace_points": torch.zeros_like(xyz)}

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass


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
                "visibility_filter" : radii > 0,
                "radii": radii,
                }


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    if not pc.get_color_mlp.training and not torch.is_grad_enabled() and not pipe.compute_cov3D_python:
        if not hasattr(pc, "_inference_filter"):
            _, scales, rotations, _ = inference_geometry(pc)
            pc._inference_filter = AnchorFilter(pc.get_anchor, scales, rotations)
        return pc._inference_filter.visible(viewpoint_camera, scaling_modifier)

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
        if not pc.get_color_mlp.training and not torch.is_grad_enabled():
            _, scales, rotations, _ = inference_geometry(pc)
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    radii_pure = rasterizer.visible_filter(means3D = means3D,
        scales = scales[:,:3],
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return radii_pure > 0
