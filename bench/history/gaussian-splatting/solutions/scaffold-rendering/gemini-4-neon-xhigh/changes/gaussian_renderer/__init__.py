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

import math
import torch
from einops import repeat
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from . import _fast_scaffold

_SCENE_CACHE = {}


def _tver(t: torch.Tensor):
    return -1 if t.is_inference() else t._version


def _extract_mlp_2layer(mlp, expected_in, expected_hid, expected_out):
    params = dict(mlp.named_parameters())
    req = ("0.weight", "0.bias", "2.weight", "2.bias")
    if not all(k in params for k in req) or len(params) != 4:
        return None
    w1, b1, w2, b2 = params["0.weight"], params["0.bias"], params["2.weight"], params["2.bias"]
    if (
        tuple(w1.shape) != (expected_hid, expected_in)
        or tuple(b1.shape) != (expected_hid,)
        or tuple(w2.shape) != (expected_out, expected_hid)
        or tuple(b2.shape) != (expected_out,)
    ):
        return None
    return w1.detach(), b1.detach(), w2.detach(), b2.detach()


def _get_scene_cache(pc: GaussianModel):
    anchor = pc.get_anchor
    feat = pc._anchor_feat
    offset = pc._offset
    raw_scaling = pc._scaling
    raw_rotation = pc._rotation

    key = (
        id(pc),
        anchor.data_ptr(), _tver(anchor),
        feat.data_ptr(), _tver(feat),
        offset.data_ptr(), _tver(offset),
        raw_scaling.data_ptr(), _tver(raw_scaling),
        raw_rotation.data_ptr(), _tver(raw_rotation),
    )
    entry = _SCENE_CACHE.get(key)
    if entry is not None:
        return entry

    _SCENE_CACHE.clear()

    if (
        pc.use_feat_bank
        or pc.appearance_dim != 0
        or pc.n_offsets != 10
        or anchor.dtype != torch.float32
        or feat.dtype != torch.float32
        or feat.ndim != 2
        or feat.shape[1] != 32
        or raw_scaling.shape[1] != 6
        or anchor.shape[0] > 3_500_000
    ):
        _SCENE_CACHE[key] = None
        return None

    in_op = 35 + (1 if pc.add_opacity_dist else 0)
    in_col = 35 + (1 if pc.add_color_dist else 0)
    in_cov = 35 + (1 if pc.add_cov_dist else 0)

    op_p = _extract_mlp_2layer(pc.get_opacity_mlp, in_op, 32, 10)
    col_p = _extract_mlp_2layer(pc.get_color_mlp, in_col, 32, 30)
    cov_p = _extract_mlp_2layer(pc.get_cov_mlp, in_cov, 32, 70)
    if op_p is None or col_p is None or cov_p is None:
        _SCENE_CACHE[key] = None
        return None

    with torch.no_grad():
        anchor_c = anchor.detach().contiguous()
        feat_c = feat.detach().contiguous()
        scaling_all = pc.get_scaling.detach()
        scale_pos = scaling_all[:, :3].contiguous()
        scale_base = scaling_all[:, 3:6].contiguous()
        rot_norm = pc.get_rotation.detach().contiguous()

        anchor_cov3d = _fast_scaffold.compute_anchor_cov3d(scale_pos, rot_norm)
        static_xyz = (anchor_c.unsqueeze(1) + offset.detach() * scale_pos.unsqueeze(1)).contiguous()

        w1_op, b1_op, w2_op, b2_op = op_p
        w1_col, b1_col, w2_col, b2_col = col_p
        w1_cov, b1_cov, w2_cov, b2_cov = cov_p

        s_op = torch.addmm(b1_op, feat_c, w1_op[:, :32].t()).half().contiguous()
        s_col = torch.addmm(b1_col, feat_c, w1_col[:, :32].t()).half().contiguous()
        s_cov = torch.addmm(b1_cov, feat_c, w1_cov[:, :32].t()).half().contiguous()

        _fast_scaffold.set_mlp_weights(
            w1_op[:, 32:], w1_col[:, 32:], w1_cov[:, 32:],
            w2_op, b2_op,
            w2_col, b2_col,
            w2_cov, b2_cov,
            bool(pc.add_opacity_dist),
            bool(pc.add_color_dist),
            bool(pc.add_cov_dist),
        )

        entry = {
            "anchor": anchor_c,
            "anchor_cov3d": anchor_cov3d,
            "static_xyz": static_xyz,
            "scale_base": scale_base,
            "s_op": s_op,
            "s_col": s_col,
            "s_cov": s_cov,
        }
        _SCENE_CACHE[key] = entry
        return entry


def generate_neural_gaussians(viewpoint_camera, pc: GaussianModel, visible_mask=None, is_training=False):
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device)

    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]

    ob_view = anchor - viewpoint_camera.camera_center
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    ob_view = ob_view / ob_dist

    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)
        feat = feat.unsqueeze(dim=-1)
        feat = feat[:, ::4, :1].repeat([1, 4, 1]) * bank_weight[:, :, :1] + \
               feat[:, ::2, :1].repeat([1, 2, 1]) * bank_weight[:, :, 1:2] + \
               feat[:, ::1, :1] * bank_weight[:, :, 2:]
        feat = feat.squeeze(dim=-1)

    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        appearance = pc.get_appearance(camera_indicies)

    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view)
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity > 0.0).view(-1)
    opacity = neural_opacity[mask]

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
    color = color.reshape([anchor.shape[0] * pc.n_offsets, 3])

    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0] * pc.n_offsets, 7])

    offsets = grid_offsets.view([-1, 3])
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
    concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)
    masked = concatenated_all[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)

    scaling = scaling_repeat[:, 3:] * torch.sigmoid(scale_rot[:, :3])
    rot = pc.rotation_activation(scale_rot[:, 3:7])
    offsets = offsets * scaling_repeat[:, :3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, visible_mask=None, retain_grad=False):
    is_training = pc.get_color_mlp.training

    if (not is_training) and (not pipe.compute_cov3D_python) and (not pipe.debug) and (not retain_grad):
        cache = _get_scene_cache(pc)
        if cache is not None:
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            rendered_image, _ = _fast_scaffold.fused_scaffold_render_v2(
                cache["anchor"],
                cache["static_xyz"],
                cache["scale_base"],
                cache["s_op"],
                cache["s_col"],
                cache["s_cov"],
                visible_mask,
                bg_color,
                viewpoint_camera.camera_center,
                viewpoint_camera.world_view_transform,
                viewpoint_camera.full_proj_transform,
                tanfovx,
                tanfovy,
                float(scaling_modifier),
                int(viewpoint_camera.image_height),
                int(viewpoint_camera.image_width),
                5,      # 16x16, 8 warps (8x4 exact octant mask), FP32 L2
                32,     # 32-bit sort key
                False,  # do_profile
            )
            return {
                "render": rendered_image,
                "viewspace_points": None,
                "visibility_filter": None,
                "radii": None,
            }

        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=False)
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        rendered_image, radii = _fast_scaffold.fast_rasterize_only(
            bg_color, xyz, color, opacity, scaling, rot,
            float(scaling_modifier),
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            tanfovx, tanfovy,
            int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width),
        )
        return {
            "render": rendered_image,
            "viewspace_points": None,
            "visibility_filter": radii > 0,
            "radii": radii,
        }

    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=True)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=False)

    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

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
        debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    rendered_image, radii = rasterizer(
        means3D=xyz,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=color,
        opacities=opacity,
        scales=scaling,
        rotations=rot,
        cov3D_precomp=None,
    )
    if is_training:
        return {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
            "selection_mask": mask,
            "neural_opacity": neural_opacity,
            "scaling": scaling,
        }
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }


def prefilter_voxel(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None):
    if (not pc.get_color_mlp.training) and (not pipe.compute_cov3D_python) and (not pipe.debug):
        cache = _get_scene_cache(pc)
        if cache is not None:
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            return _fast_scaffold.prefilter_anchors(
                cache["anchor"],
                cache["anchor_cov3d"],
                viewpoint_camera.world_view_transform,
                viewpoint_camera.full_proj_transform,
                tanfovx,
                tanfovy,
                float(scaling_modifier),
                int(viewpoint_camera.image_height),
                int(viewpoint_camera.image_width),
            )

    screenspace_points = torch.zeros_like(pc.get_anchor, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass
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
        debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means3D = pc.get_anchor
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    radii_pure = rasterizer.visible_filter(
        means3D=means3D,
        scales=scales[:, :3],
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )
    return radii_pure > 0
