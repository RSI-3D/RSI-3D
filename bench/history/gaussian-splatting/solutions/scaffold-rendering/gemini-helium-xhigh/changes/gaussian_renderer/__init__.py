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
import ctypes
import math
import os
from pathlib import Path

import numpy as np
import torch
from einops import repeat

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel

_LIB = None
_LIB_TRIED = False
_CACHE = {}


def _load_lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    so_path = Path(__file__).resolve().parent / "_scaffold_fast.so"
    if not so_path.is_file():
        return None
    lib = ctypes.CDLL(str(so_path))
    lib.sf_create_model.restype = ctypes.c_void_p
    lib.sf_create_model.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.sf_destroy_model.restype = None
    lib.sf_destroy_model.argtypes = [ctypes.c_void_p]
    lib.sf_prefilter_voxel.restype = ctypes.c_int
    lib.sf_prefilter_voxel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.sf_render.restype = ctypes.c_int
    lib.sf_render.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _LIB = lib
    return lib


def _extract_mlp_2layer(mlp, expected_in, expected_hid, expected_out, expected_last_act):
    try:
        sd = mlp.state_dict()
    except Exception:
        return None
    keys = set(sd.keys())
    if keys != {"0.weight", "0.bias", "2.weight", "2.bias"}:
        return None
    # Verify exact module sequence from repr/names if possible
    orig_names = []
    try:
        for _, m in mlp.named_children():
            nm = getattr(m, "original_name", type(m).__name__)
            orig_names.append(nm)
    except Exception:
        return None
    expected_names = ["Linear", "ReLU", "Linear"]
    if expected_last_act is not None:
        expected_names.append(expected_last_act)
    if orig_names != expected_names:
        return None

    w1 = sd["0.weight"]
    b1 = sd["0.bias"]
    w2 = sd["2.weight"]
    b2 = sd["2.bias"]
    if (
        tuple(w1.shape) != (expected_hid, expected_in)
        or tuple(b1.shape) != (expected_hid,)
        or tuple(w2.shape) != (expected_out, expected_hid)
        or tuple(b2.shape) != (expected_out,)
    ):
        return None
    if any(t.dtype != torch.float32 for t in (w1, b1, w2, b2)):
        return None
    return (
        np.ascontiguousarray(w1.detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(b1.detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(w2.detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(b2.detach().cpu().numpy(), dtype=np.float32),
    )


def _ver(t):
    return -1 if t.is_inference() else t._version


def _tensor_sig(t):
    return (t.data_ptr(), _ver(t), tuple(t.shape), t.dtype, t.is_contiguous())


def _get_engine(pc):
    lib = _load_lib()
    if lib is None:
        return None
    if (
        pc.use_feat_bank
        or pc.appearance_dim != 0
        or pc.add_opacity_dist
        or pc.add_color_dist
        or pc.add_cov_dist
        or pc.n_offsets != 10
        or pc.scaling_activation is not torch.exp
        or pc.rotation_activation is not torch.nn.functional.normalize
    ):
        return None

    anchor = pc.get_anchor
    feat = pc._anchor_feat
    offset = pc._offset
    scaling = pc._scaling
    rot = pc._rotation
    if (
        not anchor.is_cuda
        or anchor.dtype != torch.float32
        or feat.dtype != torch.float32
        or offset.dtype != torch.float32
        or scaling.dtype != torch.float32
        or rot.dtype != torch.float32
        or anchor.ndim != 2 or anchor.shape[1] != 3
        or feat.ndim != 2 or feat.shape[1] != 32
        or offset.ndim != 3 or offset.shape[1:] != (10, 3)
        or scaling.ndim != 2 or scaling.shape[1] != 6
        or rot.ndim != 2 or rot.shape[1] != 4
    ):
        return None

    N = int(anchor.shape[0])
    if N <= 0:
        return None

    op_mlp = pc.get_opacity_mlp
    col_mlp = pc.get_color_mlp
    cov_mlp = pc.get_cov_mlp
    key = (
        id(pc),
        _tensor_sig(anchor),
        _tensor_sig(feat),
        _tensor_sig(offset),
        _tensor_sig(scaling),
        _tensor_sig(rot),
        id(op_mlp),
        id(col_mlp),
        id(cov_mlp),
    )
    entry = _CACHE.get("entry")
    if entry is not None and entry["key"] == key:
        # Check MLP weight versions haven't changed (inference tensors are immutable)
        if entry["is_inference"] or all(_ver(t) == v for t, v in entry["mlp_versions"]):
            return entry

    op_w = _extract_mlp_2layer(op_mlp, 35, 32, 10, "Tanh")
    cov_w = _extract_mlp_2layer(cov_mlp, 35, 32, 70, None)
    col_w = _extract_mlp_2layer(col_mlp, 35, 32, 30, "Sigmoid")
    if op_w is None or cov_w is None or col_w is None:
        return None

    if entry is not None:
        lib.sf_destroy_model(entry["handle"])
        _CACHE.clear()

    anchor_c = anchor.detach().contiguous()
    feat_c = feat.detach().contiguous()
    offset_c = offset.detach().contiguous()
    scaling_c = scaling.detach().contiguous()
    rot_c = rot.detach().contiguous()

    stream_ptr = torch.cuda.current_stream(anchor_c.device).cuda_stream
    handle = lib.sf_create_model(
        N, 32, 10, 32,
        anchor_c.data_ptr(), feat_c.data_ptr(), offset_c.data_ptr(),
        scaling_c.data_ptr(), rot_c.data_ptr(),
        op_w[0].ctypes.data, op_w[1].ctypes.data, op_w[2].ctypes.data, op_w[3].ctypes.data,
        cov_w[0].ctypes.data, cov_w[1].ctypes.data, cov_w[2].ctypes.data, cov_w[3].ctypes.data,
        col_w[0].ctypes.data, col_w[1].ctypes.data, col_w[2].ctypes.data, col_w[3].ctypes.data,
        stream_ptr,
    )
    if not handle:
        return None

    mlp_versions = []
    is_inf = anchor.is_inference()
    if not is_inf:
        for m in (op_mlp, col_mlp, cov_mlp):
            for t in m.state_dict().values():
                mlp_versions.append((t, _ver(t)))

    entry = {
        "key": key,
        "handle": handle,
        "lib": lib,
        "N": N,
        "is_inference": is_inf,
        "refs": (anchor_c, feat_c, offset_c, scaling_c, rot_c, op_w, cov_w, col_w),
        "mlp_versions": mlp_versions,
        "last_vis_tensor": None,
        "empty_vec3": torch.empty((0, 3), dtype=torch.float32, device=anchor_c.device),
        "empty_radii": torch.empty((0,), dtype=torch.int32, device=anchor_c.device),
        "empty_vis": torch.empty((0,), dtype=torch.bool, device=anchor_c.device),
    }
    _CACHE["entry"] = entry
    return entry


def _as_contig_f32_cuda(t, dev):
    if t.is_cuda and t.device == dev and t.dtype == torch.float32 and t.is_contiguous():
        return t
    return t.detach().to(device=dev, dtype=torch.float32).contiguous()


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
    scaling = scaling_repeat[:,3:] * torch.sigmoid(scale_rot[:,:3])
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
    if not is_training and not retain_grad and not pipe.debug and not pipe.compute_cov3D_python:
        entry = _get_engine(pc)
        if entry is not None:
            H = int(viewpoint_camera.image_height)
            W = int(viewpoint_camera.image_width)
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            dev = pc.get_anchor.device
            vm = _as_contig_f32_cuda(viewpoint_camera.world_view_transform, dev)
            pm = _as_contig_f32_cuda(viewpoint_camera.full_proj_transform, dev)
            cc = _as_contig_f32_cuda(viewpoint_camera.camera_center, dev)
            bg = _as_contig_f32_cuda(bg_color, dev)
            out_color = torch.empty((3, H, W), dtype=torch.float32, device=dev)
            vis_ptr = 0
            reuse_last = 0
            if visible_mask is not None:
                if visible_mask.is_contiguous() and visible_mask.dtype == torch.bool and visible_mask.device == dev:
                    vis_c = visible_mask
                else:
                    vis_c = visible_mask.to(device=dev, dtype=torch.bool).contiguous()
                if vis_c is entry["last_vis_tensor"]:
                    reuse_last = 1
                vis_ptr = vis_c.data_ptr()
                entry["last_vis_tensor"] = None
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            rc = entry["lib"].sf_render(
                entry["handle"],
                vm.data_ptr(), pm.data_ptr(), cc.data_ptr(), bg.data_ptr(),
                W, H, float(tanfovx), float(tanfovy), float(scaling_modifier),
                vis_ptr, reuse_last, out_color.data_ptr(), stream_ptr,
            )
            if rc >= 0:
                return {
                    "render": out_color,
                    "viewspace_points": entry["empty_vec3"],
                    "visibility_filter": entry["empty_vis"],
                    "radii": entry["empty_radii"],
                }
            raise RuntimeError(f"sf_render failed with code {rc}")

    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    
    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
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
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    rendered_image, radii = rasterizer(
        means3D = xyz,
        means2D = screenspace_points,
        shs = None,
        colors_precomp = color,
        opacities = opacity,
        scales = scaling,
        rotations = rot,
        cov3D_precomp = None)
    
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
    is_training = pc.get_color_mlp.training
    if not is_training and not pipe.debug and not pipe.compute_cov3D_python and override_color is None:
        entry = _get_engine(pc)
        if entry is not None:
            H = int(viewpoint_camera.image_height)
            W = int(viewpoint_camera.image_width)
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            dev = pc.get_anchor.device
            vm = _as_contig_f32_cuda(viewpoint_camera.world_view_transform, dev)
            pm = _as_contig_f32_cuda(viewpoint_camera.full_proj_transform, dev)
            vis_mask = torch.empty((entry["N"],), dtype=torch.bool, device=dev)
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            rc = entry["lib"].sf_prefilter_voxel(
                entry["handle"],
                vm.data_ptr(), pm.data_ptr(),
                W, H, float(tanfovx), float(tanfovy), float(scaling_modifier),
                vis_mask.data_ptr(), stream_ptr,
            )
            if rc >= 0:
                entry["last_vis_tensor"] = vis_mask
                return vis_mask
            raise RuntimeError(f"sf_prefilter_voxel failed with code {rc}")

    screenspace_points = torch.zeros_like(pc.get_anchor, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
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
        debug=pipe.debug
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

    radii_pure = rasterizer.visible_filter(means3D = means3D,
        scales = scales[:,:3],
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return radii_pure > 0
