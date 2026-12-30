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
import torch.nn as nn
import torch.nn.functional as F
import importlib.util
import sys
from pathlib import Path
from einops import repeat

import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer, _C
from scene.gaussian_model import GaussianModel

_DUMMY_TENSORS = {}
_FAST_EXT = None
_FAST_EXT_ERR = None

def _load_fast_ext():
    global _FAST_EXT, _FAST_EXT_ERR
    here = Path(__file__).resolve().parent
    paths = [
        here / "scaffold_fast_ext.so",
        here.parent / "scaffold_fast_ext.so",
        here.parent / "_scaffold_build" / "scaffold_fast_ext.so",
        Path("/source/gaussian_renderer/scaffold_fast_ext.so"),
        Path("/source/scaffold_fast_ext.so"),
        Path("/source/_scaffold_build/scaffold_fast_ext.so"),
    ]
    for p in paths:
        try:
            if p.is_file():
                spec = importlib.util.spec_from_file_location("scaffold_fast_ext", str(p))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                _FAST_EXT = m
                return m
        except Exception as e:
            _FAST_EXT_ERR = repr(e)
    _FAST_EXT_ERR = "no .so found"
    return None

_load_fast_ext()

def _get_dummy(key, dtype):
    t = _DUMMY_TENSORS.get(key)
    if t is None:
        t = torch.empty(0, dtype=dtype, device="cuda")
        _DUMMY_TENSORS[key] = t
    return t

def _act_code(mod):
    if isinstance(mod, nn.Identity):
        return 0
    if isinstance(mod, nn.ReLU):
        return 1
    if isinstance(mod, nn.Sigmoid):
        return 2
    if isinstance(mod, nn.Tanh):
        return 3
    if isinstance(mod, nn.Softmax):
        return 4
    raise ValueError("unsupported activation " + str(type(mod)))

def _mod_kind(sub):
    on = getattr(sub, "original_name", None)
    if isinstance(sub, nn.Linear) or on == "Linear":
        return "Linear"
    name = on or type(sub).__name__
    if name in ("ReLU", "ReLU6") and name == "ReLU":
        return "ReLU"
    if name == "Sigmoid":
        return "Sigmoid"
    if name == "Tanh":
        return "Tanh"
    if name == "Softmax":
        return "Softmax"
    if name == "Identity":
        return "Identity"
    return "OTHER:" + str(name)

def _parse_head(mlp, allow_softmax=False):
    seq = []
    for sub in mlp.modules():
        if sub is mlp:
            continue
        kind = _mod_kind(sub)
        if kind.startswith("OTHER:"):
            nm = kind[6:]
            if nm in ("Sequential", "ModuleList", "ModuleDict", "Dropout"):
                continue
            raise ValueError("unknown submod " + nm)
        seq.append((kind, sub))
    lins = [(i, c) for i, (k, c) in enumerate(seq) if k == "Linear"]
    if len(lins) != 2:
        raise ValueError("expected 2 lin got " + str(len(lins)) + " kinds=" + ",".join(k for k, _ in seq)[:60])
    i1, l1 = lins[0]
    i2, l2 = lins[1]
    a1s = seq[i1+1:i2]
    a2s = seq[i2+1:]
    if len(a1s) > 1 or len(a2s) > 1:
        raise ValueError("too many activations")
    act_map = {"Identity": 0, "ReLU": 1, "Sigmoid": 2, "Tanh": 3, "Softmax": 4}
    a1 = act_map[a1s[0][0]] if a1s else 0
    a2 = act_map[a2s[0][0]] if a2s else 0
    if a1 == 4 or (a2 == 4 and not allow_softmax):
        raise ValueError("softmax unsupported here")
    params1 = dict(l1.named_parameters(recurse=False))
    params2 = dict(l2.named_parameters(recurse=False))
    W1 = params1["weight"]
    W2 = params2["weight"]
    H = W1.shape[0]
    in_dim = W1.shape[1]
    out_dim = W2.shape[0]
    if H > 64 or H < 1:
        raise ValueError("hidden dim out of range")
    dev = W1.device
    b1 = params1.get("bias")
    b2 = params2.get("bias")
    b1 = b1.detach() if b1 is not None else torch.zeros(H, device=dev, dtype=torch.float32)
    b2 = b2.detach() if b2 is not None else torch.zeros(out_dim, device=dev, dtype=torch.float32)
    w1t = W1.detach().t().contiguous()
    w2t = W2.detach().t().contiguous()
    return (w1t, b1.contiguous(), w2t, b2.contiguous(),
            in_dim, H, a1, a2, out_dim)

def _get_fast_cache(pc):
    cache = getattr(pc, "_sc_fast_cache_v1", None)
    if cache is not None:
        return cache
    F_dim = int(pc._anchor_feat.shape[1])
    K = int(pc.n_offsets)
    if K < 1 or K > 32 or F_dim % 4 != 0 or F_dim + 4 > 68:
        raise ValueError("bad F or K")
    if pc.rotation_activation is not torch.nn.functional.normalize:
        raise ValueError("rotation_activation mismatch")
    if pc.use_feat_bank:
        fb = _parse_head(pc.get_featurebank_mlp, allow_softmax=True)
        if fb[4] != 4 or fb[8] != 3:
            raise ValueError("fb dims mismatch")
    else:
        fb = None
    op = _parse_head(pc.get_opacity_mlp)
    col = _parse_head(pc.get_color_mlp)
    cov = _parse_head(pc.get_cov_mlp)
    exp_op_in = F_dim + (4 if pc.add_opacity_dist else 3)
    exp_col_in = F_dim + (4 if pc.add_color_dist else 3)
    exp_cov_in = F_dim + (4 if pc.add_cov_dist else 3)
    if op[4] != exp_op_in or op[8] != K:
        raise ValueError("op dims mismatch")
    if col[4] != exp_col_in or col[8] != 3 * K:
        raise ValueError("col dims mismatch")
    if cov[4] != exp_cov_in or cov[8] != 7 * K:
        raise ValueError("cov dims mismatch")
    weights = []
    if fb is not None:
        weights.extend([fb[0], fb[1], fb[2], fb[3]])
    weights.extend([op[0], op[1], op[2], op[3], col[0], col[1], col[2], col[3], cov[0], cov[1], cov[2], cov[3]])
    feat_idx = torch.tensor([[4*(c % (F_dim//4)), 2*(c % (F_dim//2))] for c in range(F_dim)], dtype=torch.int32, device=pc._anchor_feat.device).contiguous()
    weights.append(feat_idx)
    cfg = [
        1 if pc.use_feat_bank else 0, F_dim, K,
        fb[5] if fb is not None else 0, fb[6] if fb is not None else 0, fb[7] if fb is not None else 0,
        op[5], op[4], op[6], op[7],
        col[5], col[4], col[6], col[7],
        cov[5], cov[4], cov[6], cov[7],
        1,
    ]
    cache = (weights, cfg)
    pc._sc_fast_cache_v1 = cache
    return cache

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

def _render_reference(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = pc.get_color_mlp.training
        
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training)
    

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


def _prefilter_voxel_reference(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_anchor, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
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

def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    if not pc.get_color_mlp.training and _FAST_EXT is not None:
        try:
            return _FAST_EXT.scaffold_prefilter(
                pc.get_anchor, pc.get_scaling, pc.get_rotation, float(scaling_modifier),
                viewpoint_camera.world_view_transform, viewpoint_camera.full_proj_transform,
                math.tan(viewpoint_camera.FoVx * 0.5), math.tan(viewpoint_camera.FoVy * 0.5),
                int(viewpoint_camera.image_height), int(viewpoint_camera.image_width))
        except Exception as e:
            sys.stderr.write("SC_PREFILTER_FALLBACK " + repr(e)[:140] + "\n")
    return _prefilter_voxel_reference(viewpoint_camera, pc, pipe, bg_color, scaling_modifier, override_color)

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False):
    if (not pc.get_color_mlp.training) and (not retain_grad) and getattr(pc, "appearance_dim", 0) == 0 and _FAST_EXT is not None:
        try:
            cache = _get_fast_cache(pc)
            weights, cfg0 = cache
            if visible_mask is not None and visible_mask.dtype == torch.bool and visible_mask.is_cuda:
                vm = visible_mask.contiguous()
                has_vm = 1
            else:
                vm = _get_dummy("bool", torch.bool)
                has_vm = 0
            bg = bg_color if bg_color.is_contiguous() else bg_color.contiguous()
            out_color = _FAST_EXT.scaffold_render(
                pc.get_anchor, pc._anchor_feat, pc._offset, pc.get_scaling,
                vm, has_vm, viewpoint_camera.camera_center,
                viewpoint_camera.world_view_transform, viewpoint_camera.full_proj_transform,
                math.tan(viewpoint_camera.FoVx * 0.5), math.tan(viewpoint_camera.FoVy * 0.5),
                int(viewpoint_camera.image_height), int(viewpoint_camera.image_width),
                float(scaling_modifier), bg, weights, cfg0)
            return {
                "render": out_color,
                "viewspace_points": _get_dummy("vp", torch.float32),
                "visibility_filter": _get_dummy("vf", torch.bool),
                "radii": _get_dummy("rad", torch.int32),
            }
        except Exception as e:
            sys.stderr.write("SC_RENDER_FALLBACK " + repr(e)[:140] + "\n")
    elif not pc.get_color_mlp.training and _FAST_EXT is None:
        sys.stderr.write("SC_NO_EXT " + str(_FAST_EXT_ERR)[:140] + "\n")
    return _render_reference(viewpoint_camera, pc, pipe, bg_color, scaling_modifier, visible_mask, retain_grad)

