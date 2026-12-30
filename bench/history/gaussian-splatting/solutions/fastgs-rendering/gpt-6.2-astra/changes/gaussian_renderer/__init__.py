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
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer

try:
    from . import _splat
except ImportError:
    _splat = None


class _InferenceResult(dict):
    """Materialize the visible index list only when a caller requests it."""

    def __init__(self, auxiliary, **data):
        super().__init__(data)
        self._auxiliary = auxiliary

    def __getitem__(self, key):
        if key in ("radii", "visibility_filter") and dict.__getitem__(self, key) is None:
            extra = self._auxiliary()
            self["radii"] = extra["radii"]
            self["visibility_filter"] = extra["visibility_filter"]
            self._auxiliary = None
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        self["radii"]
        return super().items()

    def values(self):
        self["radii"]
        return super().values()

    def copy(self):
        self["radii"]
        return super().copy()


def _morton_order(xyz):
    # Bound the grid from a spatial sample so a few distant points do not consume its range.
    sample = xyz[::max(1, xyz.shape[0] // 8192)]
    limits = torch.quantile(sample, torch.tensor([0.005, 0.995], device=xyz.device), dim=0)
    grid = ((xyz - limits[0]) * (1023.0 / (limits[1] - limits[0]).clamp_min(1e-8))).clamp_(0, 1023).int()
    def spread(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249
    return (spread(grid[:, 0]) | (spread(grid[:, 1]) << 1) | (spread(grid[:, 2]) << 2)).argsort(stable=True)


def _render_frozen(camera, pc, pipe, background, mult, modifier):
    xyz = pc.get_xyz.contiguous()
    stream = torch.cuda.current_stream(xyz.device).cuda_stream
    raw = tuple(getattr(pc, name, None) for name in
                ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"))
    signature = (modifier, stream, tuple((id(t), 0 if t is None or torch.is_inference(t) else t._version)
                                         for t in raw))
    state = getattr(pc, "_frozen_raster_state", None)
    if state is None or state[0] != signature:
        order = _morton_order(xyz).int()
        axes = pc.get_scaling.contiguous()
        if modifier != 1.0:
            axes = axes * modifier
        rotations = pc.get_rotation.contiguous()
        dc, sh, opacity = pc.get_features_dc.contiguous(), pc.get_features_rest.contiguous(), pc.get_opacity.contiguous()
        engine = _splat.Rasterizer(len(xyz), xyz.contiguous().data_ptr(), dc.data_ptr(),
                                   sh.data_ptr(), opacity.data_ptr(), axes.data_ptr(), rotations.data_ptr(), order.data_ptr(),
                                   sh.shape[1], stream)
        zeros = xyz.new_zeros((len(xyz), 4))
        state = (signature, engine, zeros, xyz.new_empty(0, dtype=torch.int32))
        pc._frozen_raster_state = state
    _, engine, zeros, empty = state
    width, height = int(camera.image_width), int(camera.image_height)
    output = xyz.new_empty((3, height, width), dtype=torch.float16)
    view = camera.world_view_transform.contiguous()
    proj = camera.full_proj_transform.contiguous()
    eye = camera.camera_center.contiguous()
    background = background.contiguous()
    engine.draw(view.data_ptr(), proj.data_ptr(), eye.data_ptr(), background.data_ptr(), width, height,
                math.tan(camera.FoVx * 0.5), math.tan(camera.FoVy * 0.5), mult, pc.active_sh_degree,
                output.data_ptr(), 0, stream)
    def auxiliary():
        with torch.no_grad():
            return _render_full(camera, pc, pipe, background, mult, modifier)
    return _InferenceResult(auxiliary, render=output, viewspace_points=zeros, radii=None,
                            visibility_filter=None, accum_metric_counts=empty)


def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    if (_splat is not None and not torch.is_grad_enabled() and override_color is None and not get_flag
            and not pipe.debug and not pipe.compute_cov3D_python
            and not pipe.convert_SHs_python and 0 < pc.get_xyz.shape[0] < (1 << 24)
            and 0 <= pc.active_sh_degree <= 3 and mult > 0):
        return _render_frozen(viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier)
    return _render_full(viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier,
                        override_color, get_flag, metric_map)


def _render_full(viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier=1.0,
                 override_color=None, get_flag=None, metric_map=None):

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    # screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map==None:
        metric_map=torch.zeros(int(viewpoint_camera.image_height)*int(viewpoint_camera.image_width), dtype=torch.int, device='cuda')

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
            "visibility_filter" : (radii > 0).nonzero(),
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}