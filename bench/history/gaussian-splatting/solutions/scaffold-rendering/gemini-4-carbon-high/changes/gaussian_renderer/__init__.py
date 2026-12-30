#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
import math
import os
from pathlib import Path
import sys
import sysconfig
import weakref

import torch
from einops import repeat

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel


def _load_fast_ext():
    try:
        from . import _fast_scaffold as ext
        return ext
    except Exception:
        pass
    # Fallback for local testing when build.py has not placed .so in /work/src
    local_dir = os.environ.get("FAST_SCAFFOLD_BUILD_DIR")
    if local_dir:
        import importlib.util
        suf = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        cand = Path(local_dir) / f"_fast_scaffold{suf}"
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_fast_scaffold", str(cand))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


_FAST_EXT = _load_fast_ext()


def _extract_2layer_mlp(mlp, expected_act):
    children = [m for n, m in mlp.named_modules() if n != "" and "." not in n]
    names = [getattr(m, "original_name", type(m).__name__) for m in children]
    if expected_act is None:
        if names != ["Linear", "ReLU", "Linear"]:
            return None
    else:
        if names != ["Linear", "ReLU", "Linear", expected_act]:
            return None
    w0 = getattr(children[0], "weight", None)
    b0 = getattr(children[0], "bias", None)
    w1 = getattr(children[2], "weight", None)
    b1 = getattr(children[2], "bias", None)
    if w0 is None or b0 is None or w1 is None or b1 is None:
        return None
    if w0.dtype != torch.float32 or w1.dtype != torch.float32:
        return None
    return (w0.detach(), b0.detach(), w1.detach(), b1.detach())


class _FastSceneCache:
    __slots__ = (
        "N", "K", "use_feat_bank", "appearance_dim",
        "in_dim_opa", "in_dim_cov", "in_dim_col",
        "anchor_ptr_check", "feat_ptr_check", "scaling_ptr_check",
        "anchor_pos", "anchor_feat", "anchor_cov3d", "anchor_scale3", "all_xyz",
        "mlp_params", "w0_col_app", "uid_buf", "app_bias_buf",
        "vis_mask", "all_true_mask", "block_counts", "block_offsets", "vis_indices",
        "d_counters", "soa_chunks_cap",
        "packed_gauss", "depths", "rects", "tile_masks",
        "local_tile_offs", "chunk_tiles", "chunk_scount", "chunk_tile_offsets",
        "binning_capacity", "keys_unsorted", "keys_sorted", "vals_unsorted", "vals_sorted",
        "sort_temp", "ranges_capacity", "ranges_buf",
        "empty_f", "empty_b", "empty_i",
        "ctx", "vis_mask_ready",
    )

    def __init__(self, pc: GaussianModel):
        ext = _FAST_EXT
        if ext is None:
            raise RuntimeError("Fast extension unavailable")

        anchor_raw = pc.get_anchor.detach()
        feat_raw = pc._anchor_feat.detach()
        offset_raw = pc._offset.detach()
        scaling_raw = pc._scaling.detach()
        rot_raw = pc._rotation.detach()

        if (
            not anchor_raw.is_cuda
            or anchor_raw.dtype != torch.float32
            or feat_raw.dtype != torch.float32
            or offset_raw.dtype != torch.float32
            or scaling_raw.dtype != torch.float32
            or rot_raw.dtype != torch.float32
        ):
            raise ValueError("Unsupported tensor dtype/device")

        N, feat_dim = feat_raw.shape
        K = int(pc.n_offsets)
        if feat_dim != 32 or K != 10:
            raise ValueError("Non-32/10 architecture")

        opa_layers = _extract_2layer_mlp(pc.get_opacity_mlp, "Tanh")
        col_layers = _extract_2layer_mlp(pc.get_color_mlp, "Sigmoid")
        cov_layers = _extract_2layer_mlp(pc.get_cov_mlp, None)
        if opa_layers is None or col_layers is None or cov_layers is None:
            raise ValueError("Unsupported MLP layers")

        w0_opa, b0_opa, w1_opa, b1_opa = opa_layers
        w0_col, b0_col, w1_col, b1_col = col_layers
        w0_cov, b0_cov, w1_cov, b1_cov = cov_layers

        in_dim_opa = 36 if pc.add_opacity_dist else 35
        in_dim_cov = 36 if pc.add_cov_dist else 35
        in_dim_col = 36 if pc.add_color_dist else 35
        app_dim = int(pc.appearance_dim)

        if (
            w0_opa.shape != (32, in_dim_opa) or w1_opa.shape != (10, 32)
            or w0_cov.shape != (32, in_dim_cov) or w1_cov.shape != (70, 32)
            or w0_col.shape != (32, in_dim_col + app_dim) or w1_col.shape != (30, 32)
        ):
            raise ValueError("Unexpected MLP weight dimensions")

        use_fb = bool(pc.use_feat_bank)
        fb_layers = None
        if use_fb:
            fb_layers = _extract_2layer_mlp(pc.get_featurebank_mlp, "Softmax")
            if fb_layers is None or fb_layers[0].shape != (32, 4) or fb_layers[2].shape != (3, 32):
                raise ValueError("Unsupported featurebank MLP")

        dev = anchor_raw.device
        stream = torch.cuda.current_stream(dev).cuda_stream

        self.N = N
        self.K = K
        self.use_feat_bank = 1 if use_fb else 0
        self.appearance_dim = app_dim
        self.in_dim_opa = in_dim_opa
        self.in_dim_cov = in_dim_cov
        self.in_dim_col = in_dim_col

        self.anchor_pos = anchor_raw.contiguous()
        self.anchor_feat = feat_raw.contiguous()
        scaling_c = scaling_raw.contiguous()
        rot_c = rot_raw.contiguous()
        offset_c = offset_raw.contiguous()

        self.anchor_ptr_check = anchor_raw.data_ptr()
        self.feat_ptr_check = feat_raw.data_ptr()
        self.scaling_ptr_check = scaling_raw.data_ptr()

        self.anchor_cov3d = torch.empty((N, 6), dtype=torch.float32, device=dev)
        self.anchor_scale3 = torch.empty((N, 3), dtype=torch.float32, device=dev)
        self.all_xyz = torch.empty((N * K, 3), dtype=torch.float32, device=dev)

        ext.precompute_scene(
            N, K,
            self.anchor_pos.data_ptr(),
            scaling_c.data_ptr(),
            rot_c.data_ptr(),
            offset_c.data_ptr(),
            self.anchor_cov3d.data_ptr(),
            self.anchor_scale3.data_ptr(),
            self.all_xyz.data_ptr(),
            stream,
        )

        # Pack MLP params into bank-conflict-free transposed/padded buffer matching FusedMlpOffsetsV2
        def _pad36_t(w, cols):
            out = torch.zeros((32, 36), dtype=torch.float32, device=dev)
            out[:, :cols] = w[:, :cols]
            return out.t().contiguous().reshape(-1)

        def _pad33(w):
            rows = w.shape[0]
            out = torch.zeros((rows, 33), dtype=torch.float32, device=dev)
            out[:, :32] = w
            return out.reshape(-1)

        parts = [
            _pad36_t(w0_opa, in_dim_opa), b0_opa.reshape(-1),
            _pad33(w1_opa), b1_opa.reshape(-1),
            _pad36_t(w0_cov, in_dim_cov), b0_cov.reshape(-1),
            _pad33(w1_cov), b1_cov.reshape(-1),
            _pad36_t(w0_col, in_dim_col), b0_col.reshape(-1),
            _pad33(w1_col), b1_col.reshape(-1),
        ]
        if use_fb:
            w0_fb, b0_fb, w1_fb, b1_fb = fb_layers
            parts.extend([
                w0_fb.contiguous().reshape(-1), b0_fb.reshape(-1),
                w1_fb.contiguous().reshape(-1), b1_fb.reshape(-1),
            ])
        self.mlp_params = torch.cat(parts, dim=0).contiguous()

        if app_dim > 0:
            self.w0_col_app = w0_col[:, in_dim_col:in_dim_col + app_dim].contiguous()
            self.uid_buf = torch.zeros((1,), dtype=torch.long, device=dev)
            self.app_bias_buf = torch.empty((32,), dtype=torch.float32, device=dev)
        else:
            self.w0_col_app = None
            self.uid_buf = None
            self.app_bias_buf = None

        num_blocks = (N + 255) // 256
        self.vis_mask = torch.empty((N,), dtype=torch.bool, device=dev)
        self.all_true_mask = None
        self.block_counts = torch.empty((max(1, num_blocks),), dtype=torch.int32, device=dev)
        self.block_offsets = torch.empty((max(1, num_blocks),), dtype=torch.int32, device=dev)
        self.vis_indices = torch.empty((max(1, N),), dtype=torch.int32, device=dev)
        self.d_counters = torch.zeros((4,), dtype=torch.int32, device=dev)

        max_chunks = max(1, (N + 31) // 32)
        self.soa_chunks_cap = max_chunks
        max_slots = max_chunks * 320

        self.packed_gauss = torch.empty((max_slots, 8), dtype=torch.float32, device=dev)
        self.depths = torch.empty((max_slots,), dtype=torch.float32, device=dev)
        self.rects = torch.empty((max_slots, 4), dtype=torch.int16, device=dev)
        self.tile_masks = torch.empty((max_slots,), dtype=torch.int64, device=dev)
        self.local_tile_offs = torch.empty((max_slots,), dtype=torch.int32, device=dev)
        self.chunk_tiles = torch.empty((max_chunks,), dtype=torch.int32, device=dev)
        self.chunk_scount = torch.empty((max_chunks,), dtype=torch.int32, device=dev)
        self.chunk_tile_offsets = torch.empty((max_chunks,), dtype=torch.int32, device=dev)

        self.ctx = ext.create_ctx(
            N, K, self.use_feat_bank,
            in_dim_opa, in_dim_cov, in_dim_col,
            self.anchor_pos.data_ptr(),
            self.anchor_feat.data_ptr(),
            self.anchor_cov3d.data_ptr(),
            self.anchor_scale3.data_ptr(),
            self.all_xyz.data_ptr(),
            self.mlp_params.data_ptr(),
            self.vis_mask.data_ptr(),
            self.block_counts.data_ptr(),
            self.block_offsets.data_ptr(),
            self.vis_indices.data_ptr(),
            self.d_counters.data_ptr(),
            self.d_counters[1:].data_ptr(),
            self.packed_gauss.data_ptr(),
            self.depths.data_ptr(),
            self.rects.data_ptr(),
            self.tile_masks.data_ptr(),
            self.local_tile_offs.data_ptr(),
            self.chunk_tiles.data_ptr(),
            self.chunk_scount.data_ptr(),
            self.chunk_tile_offsets.data_ptr(),
        )

        self.ranges_capacity = 0
        self.ranges_buf = None
        self.ensure_ranges(16384, dev)

        init_bin = max(2_000_000, min(N * 8, 6_000_000))
        self.binning_capacity = 0
        self.keys_unsorted = None
        self.keys_sorted = None
        self.vals_unsorted = None
        self.vals_sorted = None
        self.sort_temp = None
        self.ensure_binning(init_bin, 16384, dev)

        self.empty_f = torch.empty((0, 3), dtype=torch.float32, device=dev)
        self.empty_b = torch.empty((0,), dtype=torch.bool, device=dev)
        self.empty_i = torch.empty((0,), dtype=torch.int32, device=dev)
        self.vis_mask_ready = False

    def ensure_ranges(self, min_tiles: int, dev):
        if min_tiles <= self.ranges_capacity:
            return
        cap = max(min_tiles, self.ranges_capacity * 2, 16384)
        self.ranges_buf = torch.empty((cap, 2), dtype=torch.int32, device=dev)
        self.ranges_capacity = cap
        _FAST_EXT.set_ranges(self.ctx, cap, self.ranges_buf.data_ptr())

    def ensure_binning(self, min_instances: int, max_tiles: int, dev):
        req_temp = _FAST_EXT.query_sort_temp(min_instances, max(max_tiles, self.ranges_capacity))
        cur_temp = 0 if self.sort_temp is None else self.sort_temp.numel()
        if min_instances <= self.binning_capacity and req_temp <= cur_temp:
            return
        cap = max(min_instances, int(self.binning_capacity * 1.35) + 65536)
        req_temp = _FAST_EXT.query_sort_temp(cap, max(max_tiles, self.ranges_capacity))
        # Release old buffers before allocating larger ones to avoid peak memory spike
        self.keys_unsorted = None
        self.keys_sorted = None
        self.vals_unsorted = None
        self.vals_sorted = None
        self.sort_temp = None

        self.keys_unsorted = torch.empty((cap,), dtype=torch.int64, device=dev)
        self.keys_sorted = torch.empty((cap,), dtype=torch.int64, device=dev)
        self.vals_unsorted = torch.empty((cap,), dtype=torch.int32, device=dev)
        self.vals_sorted = torch.empty((cap,), dtype=torch.int32, device=dev)
        self.sort_temp = torch.empty((req_temp,), dtype=torch.uint8, device=dev)
        self.binning_capacity = cap
        _FAST_EXT.set_binning(
            self.ctx,
            cap,
            self.keys_unsorted.data_ptr(),
            self.keys_sorted.data_ptr(),
            self.vals_unsorted.data_ptr(),
            self.vals_sorted.data_ptr(),
            self.sort_temp.data_ptr(),
            req_temp,
        )


_SCENE_CACHES = {}
_UNSUPPORTED_PCS = set()


def _get_fast_cache(pc: GaussianModel):
    if _FAST_EXT is None:
        return None
    pid = id(pc)
    aptr = pc.get_anchor.data_ptr()
    fptr = pc._anchor_feat.data_ptr()
    sptr = pc._scaling.data_ptr()
    sig = (pid, aptr, fptr, sptr)
    if sig in _UNSUPPORTED_PCS:
        return None
    cache = _SCENE_CACHES.get(pid)
    if cache is not None:
        if (
            cache.anchor_ptr_check == aptr
            and cache.feat_ptr_check == fptr
            and cache.scaling_ptr_check == sptr
        ):
            return cache
    try:
        cache = _FastSceneCache(pc)
        if len(_SCENE_CACHES) >= 2:
            _SCENE_CACHES.clear()
        _SCENE_CACHES[pid] = cache
        try:
            weakref.finalize(pc, _SCENE_CACHES.pop, pid, None)
        except TypeError:
            pass
        return cache
    except Exception:
        _UNSUPPORTED_PCS.add(sig)
        return None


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
    mask = (neural_opacity > 0.0)
    mask = mask.view(-1)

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
    if not is_training and not retain_grad and not torch.is_grad_enabled() and not getattr(pipe, "debug", False):
        cache = _get_fast_cache(pc)
        if cache is not None:
            dev = cache.anchor_pos.device
            stream = torch.cuda.current_stream(dev).cuda_stream
            W = int(viewpoint_camera.image_width)
            H = int(viewpoint_camera.image_height)
            num_tiles = ((W + 7) // 8) * ((H + 7) // 8)
            if num_tiles > cache.ranges_capacity:
                cache.ensure_ranges(num_tiles, dev)

            if visible_mask is None:
                if cache.all_true_mask is None:
                    cache.all_true_mask = torch.ones((cache.N,), dtype=torch.bool, device=dev)
                _FAST_EXT.compact_mask(cache.ctx, cache.all_true_mask.data_ptr(), stream)
                cache.vis_mask_ready = False
            elif visible_mask is cache.vis_mask and cache.vis_mask_ready:
                cache.vis_mask_ready = False
            else:
                vm = visible_mask.contiguous()
                _FAST_EXT.compact_mask(cache.ctx, vm.data_ptr(), stream)
                cache.vis_mask_ready = False

            app_bias_ptr = 0
            if cache.appearance_dim > 0:
                cache.uid_buf.fill_(int(viewpoint_camera.uid))
                app_vec = pc.get_appearance(cache.uid_buf)[0]
                torch.mv(cache.w0_col_app, app_vec, out=cache.app_bias_buf)
                app_bias_ptr = cache.app_bias_buf.data_ptr()

            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            view_c = viewpoint_camera.world_view_transform
            if not view_c.is_contiguous():
                view_c = view_c.contiguous()
            proj_c = viewpoint_camera.full_proj_transform
            if not proj_c.is_contiguous():
                proj_c = proj_c.contiguous()
            cam_c = viewpoint_camera.camera_center
            if not cam_c.is_contiguous():
                cam_c = cam_c.contiguous()
            bg_c = bg_color
            if not bg_c.is_contiguous():
                bg_c = bg_c.contiguous()

            out_color = torch.empty((3, H, W), dtype=torch.float32, device=dev)

            res = _FAST_EXT.fused_render(
                cache.ctx,
                app_bias_ptr,
                float(scaling_modifier),
                view_c.data_ptr(),
                proj_c.data_ptr(),
                cam_c.data_ptr(),
                W, H,
                tanfovx, tanfovy,
                bg_c.data_ptr(),
                out_color.data_ptr(),
                stream,
            )
            if res < 0:
                need = -res
                cache.ensure_binning(need, num_tiles, dev)
                _FAST_EXT.bin_and_render(
                    cache.ctx,
                    need,
                    W, H,
                    bg_c.data_ptr(),
                    out_color.data_ptr(),
                    stream,
                )

            return {
                "render": out_color,
                "viewspace_points": cache.empty_f,
                "visibility_filter": cache.empty_b,
                "radii": cache.empty_i,
            }

    # Standard fallback path
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(
            viewpoint_camera, pc, visible_mask, is_training=is_training
        )
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(
            viewpoint_camera, pc, visible_mask, is_training=is_training
        )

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
    else:
        return {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
        }


def prefilter_voxel(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None):
    if (
        not pc.get_color_mlp.training
        and not getattr(pipe, "compute_cov3D_python", False)
        and not getattr(pipe, "debug", False)
    ):
        cache = _get_fast_cache(pc)
        if cache is not None:
            dev = cache.anchor_pos.device
            stream = torch.cuda.current_stream(dev).cuda_stream
            W = int(viewpoint_camera.image_width)
            H = int(viewpoint_camera.image_height)
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            view_c = viewpoint_camera.world_view_transform
            if not view_c.is_contiguous():
                view_c = view_c.contiguous()
            proj_c = viewpoint_camera.full_proj_transform
            if not proj_c.is_contiguous():
                proj_c = proj_c.contiguous()

            _FAST_EXT.prefilter(
                cache.ctx,
                float(scaling_modifier),
                view_c.data_ptr(),
                proj_c.data_ptr(),
                W, H,
                tanfovx, tanfovy,
                stream,
            )
            cache.vis_mask_ready = True
            return cache.vis_mask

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
