import copy
import ctypes
from functools import lru_cache
import os
import time
import math
import cv2

import lpips
import numpy as np
import torch
import triton
import triton.language as tl
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
from PIL import Image

from .loss import PerceptualLoss

from functools import partial

from utils.metrics import compute_psnr, compute_lpips, compute_ssim
from utils import camera_utils 
from .block import Block, MLP, SelfAttention, _init_weights
from .lact_ttt import (
    FastWeightGluMLPMultihead,
    ar_ttt_op,
    full_ttt_op,
    zeropower_via_newtonschulz5,
)
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer

def compute_rays(fxfycxcy, c2w, h, w):
    """Transform target before computing loss
    Args:
        fxfycxcy (torch.tensor): [b, v, 4]
        c2w (torch.tensor): [b, v, 4, 4]
    Returns:
        ray_o: (b, v, 3, h, w)
        ray_d: (b, v, 3, h, w)
    """
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)

    # Efficient meshgrid equivalent using broadcasting
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)  # [h, w]
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)  # [h, w]

    # Reshape for batched matrix multiplication
    idx_x = idx_x.flatten().expand(b * v, -1)           # [b*v, h*w]
    idx_y = idx_y.flatten().expand(b * v, -1)           # [b*v, h*w]

    fxfycxcy = fxfycxcy.reshape(b * v, 4)               # [b*v, 4]
    c2w = c2w.reshape(b * v, 4, 4)                      # [b*v, 4, 4]

    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]     # [b*v, h*w]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]     # [b*v, h*w]
    z = torch.ones_like(x)                                      # [b*v, h*w]

    ray_d = torch.stack([x, y, z], dim=1)                       # [b*v, 3, h*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)                    # [b*v, 3, h*w]
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)      # [b*v, 3, h*w]

    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h*w)              # [b*v, 3, h*w]

    ray_o = ray_o.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]
    ray_d = ray_d.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]

    return ray_o, ray_d

@lru_cache(maxsize=1)
def _cublas_gemm_ex():
    gemm = ctypes.CDLL("libcublas.so.12").cublasGemmEx
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    gemm.argtypes = [
        ptr, integer, integer, integer, integer, integer,
        ptr, ptr, integer, integer, ptr, integer, integer,
        ptr, ptr, integer, integer, integer, integer,
    ]
    gemm.restype = integer
    return gemm


def _accumulate_transpose_product(out, left, right, first):
    """Use tensor cores for left.T @ right with an FP32 accumulator."""
    rows, left_width = left.shape
    right_width = right.size(1)
    # cuBLAS reads column-major storage, so compute the transposed product.
    no_transpose, transpose = 0, 1
    cuda_bfloat16, cuda_float32 = 14, 0
    compute_float32, gemm_default = 68, -1
    alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0 if first else 1.0)
    status = _cublas_gemm_ex()(
        torch.cuda.current_blas_handle(), no_transpose, transpose,
        right_width, left_width, rows,
        ctypes.byref(alpha), right.data_ptr(), cuda_bfloat16, right.stride(0),
        left.data_ptr(), cuda_bfloat16, left.stride(0),
        ctypes.byref(beta), out.data_ptr(), cuda_float32, out.stride(0),
        compute_float32, gemm_default,
    )
    if status:
        raise RuntimeError(f"Fast-weight cuBLAS gradient product failed ({status})")


@triton.jit
def _scale_keys(
    keys, lr0, lr2, keys0, keys2, count: tl.constexpr, width: tl.constexpr,
    key_stride: tl.constexpr, lr_stride: tl.constexpr, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, col = index // width, index % width
    valid = index < count
    key = tl.load(keys + row * key_stride + col, valid, other=0)
    scale0 = tl.load(lr0 + row * lr_stride, valid, other=0)
    scale2 = tl.load(lr2 + row * lr_stride, valid, other=0)
    tl.store(keys0 + index, key * scale0, valid)
    tl.store(keys2 + index, key * scale2, valid)


@triton.jit
def _overwrite_fast_weight_activations(
    gate, hidden, upstream, lr1, count: tl.constexpr, width: tl.constexpr,
    activation_stride: tl.constexpr, upstream_stride: tl.constexpr,
    lr_stride: tl.constexpr, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, col = index // width, index % width
    valid = index < count
    activation_offset = row * activation_stride + col
    upstream_offset = row * upstream_stride + col
    g = tl.load(gate + activation_offset, valid, other=0).to(tl.float32)
    h = tl.load(hidden + activation_offset, valid, other=0).to(tl.float32)
    dy = tl.load(upstream + upstream_offset, valid, other=0).to(tl.float32)
    lr = tl.load(lr1 + row * lr_stride, valid, other=0)
    sigmoid = tl.sigmoid(g)
    activated = g * sigmoid
    # The GEMMs that follow consume BF16 operands. Keep the pointwise
    # intermediates in FP32 and round at the stores.
    tl.store(gate + activation_offset, activated * h * lr, valid)
    tl.store(hidden + activation_offset, dy * h * sigmoid * (1.0 + g * (1.0 - sigmoid)), valid)
    tl.store(upstream + upstream_offset, dy * activated, valid)


def _fast_weight_gradient_operands(k, gate, hidden, upstream, lr0, lr1, lr2):
    key_lr0 = torch.empty(k.shape, dtype=gate.dtype, device=k.device)
    key_lr2 = torch.empty_like(key_lr0)
    _scale_keys[(triton.cdiv(k.numel(), 256),)](
        k, lr0, lr2, key_lr0, key_lr2, k.numel(), k.size(1), k.stride(0), lr0.stride(0), 256,
    )
    _overwrite_fast_weight_activations[(triton.cdiv(gate.numel(), 256),)](
        gate, hidden, upstream, lr1, gate.numel(), gate.size(1), gate.stride(0),
        upstream.stride(0), lr1.stride(0), 256,
    )
    return key_lr0, gate, key_lr2, hidden, upstream


def _finish_fast_weight(weight, gradient, steps):
    update = zeropower_via_newtonschulz5(gradient.to(torch.bfloat16).unsqueeze(0), steps)
    updated = weight + update
    return (updated / (updated.norm(dim=1, keepdim=True) + 1e-5)
            * weight.norm(dim=1, keepdim=True)).to(torch.bfloat16)


@triton.jit
def _write_gaussian_rows(
    raw, positions, scales, opacity, ranks, xyz_out, feature_out, scale_out,
    rotation_out, opacity_out, count: tl.constexpr, feature_fields: tl.constexpr,
    fields: tl.constexpr, block_rows: tl.constexpr, block_features: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    rank = tl.load(ranks + row, row < count, other=-1)
    chosen = (row < count) & (rank >= 0)

    feature = tl.arange(0, block_features)
    feature_mask = chosen[:, None] & (feature[None, :] < feature_fields)
    color = tl.load(raw + row[:, None] * fields + 3 + feature[None, :], feature_mask)
    tl.store(feature_out + rank[:, None] * feature_fields + feature[None, :], color, feature_mask)

    channel = tl.arange(0, 4)
    vector_mask = chosen[:, None] & (channel[None, :] < 3)
    position = tl.load(positions + row[:, None] * 3 + channel[None, :], vector_mask)
    scale = tl.load(scales + row[:, None] * 3 + channel[None, :], vector_mask)
    tl.store(xyz_out + rank[:, None] * 3 + channel[None, :], position, vector_mask)
    tl.store(scale_out + rank[:, None] * 3 + channel[None, :], scale, vector_mask)

    rotation = tl.load(
        raw + row[:, None] * fields + 6 + feature_fields + channel[None, :], chosen[:, None],
    )
    tl.store(rotation_out + rank[:, None] * 4 + channel[None, :], rotation, chosen[:, None])
    alpha_logit = tl.load(opacity + row, chosen)
    tl.store(opacity_out + rank, alpha_logit, chosen)


gs_renderer = GaussianRenderer.apply

class Renderer(nn.Module):
    def __init__(self, config, sh_degree=None):
        super().__init__()
        self.config = config

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def forward(self, xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane):
        renderings = gs_renderer(xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane).permute(0, 1, 4, 2, 3)
        depth = renderings[:, :, 3:4]
        return edict(render=renderings[:, :, :3], depth=depth)

def prepare_input_target(data, config):
    input, target, virtual = {}, {}, {}
    if config.training.get("sample_ar", False) or config.training.get("sample_mixed_length", False):
        num_input_views = data['num_input_views'][0].item()
        num_virtual_views = num_input_views
        num_target_views = num_input_views
    else:
        num_input_views = config.training.num_input_views
        num_target_views = config.training.num_target_views
        num_virtual_views = config.training.num_virtual_views
    
    target_idx = None
    for key, value in data.items():
        if key.startswith('virtual'):
            continue
        elif key in ['apos', 'scene_scale', 'num_input_views', 'scene_name']:
            input[key] = value
            continue
        # The first num_input_views views are always used as input
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else: # For inference, the target views are the remaining views
                target_idx = np.array([np.arange(num_input_views, data['image'][i].size(0)).tolist() for i in range(bsz)])
            target_idx = torch.from_numpy(target_idx).long().to(value.device)
        value_index = target_idx.reshape(target_idx.size(0), target_idx.size(1), *[1] * (value.dim() - 2)) if value.dim() > 2 else target_idx
        target[key] = torch.gather(value, dim=1, index=value_index.expand(-1, -1, *value.size()[2:]))
    virtual = {k[len("virtual_"):]: data[k] for k in data.keys() if k.startswith("virtual_")}

    return edict(input), edict(target), edict(virtual)

class tttLRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        if self.config.training.depth_loss_weight > 0.0:
            if self.config.model.get('use_moge', False):
                from moge.model.v2 import MoGeModel
                self.depth_anything = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl")
            else:
                from depth_anything_v2.dpt import DepthAnythingV2
                '''
                self.depth_anything = DepthAnything.from_pretrained('LiheYoung/depth_anything_{:}14'.format('vits')).eval()
                '''
                model_configs = {
                    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
                }
                encoder = 'vits' # or 'vitb', 'vits'
                self.depth_anything = DepthAnythingV2(**model_configs[encoder])
                self.depth_anything.load_state_dict(torch.load(f'depth_anything_v2/depth_anything_{encoder}.pth'))

            for param in self.depth_anything.parameters():
                param.requires_grad = False
        
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
            # freeze the perceptual loss module
            for param in self.perceptual_loss_module.parameters():
                param.requires_grad = False

        self.dim = config.model.transformer.d
        self.num_input_views = config.training.num_input_views 
        self.ttt_scan = config.model.ttt_scan
        self.num_layers = config.model.transformer.n_layer
        self.dim = config.model.transformer.d
        self.patch_size = config.model.patch_size

        self.blocks = nn.ModuleList()
        for _ in range(self.num_layers):
            self.blocks.append(Block(dim=self.dim, bias=False, block_config=config.model.block_config))
        self.blocks.apply(_init_weights)

        self.tokenizer = nn.Sequential(
            Rearrange('b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)', ph=self.patch_size, pw=self.patch_size),
            nn.Linear(config.model.in_channels * self.patch_size**2, self.dim, bias=False)
        )
        self.tokenizer.apply(_init_weights)
        self.input_layernorm = nn.LayerNorm(self.dim, bias=False)
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.dim, bias=False),
            nn.Linear(self.dim, (3 + (config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1) * self.patch_size ** 2, bias=False)
        )
        self.decoder.apply(_init_weights)
        self.renderer = Renderer(config)

    def train(self, mode=True):
        # override the train method to keep the fronzon modules in eval mode
        super().train(mode)
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0:
            self.depth_anything.eval()

    def get_overview(self):
        count_train_params = lambda model: sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

        overview = edict(
            tokenizer=count_train_params(self.tokenizer),
            blocks=count_train_params(self.blocks)
            + count_train_params(self.input_layernorm),
            image_token_decoder=count_train_params(self.decoder),
        )
        return overview

    def compute_loss(self, rendering, target, xyz, c2w, opacity, disp_rel=None):
        B, V, _, H, W = rendering.size()
        rendering = rendering.reshape(B * V, -1, H, W)
        target = target.reshape(B * V, -1, H, W)

        l2_loss = F.mse_loss(rendering, target)
        psnr = -10.0 * torch.log10(l2_loss)
        psnr_values = compute_psnr(target, rendering)
        psnr_real = psnr_values.reshape(B, V).mean(dim=0).mean()

        perceptual_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('perceptual_loss_weight', 0.0) > 0.0:
            perceptual_loss = self.perceptual_loss_module(rendering, target)

        opacity_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('opacity_loss_weight', 0.0) > 0.0:
            opacity_loss = opacity.sigmoid().mean()

        depth_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('depth_loss_weight', 0.0) > 0.0:
            xyz = xyz.flatten(3, 4)
            w2c = c2w.inverse()

            xyz_cam = torch.matmul(w2c[:, :, :3, :3], xyz) + w2c[:, :, :3, 3:4]
            depth = xyz_cam[:, :, 2:3, :]
            disp_rel = disp_rel.flatten(3,4)
            disp = 1.0 / depth.clamp(min=1e-2)
            disp_median = torch.median(disp, dim=-1, keepdim=True)[0]
            disp_var = (disp - disp_median).abs().mean(dim=-1, keepdim=True)
            disp_rel_median = torch.median(disp_rel, dim=-1, keepdim=True)[0]
            disp_rel_var = (disp_rel - disp_rel_median).abs().mean(dim=-1, keepdim=True)
            disp = (disp - disp_median) / (disp_var + 1e-6)
            disp_rel = (disp_rel - disp_rel_median) / (disp_rel_var + 1e-6)
            depth_loss = F.smooth_l1_loss(disp, disp_rel)

        loss = (
            self.config.training.l2_loss_weight * l2_loss
            + self.config.training.perceptual_loss_weight * perceptual_loss
            + self.config.training.opacity_loss_weight * opacity_loss
            + self.config.training.depth_loss_weight * depth_loss
        )

        loss_dict = {
            'loss': loss,
            'l2_loss': l2_loss,
            'psnr': psnr,
            'psnr_real': psnr_real,
            'perceptual_loss': perceptual_loss,
            'opacity_loss': opacity_loss,
            'depth_loss': depth_loss,
        }
        return edict(loss_dict)

    def reconstruct(self, input, virtual):
        if (
            torch.is_grad_enabled()
            or not input.image.is_cuda
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or input.image.size(0) != 1
            or virtual.c2w.size(1) == 0
            or self.ttt_scan != "full"
            or sp_support.get_sp_world_size() != 1
            or not all(
                tuple(type(module["f"]) for module in block.module_list)
                == (SelfAttention, FastWeightGluMLPMultihead, MLP)
                and block.length_dim_list == ["l", "vl", "vl"]
                and block.module_list[1]["f"].num_heads == 1
                and block.module_list[1]["f"].elastic_lambda == 0.0
                for block in self.blocks
            )
        ):
            return self._reconstruct_original(input, virtual)

        # Each streamed projection uses its parameter once per tile. Keep weight
        # casts local to their layer instead of caching casts for the whole model.
        with torch.autocast("cuda", dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False):
            return self._reconstruct_streamed(input, virtual)

    def _tokenize_views(self, tokens, image, cameras):
        for start in range(0, image.size(1), 2):
            end = start + 2
            ray_o, ray_d = compute_rays(
                cameras["fxfycxcy"][:, start:end], cameras["c2w"][:, start:end],
                *image.shape[-2:],
            )
            posed = torch.cat(
                (ray_o, ray_d, torch.cross(ray_o, ray_d, dim=2), image[:, start:end] * 2.0 - 1.0),
                dim=2,
            )
            tokens[start:end].copy_(
                self.input_layernorm(self.tokenizer(posed)), non_blocking=tokens.is_cuda or tokens.is_pinned(),
            )

    def _attended_inputs(self, inputs, attention, keep_residuals):
        device = attention["ln"].weight.device
        for group in inputs:
            for view in group.split(1):
                local = view.to(device, non_blocking=True)
                update, _ = attention["f"](attention["ln"](local))
                local.add_(update)
                del update
                yield from local[0].split(2048)
                if keep_residuals and not view.is_cuda:
                    view.copy_(local)

    def _update_fast_weights(self, tiles, module):
        layer = module["f"]
        kv_weight = layer.to_qkv.weight[self.dim:].to(torch.bfloat16)
        w02 = torch.cat((layer.w0[0].bfloat16(), layer.w2[0].bfloat16()), dim=-1)
        w1 = layer.w1[0].to(torch.bfloat16)
        grad0 = torch.empty_like(layer.w0[0], dtype=torch.float32)
        grad1 = torch.empty_like(layer.w1[0], dtype=torch.float32)
        grad2 = torch.empty_like(layer.w2[0], dtype=torch.float32)

        for i, tile in enumerate(tiles):
            x = module["ln"](tile)
            k, v = F.silu(F.linear(x, kv_weight), inplace=True).chunk(2, dim=-1)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-5).to(x.dtype)
            with torch.autocast("cuda", enabled=False):
                lr = layer.lr_fc(x.float())
            lr0, lr1, lr2 = F.softplus(lr.float() + layer.base_lr_inv).split(1, dim=-1)
            del x, lr
            # Input tokens contribute to three sequence-wide gradients. Round
            # back to BF16 only once, immediately before the Newton-Schulz step.
            gate, hidden = (k @ w02).chunk(2, dim=-1)
            upstream = v @ w1.T
            key_lr0, hidden_lr, key_lr2, gate_grad, hidden_grad = _fast_weight_gradient_operands(
                k, gate, hidden, upstream, lr0, lr1, lr2,
            )
            del k, gate, hidden, upstream, lr0, lr1, lr2
            _accumulate_transpose_product(grad0, key_lr0, gate_grad, i == 0)
            _accumulate_transpose_product(grad1, hidden_lr, v, i == 0)
            _accumulate_transpose_product(grad2, key_lr2, hidden_grad, i == 0)
            del key_lr0, gate_grad, hidden_lr, v, key_lr2, hidden_grad

        return (
            _finish_fast_weight(layer.w0, grad0, layer.muon_update_steps),
            _finish_fast_weight(layer.w1, grad1, layer.muon_update_steps),
            _finish_fast_weight(layer.w2, grad2, layer.muon_update_steps),
        )

    def _apply_fast_tile(self, x, module, matrices):
        w02, w1, query_weight, out_weight = matrices
        layer = module["f"]
        normalized = module["ln"](x)
        q = F.silu(F.linear(normalized, query_weight), inplace=True)
        del normalized
        q.div_(q.norm(dim=-1, keepdim=True) + 1e-5)
        gate, hidden = (q @ w02).chunk(2, dim=-1)
        del q
        hidden.mul_(F.silu(gate, inplace=True))
        output = hidden @ w1
        del gate, hidden
        x.add_(F.linear(layer.o_norm(output), out_weight))

    def _run_layer_tail(self, sequence, fast_weights, mlp, fast_matrices, mlp_matrices):
        self._apply_fast_tile(sequence, fast_weights, fast_matrices)
        fc_weight, out_weight = mlp_matrices
        hidden = F.linear(mlp["ln"](sequence), fc_weight)
        torch.ops.aten.gelu.out(hidden, approximate=mlp["f"].gelu.approximate, out=hidden)
        sequence.add_(F.linear(hidden, out_weight))

    def _run_streamed_blocks(self, inputs, queries):
        device = inputs[0].device
        num_img_tokens = inputs[0].size(1)
        dtype = torch.get_autocast_dtype("cuda")
        query_tiles = tuple(tile for group in queries for tile in group.split(1))
        work = None
        if not query_tiles[0].is_cuda:
            work = inputs[0].new_empty((2, 1, num_img_tokens, self.dim))
            compute = torch.cuda.current_stream(device)
            upload = torch.cuda.Stream(device)
            download = torch.cuda.Stream(device)
            upload.wait_stream(compute)
            download.wait_stream(compute)
            ready = [torch.cuda.Event(), torch.cuda.Event()]
            processed = [torch.cuda.Event(), torch.cuda.Event()]
            released = [torch.cuda.Event(), torch.cuda.Event()]
            work.record_stream(upload)
            work.record_stream(download)
        for i, block in enumerate(self.blocks):
            attention, fast_weights, mlp = block.module_list
            keep_residuals = i + 1 < self.num_layers
            attended = self._attended_inputs(inputs, attention, keep_residuals)
            w0, w1, w2 = self._update_fast_weights(attended, fast_weights)
            layer = fast_weights["f"]
            fast_matrices = (
                torch.cat((w0[0], w2[0]), dim=-1),
                w1[0],
                layer.to_qkv.weight[:self.dim].to(dtype),
                layer.c_proj.weight.to(dtype),
            )
            del w0, w1, w2
            mlp_matrices = mlp["f"].c_fc.weight.to(dtype), mlp["f"].c_proj.weight.to(dtype)

            if keep_residuals:
                for group in inputs:
                    for view in group.split(1):
                        local = view.to(device, non_blocking=True)
                        self._run_layer_tail(
                            local.view(-1, self.dim), fast_weights, mlp, fast_matrices, mlp_matrices,
                        )
                        if not view.is_cuda:
                            view.copy_(local)

            if work is not None:
                # The CPU holds the previous layer's query activations. Ping-pong
                # two CUDA view tiles and overlap their transfers with compute.
                upload.wait_stream(download)
            for j, tile in enumerate(query_tiles):
                if work is None:
                    local = tile
                else:
                    slot = j % 2
                    local = work[slot, :tile.size(0)]
                    with torch.cuda.stream(upload):
                        if j >= 2:
                            upload.wait_event(released[slot])
                        local.copy_(tile, non_blocking=True)
                        ready[slot].record(upload)
                    compute.wait_event(ready[slot])
                update, _ = attention["f"](attention["ln"](local))
                local.add_(update)
                del update
                self._run_layer_tail(
                    local.view(-1, self.dim), fast_weights, mlp, fast_matrices, mlp_matrices,
                )
                if work is not None:
                    processed[slot].record(compute)
                    with torch.cuda.stream(download):
                        download.wait_event(processed[slot])
                        tile.copy_(local, non_blocking=True)
                        released[slot].record(download)
        if work is not None:
            compute.wait_stream(download)

    def _select_gaussians(self, opacity):
        cfg = self.config.model.gaussians
        prune_ratio = cfg.get("prune_ratio", 0.0)
        random_ratio = cfg.get("random_ratio", 0.0)
        if prune_ratio <= 0.0:
            return torch.arange(opacity.size(1), device=opacity.device)

        count = opacity.size(1)
        keep_count = int(prune_ratio * count)
        random_count = int((1 - prune_ratio) * random_ratio * count)
        sorted_indices = opacity.argsort(dim=1, descending=True).flatten()
        keep = sorted_indices[:keep_count]
        if random_count > 0:
            random_pick = torch.randperm(count - keep_count)[:random_count]
            keep = torch.cat((keep, sorted_indices[keep_count:][random_pick]))
        return keep

    def _decode_streamed(self, queries, virtual, h, w):
        views = tuple(view for group in queries for view in group)
        cfg = self.config.model.gaussians
        sh = (cfg.sh_degree + 1) ** 2
        fields = 11 + sh * 3
        p = self.patch_size
        pixels = views[0].size(0) * p ** 2
        weight = self.decoder[1].weight.to(torch.get_autocast_dtype("cuda"))
        device = weight.device
        scale_start = 3 + sh * 3
        attribute_weights = weight.view(p * p, fields, self.dim)
        scoring_weights = torch.cat((
            attribute_weights[:, :3], attribute_weights[:, scale_start:scale_start + 3],
            attribute_weights[:, -1:],
        ), dim=1).reshape(p * p * 7, self.dim)
        opacity = torch.empty((1, pixels * len(views), 1), device=device, dtype=weight.dtype)
        importance = torch.empty((pixels * len(views),), device=device, dtype=torch.float32)
        max_dist = self.config.model.get("max_dist", 500)
        max_scale = cfg.get("max_scaling", -1.2)
        for i, view in enumerate(views):
            tile = view.to(device, non_blocking=True)
            predicted = F.linear(self.decoder[0](tile), scoring_weights).reshape(pixels, 7)
            logits = predicted[:, -1] - 2.0
            distance = (predicted[:, :3].mean(dim=-1).sigmoid() * max_dist).float()
            scale = (predicted[:, 3:6] - 2.3).clamp(max=max_scale).float().amax(dim=-1).exp()
            focal_length = virtual["fxfycxcy"][0, i, :2].amax()
            # Use the source camera to estimate a conservative projected footprint.
            radius = focal_length * scale / distance.clamp_min(0.1)
            area = radius.square().clamp(max=pixels) + 0.3
            start = i * pixels
            opacity[0, start:start + pixels, 0].copy_(logits)
            importance[start:start + pixels].copy_(area * logits.float().sigmoid())
            del predicted, logits, distance, scale, radius, area, tile
        del scoring_weights

        keep = self._select_gaussians(opacity)
        # A splat whose center alpha is below the rasterizer's cutoff
        # cannot contribute anywhere in its footprint.
        above_cutoff = opacity[0, keep, 0].float() >= -math.log(254)
        visible = keep[above_cutoff]
        keep = visible if visible.numel() else keep[:1]
        del above_cutoff, visible
        # Bound the output allocation by dropping the dimmest selected splats first.
        # Cap the extra cutoff to keep stronger splats even when the budget is exceeded.
        target_count = (736 * 1024**2) // (4 * fields)
        if keep.numel() > target_count:
            logits = opacity[0, keep, 0].float()
            retain = logits >= -math.log(99)
            # Relax the alpha protection only when these splats alone exceed the budget.
            if retain.sum().item() > target_count:
                retain = logits >= -math.log(79)
            priority = importance[keep].masked_fill_(retain, float("inf"))
            limited = priority.topk(target_count, sorted=False).indices
            retain[limited] = True
            keep = keep[retain]
            del logits, priority, limited, retain
        del importance
        count = keep.numel()
        # Invert the global selection so each view can write its Gaussians
        # directly into their original positions in the compact output.
        ranks = torch.full((opacity.size(1),), -1, device=device, dtype=torch.int32)
        ranks.scatter_(0, keep, torch.arange(count, device=device, dtype=ranks.dtype))
        # Stage the selection metadata on the host before allocating the output.
        ranks = ranks.to("cpu")
        del keep, opacity
        torch.cuda.empty_cache()

        xyz = torch.empty((1, count, 3), device=device, dtype=torch.float32)
        feature = xyz.new_empty((1, count, sh, 3))
        scale = xyz.new_empty((1, count, 3))
        rotation = xyz.new_empty((1, count, 4))
        packed_opacity = xyz.new_empty((1, count, 1))
        for i, view in enumerate(views):
            ray_o, ray_d = compute_rays(
                virtual["fxfycxcy"][:, i:i + 1], virtual["c2w"][:, i:i + 1], h, w,
            )
            ray_o = ray_o[:, :, :, :1, :1].reshape(1, 1, 3)
            ray_d = rearrange(ray_d, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=p, pw=p)
            ray_offset = 0
            for group in view.split(1024):
                tile = group.to(device, non_blocking=True)
                count_in_tile = tile.size(0) * p * p
                raw = F.linear(self.decoder[0](tile), weight).reshape(1, count_in_tile, fields)
                depth = raw[..., :3].mean(dim=-1, keepdim=True).sigmoid() * self.config.model.get("max_dist", 500)
                positions = (ray_o + depth * ray_d[:, ray_offset:ray_offset + count_in_tile]).contiguous()
                scales = raw[..., 3 + sh * 3:6 + sh * 3] - 2.3
                scales.clamp_(max=cfg.get("max_scaling", -1.2))
                start = i * pixels + ray_offset
                end = start + count_in_tile
                tile_opacity = raw[..., -1:] - 2.0
                tile_ranks = ranks[start:end].to(device, non_blocking=True)
                _write_gaussian_rows[(triton.cdiv(count_in_tile, 32),)](
                    raw, positions, scales.contiguous(), tile_opacity, tile_ranks,
                    xyz, feature, scale, rotation, packed_opacity,
                    count_in_tile, sh * 3, fields, 32, triton.next_power_of_2(sh * 3),
                )
                ray_offset += count_in_tile
                del raw, positions, scales, depth, tile, tile_opacity, tile_ranks
            del ray_o, ray_d

        return dict(xyz=xyz, feature=feature, scale=scale, rotation=rotation, opacity=packed_opacity)

    def _reconstruct_streamed(self, input, virtual):
        # Depth estimation is used by the training loss only.
        _, num_input_views, _, h, w = input.image.shape
        num_virtual_views = virtual.c2w.size(1)
        num_img_tokens = (h // self.patch_size) * (w // self.patch_size)
        view_shape = (num_img_tokens, self.dim)
        view_bytes = num_img_tokens * self.dim * 4
        # Bound the resident input activations and stage the remaining views on the host.
        resident_views = min(num_input_views, max(1, (288 * 1024**2) // view_bytes))
        on_device = input.image.new_empty((resident_views, *view_shape), dtype=torch.float32)
        inputs = (on_device,)
        if resident_views < num_input_views:
            on_host = torch.empty((num_input_views - resident_views, *view_shape), dtype=torch.float32, device="cpu")
            inputs += (on_host,)
            del on_host
        views_per_group = max(1, (128 * 1024**2) // view_bytes)
        group_sizes = [
            min(views_per_group, num_virtual_views - start)
            for start in range(0, num_virtual_views, views_per_group)
        ]
        # PyTorch rounds pinned allocations up to powers of two.
        pinned_bytes = sum(1 << (size * view_bytes - 1).bit_length() for size in group_sizes)
        queries = ()
        if pinned_bytes <= 448 * 1024**2:
            try:
                queries = tuple(
                    torch.empty((size, *view_shape), dtype=on_device.dtype, device="cpu", pin_memory=True)
                    for size in group_sizes
                )
            except RuntimeError:
                queries = ()
        if not queries:
            queries = (on_device.new_empty((num_virtual_views, *view_shape)),)

        del on_device
        start = 0
        for group in inputs:
            end = start + group.size(0)
            cameras = {key: input[key][:, start:end] for key in ("fxfycxcy", "c2w")}
            self._tokenize_views(group, input.image[:, start:end], cameras)
            start = end
        start = 0
        for group in queries:
            end = start + group.size(0)
            cameras = {key: virtual[key][:, start:end] for key in ("fxfycxcy", "c2w")}
            if "input_indices" in virtual:
                indices = virtual["input_indices"][:, start:end].flatten().long()
                image_tile = input.image[:, indices]
            else:
                image_tile = virtual.image[:, start:end]
            self._tokenize_views(group, image_tile, cameras)
            del image_tile
            start = end
        del group

        torch.cuda.empty_cache()
        self._run_streamed_blocks(inputs, queries)
        del inputs
        torch.cuda.empty_cache()
        result = self._decode_streamed(queries, virtual, h, w)
        if queries[0].is_pinned():
            # Let the pinned allocator recycle these groups on the next reconstruction.
            torch.cuda.current_stream(input.image.device).synchronize()
        return result

    def _reconstruct_original(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        if self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear') # bv x 3 x h x w
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1) # bv x 1 x h x w
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype) # bv x 1 x h x w
     
        B, V, C, H, W = input['image'].shape
        input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
        virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)
        if 'input_indices' in virtual:
            idx = virtual['input_indices'].long().view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
            virtual['image'] = torch.gather(input['image'], dim=1, index=idx)
        
        input_c2w_local = sp_support.sp_input_broadcast_scatter(input['c2w'])
        posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
        posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
        for key in virtual:
            virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        B, V, C, H, W = posed_input.size()
        posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
        model_input = torch.cat((posed_input, posed_query), dim=1)

        # Start Model Forward
        image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
        _, N_patches, D = image_tokens.shape
        image_tokens = image_tokens.reshape(-1, (num_input_views + num_virtual_views) * N_patches, D)
        image_tokens = self.input_layernorm(image_tokens)
          
        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens
        if self.ttt_scan == "ar":
            ttt_config = ar_ttt_op(
                update_minibatch=num_img_tokens * self.config.model.get("miniupdate_views", 4) // sp_world_size,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        elif self.ttt_scan == "full":
            ttt_config = full_ttt_op(
                update_minibatch=num_input_tokens,
                apply_only_minibatch=0,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        info = {
            "num_img_tokens": num_img_tokens,
            "num_input_tokens": num_input_tokens,
            "num_target_tokens": num_target_tokens,
            "ttt_config": ttt_config
        }

        for i in range(self.num_layers):
            image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)
        
        input_tokens, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)     
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        # Align position to each ray
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz_local = xyz.clone()
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        # Save local xyz and opacity for loss computation
        opacity_local = opacity.clone()  

        # Gather Gaussians for the same sequence for rendering
        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
     
        # Gaussian Pruning
        threshold = None
        keep_idx = None
        gaussian_usage = (opacity.sigmoid() > self.config.get('usage_threshold', 0.001)).float().mean(dim=1).squeeze(-1) # (B,)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64: # assuming batch size is 1
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)

            random_ratio = (1 - prune_ratio) * random_ratio
            keepnum = int(prune_ratio * xyz.size(1))
            sort_idx = opacity.argsort(dim=1, descending=True)
            keep_idx = sort_idx[:, :keepnum]
            rest_idx = sort_idx[:, keepnum:]
            if random_ratio > 0.0:
                randnum = int(random_ratio * xyz.size(1))
                rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
            xyz = xyz.gather(1, keep_idx.expand(-1, -1, xyz.size(2)))
            features = features.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, features.size(2), features.size(3)))
            scaling = scaling.gather(1, keep_idx.expand(-1, -1, scaling.size(2)))
            rotation = rotation.gather(1, keep_idx.expand(-1, -1, rotation.size(2)))
            opacity = opacity.gather(1, keep_idx.expand(-1, -1, opacity.size(2)))

        return dict(xyz=xyz.float(), feature=features.float(), scale=scaling.float(), rotation=rotation.float(), opacity=opacity.float())
    def save_gaussian_ply(self, gaussian_dict, save_path, opacity_threshold=None):
        """
        Adapted from the original 3D GS implementation
        https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py
        """
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float() # (N, 3)
        normal = torch.zeros_like(xyz) # (N, 3)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float() # (N, (sh_degree+1)**2, 3)
        f_dc = feature[:, 0].contiguous() # (N, 3)
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1) # (N, 3*(sh_degree+1)**2-3)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float() # (N, 3)
        opacity = gaussian_dict["opacity"].detach().cpu().float() # (N, 1)
        rotation = gaussian_dict["rotation"].detach().cpu().float() # (N, 4)
        attributes = np.concatenate([xyz.numpy(), 
                                     normal.numpy().astype(np.uint8),
                                     f_dc.numpy(),
                                     f_rest_full.numpy(),
                                     opacity.numpy(),
                                     scale.numpy(),
                                     rotation.numpy()
                                    ], axis=1)
        if opacity_threshold is not None:                             
            attributes = attributes[opacity.squeeze(-1).sigmoid().numpy() > opacity_threshold]
        attribute_list = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attribute_list += ['f_dc_{}'.format(i) for i in range(f_dc.shape[1])]
        attribute_list += ['f_rest_{}'.format(i) for i in range(f_rest_full.shape[1])]
        attribute_list += ['opacity']
        attribute_list += ['scale_{}'.format(i) for i in range(scale.shape[1])]
        attribute_list += ['rot_{}'.format(i) for i in range(rotation.shape[1])]
        dtype_full = [(attribute, 'f4') for attribute in attribute_list]
        dtype_full[3:6] = [(attribute, 'u1') for attribute in attribute_list[3:6]]
        elements = np.empty(attributes.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(save_path)
    
    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num = 8):
        """
        Interpolate input frames and save rendered video
        input_intr: (V, 4), (fx, fy, cx, cy)
        input_c2ws: (V, 4, 4)
        """
        import cv2
        import subprocess
        V = input_intr.shape[0]
        device = input_intr.device
        input_intr = input_intr.detach().cpu().float()
        input_c2ws = input_c2ws.detach().cpu().float()

        input_intr_mat = torch.zeros((V, 3, 3))
        input_intr_mat[:, 0, 0] = input_intr[:, 0]
        input_intr_mat[:, 1, 1] = input_intr[:, 1]
        input_intr_mat[:, 0, 2] = input_intr[:, 2]
        input_intr_mat[:, 1, 2] = input_intr[:, 3]
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0) # wrap around
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0) # wrap around
        c2ws, intr_mat, _ = camera_utils.get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition = insert_frame_num)
        V = c2ws.shape[0]
        c2ws_mat = torch.eye(4).unsqueeze(0).repeat(V, 1, 1)
        c2ws_mat[:, :3, :4] = c2ws
        intr_fxfycxcy = torch.zeros(V, 4)
        intr_fxfycxcy[:, 0] = intr_mat[:, 0, 0]
        intr_fxfycxcy[:, 1] = intr_mat[:, 1, 1]
        intr_fxfycxcy[:, 2] = intr_mat[:, 0, 2]
        intr_fxfycxcy[:, 3] = intr_mat[:, 1, 2]
        c2ws_mat = c2ws_mat.to(device)
        intr_fxfycxcy = intr_fxfycxcy.to(device)

        xyz = gaussian_dict["xyz"].detach().float().to(device) # (N, 3)
        feature = gaussian_dict["feature"].detach().float().to(device) # (N, (sh_degree+1)**2, 3)
        scale = gaussian_dict["scale"].detach().float().to(device) # (N, 3)
        rotation = gaussian_dict["rotation"].detach().float().to(device) # (N, 4)
        opacity = gaussian_dict["opacity"].detach().float().to(device) # (N, 1)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(xyz, feature, scale, rotation, opacity,
                                                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                                                    self.config.model.gaussians.sh_degree,
                                                    self.config.model.get("near_plane", 0.1),
                                                    self.config.model.get("far_plane", 10000000000.0))
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy() # (H, W, 3)
                rendering = (rendering * 255).astype(np.uint8)
                rendering = cv2.cvtColor(rendering, cv2.COLOR_RGB2BGR)
                renderings.append(rendering)
        tmp_save_path = save_path.replace(".mp4", "_tmp.mp4")
        video_writer = cv2.VideoWriter(tmp_save_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        for r in renderings:
            video_writer.write(r)
        video_writer.release()
        subprocess.run(f"ffmpeg -y -i {tmp_save_path} -vcodec libx264 -f mp4 {save_path} -loglevel quiet", shell=True) 
        os.remove(tmp_save_path)

    def save_evaluations(self, save_dir, output_dict, batch):
        import torchvision

        input_images = output_dict["input"]["image"] # (B, Vin, 3, H, W)
        target_images = output_dict["target"]["image"] # (B, V, 3, H, W)
        renderings = output_dict["render"]["render"] # (B, V, H, W, 3)
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"] # (B,)
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)

            # evaluation metrics
            psnr = compute_psnr(renderings[i], target_images[i]) # (V,)
            ssim = compute_ssim(renderings[i], target_images[i]) # (V,)
            lpips = compute_lpips(renderings[i], target_images[i]) # (V,)
            with open(os.path.join(scene_dir, "metrics.csv"), "w") as f:
                f.write("index, psnr, ssim, lpips\n")
                for j in range(V):
                    f.write(f"{j}, {psnr[j].item()}, {ssim[j].item()}, {lpips[j].item()}\n")
                f.write(f"mean, {psnr.mean().item()}, {ssim.mean().item()}, {lpips.mean().item()}\n")
                f.write(f"gaussian_usage, {gaussian_usage[i].item()}\n")
                f.close()
            print(f'uid: {uid}, psnr: {psnr.mean().item()}, ssim: {ssim.mean().item()}, lpips: {lpips.mean().item()}')

            if self.config.get('metrics_only', True):
                continue

            # save images
            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3) # (3, H, Vin*W)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)

            # save gaussian ply
            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)

            # save input traj video
            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)