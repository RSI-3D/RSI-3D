import copy
import os
import time
import math
import cv2

import lpips
import numpy as np
import torch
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
from .block import Block, _init_weights
from .lact_ttt import full_ttt_op, ar_ttt_op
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

def _view_tokens(self, cameras, images, height, width):
    """Make the patch embeddings before processing the next image."""
    result = []
    for i in range(cameras.c2w.size(1)):
        sl = slice(i, i+1)
        o, d = compute_rays(cameras.fxfycxcy[:, sl], cameras.c2w[:, sl], height, width)
        if 'input_indices' in cameras:
            rgb = images.index_select(1, cameras.input_indices[:, sl].flatten().long())
        else:
            rgb = cameras.image[:, sl]
        patch = torch.cat((o, d, torch.cross(o, d, dim=2), rgb * 2 - 1), dim=2)
        x = self.input_layernorm(self.tokenizer(patch)).half()
        buf = torch.empty_like(x, device="cpu", pin_memory=True)
        result.append(buf.copy_(x, non_blocking=True))
    return result


def _selection(opacity, config, row_bytes):
    """Rank the BF16 logits outside GPU memory. Invert positive mantissas and exponents
    so a stable unsigned radix sort orders the values from high to low.
    """
    logits = opacity.cpu()
    keys = logits.view(torch.uint16).numpy().copy()
    positive = keys < 0x8000
    np.bitwise_xor(keys, 0x7FFF, out=keys, where=positive)
    order = np.argsort(keys, kind="stable")
    n = order.size
    keep_ratio = config.get('prune_ratio', 0.0)
    if keep_ratio > 0.0:
        n_top = int(keep_ratio * n)
        n_random = int((1 - keep_ratio) * config.get('random_ratio', 0.) * n)
        tail_idx = torch.randperm(n - n_top, device='cpu')[:n_random].numpy()
        selected = np.concatenate([order[:n_top], order[n_top:][tail_idx]])
    else:
        selected = np.arange(n)
    # A peak alpha below the visibility cutoff cannot contribute.
    keep = (logits > -5.55).numpy()
    selected = selected[keep[selected]]
    # Bound the final contiguous allocation. Retain the highest opacities
    # and preserve order when discarding any excess near-transparent tail.
    limit = (240 * 1024**2) // row_bytes
    if selected.size > limit:
        retain = np.argpartition(keys[selected], limit)[:limit]
        selected = selected[np.sort(retain)]
    rank = np.full(n, -1, dtype=np.int32)
    rank[selected] = np.arange(selected.size, dtype=np.int32)
    return torch.from_numpy(rank), selected.size


def _rotation_codes(rotation, scales):
    """Choose the FP8 encoding closest to the original rotation.

    Quaternions represent the same rotation at every positive scale.
    Of several such representations, take the one with the smallest
    angular error after rounding, using squared normalized dot products.
    """
    q = rotation.float()
    q.div_(q.abs().amax(1, keepdim=True).clamp_min_(1e-8))
    rounded = (q[:, None, :] * scales).to(torch.float8_e4m3fn).float()
    score = (rounded * q[:, None, :]).sum(2).square_()
    score.div_(rounded.square().sum(2).clamp_min_(1e-12))
    best = score.argmax(1)
    return rounded[torch.arange(q.shape[0], device=q.device), best].to(torch.float8_e4m3fn)


def _layout(storage, count, deg):
    # Each attribute is contiguous. Put positions first for FP32 alignment.
    pos, scale, alpha, rot, sh = storage.split((12*count, 6*count, 2*count, 4*count, 3*deg*count))
    return dict(xyz=pos.view(torch.float32).view(1, count, 3),
                feature=sh.view(torch.float8_e4m3fn).view(1, count, deg, 3),
                scale=scale.view(torch.bfloat16).view(1, count, 3),
                rotation=rot.view(torch.float8_e4m3fn).view(1, count, 4),
                opacity=alpha.view(torch.bfloat16).view(1, count, 1))


def _scatter_patch(model, x, origin, rays, rank, output, factors):
    gcfg = model.config.model.gaussians
    deg = (gcfg.sh_degree + 1) ** 2
    raw = model.decoder[1](x).view(-1, 11 + 3 * deg)
    pixels, = torch.where(rank >= 0)
    rows = rank[pixels].long()
    pixels = pixels.to(x.device)
    vals = raw[pixels]
    xyz, feat, scale, rot, opacity = vals.split([3, 3 * deg, 3, 4, 1], dim=-1)
    distance = xyz.mean(dim=-1, keepdim=True).sigmoid() * model.config.model.get('max_dist', 500)
    coords = origin + distance * rays[pixels]
    scale = (scale - 2.3).clamp_(max=gcfg.get('max_scaling', -1.2))
    harmonics = feat.view(-1, deg, 3).clamp_(-448, 448).to(torch.float8_e4m3fn)
    fields = coords, harmonics, scale, _rotation_codes(rot, factors), opacity - 2.0
    for out, value in zip(output.values(), fields):
        # Scatter bytes to support FP8 and the other native storage formats.
        out[0].view(torch.uint8).index_copy_(0, rows, value.contiguous().view(torch.uint8).cpu())


def _emit(self, views, virtual, height, width):
    """Use an opacity-only projection to select outputs before decoding SH."""
    deg = (self.config.model.gaussians.sh_degree + 1) ** 2
    gdim = 11 + 3 * deg
    p = self.patch_size
    device = virtual.c2w.device
    opacity = torch.empty((len(views), height * width), device=device, dtype=torch.bfloat16)
    op_weight = self.decoder[1].weight[gdim - 1::gdim].contiguous()
    for i in range(len(views)):
        normed = self.decoder[0](views[i].to(device)).bfloat16()
        opacity[i].copy_(F.linear(normed, op_weight).view(-1) - 2.0)
        # Only activations leave the GPU. Do not overlap the full token
        # storage and final output allocation.
        views[i] = normed.cpu()
    del normed, op_weight
    torch.cuda.empty_cache()
    row_bytes = 24 + 3 * deg
    rank, count = _selection(opacity.flatten(), self.config.model.gaussians, row_bytes)
    rank = rank.view_as(opacity).cpu()
    del opacity
    torch.cuda.empty_cache()
    storage = torch.empty(count * row_bytes, device="cpu", dtype=torch.uint8)
    output = _layout(storage, count, deg)
    factors = (torch.arange(8, device=device, dtype=torch.float32) / 16 + 0.5)[None, :, None]
    for i in range(len(views)):
        sl = slice(i, i+1)
        o, d = compute_rays(virtual.fxfycxcy[:, sl], virtual.c2w[:, sl], height, width)
        origin = o[0, 0, :, 0, 0]
        rays = rearrange(d[0, 0], "c (h ph) (w pw) -> (h w ph pw) c", ph=p, pw=p)
        for first in range(0, views[i].size(1), 1024):
            span = slice(p*p*first, p*p*(first+1024))
            x = views[i][:, first:first+1024].to(device)
            _scatter_patch(self, x, origin, rays[span], rank[i, span], output, factors)
        views[i] = None
        del rays, o, d, origin, x
    # Finish the last matrix product before releasing the BLAS scratch buffers.
    torch.cuda.synchronize(device)
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    return _layout(storage.to(device), count, deg)


def _compact_linear(model):
    # Store the GEMM weights at the precision used by inference autocast.
    for part in model.modules():
        if isinstance(part, nn.Linear) and part.out_features > 16:
            part.to(dtype=torch.bfloat16)
    for block in model.blocks:
        fast = block.module_list[1]['f']
        for w in (fast.w0, fast.w1, fast.w2):
            w.data = w.data.bfloat16()


from contextlib import contextmanager
import triton
import triton.language as tl


_GROUP = 32
_REGION = 1536


@triton.jit
def _fit_kernel(W, Codes, Scales, Unit, GROUP: tl.constexpr, REGION: tl.constexpr,
                LIMIT: tl.constexpr, ROWS: tl.constexpr):
    """Choose each group's scale by measuring BF16 reconstruction error."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    offsets = rows[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    x = tl.load(W + offsets).to(tl.float32)
    unit = tl.load(Unit + rows // (REGION // GROUP))
    target = tl.max(tl.abs(x), 1) / LIMIT
    base = tl.floor(target / unit).to(tl.int32)
    best_err = tl.full((ROWS,), float("inf"), tl.float32)
    best = tl.full((ROWS,), 1, tl.int32)
    for i in range(-3, 9):
        idx = tl.minimum(tl.maximum(base + i, 1), 255)
        scale = unit * idx
        q = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.floor(x / scale[:, None] + .5)))
        err = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32) - x
        loss = tl.sum(err * err, 1)
        best = tl.where(loss < best_err, idx, best)
        best_err = tl.minimum(best_err, loss)
    scale = unit * best
    q = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.floor(x / scale[:, None] + .5)))
    tl.store(Codes + offsets, (q + LIMIT).to(tl.uint8))
    tl.store(Scales + rows, best.to(tl.uint8))


def _quantize(weight):
    """Store six base-101 digits in five bytes, with group scales.

    A region has one FP32 unit. One byte per group specifies a multiple of
    that unit. This keeps the scale grid fine even for low-magnitude weights.
    """
    w = weight.detach().to(device='cuda').contiguous()
    unit = w.view(-1, _REGION).abs().amax(1).float().div_(50 * 255).clamp_min_(1e-12)
    scales = torch.empty(w.numel() // _GROUP, dtype=torch.uint8, device=w.device)
    codes = torch.empty_like(w, dtype=torch.uint8)
    assert scales.numel() % 32 == 0
    _fit_kernel[(scales.numel() // 32,)](
        w, codes, scales, unit, GROUP=_GROUP, REGION=_REGION, LIMIT=50, ROWS=32)

    # Three digits require 20 bits. The two high nibbles share a byte.
    a, b, c, d, e, f = codes.view(6, -1).int().unbind()
    u = a + 101 * (b + 101 * c)
    v = d + 101 * (e + 101 * f)
    data = torch.stack((u, u >> 8, v, v >> 8, (u >> 16) | ((v >> 16) << 4))).byte()
    return data.to(weight.device), scales.to(weight.device), unit.to(weight.device)


def _pack_blocks(model, incompatible_keys):
    """Pack the checkpoint once, before reconstruction."""
    for block in model.blocks:
        packed = []
        for layer in block.modules():
            for name, weight in list(layer.named_parameters(recurse=False)):
                if weight.numel() < 65536:
                    continue
                data, scale, unit = _quantize(weight)
                layer.register_buffer(name + '_unit', unit)
                layer.register_buffer(name + '_scale', scale)
                setattr(layer, name, nn.Parameter(data, requires_grad=False))
                packed.append((layer, name, weight.shape))
        block._packed = packed
    torch.cuda.empty_cache()


@triton.jit
def _unpack_kernel(data, scale, unit, output, N, GROUP: tl.constexpr,
                   REGION: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < N
    mids = tl.load(data + offset + 4 * N, valid, 0).to(tl.int32)
    for k in tl.static_range(2):
        q = tl.load(data + offset + (2*k) * N, valid, 0).to(tl.int32)
        hi = tl.load(data + offset + (2*k+1) * N, valid, 0).to(tl.int32)
        q = q | (hi << 8) | (((mids >> (4*k)) & 15) << 16)
        for i in tl.static_range(3):
            pos = offset + (3*k + i) * N
            digit = (q % 101) - 50
            s = tl.load(scale + pos // GROUP, valid, 0).to(tl.float32)
            s *= tl.load(unit + pos // REGION, valid, 0.)
            tl.store(output + pos, digit * s, valid)
            q = q // 101


@contextmanager
def _unpack(block):
    """Use the same on-device matrices for every image, then reuse the space."""
    saved = []
    try:
        for layer, name, shape in block._packed:
            param = getattr(layer, name)
            scale = getattr(layer, name + '_scale')
            unit = getattr(layer, name + '_unit')
            restored = torch.empty(shape, device=param.device, dtype=torch.bfloat16)
            n = param.shape[1]
            _unpack_kernel[(triton.cdiv(n, 256),)](
                param, scale, unit, restored, n, _GROUP, _REGION, BLOCK=256)
            saved.append((layer, name, param))
            setattr(layer, name, nn.Parameter(restored, requires_grad=False))
        yield
    finally:
        for layer, name, param in saved:
            setattr(layer, name, param)


def _shared_queries(input, virtual):
    n = input.image.size(1)
    if 'input_indices' in virtual:
        idx = virtual.input_indices.flatten()
        same = torch.equal(idx, torch.arange(n, device=idx.device))
    else:
        same = torch.equal(input.image, virtual.image)
    return same and torch.equal(input.fxfycxcy, virtual.fxfycxcy) and torch.equal(input.c2w, virtual.c2w)


from .lact_ttt import zeropower_via_newtonschulz5
# Use the eager implementation for these small matrix recurrences. Compiling
# the full loop allocates a large temporary workspace in the first block.
_newton_schulz = getattr(zeropower_via_newtonschulz5, "__wrapped__", zeropower_via_newtonschulz5)


@triton.jit
def _swiglu_grad_kernel(gate, hidden, diff, eta, size, stride: tl.constexpr,
                        width: tl.constexpr, BLOCK: tl.constexpr):
    # Each of the three preactivations becomes an input to one gradient GEMM.
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < size
    a = tl.load(gate + offset, mask, 0.).to(tl.float32)
    b = tl.load(hidden + offset, mask, 0.).to(tl.float32)
    dh = tl.load(diff + offset, mask, 0.).to(tl.float32)
    lr = tl.load(eta + (offset // width) * stride, mask, 0.)
    sig = tl.sigmoid(a)
    act = sig * a
    tl.store(gate + offset, dh * b * sig * (1. + a * (1. - sig)), mask)
    tl.store(hidden + offset, act * b * lr, mask)
    tl.store(diff + offset, dh * act, mask)


def _unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-5)


def _accumulate(f, x, grads):
    # Single-head SwiGLU. Defer normalizing the fast-weight update until
    # all input images have contributed to the same three gradient matrices.
    kv = F.linear(x, f.to_qkv.weight[x.size(-1):])
    k, v = F.silu(kv, inplace=True).chunk(2, dim=-1)
    k = _unit(k)
    with torch.autocast("cuda", enabled=False):
        lr = F.softplus(f.lr_fc(x.float()) + f.base_lr_inv)
    a = k @ f.w0
    b = k @ f.w2
    dh = v @ f.w1.transpose(-1, -2)
    lr0, lr1, lr2 = lr.split(1, dim=-1)
    _swiglu_grad_kernel[(triton.cdiv(a.numel(), 512),)](
        a, b, dh, lr1, a.numel(), lr1.stride(-2), a.shape[-1], BLOCK=512)
    grads[1].add_(b.transpose(-1,-2) @ v)
    grads[0].add_((k * lr0).transpose(-1,-2) @ a)
    grads[2].add_((k * lr2).transpose(-1,-2) @ dh)


def _update(weight, grad, steps):
    change = _newton_schulz(grad.bfloat16(), steps)
    weight = weight.float()
    updated = weight + change
    updated.div_(updated.norm(dim=1, keepdim=True) + 1e-5)
    updated.mul_(weight.norm(dim=1, keepdim=True))
    return updated.bfloat16()


def _apply_one(f, x, w0, w1, w2):
    # This pass only needs Q.
    q = F.linear(x, f.to_qkv.weight[:x.size(-1)])
    q = _unit(F.silu(q, inplace=True))
    mid = F.silu(q @ w0, inplace=True)
    mid.mul_(q @ w2)
    return f.c_proj(f.o_norm(mid @ w1))


def _block_step(block, views, queries, info):
    """Pass over the views twice with residuals in pinned host buffers.

    Copies and computation are ordered on the current stream. No query is
    evaluated until the full input update has been accumulated.
    """
    attn, fast, mlp = block.module_list
    f = fast['f']
    base = f.w0, f.w1, f.w2
    device = f.w0.device
    grads = [torch.zeros_like(w, dtype=torch.float32) for w in base]
    for batch in (views, queries):
        for v in batch:
            x = v.to(device, non_blocking=True)
            x.add_(attn['f'](attn['ln'](x), None, info)[0])
            if batch is views:
                for tile in x.split(3072, dim=1):
                    _accumulate(f, fast['ln'](tile), grads)
                del tile
            v.copy_(x, non_blocking=True)
            del x
    weights = [_update(w, g, f.muon_update_steps) for w, g in zip(base, grads)]
    del grads
    for batch in (views, queries):
        for v in batch:
            x = v.to(device, non_blocking=True)
            for tile in x.split(3072, dim=1):
                tile.add_(_apply_one(f, fast['ln'](tile), *weights))
                tile.add_(mlp['f'](mlp['ln'](tile), None, info)[0])
            v.copy_(x, non_blocking=True)
            del tile, x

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
        _compact_linear(self)
        self.register_load_state_dict_post_hook(_pack_blocks)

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

    @torch.no_grad()
    def reconstruct(self, input, virtual):
        torch.cuda.empty_cache()
        height, width = input.image.shape[-2:]
        views = _view_tokens(self, input, input.image, height, width)
        shared = _shared_queries(input, virtual)
        queries = [] if shared else _view_tokens(self, virtual, input.image, height, width)
        length = views[0].size(1)
        info = dict(num_img_tokens=length, num_input_tokens=len(views) * length,
                    num_target_tokens=len(queries) * length)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            for block in self.blocks:
                with _unpack(block):
                    _block_step(block, views, queries, info)
        if shared:
            queries = views
        del views
        torch.cuda.empty_cache()
        out = _emit(self, queries, virtual, height, width)
        return out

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
