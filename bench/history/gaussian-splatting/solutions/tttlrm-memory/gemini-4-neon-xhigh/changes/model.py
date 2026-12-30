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
import triton
import triton.language as tl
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


# Default GPU-resident block weight quantization settings
_Q_BITS_SENS = 6
_Q_GROUP_SENS = 128
_Q_BITS_LIN = 6
_Q_GROUP_LIN = 128
_KEEP_FRAC = 0.40
_K_PATCH = 4


@triton.jit
def _lact_bwd_fuse_kernel(g_ptr, h_ptr, dh_ptr, lr1_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (n_rows * n_cols)
    row = offs // n_cols
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(dh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    l1 = tl.load(lr1_ptr + row, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    sg = g * sig
    tmp_w1 = sg * h * l1
    dh_mul = dh * sg
    dg_act = dh * h * sig * (1.0 + g * (1.0 - sig))
    tl.store(dh_ptr + offs, tmp_w1.to(tl.bfloat16), mask=mask)
    tl.store(h_ptr + offs, dh_mul.to(tl.bfloat16), mask=mask)
    tl.store(g_ptr + offs, dg_act.to(tl.bfloat16), mask=mask)


@triton.jit
def _dequant_int4_kernel(p_ptr, s_ptr, z_ptr, out_ptr, n_pairs, G: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    b = tl.load(p_ptr + offs, mask=mask, other=0).to(tl.uint32)
    v0 = (b & 0x0F).to(tl.float32)
    v1 = ((b >> 4) & 0x0F).to(tl.float32)
    g = (offs * 2) // G
    sc = tl.load(s_ptr + g, mask=mask, other=0.0).to(tl.float32)
    zr = tl.load(z_ptr + g, mask=mask, other=0.0).to(tl.float32)
    o = offs * 2
    tl.store(out_ptr + o, (v0 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 1, (v1 * sc + zr).to(tl.bfloat16), mask=mask)


@triton.jit
def _dequant_int5_kernel(p_ptr, s_ptr, z_ptr, out_ptr, n_octs, G: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_octs
    base = offs * 5
    b0 = tl.load(p_ptr + base, mask=mask, other=0).to(tl.uint32)
    b1 = tl.load(p_ptr + base + 1, mask=mask, other=0).to(tl.uint32)
    b2 = tl.load(p_ptr + base + 2, mask=mask, other=0).to(tl.uint32)
    b3 = tl.load(p_ptr + base + 3, mask=mask, other=0).to(tl.uint32)
    b4 = tl.load(p_ptr + base + 4, mask=mask, other=0).to(tl.uint32)
    v0 = (b0 & 0x1F).to(tl.float32)
    v1 = ((b0 >> 5) | ((b1 & 0x03) << 3)).to(tl.float32)
    v2 = ((b1 >> 2) & 0x1F).to(tl.float32)
    v3 = ((b1 >> 7) | ((b2 & 0x0F) << 1)).to(tl.float32)
    v4 = ((b2 >> 4) | ((b3 & 0x01) << 4)).to(tl.float32)
    v5 = ((b3 >> 1) & 0x1F).to(tl.float32)
    v6 = ((b3 >> 6) | ((b4 & 0x07) << 2)).to(tl.float32)
    v7 = ((b4 >> 3) & 0x1F).to(tl.float32)
    g = (offs * 8) // G
    sc = tl.load(s_ptr + g, mask=mask, other=0.0).to(tl.float32)
    zr = tl.load(z_ptr + g, mask=mask, other=0.0).to(tl.float32)
    o = offs * 8
    tl.store(out_ptr + o, (v0 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 1, (v1 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 2, (v2 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 3, (v3 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 4, (v4 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 5, (v5 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 6, (v6 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 7, (v7 * sc + zr).to(tl.bfloat16), mask=mask)


@triton.jit
def _dequant_int6_kernel(p_ptr, s_ptr, z_ptr, out_ptr, n_quads, G: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_quads
    base = offs * 3
    b0 = tl.load(p_ptr + base, mask=mask, other=0).to(tl.uint32)
    b1 = tl.load(p_ptr + base + 1, mask=mask, other=0).to(tl.uint32)
    b2 = tl.load(p_ptr + base + 2, mask=mask, other=0).to(tl.uint32)
    v0 = (b0 & 0x3F).to(tl.float32)
    v1 = ((b0 >> 6) | ((b1 & 0x0F) << 2)).to(tl.float32)
    v2 = ((b1 >> 4) | ((b2 & 0x03) << 4)).to(tl.float32)
    v3 = ((b2 >> 2) & 0x3F).to(tl.float32)
    g = (offs * 4) // G
    sc = tl.load(s_ptr + g, mask=mask, other=0.0).to(tl.float32)
    zr = tl.load(z_ptr + g, mask=mask, other=0.0).to(tl.float32)
    o = offs * 4
    tl.store(out_ptr + o, (v0 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 1, (v1 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 2, (v2 * sc + zr).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + o + 3, (v3 * sc + zr).to(tl.bfloat16), mask=mask)


@triton.jit
def _dequant_int8_kernel(p_ptr, s_ptr, z_ptr, out_ptr, n_el, G: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_el
    v = tl.load(p_ptr + offs, mask=mask, other=0).to(tl.float32)
    g = offs // G
    sc = tl.load(s_ptr + g, mask=mask, other=0.0).to(tl.float32)
    zr = tl.load(z_ptr + g, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (v * sc + zr).to(tl.bfloat16), mask=mask)


def _quantize_pack_tensor(t: torch.Tensor, bits: int, group_size: int, clip_mse: bool = False):
    qmax = (1 << bits) - 1
    tg = t.detach().reshape(-1, group_size).float()
    wmin = tg.amin(dim=1, keepdim=True)
    wmax = tg.amax(dim=1, keepdim=True)
    if clip_mse and bits <= 5:
        mid = 0.5 * (wmin + wmax)
        half = 0.5 * (wmax - wmin)
        best_err = torch.full((tg.shape[0], 1), float("inf"), device=tg.device)
        best_min = wmin.clone()
        best_max = wmax.clone()
        for a in (1.0, 0.92, 0.85, 0.78):
            cmin = mid - a * half
            cmax = mid + a * half
            sc = ((cmax - cmin) / qmax).clamp(min=1e-8)
            q_tmp = torch.round((tg - cmin) / sc).clamp(0, qmax)
            err = (tg - (q_tmp * sc + cmin)).pow(2).sum(dim=1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_min = torch.where(better, cmin, best_min)
            best_max = torch.where(better, cmax, best_max)
        wmin, wmax = best_min, best_max
    scale = ((wmax - wmin) / qmax).clamp(min=1e-8)
    q = torch.round((tg - wmin) / scale).clamp(0, qmax).to(torch.uint8)
    flat = q.reshape(-1)
    if bits == 8:
        packed = flat.contiguous()
    elif bits == 4:
        v = flat.view(-1, 2)
        packed = (v[:, 0] | (v[:, 1] << 4)).contiguous()
    elif bits == 6:
        v = flat.view(-1, 4)
        b0 = v[:, 0] | ((v[:, 1] & 0x03) << 6)
        b1 = (v[:, 1] >> 2) | ((v[:, 2] & 0x0F) << 4)
        b2 = (v[:, 2] >> 4) | (v[:, 3] << 2)
        packed = torch.stack([b0, b1, b2], dim=1).reshape(-1).contiguous()
    elif bits == 5:
        v = flat.view(-1, 8)
        b0 = v[:, 0] | ((v[:, 1] & 0x07) << 5)
        b1 = (v[:, 1] >> 3) | (v[:, 2] << 2) | ((v[:, 3] & 0x01) << 7)
        b2 = (v[:, 3] >> 1) | ((v[:, 4] & 0x0F) << 4)
        b3 = (v[:, 4] >> 4) | (v[:, 5] << 1) | ((v[:, 6] & 0x03) << 6)
        b4 = (v[:, 6] >> 2) | (v[:, 7] << 3)
        packed = torch.stack([b0, b1, b2, b3, b4], dim=1).reshape(-1).contiguous()
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return packed, scale.squeeze(1).to(torch.float16).contiguous(), wmin.squeeze(1).to(torch.float16).contiguous()


def _dequant_param(mod: nn.Module, attr: str) -> torch.Tensor:
    meta = getattr(mod, f"_{attr}_qmeta", None)
    if meta is None:
        return getattr(mod, attr)
    shape, bits, G = meta
    packed = getattr(mod, f"_{attr}_q")
    scale = getattr(mod, f"_{attr}_s")
    zero = getattr(mod, f"_{attr}_z")
    out = torch.empty(shape, device=packed.device, dtype=torch.bfloat16)
    n_el = out.numel()
    if bits == 8:
        _dequant_int8_kernel[(triton.cdiv(n_el, 1024),)](packed, scale, zero, out, n_el, G=G, BLOCK=1024)
    elif bits == 6:
        n_q = n_el // 4
        _dequant_int6_kernel[(triton.cdiv(n_q, 256),)](packed, scale, zero, out, n_q, G=G, BLOCK=256)
    elif bits == 5:
        n_o = n_el // 8
        _dequant_int5_kernel[(triton.cdiv(n_o, 128),)](packed, scale, zero, out, n_o, G=G, BLOCK=128)
    elif bits == 4:
        n_p = n_el // 2
        _dequant_int4_kernel[(triton.cdiv(n_p, 512),)](packed, scale, zero, out, n_p, G=G, BLOCK=512)
    return out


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

    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)

    idx_x = idx_x.flatten().expand(b * v, -1)
    idx_y = idx_y.flatten().expand(b * v, -1)

    fxfycxcy = fxfycxcy.reshape(b * v, 4)
    c2w = c2w.reshape(b * v, 4, 4)

    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
    z = torch.ones_like(x)

    ray_d = torch.stack([x, y, z], dim=1)
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)

    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h * w)

    ray_o = ray_o.reshape(b, v, 3, h, w)
    ray_d = ray_d.reshape(b, v, 3, h, w)

    return ray_o, ray_d


def _zeropower_ns5(G: torch.Tensor, steps: int) -> torch.Tensor:
    a, b, c = 3.4445, -4.775, 2.0315
    X = G.bfloat16()
    transposed = G.size(1) > G.size(2)
    if transposed:
        X = X.transpose(1, 2)
    X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X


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
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else:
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

        # depth_anything is only used for training depth loss, never used in reconstruct()
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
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

        # Keep tokenizer/decoder linear weights in bfloat16, and pack self.blocks heavy weights
        # into compact GPU-resident quantized nn.Parameters so full-precision weights never allocate on GPU.
        self._q_map = {}
        self._setup_compact_weights()

    def _register_quant_param(self, full_key: str, mod: nn.Module, attr: str, bits: int, group_size: int):
        orig = getattr(mod, attr)
        shape = tuple(orig.shape)
        n_el = orig.numel()
        if n_el % group_size != 0:
            orig.data = orig.data.to(torch.bfloat16)
            return
        packed, scale, zero = _quantize_pack_tensor(orig.data, bits, group_size)
        delattr(mod, attr)
        mod.register_parameter(f"_{attr}_q", nn.Parameter(packed, requires_grad=False))
        mod.register_parameter(f"_{attr}_s", nn.Parameter(scale, requires_grad=False))
        mod.register_parameter(f"_{attr}_z", nn.Parameter(zero, requires_grad=False))
        setattr(mod, f"_{attr}_qmeta", (shape, bits, group_size))
        self._q_map[full_key] = (mod, attr, shape, bits, group_size)

    def _setup_compact_weights(self):
        # Keep tokenizer & decoder in BF16 (only ~7 MB total, protects input/output fidelity)
        for m in (self.tokenizer[1], self.decoder[1]):
            if m.weight.dtype != torch.bfloat16:
                m.weight.data = m.weight.data.to(torch.bfloat16)
            if m.bias is not None and m.bias.dtype != torch.bfloat16:
                m.bias.data = m.bias.data.to(torch.bfloat16)

        # Quantize heavy parameters inside self.blocks to GPU-resident bit-packed nn.Parameters:
        # keep fast weights (w0,w1,w2) and boundary blocks (0, N-1) at INT6 G=128,
        # and middle-block linear projections at clipped INT5 G=64.
        last_blk = self.num_layers - 1
        for name, m in self.blocks.named_modules():
            prefix = f"blocks.{name}" if name else "blocks"
            blk_idx = int(name.split(".")[0]) if name and name.split(".")[0].isdigit() else -1
            is_boundary = blk_idx in (0, last_blk)
            if isinstance(m, nn.Linear) and not name.endswith("lr_fc"):
                bits = _Q_BITS_SENS if is_boundary else _Q_BITS_LIN
                grp = _Q_GROUP_SENS if is_boundary else _Q_GROUP_LIN
                self._register_quant_param(f"{prefix}.weight", m, "weight", bits, grp)
                if m.bias is not None and m.bias.dtype != torch.bfloat16:
                    m.bias.data = m.bias.data.to(torch.bfloat16)
            if hasattr(m, "w0") and hasattr(m, "w1") and hasattr(m, "w2"):
                for attr in ("w0", "w1", "w2"):
                    if isinstance(getattr(m, attr), nn.Parameter):
                        self._register_quant_param(f"{prefix}.{attr}", m, attr, _Q_BITS_SENS, _Q_GROUP_SENS)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self._q_map:
            rem_sd = {}
            loaded_q_keys = set()
            for k, v in state_dict.items():
                info = self._q_map.get(k)
                if info is not None:
                    mod, attr, shape, bits, group_size = info
                    packed, scale, zero = _quantize_pack_tensor(v, bits, group_size, clip_mse=(bits <= 5))
                    getattr(mod, f"_{attr}_q").data.copy_(packed)
                    getattr(mod, f"_{attr}_s").data.copy_(scale)
                    getattr(mod, f"_{attr}_z").data.copy_(zero)
                    del packed, scale, zero
                    prefix = k.rsplit(".", 1)[0]
                    loaded_q_keys.add(f"{prefix}._{attr}_q")
                    loaded_q_keys.add(f"{prefix}._{attr}_s")
                    loaded_q_keys.add(f"{prefix}._{attr}_z")
                else:
                    rem_sd[k] = v
            res = super().load_state_dict(rem_sd, strict=False, assign=assign)
            missing = [mk for mk in res.missing_keys if mk not in loaded_q_keys]
            res = torch.nn.modules.module._IncompatibleKeys(missing, list(res.unexpected_keys))
        else:
            res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if assign:
            for m in (self.tokenizer[1], self.decoder[1]):
                if m.weight.dtype != torch.bfloat16:
                    m.weight.data = m.weight.data.to(torch.bfloat16)
        return res

    def train(self, mode=True):
        super().train(mode)
        if self.config.training.perceptual_loss_weight > 0.0 and hasattr(self, "perceptual_loss_module"):
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0 and hasattr(self, "depth_anything"):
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
            disp_rel = disp_rel.flatten(3, 4)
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

    def _can_use_fast_blocks(self):
        for blk in self.blocks:
            for mod, ldim in zip(blk.module_list, blk.length_dim_list):
                f = mod["f"]
                if ldim == "l":
                    if not (hasattr(f, "to_qkv") and hasattr(f, "c_proj") and hasattr(f, "head_dim")):
                        return False
                else:
                    is_lact = hasattr(f, "lr_fc") and (hasattr(f, "w0") or hasattr(f, "_w0_q"))
                    is_mlp = hasattr(f, "c_fc") and hasattr(f, "c_proj")
                    if not (is_lact or is_mlp):
                        return False
                    if is_lact and getattr(f, "elastic_lambda", 0.0) > 0.0:
                        return False
        return True

    def _run_self_attn_chunked(self, tokens, ln, f, num_img_tokens):
        B, VL, D = tokens.shape
        V_tot = VL // num_img_tokens
        nh = D // f.head_dim
        hd = f.head_dim
        xv = tokens.view(B * V_tot, num_img_tokens, D)

        w_qkv = _dequant_param(f.to_qkv, "weight")
        b_qkv = f.to_qkv.bias
        w_q, w_k, w_v = w_qkv[:D], w_qkv[D:2 * D], w_qkv[2 * D:]
        b_q = b_qkv[:D] if b_qkv is not None else None
        b_k = b_qkv[D:2 * D] if b_qkv is not None else None
        b_v = b_qkv[2 * D:] if b_qkv is not None else None
        w_proj = _dequant_param(f.c_proj, "weight")
        b_proj = f.c_proj.bias
        use_qk_norm = getattr(f, "use_qk_norm", False)
        causal = getattr(f, "causal", False)

        for v in range(B * V_tot):
            xc = ln(xv[v:v + 1]).bfloat16()
            q = F.linear(xc, w_q, b_q).view(1, num_img_tokens, nh, hd).transpose(1, 2)
            if use_qk_norm:
                q = f.q_norm(q).bfloat16()
            k = F.linear(xc, w_k, b_k).view(1, num_img_tokens, nh, hd).transpose(1, 2)
            if use_qk_norm:
                k = f.k_norm(k).bfloat16()
            val = F.linear(xc, w_v, b_v).view(1, num_img_tokens, nh, hd).transpose(1, 2)
            del xc
            out = F.scaled_dot_product_attention(q, k, val, is_causal=causal)
            del q, k, val
            out = out.transpose(1, 2).reshape(1, num_img_tokens, D)
            out = F.linear(out, w_proj, b_proj)
            xv[v:v + 1].add_(out)
            del out

        del w_qkv, w_q, w_k, w_v, w_proj

    def _run_lact_full_chunked(self, tokens, ln, f, num_input_tokens, chunk_size=1024):
        B, L_tot, D = tokens.shape
        H = f.num_heads
        dh = f.head_dim
        lr_dim = f.lr_dim
        device = tokens.device

        w0_raw = _dequant_param(f, "w0")
        w1_raw = _dequant_param(f, "w1")
        w2_raw = _dequant_param(f, "w2")
        w0_bf = w0_raw if B == 1 else w0_raw.repeat(B, 1, 1)
        w1_bf = w1_raw if B == 1 else w1_raw.repeat(B, 1, 1)
        w2_bf = w2_raw if B == 1 else w2_raw.repeat(B, 1, 1)
        if B > 1:
            del w0_raw, w1_raw, w2_raw
        w1_bf_t = w1_bf.transpose(-1, -2)

        w0_grad = torch.zeros(w0_bf.shape, device=device, dtype=torch.float32)
        w1_grad = torch.zeros(w1_bf.shape, device=device, dtype=torch.float32)
        w2_grad = torch.zeros(w2_bf.shape, device=device, dtype=torch.float32)

        w_qkv = _dequant_param(f.to_qkv, "weight")
        w_q = w_qkv[:D]
        w_kv = w_qkv[D:]
        b_qkv = f.to_qkv.bias
        b_q = b_qkv[:D] if b_qkv is not None else None
        b_kv = b_qkv[D:] if b_qkv is not None else None
        lr_w = f.lr_fc.weight
        lr_b = f.lr_fc.bias
        base_lr_inv = f.base_lr_inv

        # Pass 1: accumulate gradients over [0, num_input_tokens)
        for s in range(0, num_input_tokens, chunk_size):
            e = min(s + chunk_size, num_input_tokens)
            C = e - s
            xc = ln(tokens[:, s:e, :])  # FP32
            with torch.autocast(device_type="cuda", enabled=False):
                lr = F.softplus(F.linear(xc.float(), lr_w.float(), lr_b.float() if lr_b is not None else None) + base_lr_inv)
            if H == 1 and lr_dim == 1:
                lr0 = lr[:, :, 0:1].bfloat16()
                lr1_f = lr[:, :, 1:2].contiguous()
                lr2 = lr[:, :, 2:3].bfloat16()
            else:
                lr_r = lr.view(B, C, H, 3, lr_dim).permute(3, 0, 2, 1, 4).reshape(3, B * H, C, lr_dim)
                lr0, lr1_f, lr2 = lr_r[0].bfloat16(), lr_r[1].contiguous(), lr_r[2].bfloat16()
                del lr_r
            del lr

            kv = F.silu(F.linear(xc.bfloat16(), w_kv, b_kv), inplace=True)
            del xc
            k, v = kv.chunk(2, dim=-1)
            if H > 1:
                k = k.view(B, C, H, dh).transpose(1, 2).reshape(B * H, C, dh)
                v = v.view(B, C, H, dh).transpose(1, 2).reshape(B * H, C, dh)
            else:
                v = v.contiguous()
            k_f = k.float()
            k = (k_f / (k_f.norm(dim=2, keepdim=True) + 1e-5)).bfloat16()
            del kv, k_f

            gate = torch.bmm(k, w0_bf)
            h_mul = torch.bmm(k, w2_bf)
            dhidden = torch.bmm(v, w1_bf_t)
            if lr_dim == 1:
                n_rows = gate.shape[0] * gate.shape[1]
                n_cols = gate.shape[2]
                _lact_bwd_fuse_kernel[(triton.cdiv(n_rows * n_cols, 1024),)](
                    gate, h_mul, dhidden, lr1_f, n_rows, n_cols, BLOCK=1024
                )
                del lr1_f
                w1_grad.add_(torch.bmm(dhidden.transpose(-1, -2), v).float())
                del dhidden, v
                w2_grad.add_(torch.bmm((k * lr2).transpose(-1, -2), h_mul).float())
                del h_mul, lr2
                w0_grad.add_(torch.bmm((k * lr0).transpose(-1, -2), gate).float())
                del gate, k, lr0
            else:
                lr1 = lr1_f.bfloat16()
                del lr1_f
                sig = torch.sigmoid(gate)
                silu_gate = gate * sig
                tmp = silu_gate * h_mul
                tmp.mul_(lr1)
                w1_grad.add_(torch.bmm(tmp.transpose(-1, -2), v).float())
                del tmp, v
                silu_gate.mul_(dhidden)
                w2_grad.add_(torch.bmm((k * lr2).transpose(-1, -2), silu_gate).float())
                del silu_gate
                h_mul.mul_(dhidden)
                del dhidden
                h_mul.mul_(sig)
                sig.neg_().add_(1.0)
                gate.mul_(sig).add_(1.0)
                del sig
                h_mul.mul_(gate)
                del gate
                w0_grad.add_(torch.bmm((k * lr0).transpose(-1, -2), h_mul).float())
                del h_mul, k, lr0, lr1, lr2

        # Muon Newton-Schulz update + weight-norm rescaling (one matrix at a time)
        steps = f.muon_update_steps
        w0_f = w0_bf.float()
        del w0_bf
        w0_norm = w0_f.norm(dim=1, keepdim=True)
        w0_f.add_(_zeropower_ns5(w0_grad, steps))
        del w0_grad
        w0_f.div_(w0_f.norm(dim=1, keepdim=True) + 1e-5).mul_(w0_norm)
        w0_u = w0_f.bfloat16()
        del w0_f, w0_norm

        w1_f = w1_bf.float()
        del w1_bf, w1_bf_t
        w1_norm = w1_f.norm(dim=1, keepdim=True)
        w1_f.add_(_zeropower_ns5(w1_grad, steps))
        del w1_grad
        w1_f.div_(w1_f.norm(dim=1, keepdim=True) + 1e-5).mul_(w1_norm)
        w1_u = w1_f.bfloat16()
        del w1_f, w1_norm

        w2_f = w2_bf.float()
        del w2_bf
        w2_norm = w2_f.norm(dim=1, keepdim=True)
        w2_f.add_(_zeropower_ns5(w2_grad, steps))
        del w2_grad
        w2_f.div_(w2_f.norm(dim=1, keepdim=True) + 1e-5).mul_(w2_norm)
        w2_u = w2_f.bfloat16()
        del w2_f, w2_norm

        # Pass 2: apply updated fast weights to [0, L_tot) and residual-add in-place
        w_proj = _dequant_param(f.c_proj, "weight")
        b_proj = f.c_proj.bias
        o_norm = f.o_norm
        for s in range(0, L_tot, chunk_size):
            e = min(s + chunk_size, L_tot)
            C = e - s
            xc = ln(tokens[:, s:e, :]).bfloat16()
            q = F.silu(F.linear(xc, w_q, b_q), inplace=True)
            del xc
            if H > 1:
                q = q.view(B, C, H, dh).transpose(1, 2).reshape(B * H, C, dh)
            q_f = q.float()
            q = (q_f / (q_f.norm(dim=2, keepdim=True) + 1e-5)).bfloat16()
            del q_f
            g = F.silu(torch.bmm(q, w0_u), inplace=True)
            g.mul_(torch.bmm(q, w2_u))
            del q
            oi = torch.bmm(g, w1_u)
            del g
            if H > 1:
                oi = oi.view(B, H, C, dh).transpose(1, 2).reshape(B, C, D)
            oi = o_norm(oi).bfloat16()
            oi = F.linear(oi, w_proj, b_proj)
            tokens[:, s:e, :].add_(oi)
            del oi

        del w0_u, w1_u, w2_u, w_qkv, w_q, w_kv, w_proj

    def _run_mlp_chunked(self, tokens, ln, f, chunk_size=2048):
        L_tot = tokens.shape[1]
        w_fc = _dequant_param(f.c_fc, "weight")
        b_fc = f.c_fc.bias
        w_proj = _dequant_param(f.c_proj, "weight")
        b_proj = f.c_proj.bias
        for s in range(0, L_tot, chunk_size):
            e = min(s + chunk_size, L_tot)
            h = F.linear(ln(tokens[:, s:e, :]).bfloat16(), w_fc, b_fc)
            h = F.gelu(h)
            out = F.linear(h, w_proj, b_proj)
            del h
            tokens[:, s:e, :].add_(out)
            del out
        del w_fc, w_proj

    def _reconstruct_memory_opt(self, input, virtual):
        in_img = input['image']
        in_c2w = input['c2w']
        in_fx = input['fxfycxcy']
        v_c2w = virtual['c2w']
        v_fx = virtual['fxfycxcy']

        B, V_in, C_in, H, W = in_img.shape
        V_virt = v_c2w.size(1)
        device = in_img.device
        ps = self.patch_size
        hh, ww = H // ps, W // ps
        N_patches = hh * ww
        D = self.dim
        num_input_tokens = V_in * N_patches

        # Dynamically check whether virtual views are a pure gather/identity of input views.
        same_as_input = False
        v_src_idx = None
        if B == 1 and 'input_indices' in virtual:
            idx_long = virtual['input_indices'].long()
            exp_c2w = torch.gather(in_c2w, 1, idx_long.view(B, V_virt, 1, 1).expand(-1, -1, 4, 4))
            exp_fx = torch.gather(in_fx, 1, idx_long.view(B, V_virt, 1).expand(-1, -1, 4))
            if torch.equal(v_c2w, exp_c2w) and torch.equal(v_fx, exp_fx):
                if 'image' not in virtual:
                    same_as_input = True
                    v_src_idx = idx_long
                else:
                    exp_img = torch.gather(in_img, 1, idx_long.view(B, V_virt, 1, 1, 1).expand(-1, -1, C_in, H, W))
                    if torch.equal(virtual['image'], exp_img):
                        same_as_input = True
                        v_src_idx = idx_long
                    del exp_img
            del exp_c2w, exp_fx

        # Step 1: Streaming per-view tokenization
        torch.cuda.empty_cache()
        num_tok_views = V_in if same_as_input else (V_in + V_virt)
        tokens = torch.empty((B, num_tok_views * N_patches, D), device=device, dtype=torch.float16)

        def _tokenize_view(img_v, fx_v, c2w_v, dst_slot):
            ro_v, rd_v = compute_rays(fx_v, c2w_v, H, W)
            posed_v = torch.cat([ro_v, rd_v, torch.cross(ro_v, rd_v, dim=2), img_v * 2.0 - 1.0], dim=2)
            del ro_v, rd_v
            tok_v = self.tokenizer[0](posed_v)
            del posed_v
            tok_v = F.linear(tok_v.bfloat16(), self.tokenizer[1].weight, self.tokenizer[1].bias)
            tok_v = tok_v.reshape(B, N_patches, D)
            tokens[:, dst_slot * N_patches:(dst_slot + 1) * N_patches, :] = self.input_layernorm(tok_v).half()
            del tok_v

        for v in range(V_in):
            _tokenize_view(in_img[:, v:v + 1], in_fx[:, v:v + 1], in_c2w[:, v:v + 1], v)

        if not same_as_input:
            v_idx_long = virtual['input_indices'].long() if 'input_indices' in virtual else None
            for v in range(V_virt):
                if v_idx_long is not None:
                    idx_v = v_idx_long[:, v:v + 1].view(B, 1, 1, 1, 1).expand(-1, -1, C_in, H, W)
                    img_v = torch.gather(in_img, 1, idx_v)
                else:
                    img_v = virtual['image'][:, v:v + 1]
                _tokenize_view(img_v, v_fx[:, v:v + 1], v_c2w[:, v:v + 1], V_in + v)
                del img_v

        # Step 2: Run 24 Transformer blocks in-place with chunked workspace
        for blk in self.blocks:
            for mod, ldim in zip(blk.module_list, blk.length_dim_list):
                ln = mod["ln"]
                f = mod["f"]
                if ldim == "l":
                    self._run_self_attn_chunked(tokens, ln, f, N_patches)
                elif hasattr(f, "lr_fc"):
                    self._run_lact_full_chunked(tokens, ln, f, num_input_tokens, chunk_size=2048)
                else:
                    self._run_mlp_chunked(tokens, ln, f, chunk_size=2048)

        if not same_as_input:
            query_tokens = tokens[:, num_input_tokens:, :].contiguous()
            del tokens
            torch.cuda.empty_cache()
        else:
            query_tokens = tokens
            del tokens

        # Step 3: Two-Pass Streaming Decoder + Pruning
        sh_deg = self.config.model.gaussians.sh_degree
        sh_ch = (sh_deg + 1) ** 2
        C_g = 3 + sh_ch * 3 + 3 + 4 + 1
        pp = ps * ps
        N_v_g = N_patches * pp
        N_total = V_virt * N_v_g
        max_scaling = self.config.model.gaussians.get('max_scaling', -1.2)
        max_dist = self.config.model.get('max_dist', 500)

        if same_as_input:
            src_views = [v_src_idx[0, v].item() for v in range(V_virt)] if B == 1 else None
        else:
            src_views = list(range(V_virt))

        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if V_in >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
            random_ratio = (1.0 - prune_ratio) * random_ratio

            # Pass 1: Compute ONLY opacity (pp rows out of C_g * pp)
            w_opa = self.decoder[1].weight[C_g - 1::C_g].contiguous()
            b_opa = self.decoder[1].bias[C_g - 1::C_g].contiguous() if self.decoder[1].bias is not None else None
            opacities = torch.empty((B, N_total), device=device, dtype=torch.bfloat16)
            dec_ln = self.decoder[0]
            for v in range(V_virt):
                sv = src_views[v] if src_views is not None else v
                v_tok_base = sv * N_patches
                v_g_base = v * N_v_g
                for ts in range(0, N_patches, 2048):
                    te = min(ts + 2048, N_patches)
                    xn = dec_ln(query_tokens[:, v_tok_base + ts:v_tok_base + te, :]).bfloat16()
                    oc = F.linear(xn, w_opa, b_opa) - 2.0
                    opacities[:, v_g_base + ts * pp:v_g_base + te * pp] = oc.reshape(B, -1)
                    del xn, oc
            del w_opa, b_opa

            keepnum = min(int(_KEEP_FRAC * N_total), int(prune_ratio * N_total))
            N_keep = keepnum
            # Per-patch stratified coverage: guarantee top _K_PATCH Gaussians in every 8x8 patch
            # so smooth/low-opacity regions never develop holes, then fill remaining quota globally.
            if _K_PATCH > 0 and _K_PATCH * (N_total // pp) < keepnum:
                opa_p = opacities.view(B, -1, pp)
                _, p_top = torch.topk(opa_p, k=_K_PATCH, dim=2, largest=True, sorted=False)
                opa_p.scatter_(2, p_top, opa_p.gather(2, p_top) + 100.0)
                del p_top, opa_p
            _, top_idx = torch.topk(opacities, k=keepnum, dim=1, largest=True, sorted=False)
            del opacities
            keep_mask = torch.zeros((B, N_total), device=device, dtype=torch.bool)
            keep_mask.scatter_(1, top_idx, True)
            del top_idx
            keep_mask_cpu = keep_mask.cpu()
            del keep_mask
        else:
            keep_mask_cpu = None
            N_keep = N_total

        # Stage query_tokens to CPU in float16 (non-pinned, 0 VmLck) view-by-view
        q_cpu = torch.empty(query_tokens.shape, device="cpu", dtype=torch.float16)
        n_q_views = query_tokens.shape[1] // N_patches
        for v in range(n_q_views):
            q_cpu[:, v * N_patches:(v + 1) * N_patches, :].copy_(
                query_tokens[:, v * N_patches:(v + 1) * N_patches, :],
                non_blocking=False,
            )
        del query_tokens
        torch.cuda.empty_cache()

        # Pass 2: Pre-allocate output tensors (xyz FP32, feat FP16, small FP16 slab for scale/rot/opa)
        out_xyz = torch.empty((B, N_keep, 3), device=device, dtype=torch.float32)
        out_feat = torch.empty((B, N_keep, sh_ch, 3), device=device, dtype=torch.float16)
        n_s = B * N_keep * 3
        n_r = B * N_keep * 4
        n_o = B * N_keep * 1
        _small_slab = torch.empty(n_s + n_r + n_o, device=device, dtype=torch.float16)
        out_scale = _small_slab[:n_s].view(B, N_keep, 3)
        out_rot = _small_slab[n_s:n_s + n_r].view(B, N_keep, 4)
        out_opa = _small_slab[n_s + n_r:].view(B, N_keep, 1)
        del _small_slab

        dec_ln = self.decoder[0]
        w_dec = self.decoder[1].weight
        b_dec = self.decoder[1].bias
        offsets = [0] * B

        def _rays_for_indices(g_idx, fx_v, c2w_v):
            tok_i = torch.div(g_idx, pp, rounding_mode='floor')
            pix_i = g_idx - tok_i * pp
            py = torch.div(tok_i, ww, rounding_mode='floor') * ps + torch.div(pix_i, ps, rounding_mode='floor')
            px = (tok_i % ww) * ps + (pix_i % ps)
            x_r = (px.float() + 0.5 - fx_v[2]) / fx_v[0]
            y_r = (py.float() + 0.5 - fx_v[3]) / fx_v[1]
            z_r = torch.ones_like(x_r)
            rd = torch.stack([x_r, y_r, z_r], dim=1) @ c2w_v[:3, :3].T
            rd = rd / torch.norm(rd, dim=1, keepdim=True)
            return c2w_v[:3, 3].unsqueeze(0), rd

        for v in range(V_virt):
            sv = src_views[v] if src_views is not None else v
            v_tok_base = sv * N_patches
            v_g_base = v * N_v_g

            for ts in range(0, N_patches, 128):
                te = min(ts + 128, N_patches)
                gs, ge = ts * pp, te * pp
                if keep_mask_cpu is not None and B == 1:
                    m_sub_cpu = keep_mask_cpu[0, v_g_base + gs:v_g_base + ge]
                    local_idx_cpu = m_sub_cpu.nonzero(as_tuple=False).squeeze(-1)
                    nk = local_idx_cpu.numel()
                    if nk == 0:
                        continue
                    local_idx = local_idx_cpu.to(device=device)
                    del local_idx_cpu
                    q_chunk = q_cpu[:, v_tok_base + ts:v_tok_base + te, :].to(device=device)
                    xn = dec_ln(q_chunk).bfloat16()
                    del q_chunk
                    g_sub = F.linear(xn, w_dec, b_dec).reshape((te - ts) * pp, C_g)
                    del xn
                    g_sel = g_sub.index_select(0, local_idx)
                    del g_sub
                    ro_sel, rd_sel = _rays_for_indices(local_idx + gs, v_fx[0, v], v_c2w[0, v])
                    del local_idx
                    off = offsets[0]
                    dist = g_sel[:, :3].mean(dim=1, keepdim=True).sigmoid() * max_dist
                    out_xyz[0, off:off + nk] = ro_sel + dist.float() * rd_sel
                    del ro_sel, rd_sel, dist
                    out_feat[0, off:off + nk] = g_sel[:, 3:3 + sh_ch * 3].reshape(nk, sh_ch, 3).half()
                    out_scale[0, off:off + nk] = (g_sel[:, 3 + sh_ch * 3:6 + sh_ch * 3] - 2.3).clamp(max=max_scaling).half()
                    out_rot[0, off:off + nk] = g_sel[:, 6 + sh_ch * 3:10 + sh_ch * 3].half()
                    out_opa[0, off:off + nk] = (g_sel[:, 10 + sh_ch * 3:11 + sh_ch * 3] - 2.0).half()
                    del g_sel
                    offsets[0] = off + nk
                else:
                    q_chunk = q_cpu[:, v_tok_base + ts:v_tok_base + te, :].to(device=device)
                    xn = dec_ln(q_chunk).bfloat16()
                    del q_chunk
                    g_sub = F.linear(xn, w_dec, b_dec).reshape(B, (te - ts) * pp, C_g)
                    del xn
                    for b_i in range(B):
                        if keep_mask_cpu is not None:
                            local_idx = keep_mask_cpu[b_i, v_g_base + gs:v_g_base + ge].nonzero(as_tuple=False).squeeze(-1).to(device=device)
                            nk = local_idx.numel()
                            if nk == 0:
                                continue
                            g_sel = g_sub[b_i].index_select(0, local_idx)
                            g_abs = local_idx + gs
                        else:
                            nk = ge - gs
                            g_sel = g_sub[b_i]
                            g_abs = torch.arange(gs, ge, device=device)
                        ro_sel, rd_sel = _rays_for_indices(g_abs, v_fx[b_i, v], v_c2w[b_i, v])
                        off = offsets[b_i]
                        dist = g_sel[:, :3].mean(dim=1, keepdim=True).sigmoid() * max_dist
                        out_xyz[b_i, off:off + nk] = ro_sel + dist.float() * rd_sel
                        out_feat[b_i, off:off + nk] = g_sel[:, 3:3 + sh_ch * 3].reshape(nk, sh_ch, 3).half()
                        out_scale[b_i, off:off + nk] = (g_sel[:, 3 + sh_ch * 3:6 + sh_ch * 3] - 2.3).clamp(max=max_scaling).half()
                        out_rot[b_i, off:off + nk] = g_sel[:, 6 + sh_ch * 3:10 + sh_ch * 3].half()
                        out_opa[b_i, off:off + nk] = (g_sel[:, 10 + sh_ch * 3:11 + sh_ch * 3] - 2.0).half()
                        offsets[b_i] = off + nk
                    del g_sub

        del keep_mask_cpu, q_cpu

        return dict(xyz=out_xyz, feature=out_feat, scale=out_scale, rotation=out_rot, opacity=out_opa)

    def reconstruct(self, input, virtual):
        sp_world_size = sp_support.get_sp_world_size()
        if (
            not torch.is_grad_enabled()
            and sp_world_size == 1
            and self.ttt_scan == "full"
            and self._can_use_fast_blocks()
        ):
            return self._reconstruct_memory_opt(input, virtual)

        # Fallback path
        num_input_views = input.image.size(1) // sp_world_size
        num_virtual_views = virtual.c2w.size(1) // sp_world_size
        B, V, C, H, W = input['image'].shape
        input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
        virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)
        if 'input_indices' in virtual:
            idx = virtual['input_indices'].long().view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
            virtual['image'] = torch.gather(input['image'], dim=1, index=idx)

        posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
        posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
        for key in virtual:
            virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        B, V, C, H, W = posed_input.size()
        posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
        model_input = torch.cat((posed_input, posed_query), dim=1)

        image_tokens = self.tokenizer(model_input)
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
        else:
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
            "ttt_config": ttt_config,
        }
        for i in range(self.num_layers):
            image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)

        _, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)

        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())

        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64:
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
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float()
        normal = torch.zeros_like(xyz)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float()
        f_dc = feature[:, 0].contiguous()
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float()
        opacity = gaussian_dict["opacity"].detach().cpu().float()
        rotation = gaussian_dict["rotation"].detach().cpu().float()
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
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0)
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0)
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

        xyz = gaussian_dict["xyz"].detach().float().to(device)
        feature = gaussian_dict["feature"].detach().float().to(device)
        scale = gaussian_dict["scale"].detach().float().to(device)
        rotation = gaussian_dict["rotation"].detach().float().to(device)
        opacity = gaussian_dict["opacity"].detach().float().to(device)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(xyz, feature, scale, rotation, opacity,
                                                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                                                    self.config.model.gaussians.sh_degree,
                                                    self.config.model.get("near_plane", 0.1),
                                                    self.config.model.get("far_plane", 10000000000.0))
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy()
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

        input_images = output_dict["input"]["image"]
        target_images = output_dict["target"]["image"]
        renderings = output_dict["render"]["render"]
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"]
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)

            psnr = compute_psnr(renderings[i], target_images[i])
            ssim = compute_ssim(renderings[i], target_images[i])
            lpips = compute_lpips(renderings[i], target_images[i])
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

            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)

            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)

            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)
