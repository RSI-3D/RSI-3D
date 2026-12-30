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
from . import block as _block_mod
from . import lact_ttt as _lact_ttt_mod
from .lact_ttt import full_ttt_op, ar_ttt_op

def _zeropower_ns5(G: torch.Tensor, steps: int) -> torch.Tensor:
    a, b, c = (3.4445, -4.775, 2.0315)
    X = G.bfloat16()
    transposed = G.size(1) > G.size(2)
    if transposed:
        X = X.transpose(1, 2)
    X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-07)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + (c * A) @ A
        X = a * X + B @ X
    if transposed:
        X = X.transpose(1, 2)
    return X

_QUANT_GS = 64

def _clear_gpu_cache():
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()

def _quantize_2d_linear(lin: nn.Linear, gs: int = _QUANT_GS):
    w = lin.weight.detach()
    out_f, in_f = w.shape
    if in_f % gs != 0:
        lin.to(dtype=torch.bfloat16)
        return
    wf = w.reshape(out_f, in_f // gs, gs).float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0).to(torch.bfloat16)
    q = torch.clamp(torch.round(wf / scale.float()), -127, 127).to(torch.int8)
    del lin.weight
    lin._wq = nn.Parameter(q, requires_grad=False)
    lin._ws = nn.Parameter(scale, requires_grad=False)
    lin._wshape = (out_f, in_f)
    if lin.bias is not None:
        lin.bias = nn.Parameter(lin.bias.detach().to(torch.bfloat16), requires_grad=False)

def _dequant_linear(lin: nn.Linear, row_start: int = 0, row_end: int = None) -> torch.Tensor:
    if not hasattr(lin, "_wq"):
        w = lin.weight
        return w[row_start:row_end] if (row_start != 0 or row_end is not None) else w
    out_f, in_f = lin._wshape
    r1 = out_f if row_end is None else row_end
    wq = lin._wq[row_start:r1]
    ws = lin._ws[row_start:r1]
    return (wq.to(torch.bfloat16) * ws).reshape(r1 - row_start, in_f)

def _quantize_3d_param(mod: nn.Module, name: str, gs: int = _QUANT_GS):
    w = getattr(mod, name).detach()
    h_n, d1, d2 = w.shape
    if d2 % gs != 0:
        setattr(mod, name, nn.Parameter(w.to(torch.bfloat16), requires_grad=False))
        return
    wf = w.reshape(h_n, d1, d2 // gs, gs).float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0).to(torch.bfloat16)
    q = torch.clamp(torch.round(wf / scale.float()), -127, 127).to(torch.int8)
    delattr(mod, name)
    setattr(mod, f"_{name}_q", nn.Parameter(q, requires_grad=False))
    setattr(mod, f"_{name}_s", nn.Parameter(scale, requires_grad=False))
    setattr(mod, f"_{name}_shape", (h_n, d1, d2))

def _dequant_3d_param_fp32(mod: nn.Module, name: str) -> torch.Tensor:
    q_attr = f"_{name}_q"
    if not hasattr(mod, q_attr):
        return getattr(mod, name).float()
    wq = getattr(mod, q_attr)
    ws = getattr(mod, f"_{name}_s")
    sh = getattr(mod, f"_{name}_shape")
    return (wq.to(torch.bfloat16) * ws).reshape(sh).float()
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer

def compute_rays(fxfycxcy, c2w, h, w, y0=0, y1=None):
    """Transform target before computing loss
    Args:
        fxfycxcy (torch.tensor): [b, v, 4]
        c2w (torch.tensor): [b, v, 4, 4]
    Returns:
        ray_o: (b, v, 3, hs, w)
        ray_d: (b, v, 3, hs, w)
    """
    if y1 is None:
        y1 = h
    hs = y1 - y0
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)

    # Efficient meshgrid equivalent using broadcasting
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(hs, -1)  # [hs, w]
    idx_y = torch.arange(y0, y1, device=c2w.device)[:, None].expand(-1, w)  # [hs, w]

    # Reshape for batched matrix multiplication
    idx_x = idx_x.flatten().expand(b * v, -1)           # [b*v, hs*w]
    idx_y = idx_y.flatten().expand(b * v, -1)           # [b*v, hs*w]

    fxfycxcy = fxfycxcy.reshape(b * v, 4)               # [b*v, 4]
    c2w = c2w.reshape(b * v, 4, 4)                      # [b*v, 4, 4]

    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]     # [b*v, hs*w]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]     # [b*v, hs*w]
    z = torch.ones_like(x)                                      # [b*v, hs*w]

    ray_d = torch.stack([x, y, z], dim=1)                       # [b*v, 3, hs*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)                    # [b*v, 3, hs*w]
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)      # [b*v, 3, hs*w]

    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, hs * w)           # [b*v, 3, hs*w]

    ray_o = ray_o.reshape(b, v, 3, hs, w)                       # [b, v, 3, hs, w]
    ray_d = ray_d.reshape(b, v, 3, hs, w)                       # [b, v, 3, hs, w]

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

class tttLRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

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
        self._weights_compressed = False

    def _compress_weights(self):
        if self._weights_compressed:
            return
        self.tokenizer[1].to(dtype=torch.bfloat16)
        self.decoder[1].to(dtype=torch.bfloat16)
        for blk in self.blocks:
            for mod_dict in blk.module_list:
                fn = mod_dict["f"]
                if isinstance(fn, _block_mod.SelfAttention):
                    _quantize_2d_linear(fn.to_qkv)
                    _quantize_2d_linear(fn.c_proj)
                elif isinstance(fn, _block_mod.MLP):
                    _quantize_2d_linear(fn.c_fc)
                    _quantize_2d_linear(fn.c_proj)
                elif isinstance(fn, _lact_ttt_mod.FastWeightGluMLPMultihead):
                    _quantize_2d_linear(fn.to_qkv)
                    _quantize_2d_linear(fn.c_proj)
                    _quantize_3d_param(fn, "w0")
                    _quantize_3d_param(fn, "w1")
                    _quantize_3d_param(fn, "w2")
        for p in self.parameters():
            p.requires_grad_(False)
        self._weights_compressed = True

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if any(k.startswith(("depth_anything.", "perceptual_loss_module.")) for k in state_dict):
            state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith(("depth_anything.", "perceptual_loss_module."))
            }
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._compress_weights()
        return res

    def train(self, mode=True):
        # override the train method to keep the fronzon modules in eval mode
        super().train(mode)
        if hasattr(self, "perceptual_loss_module"):
            self.perceptual_loss_module.eval()
        if hasattr(self, "depth_anything"):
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

    def _run_self_attn_inplace(self, ln, fn, x, l):
        b, vl, d = x.shape
        qkv_w = _dequant_linear(fn.to_qkv)
        proj_w = _dequant_linear(fn.c_proj)
        qkv_b = fn.to_qkv.bias
        proj_b = fn.c_proj.bias
        for start in range(0, vl, l):
            end = start + l
            sub = ln(x[:, start:end, :]).reshape(b, l, d)
            qkv = F.linear(sub, qkv_w, qkv_b)
            del sub
            q, k, v = rearrange(qkv, "b l (qkv nh dh) -> qkv b nh l dh", qkv=3, dh=fn.head_dim)
            if fn.use_qk_norm:
                q = fn.q_norm(q)
                k = fn.k_norm(k)
            v = v.contiguous()
            del qkv
            attn_o = F.scaled_dot_product_attention(q, k, v, is_causal=fn.causal)
            del q, k, v
            attn_o = rearrange(attn_o, "b nh l dh -> b l (nh dh)")
            out = F.linear(attn_o, proj_w, proj_b)
            del attn_o
            x[:, start:end, :] += out.reshape(b, l, d)
            del out
        del qkv_w, proj_w

    def _run_mlp_inplace(self, ln, fn, x, chunk):
        vl = x.size(1)
        fc_w = _dequant_linear(fn.c_fc)
        proj_w = _dequant_linear(fn.c_proj)
        fc_b = fn.c_fc.bias
        proj_b = fn.c_proj.bias
        for start in range(0, vl, chunk):
            end = min(start + chunk, vl)
            sub = ln(x[:, start:end, :])
            h = fn.gelu(F.linear(sub, fc_w, fc_b))
            del sub
            out = F.linear(h, proj_w, proj_b)
            del h
            x[:, start:end, :] += out
            del out
        del fc_w, proj_w

    def _run_fast_weight_update_and_input_apply(self, ln, fn, x_in, ttt_config, chunk_size, apply_to_input=True):
        b, vl_in, _ = x_in.shape
        w0 = _dequant_3d_param_fp32(fn, "w0").repeat(b, 1, 1)
        w1 = _dequant_3d_param_fp32(fn, "w1").repeat(b, 1, 1)
        w2 = _dequant_3d_param_fp32(fn, "w2").repeat(b, 1, 1)

        w0_norm = w0.detach().norm(dim=1, keepdim=True)
        w1_norm = w1.detach().norm(dim=1, keepdim=True)
        w2_norm = w2.detach().norm(dim=1, keepdim=True)

        use_elastic = fn.elastic_lambda > 0.0
        if use_elastic:
            w0_anchor = w0.clone()
            w1_anchor = w1.clone()
            w2_anchor = w2.clone()
            F0 = torch.zeros_like(w0)
            F1 = torch.zeros_like(w1)
            F2 = torch.zeros_like(w2)

        kv_w = _dequant_linear(fn.to_qkv, fn.dim, 3 * fn.dim)
        kv_b = fn.to_qkv.bias[fn.dim:] if fn.to_qkv.bias is not None else None

        for start, end, fast_weight, update, apply in ttt_config:
            if not fast_weight:
                continue
            w0_now, w1_now, w2_now = w0, w1, w2
            w0_grad = torch.zeros_like(w0_now, dtype=torch.float32)
            w1_grad = torch.zeros_like(w1_now, dtype=torch.float32)
            w2_grad = torch.zeros_like(w2_now, dtype=torch.float32)
            w1_t = w1_now.transpose(-1, -2)

            for cs in range(start, end, chunk_size):
                ce = min(cs + chunk_size, end)
                x_ln = ln(x_in[:, cs:ce, :])
                kv = F.silu(F.linear(x_ln, kv_w, kv_b), inplace=True)
                ki, vi = rearrange(kv, "b l (kv h d) -> kv (b h) l d", kv=2, h=fn.num_heads)
                del kv
                ki = ki / (ki.norm(dim=2, keepdim=True) + 1e-05).to(x_ln.dtype)
                with torch.autocast(device_type="cuda", enabled=False):
                    lr = fn.lr_fc(x_ln.float())
                lr = F.softplus(lr.float() + fn.base_lr_inv)
                lr0i, lr1i, lr2i = rearrange(lr, "b l (h lrs d) -> lrs (b h) l d", lrs=3, h=fn.num_heads, d=fn.lr_dim)
                del lr, x_ln

                gate_before_act = ki @ w0_now
                hidden_before_mul = ki @ w2_now
                silu_gate = F.silu(gate_before_act, inplace=False)
                hidden = silu_gate * hidden_before_mul
                w1_grad.add_(((hidden * lr1i).transpose(-1, -2) @ vi).float())
                del hidden, lr1i

                dhidden = vi @ w1_t
                del vi
                dhidden_before_mul = dhidden * silu_gate
                del silu_gate
                w2_grad.add_(((ki * lr2i).transpose(-1, -2) @ dhidden_before_mul).float())
                del dhidden_before_mul, lr2i

                dgate = dhidden * hidden_before_mul
                del dhidden, hidden_before_mul
                sigma = torch.sigmoid(gate_before_act)
                dgate_before_act = dgate * sigma * (1.0 + gate_before_act * (1.0 - sigma))
                del dgate, sigma, gate_before_act
                w0_grad.add_(((ki * lr0i).transpose(-1, -2) @ dgate_before_act).float())
                del dgate_before_act, ki, lr0i

            del w1_t
            w1_grad = sp_support.sp_all_reduce(w1_grad)
            w0_grad = sp_support.sp_all_reduce(w0_grad)
            w2_grad = sp_support.sp_all_reduce(w2_grad)
            w1_grad = _zeropower_ns5(w1_grad, fn.muon_update_steps)
            w0_grad = _zeropower_ns5(w0_grad, fn.muon_update_steps)
            w2_grad = _zeropower_ns5(w2_grad, fn.muon_update_steps)
            w1_now = w1_now + w1_grad
            w0_now = w0_now + w0_grad
            w2_now = w2_now + w2_grad

            if use_elastic:
                with torch.no_grad():
                    F0 = fn.fisher_alpha * F0 + (1.0 - fn.fisher_alpha) * w0_grad.detach().square()
                    F1 = fn.fisher_alpha * F1 + (1.0 - fn.fisher_alpha) * w1_grad.detach().square()
                    F2 = fn.fisher_alpha * F2 + (1.0 - fn.fisher_alpha) * w2_grad.detach().square()
                    inv_imp0 = 1.0 - F0 / (F0.max() + 1e-08)
                    inv_imp1 = 1.0 - F1 / (F1.max() + 1e-08)
                    inv_imp2 = 1.0 - F2 / (F2.max() + 1e-08)
                w0_now = w0_now - fn.elastic_lambda * inv_imp0 * (w0_now - w0_anchor)
                w1_now = w1_now - fn.elastic_lambda * inv_imp1 * (w1_now - w1_anchor)
                w2_now = w2_now - fn.elastic_lambda * inv_imp2 * (w2_now - w2_anchor)

            del w0_grad, w1_grad, w2_grad

            w0_now = w0_now / (w0_now.norm(dim=1, keepdim=True) + 1e-05) * w0_norm
            w1_now = w1_now / (w1_now.norm(dim=1, keepdim=True) + 1e-05) * w1_norm
            w2_now = w2_now / (w2_now.norm(dim=1, keepdim=True) + 1e-05) * w2_norm

            if update:
                w0, w1, w2 = w0_now, w1_now, w2_now
                if use_elastic:
                    w0_anchor = fn.anchor_beta * w0_anchor + (1.0 - fn.anchor_beta) * w0.detach()
                    w1_anchor = fn.anchor_beta * w1_anchor + (1.0 - fn.anchor_beta) * w1.detach()
                    w2_anchor = fn.anchor_beta * w2_anchor + (1.0 - fn.anchor_beta) * w2.detach()

        del kv_w, w0_norm, w1_norm, w2_norm
        w0_bf = w0.to(torch.bfloat16)
        w1_bf = w1.to(torch.bfloat16)
        w2_bf = w2.to(torch.bfloat16)
        del w0, w1, w2
        saved_cpu = (w0_bf.to("cpu"), w1_bf.to("cpu"), w2_bf.to("cpu"))

        if apply_to_input:
            self._run_fast_weight_apply_only(ln, fn, x_in, w0_bf, w1_bf, w2_bf, chunk_size)
        del w0_bf, w1_bf, w2_bf
        return saved_cpu

    def _run_fast_weight_apply_only(self, ln, fn, x_seq, w0_bf, w1_bf, w2_bf, chunk_size):
        b, vl_seq, _ = x_seq.shape
        q_w = _dequant_linear(fn.to_qkv, 0, fn.dim)
        q_b = fn.to_qkv.bias[:fn.dim] if fn.to_qkv.bias is not None else None
        proj_w = _dequant_linear(fn.c_proj)
        proj_b = fn.c_proj.bias
        for cs in range(0, vl_seq, chunk_size):
            ce = min(cs + chunk_size, vl_seq)
            x_ln = ln(x_seq[:, cs:ce, :])
            q_raw = F.silu(F.linear(x_ln, q_w, q_b), inplace=True)
            qi = rearrange(q_raw, "b l (h d) -> (b h) l d", h=fn.num_heads)
            del q_raw
            qi = qi / (qi.norm(dim=2, keepdim=True) + 1e-05).to(x_ln.dtype)
            del x_ln
            oi = F.silu(qi @ w0_bf, inplace=True)
            oi.mul_(qi @ w2_bf)
            del qi
            out_c = oi @ w1_bf
            del oi
            out_c = rearrange(out_c, "(b h) l d -> b l (h d)", h=fn.num_heads, b=b)
            out_c = F.linear(fn.o_norm(out_c), proj_w, proj_b)
            x_seq[:, cs:ce, :] += out_c
            del out_c
        del q_w, proj_w

    def _run_fast_weight_low_mem(self, ln, fn, x, shape_info):
        b, vl, d = x.shape
        ttt_config = shape_info["ttt_config"]
        chunk_size = max(1, shape_info["num_img_tokens"] // 2)

        if "w0" in shape_info:
            w0 = shape_info["w0"].float()
            w1 = shape_info["w1"].float()
            w2 = shape_info["w2"].float()
        else:
            w0 = _dequant_3d_param_fp32(fn, "w0").repeat(b, 1, 1)
            w1 = _dequant_3d_param_fp32(fn, "w1").repeat(b, 1, 1)
            w2 = _dequant_3d_param_fp32(fn, "w2").repeat(b, 1, 1)

        w0_norm = w0.detach().norm(dim=1, keepdim=True)
        w1_norm = w1.detach().norm(dim=1, keepdim=True)
        w2_norm = w2.detach().norm(dim=1, keepdim=True)

        use_elastic = fn.elastic_lambda > 0.0
        if use_elastic:
            w0_anchor = w0.clone()
            w1_anchor = w1.clone()
            w2_anchor = w2.clone()
            F0 = torch.zeros_like(w0)
            F1 = torch.zeros_like(w1)
            F2 = torch.zeros_like(w2)

        applied_ranges = []
        can_inplace = True
        for st, en, fw, _, ap in ttt_config:
            if fw and any(max(st, a_st) < min(en, a_en) for a_st, a_en in applied_ranges):
                can_inplace = False
                break
            if ap:
                applied_ranges.append((st, en))

        out_buf = None if can_inplace else torch.empty_like(x)
        q_w = _dequant_linear(fn.to_qkv, 0, fn.dim)
        q_b = fn.to_qkv.bias[:fn.dim] if fn.to_qkv.bias is not None else None
        kv_w = _dequant_linear(fn.to_qkv, fn.dim, 3 * fn.dim)
        kv_b = fn.to_qkv.bias[fn.dim:] if fn.to_qkv.bias is not None else None
        proj_w = _dequant_linear(fn.c_proj)
        proj_b = fn.c_proj.bias

        for start, end, fast_weight, update, apply in ttt_config:
            w0_now, w1_now, w2_now = w0, w1, w2
            if fast_weight:
                w0_grad = torch.zeros_like(w0_now, dtype=torch.float32)
                w1_grad = torch.zeros_like(w1_now, dtype=torch.float32)
                w2_grad = torch.zeros_like(w2_now, dtype=torch.float32)
                w1_t = w1_now.transpose(-1, -2)

                for cs in range(start, end, chunk_size):
                    ce = min(cs + chunk_size, end)
                    x_ln = ln(x[:, cs:ce, :])
                    kv = F.silu(F.linear(x_ln, kv_w, kv_b), inplace=True)
                    ki, vi = rearrange(kv, "b l (kv h d) -> kv (b h) l d", kv=2, h=fn.num_heads)
                    del kv
                    ki = ki / (ki.norm(dim=2, keepdim=True) + 1e-05).to(x_ln.dtype)
                    with torch.autocast(device_type="cuda", enabled=False):
                        lr = fn.lr_fc(x_ln.float())
                    lr = F.softplus(lr.float() + fn.base_lr_inv)
                    lr0i, lr1i, lr2i = rearrange(lr, "b l (h lrs d) -> lrs (b h) l d", lrs=3, h=fn.num_heads, d=fn.lr_dim)
                    del lr, x_ln

                    gate_before_act = ki @ w0_now
                    hidden_before_mul = ki @ w2_now
                    silu_gate = F.silu(gate_before_act, inplace=False)
                    hidden = silu_gate * hidden_before_mul
                    w1_grad.add_(((hidden * lr1i).transpose(-1, -2) @ vi).float())
                    del hidden, lr1i

                    dhidden = vi @ w1_t
                    del vi
                    dhidden_before_mul = dhidden * silu_gate
                    del silu_gate
                    w2_grad.add_(((ki * lr2i).transpose(-1, -2) @ dhidden_before_mul).float())
                    del dhidden_before_mul, lr2i

                    dgate = dhidden * hidden_before_mul
                    del dhidden, hidden_before_mul
                    sigma = torch.sigmoid(gate_before_act)
                    dgate_before_act = dgate * sigma * (1.0 + gate_before_act * (1.0 - sigma))
                    del dgate, sigma, gate_before_act
                    w0_grad.add_(((ki * lr0i).transpose(-1, -2) @ dgate_before_act).float())
                    del dgate_before_act, ki, lr0i

                del w1_t
                w1_grad = sp_support.sp_all_reduce(w1_grad)
                w0_grad = sp_support.sp_all_reduce(w0_grad)
                w2_grad = sp_support.sp_all_reduce(w2_grad)
                w1_grad = _zeropower_ns5(w1_grad, fn.muon_update_steps)
                w0_grad = _zeropower_ns5(w0_grad, fn.muon_update_steps)
                w2_grad = _zeropower_ns5(w2_grad, fn.muon_update_steps)
                w1_now = w1_now + w1_grad
                w0_now = w0_now + w0_grad
                w2_now = w2_now + w2_grad

                if use_elastic:
                    with torch.no_grad():
                        F0 = fn.fisher_alpha * F0 + (1.0 - fn.fisher_alpha) * w0_grad.detach().square()
                        F1 = fn.fisher_alpha * F1 + (1.0 - fn.fisher_alpha) * w1_grad.detach().square()
                        F2 = fn.fisher_alpha * F2 + (1.0 - fn.fisher_alpha) * w2_grad.detach().square()
                        inv_imp0 = 1.0 - F0 / (F0.max() + 1e-08)
                        inv_imp1 = 1.0 - F1 / (F1.max() + 1e-08)
                        inv_imp2 = 1.0 - F2 / (F2.max() + 1e-08)
                    w0_now = w0_now - fn.elastic_lambda * inv_imp0 * (w0_now - w0_anchor)
                    w1_now = w1_now - fn.elastic_lambda * inv_imp1 * (w1_now - w1_anchor)
                    w2_now = w2_now - fn.elastic_lambda * inv_imp2 * (w2_now - w2_anchor)

                del w0_grad, w1_grad, w2_grad

                w0_now = w0_now / (w0_now.norm(dim=1, keepdim=True) + 1e-05) * w0_norm
                w1_now = w1_now / (w1_now.norm(dim=1, keepdim=True) + 1e-05) * w1_norm
                w2_now = w2_now / (w2_now.norm(dim=1, keepdim=True) + 1e-05) * w2_norm

                if update:
                    w0, w1, w2 = w0_now, w1_now, w2_now
                    if use_elastic:
                        w0_anchor = fn.anchor_beta * w0_anchor + (1.0 - fn.anchor_beta) * w0.detach()
                        w1_anchor = fn.anchor_beta * w1_anchor + (1.0 - fn.anchor_beta) * w1.detach()
                        w2_anchor = fn.anchor_beta * w2_anchor + (1.0 - fn.anchor_beta) * w2.detach()

            if apply:
                for cs in range(start, end, chunk_size):
                    ce = min(cs + chunk_size, end)
                    x_ln = ln(x[:, cs:ce, :])
                    q_raw = F.silu(F.linear(x_ln, q_w, q_b), inplace=True)
                    qi = rearrange(q_raw, "b l (h d) -> (b h) l d", h=fn.num_heads)
                    del q_raw
                    qi = qi / (qi.norm(dim=2, keepdim=True) + 1e-05).to(x_ln.dtype)
                    del x_ln
                    oi = F.silu(qi @ w0_now, inplace=True)
                    oi.mul_(qi @ w2_now)
                    del qi
                    out_c = oi @ w1_now
                    del oi
                    out_c = rearrange(out_c, "(b h) l d -> b l (h d)", h=fn.num_heads, b=b)
                    out_c = F.linear(fn.o_norm(out_c), proj_w, proj_b)
                    if can_inplace:
                        x[:, cs:ce, :] += out_c
                    else:
                        out_buf[:, cs:ce, :] = out_c
                    del out_c

        del q_w, kv_w, proj_w
        if not can_inplace:
            x += out_buf
        return x

    def _run_block_low_mem(self, block, x, shape_info):
        vis_dict = None
        l = shape_info["num_img_tokens"]
        for module, length_dim in zip(block.module_list, block.length_dim_list):
            fn = module["f"]
            ln = module["ln"]
            if length_dim == "l" and shape_info.get("num_triplane_tokens", 0) == 0 and isinstance(fn, _block_mod.SelfAttention):
                self._run_self_attn_inplace(ln, fn, x, l)
            elif isinstance(fn, _block_mod.MLP):
                self._run_mlp_inplace(ln, fn, x, l)
            elif isinstance(fn, _lact_ttt_mod.FastWeightGluMLPMultihead):
                x = self._run_fast_weight_low_mem(ln, fn, x, shape_info)
            else:
                residual = x
                sub = ln(x)
                sub, vis_dict = fn(sub, vis_dict, shape_info)
                x = residual + sub
                del residual, sub
        return x

    def reconstruct(self, input, virtual):
        if not self._weights_compressed:
            self._compress_weights()
        _clear_gpu_cache()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self._reconstruct_impl(input, virtual)

    def _can_two_phase(self, sp_world_size, ttt_config, num_input_tokens, total_tokens):
        if sp_world_size != 1:
            return False
        for blk in self.blocks:
            for module, length_dim in zip(blk.module_list, blk.length_dim_list):
                fn = module["f"]
                if length_dim == "l" and isinstance(fn, _block_mod.SelfAttention):
                    continue
                if isinstance(fn, (_block_mod.MLP, _lact_ttt_mod.FastWeightGluMLPMultihead)):
                    continue
                return False
        seen_apply = False
        apply_cov = []
        for st, en, fw, upd, ap in ttt_config:
            if fw or upd:
                if seen_apply or en > num_input_tokens or not upd or ap:
                    return False
            if ap:
                seen_apply = True
                if fw or upd:
                    return False
                apply_cov.append((st, en))
        apply_cov.sort()
        cur = 0
        for st, en in apply_cov:
            if st != cur:
                return False
            cur = en
        return cur == total_tokens

    def _reconstruct_impl(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1)
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        full_in_image = input['image']
        B, _, C, H, W = full_in_image.shape
        ps = self.patch_size
        N_patches = (H // ps) * (W // ps)
        total_views = num_input_views + num_virtual_views

        in_img_local = sp_support.sp_input_broadcast_scatter(full_in_image, scatter_dim=1)
        in_fxfycxcy = sp_support.sp_input_broadcast_scatter(input['fxfycxcy'], scatter_dim=1)
        in_c2w = sp_support.sp_input_broadcast_scatter(input['c2w'], scatter_dim=1)

        virt_fxfycxcy = sp_support.sp_input_broadcast_scatter(virtual['fxfycxcy'].contiguous(), scatter_dim=1)
        virt_c2w = sp_support.sp_input_broadcast_scatter(virtual['c2w'].contiguous(), scatter_dim=1)
        has_virt_idx = 'input_indices' in virtual
        if has_virt_idx:
            virt_idx = sp_support.sp_input_broadcast_scatter(virtual['input_indices'].contiguous(), scatter_dim=1)
            virt_img_local = None
        else:
            virt_idx = None
            virt_img_local = sp_support.sp_input_broadcast_scatter(virtual['image'].contiguous(), scatter_dim=1)

        num_img_tokens = N_patches
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens
        total_tokens = num_input_tokens + num_target_tokens
        if self.ttt_scan == "ar":
            ttt_config = ar_ttt_op(
                update_minibatch=num_img_tokens * self.config.model.get("miniupdate_views", 4) // sp_world_size,
                length=total_tokens,
                update_length=num_input_tokens,
            )
        elif self.ttt_scan == "full":
            ttt_config = full_ttt_op(
                update_minibatch=num_input_tokens,
                apply_only_minibatch=0,
                length=total_tokens,
                update_length=num_input_tokens,
            )

        sh_dim = (self.config.model.gaussians.sh_degree + 1) ** 2
        g_dim = 3 + sh_dim * 3 + 3 + 4 + 1
        p_view = H * W
        num_local_gaussians = num_virtual_views * p_view
        max_scaling = self.config.model.gaussians.get('max_scaling', -1.2)
        max_dist = self.config.model.get('max_dist', 500)

        if self._can_two_phase(sp_world_size, ttt_config, num_input_tokens, total_tokens):
            # Phase I: Input views only (half sequence memory)
            input_tokens = None
            for v in range(num_input_views):
                ro, rd = compute_rays(in_fxfycxcy[:, v:v+1], in_c2w[:, v:v+1], H, W)
                posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), in_img_local[:, v:v+1] * 2.0 - 1.0], dim=2)
                del ro, rd
                tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
                del posed
                if input_tokens is None:
                    input_tokens = torch.empty((B, num_input_tokens, self.dim), device=tok.device, dtype=tok.dtype)
                input_tokens[:, v * N_patches : (v + 1) * N_patches, :] = tok
                del tok

            dev = input_tokens.device
            tok_dtype = input_tokens.dtype
            fw_chunk = max(1, num_img_tokens // 2)
            saved_fw_cpu = [None] * self.num_layers

            for i in range(self.num_layers):
                is_last_blk = (i == self.num_layers - 1)
                blk = self.blocks[i]
                for module, length_dim in zip(blk.module_list, blk.length_dim_list):
                    fn = module["f"]
                    ln = module["ln"]
                    if length_dim == "l" and isinstance(fn, _block_mod.SelfAttention):
                        self._run_self_attn_inplace(ln, fn, input_tokens, num_img_tokens)
                    elif isinstance(fn, _lact_ttt_mod.FastWeightGluMLPMultihead):
                        saved_fw_cpu[i] = self._run_fast_weight_update_and_input_apply(
                            ln, fn, input_tokens, ttt_config, fw_chunk, apply_to_input=(not is_last_blk)
                        )
                        if is_last_blk:
                            break
                    elif isinstance(fn, _block_mod.MLP):
                        if not is_last_blk:
                            self._run_mlp_inplace(ln, fn, input_tokens, num_img_tokens)

            del input_tokens
            _clear_gpu_cache()

            # Phase II-A: Stream virtual views in batches of 8 views
            prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
            opacity_all = None
            query_cpu = torch.empty((B, num_target_tokens, self.dim), device="cpu", dtype=tok_dtype)
            q_batch_views = 8

            for v_start in range(0, num_virtual_views, q_batch_views):
                v_end = min(v_start + q_batch_views, num_virtual_views)
                cur_vs = v_end - v_start
                is_last_qbatch = (v_end == num_virtual_views)
                q_batch = torch.empty((B, cur_vs * N_patches, self.dim), device=dev, dtype=tok_dtype)

                for local_v, v in enumerate(range(v_start, v_end)):
                    ro, rd = compute_rays(virt_fxfycxcy[:, v:v+1], virt_c2w[:, v:v+1], H, W)
                    if has_virt_idx:
                        idx_v = virt_idx[:, v:v+1].long().view(B, 1, 1, 1, 1).expand(-1, -1, C, H, W)
                        v_img = torch.gather(full_in_image, dim=1, index=idx_v)
                    else:
                        v_img = virt_img_local[:, v:v+1]
                    posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), v_img * 2.0 - 1.0], dim=2)
                    del ro, rd, v_img
                    tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
                    del posed
                    q_batch[:, local_v * N_patches : (local_v + 1) * N_patches, :] = tok
                    del tok

                for i in range(self.num_layers):
                    blk = self.blocks[i]
                    for module, length_dim in zip(blk.module_list, blk.length_dim_list):
                        fn = module["f"]
                        ln = module["ln"]
                        if length_dim == "l" and isinstance(fn, _block_mod.SelfAttention):
                            self._run_self_attn_inplace(ln, fn, q_batch, num_img_tokens)
                        elif isinstance(fn, _lact_ttt_mod.FastWeightGluMLPMultihead):
                            w0_c, w1_c, w2_c = saved_fw_cpu[i]
                            w0_g = w0_c.to(dev)
                            w1_g = w1_c.to(dev)
                            w2_g = w2_c.to(dev)
                            if is_last_qbatch:
                                saved_fw_cpu[i] = None
                            del w0_c, w1_c, w2_c
                            self._run_fast_weight_apply_only(ln, fn, q_batch, w0_g, w1_g, w2_g, fw_chunk)
                            del w0_g, w1_g, w2_g
                        elif isinstance(fn, _block_mod.MLP):
                            self._run_mlp_inplace(ln, fn, q_batch, num_img_tokens)

                if prune_ratio > 0.0:
                    for local_v, v in enumerate(range(v_start, v_end)):
                        qv = q_batch[:, local_v * N_patches : (local_v + 1) * N_patches, :]
                        gv = self.decoder(qv).reshape(B, p_view, g_dim)
                        del qv
                        opv = gv[:, :, -1:] - 2.0
                        if opacity_all is None:
                            opacity_all = torch.empty((B, num_local_gaussians, 1), device=dev, dtype=opv.dtype)
                        opacity_all[:, v * p_view : (v + 1) * p_view, :] = opv
                        del gv, opv

                query_cpu[:, v_start * N_patches : v_end * N_patches, :] = q_batch.to("cpu")
                del q_batch
                _clear_gpu_cache()

            del saved_fw_cpu

            # Phase II-B: Strip-wise decode directly into final FP32 output buffer
            hh, ww = H // ps, W // ps
            rows_per_strip = min(4, max(1, hh))
            strips = []
            for v in range(num_virtual_views):
                for r0 in range(0, hh, rows_per_strip):
                    r1 = min(r0 + rows_per_strip, hh)
                    s = v * p_view + r0 * ps * W
                    e = v * p_view + r1 * ps * W
                    strips.append((v, r0, r1, s, e))

            if prune_ratio > 0.0:
                random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
                if num_input_views >= 64:
                    prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                    random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
                random_ratio = (1 - prune_ratio) * random_ratio
                keepnum = int(prune_ratio * num_local_gaussians)
                sort_idx = opacity_all.argsort(dim=1, descending=True)
                del opacity_all
                keep_idx = sort_idx[:, :keepnum]
                rest_idx = sort_idx[:, keepnum:]
                if random_ratio > 0.0:
                    randnum = int(random_ratio * num_local_gaussians)
                    rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                    keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
                del sort_idx, rest_idx

                out_n = keep_idx.size(1)
                strip_ends_gpu = torch.tensor([st[4] for st in strips], device=dev, dtype=torch.long)
                per_b_meta = []
                for b_i in range(B):
                    k1d = keep_idx[b_i].squeeze(-1)
                    order = k1d.argsort()
                    k_sorted = k1d[order]
                    bounds = [0] + torch.searchsorted(k_sorted, strip_ends_gpu, right=False).cpu().tolist()
                    per_b_meta.append((k_sorted.to(dtype=torch.int32).cpu(), order.to(dtype=torch.int32).cpu(), bounds))
                    del k1d, order, k_sorted
                del keep_idx, strip_ends_gpu
                _clear_gpu_cache()
            else:
                out_n = num_local_gaussians
                per_b_meta = None

            out_xyz = torch.empty((B, out_n, 3), device=dev, dtype=torch.float32)
            out_feat = torch.empty((B, out_n, sh_dim, 3), device=dev, dtype=torch.float32)
            out_scale = torch.empty((B, out_n, 3), device=dev, dtype=torch.float32)
            out_rot = torch.empty((B, out_n, 4), device=dev, dtype=torch.float32)
            out_opa = torch.empty((B, out_n, 1), device=dev, dtype=torch.float32)

            for st_idx, (v, r0, r1, s, e) in enumerate(strips):
                hs_p = r1 - r0
                p_st = hs_p * ps * W
                tok0 = v * N_patches + r0 * ww
                tok1 = v * N_patches + r1 * ww
                qv = query_cpu[:, tok0:tok1, :].to(dev)
                gv = self.decoder(qv).reshape(B, p_st, g_dim)
                del qv
                xyz_v, feat_v, scale_v, rot_v, opa_v = gv.split([3, sh_dim * 3, 3, 4, 1], dim=2)
                feat_v = feat_v.reshape(B, p_st, sh_dim, 3)
                scale_v = (scale_v - 2.3).clamp(max=max_scaling)
                opa_v = opa_v - 2.0

                ro_v, rd_v = compute_rays(virt_fxfycxcy[:, v:v+1], virt_c2w[:, v:v+1], H, W, r0 * ps, r1 * ps)
                xyz_v = rearrange(xyz_v, "b (v1 h w ph pw) c -> b v1 c (h ph) (w pw)", v1=1, h=hs_p, w=ww, ph=ps, pw=ps)
                xyz_v = xyz_v.mean(dim=2, keepdim=True).sigmoid() * max_dist
                xyz_v = ro_v + xyz_v * rd_v
                del ro_v, rd_v
                xyz_v = rearrange(xyz_v, "b v1 c (h ph) (w pw) -> b (v1 h w ph pw) c", ph=ps, pw=ps)

                if per_b_meta is None:
                    out_xyz[:, s:e] = xyz_v.float()
                    out_feat[:, s:e] = feat_v.float()
                    out_scale[:, s:e] = scale_v.float()
                    out_rot[:, s:e] = rot_v.float()
                    out_opa[:, s:e] = opa_v.float()
                else:
                    for b_i in range(B):
                        k_s, d_s, bounds = per_b_meta[b_i]
                        p0, p1 = bounds[st_idx], bounds[st_idx + 1]
                        if p1 > p0:
                            src_i = (k_s[p0:p1] - s).to(device=dev, dtype=torch.long)
                            dst_i = d_s[p0:p1].to(device=dev, dtype=torch.long)
                            out_xyz[b_i, dst_i] = xyz_v[b_i, src_i].float()
                            out_feat[b_i, dst_i] = feat_v[b_i, src_i].float()
                            out_scale[b_i, dst_i] = scale_v[b_i, src_i].float()
                            out_rot[b_i, dst_i] = rot_v[b_i, src_i].float()
                            out_opa[b_i, dst_i] = opa_v[b_i, src_i].float()
                            del src_i, dst_i
                del gv, xyz_v, feat_v, scale_v, rot_v, opa_v

            del query_cpu, per_b_meta
            _clear_gpu_cache()
            return dict(xyz=out_xyz, feature=out_feat, scale=out_scale, rotation=out_rot, opacity=out_opa)

        image_tokens = None
        for v in range(num_input_views):
            ro, rd = compute_rays(in_fxfycxcy[:, v:v+1], in_c2w[:, v:v+1], H, W)
            posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), in_img_local[:, v:v+1] * 2.0 - 1.0], dim=2)
            del ro, rd
            tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
            del posed
            if image_tokens is None:
                image_tokens = torch.empty((B, total_views * N_patches, self.dim), device=tok.device, dtype=tok.dtype)
            image_tokens[:, v * N_patches : (v + 1) * N_patches, :] = tok
            del tok

        for v in range(num_virtual_views):
            ro, rd = compute_rays(virt_fxfycxcy[:, v:v+1], virt_c2w[:, v:v+1], H, W)
            if has_virt_idx:
                idx_v = virt_idx[:, v:v+1].long().view(B, 1, 1, 1, 1).expand(-1, -1, C, H, W)
                v_img = torch.gather(full_in_image, dim=1, index=idx_v)
            else:
                v_img = virt_img_local[:, v:v+1]
            posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), v_img * 2.0 - 1.0], dim=2)
            del ro, rd, v_img
            tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
            del posed
            slot = num_input_views + v
            image_tokens[:, slot * N_patches : (slot + 1) * N_patches, :] = tok
            del tok

        num_img_tokens = N_patches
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
            "ttt_config": ttt_config,
        }

        for i in range(self.num_layers):
            image_tokens = self._run_block_low_mem(self.blocks[i], image_tokens, info)

        sh_dim = (self.config.model.gaussians.sh_degree + 1) ** 2
        g_dim = 3 + sh_dim * 3 + 3 + 4 + 1
        p_view = H * W
        num_local_gaussians = num_virtual_views * p_view
        max_scaling = self.config.model.gaussians.get('max_scaling', -1.2)
        max_dist = self.config.model.get('max_dist', 500)
        q_offset = num_input_views * N_patches

        if sp_world_size == 1:
            dev = image_tokens.device
            hh, ww = H // ps, W // ps
            rows_per_strip = min(4, max(1, hh))
            strips = []
            for v in range(num_virtual_views):
                for r0 in range(0, hh, rows_per_strip):
                    r1 = min(r0 + rows_per_strip, hh)
                    s = v * p_view + r0 * ps * W
                    e = v * p_view + r1 * ps * W
                    strips.append((v, r0, r1, s, e))

            prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
            if prune_ratio > 0.0:
                opacity_all = None
                for v in range(num_virtual_views):
                    qv = image_tokens[:, q_offset + v * N_patches : q_offset + (v + 1) * N_patches, :]
                    gv = self.decoder(qv).reshape(B, p_view, g_dim)
                    del qv
                    opv = gv[:, :, -1:] - 2.0
                    if opacity_all is None:
                        opacity_all = torch.empty((B, num_local_gaussians, 1), device=dev, dtype=opv.dtype)
                    opacity_all[:, v * p_view : (v + 1) * p_view, :] = opv
                    del gv, opv
            else:
                opacity_all = None

            query_cpu = image_tokens[:, q_offset:, :].to("cpu")
            del image_tokens
            torch.cuda.empty_cache()

            if prune_ratio > 0.0:
                random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
                if num_input_views >= 64:
                    prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                    random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
                random_ratio = (1 - prune_ratio) * random_ratio
                keepnum = int(prune_ratio * num_local_gaussians)
                sort_idx = opacity_all.argsort(dim=1, descending=True)
                del opacity_all
                keep_idx = sort_idx[:, :keepnum]
                rest_idx = sort_idx[:, keepnum:]
                if random_ratio > 0.0:
                    randnum = int(random_ratio * num_local_gaussians)
                    rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                    keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
                del sort_idx, rest_idx

                out_n = keep_idx.size(1)
                strip_ends_gpu = torch.tensor([st[4] for st in strips], device=dev, dtype=torch.long)
                per_b_meta = []
                for b_i in range(B):
                    k1d = keep_idx[b_i].squeeze(-1)
                    order = k1d.argsort()
                    k_sorted = k1d[order]
                    bounds = [0] + torch.searchsorted(k_sorted, strip_ends_gpu, right=False).cpu().tolist()
                    per_b_meta.append((k_sorted.to(dtype=torch.int32).cpu(), order.to(dtype=torch.int32).cpu(), bounds))
                    del k1d, order, k_sorted
                del keep_idx, strip_ends_gpu
                _clear_gpu_cache()
            else:
                out_n = num_local_gaussians
                per_b_meta = None

            out_xyz = torch.empty((B, out_n, 3), device=dev, dtype=torch.float32)
            out_feat = torch.empty((B, out_n, sh_dim, 3), device=dev, dtype=torch.float32)
            out_scale = torch.empty((B, out_n, 3), device=dev, dtype=torch.float32)
            out_rot = torch.empty((B, out_n, 4), device=dev, dtype=torch.float32)
            out_opa = torch.empty((B, out_n, 1), device=dev, dtype=torch.float32)

            for st_idx, (v, r0, r1, s, e) in enumerate(strips):
                hs_p = r1 - r0
                p_st = hs_p * ps * W
                tok0 = v * N_patches + r0 * ww
                tok1 = v * N_patches + r1 * ww
                qv = query_cpu[:, tok0:tok1, :].to(dev)
                gv = self.decoder(qv).reshape(B, p_st, g_dim)
                del qv
                xyz_v, feat_v, scale_v, rot_v, opa_v = gv.split([3, sh_dim * 3, 3, 4, 1], dim=2)
                feat_v = feat_v.reshape(B, p_st, sh_dim, 3)
                scale_v = (scale_v - 2.3).clamp(max=max_scaling)
                opa_v = opa_v - 2.0

                ro_v, rd_v = compute_rays(virt_fxfycxcy[:, v:v+1], virt_c2w[:, v:v+1], H, W, r0 * ps, r1 * ps)
                xyz_v = rearrange(xyz_v, "b (v1 h w ph pw) c -> b v1 c (h ph) (w pw)", v1=1, h=hs_p, w=ww, ph=ps, pw=ps)
                xyz_v = xyz_v.mean(dim=2, keepdim=True).sigmoid() * max_dist
                xyz_v = ro_v + xyz_v * rd_v
                del ro_v, rd_v
                xyz_v = rearrange(xyz_v, "b v1 c (h ph) (w pw) -> b (v1 h w ph pw) c", ph=ps, pw=ps)

                if per_b_meta is None:
                    out_xyz[:, s:e] = xyz_v.float()
                    out_feat[:, s:e] = feat_v.float()
                    out_scale[:, s:e] = scale_v.float()
                    out_rot[:, s:e] = rot_v.float()
                    out_opa[:, s:e] = opa_v.float()
                else:
                    for b_i in range(B):
                        k_s, d_s, bounds = per_b_meta[b_i]
                        p0, p1 = bounds[st_idx], bounds[st_idx + 1]
                        if p1 > p0:
                            src_i = (k_s[p0:p1] - s).to(device=dev, dtype=torch.long)
                            dst_i = d_s[p0:p1].to(device=dev, dtype=torch.long)
                            out_xyz[b_i, dst_i] = xyz_v[b_i, src_i].float()
                            out_feat[b_i, dst_i] = feat_v[b_i, src_i].float()
                            out_scale[b_i, dst_i] = scale_v[b_i, src_i].float()
                            out_rot[b_i, dst_i] = rot_v[b_i, src_i].float()
                            out_opa[b_i, dst_i] = opa_v[b_i, src_i].float()
                            del src_i, dst_i
                del gv, xyz_v, feat_v, scale_v, rot_v, opa_v

            del query_cpu, per_b_meta
            torch.cuda.empty_cache()
            return dict(xyz=out_xyz, feature=out_feat, scale=out_scale, rotation=out_rot, opacity=out_opa)

        query_tokens = image_tokens[:, q_offset:, :]
        gaussians = self.decoder(query_tokens).reshape(B, num_local_gaussians, g_dim)
        del image_tokens, query_tokens
        xyz, features, scaling, rotation, opacity = gaussians.split([3, sh_dim * 3, 3, 4, 1], dim=2)
        features = features.reshape(B, num_local_gaussians, sh_dim, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=max_scaling)
        opacity = opacity - 2.0
        virt_ro, virt_rd = compute_rays(virt_fxfycxcy, virt_c2w, H, W)
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // ps, w=W // ps, ph=ps, pw=ps)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * max_dist
        xyz = virt_ro + xyz * virt_rd
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=ps, pw=ps)
        tot_g = num_local_gaussians * sp_world_size
        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=tot_g)
        features = sp_support.sp_all_gather(features, gather_dim=1, length=tot_g)
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=tot_g)
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=tot_g)
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=tot_g)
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