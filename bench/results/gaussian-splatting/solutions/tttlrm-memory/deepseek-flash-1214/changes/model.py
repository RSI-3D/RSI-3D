import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange

from utils.metrics import compute_psnr, compute_lpips, compute_ssim
from utils import camera_utils 
from .block import Block, _init_weights
from .lact_ttt import (
    ar_ttt_op,
    full_ttt_op,
    silu_backprop,
    zeropower_via_newtonschulz5,
)
from utils import sp_support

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


def _autocast_output_dtype(fallback):
    try:
        enabled = torch.is_autocast_enabled("cuda")
    except TypeError:
        enabled = torch.is_autocast_enabled()
    if not enabled:
        return fallback
    try:
        return torch.get_autocast_dtype("cuda")
    except TypeError:
        return torch.get_autocast_gpu_dtype()


def _linear_slice(linear, x, start, stop):
    if linear.weight.dtype == torch.bfloat16 and x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    weight = linear.weight[start:stop]
    if linear.bias is None:
        return F.linear(x, weight)
    return F.linear(x, weight, linear.bias[start:stop])


def _linear_like(linear, x):
    if linear.weight.dtype == torch.bfloat16 and x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    return linear(x)


def _matmul_like(left, right):
    if left.dtype != right.dtype:
        if left.dtype == torch.bfloat16:
            right = right.to(torch.bfloat16)
        elif right.dtype == torch.bfloat16:
            left = left.to(torch.bfloat16)
    return left @ right


def _decoder_forward(decoder, x):
    x = decoder[0](x)
    return _linear_like(decoder[1], x)


def _bf16_matmul_fp32(left, right):
    # The baseline computes these products in BF16 with FP32 accumulation.
    # Keeping the accumulation unrounded across token chunks removes the
    # multi-gigabyte intermediates without introducing per-chunk BF16 sums.
    with torch.autocast("cuda", enabled=False):
        return torch.bmm(
            left.to(torch.bfloat16).float(),
            right.to(torch.bfloat16).float(),
        )


def _chunked_ttt_forward(module, norm, residual, shape_info, chunk_size=4096):
    """Streaming equivalent of FastWeightGluMLPMultihead.forward."""
    batch = residual.size(0)
    num_heads = module.num_heads
    head_dim = module.head_dim
    dim = num_heads * head_dim

    if "w0" in shape_info:
        w0 = shape_info["w0"]
        w1 = shape_info["w1"]
        w2 = shape_info["w2"]
    else:
        w0 = module.w0.repeat(batch, 1, 1)
        w1 = module.w1.repeat(batch, 1, 1)
        w2 = module.w2.repeat(batch, 1, 1)

    w0_norm = w0.detach().float().norm(dim=1, keepdim=True)
    w1_norm = w1.detach().float().norm(dim=1, keepdim=True)
    w2_norm = w2.detach().float().norm(dim=1, keepdim=True)
    output_offset = 0

    for start, end, fast_weight, update, apply in shape_info["ttt_config"]:
        if fast_weight:
            grad0 = torch.zeros_like(w0, dtype=torch.float32)
            grad1 = torch.zeros_like(w1, dtype=torch.float32)
            grad2 = torch.zeros_like(w2, dtype=torch.float32)

            for offset in range(start, end, chunk_size):
                stop = min(offset + chunk_size, end)
                xc = norm(residual[:, offset:stop])

                kc = _linear_slice(module.to_qkv, xc, dim, 2 * dim)
                vc = _linear_slice(module.to_qkv, xc, 2 * dim, 3 * dim)
                kc = rearrange(
                    F.silu(kc, inplace=True),
                    "b l (h d) -> (b h) l d",
                    h=num_heads,
                )
                vc = rearrange(
                    F.silu(vc, inplace=True),
                    "b l (h d) -> (b h) l d",
                    h=num_heads,
                )
                kc = kc / (
                    kc.norm(dim=2, keepdim=True) + 1e-5
                ).to(xc.dtype)

                with torch.autocast("cuda", enabled=False):
                    lr = module.lr_fc(xc.float())
                lr = F.softplus(lr.float() + module.base_lr_inv)
                lr0, lr1, lr2 = rearrange(
                    lr,
                    "b l (rs h d) -> rs (b h) l d",
                    rs=3,
                    h=num_heads,
                    d=module.lr_dim,
                )

                gate = _matmul_like(kc, w0)
                hidden_before = _matmul_like(kc, w2)
                hidden = F.silu(gate, inplace=False) * hidden_before
                dhidden = _matmul_like(vc, w1.transpose(-1, -2))
                dhidden_before = dhidden * F.silu(gate, inplace=False)
                dgate_before = silu_backprop(
                    dhidden * hidden_before, gate
                )

                grad0 += _bf16_matmul_fp32(
                    (kc * lr0).transpose(-1, -2), dgate_before
                )
                grad1 += _bf16_matmul_fp32(
                    (hidden * lr1).transpose(-1, -2), vc
                )
                grad2 += _bf16_matmul_fp32(
                    (kc * lr2).transpose(-1, -2), dhidden_before
                )

            grad0 = sp_support.sp_all_reduce(grad0)
            grad1 = sp_support.sp_all_reduce(grad1)
            grad2 = sp_support.sp_all_reduce(grad2)
            w0_now = w0.float() + zeropower_via_newtonschulz5(
                grad0, module.muon_update_steps
            )
            w1_now = w1.float() + zeropower_via_newtonschulz5(
                grad1, module.muon_update_steps
            )
            w2_now = w2.float() + zeropower_via_newtonschulz5(
                grad2, module.muon_update_steps
            )
            w0_now = (
                w0_now / (w0_now.norm(dim=1, keepdim=True) + 1e-5) * w0_norm
            )
            w1_now = (
                w1_now / (w1_now.norm(dim=1, keepdim=True) + 1e-5) * w1_norm
            )
            w2_now = (
                w2_now / (w2_now.norm(dim=1, keepdim=True) + 1e-5) * w2_norm
            )
            if update:
                w0, w1, w2 = w0_now, w1_now, w2_now

        if apply:
            for offset in range(start, end, chunk_size):
                stop = min(offset + chunk_size, end)
                length = stop - offset
                xc = norm(
                    residual[
                        :, output_offset : output_offset + length
                    ]
                )
                qc = _linear_slice(module.to_qkv, xc, 0, dim)
                qc = rearrange(
                    F.silu(qc, inplace=True),
                    "b l (h d) -> (b h) l d",
                    h=num_heads,
                )
                qc = qc / (
                    qc.norm(dim=2, keepdim=True) + 1e-5
                ).to(xc.dtype)
                oc = (
                    F.silu(_matmul_like(qc, w0), inplace=True)
                    * _matmul_like(qc, w2)
                )
                oc = _matmul_like(oc, w1)
                oc = rearrange(
                    oc,
                    "(b h) l d -> b l (h d)",
                    b=batch,
                    h=num_heads,
                )
                oc = module.o_norm(oc)
                oc = _linear_like(module.c_proj, oc)
                residual[
                    :, output_offset : output_offset + length
                ].add_(oc)
                output_offset += length

    return None, {"w0": w0, "w1": w1, "w2": w2}


def _chunked_mlp_forward(module, norm, residual, chunk_size=4096):
    batch, length, dim = residual.shape
    flat_residual = residual.reshape(-1, dim)
    for offset in range(0, batch * length, chunk_size):
        stop = min(offset + chunk_size, batch * length)
        value = norm(flat_residual[offset:stop])
        if module.c_fc.weight.dtype == torch.bfloat16 and value.dtype != torch.bfloat16:
            value = value.to(torch.bfloat16)
        value = module.c_fc(value)
        value = module.gelu(value)
        flat_residual[offset:stop].add_(_linear_like(module.c_proj, value))
    return residual, None


def _memory_efficient_block_forward(block, x, shape_info):
    vis_dict = None
    for module, length_dim in zip(block.module_list, block.length_dim_list):
        residual = x
        fn = module["f"]

        if length_dim == "l" and hasattr(fn, "use_qk_norm"):
            batch, total_tokens, dim = residual.shape
            view_tokens = shape_info["num_img_tokens"]
            views = batch * (total_tokens // view_tokens)
            flat_residual = residual.reshape(views, view_tokens, dim)
            for offset in range(0, views, 1):
                stop = min(offset + 1, views)
                value_input = module["ln"](flat_residual[offset:stop])
                if fn.to_qkv.weight.dtype == torch.bfloat16 and value_input.dtype != torch.bfloat16:
                    value_input = value_input.to(torch.bfloat16)
                value, vis_dict = fn(
                    value_input, vis_dict, shape_info
                )
                flat_residual[offset:stop].add_(value)
        elif (
            length_dim == "vl"
            and hasattr(fn, "w0")
            and hasattr(fn, "w1")
            and hasattr(fn, "w2")
            and fn.elastic_lambda == 0.0
        ):
            _, vis_dict = _chunked_ttt_forward(
                fn, module["ln"], residual, shape_info
            )
        elif length_dim == "vl" and hasattr(fn, "c_fc"):
            residual, vis_dict = _chunked_mlp_forward(
                fn, module["ln"], residual
            )
        else:
            value, vis_dict = fn(
                module["ln"](residual), vis_dict, shape_info
            )
            residual.add_(value)
        x = residual
    return x, vis_dict


def _stream_decode_and_prune(
    model,
    query_tokens,
    virtual_fxfycxcy,
    virtual_c2w,
    H,
    W,
    num_virtual_views,
    num_input_views,
    chunk_tokens=8192,
):
    batch, query_length, dim = query_tokens.shape
    gaussian_cfg = model.config.model.gaussians
    sh_count = (gaussian_cfg.sh_degree + 1) ** 2
    patches_per_token = model.patch_size ** 2
    fields_per_gaussian = 3 + sh_count * 3 + 3 + 4 + 1
    gaussians_per_token = patches_per_token
    total_gaussians = query_length * gaussians_per_token
    output_dtype = _autocast_output_dtype(query_tokens.dtype)

    # First pass: retain only opacity so the global pruning choice is made
    # without keeping the multi-field decoder output for every Gaussian.
    raw_opacity = torch.empty(
        (batch, total_gaussians),
        device=query_tokens.device,
        dtype=output_dtype,
    )
    for start in range(0, query_length, chunk_tokens):
        stop = min(start + chunk_tokens, query_length)
        decoded = _decoder_forward(model.decoder, query_tokens[:, start:stop])
        decoded = decoded.reshape(batch, -1, fields_per_gaussian)
        raw_opacity[:, start * gaussians_per_token : stop * gaussians_per_token] = decoded[:, :, -1]
    opacity = raw_opacity - 2.0
    del raw_opacity

    prune_ratio = gaussian_cfg.get("prune_ratio", 0.0)
    random_ratio = gaussian_cfg.get("random_ratio", 0.0)
    if num_input_views >= 64:
        prune_ratio = gaussian_cfg.get("prune_ratio_64", 0.30)
        random_ratio = gaussian_cfg.get("random_ratio_64", 0.05)

    if prune_ratio > 0.0:
        random_ratio = (1.0 - prune_ratio) * random_ratio
        keepnum = int(prune_ratio * total_gaussians)
        sort_idx = opacity.argsort(dim=1, descending=True)
        keep_idx = sort_idx[:, :keepnum]
        rest_idx = sort_idx[:, keepnum:]
        del sort_idx
        if random_ratio > 0.0:
            randnum = int(random_ratio * total_gaussians)
            rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
            keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
        del rest_idx
    else:
        keep_idx = torch.arange(
            total_gaussians, device=query_tokens.device
        ).unsqueeze(0).expand(batch, -1).clone()
    del opacity

    kept = keep_idx.size(1)
    xyz_out = torch.empty(
        (batch, kept, 3), device=query_tokens.device, dtype=torch.float32
    )
    feature_out = torch.empty(
        (batch, kept, sh_count, 3),
        device=query_tokens.device,
        dtype=torch.float32,
    )
    scale_out = torch.empty(
        (batch, kept, 3), device=query_tokens.device, dtype=torch.float32
    )
    rotation_out = torch.empty(
        (batch, kept, 4), device=query_tokens.device, dtype=torch.float32
    )
    opacity_out = torch.empty(
        (batch, kept, 1), device=query_tokens.device, dtype=torch.float32
    )

    slots = torch.full(
        (batch, total_gaussians),
        -1,
        device=query_tokens.device,
        dtype=torch.long,
    )
    slots.scatter_(
        1,
        keep_idx,
        torch.arange(kept, device=query_tokens.device)
        .unsqueeze(0)
        .expand(batch, -1),
    )
    del keep_idx

    ray_o, ray_d = compute_rays(virtual_fxfycxcy, virtual_c2w, H, W)
    ray_o = ray_o.permute(0, 1, 3, 4, 2).reshape(
        batch, num_virtual_views * H * W, 3
    ).contiguous()
    ray_d = ray_d.permute(0, 1, 3, 4, 2).reshape(
        batch, num_virtual_views * H * W, 3
    ).contiguous()

    patch_size = model.patch_size
    w_patches = W // patch_size
    pixels_per_view = H * W
    max_dist = model.config.model.get("max_dist", 500)
    max_scaling = gaussian_cfg.get("max_scaling", -1.2)

    # Second pass: decode in chunks and write only retained Gaussians into
    # their final FP32 layout.
    for start in range(0, query_length, chunk_tokens):
        stop = min(start + chunk_tokens, query_length)
        decoded = _decoder_forward(model.decoder, query_tokens[:, start:stop])
        decoded = decoded.reshape(batch, -1, fields_per_gaussian)
        row_start = start * gaussians_per_token
        row_stop = stop * gaussians_per_token
        row_ids = torch.arange(
            row_start, row_stop, device=query_tokens.device
        )

        for batch_index in range(batch):
            batch_slots = slots[batch_index, row_start:row_stop]
            mask = batch_slots >= 0
            if not bool(mask.any()):
                continue
            destination = batch_slots[mask]
            values = decoded[batch_index][mask]
            source = row_ids[mask]

            view = source // pixels_per_view
            within_view = source % pixels_per_view
            pw = within_view % patch_size
            within_view = within_view // patch_size
            ph = within_view % patch_size
            within_view = within_view // patch_size
            patch_x = within_view % w_patches
            patch_y = within_view // w_patches
            x = patch_x * patch_size + pw
            y = patch_y * patch_size + ph
            ray_index = (
                view * pixels_per_view + y * W + x
            ).unsqueeze(-1).expand(-1, 3)

            raw_xyz = values[:, :3]
            depth = raw_xyz.mean(dim=-1, keepdim=True).sigmoid() * max_dist
            origin = ray_o[batch_index].gather(0, ray_index)
            direction = ray_d[batch_index].gather(0, ray_index)
            xyz_out[batch_index, destination] = origin + depth * direction

            feature_start = 3
            feature_stop = feature_start + sh_count * 3
            feature_out[batch_index, destination] = values[
                :, feature_start:feature_stop
            ].reshape(-1, sh_count, 3).float()

            scale_start = feature_stop
            scale_stop = scale_start + 3
            scale_out[batch_index, destination] = (
                values[:, scale_start:scale_stop] - 2.3
            ).clamp(max=max_scaling).float()

            rotation_start = scale_stop
            rotation_stop = rotation_start + 4
            rotation_out[batch_index, destination] = values[
                :, rotation_start:rotation_stop
            ].float()
            opacity_out[batch_index, destination, 0] = (
                values[:, rotation_stop] - 2.0
            ).float()

    return dict(
        xyz=xyz_out,
        feature=feature_out,
        scale=scale_out,
        rotation=rotation_out,
        opacity=opacity_out,
    )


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

    def _prepare_bf16_linear_weights(self):
        if getattr(self, "_linear_weights_bf16", False):
            return
        skipped = set()
        for block in self.blocks:
            for module in block.module_list:
                fn = module["f"]
                if hasattr(fn, "lr_fc"):
                    skipped.add(id(fn.lr_fc))
                for parameter_name in ("w0", "w1", "w2"):
                    if hasattr(fn, parameter_name):
                        parameter = getattr(fn, parameter_name)
                        if parameter.dtype == torch.float32:
                            parameter.data = parameter.data.to(
                                torch.bfloat16
                            )
        with torch.no_grad():
            for module in self.modules():
                if (
                    isinstance(module, nn.Linear)
                    and id(module) not in skipped
                    and module.weight.dtype == torch.float32
                ):
                    module.weight.data = module.weight.data.to(
                        torch.bfloat16
                    )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._linear_weights_bf16 = True

    def load_state_dict(self, state_dict, *args, **kwargs):
        ignored = (
            "perceptual_loss_module.",
            "depth_anything.",
            "module.perceptual_loss_module.",
            "module.depth_anything.",
        )
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith(ignored)
        }
        return super().load_state_dict(state_dict, *args, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "perceptual_loss_module"):
            self.perceptual_loss_module.eval()
        if hasattr(self, "depth_anything"):
            self.depth_anything.eval()
        return self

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
        if _autocast_output_dtype(torch.float32) == torch.bfloat16:
            self._prepare_bf16_linear_weights()
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        B, V, C, H, W = input['image'].shape
        if sp_world_size == 1:
            # Stream posed views through the tokenizer instead of materializing
            # the two 12-channel image tensors for all views at once.
            total_views = V + virtual['c2w'].size(1)
            num_img_tokens = H * W // (self.patch_size ** 2)
            image_tokens = torch.empty(
                (B, total_views * num_img_tokens, self.dim),
                device=input['image'].device,
                dtype=torch.float32,
            )
            token_offset = 0

            def append_posed(posed):
                nonlocal token_offset
                if (
                    self.tokenizer[1].weight.dtype == torch.bfloat16
                    and posed.dtype != torch.bfloat16
                ):
                    posed = posed.to(torch.bfloat16)
                tokens = self.tokenizer(posed)
                tokens = tokens.reshape(B, -1, self.dim)
                tokens = self.input_layernorm(tokens)
                stop = token_offset + tokens.size(1)
                image_tokens[:, token_offset:stop].copy_(tokens)
                token_offset = stop

            for start in range(0, V, 4):
                stop = min(start + 4, V)
                ray_o, ray_d = compute_rays(
                    input['fxfycxcy'][:, start:stop],
                    input['c2w'][:, start:stop],
                    H,
                    W,
                )
                posed = torch.cat(
                    [
                        ray_o,
                        ray_d,
                        torch.cross(ray_o, ray_d, dim=2),
                        input['image'][:, start:stop] * 2.0 - 1.0,
                    ],
                    dim=2,
                )
                append_posed(posed)
                del posed, ray_o, ray_d

            virtual_views = virtual['c2w'].size(1)
            for start in range(0, virtual_views, 4):
                stop = min(start + 4, virtual_views)
                ray_o, ray_d = compute_rays(
                    virtual['fxfycxcy'][:, start:stop],
                    virtual['c2w'][:, start:stop],
                    H,
                    W,
                )
                if 'input_indices' in virtual:
                    idx = virtual['input_indices'][:, start:stop].long()
                    idx = idx.view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
                    images = torch.gather(
                        input['image'], dim=1, index=idx
                    )
                else:
                    images = input['image'][:, start:stop]
                posed = torch.cat(
                    [
                        ray_o,
                        ray_d,
                        torch.cross(ray_o, ray_d, dim=2),
                        images * 2.0 - 1.0,
                    ],
                    dim=2,
                )
                append_posed(posed)
                del posed, ray_o, ray_d, images

            N_patches = image_tokens.size(1) // total_views
            D = self.dim
        else:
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

            # Start Model Forward
            if (
                self.tokenizer[1].weight.dtype == torch.bfloat16
                and model_input.dtype != torch.bfloat16
            ):
                model_input = model_input.to(torch.bfloat16)
            image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
            _, N_patches, D = image_tokens.shape
            image_tokens = image_tokens.reshape(-1, (num_input_views + num_virtual_views) * N_patches, D)
            image_tokens = self.input_layernorm(image_tokens)
            del model_input, posed_input, posed_query
            virtual_ray_o, virtual_ray_d = virtual['ray_o'], virtual['ray_d']
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
          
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
            image_tokens, _ = _memory_efficient_block_forward(
                self.blocks[i], image_tokens, info
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        input_tokens, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)
        query_tokens = query_tokens.contiguous()
        del input_tokens, image_tokens
        if sp_world_size == 1:
            return _stream_decode_and_prune(
                self,
                query_tokens,
                virtual['fxfycxcy'],
                virtual['c2w'],
                H,
                W,
                num_virtual_views,
                num_input_views,
            )
        gaussians = _decoder_forward(self.decoder, query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3)
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        # Align position to each ray
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual_ray_o + xyz * virtual_ray_d
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        # Gather Gaussians for the same sequence for rendering
        if sp_world_size > 1:
            xyz = sp_support.sp_all_gather(xyz.contiguous(), gather_dim=1, length=num_local_gaussians * sp_world_size)
            features = sp_support.sp_all_gather(features.contiguous(), gather_dim=1, length=num_local_gaussians * sp_world_size)
            scaling = sp_support.sp_all_gather(scaling.contiguous(), gather_dim=1, length=num_local_gaussians * sp_world_size)
            rotation = sp_support.sp_all_gather(rotation.contiguous(), gather_dim=1, length=num_local_gaussians * sp_world_size)
            opacity = sp_support.sp_all_gather(opacity.contiguous(), gather_dim=1, length=num_local_gaussians * sp_world_size)
     
        # Gaussian Pruning
        keep_idx = None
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
