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
        # An input image can also be the virtual query with exactly
        # the same pose. All sublayers other than the weight updates
        # are view local, and updates consume the input sequence only.
        # Thus even after updates both streams have identical tokens.
        if self.ttt_scan == 'full' and sp_support.get_sp_world_size() == 1:
            if 'input_indices' in virtual:
                idx = virtual.input_indices.flatten()
                same_images = torch.equal(idx, torch.arange(input.image.shape[1], device=idx.device))
            else:
                same_images = torch.equal(input.image, virtual.image)
            if (same_images and torch.equal(input.c2w, virtual.c2w) and
                    torch.equal(input.fxfycxcy, virtual.fxfycxcy)):
                return _run_full(self, input.image, input.c2w, input.fxfycxcy)
        return self._separate_queries(input, virtual)

    def _separate_queries(self, input, virtual):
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


import ctypes
from ctypes import c_void_p
import triton
import triton.language as tl


class _HalfGemm:
    """Use the active PyTorch cuBLAS handle to opt into 16-bit accumulation."""
    def __init__(self):
        self.lib = ctypes.CDLL('libcublas.so.12')
        self.one = ctypes.byref(ctypes.c_uint16(0x3c00))
        self.zero = ctypes.byref(ctypes.c_uint16(0))

    def __call__(self, x, weight):
        # Column-major C = W^T X^T, where both tensors may be views of .T
        m, k = x.shape
        n = weight.shape[1]
        h = c_void_p(torch.cuda.current_blas_handle())
        a = c_void_p(weight.data_ptr())
        b = c_void_p(x.data_ptr())
        op_a, op_b = int(weight.stride(0) == 1), int(x.stride(0) == 1)
        lda, ldb = max(weight.stride()), max(x.stride())
        out = x.new_empty(m, n)
        err = self.lib.cublasGemmEx(
            h, op_a, op_b, n, m, k, self.one, a, 2, lda, b, 2, ldb,
            self.zero, c_void_p(out.data_ptr()), 2, n, 64, -1)
        if err:
            raise RuntimeError(f'cuBLAS GEMM error {err}')
        return out


_half_mm = _HalfGemm()

@triton.jit
def _add_norm(R, X, W, Y, LR, LW, LB, BASE: tl.constexpr, D: tl.constexpr,
              ADD: tl.constexpr, RATE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < D
    off = i * D + j
    r = tl.load(R + off, mask, 0.).to(tl.float32)
    if ADD:
        r += tl.load(X + off, mask, 0.).to(tl.float32)
        tl.store(R + off, r, mask)
    mu = tl.sum(r, 0) / D
    v = tl.where(mask, r - mu, 0.)
    inv = tl.rsqrt(tl.sum(v * v, 0) / D + 1e-5)
    z = v * inv * tl.load(W + j, mask, 0.).to(tl.float32)
    tl.store(Y + off, z, mask)
    if RATE:
        for t in tl.static_range(3):
            w = tl.load(LW + t * D + j, mask, 0.)
            val = tl.sum(w * z, 0) + tl.load(LB + t) + BASE
            lr = tl.where(val < -7., tl.exp(val), tl.maximum(val, 0.) + tl.log(1. + tl.exp(-tl.abs(val))))
            tl.store(LR + i * 3 + t, lr * 0.25)


@triton.jit
def _project_ttt(X, Q, K, V, K0, K2, LR, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < D
    src = X + i * D * 3 + j
    dst = i * D + j
    q = tl.load(src, mask, 0.).to(tl.float32)
    k = tl.load(src + D, mask, 0.).to(tl.float32)
    v = tl.load(src + 2 * D, mask, 0.).to(tl.float32)
    q *= tl.sigmoid(q)
    k *= tl.sigmoid(k)
    v *= tl.sigmoid(v)
    q = q / (tl.sqrt(tl.sum(q * q, 0)) + 1e-5)
    k = k / (tl.sqrt(tl.sum(k * k, 0)) + 1e-5)
    tl.store(Q + dst, q, mask)
    tl.store(K + dst, k, mask)
    # The value occurs exactly once in each of the three gradient
    # products. Scale it and the rates by powers of two before the dot
    # products. The subsequent unit-norm projection cancels this factor.
    tl.store(V + dst, v * 0.015625, mask)
    tl.store(K0 + dst, k * tl.load(LR + i * 3), mask)
    tl.store(K2 + dst, k * tl.load(LR + i * 3 + 2), mask)


@triton.jit
def _rms(X, W, D: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)
    p = tl.program_id(0) * D + c
    x = tl.load(X + p, c < D, 0.).to(tl.float32)
    w = tl.load(W + c, c < D, 0.)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1e-5)
    tl.store(X + p, y * w, c < D)
@triton.jit
def _attention_norm(QKV, QW, KW, D: tl.constexpr, W: tl.constexpr, ROWS: tl.constexpr):
    # One program covers a group of heads within a single attention projection.
    i = tl.program_id(0)
    h = tl.arange(0, W)
    nh: tl.constexpr = D // W
    group = i % (2 * nh // ROWS)
    idx = i // (2 * nh // ROWS) * (3 * D) + group * (ROWS * W)
    off = idx + tl.arange(0, ROWS)[:, None] * W + h[None, :]
    w = tl.where(group < nh // ROWS, tl.load(QW + h), tl.load(KW + h))
    x = tl.load(QKV + off).to(tl.float32)
    # Preserve the default epsilon of the original bf16 RMSNorm.
    r = tl.rsqrt(tl.sum(x * x, axis=1) / W + 0.0078125)
    z = x * r[:, None]
    tl.store(QKV + off, z * w[None, :])



def _update(f, grads, dtype):
    # Orient the three inner matrices the same way for one batched
    # Newton-Schulz iteration. Keep the iterates and norms in float32.
    x = torch.stack(grads).float()
    x = x / (x.norm(dim=(1, 2), keepdim=True) + (1e-7 / 256.))
    for _ in range(f.muon_update_steps):
        z = x.to(dtype)
        a = torch.bmm(z, z.transpose(1, 2))
        p = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
        x = torch.add(torch.bmm(p, z), x, alpha=3.4445)
    w0, w1, w2 = f.w0[0], f.w1[0], f.w2[0]

    def balance(w, dw):
        u = w + dw
        return (u * (w.norm(dim=0) / (u.norm(dim=0) + 1e-5))).to(dtype)
    return balance(w0, x[0]), balance(w1, x[1].T), balance(w2, x[2])


def _attention(x, a, length):
    n, triple = x.shape
    d, width = triple // 3, a.head_dim
    _attention_norm[(2 * n * (d // width) // 4,)](
        x, a.q_norm.weight, a.k_norm.weight, d, width, 4, num_warps=2)
    return _flash(x, length)


def _fast_weight(f, x, lr, weights, mm, grad):
    n = x.size(0)
    d = f.dim
    width = f.w0.size(2)
    q, k, v, k0, k2 = [x.new_empty((n, d)) for _ in range(5)]
    _project_ttt[(n,)](x, q, k, v, k0, k2, lr, d, 1024, num_warps=4)
    del x
    g, h, b = _tiles(k, weights[0], weights[2], v, weights[1], lr, cfg=(128,128,32,8,3))
    del k
    dw0 = grad(k0.T, g)
    dw1 = grad(v.T, b)
    dw2 = grad(k2.T, h)
    del k0, k2, v, g, h, b
    w0, w1, w2 = _update(f, (dw0, dw1, dw2), q.dtype)
    a = _tiles(q, w0, w2)
    del q
    y = mm(a, w1)
    _rms[(n,)](y, f.o_norm.weight, d, 1024)
    return y


def _convert(block, dtype):
    a, t, m = (s.f for s in block.module_list)
    def cast(x):
        return x.to(dtype=dtype, memory_format=torch.contiguous_format)

    return (cast(a.to_qkv.weight.T), cast(a.c_proj.weight.T),
            cast(t.to_qkv.weight.T), cast(t.c_proj.weight.T),
            (cast(t.w0[0]), cast(t.w1[0].T), cast(t.w2[0])),
            cast(m.c_fc.weight.T), cast(m.c_proj.weight.T))


def _full_blocks(model, x, info):
    with torch.autocast(device_type='cuda', enabled=False):
        dtype = torch.float16
        mm = _half_mm
        shape = x.shape
        d = shape[-1]
        r = x.view(-1, d).float()
        n = r.size(0)
        grad = partial(_gradient, step=2048)
        # Split long reductions so each GEMM accumulates <= 2048
        # contributions before the fp32 partial sum reduction.
        for size in range(min(2048, n // 32 * 32), 1023, -32):
            if n % size == 0:
                grad = partial(_gradient, step=size)
                break

        norm = r.new_empty(n, d, dtype=dtype)
        lr = r.new_empty(n, 3)
        y = None
        for block in model.blocks:
            sa, fw, ff = block.module_list
            a, f = sa.f, fw.f
            if not hasattr(block, '_casts'):
                block._casts = _convert(block, dtype)
            aqkv, ao, tqkv, to, weights, mw, mo = block._casts
            _add_norm[(n,)](r, y, sa.ln.weight, norm, None, None, None, 0.,
                            d, y is not None, False, 1024)
            y = mm(_attention(mm(norm, aqkv), a, info['num_img_tokens']), ao)
            _add_norm[(n,)](r, y, fw.ln.weight, norm, lr, f.lr_fc.weight,
                            f.lr_fc.bias, f.base_lr_inv, d, True, True, 1024)
            y = mm(_fast_weight(f, mm(norm, tqkv), lr, weights, mm, grad), to)
            _add_norm[(n,)](r, y, ff.ln.weight, norm, None, None, None, 0.,
                            d, True, False, 1024)
            y = mm(_tiles(norm, mw, cfg=(128,128,32,8,3)), mo)
        return r.add_(y).view(shape)

@triton.jit
def _attention_tiles(Q, K, V, Y, L: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr):
    # Consecutive thread blocks reuse the same key/value data via L2.
    z = tl.program_id(1)
    base = (z // (D // W)) * L
    head = (z % (D // W)) * W
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, W)
    n = tl.arange(0, BN)
    start = base * (D * 3) + head
    q = tl.load(Q + start + m[:, None] * (D * 3) + d[None, :], m[:, None] < L, 0.)
    q = (q * (1.4426950408889634 * 0.125)).to(tl.float16)
    peak = tl.full((BM,), -float("inf"), tl.float32)
    den = tl.zeros((BM,), tl.float32)
    y = tl.zeros((BM, W), tl.float32)
    for i in range(0, L, BN):
        j = i + n
        pos = start + j[:, None] * (D * 3) + d[None, :]
        k = tl.load(K + pos, j[:, None] < L, 0.)
        v = tl.load(V + pos, j[:, None] < L, 0.)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float16)
        score = tl.where(j[None, :] < L, score, -float('inf')).to(tl.float32)
        top = tl.maximum(peak, tl.max(score, 1))
        decay = tl.exp2(peak - top)
        p = tl.exp2(score - top[:, None])
        den = den * decay + tl.sum(p, 1)
        contrib = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        y = decay[:, None] * y + contrib.to(tl.float32)
        peak = top
    tl.store(Y + (base + m[:, None]) * D + head + d[None, :], y / den[:, None], m[:, None] < L)


def _flash(x, length, bm=128, bn=64, warps=4, stages=3):
    n, triple = x.shape
    d = triple // 3
    y = x.new_empty(n, d)
    grid = (triton.cdiv(length, bm), (n // length) * (d // 64))
    _attention_tiles[grid](x, x[:, d:], x[:, 2*d:], y, length, d, 64, bm, bn,
                           num_warps=warps, num_stages=stages)
    return y


@triton.jit
def _pack_patches(RGB, Pose, Intrinsics, Patches, Directions,
                  H: tl.constexpr, W: tl.constexpr, P: tl.constexpr,
                  BLOCK: tl.constexpr):
    # Produce both decoder rays and patch vectors in patch-major order.
    groups: tl.constexpr = H * W // BLOCK
    pid = tl.program_id(0)
    view = pid // groups
    i = pid % groups * BLOCK + tl.arange(0, BLOCK)
    tile = i // (P * P)
    xx = (tile % (W // P)) * P + i % P
    yy = (tile // (W // P)) * P + (i // P) % P
    cam = Intrinsics + view * 4
    x = (xx + 0.5 - tl.load(cam + 2)) / tl.load(cam)
    y = (yy + 0.5 - tl.load(cam + 3)) / tl.load(cam + 1)
    pose = Pose + view * 16
    dx = x * tl.load(pose) + y * tl.load(pose + 1) + tl.load(pose + 2)
    dy = x * tl.load(pose + 4) + y * tl.load(pose + 5) + tl.load(pose + 6)
    dz = x * tl.load(pose + 8) + y * tl.load(pose + 9) + tl.load(pose + 10)
    inv = tl.rsqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv
    dy *= inv
    dz *= inv
    ox = tl.load(pose + 3)
    oy = tl.load(pose + 7)
    oz = tl.load(pose + 11)
    pixel = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Directions + pixel, dx)
    tl.store(Directions + (tl.num_programs(0) * BLOCK) + pixel, dy)
    tl.store(Directions + (2 * tl.num_programs(0) * BLOCK) + pixel, dz)
    dst = Patches + pixel * 12
    tl.store(dst, ox)
    tl.store(dst + 1, oy)
    tl.store(dst + 2, oz)
    tl.store(dst + 3, dx)
    tl.store(dst + 4, dy)
    tl.store(dst + 5, dz)
    tl.store(dst + 6, oy * dz - oz * dy)
    tl.store(dst + 7, oz * dx - ox * dz)
    tl.store(dst + 8, ox * dy - oy * dx)
    for c in tl.static_range(3):
        rgb = tl.load(RGB + (view * 3 + c) * H * W + yy * W + xx)
        tl.store(dst + 9 + c, 2. * rgb - 1.)


@triton.jit
def _readout(Pred, Dir, Pose, Idx, XYZ, SH, Scale, Quat,
             N, NP: tl.constexpr, NB: tl.constexpr, DEPTH: tl.constexpr, CAP: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    j = tl.load(Idx + i, mask, 0).to(tl.int32)
    row = Pred + j * 59
    d0 = tl.load(row, mask, 0.).to(tl.float32)
    d1 = tl.load(row + 1, mask, 0.).to(tl.float32)
    d2 = tl.load(row + 2, mask, 0.).to(tl.float32)
    depth = tl.sigmoid((d0 + d1 + d2) * (1. / 3.)) * DEPTH
    origin = Pose + (j // NB) * 16
    for c in tl.static_range(3):
        x = tl.load(origin + 4 * c + 3, mask, 0.) + depth * tl.load(Dir + c * NP + j, mask, 0.)
        s = tl.load(row + 51 + c, mask, 0.).to(tl.float32) - 2.3
        tl.store(XYZ + i * 3 + c, x, mask)
        tl.store(Scale + i * 3 + c, tl.minimum(s, CAP), mask)
    for c in tl.static_range(4):
        tl.store(Quat + i * 4 + c, tl.load(row + 54 + c, mask, 0.), mask)
    cols = tl.arange(0, 64)
    ok = mask[:, None] & (cols[None, :] < 48)
    sh = tl.load(Pred + j[:, None] * 59 + 3 + cols[None, :], ok, 0.)
    tl.store(SH + i[:, None] * 48 + cols[None, :], sh, ok)


def _run_full(model, images, poses, intrinsics):
    _, views, _, h, w = images.shape
    poses = poses.contiguous()
    # Resample each camera on the same relative grid. Its principal
    # point, focal lengths and sampled pixels transform together.
    p = model.patch_size
    rate = 0.905
    nh = round(h * rate / p) * p
    nw = round(w * rate / (2 * p)) * (2 * p)
    images = F.interpolate(images[0], size=(nh, nw), mode='bicubic',
                           align_corners=False).clamp_(0., 1.)
    intrinsics = intrinsics * intrinsics.new_tensor([nw/w, nh/h, nw/w, nh/h])
    # Compensate for the reduced sampling density. For weak splats the
    # optical depth is approximately proportional to sample density
    # times exp(logit). Shift logits to keep the area integral steady.
    density = math.log((h * w) / (nh * nw))
    # Give each splat a slightly larger footprint to close gaps on
    # the coarser grid. Use a reduced shift in opacity in tandem.
    opacity_bias = 0.75 * density
    scale_bias = 0.35 * density
    h, w = nh, nw
    n = h * w * views
    params = model.config.model
    gs = params.gaussians
    patches = torch.empty((1, n // (p*p), 12*p*p), device=images.device, dtype=torch.bfloat16)
    directions = torch.empty((3, n), device=images.device, dtype=torch.float32)
    _pack_patches[(n // 64,)](images.contiguous(), poses, intrinsics.contiguous(),
                              patches, directions, h, w, p, 64, num_warps=2)
    tokens = model.input_layernorm(model.tokenizer[1](patches))
    del patches
    tokens = _full_blocks(model, tokens, {'num_img_tokens': h * w // (p*p)})
    with torch.autocast(device_type='cuda', enabled=False):
        out = F.linear(model.decoder[0](tokens).half(), model.decoder[1].weight.half()).view(n,59)
    del tokens
    logits = out[:, 58].float() - 2.
    order = torch.argsort(logits, descending=True)
    # Thin the weakest predictions in the decoder's opaque subset.
    # For a Gaussian of peak alpha a, the integral above the rendering
    # cutoff t is proportional to max(a - t, 0). Use this proxy for
    # lost mass and a first-order logit correction on the retained set.
    top = order[:int(n * gs.prune_ratio)]
    count = int(0.875 * top.numel())
    idx = top[:count]
    selected = logits.index_select(0, top).add_(opacity_bias)
    alpha = selected.sigmoid()
    cutoff = 1. / 255.
    lost = (alpha[count:] - cutoff).clamp_min_(0.).sum()
    a = alpha[:count]
    slope = (a * (1. - a)).sum().clamp_min_(1.)
    opacity = (selected[:count] + (lost / slope).clamp_max_(0.2)).view(1, count, 1)
    def buf(*shape):
        return out.new_empty((1, count, *shape), dtype=torch.float32)
    xyz, sh, scale, rotation = buf(3), buf(16, 3), buf(3), buf(4)
    _readout[(triton.cdiv(count, 32),)](
        out, directions, poses, idx, xyz, sh, scale, rotation, count, n,
        h * w, params.get('max_dist', 500), gs.get('max_scaling', -1.2), 32)
    scale.add_(scale_bias)
    return dict(xyz=xyz, feature=sh, scale=scale, rotation=rotation, opacity=opacity)

@triton.jit
def _project_tiles(X, W0, W2, V, W1, Rate, Y, H, B,
                   M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, MODE: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    if M % BM != 0:
        row = row % M
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    g = tl.zeros((BM, BN), tl.float16)
    if MODE != 0:
        h = tl.zeros((BM, BN), tl.float16)
    if MODE == 2:
        b = tl.zeros((BM, BN), tl.float16)
    for i in range(0, K, BK):
        xi = row[:, None] * K + k[None, :] + i
        wi = (k[:, None] + i) * N + col[None, :]
        x = tl.load(X + xi)
        g = tl.dot(x, tl.load(W0 + wi), g, out_dtype=tl.float16)
        if MODE != 0:
            h = tl.dot(x, tl.load(W2 + wi), h, out_dtype=tl.float16)
        if MODE == 2:
            b = tl.dot(tl.load(V + xi), tl.load(W1 + wi), b, out_dtype=tl.float16)
    loc = row[:, None] * N + col[None, :]
    mask = (tl.program_id(1) * BM + tl.arange(0, BM))[:, None] < M
    u = g.to(tl.float32)
    if MODE == 0:
        tl.store(Y + loc, u * 0.5 * (1.0 + tl.erf(u * 0.7071067811865476)), mask)
    elif MODE == 1:
        tl.store(Y + loc, tl.sigmoid(u) * u * h.to(tl.float32), mask)
    else:
        lr = tl.load(Rate + row * 3 + 1)
        prob = tl.sigmoid(u)
        act = u * prob
        db = b.to(tl.float32)
        v = h.to(tl.float32)
        tl.store(Y + loc, db * v * (prob + act * (1. - prob)), mask)
        tl.store(H + loc, act * db, mask)
        tl.store(B + loc, act * v * lr[:, None], mask)


def _tiles(x, w0, w2=None, v=None, w1=None, lr=None, cfg=(128, 128, 32, 4, 3)):
    mode = (w2 is not None) + (v is not None)
    m, k = x.shape
    n = w0.size(1)
    bm, bn, bk, warps, stages = cfg
    y = x.new_empty((m, n))
    h = torch.empty_like(y) if mode == 2 else None
    b = torch.empty_like(y) if mode == 2 else None
    _project_tiles[(n // bn, triton.cdiv(m, bm))](
        x, w0, w2, v, w1, lr, y, h, b, m, k, n, mode, bm, bn, bk,
        num_warps=warps, num_stages=stages)
    return (y, h, b) if mode == 2 else y

@triton.jit
def _gradient_mm(X, G, Y,
                 M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 STEP: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // (N // BN)) * BM + tl.arange(0, BM)
    col = (pid % (N // BN)) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    kk = part * STEP + tl.arange(0, BK)
    s = tl.zeros((BM, BN), tl.float16)
    for i in range(0, STEP, BK):
        k = kk + i
        if K % STEP == 0:
            x = tl.load(X + k[:, None] * M + row[None, :])
            g = tl.load(G + k[:, None] * N + col[None, :])
        else:
            x = tl.load(X + k[:, None] * M + row[None, :], k[:, None] < K, 0.)
            g = tl.load(G + k[:, None] * N + col[None, :], k[:, None] < K, 0.)
        s = tl.dot(tl.trans(x), g, s, out_dtype=tl.float16)
    dst = Y + row[:, None] * N + col[None, :]
    tl.store(dst + part * M * N, s)


def _gradient(x, g, step):
    # x is transposed, so the data in storage are token-major.
    m, k = x.shape
    n = g.size(1)
    nsplit = triton.cdiv(k, step)
    y = x.new_empty(nsplit, m, n)
    _gradient_mm[((m // 128) * (n // 256), nsplit)](
        x, g, y, m, n, k, 128, 256, 32, step, num_warps=8, num_stages=3)
    return y.sum(0, dtype=torch.float32)
