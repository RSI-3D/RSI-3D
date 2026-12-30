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
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, identity_gate
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

from fastgs_opt import is_available as _fast_avail, adam_step_main5 as _fast_adam5, adam_step_zero as _fast_adam_zero

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def modify_functions(self):
        old_opacities = self.get_opacity.clone()
        self.opacity_activation = torch.abs
        self.inverse_opacity_activation = identity_gate
        self._opacity = self.opacity_activation(old_opacities)

    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.xyz_gradient_accum_abs = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.shoptimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.sh_soa = _fast_avail() and (sh_degree == 3)
        self._opt_step = 0
        self._sh_opt_step = 0
        self._main_grad_live = False
        self._sh_grad_live = False
        self._use_fast_adam = False
        self._adam_cache = None
        self.setup_functions()

    def capture(self, optimizer_type):
        if optimizer_type == "default":
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.shoptimizer.state_dict(),
            self.spatial_lr_scale,
        )
        else:
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum,
        xyz_gradient_accum_abs, 
        denom,
        opt_dict, 
        shopt_dict,
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.xyz_gradient_accum_abs = xyz_gradient_accum_abs
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        self.shoptimizer.load_state_dict(shopt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self.get_features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        if self.sh_soa and self._features_rest.ndim == 2:
            P = self._features_rest.shape[1]
            return self._features_rest.view(15, 3, P).permute(2, 0, 1).contiguous()
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points), dtype=torch.float32, device="cuda").contiguous()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        if self.sh_soa:
            self._features_rest = nn.Parameter(features[:,:,1:].permute(2, 1, 0).reshape(45, -1).contiguous().requires_grad_(True))
        else:
            self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.lowfeature_lr, "name": "f_dc"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        sh_l = [{'params': [self._features_rest], 'lr': training_args.highfeature_lr / 20.0, "name": "f_rest"}]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
            self.shoptimizer = torch.optim.Adam(sh_l, lr=0.0, eps=1e-15)
            if _fast_avail():
                self._use_fast_adam = True
                for opt_obj in (self.optimizer, self.shoptimizer):
                    for grp in opt_obj.param_groups:
                        p = grp["params"][0]
                        opt_obj.state[p] = {
                            "step": torch.tensor(0.0, dtype=torch.float32),
                            "exp_avg": torch.zeros_like(p),
                            "exp_avg_sq": torch.zeros_like(p),
                        }
                self._opt_step = 0
                self._sh_opt_step = 0
                self._main_grad_live = False
                self._sh_grad_live = False
                self._lr_dc = training_args.lowfeature_lr
                self._lr_op = training_args.opacity_lr
                self._lr_sc = training_args.scaling_lr
                self._lr_ro = training_args.rotation_lr
                self._lr_sh = training_args.highfeature_lr / 20.0
                self._rebuild_adam_cache()
        elif self.optimizer_type == "sparse_adam":
            self.optimizer = SparseGaussianAdam(l + sh_l, lr=0.0, eps=1e-15)
        self._xyz_param_group = self.optimizer.param_groups[0]
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def _rebuild_adam_cache(self):
        if not self._use_fast_adam:
            return
        st = self.optimizer.state
        s_xyz = st[self._xyz]
        s_dc = st[self._features_dc]
        s_op = st[self._opacity]
        s_sc = st[self._scaling]
        s_ro = st[self._rotation]
        s_sh = self.shoptimizer.state[self._features_rest]
        self._adam_cache = (
            s_xyz["exp_avg"], s_xyz["exp_avg_sq"],
            s_dc["exp_avg"],  s_dc["exp_avg_sq"],
            s_op["exp_avg"],  s_op["exp_avg_sq"],
            s_sc["exp_avg"],  s_sc["exp_avg_sq"],
            s_ro["exp_avg"],  s_ro["exp_avg_sq"],
            s_sh["exp_avg"],  s_sh["exp_avg_sq"],
        )

    def ensure_fast_grads(self):
        if self._xyz.grad is None:
            self._xyz.grad = torch.zeros_like(self._xyz)
        if self._features_dc.grad is None:
            self._features_dc.grad = torch.zeros_like(self._features_dc)
        if self._opacity.grad is None:
            self._opacity.grad = torch.zeros_like(self._opacity)
        if self._scaling.grad is None:
            self._scaling.grad = torch.zeros_like(self._scaling)
        if self._rotation.grad is None:
            self._rotation.grad = torch.zeros_like(self._rotation)
        if self._features_rest.grad is None:
            self._features_rest.grad = torch.zeros_like(self._features_rest)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        lr = self.xyz_scheduler_args(iteration)
        self._xyz_param_group['lr'] = lr
        return lr

    def _fast_main_step(self, stream):
        if not self._main_grad_live or self._xyz.grad is None or self._opacity.grad is None:
            return
        self._opt_step += 1
        m_xyz, v_xyz, m_dc, v_dc, m_op, v_op, m_sc, v_sc, m_ro, v_ro, _, _ = self._adam_cache
        _fast_adam5(
            self._xyz.shape[0],
            self._xyz, self._xyz.grad, m_xyz, v_xyz, self._xyz_param_group['lr'],
            self._features_dc, self._features_dc.grad, m_dc, v_dc, self._lr_dc,
            self._opacity, self._opacity.grad, m_op, v_op, self._lr_op,
            self._scaling, self._scaling.grad, m_sc, v_sc, self._lr_sc,
            self._rotation, self._rotation.grad, m_ro, v_ro, self._lr_ro,
            self._opt_step, 1e-15, stream
        )
        self._main_grad_live = False

    def _fast_sh_step(self, stream):
        if not self._sh_grad_live or self._features_rest.grad is None:
            return
        self._sh_opt_step += 1
        m_sh, v_sh = self._adam_cache[10], self._adam_cache[11]
        _fast_adam_zero(self._features_rest, self._features_rest.grad, m_sh, v_sh,
                        self._lr_sh, self._sh_opt_step, 1e-15, stream)
        self._sh_grad_live = False

    def optimizer_step(self, iteration, stream=None):
        ''' An optimization schdeuler. The goal is similar to the sparse Adam of taming 3dgs.'''
        if self._use_fast_adam:
            if stream is None:
                stream = torch.cuda.current_stream().cuda_stream
            if iteration <= 15000:
                self._fast_main_step(stream)
                if iteration % 16 == 0:
                    self._fast_sh_step(stream)
            elif iteration <= 20000:
                if iteration % 32 == 0:
                    self._fast_main_step(stream)
                    self._fast_sh_step(stream)
            else:
                if iteration % 64 == 0:
                    self._fast_main_step(stream)
                    self._fast_sh_step(stream)
            return

        if iteration <= 15000:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)
            if iteration % 16 == 0:
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        elif iteration <= 20000:
            if iteration % 32 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        else:
            if iteration % 64 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        n_rest = self._features_rest.shape[0] if (self.sh_soa and self._features_rest.ndim == 2) else (self._features_rest.shape[1]*self._features_rest.shape[2])
        for i in range(n_rest):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach()
        P = xyz.shape[0]
        f_dc = self._features_dc.detach().transpose(1, 2).reshape(P, -1)
        if self.sh_soa and self._features_rest.ndim == 2:
            f_rest = self._features_rest.detach().view(15, 3, P).permute(2, 1, 0).reshape(P, 45)
        else:
            f_rest = self._features_rest.detach().transpose(1, 2).reshape(P, -1)
        zeros = xyz.new_zeros((P, 3))
        opacities = self._opacity.detach().reshape(P, 1)
        scale = self._scaling.detach().reshape(P, -1)
        rotation = self._rotation.detach().reshape(P, -1)

        packed = torch.cat((xyz, zeros, f_dc, f_rest, opacities, scale, rotation), dim=1).contiguous()
        arr = packed.cpu().numpy().astype('<f4', copy=False)
        attrs = self.construct_list_of_attributes()
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {P}\n"
            + "".join(f"property float {a}\n" for a in attrs)
            + "end_header\n"
        ).encode("ascii")
        with open(path, "wb") as f:
            f.write(header)
            arr.tofile(f)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        if self._use_fast_adam:
            self._rebuild_adam_cache()

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        if self.sh_soa:
            self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").permute(2, 1, 0).reshape(45, -1).contiguous().requires_grad_(True))
        else:
            self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        if self._use_fast_adam:
            # Caller immediately updates self._opacity etc.; mark cache dirty
            self._adam_cache = None
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                is_sh_soa = self.sh_soa and group["name"] == "f_rest" and group["params"][0].ndim == 2
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:
                    if is_sh_soa:
                        stored_state["exp_avg"] = stored_state["exp_avg"][:, mask].contiguous()
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][:, mask].contiguous()
                        new_p = group["params"][0][:, mask].contiguous()
                    else:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                        new_p = group["params"][0][mask]

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(new_p.requires_grad_(True))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    new_p = group["params"][0][:, mask].contiguous() if is_sh_soa else group["params"][0][mask]
                    group["params"][0] = nn.Parameter(new_p.requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if self.tmp_radii is not None:
            self.tmp_radii = self.tmp_radii[valid_points_mask]
        if self._use_fast_adam:
            self._main_grad_live = False
            self._sh_grad_live = False
            self._rebuild_adam_cache()

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                assert len(group["params"]) == 1
                is_sh_soa = self.sh_soa and group["name"] == "f_rest" and group["params"][0].ndim == 2
                cat_dim = 1 if is_sh_soa else 0
                extension_tensor = tensors_dict[group["name"]]
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=cat_dim)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=cat_dim)

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=cat_dim).requires_grad_(True))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=cat_dim).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")  # abs
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        if self._use_fast_adam:
            self._main_grad_live = False
            self._sh_grad_live = False
            self._rebuild_adam_cache()

    def densify_and_split_fastgs(self, metric_mask, filter, N=2):
        n_init_points = self.get_xyz.shape[0]

        selected_pts_mask = torch.zeros((n_init_points), dtype=bool, device="cuda")
        mask = torch.logical_and(metric_mask, filter)
        selected_pts_mask[:mask.shape[0]] = mask

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        if self.sh_soa and self._features_rest.ndim == 2:
            new_features_rest = self._features_rest[:, selected_pts_mask].repeat(1, N).contiguous()
        else:
            new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_tmp_radii)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone_fastgs(self, metric_mask, filter):
        selected_pts_mask = torch.logical_and(metric_mask, filter)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        if self.sh_soa and self._features_rest.ndim == 2:
            new_features_rest = self._features_rest[:, selected_pts_mask].contiguous()
        else:
            new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii)

    def _compute_morton_order(self, xyz):
        P = xyz.shape[0]
        sub = xyz[::max(1, P // 50000)]
        q_lo = torch.quantile(sub, 0.01, dim=0)
        q_hi = torch.quantile(sub, 0.99, dim=0)
        scale = (q_hi - q_lo).clamp_min(1e-6)
        coords = ((xyz - q_lo) / scale).clamp_(0.0, 1.0)
        xi = (coords[:, 0] * 1023.0).to(torch.int64)
        yi = (coords[:, 1] * 1023.0).to(torch.int64)
        zi = (coords[:, 2] * 1023.0).to(torch.int64)

        def _split3(v):
            v = (v | (v << 16)) & 0x030000FF
            v = (v | (v << 8)) & 0x0300F00F
            v = (v | (v << 4)) & 0x030C30C3
            v = (v | (v << 2)) & 0x09249249
            return v

        return torch.argsort(_split3(xi) | (_split3(yi) << 1) | (_split3(zi) << 2))

    def densify_and_prune_fastgs(self, max_screen_size, min_opacity, extent, radii, args, importance_score = None, pruning_score = None, do_morton = False):
        '''Single-pass fused FastGS clone + split + prune + opacity clamp + optional Morton sort.'''
        grad_vars = self.xyz_gradient_accum / self.denom
        grad_vars[grad_vars.isnan()] = 0.0
        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0

        max_sc = torch.max(self.get_scaling, dim=1).values
        metric_mask = importance_score > 5
        dense_thr = args.dense * extent
        clone_mask = torch.logical_and(metric_mask, torch.logical_and(max_sc <= dense_thr, torch.norm(grad_vars, dim=-1) >= args.grad_thresh))
        split_mask = torch.logical_and(metric_mask, torch.logical_and(max_sc > dense_thr, torch.norm(grads_abs, dim=-1) >= args.grad_abs_thresh))

        N_orig = self._xyz.shape[0]
        keep_orig_idx = (~split_mask).nonzero(as_tuple=False).squeeze(-1)
        clone_idx = clone_mask.nonzero(as_tuple=False).squeeze(-1)
        split_idx = split_mask.nonzero(as_tuple=False).squeeze(-1)
        n_split = split_idx.shape[0]

        # Build virtual split children (N=2)
        if n_split > 0:
            sc_s = self.get_scaling[split_idx].repeat(2, 1)
            samples = torch.normal(mean=torch.zeros_like(sc_s), std=sc_s)
            rots = build_rotation(self._rotation[split_idx]).repeat(2, 1, 1)
            split_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[split_idx].repeat(2, 1)
            split_sc_raw = self.scaling_inverse_activation(sc_s / 1.6)
            split_rep_idx = split_idx.repeat(2)
            split_max_sc = sc_s.max(dim=1).values / 1.6
        else:
            split_xyz = self._xyz[:0]
            split_sc_raw = self._scaling[:0]
            split_rep_idx = split_idx
            split_max_sc = max_sc[:0]

        src_ab = torch.cat((keep_orig_idx, clone_idx), dim=0)
        n_ab = src_ab.shape[0]
        n_c = split_rep_idx.shape[0]
        n_tot = n_ab + n_c

        op_prob = self.get_opacity.squeeze(-1)
        prune_ab = op_prob[src_ab] < min_opacity
        prune_c = op_prob[split_rep_idx] < min_opacity
        if max_screen_size:
            ws_thr = 0.1 * extent
            prune_ab = torch.logical_or(prune_ab, max_sc[src_ab] > ws_thr)
            prune_c = torch.logical_or(prune_c, split_max_sc > ws_thr)
        prune_mask = torch.cat((prune_ab, prune_c), dim=0)

        to_remove = int(torch.sum(prune_mask).item())
        remove_budget = int(0.5 * to_remove)
        if remove_budget > 0:
            scores = 1.0 - pruning_score.squeeze()
            padded_importance = torch.zeros((n_tot,), dtype=torch.float32)
            copy_n = min(scores.shape[0], n_tot)
            padded_importance[:copy_n] = (1.0 / (1e-6 + scores[:copy_n])).cpu()
            selected_pts_mask = torch.zeros((n_tot,), dtype=torch.bool, device="cuda")
            sampled_indices = torch.multinomial(padded_importance, remove_budget, replacement=False).cuda()
            selected_pts_mask[sampled_indices] = True
            keep_all = ~torch.logical_and(prune_mask, selected_pts_mask)
        else:
            keep_all = torch.ones((n_tot,), dtype=torch.bool, device="cuda")

        # Exact survivor indices into original [0..N_orig-1] for parts A+B and C
        keep_ab = keep_all[:n_ab]
        keep_c = keep_all[n_ab:]
        n_new_ab = int(keep_ab.sum().item())
        # Note: which survivors are original vs new clones/splits (for Adam moments = 0 on new children!)
        n_orig_kept = int(keep_ab[:keep_orig_idx.shape[0]].sum().item())
        src_ab_kept = src_ab[keep_ab]
        src_c_kept = split_rep_idx[keep_c]
        all_src = torch.cat((src_ab_kept, src_c_kept), dim=0)

        # Assemble final xyz & scaling first (split children have displaced xyz and scaled size)
        new_xyz = torch.cat((self._xyz.detach().index_select(0, src_ab_kept), split_xyz[keep_c]), dim=0)
        new_sc = torch.cat((self._scaling.detach().index_select(0, src_ab_kept), split_sc_raw[keep_c]), dim=0)

        order = None
        if do_morton and new_xyz.shape[0] >= 2048:
            order = self._compute_morton_order(new_xyz)
            new_xyz = new_xyz.index_select(0, order).contiguous()
            new_sc = new_sc.index_select(0, order).contiguous()
            gather_src = all_src.index_select(0, order)
            is_parent = (order < n_orig_kept)
        else:
            new_xyz = new_xyz.contiguous()
            new_sc = new_sc.contiguous()
            gather_src = all_src
            is_parent = None

        # Single gather per remaining param + Adam state (zeros for new clone/split children & opacity reset!)
        def _replace_param(opt, group, is_sh_soa, tensor_override=None, zero_all_state=False):
            old_p = group["params"][0]
            stored_state = opt.state.get(old_p, None)
            if tensor_override is not None:
                new_p = tensor_override
            elif is_sh_soa:
                new_p = old_p.detach().index_select(1, gather_src).contiguous()
            else:
                new_p = old_p.detach().index_select(0, gather_src).contiguous()
            if stored_state is not None:
                if zero_all_state:
                    stored_state["exp_avg"] = torch.zeros_like(new_p)
                    stored_state["exp_avg_sq"] = torch.zeros_like(new_p)
                elif is_sh_soa:
                    em = stored_state["exp_avg"].index_select(1, gather_src)
                    ev = stored_state["exp_avg_sq"].index_select(1, gather_src)
                    if is_parent is not None:
                        em[:, ~is_parent] = 0.0
                        ev[:, ~is_parent] = 0.0
                    elif n_orig_kept < em.shape[1]:
                        em[:, n_orig_kept:] = 0.0
                        ev[:, n_orig_kept:] = 0.0
                    stored_state["exp_avg"] = em.contiguous()
                    stored_state["exp_avg_sq"] = ev.contiguous()
                else:
                    em = stored_state["exp_avg"].index_select(0, gather_src)
                    ev = stored_state["exp_avg_sq"].index_select(0, gather_src)
                    if is_parent is not None:
                        em[~is_parent] = 0.0
                        ev[~is_parent] = 0.0
                    elif n_orig_kept < em.shape[0]:
                        em[n_orig_kept:] = 0.0
                        ev[n_orig_kept:] = 0.0
                    stored_state["exp_avg"] = em.contiguous()
                    stored_state["exp_avg_sq"] = ev.contiguous()
                del opt.state[old_p]
            new_param = nn.Parameter(new_p.requires_grad_(True))
            group["params"][0] = new_param
            if stored_state is not None:
                opt.state[new_param] = stored_state
            return new_param

        new_op_raw = inverse_sigmoid(torch.clamp_max(torch.sigmoid(self._opacity.detach().index_select(0, gather_src)), 0.8)).contiguous()
        optimizable_tensors = {}
        for opt in (self.optimizer, self.shoptimizer):
            if opt is None:
                continue
            for group in opt.param_groups:
                name = group["name"]
                is_sh_soa = self.sh_soa and name == "f_rest" and group["params"][0].ndim == 2
                if name == "xyz":
                    optimizable_tensors[name] = _replace_param(opt, group, False, tensor_override=new_xyz)
                elif name == "scaling":
                    optimizable_tensors[name] = _replace_param(opt, group, False, tensor_override=new_sc)
                elif name == "opacity":
                    optimizable_tensors[name] = _replace_param(opt, group, False, tensor_override=new_op_raw, zero_all_state=True)
                else:
                    optimizable_tensors[name] = _replace_param(opt, group, is_sh_soa)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        n_final = self._xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n_final, 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((n_final, 1), device="cuda")
        self.denom = torch.zeros((n_final, 1), device="cuda")
        self.max_radii2D = torch.zeros((n_final,), device="cuda")
        if self._use_fast_adam:
            self._main_grad_live = False
            self._sh_grad_live = False
            self._rebuild_adam_cache()
        self.tmp_radii = None

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        g = viewspace_point_tensor.grad
        if update_filter.dtype == torch.bool:
            mask = update_filter.unsqueeze(-1)
            self.xyz_gradient_accum.add_(torch.where(mask, torch.linalg.norm(g[:, :2], dim=-1, keepdim=True), 0.0))
            self.xyz_gradient_accum_abs.add_(torch.where(mask, torch.linalg.norm(g[:, 2:], dim=-1, keepdim=True), 0.0))
            self.denom.add_(mask)
        else:
            self.xyz_gradient_accum[update_filter] += torch.norm(g[update_filter,:2], dim=-1, keepdim=True)
            self.xyz_gradient_accum_abs[update_filter] += torch.norm(g[update_filter, 2:], dim=-1, keepdim=True)
            self.denom[update_filter] += 1

    def final_prune_fastgs(self, min_opacity, pruning_score = None):
        """Final-stage pruning: remove Gaussians based on opacity and multi-view consistency.
        In the final stage we remove Gaussians that have low opacity or that are flagged by
        our multi-view reconstruction consistency metric (provided as `pruning_score`)."""
        prune_mask = (self.get_opacity < min_opacity).squeeze() 
        scores_mask = pruning_score > 0.9
        final_prune = torch.logical_or(prune_mask, scores_mask)
        self.prune_points(final_prune)

    def morton_sort(self):
        """Spatially reorder Gaussians along a 3D Morton curve for warp-level frustum/occlusion culling."""
        xyz = self._xyz.detach()
        if xyz.shape[0] < 2048:
            return
        order = self._compute_morton_order(xyz)

        optimizers = [self.optimizer]
        if self.shoptimizer:
            optimizers.append(self.shoptimizer)
        optimizable_tensors = {}
        for opt in optimizers:
            for group in opt.param_groups:
                old_p = group["params"][0]
                is_sh_soa = self.sh_soa and group["name"] == "f_rest" and old_p.ndim == 2
                stored_state = opt.state.get(old_p, None)
                if is_sh_soa:
                    new_p = old_p.detach().index_select(1, order).contiguous()
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"].index_select(1, order).contiguous()
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"].index_select(1, order).contiguous()
                else:
                    new_p = old_p.detach().index_select(0, order).contiguous()
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"].index_select(0, order).contiguous()
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"].index_select(0, order).contiguous()
                if stored_state is not None:
                    del opt.state[old_p]
                group["params"][0] = nn.Parameter(new_p.requires_grad_(True))
                if stored_state is not None:
                    opt.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum.index_select(0, order).contiguous()
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs.index_select(0, order).contiguous()
        self.denom = self.denom.index_select(0, order).contiguous()
        self.max_radii2D = self.max_radii2D.index_select(0, order).contiguous()
        if self._use_fast_adam:
            self._main_grad_live = False
            self._sh_grad_live = False
            self._rebuild_adam_cache()