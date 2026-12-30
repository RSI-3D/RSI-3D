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
from utils import optimizer as fit_optimizer
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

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
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @torch.no_grad()
    def enable_degree(self, degree):
        degree=min(degree,self.max_sh_degree)
        count=(degree+1)**2-1
        old=self._features_rest
        if old.shape[1]<count:
            def expand(value):
                result=value.new_zeros((len(value),count,3))
                result[:,:value.shape[1]].copy_(value)
                return result
            param=nn.Parameter(expand(old))
            if old.grad is not None:
                param.grad=expand(old.grad)
            group=self.shoptimizer.param_groups[0]
            state=self.shoptimizer.state.pop(old,None)
            if state:
                for key in ("exp_avg","exp_avg_sq"):
                    state[key]=expand(state[key])
                self.shoptimizer.state[param]=state
            group["params"][0]=param
            self._features_rest=param
        self.active_sh_degree=max(self.active_sh_degree,degree)

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.as_tensor(np.ascontiguousarray(pcd.points), dtype=torch.float32, device="cuda")
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._fresh_points=True
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.tmp_radii = None
        self.accumulate_sh = self.optimizer_type == "default"
        if self.accumulate_sh and fit_optimizer.lib and getattr(self,"_fresh_points",False) and self.active_sh_degree==0:
            self._features_rest=nn.Parameter(self._features_rest[:,:3].contiguous())
        self._fresh_points=False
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
            if fit_optimizer.lib:
                self.optimizer=fit_optimizer.FitAdam(l)
                self.shoptimizer=fit_optimizer.FitAdam(sh_l)
            else:
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15, fused=True)
                self.shoptimizer = torch.optim.Adam(sh_l, lr=0.0, eps=1e-15, fused=True)
        elif self.optimizer_type == "sparse_adam":
            self.optimizer = SparseGaussianAdam(l + sh_l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def optimizer_step(self, iteration, refining, args,fit_steps=None):
        period = 32 if iteration <= 20000 else 64
        if not refining or iteration % period == 0:
            if fit_optimizer.lib:
                fit_optimizer.step_geometry(self, sparse=not refining)
            else:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
        if ((iteration%period==0) if refining else
            ((fit_steps%6==0) if fit_steps is not None else iteration%12==0)):
            self.shoptimizer.step()
            self.shoptimizer.zero_grad(set_to_none=True)

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(3*((self.max_sh_degree+1)**2-1)):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))
        if fit_optimizer.lib and self._xyz.is_cuda:
            fit_optimizer.export_ply(self,path)
            return

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        sh=self._features_rest.detach()
        missing=(self.max_sh_degree+1)**2-1-sh.shape[1]
        if missing:
            sh=torch.nn.functional.pad(sh,(0,0,0,missing))
        f_rest = sh.transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements = np.ascontiguousarray(attributes).view(dtype_full).reshape(-1)
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.055))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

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
                stored_state["exp_avg"]=torch.zeros_like(tensor,dtype=stored_state["exp_avg"].dtype)
                stored_state["exp_avg_sq"]=torch.zeros_like(tensor,dtype=stored_state["exp_avg_sq"].dtype)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask=(~mask).nonzero().flatten()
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

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                assert len(group["params"]) == 1
                extension_tensor = tensors_dict[group["name"]]
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:

                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor,dtype=stored_state["exp_avg"].dtype)), dim=0)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor,dtype=stored_state["exp_avg_sq"].dtype)), dim=0)

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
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

        if self.tmp_radii is not None:
            self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")  # abs
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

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
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii)

    def spatial_order(self, xyz):
        if not hasattr(self, "_sort_center"):
            sample = xyz[::max(1, len(xyz)//8192)]
            self._sort_center = sample.median(dim=0).values
            self._sort_scale = (sample-self._sort_center).abs().median(dim=0).values.clamp_min(1.e-5)
        if fit_optimizer.lib:
            return torch.argsort(fit_optimizer.spatial_codes(xyz,self._sort_center,self._sort_scale),stable=True)
        location = (xyz - self._sort_center) / self._sort_scale
        coord = ((location / (1.0 + location.abs()) + 1.0) * 511.5).to(torch.int32)
        bits = (coord | (coord << 16)) & 0x030000ff
        bits = (bits | (bits << 8)) & 0x0300f00f
        bits = (bits | (bits << 4)) & 0x030c30c3
        bits = (bits | (bits << 2)) & 0x09249249
        code = bits[:, 0] | (bits[:, 1] << 1) | (bits[:, 2] << 2)
        return torch.argsort(code, stable=True)

    def densify_and_prune_fastgs(self, max_screen_size, min_opacity, extent, radii, args, importance_score = None, pruning_score = None):
        
        ''' 
            Densification and Pruning based on FastGS criteria:
            1.  The gaussians candidate for densification are selected based on the gradient of their position first.
            2.  Then, based on their average metric score (computed over multiple sampled views), they are either densified (cloned) or split.
                This is our main contribution compared to the vanilla 3DGS.
            3.  Finally, gaussians with low opacity or very large size are pruned.
        '''
        # Construct the final order before moving the large SH and Adam arrays.
        # Surviving parameters retain their moments; new points start with zero moments.
        scale_max = self.get_scaling.amax(dim=1)
        small = scale_max <= args.dense * extent
        eligible = importance_score > 4
        clone_mask = small & eligible & (self.xyz_gradient_accum[:, 0] >= 0.85 * args.grad_thresh * self.denom[:, 0])
        split_mask = ~small & eligible & (self.xyz_gradient_accum_abs[:, 0] >= 0.85 * args.grad_abs_thresh * self.denom[:, 0])
        observed = self.denom[:, 0] > 0
        clone_idx = (clone_mask & observed).nonzero().flatten()
        split_mask &= observed
        split_idx = split_mask.nonzero().flatten()
        keep_idx = (~split_mask).nonzero().flatten()
        child_idx = split_idx.repeat(2)
        parents = torch.cat((keep_idx, clone_idx, child_idx))
        kept = keep_idx.numel()

        xyz = self._xyz.index_select(0, parents)
        scaling = self._scaling.index_select(0, parents)
        if child_idx.numel():
            parent_log_scale = self._scaling.index_select(0, split_idx)
            # Bisect the longest principal axis. A small tie-breaker gives
            # nearly isotropic parents a choice of split direction.
            axis = (parent_log_scale + 0.06 * torch.randn_like(parent_log_scale)).argmax(1, keepdim=True)
            direction = torch.zeros_like(parent_log_scale)
            direction.scatter_(1, axis, 0.62 * parent_log_scale.gather(1, axis).exp())
            rotation = build_rotation(self._rotation.index_select(0, split_idx))
            offset = torch.bmm(rotation, direction.unsqueeze(2)).squeeze(2)
            xyz[-child_idx.numel():].add_(torch.cat((offset, -offset)))
            child_scale = parent_log_scale - 0.04
            child_scale.scatter_(1, axis, parent_log_scale.gather(1, axis) - 0.38)
            scaling[-child_idx.numel():] = child_scale.repeat(2, 1)
        opacity = torch.sigmoid(self._opacity.index_select(0, parents))
        if clone_idx.numel():
            # Preserve projected opacity when two identical splats coincide.
            source_positions = torch.searchsorted(keep_idx, clone_idx)
            revised = 1.0 - (1.0 - opacity[source_positions]).clamp_min(1.e-8).sqrt()
            opacity[source_positions] = revised
            opacity[kept:kept+clone_idx.numel()] = revised
        if child_idx.numel():
            alpha = opacity[-child_idx.numel():]
            opacity[-child_idx.numel():] = (1.29 * (1.0 - (1.0 - alpha).clamp_min(1.e-8).sqrt())).clamp_max(.96)
        prune = opacity.flatten() < min_opacity
        if max_screen_size:
            prune |= scaling.amax(dim=1).exp() > 0.1 * extent
        remove_budget = int(prune.sum().item()) // 2
        if remove_budget:
            # Match the original weighted sampling on the CPU.
            weights=pruning_score.new_zeros(parents.numel())
            weights[:pruning_score.numel()] = 1/(1.e-6+(1-pruning_score))
            sampled = torch.multinomial(weights, remove_budget, replacement=False).to(parents.device)
            retain = torch.ones_like(prune)
            retain[sampled] = ~prune[sampled]
            kept = int(retain[:kept].sum().item())
            selection = retain.nonzero().flatten()
            parents = parents.index_select(0, selection)
            xyz = xyz.index_select(0, selection)
            scaling = scaling.index_select(0, selection)
            opacity = opacity.index_select(0, selection)
        order = self.spatial_order(xyz)
        parents = parents.index_select(0, order)
        born=(order>=kept).nonzero().flatten() if not fit_optimizer.lib else None
        xyz = xyz.index_select(0, order)
        scaling = scaling.index_select(0, order)
        opacity = opacity.index_select(0, order)
        replacements = {"xyz": xyz, "scaling": scaling, "opacity": inverse_sigmoid(opacity.clamp_max(0.8))}
        attributes = {"xyz": "_xyz", "scaling": "_scaling", "opacity": "_opacity",
                      "rotation": "_rotation", "f_dc": "_features_dc", "f_rest": "_features_rest"}
        for optimizer in (self.optimizer, self.shoptimizer):
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                name = group["name"]
                old = group["params"][0]
                if fit_optimizer.lib:
                    state=optimizer.state.pop(old,None)
                    data=fit_optimizer.remap_rows(old,replacements.get(name),parents,order,kept,state,name=="opacity")
                    param=nn.Parameter(data)
                    if state is not None: optimizer.state[param]=state
                else:
                    data = replacements[name] if name in replacements else old.index_select(0, parents)
                    param = nn.Parameter(data)
                    state = optimizer.state.pop(old, None)
                    if state is not None:
                        for key in ("exp_avg", "exp_avg_sq"):
                            if name == "opacity":
                                state[key]=torch.zeros_like(data,dtype=state[key].dtype)
                            else:
                                moment = state[key].index_select(0, parents)
                                moment.index_fill_(0, born, 0.)
                                state[key] = moment
                        optimizer.state[param] = state
                group["params"][0] = param
                setattr(self, attributes[name], param)

        self.tmp_radii = None
        self.stats_steps = 0
        self.max_radii2D = self._xyz.new_zeros(len(parents))
        self.xyz_gradient_accum = self._xyz.new_zeros((len(parents), 1))
        self.xyz_gradient_accum_abs = torch.zeros_like(self.xyz_gradient_accum)
        self.denom = torch.zeros_like(self.xyz_gradient_accum)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        grad = viewspace_point_tensor.grad
        # The rasterizer writes zero screen-space gradients for invisible splats.
        self.xyz_gradient_accum.add_(torch.linalg.vector_norm(grad[:, :2], dim=1, keepdim=True))
        self.xyz_gradient_accum_abs.add_(torch.linalg.vector_norm(grad[:, 2:], dim=1, keepdim=True))
        self.denom.add_(update_filter[:, None])

    def final_prune_fastgs(self, min_opacity, pruning_score = None):
        """Final-stage pruning: remove Gaussians based on opacity and multi-view consistency.
        In the final stage we remove Gaussians that have low opacity or that are flagged by
        our multi-view reconstruction consistency metric (provided as `pruning_score`)."""
        prune_mask = (self.get_opacity < min_opacity).squeeze() 
        scores_mask = pruning_score > 0.9
        final_prune = torch.logical_or(prune_mask, scores_mask)
        self.prune_points(final_prune)