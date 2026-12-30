# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    AdamResources,
    GradientResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from trainer.common.sh import sh_rest_coeffs

if TYPE_CHECKING:
    import slangpy as spy

    from trainer.config.config import AdamLRs

# Must match optimizers/adam.slang.
_BETA1 = 0.9
_BETA2 = 0.999


class AdamOptimizer(ComputePass):
    """Owns the Adam dispatches, the moments and the bias-correction step count."""

    KERNELS = {
        "prepare_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "adam": ("optimizers/adam.slang", "adamStep"),
        "adam_rest": ("optimizers/adam.slang", "adamStepRest"),
        "fused_proj_sh_adam": ("rasterize/tile_binned/fused_proj_sh_adam.slang", "backwardProjShAdam"),
        "clear_state": ("optimizers/grad_utils.slang", "clearAdamState"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 gradients: GradientResources, sh: SphericalHarmonicsResources | None,
                 cluster_visible: spy.NDBuffer, tile_count: spy.NDBuffer,
                 capacity: int, width: int, height: int) -> None:
        super().__init__(commands, kernels)
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._tile_count = tile_count
        self._capacity = capacity
        self._pixels = float(width * height)
        self.step_count = 0
        self._sh_accum_count = 0

    def reset(self) -> None:
        self.step_count = 0
        self._sh_accum_count = 0

    def record_fused_proj_sh_adam(
        self, lrs: AdamLRs, sh_degree: int, *,
        camera_buffer, filter_3d, mip_enabled: bool, kernel_size: float,
        sh_accum_buf, sh_dirty_buf, sh_accum_mode: int, sh_accum_count: int,
        sh_lr_scale: float = 1.0,
    ) -> None:
        self.step_count += 1
        step = self.step_count
        inv_bc1 = 1.0 / (1.0 - _BETA1 ** float(step))
        inv_bc2 = 1.0 / (1.0 - _BETA2 ** float(step))
        sh_k = max(1, int(sh_accum_count))
        sh_b1 = _BETA1 ** float(sh_k)
        sh_b2 = _BETA2 ** float(sh_k)
        inv_px = 1.0 / max(self._pixels, 1.0)
        count = self._primitive.active_count
        args = self._adam.dispatch_args
        seeds = self._gradients.seeds
        grads = self._gradients.params

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.fused_proj_sh_adam, "fused_proj_sh_adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                camera=camera_buffer,
                grad_mean2d_x=seeds["mean2d_x"].storage,
                grad_mean2d_y=seeds["mean2d_y"].storage,
                grad_conic_a=seeds["conic_a"].storage,
                grad_conic_b=seeds["conic_b"].storage,
                grad_conic_c=seeds["conic_c"].storage,
                grad_amplitude=seeds["amplitude"].storage,
                grad_opacity=grads["opacity"].storage,
                grad_color_r=grads["color_r"].storage,
                grad_color_g=grads["color_g"].storage,
                grad_color_b=grads["color_b"].storage,
                features_rest=self._sh.features_rest.storage,
                adam_rest=self._sh.adam_rest.storage,
                sh_accum=sh_accum_buf.storage,
                sh_dirty=sh_dirty_buf.storage,
                filter_3D=filter_3d.storage,
                cluster_visible=self._cluster_visible.storage,
                tile_count_per_gaussian=self._tile_count.storage,
                cfg={
                    "lr_mean": float(lrs.mean),
                    "lr_scale": float(lrs.scale),
                    "lr_rot": float(lrs.rot),
                    "lr_opacity": float(lrs.opacity),
                    "lr_color": float(lrs.color),
                    "lr_rest": float(lrs.sh_rest) * float(sh_lr_scale),
                    "inv_bc1": float(inv_bc1),
                    "inv_bc2": float(inv_bc2),
                    "sh_beta1": float(sh_b1),
                    "sh_beta2": float(sh_b2),
                    "sh_inv_bc1": float(inv_bc1),
                    "sh_inv_bc2": float(inv_bc2),
                    "inv_pixels": float(inv_px),
                    "sh_inv_accum_pixels": float(inv_px / float(sh_k)),
                    "step": int(step),
                },
                mip_enabled=1 if mip_enabled else 0,
                kernel_size=float(kernel_size),
                active_sh_degree=int(sh_degree),
                rest_floats=int(self._sh.rest_floats),
                sh_accum_mode=int(sh_accum_mode),
                max_splats=self._capacity)

    def record(self, lrs: AdamLRs, sh_degree: int) -> None:
        self.step_count += 1
        bc1 = 1.0 - _BETA1 ** float(self.step_count)
        bc2 = 1.0 - _BETA2 ** float(self.step_count)
        count = self._primitive.active_count
        args = self._adam.dispatch_args

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.adam, "adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                **self._gradients.param_kwargs(),
                cluster_visible=self._cluster_visible.storage,
                tile_count_per_gaussian=self._tile_count.storage,
                cfg={
                    "lr_mean": lrs.mean,
                    "lr_scale": lrs.scale,
                    "lr_rot": lrs.rot,
                    "lr_opacity": lrs.opacity,
                    "lr_color": lrs.color,
                    "bias_correction1": bc1,
                    "bias_correction2": bc2,
                    "step": self.step_count,
                },
                pixels_per_step=self._pixels)

        if self._sh is None:
            return
        # When fused with shBackwardFusedAdam, AdamOptimizer skips the separate adam_rest dispatch.
        if getattr(self, "sh_rest_fused", True):
            return
        rest_floats = self._sh.rest_floats
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        if active_rest == 0:
            return
        with self._marker_group("adam_rest"):
            self._dispatch_indirect(self._k.adam_rest, "adam_rest", args,
                features_rest=self._sh.features_rest.storage,
                features_rest_grad=self._sh.features_rest_grad.storage,
                adam_rest=self._sh.adam_rest.storage,
                num_gaussians_counter=count.storage,
                cluster_visible=self._cluster_visible.storage,
                tile_count_per_gaussian=self._tile_count.storage,
                lr_rest=lrs.sh_rest,
                bias_correction1=bc1,
                bias_correction2=bc2,
                pixels_per_step=self._pixels,
                rest_floats=rest_floats,
                active_rest_floats=active_rest,
                max_splats=self._capacity,
                step=self.step_count)

    def clear_state(self) -> None:
        """Zero every moment (after a wholesale parameter replacement)."""
        self._dispatch(self._k.clear_state, "clear_adam_state",
            thread_count=[self._capacity, 1, 1],
            adam_state=self._adam.state.storage,
            max_splats=self._capacity)
        if self._sh is not None:
            count = self._capacity * self._sh.moment_planes
            self._dispatch(self._k.clear_uint, "clear_adam_rest",
                thread_count=[count, 1, 1],
                buffer=self._sh.adam_rest.storage, count=count)
            self._dispatch(self._k.clear_uint, "clear_sh_last_step",
                thread_count=[self._capacity, 1, 1],
                buffer=self._sh.features_rest_grad.storage, count=self._capacity)

    def zero_grad(self) -> None:
        """Zero the parameter gradients and 2D seeds, for isolated forward/backward probes.

        Training steps never need it: projection and Adam reset what they consume.
        """
        for buffer in (*self._gradients.params.values(), *self._gradients.seeds.values()):
            self._dispatch(self._k.clear_grad, "grad_clear",
                thread_count=[self._capacity, 1, 1],
                grad_buffer=buffer.storage,
                max_splats=self._capacity)
