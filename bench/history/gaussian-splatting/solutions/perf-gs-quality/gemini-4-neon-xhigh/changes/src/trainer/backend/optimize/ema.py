# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Lazy SWA/EMA parameter averaging over the final fixed-topology training window."""

from __future__ import annotations

import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import PrimitiveStorage, SphericalHarmonicsResources


class ParameterEma(ComputePass):
    """Averages live Gaussians and SH rest coefficients across final training steps."""

    KERNELS = {
        "update_main": ("optimizers/ema.slang", "emaUpdateMain"),
        "update_rest": ("optimizers/ema.slang", "emaUpdateRest"),
        "commit_main": ("optimizers/ema.slang", "emaCommitMain"),
        "commit_rest": ("optimizers/ema.slang", "emaCommitRest"),
    }

    def __init__(
        self,
        device: spy.Device,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        shared_data_module: spy.Module,
        primitive: PrimitiveStorage,
        sh: SphericalHarmonicsResources | None,
        capacity: int,
        decay: float = 0.0,
    ) -> None:
        super().__init__(commands, kernels)
        self._device = device
        self._shared_module = shared_data_module
        self._primitive = primitive
        self._sh = sh
        self._capacity = capacity
        self._decay = float(decay)
        self._count = 0
        self._samples = 0
        self._ema_gaussians: spy.NDBuffer | None = None
        self._ema_rest: spy.NDBuffer | None = None

    @property
    def active(self) -> bool:
        return self._samples > 0

    def _ensure_buffers(self, count: int) -> None:
        if self._ema_gaussians is not None and self._count == count:
            return
        usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
        g_type = self._shared_module.layout.find_type_by_name("Gaussian3D")
        self._ema_gaussians = spy.NDBuffer(
            device=self._device, dtype=g_type, shape=(count,), usage=usage)
        if self._sh is not None:
            self._ema_rest = spy.NDBuffer(
                device=self._device, dtype="float",
                shape=(count * self._sh.rest_floats,), usage=usage)
        self._count = count
        self._samples = 0

    def record_update(self, live_count: int) -> None:
        """Record one SWA/EMA update into the active command batch (or standalone)."""
        if live_count <= 0:
            return
        self._ensure_buffers(live_count)
        init_mode = 1 if self._samples == 0 else 0
        self._samples += 1
        weight = 1.0 if init_mode else (
            (1.0 - self._decay) if self._decay > 0.0 else (1.0 / float(self._samples))
        )
        self._dispatch(
            self._k.update_main, "ema_update_main",
            thread_count=[live_count, 1, 1],
            gaussians=self._primitive.values.storage,
            ema_gaussians=self._ema_gaussians.storage,
            count=live_count,
            weight=weight,
            init_mode=init_mode,
        )
        if self._sh is not None and self._ema_rest is not None:
            self._dispatch(
                self._k.update_rest, "ema_update_rest",
                thread_count=[live_count, 1, 1],
                features_rest=self._sh.features_rest.storage,
                ema_rest=self._ema_rest.storage,
                count=live_count,
                rest_floats=self._sh.rest_floats,
                max_splats=self._capacity,
                weight=weight,
                init_mode=init_mode,
            )

    def commit(self) -> None:
        """Copy averaged parameters back into the live primitive and SH buffers."""
        if not self.active or self._ema_gaussians is None:
            return
        n = self._count
        with self._commands.recording("ema_commit"):
            self._dispatch(
                self._k.commit_main, "ema_commit_main",
                thread_count=[n, 1, 1],
                ema_gaussians=self._ema_gaussians.storage,
                gaussians=self._primitive.values.storage,
                count=n,
            )
            if self._sh is not None and self._ema_rest is not None:
                self._dispatch(
                    self._k.commit_rest, "ema_commit_rest",
                    thread_count=[n, 1, 1],
                    ema_rest=self._ema_rest.storage,
                    features_rest=self._sh.features_rest.storage,
                    count=n,
                    rest_floats=self._sh.rest_floats,
                    max_splats=self._capacity,
                )
        self._commands.runtime.wait_for_idle()
        # Free transient averaging buffers immediately after commit.
        self._ema_gaussians = None
        self._ema_rest = None
        self._samples = 0
