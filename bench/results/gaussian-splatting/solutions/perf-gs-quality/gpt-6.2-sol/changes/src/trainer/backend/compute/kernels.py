# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Compute-kernel compilation shared by the GPU components."""

from __future__ import annotations

from collections.abc import Mapping

import slangpy as spy

from trainer.backend.compute.device import SHADERS_DIR

# name -> (shader path relative to shaders/, entry point)
KernelSpecs = Mapping[str, tuple[str, str]]


class KernelSet:
    """Compile a declared entry point when its first dispatch needs it."""

    def __init__(self, library: KernelLibrary, specs: KernelSpecs) -> None:
        self._library = library
        self._specs = dict(specs)

    def __getattr__(self, name: str) -> spy.ComputeKernel:
        try:
            path, entry = self._specs[name]
        except KeyError:
            raise AttributeError(name) from None
        kernel = self._library.kernel(path, entry)
        setattr(self, name, kernel)
        return kernel


class KernelLibrary:
    """Compiles each (shader, entry point) pair once, in one Slang session (the device's by default)."""

    def __init__(self, device: spy.Device, session: spy.SlangSession | None = None) -> None:
        self.device = device
        self.session = device.slang_session if session is None else session
        self._kernels: dict[tuple[str, str], spy.ComputeKernel] = {}

    def kernel(self, path: str, entry: str) -> spy.ComputeKernel:
        key = (path, entry)
        if key not in self._kernels:
            program = self.session.load_program(str(SHADERS_DIR / path), [entry])
            self._kernels[key] = self.device.create_compute_kernel(program)
        return self._kernels[key]

    def load(self, specs: KernelSpecs) -> KernelSet:
        return KernelSet(self, specs)
