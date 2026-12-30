# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Which camera, and which STBN mask slice and budget, each training step uses."""

from __future__ import annotations

import random

import numpy as np

from trainer.backend.render.stbn_table import pixels_per_tile
from trainer.config.config import StbnConfig, StbnVariables
from trainer.frontend.schedule import StbnDensitySchedule


class CameraSampler:
    """Sample training views uniformly or interleave pose groups in a shuffled epoch."""

    def __init__(self, mode: str, train_indices, test_indices, seed: int,
                 rng: np.random.Generator, poses: np.ndarray | None = None) -> None:
        self.mode = mode
        self._rng = rng
        self._train_arr = np.asarray(train_indices, dtype=np.int64)
        if mode == "stratified":
            if poses is None or len(poses) != len(self._train_arr):
                raise ValueError("Pose-stratified sampling requires one pose per training view")
            strata = [np.arange(len(self._train_arr))]
            # Equal-size recursive bisections prevent small pose groups from
            # dominating the start of an epoch and running out of views early.
            for _ in range(3):
                children = []
                for group in strata:
                    if len(group) < 2:
                        children.append(group)
                        continue
                    axis = int(np.ptp(poses[group], axis=0).argmax())
                    ordered = group[np.argsort(poses[group, axis], kind="stable")]
                    middle = len(group) // 2
                    children.extend((ordered[:middle], ordered[middle:]))
                strata = children
            self._strata = [self._train_arr[group] for group in strata]
            self._stack = []
        if mode == "sadgs":
            self._py = random.Random(seed)
            train = list(train_indices)
            test = list(test_indices)
            # SADGS shuffles both splits at scene load; the test shuffle consumes the stream too.
            self._py.shuffle(train)
            self._py.shuffle(test)
            self._base = list(train)
            self._stack = list(self._base)
            print(f"[sample-mode=sadgs] replicating SADGS random-shuffle sampling "
                  f"(seed={seed}, {len(self._base)} train cams, batch_size=1, "
                  f"first epoch in load-shuffled order, reshuffle on refill)")

    def next(self) -> int:
        """The train-camera index to optimize this iteration."""
        if self.mode == "stratified":
            if not self._stack:
                views = [self._rng.permutation(group) for group in self._strata]
                epoch = []
                for round_index in range(max(map(len, views))):
                    for group_index in self._rng.permutation(len(views)):
                        group = views[group_index]
                        if round_index < len(group):
                            epoch.append(group[round_index])
                self._stack = epoch[::-1]
            return int(self._stack.pop())
        if self.mode == "sadgs":
            if not self._stack:
                self._stack.extend(self._base)
                self._py.shuffle(self._stack)
            return self._stack.pop(0)
        return int(self._train_arr[self._rng.integers(0, self._train_arr.shape[0])])


class StbnSampler:
    """The mask slice and per-tile budget of each sparse step.
    Slices follow each camera's visit count plus a per-camera phase, so cameras don't march in
    lockstep; ``independent`` draws random slices from its own RNG (the temporal ablation)."""

    def __init__(self, config: StbnConfig, slices: int) -> None:
        self.density = StbnDensitySchedule(target_fraction=config.pixel_fraction,
                                           warmup=config.warmup_iters)
        self.slices = max(int(slices), 1)
        self.seed = int(config.seed)
        self.independent = config.independent
        self.visits: dict[int, int] = {}
        self.phases: dict[int, int] = {}
        self._rng = np.random.default_rng(self.seed)

    def variables(self, camera_index: int, step: int) -> StbnVariables:
        budget = pixels_per_tile(self.density.at(step))
        if self.independent:
            return StbnVariables(slice_index=int(self._rng.integers(self.slices)),
                                 pixels_per_tile=budget)
        if camera_index not in self.phases:
            mixed = int(camera_index) * 2654435761 + self.seed * 40503
            self.phases[camera_index] = mixed % self.slices
        visit = self.visits.get(camera_index, 0)
        self.visits[camera_index] = visit + 1
        return StbnVariables(slice_index=(visit + self.phases[camera_index]) % self.slices,
                             pixels_per_tile=budget)
