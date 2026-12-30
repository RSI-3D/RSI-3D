# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import math
from typing import Callable, Dict, List, Union

import numpy as np
import torch
from torch import Tensor, nn

from ftgspp.models.gaussians import Gaussians
from ftgspp.train.fast_kernels import compute_relocation_fast
from ftgspp.train.optim import OptimizerCollection


def relocation_binoms() -> Tensor:
    n_max = 51
    binoms = torch.zeros((n_max, n_max))
    for n in range(n_max):
        for k in range(n + 1):
            binoms[n, k] = math.comb(n, k)
    return binoms


@torch.no_grad()
def _multinomial_sample(weights: Tensor, n: int, replacement: bool = True) -> Tensor:
    if weights.size(0) <= 2**24:
        return torch.multinomial(weights, n, replacement=replacement)
    w = (weights / weights.sum()).detach().cpu().numpy()
    sampled = np.random.choice(weights.size(0), size=n, p=w, replace=replacement)
    return torch.from_numpy(sampled).to(weights.device)


@torch.no_grad()
def _update_param_with_optimizer(
    param_fn: Callable[[str, Tensor], Tensor],
    optimizer_fn: Callable[[str, Tensor], Tensor],
    params: Dict[str, nn.Parameter],
    optimizers: Dict[str, object],
    names: Union[List[str], None] = None,
):
    if names is None:
        names = list(params.keys())
    for name in names:
        param = params[name]
        new_param = param_fn(name, param)
        params[name] = new_param
        if name not in optimizers:
            assert not param.requires_grad, (
                f"Optimizer for {name} is not found, but the parameter is trainable."
            )
            continue
        optimizer = optimizers[name]
        for i in range(len(optimizer.param_groups)):
            optimizer.param_groups[i]["params"] = [new_param]
            if param in optimizer.state:
                param_state = optimizer.state.pop(param)
                for key in list(param_state.keys()):
                    if key != "step":
                        param_state[key] = optimizer_fn(key, param_state[key])
                optimizer.state[new_param] = param_state


@torch.no_grad()
def prune_gaussians(
    gs: Gaussians,
    optimizers: OptimizerCollection,
    state_obj,
    keep_mask: Tensor,
    row_steps: Tensor | None = None,
    lazy_adam=None,
) -> Tensor | None:
    """Remove Gaussians where keep_mask is False from params, optimizers, and train state."""
    keep_indices = keep_mask.nonzero(as_tuple=True)[0]

    def param_fn(_: str, param: Tensor) -> nn.Parameter:
        return nn.Parameter(
            param.detach().index_select(0, keep_indices).contiguous(),
            requires_grad=param.requires_grad,
        )

    def optimizer_fn(_: str, value: Tensor) -> Tensor:
        return value.index_select(0, keep_indices).contiguous()

    _update_param_with_optimizer(
        param_fn=param_fn,
        optimizer_fn=optimizer_fn,
        params=gs._parameters,
        optimizers=optimizers.asdict(),
    )

    if hasattr(gs, "static_mask"):
        gs.static_mask = gs.static_mask.index_select(0, keep_indices).contiguous()
    if state_obj is not None:
        state_obj.grad2d = state_obj.grad2d.index_select(0, keep_indices).contiguous()
        state_obj.count = state_obj.count.index_select(0, keep_indices).contiguous()
    if row_steps is not None:
        row_steps = row_steps.index_select(0, keep_indices).contiguous()
    if lazy_adam is not None:
        lazy_adam.on_prune(keep_indices)
    return row_steps


@torch.no_grad()
def relocate(
    gs: Gaussians,
    optimizers: OptimizerCollection,
    probs: Tensor,
    state: dict[str, Tensor],
    mask: Tensor,
    binoms: Tensor,
    min_opacity: float = 0.005,
    mode: str = "3d_mcmc",
    row_steps: Tensor | None = None,
):
    """MCMC Gaussian relocation using zero-JIT native CUDA kernel."""
    if mode != "3d_mcmc":
        raise ValueError(
            f"Unsupported relocation mode: {mode}. "
            "This release only supports '3d_mcmc'."
        )

    dead_indices = mask.nonzero(as_tuple=True)[0]
    alive_indices = (~mask).nonzero(as_tuple=True)[0]
    n_dead = int(dead_indices.numel())
    if n_dead == 0:
        return

    sampled_local = _multinomial_sample(
        probs[alive_indices].flatten(),
        n_dead,
        replacement=True,
    )
    source_indices = alive_indices[sampled_local]
    _relocate_mcmc(
        gs=gs,
        optimizers=optimizers,
        state=state,
        dead_indices=dead_indices,
        source_indices=source_indices,
        binoms=binoms,
        min_opacity=min_opacity,
        row_steps=row_steps,
    )


@torch.no_grad()
def _relocate_mcmc(
    gs: Gaussians,
    optimizers: OptimizerCollection,
    state: dict[str, Tensor],
    dead_indices: Tensor,
    source_indices: Tensor,
    binoms: Tensor,
    min_opacity: float,
    row_steps: Tensor | None = None,
):
    eps = torch.finfo(torch.float32).eps
    opacities = torch.sigmoid(gs.opacities)
    ratios = torch.bincount(source_indices, minlength=len(gs))[source_indices] + 1
    new_opacities, new_scales = compute_relocation_fast(
        opacities=opacities[source_indices].squeeze(-1),
        scales=torch.exp(gs.scales)[source_indices],
        ratios=ratios,
        binoms=binoms,
    )
    new_opacities = torch.clamp(new_opacities, max=1.0 - eps, min=min_opacity).unsqueeze(-1)

    def param_fn(name: str, param: Tensor) -> nn.Parameter:
        updated = param.detach().clone()
        if name == "opacities":
            updated[source_indices] = torch.logit(new_opacities)
        elif name == "scales":
            updated[source_indices] = torch.log(new_scales)
        updated[dead_indices] = updated[source_indices]
        return nn.Parameter(updated, requires_grad=param.requires_grad)

    def optimizer_fn(_: str, value: Tensor) -> Tensor:
        updated = value.clone()
        updated[source_indices] = 0
        return updated

    _update_param_with_optimizer(
        param_fn=param_fn,
        optimizer_fn=optimizer_fn,
        params=gs._parameters,
        optimizers=optimizers.asdict(),
    )

    if hasattr(gs, "static_mask"):
        gs.static_mask[dead_indices] = gs.static_mask[source_indices]
    if row_steps is not None:
        row_steps[source_indices] = 0
        row_steps[dead_indices] = 0
    for key, value in state.items():
        if isinstance(value, Tensor):
            value[source_indices] = 0


@torch.no_grad()
def grow_gaussians(
    gs: Gaussians,
    optimizers: OptimizerCollection,
    state_obj,
    probs: Tensor,
    binoms: Tensor,
    n_add: int,
    min_opacity: float = 0.005,
    row_steps: Tensor | None = None,
    lazy_adam=None,
    step_t: int = 0,
) -> Tensor | None:
    """3DGS-MCMC capacity growth: split sampled high-priority Gaussians using compute_relocation_fast."""
    if n_add <= 0:
        return row_steps
    eps = torch.finfo(torch.float32).eps
    opacities = torch.sigmoid(gs.opacities).flatten()
    alive_indices = (opacities > min_opacity).nonzero(as_tuple=True)[0]
    if alive_indices.numel() == 0:
        return row_steps

    sampled_local = _multinomial_sample(
        probs[alive_indices].flatten(),
        n_add,
        replacement=True,
    )
    source_indices = alive_indices[sampled_local]

    ratios = torch.bincount(source_indices, minlength=len(gs))[source_indices] + 1
    new_opacities, new_scales = compute_relocation_fast(
        opacities=opacities[source_indices],
        scales=torch.exp(gs.scales)[source_indices],
        ratios=ratios,
        binoms=binoms,
    )
    new_opacities = torch.clamp(new_opacities, max=1.0 - eps, min=min_opacity).unsqueeze(-1)
    new_op_logit = torch.logit(new_opacities)
    new_sc_log = torch.log(new_scales)

    def param_fn(name: str, param: Tensor) -> nn.Parameter:
        base = param.detach().clone()
        if name == "opacities":
            base[source_indices] = new_op_logit
        elif name == "scales":
            base[source_indices] = new_sc_log
        added = base[source_indices]
        return nn.Parameter(
            torch.cat([base, added], dim=0).contiguous(),
            requires_grad=param.requires_grad,
        )

    def optimizer_fn(_: str, value: Tensor) -> Tensor:
        updated = value.clone()
        updated[source_indices] = 0
        zeros = torch.zeros(
            (n_add, *value.shape[1:]), dtype=value.dtype, device=value.device
        )
        return torch.cat([updated, zeros], dim=0).contiguous()

    _update_param_with_optimizer(
        param_fn=param_fn,
        optimizer_fn=optimizer_fn,
        params=gs._parameters,
        optimizers=optimizers.asdict(),
    )

    if hasattr(gs, "static_mask"):
        gs.static_mask = torch.cat(
            [gs.static_mask, gs.static_mask[source_indices]], dim=0
        ).contiguous()
    if state_obj is not None:
        state_obj.grad2d = torch.cat(
            [state_obj.grad2d, torch.zeros(n_add, device=state_obj.grad2d.device, dtype=state_obj.grad2d.dtype)],
            dim=0,
        )
        state_obj.count = torch.cat(
            [state_obj.count, torch.zeros(n_add, device=state_obj.count.device, dtype=state_obj.count.dtype)],
            dim=0,
        )
    if row_steps is not None:
        row_steps = torch.cat(
            [row_steps, torch.zeros(n_add, device=row_steps.device, dtype=row_steps.dtype)],
            dim=0,
        )
    if lazy_adam is not None:
        lazy_adam.on_grow(n_add, step_t)
    return row_steps
