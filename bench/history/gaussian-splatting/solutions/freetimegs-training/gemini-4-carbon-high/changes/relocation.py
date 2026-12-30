# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import math
import numpy as np
import torch
from torch import Tensor

from ftgspp.models.gaussians import Gaussians
from ftgspp.train.build import load_extension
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
    num_elements = weights.size(0)
    if num_elements <= 2**24:
        return torch.multinomial(weights, n, replacement=replacement)
    weights = weights / weights.sum()
    weights_np = weights.detach().cpu().numpy()
    sampled_idxs_np = np.random.choice(
        num_elements, size=n, p=weights_np, replace=replacement
    )
    return torch.from_numpy(sampled_idxs_np).to(weights.device)


@torch.no_grad()
def compute_relocation_fast(
    opacities: Tensor,
    scales: Tensor,
    ratios: Tensor,
    binoms: Tensor,
) -> tuple[Tensor, Tensor]:
    ext = load_extension()
    N = opacities.shape[0]
    n_max = binoms.shape[0]
    op_c = opacities.contiguous()
    sc_c = scales.contiguous()
    rat_c = ratios.clamp(min=1, max=n_max).to(torch.int32).contiguous()
    bin_c = binoms.contiguous()
    new_opacities = torch.empty_like(op_c)
    new_scales = torch.empty_like(sc_c)
    ext.compute_relocation(
        N,
        n_max,
        op_c.data_ptr(),
        sc_c.data_ptr(),
        rat_c.data_ptr(),
        bin_c.data_ptr(),
        new_opacities.data_ptr(),
        new_scales.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    return new_opacities, new_scales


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
):
    """MCMC relocation with FTGS++ sampling scores and precompiled CUDA kernel."""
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
):
    eps = torch.finfo(torch.float32).eps
    opacities = torch.sigmoid(gs.opacities)
    new_opacities, new_scales = compute_relocation_fast(
        opacities=opacities[source_indices],
        scales=torch.exp(gs.scales)[source_indices],
        ratios=torch.bincount(source_indices)[source_indices] + 1,
        binoms=binoms,
    )
    new_opacities = torch.clamp(new_opacities, max=1.0 - eps, min=min_opacity)
    new_logit_opacities = torch.logit(new_opacities)
    new_log_scales = torch.log(new_scales)

    opt_dict = optimizers.asdict()
    for name, param in gs._parameters.items():
        if param is None:
            continue
        data = param.data
        if name == "opacities":
            data[source_indices] = new_logit_opacities
        elif name == "scales":
            data[source_indices] = new_log_scales
        data[dead_indices] = data[source_indices]

        opt = opt_dict.get(name)
        if opt is not None:
            p_state = opt.state.get(param)
            if p_state:
                for key, val in p_state.items():
                    if key != "step" and isinstance(val, Tensor) and val.dim() > 0:
                        val[source_indices] = 0

    if hasattr(gs, "static_mask"):
        gs.static_mask[dead_indices] = gs.static_mask[source_indices]
    for value in state.values():
        if isinstance(value, Tensor):
            value[source_indices] = 0
