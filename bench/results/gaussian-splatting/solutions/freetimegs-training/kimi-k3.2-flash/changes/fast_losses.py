# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Bitwise-exact fused regularization helpers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

_EXT_LOADED: Optional[bool] = None


def load_ext() -> bool:
    global _EXT_LOADED
    if _EXT_LOADED is not None:
        return _EXT_LOADED
    candidates = []
    env_so = os.environ.get("FTGS_KERNEL_SO")
    if env_so:
        candidates.append(env_so)
    candidates.append("/source/ftgs_build/ftgs_fast.so")
    here = Path(__file__).resolve().parent
    candidates.append(str(here / "ftgs_build" / "ftgs_fast.so"))
    for p in candidates:
        if p and os.path.isfile(p):
            try:
                torch.ops.load_library(p)
                _ = torch.ops.ftgs_fast.cc_reg_fwd
                _ = torch.ops.ftgs_fast.adam_exact_step
                _EXT_LOADED = True
                return True
            except Exception:
                continue
    _EXT_LOADED = False
    return False


class _CCRegFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *params):
        ctx.save_for_backward(*params)
        return torch.ops.ftgs_fast.cc_reg_fwd(list(params))

    @staticmethod
    def backward(ctx, dout):
        grads = torch.ops.ftgs_fast.cc_reg_bwd(list(ctx.saved_tensors), dout.contiguous())
        return tuple(grads)


def cc_reg_loss(cc_param_list):
    return _CCRegFn.apply(*cc_param_list)


class AdamExact:
    """Single-kernel Adam proven bitwise-identical to torch.optim.Adam + ExponentialLR."""

    def __init__(self, optimizers, schedulers, num_gaussians):
        load_ext()
        asdict = optimizers.asdict() if hasattr(optimizers, "asdict") else dict(optimizers)
        params, base_lrs, gammas = [], [], []
        group_eps = group_b1 = group_b2 = None
        for name, opt in asdict.items():
            gamma = float(schedulers[name].gamma) if name in schedulers else 1.0
            for group in opt.param_groups:
                lr = float(group["lr"])
                b1, b2 = group["betas"]
                eps = float(group["eps"])
                if group_eps is None:
                    group_eps, group_b1, group_b2 = eps, float(b1), float(b2)
                elif (eps != group_eps or float(b1) != group_b1 or float(b2) != group_b2):
                    raise ValueError("Non-uniform Adam betas/eps")
                for p in group["params"]:
                    if not p.requires_grad:
                        continue
                    params.append(p)
                    base_lrs.append(lr)
                    gammas.append(gamma)
        if len(params) == 0 or len(params) > 64:
            raise ValueError("Unsupported parameter count for AdamExact")
        self.params = params
        for p in params:
            p.grad = None
        self.handle = torch.ops.ftgs_fast.adam_exact_init(
            params,
            torch.tensor(base_lrs, dtype=torch.float64),
            torch.tensor(gammas, dtype=torch.float64),
            float(group_eps), float(group_b1), float(group_b2),
        )
        states = torch.ops.ftgs_fast.adam_exact_states(self.handle)
        n = len(params)
        exp_avgs = states[:n]
        exp_avg_sqs = states[n:]
        keep = [i for i, p in enumerate(params) if p.ndim >= 1 and p.shape[0] == num_gaussians]
        self.reloc_states = [exp_avgs[i] for i in keep] + [exp_avg_sqs[i] for i in keep]

    def step(self):
        torch.ops.ftgs_fast.adam_exact_step(self.handle)
        for p in self.params:
            p.grad = None

    def relocate_zero_states(self, source_indices):
        for t in self.reloc_states:
            t[source_indices] = 0
