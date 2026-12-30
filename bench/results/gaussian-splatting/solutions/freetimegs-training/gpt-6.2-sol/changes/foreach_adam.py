# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fuse the FP32 operation order of torch's non-capturable foreach Adam."""

import torch
import triton
from triton import language as tl


@triton.jit
def _sqrt_exact(value):
    return tl.inline_asm_elementwise(
        "sqrt.rn.f32 $0, $1;", "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _divide_exact(numerator, denominator):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [numerator, denominator],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit(do_not_specialize=["step_size", "bias_sqrt", "eps"])
def _foreach_step(
    parameter, gradient, first, second, step_size, bias_sqrt, eps,
    Count: tl.constexpr, Beta1: tl.constexpr, Beta2: tl.constexpr, Block: tl.constexpr,
):
    index = tl.program_id(0) * Block + tl.arange(0, Block)
    valid = index < Count
    model = tl.load(parameter + index, valid, 0)
    grad = tl.load(gradient + index, valid, 0)
    average = tl.load(first + index, valid, 0)
    squares = tl.load(second + index, valid, 0)
    average = tl.fma(1 - Beta1, grad - average, average)
    squares = tl.fma(1 - Beta2, grad * grad, Beta2 * squares)
    # The higher-order moments can be subnormal. Preserve them in the
    # square root and divisions just as the original CUDA optimizer does.
    std = _divide_exact(_sqrt_exact(squares), bias_sqrt) + eps
    model = tl.fma(step_size, _divide_exact(average, std), model)
    tl.store(parameter + index, model, valid)
    tl.store(first + index, average, valid)
    tl.store(second + index, squares, valid)


class ForeachAdam32(torch.optim.Adam):
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            return super().step(closure)
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                count = parameter.numel()
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros(())
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"].add_(1)
                time = int(state["step"])
                step_size = -group["lr"] / (1 - beta1**time)
                bias_sqrt = (1 - beta2**time)**0.5
                block = 2048
                _foreach_step[(triton.cdiv(count, block),)](
                    parameter, gradient, state["exp_avg"], state["exp_avg_sq"],
                    step_size, bias_sqrt, group["eps"], count, beta1, beta2, block,
                    num_warps=8, enable_fp_fusion=False,
                )
