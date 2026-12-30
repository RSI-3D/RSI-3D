# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import math
import os
from typing import Callable, Literal, Mapping

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from ftgspp.utils.math import clamp


class OptimizerCollection(Mapping[str, Optimizer]):
    _optimizers: dict[str, Optimizer]

    def __init__(self, optimizers: Mapping[str, Optimizer]):
        self._optimizers = dict(optimizers)

    def step(self, *args, **kwargs):
        for opt in self._optimizers.values():
            opt.step(*args, **kwargs)

    def zero_grad(self, set_to_none: bool = True):
        for opt in self._optimizers.values():
            opt.zero_grad(set_to_none)

    def __getitem__(self, key: str) -> Optimizer:
        return self._optimizers[key]

    def __iter__(self):
        return iter(self._optimizers)

    def __len__(self) -> int:
        return len(self._optimizers)

    def asdict(self) -> dict[str, Optimizer]:
        return self._optimizers


class ForeachAdamStepper:
    """Runs every Adam optimizer of a collection in one multi-tensor pass.

    The per-parameter update is the regular ``torch.optim.Adam`` formula
    (first moment via lerp, second moment via ``mul_``/``addcmul_``, bias
    corrected step size and ``addcdiv_``); only the loop over optimizers and
    parameter groups is replaced by ``torch._foreach_*`` kernels. Optimizer
    state stays attached to the original optimizers so relocation, which
    swaps parameter objects, keeps working; the flat parameter list is
    rebuilt whenever the parameter identities change.
    """

    def __init__(self, optimizers: Mapping[str, Optimizer]):
        self.optimizers = dict(optimizers)
        # ``torch._fused_adam_`` evaluates the same update in one kernel per
        # hyper-parameter group (seven tensor passes instead of eighteen), so
        # the optimizer is bound by DRAM bandwidth rather than launch count.
        self.fused = os.environ.get("FTGSPP_ADAM_FUSED", "0") == "1"
        self._fused_ok = self._probe_fused() if self.fused else False
        # A single fused Triton kernel reads/writes every Adam tensor once
        # (four passes instead of nineteen) and reproduces the reference
        # arithmetic bit for bit; see ftgspp/train/fused_adam.py.
        self._triton_ok, self._plan_ok = self._probe_triton()
        # Escape hatch for the single-launch variant (the per-tensor fused
        # kernel remains enabled independently).
        if os.environ.get("FTGSPP_ADAM_PLAN", "1") != "1":
            self._plan_ok = False
        self._ids: tuple[int, ...] | None = None
        self._params: list = []
        self._exp_avgs: list = []
        self._exp_avg_sqs: list = []
        self._steps: list = []
        self._groups: list = []
        self._beta1: list[float] = []
        self._beta2: list[float] = []
        self._eps: list[float] = []

    def _rebuild(self):
        ids = tuple(
            id(p)
            for optimizer in self.optimizers.values()
            for group in optimizer.param_groups
            for p in group["params"]
        )
        if ids == self._ids:
            return
        self._ids = ids
        self._params, self._exp_avgs, self._exp_avg_sqs, self._steps = [], [], [], []
        self._groups, self._beta1, self._beta2, self._eps = [], [], [], []
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                for p in group["params"]:
                    state = optimizer.state[p]
                    if len(state) == 0:
                        # The fused multi-tensor kernel reads the step counter on
                        # the device; keeping it on the host would force a
                        # host-to-device copy (and a sync) on every update.
                        state["step"] = torch.zeros(
                            (),
                            device=p.device if self._fused_ok else "cpu",
                        )
                        state["exp_avg"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )
                        state["exp_avg_sq"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )
                    self._params.append(p)
                    self._exp_avgs.append(state["exp_avg"])
                    self._exp_avg_sqs.append(state["exp_avg_sq"])
                    self._steps.append(state["step"])
                    self._groups.append(group)
                    self._beta1.append(group["betas"][0])
                    self._beta2.append(group["betas"][1])
                    self._eps.append(group["eps"])
        # The fused kernel only understands contiguous float32 device tensors.
        if self._triton_ok and not all(
            p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()
            for p in self._params
        ):
            self._triton_ok = False
            self._plan_ok = False

    @staticmethod
    @torch.no_grad()
    def _probe_fused() -> bool:
        """Check once that the fused multi-tensor kernel accepts this call shape."""
        if not torch.cuda.is_available():
            return False
        try:
            param = torch.zeros(4, device="cuda", requires_grad=True)
            param.grad = torch.zeros(4, device="cuda")
            torch._fused_adam_(
                [param], [param.grad], [torch.zeros_like(param)], [torch.zeros_like(param)],
                [], [torch.tensor(0.0)],
                amsgrad=False, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.0,
                eps=1e-15, maximize=False, grad_scale=None, found_inf=None,
            )
            torch.cuda.synchronize()
            return True
        except (RuntimeError, TypeError):
            return False

    @torch.no_grad()
    def _fused_step(self, active: list[int]) -> bool:
        # One fused multi-tensor pass per distinct learning rate.
        by_lr: dict[float, list[int]] = {}
        for i in active:
            by_lr.setdefault(self._groups[i]["lr"], []).append(i)
        for lr, members in by_lr.items():
            params = [self._params[i] for i in members]
            grads = [p.grad for p in params]
            torch._foreach_add_([self._steps[i] for i in members], 1)
            torch._fused_adam_(
                params,
                grads,
                [self._exp_avgs[i] for i in members],
                [self._exp_avg_sqs[i] for i in members],
                [],
                [self._steps[i] for i in members],
                amsgrad=False,
                lr=lr,
                beta1=self._beta1[members[0]],
                beta2=self._beta2[members[0]],
                weight_decay=0.0,
                eps=self._eps[members[0]],
                maximize=False,
                grad_scale=None,
                found_inf=None,
            )
        return True

    @staticmethod
    @torch.no_grad()
    def _probe_triton() -> tuple[bool, bool]:
        """Check that the fused Triton kernel is bit-exact before using it.

        Runs the reference multi-tensor sequence and the fused kernel on the
        same dummy state for a few steps and compares every tensor bitwise.
        Returns ``(per_tensor_ok, plan_ok)``.  Any failure (no Triton, no
        compiler cache, non-conforming driver) silently keeps the reference
        path; a failure of the single-launch plan variant only drops back to
        the per-tensor fused kernel.
        """
        if os.environ.get("FTGSPP_ADAM_TRITON", "1") != "1":
            return False, False
        if not torch.cuda.is_available():
            return False, False
        try:
            from ftgspp.train.fused_adam import update as fused_update
        except Exception:  # noqa: BLE001 - optional fast path
            return False, False
        try:
            generator = torch.Generator(device="cuda").manual_seed(0)
            params = [
                torch.randn(4096, generator=generator, device="cuda"),
                torch.randn(1000, generator=generator, device="cuda"),
                torch.randn(37, generator=generator, device="cuda"),
            ]
            grads = [
                torch.randn(p.shape, generator=generator, device="cuda") * 0.1
                for p in params
            ]
            beta1, beta2, eps, lr = 0.9, 0.999, 1e-15, 0.0025
            ref_params = [p.clone() for p in params]
            new_params = [p.clone() for p in params]
            ref_avgs = [torch.zeros_like(p) for p in params]
            new_avgs = [torch.zeros_like(p) for p in params]
            ref_sqs = [torch.zeros_like(p) for p in params]
            new_sqs = [torch.zeros_like(p) for p in params]
            for step in (1, 2, 3):
                weights1 = [1 - beta1] * len(ref_params)
                beta2s = [beta2] * len(ref_sqs)
                step_sizes = [(lr / (1 - beta1**step)) * -1] * len(ref_params)
                bc2_sqrts = [(1 - beta2**step) ** 0.5] * len(ref_params)
                torch._foreach_lerp_(ref_avgs, grads, weights1)
                torch._foreach_mul_(ref_sqs, beta2s)
                torch._foreach_addcmul_(ref_sqs, grads, grads, value=1 - beta2)
                denom = torch._foreach_sqrt(ref_sqs)
                torch._foreach_div_(denom, bc2_sqrts)
                torch._foreach_add_(denom, [eps] * len(denom))
                torch._foreach_addcdiv_(ref_params, ref_avgs, denom, step_sizes)
                fused_update(
                    new_params,
                    grads,
                    new_avgs,
                    new_sqs,
                    [
                        (
                            step_sizes[i],
                            1 - beta1,
                            beta2,
                            1 - beta2,
                            bc2_sqrts[i],
                            eps,
                        )
                        for i in range(len(new_params))
                    ],
                )
                torch.cuda.synchronize()
                for a, b in zip(ref_params + ref_avgs + ref_sqs,
                                new_params + new_avgs + new_sqs):
                    if not torch.equal(a, b):
                        return False, False
            # The production path is the single-launch variant; check it too.
            from ftgspp.train.fused_adam import build_plan, run_plan
            try:
                return True, ForeachAdamStepper._probe_plan(
                    params, grads, beta1, beta2, eps, lr
                )
            except Exception:  # noqa: BLE001 - optional fast path
                return True, False
        except Exception:  # noqa: BLE001 - optional fast path
            return False, False

    @staticmethod
    @torch.no_grad()
    def _probe_plan(params, grads, beta1, beta2, eps, lr) -> bool:
        from ftgspp.train.fused_adam import build_plan, run_plan

        plan_params = [p.clone() for p in params]
        plan_avgs = [torch.zeros_like(p) for p in params]
        plan_sqs = [torch.zeros_like(p) for p in params]
        ref2_params = [p.clone() for p in params]
        ref2_avgs = [torch.zeros_like(p) for p in params]
        ref2_sqs = [torch.zeros_like(p) for p in params]
        plan = build_plan(plan_params, grads, plan_avgs, plan_sqs)
        for step in (1, 2, 3):
            weights1 = [1 - beta1] * len(plan_params)
            beta2s = [beta2] * len(plan_sqs)
            step_sizes = [(lr / (1 - beta1**step)) * -1] * len(plan_params)
            bc2_sqrts = [(1 - beta2**step) ** 0.5] * len(plan_params)
            # Advance the plan and the reference from the same pre-state.
            run_plan(plan, plan_params, grads, plan_avgs, plan_sqs,
                     step_sizes, weights1, beta2s, [1 - beta2] * len(plan_sqs),
                     bc2_sqrts, [eps] * len(plan_sqs))
            torch._foreach_lerp_(ref2_avgs, grads, weights1)
            torch._foreach_mul_(ref2_sqs, beta2s)
            torch._foreach_addcmul_(ref2_sqs, grads, grads, value=1 - beta2)
            denom = torch._foreach_sqrt(ref2_sqs)
            torch._foreach_div_(denom, bc2_sqrts)
            torch._foreach_add_(denom, [eps] * len(denom))
            torch._foreach_addcdiv_(ref2_params, ref2_avgs, denom, step_sizes)
            torch.cuda.synchronize()
            for a, b in zip(plan_params + plan_avgs + plan_sqs,
                            ref2_params + ref2_avgs + ref2_sqs):
                if not torch.equal(a, b):
                    return False
        return True

    @torch.no_grad()
    def _triton_step(self, active: list[int]) -> bool:
        """Fused Adam update.

        The single-launch plan variant is tried first; if it is unavailable or
        fails at runtime the per-tensor fused kernel (verified bit-exact by the
        same probe) is used instead.  Returns False so the caller can fall
        back to the reference ``torch._foreach_*`` path.  The arithmetic is the
        same as the reference sequence, evaluated per element.
        """

        params, grads, avgs, sqs = [], [], [], []
        scalars: list[tuple[float, float, float, float, float, float]] = []
        for i in active:
            parameter = self._params[i]
            grad = parameter.grad
            if not parameter.is_contiguous() or not grad.is_contiguous():
                return False
            params.append(parameter)
            grads.append(grad)
            avgs.append(self._exp_avgs[i])
            sqs.append(self._exp_avg_sqs[i])
            t = float(self._steps[i]) + 1
            beta1 = self._beta1[i]
            beta2 = self._beta2[i]
            scalars.append(
                (
                    (self._groups[i]["lr"] / (1 - beta1**t)) * -1,
                    1 - beta1,
                    beta2,
                    1 - beta2,
                    (1 - beta2**t) ** 0.5,
                    self._eps[i],
                )
            )
        if self._plan_ok:
            try:
                if self._plan_step(params, grads, avgs, sqs, scalars):
                    for i in active:
                        self._steps[i] += 1
                    return True
            except Exception:  # noqa: BLE001 - optional fast path
                self._plan = None
                self._plan_ok = False
        from ftgspp.train.fused_adam import update as fused_update

        try:
            fused_update(params, grads, avgs, sqs, scalars)
        except Exception:  # noqa: BLE001 - optional fast path
            return False
        for i in active:
            self._steps[i] += 1
        return True

    @torch.no_grad()
    def _plan_step(
        self,
        params: list,
        grads: list,
        avgs: list,
        sqs: list,
        scalars: list[tuple[float, float, float, float, float, float]],
    ) -> bool:
        """One fused kernel launch for every tensor (see fused_adam.AdamPlan)."""
        from ftgspp.train.fused_adam import build_plan, run_plan

        key = (
            tuple(id(t) for t in params),
            tuple(id(t) for t in avgs),
            tuple(id(t) for t in sqs),
            tuple(t.numel() for t in params),
        )
        plan = getattr(self, "_plan", None)
        if plan is None or plan.key != key:
            plan = build_plan(params, grads, avgs, sqs)
            plan.key = key
            self._plan = plan
        run_plan(
            plan,
            params,
            grads,
            avgs,
            sqs,
            [s[0] for s in scalars],
            [s[1] for s in scalars],
            [s[2] for s in scalars],
            [s[3] for s in scalars],
            [s[4] for s in scalars],
            [s[5] for s in scalars],
        )
        return True

    @torch.no_grad()
    def step(self):
        self._rebuild()
        if self._fused_ok:
            active = [i for i, p in enumerate(self._params) if p.grad is not None]
            if not active:
                return
            self._fused_step(active)
            return
        if self._triton_ok:
            active = [i for i, p in enumerate(self._params) if p.grad is not None]
            if active and self._triton_step(active):
                return
        params, exp_avgs, exp_avg_sqs = [], [], []
        step_sizes, bc2_sqrts, beta1s, beta2s, epss = [], [], [], [], []
        for i, p in enumerate(self._params):
            if p.grad is None:
                continue
            self._steps[i] += 1
            t = float(self._steps[i])
            params.append(p)
            exp_avgs.append(self._exp_avgs[i])
            exp_avg_sqs.append(self._exp_avg_sqs[i])
            beta1s.append(self._beta1[i])
            beta2s.append(self._beta2[i])
            epss.append(self._eps[i])
            step_sizes.append((self._groups[i]["lr"] / (1 - self._beta1[i] ** t)) * -1)
            bc2_sqrts.append((1 - self._beta2[i] ** t) ** 0.5)
        if not params:
            return
        grads = [p.grad for p in params]
        weights1 = [1 - beta1 for beta1 in beta1s]
        weights2 = [1 - beta2 for beta2 in beta2s]
        torch._foreach_lerp_(exp_avgs, grads, weights1)
        torch._foreach_mul_(exp_avg_sqs, beta2s)
        if len(set(weights2)) == 1:
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=weights2[0])
        else:
            for sq, grad, weight in zip(exp_avg_sqs, grads, weights2):
                sq.addcmul_(grad, grad, value=weight)
        denom = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_div_(denom, bc2_sqrts)
        torch._foreach_add_(denom, epss)
        torch._foreach_addcdiv_(params, exp_avgs, denom, step_sizes)

    def zero_grad(self, set_to_none: bool = True):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=set_to_none)


class LRSchedulerCollection(dict[str, LRScheduler]):
    def step(self):
        for lr_scheduler in self.values():
            lr_scheduler.step()


class FunctionalLR(LRScheduler):
    fn: Callable[[float], float]
    total_steps: int
    multiplicative: bool

    def __init__(
        self,
        optimizer: Optimizer,
        fn: Callable[[float], float],
        total_steps: int,
        multiplicative: bool = True,
        last_epoch: int = -1,
    ):
        self.fn = fn
        self.total_steps = total_steps
        self.multiplicative = multiplicative
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        progress = self.last_epoch / self.total_steps
        return [
            self.fn(progress) * (base_lr if self.multiplicative else 1)
            for base_lr in self.base_lrs
        ]


class GammaDensityLR(LRScheduler):
    total_steps: int
    peak: float
    multiplicative: bool

    def __init__(
        self,
        optimizer: Optimizer,
        peak: float,
        total_steps: int,
        multiplicative: bool = True,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.peak = peak
        self.multiplicative = multiplicative
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        progress = self.last_epoch / self.total_steps / self.peak
        schedule = progress * math.exp(1 - progress)

        return [
            schedule * (base_lr if self.multiplicative else 1)
            for base_lr in self.base_lrs
        ]


class CosineLR(LRScheduler):
    total_steps: int
    saturation_step: int
    multiplicative: bool
    mode: Literal["decay", "rampup"]

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        total_steps: int,
        saturation_step: int,
        mode: Literal["decay", "rampup"],
        multiplicative: bool = True,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.saturation_step = saturation_step
        self.mode = mode
        self.multiplicative = multiplicative
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        sign = 1 if self.mode == "decay" else -1
        progress = self.last_epoch / self.saturation_step
        schedule = (1 + sign * math.cos(math.pi * clamp(progress, 0, 1))) / 2

        return [
            schedule * (base_lr if self.multiplicative else 1)
            for base_lr in self.base_lrs
        ]
