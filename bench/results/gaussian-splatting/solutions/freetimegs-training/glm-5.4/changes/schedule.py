# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
from ftgspp.train.optim import ForeachAdamStepper


class AccumulatedAdam:
    """Apply mean gradients over completed accumulation windows to named optimizers."""

    def __init__(self, optimizers, mode):
        if mode not in {"baseline", "fastgs", "no_lpips", "sh16", "fast_sh16", "fast_schedule"}:
            raise ValueError(mode)
        self.optimizers = optimizers
        self.mode = mode
        self.window = dict.fromkeys(optimizers, 0)
        # When no accumulation windows are used, every optimizer applies the
        # plain Adam update each step, so all of them can share one
        # multi-tensor pass (identical arithmetic, fewer launches).
        self.stepper = (
            ForeachAdamStepper(optimizers)
            if mode in {"baseline", "fastgs", "no_lpips"}
            else None
        )

    def interval(self, name, step):
        if self.mode == "fast_schedule":
            if step > 20000:
                return 64
            if step > 15000:
                return 32
        if name == "sh_n" and self.mode in {"sh16", "fast_sh16", "fast_schedule"}:
            return 16
        return 1

    def step(self, step, *, flush=False):
        if self.stepper is not None:
            self.stepper.step()
            self.stepper.zero_grad(set_to_none=True)
            return
        for name, optimizer in self.optimizers.items():
            self.window[name] += 1
            count = self.window[name]
            stage_end = self.mode == "fast_schedule" and step in {15000, 20000}
            if not (flush or stage_end or count >= self.interval(name, step)):
                continue
            if count > 1:
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        if parameter.grad is not None:
                            parameter.grad.div_(count)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.window[name] = 0
