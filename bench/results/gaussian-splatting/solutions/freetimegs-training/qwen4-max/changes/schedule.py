# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
import math


class AccumulatedAdam:
    """Apply mean gradients over completed accumulation windows to named optimizers."""

    def __init__(self, optimizers, mode):
        if mode not in {"baseline", "fastgs", "no_lpips", "sh16", "fast_sh16", "fast_schedule", "accum4"}:
            raise ValueError(mode)
        self.optimizers = optimizers
        self.mode = mode
        self.window = dict.fromkeys(optimizers, 0)
        self.base_betas = {
            name: tuple(group["betas"] for group in opt.param_groups)
            for name, opt in optimizers.items()
        }

    def interval(self, name, step):
        if self.mode == "accum4":
            return 16 if name == "sh_n" else 4
        if self.mode == "fast_schedule":
            if step > 20000:
                return 64
            if step > 15000:
                return 32
        if name == "sh_n" and self.mode in {"sh16", "fast_sh16", "fast_schedule"}:
            return 16
        return 1

    def step(self, step, *, flush=False):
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
            if self.mode == "accum4":
                # Large-batch Adam scaling for the actual window length.  This
                # also keeps relocation flushes (which may be partial) correct.
                saved = []
                for group, (b1, b2) in zip(optimizer.param_groups, self.base_betas[name]):
                    saved.append((group["lr"], group["betas"]))
                    group["lr"] *= math.sqrt(count)
                    group["betas"] = (b1**count, b2**count)
                optimizer.step()
                for group, (lr, betas) in zip(optimizer.param_groups, saved):
                    group["lr"] = lr
                    group["betas"] = betas
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.window[name] = 0
