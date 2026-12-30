# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
class AccumulatedAdam:
    """Apply mean gradients over completed accumulation windows to named optimizers."""

    def __init__(self, optimizers, mode, sh_interval: int = 1, base_interval: int = 1):
        if mode not in {"baseline", "fastgs", "no_lpips", "sh16", "fast_sh16", "fast_schedule"}:
            raise ValueError(mode)
        self.optimizers = optimizers
        self.mode = mode
        self.sh_interval = int(sh_interval)
        self.base_interval = max(1, int(base_interval))
        self.window = dict.fromkeys(optimizers, 0)

    def interval(self, name, step):
        if self.mode == "fast_schedule":
            if step > 20000:
                return 64
            if step > 15000:
                return 32
        if name == "sh_n":
            if self.sh_interval > 1:
                return max(self.sh_interval, self.base_interval)
            if self.mode in {"sh16", "fast_sh16", "fast_schedule"}:
                return 16
        return self.base_interval

    def step(self, step, *, flush=False, radii=None, row_steps=None):
        from ftgspp.train.fast_kernels import FusedAdamOptimizer

        for name, optimizer in self.optimizers.items():
            self.window[name] += 1
            count = self.window[name]
            stage_end = self.mode == "fast_schedule" and step in {15000, 20000}
            if not (flush or stage_end or count >= self.interval(name, step)):
                continue
            if isinstance(optimizer, FusedAdamOptimizer):
                optimizer.step(
                    radii=radii,
                    row_steps=row_steps,
                    grad_scale=1.0 / count if count > 1 else 1.0,
                )
            else:
                if count > 1:
                    for group in optimizer.param_groups:
                        for parameter in group["params"]:
                            if parameter.grad is not None:
                                parameter.grad.div_(count)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.window[name] = 0
