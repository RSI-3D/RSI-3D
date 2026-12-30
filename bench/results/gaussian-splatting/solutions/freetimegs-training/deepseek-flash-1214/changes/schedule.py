# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
from ftgspp.train.optim import SparseAdam


class AccumulatedAdam:
    """Apply mean gradients over completed accumulation windows to named optimizers."""

    def __init__(self, optimizers, mode, sparse_warmup=0):
        if mode not in {"baseline", "fastgs", "no_lpips", "sh16", "fast_sh16", "fast_schedule"}:
            raise ValueError(mode)
        self.optimizers = optimizers
        self.mode = mode
        self.sparse_warmup = sparse_warmup
        self.window = dict.fromkeys(optimizers, 0)
        self.update_steps = dict.fromkeys(optimizers, 0)
        self.pending_visibility = {}

    def interval(self, name, step):
        if self.mode == "fast_schedule":
            if step > 20000:
                return 64
            if step > 15000:
                return 32
        if name == "sh_n" and self.mode in {"sh16", "fast_sh16", "fast_schedule"}:
            return 16
        return 1

    def step(
        self,
        step,
        *,
        flush=False,
        visibility=None,
        n_gaussians=None,
        all_visibility=None,
    ):
        for name, optimizer in self.optimizers.items():
            self.window[name] += 1
            count = self.window[name]
            stage_end = self.mode == "fast_schedule" and step in {15000, 20000}
            interval = self.interval(name, step)
            dense_warmup = (
                isinstance(optimizer, SparseAdam)
                and step <= self.sparse_warmup
            )
            if (
                isinstance(optimizer, SparseAdam)
                and visibility is not None
                and not dense_warmup
            ):
                if interval > 1:
                    previous = self.pending_visibility.get(name)
                    self.pending_visibility[name] = (
                        visibility if previous is None
                        else previous.logical_or_(visibility)
                    )
            if not (flush or stage_end or count >= interval):
                continue
            if count > 1:
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        if parameter.grad is not None:
                            parameter.grad.div_(count)
            self.update_steps[name] += 1
            if dense_warmup:
                optimizer.step()
            elif isinstance(optimizer, SparseAdam) and visibility is not None:
                param_visibility = (
                    all_visibility
                    if name in {"opacities", "scales", "marginal_gates"}
                    and all_visibility is not None
                    else self.pending_visibility.get(name, visibility)
                )
                optimizer.sparse_step(
                    param_visibility,
                    n_gaussians,
                    self.update_steps[name],
                )
                self.pending_visibility.pop(name, None)
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.window[name] = 0
