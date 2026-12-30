import torch
from torch.optim.adam import Adam


class FastAdam(Adam):
    """Adam that updates every parameter of every group in one fused foreach
    pass instead of one pass per param group.

    All groups of this optimizer are always stepped together (FastGS only ever
    calls ``optimizer.step()`` for the whole optimizer), so they share the same
    step count / bias corrections; only the per-tensor learning rate differs,
    which the foreach ops support through a list of scalars.  The arithmetic per
    element is identical to ``torch.optim.Adam``'s multi-tensor path.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        params, grads, exp_avgs, exp_avg_sqs, steps, lrs = [], [], [], [], [], []
        beta1 = beta2 = eps = None
        for group in self.param_groups:
            if group.get("weight_decay", 0.0) != 0.0 or group.get("amsgrad", False) or group.get("maximize", False):
                return super().step(closure)
            if beta1 is None:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
            elif group["betas"] != (beta1, beta2) or group["eps"] != eps:
                return super().step(closure)
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                params.append(p)
                grads.append(p.grad)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                steps.append(state["step"])
                lrs.append(lr)

        if not params:
            return loss

        torch._foreach_add_(steps, 1)
        step = steps[0].item()
        bias_correction1 = 1 - beta1 ** step
        bias_correction2_sqrt = (1 - beta2 ** step) ** 0.5
        step_size = [-(lr / bias_correction1) for lr in lrs]

        torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1 - beta2)
        exp_avg_sq_sqrt = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_div_(exp_avg_sq_sqrt, bias_correction2_sqrt)
        torch._foreach_add_(exp_avg_sq_sqrt, eps)
        torch._foreach_addcdiv_(params, exp_avgs, exp_avg_sq_sqrt, step_size)
        return loss
