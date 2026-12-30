# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fused Adam update.

``torch.optim.Adam`` expressed with ``torch._foreach_*`` kernels needs seven
full passes over every parameter, moment and gradient tensor.  The update is
elementwise, so one Triton kernel can read ``param``/``grad``/``exp_avg``/
``exp_avg_sq`` once and write the three updated tensors back: three quarters of
the DRAM traffic, which is what bounds the optimizer on this GPU.

The kernel reproduces the reference arithmetic bit for bit.  Every step of the
``torch._foreach_*`` sequence that contains a multiply followed by an add is
evaluated by the CUDA kernel as a *fused* multiply-add (nvcc contracts
``a * b + c`` into ``fma``), so the Triton kernel has to do the same:

* ``lerp``    -> ``fma(w1, grad - exp_avg, exp_avg)``
* ``mul``     -> ``exp_avg_sq * beta2``
* ``addcmul`` -> ``fma(w2, grad * grad, exp_avg_sq)``
* ``sqrt``    -> round-to-nearest square root
* ``div``     -> round-to-nearest IEEE division
* ``add``     -> ``+ eps``
* ``addcdiv`` -> ``fma(step_size, exp_avg / denom, param)``

All arithmetic is emitted through inline PTX (``*.rn.f32``) rather than
Triton's own operators or ``libdevice``: those are compiled with flush-to-zero
for subnormal inputs *and* results, while PyTorch's CUDA kernels keep
subnormals.  The difference is invisible for ordinary values but shows up for
the rare element whose Adam update lands in the subnormal range (for example a
parameter that starts at exactly zero and whose first update is smaller than
``FLT_MIN``): the fused kernel would store 0 where the reference stores the
subnormal, and the two training trajectories drift apart.  PTX ``*.rn.f32``
without the ``.ftz`` modifier is the IEEE round-to-nearest operation, so the
kernel matches the reference exactly, subnormals included.

``torch._foreach_div_`` with a scalar list performs an IEEE round-to-nearest
division (not a reciprocal multiply), and Triton's ``/`` lowers to the
approximate ``div.full.f32``, so the divisions are emitted as ``div.rn.f32``.
``tl.sqrt_rn`` flushes subnormal inputs, so the square root is emitted as
``sqrt.rn.f32``.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("n",))
def _adam_step_kernel(
    P,
    G,
    EA,
    SQ,
    n,
    step_size,
    w1,
    beta2,
    w2,
    bc2,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = tl.load(P + offs, mask=mask)
    g = tl.load(G + offs, mask=mask)
    ea = tl.load(EA + offs, mask=mask)
    sq = tl.load(SQ + offs, mask=mask)
    # exp_avg = exp_avg + w1 * (grad - exp_avg)
    diff = tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=f,f,f", [g, ea],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    ea = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [w1, diff, ea],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    # exp_avg_sq = exp_avg_sq * beta2 + w2 * grad * grad
    sqb = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [sq, beta2],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    gg = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [g, g],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    sq = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [w2, gg, sqb],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    # denom = sqrt(exp_avg_sq) / bias_correction2_sqrt + eps
    denom = tl.inline_asm_elementwise(
        "sqrt.rn.f32 $0, $1;", "=f,f", [sq],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    denom = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [denom, bc2],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    denom = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [denom, eps],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    # param = param + step_size * (exp_avg / denom)
    ratio = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [ea, denom],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    p = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [step_size, ratio, p],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(P + offs, p, mask=mask)
    tl.store(EA + offs, ea, mask=mask)
    tl.store(SQ + offs, sq, mask=mask)


def update(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    scalars,
    block: int = 1024,
):
    """Applies one Adam update in place.

``scalars`` holds one ``(step_size, w1, beta2, w2, bc2, eps)`` tuple per
    tensor.
    """
    for p, g, ea, sq, (step_size, w1, beta2, w2, bc2, eps) in zip(
        params, grads, exp_avgs, exp_avg_sqs, scalars
    ):
        n = p.numel()
        _adam_step_kernel[(triton.cdiv(n, block),)](
            p, g, ea, sq, n, step_size, w1, beta2, w2, bc2, eps, BLOCK=block
        )


# --------------------------------------------------------------------------
# Single-launch multi-tensor update
# --------------------------------------------------------------------------
#
# Launching one kernel per parameter costs ~25 us of launch latency per
# tensor (the optimizer touches ~50 tensors, i.e. more than half of the Adam
# phase).  The update below packs every tensor into one launch: a block map
# (rebuilt only when the parameter list changes, i.e. on relocation) tells
# each block which tensor it belongs to, and the per-tensor scalars are read
# from device memory so that they can be refreshed with one small host-to-device
# copy per step.  The arithmetic per element is identical to ``update``.


class AdamPlan:
    """Cached launch geometry for a fixed list of Adam tensors."""

    # The per-step scalars and base pointers are staged through pinned host
    # buffers copied with ``non_blocking=True`` (a blocking ``copy_`` would
    # synchronise the stream twice per step and serialise the CPU with the
    # GPU).  A small ring of such buffers plus one CUDA event per slot keeps a
    # slot from being rewritten while its previous copy is still in flight:
    # the CPU may run at most ``slots`` steps ahead of the GPU, which is far
    # more than the launch queue needs and far less than a race would require.
    SLOTS = 8

    def __init__(self, params, grads, exp_avgs, exp_avg_sqs, block: int = 1024):
        self.n = n = len(params)
        self.block = block
        device = params[0].device
        sizes = [p.numel() for p in params]
        blocks = [(s + block - 1) // block for s in sizes]
        self.grid = sum(blocks)
        bstart = [0]
        for b in blocks:
            bstart.append(bstart[-1] + b)
        index = torch.repeat_interleave(
            torch.arange(n, dtype=torch.int64), torch.tensor(blocks, dtype=torch.int64)
        )
        self.bt = index.to(device=device, dtype=torch.int32)
        self.bstart = torch.tensor(bstart[:-1], dtype=torch.int32, device=device)
        self.size = torch.tensor(sizes, dtype=torch.int32, device=device)
        # Host-side scalar bookkeeping (device-independent constants).
        self.beta1 = [0.0] * n
        self.beta2 = [0.0] * n
        self.eps = [0.0] * n
        self.scal = [
            torch.zeros(6 * n, dtype=torch.float32, pin_memory=True)
            for _ in range(self.SLOTS)
        ]
        self.ptrs = [
            torch.zeros(4 * n, dtype=torch.int64, pin_memory=True)
            for _ in range(self.SLOTS)
        ]
        self.events = [torch.cuda.Event() for _ in range(self.SLOTS)]
        self.slot = 0
        self.scal_dev = torch.zeros(6 * n, dtype=torch.float32, device=device)
        self.ptrs_dev = torch.zeros(4 * n, dtype=torch.int64, device=device)
        self.np_ptrs = [b.numpy() for b in self.ptrs]
        self.np_scal = [b.numpy() for b in self.scal]


def build_plan(params, grads, exp_avgs, exp_avg_sqs, block: int = 1024) -> AdamPlan:
    return AdamPlan(params, grads, exp_avgs, exp_avg_sqs, block)


def run_plan(
    plan: AdamPlan,
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    step_sizes,
    weights1,
    beta2s,
    weights2,
    bc2s,
    epss,
):
    """One fused launch for every tensor of ``plan`` (see ``AdamPlan``)."""
    n = plan.n
    slot = plan.slot
    plan.events[slot].synchronize()
    ptrs = plan.np_ptrs[slot]
    for k, tensor in enumerate(params):
        ptrs[k] = tensor.data_ptr()
    for k, tensor in enumerate(grads):
        ptrs[n + k] = tensor.data_ptr()
    for k, tensor in enumerate(exp_avgs):
        ptrs[2 * n + k] = tensor.data_ptr()
    for k, tensor in enumerate(exp_avg_sqs):
        ptrs[3 * n + k] = tensor.data_ptr()
    scal = plan.np_scal[slot]
    scal[0:n] = step_sizes
    scal[n:2 * n] = weights1
    scal[2 * n:3 * n] = beta2s
    scal[3 * n:4 * n] = weights2
    scal[4 * n:5 * n] = bc2s
    scal[5 * n:6 * n] = epss
    plan.ptrs_dev.copy_(plan.ptrs[slot], non_blocking=True)
    plan.scal_dev.copy_(plan.scal[slot], non_blocking=True)
    plan.events[slot].record()
    _adam_batched_kernel[(plan.grid,)](
        plan.ptrs_dev,
        plan.bt,
        plan.bstart,
        plan.size,
        plan.scal_dev,
        n,
        BLOCK=plan.block,
    )
    plan.slot = (slot + 1) % plan.SLOTS


@triton.jit(do_not_specialize=("ntensors",))
def _adam_batched_kernel(
    PTRS,
    BT,
    BSTART,
    SIZE,
    SCAL,
    ntensors,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = tl.load(BT + pid)
    first = tl.load(BSTART + i)
    size = tl.load(SIZE + i)
    p_ptr = tl.load(PTRS + i).to(tl.pointer_type(tl.float32))
    g_ptr = tl.load(PTRS + ntensors + i).to(tl.pointer_type(tl.float32))
    ea_ptr = tl.load(PTRS + 2 * ntensors + i).to(tl.pointer_type(tl.float32))
    sq_ptr = tl.load(PTRS + 3 * ntensors + i).to(tl.pointer_type(tl.float32))
    step_size = tl.load(SCAL + i)
    w1 = tl.load(SCAL + ntensors + i)
    beta2 = tl.load(SCAL + 2 * ntensors + i)
    w2 = tl.load(SCAL + 3 * ntensors + i)
    bc2 = tl.load(SCAL + 4 * ntensors + i)
    eps = tl.load(SCAL + 5 * ntensors + i)
    offs = (pid - first) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < size
    p = tl.load(p_ptr + offs, mask=mask)
    g = tl.load(g_ptr + offs, mask=mask)
    ea = tl.load(ea_ptr + offs, mask=mask)
    sq = tl.load(sq_ptr + offs, mask=mask)
    diff = tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=f,f,f", [g, ea],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    ea = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [w1, diff, ea],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    sqb = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [sq, beta2],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    gg = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [g, g],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    sq = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [w2, gg, sqb],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    denom = tl.inline_asm_elementwise(
        "sqrt.rn.f32 $0, $1;", "=f,f", [sq],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    denom = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [denom, bc2],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    denom = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [denom, eps],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    ratio = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [ea, denom],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    p = tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [step_size, ratio, p],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(ea_ptr + offs, ea, mask=mask)
    tl.store(sq_ptr + offs, sq, mask=mask)
