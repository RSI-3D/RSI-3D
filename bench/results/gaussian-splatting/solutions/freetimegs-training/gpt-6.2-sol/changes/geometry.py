# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fused activation and regularization of explicit linear Gaussian motion."""

import math

import torch
import triton
from triton import language as tl


@triton.jit
def _time_factors(time, duration, gate_logit, frame_time, MaxDuration: tl.constexpr):
    dt = frame_time - time
    gate = tl.sigmoid(20.0 * gate_logit)
    if MaxDuration > 0:
        duration_fraction = tl.sigmoid(duration)
        width = (MaxDuration / 6.0) * duration_fraction
        width_gradient = 1.0 - duration_fraction
    else:
        width = tl.exp(duration)
        width_gradient = 1.0
    fraction = dt / width
    bell = tl.exp(-0.5 * fraction * fraction)
    return dt, gate, width, width_gradient, fraction, bell


@triton.jit
def _activate(
    means, scales, quats, opacities, times, durations, velocities, gates, frame,
    position, radii, rotation, alpha, reduction, 
    Count: tl.constexpr, MaxDuration: tl.constexpr, 
    OpacityWeight: tl.constexpr, ScaleWeight: tl.constexpr, GateWeight: tl.constexpr,
    Block: tl.constexpr,
):
    block_index = tl.program_id(0)
    row = block_index * Block + tl.arange(0, Block)
    component = tl.arange(0, 4)
    valid = row < Count
    valid_xyz = valid[:, None] & (component[None, :] < 3)
    xyz = 3 * row[:, None] + component[None, :]
    quaternion = 4 * row[:, None] + component[None, :]

    t = tl.load(frame)
    time = tl.load(times + row, valid, 0.0)
    duration = tl.load(durations + row, valid, 0.0)
    gate_logit = tl.load(gates + row, valid, 0.0)
    opacity_logit = tl.load(opacities + row, valid, 0.0)
    dt, gate, _, _, _, bell = _time_factors(time, duration, gate_logit, t, MaxDuration)
    temporal_opacity = gate + (1.0 - gate) * bell
    opacity = tl.sigmoid(opacity_logit) * temporal_opacity
    xyz_at_t = tl.load(means + xyz, valid_xyz, 0.0) + dt[:, None] * tl.load(
        velocities + xyz, valid_xyz, 0.0
    )
    scale = tl.exp(tl.load(scales + xyz, valid_xyz, 0.0))
    q = tl.load(quats + quaternion, valid[:, None], 0.0)
    norm = tl.sqrt(tl.sum(q * q, axis=1))
    q = q / tl.maximum(norm[:, None], 1e-12)

    tl.store(position + xyz, xyz_at_t, valid_xyz)
    tl.store(radii + xyz, scale, valid_xyz)
    tl.store(rotation + quaternion, q, valid[:, None])
    tl.store(alpha + row, opacity, valid)
    per_point = (OpacityWeight / Count) * opacity + (GateWeight / Count) * (1.0 - gate)
    per_scale = tl.sum(tl.where(valid_xyz, scale, 0.0), axis=1) * (ScaleWeight / (3 * Count))
    total = tl.sum(tl.where(valid, per_point, 0.0) + per_scale, axis=0)
    tl.store(reduction + block_index, total)


@triton.jit
def _activate_backward(
    quats, opacities, times, durations, velocities, gates, frame,
    radii, rotation, g_position, g_radii, g_rotation, g_alpha, g_regularizer,
    g_means, g_scales, g_quats, g_opacities, g_times, g_durations, g_velocities, g_gates,
    Count: tl.constexpr, MaxDuration: tl.constexpr, 
    OpacityWeight: tl.constexpr, ScaleWeight: tl.constexpr, GateWeight: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0) * Block + tl.arange(0, Block)
    component = tl.arange(0, 4)
    valid = row < Count
    valid_xyz = valid[:, None] & (component[None, :] < 3)
    xyz = 3 * row[:, None] + component[None, :]
    quaternion = 4 * row[:, None] + component[None, :]

    t = tl.load(frame)
    time = tl.load(times + row, valid, 0.0)
    duration = tl.load(durations + row, valid, 0.0)
    gate_logit = tl.load(gates + row, valid, 0.0)
    opacity = tl.sigmoid(tl.load(opacities + row, valid, 0.0))
    dt, gate, width, width_gradient, fraction, bell = _time_factors(
        time, duration, gate_logit, t, MaxDuration
    )
    temporal_opacity = gate + (1.0 - gate) * bell
    reg = tl.load(g_regularizer)
    alpha_gradient = tl.load(g_alpha + row, valid, 0.0)
    temporal_gradient = alpha_gradient * opacity
    opacity_gradient = (alpha_gradient + reg * (OpacityWeight / Count)) * temporal_opacity
    gate_gradient = temporal_gradient * (1.0 - bell) - reg * (GateWeight / Count)
    bell_gradient = temporal_gradient * (1.0 - gate)
    # Beyond this range the FP32 bell and its derivative are zero.
    fraction = tl.where(bell == 0, 0.0, fraction)
    fraction_gradient = -bell_gradient * bell * fraction
    duration_gradient = -fraction_gradient * fraction * width_gradient

    position_gradient = tl.load(g_position + xyz, valid_xyz, 0.0)
    velocity = tl.load(velocities + xyz, valid_xyz, 0.0)
    motion_gradient = tl.sum(position_gradient * velocity, axis=1)
    time_gradient = -(motion_gradient + tl.where(bell == 0, 0.0, fraction_gradient / width))

    radius = tl.load(radii + xyz, valid_xyz, 0.0)
    scale_gradient = (tl.load(g_radii + xyz, valid_xyz, 0.0) + reg * (ScaleWeight / (3 * Count))) * radius
    q = tl.load(quats + quaternion, valid[:, None], 0.0)
    unit_q = tl.load(rotation + quaternion, valid[:, None], 0.0)
    normalized_gradient = tl.load(g_rotation + quaternion, valid[:, None], 0.0)
    norm = tl.sqrt(tl.sum(q * q, axis=1))
    radial_gradient = tl.sum(unit_q * normalized_gradient, axis=1)
    quat_gradient = (
        normalized_gradient - unit_q * tl.where(norm > 1e-12, radial_gradient, 0.0)[:, None]
    ) / tl.maximum(norm[:, None], 1e-12)

    tl.store(g_means + xyz, position_gradient, valid_xyz)
    tl.store(g_scales + xyz, scale_gradient, valid_xyz)
    tl.store(g_quats + quaternion, quat_gradient, valid[:, None])
    tl.store(g_opacities + row, opacity_gradient * opacity * (1.0 - opacity), valid)
    tl.store(g_times + row, time_gradient, valid)
    tl.store(g_durations + row, duration_gradient, valid)
    tl.store(g_velocities + xyz, position_gradient * dt[:, None], valid_xyz)
    tl.store(g_gates + row, gate_gradient * (20.0 * gate) * (1.0 - gate), valid)


class _ExplicitMotion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, scales, quats, opacities, times, durations, velocities,
                gates, t, max_duration, opacity_weight, scale_weight, gate_weight):
        position = torch.empty_like(means)
        radii = torch.empty_like(scales)
        rotation = torch.empty_like(quats)
        alpha = torch.empty_like(opacities)
        block = 128
        count = len(means)
        grid = (triton.cdiv(count, block),)
        partial = torch.empty(grid, device=means.device, dtype=means.dtype)
        constants = (count, max_duration, opacity_weight, scale_weight, gate_weight, block)
        _activate[grid](
            means, scales, quats, opacities, times, durations, velocities, gates, t,
            position, radii, rotation, alpha, partial, *constants, enable_fp_fusion=False,
        )
        ctx.save_for_backward(quats, opacities, times, durations, velocities, gates, t, radii, rotation)
        ctx.launch = grid, constants
        return position, radii, rotation, alpha, partial.sum()

    @staticmethod
    def backward(ctx, position, radii, rotation, alpha, regularizer):
        saved = ctx.saved_tensors
        grid, constants = ctx.launch
        quats, opacities, times, durations, velocities, gates, _, _, _ = saved
        outputs = tuple(
            torch.empty_like(value)
            for value in (velocities, velocities, quats, opacities, times, durations, velocities, gates)
        )
        _activate_backward[grid](
            *saved, position, radii, rotation, alpha, regularizer, *outputs, *constants,
            enable_fp_fusion=False,
        )
        return (*outputs, None, None, None, None, None)


def activate(gs, time, loss_weights):
    max_duration = 0.0 if math.isinf(gs.max_duration) else gs.max_duration
    return _ExplicitMotion.apply(
        gs.means, gs.scales, gs.quats, gs.opacities, gs.times, gs.durations,
        gs.velocity_model, gs.marginal_gates, time, max_duration,
        loss_weights["reg_opacity"], loss_weights["reg_scale"], loss_weights["gate"],
    )
