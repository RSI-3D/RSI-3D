// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Densify phase B: SPLIT replaces slot i with child-1 and appends child-2 (symmetric major-axis split);
// CLONE appends an exact copy. Children get zeroed Adam state so clone twins don't take identical steps.

#include "../common/types.slang"
#include "../common/math.slang"
#include "sh_carry.slang"

static const uint ACTION_KEEP  = 0;
static const uint ACTION_SPLIT = 1;
static const uint ACTION_CLONE = 2;
static const uint ACTION_PRUNE = 3;

// Make the two children cover the major axis of the parent symmetrically.
// Longitudinal variance is approximately conserved. A small transverse
// reduction keeps the total projected area close to that of the parent.
Gaussian3D _child_for_split(Gaussian3D parent, uint seed)
{
    float3 s = exp(parent.log_scale);
    float3 axis = s.x >= max(s.y, s.z) ? float3(1, 0, 0)
                : (s.y >= s.z ? float3(0, 1, 0) : float3(0, 0, 1));
    float sign_offset = (seed & 1u) == 0u ? -0.80 : 0.80;
    Gaussian3D child = parent;
    child.mean += mul(matrixFromQuaternion(parent.rot_quat), s * axis * sign_offset);
    child.log_scale += log(0.765 - 0.205 * axis);
    return child;
}

// Zero-init cast, so new AdamState fields need no edit here.
AdamState _zero_adam()
{
    return (AdamState)0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splitAndClone(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> growth_offsets,
    RWStructuredBuffer<uint> action,
    // Pre-dispatch count snapshot (snapshotCount), so bumping the counter can't race the bounds check.
    StructuredBuffer<uint> pre_count_buf,
    uniform uint max_splats)
{
    uint i = dtid.x;
    uint pre_count = pre_count_buf[0];
    if (i >= pre_count) return;

    uint a = action[i];
    if (a == ACTION_KEEP || a == ACTION_PRUNE) return;

    Gaussian3D parent = gaussians[i];
    AdamState parent_adam = adam_state[i];

    if (a == ACTION_SPLIT)
    {
        Gaussian3D c1 = _child_for_split(parent, i * 2u);
        Gaussian3D c2 = _child_for_split(parent, i * 2u + 1u);

        uint tail = pre_count + growth_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = c2;
        adam_state[tail] = _zero_adam();
        gaussians[i] = c1;
        adam_state[i] = _zero_adam();
    }
    else if (a == ACTION_CLONE)
    {
        Gaussian3D clone = parent;

        uint tail = pre_count + growth_offsets[i];
        if (tail < max_splats)
        {
            gaussians[tail] = clone;
            adam_state[tail] = _zero_adam();
        }
    }
}

// splitAndClone plus the SH rest carry; must replace it, not run alongside (same atomic append).
[shader("compute")]
[numthreads(256, 1, 1)]
void splitAndCloneSH(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> growth_offsets,
    RWStructuredBuffer<uint> action,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint i = dtid.x;
    uint pre_count = pre_count_buf[0];
    if (i >= pre_count) return;

    uint a = action[i];
    if (a == ACTION_KEEP || a == ACTION_PRUNE) return;

    Gaussian3D parent = gaussians[i];

    if (a == ACTION_SPLIT)
    {
        Gaussian3D c1 = _child_for_split(parent, i * 2u);
        Gaussian3D c2 = _child_for_split(parent, i * 2u + 1u);

        uint tail = pre_count + growth_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = c2;
        adam_state[tail] = _zero_adam();
        shInheritRest(tail, i, rest_floats, max_splats, features_rest, adam_rest);
        // Child-1 overwrites the parent slot: keep its features_rest, fresh Adam.
        gaussians[i] = c1;
        adam_state[i] = _zero_adam();
        shZeroRestAdam(i, rest_floats, max_splats, adam_rest);
    }
    else if (a == ACTION_CLONE)
    {
        Gaussian3D clone = parent;

        uint tail = pre_count + growth_offsets[i];
        if (tail < max_splats)
        {
            gaussians[tail] = clone;
            adam_state[tail] = _zero_adam();
            shInheritRest(tail, i, rest_floats, max_splats, features_rest, adam_rest);
        }
    }
}
