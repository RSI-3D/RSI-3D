#pragma once

#include "auxiliary.h"

namespace {

struct CameraMatrix {
    const float* data;
    int row_stride;
    int col_stride;

    __device__ __forceinline__ float operator[](int index) const
    {
        return data[(index >> 2) * row_stride + (index & 3) * col_stride];
    }
};

__device__ __forceinline__ float transform_coordinate(float3 p, CameraMatrix matrix, int row)
{
    return matrix[row] * p.x + matrix[row + 4] * p.y
         + matrix[row + 8] * p.z + matrix[row + 12];
}

__device__ __forceinline__ float dot(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 operator*(float a, float3 b)
{
    return {a * b.x, a * b.y, a * b.z};
}

__device__ __forceinline__ float3 operator+(float3 a, float3 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ __forceinline__ void compute_covariance(float3 scale, float modifier, float4 q, float* cov)
{
    const float sx = scale.x * modifier, sy = scale.y * modifier, sz = scale.z * modifier;
    const float r = q.x, x = q.y, y = q.z, z = q.w;
    const float3 a = {sx * (1.f - 2.f * (y * y + z * z)),
                      sy * (2.f * (x * y - r * z)), sz * (2.f * (x * z + r * y))};
    const float3 b = {sx * (2.f * (x * y + r * z)),
                      sy * (1.f - 2.f * (x * x + z * z)), sz * (2.f * (y * z - r * x))};
    const float3 c = {sx * (2.f * (x * z - r * y)), sy * (2.f * (y * z + r * x)),
                      sz * (1.f - 2.f * (x * x + y * y))};
    cov[0] = dot(a, a);
    cov[1] = dot(a, b);
    cov[2] = dot(a, c);
    cov[3] = dot(b, b);
    cov[4] = dot(b, c);
    cov[5] = dot(c, c);
}

__device__ __forceinline__ float3 project_covariance(
    float3 p, float focal_x, float focal_y, float tan_x, float tan_y,
    const float* cov, CameraMatrix view)
{
    const float lim_x = 1.3f * tan_x, lim_y = 1.3f * tan_y;
    const float rcp_z = 1.0f / p.z;
    const float tx = fminf(lim_x, fmaxf(-lim_x, p.x * rcp_z));
    const float ty = fminf(lim_y, fmaxf(-lim_y, p.y * rcp_z));
    const float jx = focal_x * rcp_z, jy = focal_y * rcp_z;
    const float jxz = -jx * tx, jyz = -jy * ty;
    const float3 vx = {view[0], view[4], view[8]};
    const float3 vy = {view[1], view[5], view[9]};
    const float3 vz = {view[2], view[6], view[10]};
    const float3 a = jx * vx + jxz * vz;
    const float3 b = jy * vy + jyz * vz;
    const float3 c0 = {cov[0], cov[1], cov[2]};
    const float3 c1 = {cov[1], cov[3], cov[4]};
    const float3 c2 = {cov[2], cov[4], cov[5]};
    const float3 ca = {dot(c0, a), dot(c1, a), dot(c2, a)};
    const float3 cb = {dot(c0, b), dot(c1, b), dot(c2, b)};
    return {dot(a, ca) + 0.3f, dot(b, ca), dot(b, cb) + 0.3f};
}

__device__ __forceinline__ float3 read_color(const ushort4* packed, int k)
{
    const ushort4 raw = packed[k * 32];
    return {__half2float(__ushort_as_half(raw.x)), __half2float(__ushort_as_half(raw.y)),
            __half2float(__ushort_as_half(raw.z))};
}

__device__ __forceinline__ float3 compute_color(int i, int degree, int coefficients,
                                                float3 pos, const float* camera, int camera_stride,
                                                const ushort4* packed)
{
    const ushort4* sh = packed + (i >> 5) * (coefficients + 1) * 32 + (i & 31);
    float3 result = SH_C0 * read_color(sh, 0);
    if (degree > 0) {
        float3 dir = {pos.x - camera[0], pos.y - camera[camera_stride], pos.z - camera[2 * camera_stride]};
        dir = rsqrtf(dot(dir, dir)) * dir;
        const float x = dir.x, y = dir.y, z = dir.z;
        result = result + (-SH_C1 * y) * read_color(sh, 1) + (SH_C1 * z) * read_color(sh, 2) + (-SH_C1 * x) * read_color(sh, 3);
        if (degree > 1) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                (SH_C2[0] * xy) * read_color(sh, 4) +
                (SH_C2[1] * yz) * read_color(sh, 5) +
                (SH_C2[2] * (2.0f * zz - xx - yy)) * read_color(sh, 6) +
                (SH_C2[3] * xz) * read_color(sh, 7) +
                (SH_C2[4] * (xx - yy)) * read_color(sh, 8);
            if (degree > 2) {
                result = result +
                    (SH_C3[0] * y * (3.0f * xx - yy)) * read_color(sh, 9) +
                    (SH_C3[1] * xy * z) * read_color(sh, 10) +
                    (SH_C3[2] * y * (4.0f * zz - xx - yy)) * read_color(sh, 11) +
                    (SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * read_color(sh, 12) +
                    (SH_C3[4] * x * (4.0f * zz - xx - yy)) * read_color(sh, 13) +
                    (SH_C3[5] * z * (xx - yy)) * read_color(sh, 14) +
                    (SH_C3[6] * x * (xx - 3.0f * yy)) * read_color(sh, 15);
            }
        }
    }
    return {fmaxf(0.0f, result.x + 0.5f),
            fmaxf(0.0f, result.y + 0.5f),
            fmaxf(0.0f, result.z + 0.5f)};
}

}  // namespace
