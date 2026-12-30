#pragma once

#include <cuda_runtime.h>

namespace raster_math {

struct vec2 {
    float x, y;
};

struct vec3 {
    float x, y, z;

    vec3() = default;
    __host__ __device__ vec3(float x, float y, float z) : x(x), y(y), z(z) {}

    __device__ float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    __device__ const float& operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }

    __device__ vec3& operator+=(vec3 rhs)
    {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }

    __device__ vec3& operator+=(float bias)
    {
        return *this += vec3(bias, bias, bias);
    }

    __device__ vec3& operator*=(float scale)
    {
        x *= scale;
        y *= scale;
        z *= scale;
        return *this;
    }
};

struct vec4 {
    float x, y, z, w;
};

static_assert(sizeof(vec3) == 3 * sizeof(float));
static_assert(sizeof(vec4) == 4 * sizeof(float));

__device__ inline vec3 operator+(vec3 a, vec3 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ inline vec3 operator-(vec3 a, vec3 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ inline vec3 operator*(float a, vec3 b)
{
    return {a * b.x, a * b.y, a * b.z};
}

__device__ inline vec3 operator*(vec3 a, float b)
{
    return {a.x * b, a.y * b, a.z * b};
}

__device__ inline vec3 operator/(vec3 a, float b)
{
    return {a.x / b, a.y / b, a.z / b};
}

__device__ inline float dot(vec3 a, vec3 b)
{
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

__device__ inline float length(vec3 a)
{
    return sqrtf(dot(a, a));
}

__device__ inline vec3 max(vec3 a, float b)
{
    return {a.x < b ? b : a.x, a.y < b ? b : a.y, a.z < b ? b : a.z};
}

struct mat3 {
    vec3 columns[3];

    __device__ explicit mat3(float diagonal)
        : columns{{diagonal, 0, 0}, {0, diagonal, 0}, {0, 0, diagonal}} {}
    __device__ mat3(vec3 a, vec3 b, vec3 c) : columns{a, b, c} {}
    __device__ mat3(float a0, float a1, float a2, float b0, float b1, float b2,
                    float c0, float c1, float c2)
        : columns{{a0, a1, a2}, {b0, b1, b2}, {c0, c1, c2}} {}

    __device__ vec3& operator[](int i) { return columns[i]; }
    __device__ const vec3& operator[](int i) const { return columns[i]; }
};

__device__ inline vec3 multiply_column(const mat3& a, vec3 column)
{
    return (a[0] * column.x + a[1] * column.y) + a[2] * column.z;
}

__device__ inline mat3 operator*(const mat3& a, const mat3& b)
{
    return {multiply_column(a, b[0]), multiply_column(a, b[1]), multiply_column(a, b[2])};
}

__device__ inline mat3 operator*(float a, const mat3& b)
{
    return {a * b[0], a * b[1], a * b[2]};
}

__device__ inline mat3 transpose(const mat3& a)
{
    return {a[0].x, a[1].x, a[2].x, a[0].y, a[1].y, a[2].y, a[0].z, a[1].z, a[2].z};
}

} // namespace raster_math
