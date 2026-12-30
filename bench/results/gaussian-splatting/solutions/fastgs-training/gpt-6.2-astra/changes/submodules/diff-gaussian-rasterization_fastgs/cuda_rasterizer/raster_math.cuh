#pragma once
#include <cuda_runtime.h>

// Column-major vectors and matrices used in projection and its adjoint.
namespace fitmath {
struct vec2 { float x, y; };

struct vec3 {
    float x, y, z;
    __device__ vec3() = default;
    __device__ vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    __device__ float& operator[](int i) { return (&x)[i]; }
    __device__ float operator[](int i) const { return (&x)[i]; }
    __device__ vec3& operator+=(vec3 b) { x += b.x; y += b.y; z += b.z; return *this; }
    __device__ vec3& operator+=(float b) { x += b; y += b; z += b; return *this; }
    __device__ vec3& operator*=(vec3 b) { x *= b.x; y *= b.y; z *= b.z; return *this; }
    __device__ vec3& operator*=(float b) { x *= b; y *= b; z *= b; return *this; }
};
__device__ inline vec3 operator+(vec3 a, vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ inline vec3 operator-(vec3 a, vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ inline vec3 operator*(float s, vec3 a) { return {s*a.x,s*a.y,s*a.z}; }
__device__ inline vec3 operator*(vec3 a, float s) { return s*a; }
__device__ inline vec3 operator/(vec3 a, float s) { return {a.x/s,a.y/s,a.z/s}; }
__device__ inline float dot(vec3 a, vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ inline float length(vec3 a) { return sqrtf(dot(a,a)); }
__device__ inline vec3 max(vec3 a, float b) { return {fmaxf(a.x,b),fmaxf(a.y,b),fmaxf(a.z,b)}; }

struct vec4 { float x,y,z,w; };
__device__ inline vec4 operator-(vec4 a, vec4 b) { return {a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; }
__device__ inline vec4 operator*(vec4 a, float s) { return {s*a.x,s*a.y,s*a.z,s*a.w}; }
__device__ inline float dot(vec4 a, vec4 b) { return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }

struct mat3 {
    vec3 col[3];
    __device__ mat3(float d) : col{{d,0,0},{0,d,0},{0,0,d}} {}
    __device__ mat3(vec3 a, vec3 b, vec3 c) : col{a,b,c} {}
    __device__ mat3(float a,float b,float c,float d,float e,float f,float g,float h,float i)
        : col{{a,b,c},{d,e,f},{g,h,i}} {}
    __device__ vec3& operator[](int i) { return col[i]; }
    __device__ const vec3& operator[](int i) const { return col[i]; }
};
__device__ inline mat3 transpose(const mat3& a) {
    return {a[0].x,a[1].x,a[2].x,a[0].y,a[1].y,a[2].y,a[0].z,a[1].z,a[2].z};
}
__device__ inline vec3 operator*(const mat3& a, vec3 b) { return b.x*a[0]+b.y*a[1]+b.z*a[2]; }
__device__ inline mat3 operator*(const mat3& a, const mat3& b) { return {a*b[0],a*b[1],a*b[2]}; }
__device__ inline mat3 operator*(float s, const mat3& m) { return {s*m[0],s*m[1],s*m[2]}; }
}
