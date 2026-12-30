#pragma once

namespace {

struct TileBounds {
    int2 first;
    int2 end;
    float2 half_size;
    float2 extreme_shift;
    float discriminant;
    float threshold;
};

__device__ __forceinline__ TileBounds bound_tiles(
    float2 center, float4 conic, float threshold, dim3 grid)
{
    TileBounds box{};
    const float disc = conic.y * conic.y - conic.x * conic.z;
    if (!(disc < 0.0f && conic.x > 0.0f && conic.z > 0.0f && threshold >= 0.0f))
        return box;
    const float scale = __fdividef(-threshold, disc);
    const float dx = sqrtf(conic.z * scale);
    const float dy = sqrtf(conic.x * scale);
    box.half_size = {dx, dy};
    box.extreme_shift = {__fdividef(conic.y * dy, conic.x), __fdividef(conic.y * dx, conic.z)};
    box.first = {max(0, min(static_cast<int>(grid.x), __float2int_rz((center.x - dx) / BLOCK_X))),
                 max(0, min(static_cast<int>(grid.y), __float2int_rz((center.y - dy) / BLOCK_Y)))};
    box.end = {max(0, min(static_cast<int>(grid.x), __float2int_rz((center.x + dx) / BLOCK_X + 1.0f))),
               max(0, min(static_cast<int>(grid.y), __float2int_rz((center.y + dy) / BLOCK_Y + 1.0f)))};
    box.discriminant = disc;
    box.threshold = threshold;
    return box;
}

__device__ __forceinline__ float2 slice(float h, float v, float cross, float disc,
                                        float term, float inverse)
{
    const float root = sqrtf(fmaxf(0.0f, fmaf(disc * h, h, term)));
    const float mid = -cross * h;
    return {fmaf(mid - root, inverse, v), fmaf(mid + root, inverse, v)};
}

template <class Sink>
__device__ __forceinline__ void visit_tiles(
    float2 center, float4 conic, const TileBounds& box, dim3 grid, Sink& sink, bool horizontal = false)
{
    const int nx = box.end.x - box.first.x;
    const int ny = box.end.y - box.first.y;
    if (nx <= 0 || ny <= 0)
        return;

    const bool swap = horizontal || ny < nx;
    const int first_u = swap ? box.first.y : box.first.x;
    const int end_u = swap ? box.end.y : box.end.x;
    const int first_v = swap ? box.first.x : box.first.y;
    const int end_v = swap ? box.end.x : box.end.y;
    const int step_u = swap ? BLOCK_Y : BLOCK_X;
    const int step_v = swap ? BLOCK_X : BLOCK_Y;
    const float u = swap ? center.y : center.x;
    const float v = swap ? center.x : center.y;
    const float hu = swap ? box.half_size.y : box.half_size.x;
    const float hv = swap ? box.half_size.x : box.half_size.y;
    const float shift = swap ? box.extreme_shift.y : box.extreme_shift.x;

    if (end_u - first_u == 1 && u - hu >= first_u * step_u && u + hu < end_u * step_u) {
        sink.append(first_u, first_v, end_v, swap, grid.x);
        return;
    }

    const float coeff = swap ? conic.x : conic.z;
    const float term = box.threshold * coeff;
    const float inverse = __frcp_rn(coeff);
    const float min_u = u - hu, max_u = u + hu;
    float lower = first_u * step_u;
    float2 left = {v + hv, v - hv};
    if (min_u <= lower)
        left = slice(lower - u, v, conic.y, box.discriminant, term, inverse);

    for (int bin = first_u; bin < end_u; ++bin) {
        const float upper = lower + step_u;
        const float2 right = upper <= max_u
            ? slice(upper - u, v, conic.y, box.discriminant, term, inverse)
            : make_float2(v + hv, v - hv);
        const float min_at = u + shift, max_at = u - shift;
        const float min_v = lower <= min_at && min_at < upper ? v - hv : fminf(left.x, right.x);
        const float max_v = lower <= max_at && max_at < upper ? v + hv : fmaxf(left.y, right.y);
        const int lo = max(first_v, min(end_v, __float2int_rz(min_v / step_v)));
        const int hi = min(end_v, max(first_v, __float2int_rz(max_v / step_v + 1.0f)));
        if (hi > lo)
            sink.append(bin, lo, hi, swap, grid.x);
        left = right;
        lower = upper;
    }
}

constexpr unsigned kTileOriginBits = 15;
constexpr unsigned kTileOriginMask = (1u << kTileOriginBits) - 1;
constexpr unsigned kLargeTileFootprint = 1u << 31;

struct TileMask {
    int2 origin;
    unsigned bits = 0;

    __device__ __forceinline__ void append(int u, int lo, int hi, bool swap, int)
    {
        const int span = hi - lo;
        if (swap) {
            const int offset = 4 * (u - origin.y) + lo - origin.x;
            bits |= ((1u << span) - 1) << offset;
        } else {
            const int offset = 4 * (lo - origin.y) + u - origin.x;
            bits |= (0x1111u & ((1u << (4 * span)) - 1)) << offset;
        }
    }
};

struct TileRowCounter {
    unsigned count = 0;

    __device__ __forceinline__ void append(int, int lo, int hi, bool, int)
    {
        count += (hi + 1) / 2 - lo / 2;
    }
};

constexpr int kDepthBits = 18;

template <class Key>
__device__ __forceinline__ Key sort_key(unsigned tile, unsigned depth)
{
    if constexpr (sizeof(Key) == sizeof(unsigned)) {
        // The positive float encoding is monotone. Keep the exponent and
        // 13 mantissa bits over the supported depth interval.
        const unsigned compact = min((1u << kDepthBits) - 1, (depth - 0x3e000000u) >> 10);
        return (tile << kDepthBits) | compact;
    } else {
        return (static_cast<Key>(tile) << 32) | depth;
    }
}

// A sort entry represents two horizontally adjacent tiles. The high bits
// specify which of the two original footprints contains the Gaussian.
constexpr unsigned kMembershipShift = 30;
constexpr unsigned kGaussianIndexMask = (1u << kMembershipShift) - 1;

template <class Key>
struct MacroTileWriter {
    Key* keys;
    unsigned* indices;
    unsigned id;
    unsigned offset;
    unsigned depth;

    __device__ __forceinline__ void write(unsigned macro, unsigned mask)
    {
        keys[offset] = sort_key<Key>(macro, depth);
        indices[offset] = id | (mask << kMembershipShift);
        ++offset;
    }

    __device__ __forceinline__ void append(int y, int lo, int hi, bool, int grid_x)
    {
        const unsigned macro_x = (grid_x + 1) / 2;
        for (int x = lo / 2; x < (hi + 1) / 2; ++x) {
            const unsigned mask = static_cast<unsigned>(2 * x >= lo)
                                | (static_cast<unsigned>(2 * x + 1 < hi) << 1);
            write(y * macro_x + x, mask);
        }
    }
};

}  // namespace
