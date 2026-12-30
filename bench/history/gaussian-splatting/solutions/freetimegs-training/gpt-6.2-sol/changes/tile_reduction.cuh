// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
// Keep the floating-point summation order for each Gaussian and field.
constexpr int kSmallTileRange = 8;

template <int Channels>
__global__ void sumShortTileRanges(
    int count, const uint32_t* offsets, const float* partials,
    float4* means, float4* conics, float* opacity, float* color,
    uint32_t* long_rows, uint32_t* long_count
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) {
        return;
    }
    const uint32_t begin = row ? offsets[row - 1] : 0;
    const uint32_t end = offsets[row];
    if (end - begin > kSmallTileRange) {
        long_rows[atomicAdd(long_count, 1)] = row;
        return;
    }
    float sum[8 + Channels] = {};
    for (uint32_t entry = begin; entry < end; ++entry) {
        const float* contribution = partials + size_t(entry) * (8 + Channels);
        #pragma unroll
        for (int field = 0; field < 8 + Channels; ++field) {
            sum[field] += contribution[field];
        }
    }
    means[row] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    conics[row] = make_float4(sum[4], sum[5], 0.0f, sum[6]);
    opacity[row] = sum[7];
    for (int channel = 0; channel < Channels; ++channel) {
        color[Channels * row + channel] = sum[8 + channel];
    }
}

template <int Channels>
__global__ void sumLongTileRanges(
    const uint32_t* offsets, const float* partials, float4* means, float4* conics,
    float* opacity, float* color, const uint32_t* long_rows, const uint32_t* long_count
) {
    static_assert(8 + Channels <= 16);
    const unsigned field = threadIdx.x % 16;
    const unsigned worker = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const unsigned workers = gridDim.x * blockDim.x / 16;
    const unsigned count = *long_count;
    for (unsigned index = worker; index < count; index += workers) {
        const unsigned row = long_rows[index];
        const uint32_t begin = row ? offsets[row - 1] : 0;
        const uint32_t end = offsets[row];
        float sum = 0.0f;
        if (field < 8 + Channels) {
            for (uint32_t entry = begin; entry < end; ++entry) {
                sum += partials[size_t(entry) * (8 + Channels) + field];
            }
        }
        if (field < 4) {
            reinterpret_cast<float*>(means)[4 * row + field] = sum;
        } else if (field < 7) {
            const unsigned slot = field == 6 ? 3 : field - 4;
            reinterpret_cast<float*>(conics)[4 * row + slot] = sum;
        } else if (field == 7) {
            opacity[row] = sum;
            conics[row].z = 0.0f;
        } else if (field < 8 + Channels) {
            color[Channels * row + field - 8] = sum;
        }
    }
}
