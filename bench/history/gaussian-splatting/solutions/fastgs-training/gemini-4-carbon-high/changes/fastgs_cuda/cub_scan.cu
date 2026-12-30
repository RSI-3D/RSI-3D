#include "api.h"
#include <cub/device/device_scan.cuh>

namespace fastgs {

size_t cub_inclusive_sum_u32_bytes(int num_items) {
    size_t temp_bytes = 0;
    uint32_t* dummy = nullptr;
    cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, dummy, dummy, num_items);
    return temp_bytes;
}

void cub_inclusive_sum_u32(
    void* d_temp, size_t temp_bytes,
    const uint32_t* d_in, uint32_t* d_out,
    int num_items, cudaStream_t stream)
{
    cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_in, d_out, num_items, stream);
}

} // namespace fastgs
