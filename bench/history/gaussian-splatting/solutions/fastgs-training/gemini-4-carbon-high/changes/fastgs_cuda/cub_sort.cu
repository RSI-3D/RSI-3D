#include "api.h"
#include <cub/device/device_radix_sort.cuh>

namespace fastgs {

size_t cub_radix_sort_pairs_u64_u32_bytes(int num_items) {
    size_t temp_bytes = 0;
    uint64_t* dummy_k = nullptr;
    uint32_t* dummy_v = nullptr;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, dummy_k, dummy_k, dummy_v, dummy_v, num_items);
    return temp_bytes;
}

void cub_radix_sort_pairs_u64_u32(
    void* d_temp, size_t temp_bytes,
    const uint64_t* d_keys_in, uint64_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    int num_items, int begin_bit, int end_bit,
    cudaStream_t stream)
{
    cub::DeviceRadixSort::SortPairs(
        d_temp, temp_bytes,
        d_keys_in, d_keys_out,
        d_vals_in, d_vals_out,
        num_items, begin_bit, end_bit, stream);
}

} // namespace fastgs
