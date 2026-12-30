#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <stdint.h>

namespace fastgs {

size_t cubRadixSortTempBytes(int count) {
    size_t bytes = 0;
    uint64_t* k = nullptr;
    uint32_t* v = nullptr;
    cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, k, v, v, count);
    return bytes;
}

void cubRadixSortPairs(
    void* temp_storage, size_t temp_bytes,
    const uint64_t* keys_in, uint64_t* keys_out,
    const uint32_t* vals_in, uint32_t* vals_out,
    int count, int begin_bit, int end_bit,
    cudaStream_t stream)
{
    cub::DeviceRadixSort::SortPairs(
        temp_storage, temp_bytes,
        keys_in, keys_out, vals_in, vals_out,
        count, begin_bit, end_bit, stream);
}

} // namespace fastgs
