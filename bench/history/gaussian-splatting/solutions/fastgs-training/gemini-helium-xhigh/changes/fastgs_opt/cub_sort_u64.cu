#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>

namespace fgs {
size_t cub_sort_u64_bytes(int R) {
    size_t sz = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sz, (const uint64_t*)nullptr, (uint64_t*)nullptr, (const uint32_t*)nullptr, (uint32_t*)nullptr, R);
    return sz;
}
void cub_sort_u64(void* ws, size_t ws_bytes, const uint64_t* ku, uint64_t* ks, const uint32_t* vu, uint32_t* vs, int R, int end_bit, cudaStream_t stream) {
    cub::DeviceRadixSort::SortPairs(ws, ws_bytes, ku, ks, vu, vs, R, 0, end_bit, stream);
}
} // namespace fgs
