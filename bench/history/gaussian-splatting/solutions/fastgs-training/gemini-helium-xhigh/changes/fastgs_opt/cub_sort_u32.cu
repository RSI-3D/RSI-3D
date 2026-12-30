#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>

namespace fgs {
size_t cub_sort_u32_bytes(int R) {
    size_t sz = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sz, (const uint32_t*)nullptr, (uint32_t*)nullptr, (const uint32_t*)nullptr, (uint32_t*)nullptr, R);
    return sz;
}
void cub_sort_u32(void* ws, size_t ws_bytes, const uint32_t* ku, uint32_t* ks, const uint32_t* vu, uint32_t* vs, int R, int end_bit, cudaStream_t stream) {
    cub::DeviceRadixSort::SortPairs(ws, ws_bytes, ku, ks, vu, vs, R, 0, end_bit, stream);
}
} // namespace fgs
