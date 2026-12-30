#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cstdint>

namespace fgs {
size_t cub_scan_u32_bytes(int N) {
    size_t sz = 0;
    cub::DeviceScan::InclusiveSum(nullptr, sz, (const uint32_t*)nullptr, (uint32_t*)nullptr, N);
    return sz;
}
void cub_scan_u32(void* ws, size_t ws_bytes, const uint32_t* in, uint32_t* out, int N, cudaStream_t stream) {
    cub::DeviceScan::InclusiveSum(ws, ws_bytes, in, out, N, stream);
}
} // namespace fgs
