#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

extern "C" {
size_t fastgs_scan_temp_bytes(int P) {
    size_t bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, bytes, (unsigned int*)nullptr, (unsigned int*)nullptr, P);
    return bytes;
}
size_t fastgs_sort_temp_bytes(int R, int end_bit) {
    size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, bytes, (unsigned long long*)nullptr, (unsigned long long*)nullptr, (unsigned int*)nullptr, (unsigned int*)nullptr, R, 0, end_bit);
    return bytes;
}
void fastgs_scan_exec(void* temp, size_t bytes, const unsigned int* src, unsigned int* dst, int P, cudaStream_t stream) {
    cub::DeviceScan::InclusiveSum(temp, bytes, (unsigned int*)src, dst, P, stream);
}
void fastgs_sort_exec(void* temp, size_t bytes, const unsigned long long* k_in, unsigned long long* k_out, const unsigned int* v_in, unsigned int* v_out, int R, int end_bit, cudaStream_t stream) {
    cub::DeviceRadixSort::SortPairs(temp, bytes, (unsigned long long*)k_in, k_out, (unsigned int*)v_in, v_out, R, 0, end_bit, stream);
}
}
