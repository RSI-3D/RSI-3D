// Offline image export. The player draws to the same RGB float target as the live host.
#include <cuda_runtime.h>

namespace {
constexpr size_t bytes = 3 * 1014 * 1352 * sizeof(float);
float *display = nullptr;
}

extern "C" void *display_target() {
    if (!display && cudaMalloc(&display, bytes) != cudaSuccess) return nullptr;
    return display;
}

extern "C" int download_rgb(void *host, size_t size) {
    if (!host || !display || size != bytes) return -1;
    return int(cudaMemcpy(host, display, bytes, cudaMemcpyDeviceToHost));
}
