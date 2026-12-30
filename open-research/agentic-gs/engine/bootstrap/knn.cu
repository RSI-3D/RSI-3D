#include <cuda_runtime.h>
#include "simple_knn.h"

extern "C" int initialDistances(int count, float3* points, float* out) {
    SimpleKNN::knn(count, points, out);
    return static_cast<int>(cudaGetLastError());
}
