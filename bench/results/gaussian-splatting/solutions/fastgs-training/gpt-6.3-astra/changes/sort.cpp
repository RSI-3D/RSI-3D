// Reuse the radix-sort instantiation already linked into PyTorch.
#include <ATen/cuda/cub.h>
extern "C" void sortPairs(const int* keys, int* sortedKeys,
                          const int* ids, int* sortedIds, int n) {
    at::cuda::cub::radix_sort_pairs(keys, sortedKeys, ids, sortedIds, n);
}
