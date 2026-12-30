#include "fit_primitives.h"
#include <ATen/cuda/cub.h>
#include <type_traits>

// ATen manages temporary sort/scan storage on the active CUDA stream.
cudaError_t fit_scan(void* storage,size_t& bytes,const uint32_t* in,uint32_t* out,int count) {
    if(!storage) {bytes=128;return cudaSuccess;}
    if(count>0) at::cuda::cub::inclusive_sum(reinterpret_cast<const int32_t*>(in),
                                           reinterpret_cast<int32_t*>(out),count);
    return cudaSuccess;
}
cudaError_t fit_sort(void* storage,size_t& bytes,const TileKey* keys,TileKey* output,
        const uint32_t* ids,uint32_t* sorted_ids,int count,int begin,int end) {
    if(!storage) {bytes=128;return cudaSuccess;}
    static_assert(sizeof(TileKey)==sizeof(int32_t),"packed raster keys");
    // Each tile remains contiguous even when its index uses the sign bit.
    // Range construction and shading accept the tile groups in any order.
    if(count>0) at::cuda::cub::radix_sort_pairs(reinterpret_cast<const int32_t*>(keys),
        reinterpret_cast<int32_t*>(output),ids,sorted_ids,count,false,begin,end);
    return cudaSuccess;
}
