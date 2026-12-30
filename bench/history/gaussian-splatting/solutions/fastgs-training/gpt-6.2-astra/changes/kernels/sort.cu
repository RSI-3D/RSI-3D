#include "fit_primitives.h"
#include <cub/device/device_radix_sort.cuh>
cudaError_t fit_sort(void* p,size_t& n,const TileKey* key,TileKey* outkey,const uint32_t* ids,
         uint32_t* outids,int count,int start,int end) {
    return cub::DeviceRadixSort::SortPairs(p,n,key,outkey,ids,outids,count,start,end);
}
