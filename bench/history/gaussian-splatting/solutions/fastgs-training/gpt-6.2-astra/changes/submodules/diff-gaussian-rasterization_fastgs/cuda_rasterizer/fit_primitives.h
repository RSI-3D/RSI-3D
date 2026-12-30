#pragma once
#include <cuda_runtime.h>
#include <cstdint>
using TileKey=uint32_t;
cudaError_t fit_scan(void*,size_t&,const uint32_t*,uint32_t*,int);
cudaError_t fit_sort(void*,size_t&,const TileKey*,TileKey*,const uint32_t*,uint32_t*,int,int=0,int=8*sizeof(TileKey));
