#include "fit_primitives.h"
#include <cub/device/device_scan.cuh>
cudaError_t fit_scan(void* p,size_t& n,const uint32_t* in,uint32_t* out,int count) {
    return cub::DeviceScan::InclusiveSum(p,n,in,out,count);
}
