// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#pragma once
namespace {
__global__ void gather_geometry(int rows,const long long* ids,Geometry source,const float3* dc,
                                int* inverse,Geometry packed,float3* packed_dc) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=rows) return;
    const int i=ids[j];
    inverse[i]=j;
    reinterpret_cast<float3*>(packed.xyz)[j]=reinterpret_cast<float3*>(source.xyz)[i];
    reinterpret_cast<float3*>(packed.scale)[j]=reinterpret_cast<float3*>(source.scale)[i];
    reinterpret_cast<float4*>(packed.quat)[j]=reinterpret_cast<float4*>(source.quat)[i];
    packed.opacity[j]=source.opacity[i];
    packed_dc[j]=dc[i];
}
template<int channels>
__global__ void gather_coefficients(int rows,int width,const long long* ids,const float* coeff,float* packed) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=rows*channels) return;
    const int row=k/channels;
    packed[k]=coeff[ids[row]*width+k-row*channels];
}
}
extern "C" int gather_rows(int rows,int width,int used,const long long* ids,const Geometry* source,
                           const float3* dc,const float* sh,int* inverse,const Geometry* packed,
                           float3* packed_dc,float* packed_sh,cudaStream_t stream) {
    gather_geometry<<<(rows+255)/256,256,0,stream>>>(rows,ids,*source,dc,inverse,*packed,packed_dc);
    const int blocks=(rows*used+255)/256;
    if (used==9) gather_coefficients<9><<<blocks,256,0,stream>>>(rows,width,ids,sh,packed_sh);
    if (used==24) gather_coefficients<24><<<blocks,256,0,stream>>>(rows,width,ids,sh,packed_sh);
    if (used==45) gather_coefficients<45><<<blocks,256,0,stream>>>(rows,width,ids,sh,packed_sh);
    return int(cudaGetLastError());
}
