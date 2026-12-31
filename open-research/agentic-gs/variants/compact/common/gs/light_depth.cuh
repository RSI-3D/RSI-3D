#pragma once
// Approximate source coverage solely from the decoded records and calibrated
// bases. The atlas alpha channel is otherwise unused.
namespace illumination_depth {
__global__ void centers(int n,const float4 *positions,const Cov *cov,
                    const local_color::Basis *basis,int stride,int w,int h,
                    float log_threshold,int *zbuffer){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int v=blockIdx.y;
    if(i>=n)return;
    if(hunpack(cov[i].b.z).x<log_threshold)return;
    local_color::Basis b=basis[v];
    float4 p=positions[i];
    float3 r={p.x-b.eye.x,p.y-b.eye.y,p.z-b.eye.z};
    float z=local_color::mul(b.z,r);
    if(z<=.05f)return;
    float iz=1.f/(z*stride);
    int x=__float2int_rd(.5f*w+local_color::mul(b.x,r)*b.x.w*iz);
    int y=__float2int_rd(.5f*h+local_color::mul(b.y,r)*b.y.w*iz);
    if(unsigned(x)<w && unsigned(y)<h)
        atomicMin(zbuffer+x+(y+v*h)*w,__float_as_int(z));
}

__global__ void estimate(int w,int h,int dw,int dh,int stride,float scale,
                         const float *zbuffer,char4 *atlas) {
    int x=blockDim.x*blockIdx.x+threadIdx.x,y=blockDim.y*blockIdx.y+threadIdx.y;
    int v=blockIdx.z;
    if(x>=w || y>=h)return;
    int a=x/stride,b=y/stride;
    float first=1.e25f,second=first;
    // Use the second supported depth in a small neighborhood to reject
    // isolated foreground points while preserving partially covered edges.
    #pragma unroll
    for(int j=-1;j<=1;j++){
        #pragma unroll
        for(int i=-1;i<=1;i++){
            int px=max(0,min(dw-1,a+i));
            int py=max(0,min(dh-1,b+j));
            float z=zbuffer[px+(py+v*dh)*dw];
            second=fminf(second,fmaxf(first,z));
            first=fminf(first,z);
        }
    }
    int q=second>1.e23f?127:max(-126,min(126,__float2int_rn(24.f*__log2f(second*scale))));
    int id=(y+(v>>4)*h)*w*16+(v&15)*w+x;
    atlas[id].w=(signed char)q;
}

extern "C" int estimateCoverage(cudaStream_t stream,int n,const float4 *positions,const Cov *cov,
                   int views,const local_color::Basis *basis,int stride,int w,int h,
                   float threshold,float scale,int *scratch,char4 *atlas){
    int dw=(w+stride-1)/stride,dh=(h+stride-1)/stride;
    cudaMemsetAsync(scratch,0x7f,views*dw*dh*sizeof(int),stream);
    centers<<<dim3((n+255)/256,views),256,0,stream>>>(n,positions,cov,basis,stride,dw,dh,threshold,scratch);
    estimate<<<dim3((w+31)/32,(h+7)/8,views),dim3(32,8),0,stream>>>(w,h,dw,dh,stride,scale,(float*)scratch,atlas);
    return cudaGetLastError();
}
}
