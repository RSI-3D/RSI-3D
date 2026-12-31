#pragma once
#include "quant.cuh"
// Fit a small dictionary on a uniform sample, then assign all splats. Each
// warp compares 16 vectors to a tile of 8 centers using fp32 accumulation.
// The 21 live coefficients are 15 luma and 6 first-order color differences.
namespace rd {
constexpr int stride=32;
__device__ inline int shIndex(int j,int n,int i){
    int channel=j<8?0:j<15?3:1;
    int offset=j<8?j:j<15?j-8:j<18?j-15:j-14;
    return 8*(channel*n+i)+offset;
}
__device__ inline unsigned mixer(unsigned x){
    x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;return x^(x>>16);
}
__device__ inline float jac(int j) {return j<15?1.f:.52f;}
__global__ void signals(int n,Model m,half *x,float *weights){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    #pragma unroll
    for(int j=0;j<stride;j++){
        float v=j<21?__half2float(m.sh[shIndex(j,n,i)]):0.f;
        x[i*stride+j]=__float2half(fminf(.48f,fmaxf(-.48f,v))*jac(j));
    }
    weights[i]=__powf(fmaxf(.1f,m.scale[i].w+.1f),.42f);
}
__global__ void update(int n,int k,const half *x, half *code,float *bias,const float *totals,
                       Byte *bytes,bool final) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=k)return;
    float sq=0;
    int from=mixer(i+8712)%n;
    float mass=totals?totals[stride*i+31]:0.f;
    #pragma unroll
    for(int j=0;j<stride;j++){
        float y=mass>0?totals[stride*i+j]/mass:__half2float(x[from*stride+j]);
        if(!i || j>=21)y=0.f;
        if(final && j<21){
            int v=max(0,min(255,128+__float2int_rn(40.f*asinhf(y*(32.f/jac(j))))));
            bytes[i*21+j]=v;
            y=harmonic(v)*jac(j);
        }
        code[stride*i+j]=__float2half(y);
        sq+=y*y;
    }
    bias[i]=sq*.5f;
}
__device__ inline void mma(float *acc,const unsigned *x, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[4]));
}
__global__ void nearest(int n,int rows,int k,const unsigned *x,const unsigned *code,const float *bias,int *label) {
    int warp=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int row=g+warp*16;
    if(warp*16>=rows)return;
    int ia=rows==n?row:mixer(row+2234)%n;
    int ib=rows==n?row+8:mixer(row+8+2234)%n;
    unsigned reg[8];
    #pragma unroll
    for(int i=0;i<4;i++){
        reg[2*i]=x[min(n-1,ia)*16+t+4*i];
        reg[2*i+1]=x[min(n-1,ib)*16+t+4*i];
    }
    float best[2]={1.e30f,1.e30f};
    int which[2]={0,0};
    for(int j=0;j<k;j+=8){
        float a[4]={};
        auto b=code+(j+g)*16+t;
        mma(a,reg,b);
        mma(a,reg+4,b+8);
        #pragma unroll
        for(int r=0;r<2;r++){
            #pragma unroll
            for(int c=0;c<2;c++){
                int i=j+t*2+c;
                float d=bias[i]-a[2*r+c];
                if(d<best[r]){best[r]=d;which[r]=i;}
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        for(int mask=1;mask<=2;mask*=2){
            float d=__shfl_xor_sync(0xffffffff,best[r],mask);
            int i=__shfl_xor_sync(0xffffffff,which[r],mask);
            if(d<best[r] || (d==best[r] && i<which[r])){best[r]=d;which[r]=i;}
        }
        if(!t && row+8*r<rows)label[row+8*r]=which[r];
    }
}
__global__ void average(int n,int rows,const half *x,const float *weight,const int *labels,float *totals){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows)return;
    int col=labels[i],id=rows==n?i:mixer(i+2234)%n;
    float w=weight[id];
    if(!col)return;
    #pragma unroll
    for(int j=0;j<21;j++)atomicAdd(totals+col*stride+j,w*__half2float(x[id*stride+j]));
    atomicAdd(totals+col*stride+31,w);
}
__global__ void applyBook(int n,Model m,const int *labels,const Byte *bytes,const float *info,float compensate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int code=labels[i];
    float y=0,cr=0,cb=0;
    float gain=info?compensate*3.544907702f/fmaxf(1.e-5f,info[i]):0;
    #pragma unroll
    for(int j=0;j<21;j++){
        float f=harmonic(bytes[21*code+j]);
        int addr=shIndex(j,n,i);
        if(info){
            int h=j<15?j:j<18?j-15:j-18;
            float v=(__half2float(m.sh[addr])-f)*info[(h+1)*n+i];
            if(j<15)y+=v;else if(j<18)cr+=v;else cb+=v;
        }
        m.sh[addr]=__float2half(f);
    }
    if(info){
        float g=y-.30f*cr-.15f*cb;
        float4 d=m.dc[i];
        d.x+=(g+cr)*gain;d.y+=g*gain;d.z+=(g+cb)*gain;
        m.dc[i]=d;
    }
}
extern "C" int snapSH(int n,const Data *d,int k,int it,int *labels,Byte *bytes,half *x,float *weight,
                      half *code,float *bias,float *totals,const float* info,float compensate){
    if(k%8 || k<8)return -1;
    int rows=min(n,max(24576,k*32));
    signals<<<(n+127)/128,128>>>(n,d->param,x,weight);
    for(int s=0;s<=it;s++){
        update<<<(k+127)/128,128>>>(n,k,x,code,bias,s?totals:nullptr,bytes,s==it);
        if(s==it)rows=n;
        nearest<<<(rows+63)/64,128>>>(n,rows,k,(unsigned*)x,(unsigned*)code,bias,labels);
        if(s==it)break;
        cudaMemsetAsync(totals,0,stride*k*sizeof(float));
        average<<<(rows+127)/128,128>>>(n,rows,x,weight,labels,totals);
    }
    applyBook<<<(n+127)/128,128>>>(n,d->param,labels,bytes,info,compensate);
    return cudaGetLastError();
}
}
