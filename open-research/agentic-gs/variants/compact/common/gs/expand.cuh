#pragma once
#include "quant.cuh"
#include "correction.cuh"
namespace rd {
__global__ void precalc(int k,const Byte *book,uint4 *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=k)return;
    const float factors[16]={0.f,-.4886025119f,.4886025119f,-.4886025119f,
        1.0925484306f,-1.0925484306f,.3153915653f,-1.0925484306f,.5462742153f,
        -.5900435899f,2.8906114426f,-.4570457995f,.3731763326f,
        -.4570457995f,1.4453057213f,-.5900435899f};
    uint4 lo={},hi={},diff={};
    auto row=book+21*i;
    #pragma unroll
    for(int j=0;j<15;j++){
        float y0=harmonic(row[j]);
        if(j<3){
            float cr=harmonic(row[15+j]),cb=harmonic(row[18+j]);
            y0+=.7f*cr-.15f*cb;
            ((half*)&diff)[j]=__float2half(-cr*factors[j+1]);
            ((half*)&diff)[j+4]=__float2half((cb-cr)*factors[j+1]);
        }
        if(j<7)((half*)&lo)[j+1]=__float2half(y0*factors[j+1]);
        else ((half*)&hi)[j-7]=__float2half(y0*factors[j+1]);
    }
    out[3*i]=lo;out[3*i+1]=hi;out[3*i+2]=diff;
}
__device__ inline uint4 addTable(uint4 a,uint4 b){
    uint4 c;
    #pragma unroll
    for(int j=0;j<4;j++){
        reinterpret_cast<half2*>(&c)[j]=__hadd2(reinterpret_cast<half2*>(&a)[j],reinterpret_cast<half2*>(&b)[j]);
    }
    return c;
}
template<bool refine=false>
__global__ void build(int n,Parameters p,const Key* keys,const Byte *a,const uint4 *tab,
                       float4 *pos,Cov *cov,uint4 *sh,int extra=0,const Byte *updates=nullptr,int k=0){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    a+=i;
    float3 x=center(keys[i],p);
    int base=a[n],l=a[2*n],m=a[3*n];
    float3 logs=lengths(radius(x,p),base,l,m,p);
    Axes r=rotation(keys[n+i],base,l,m,p);
    float loga=__log2f(opacity(a[4*n],p)*p.peak);
    bool applied=refine && i<extra;
    if(applied)detail::apply(updates+6*i,p,base,l,m,x,loga,r);
    float extent2=(2.f/LOG2E)*fmaxf(0.f,LOG255+loga+.004f);
    float3 s={__expf(logs.x),__expf(logs.y),__expf(logs.z)};
    float ext=applied?1.065f*s.x*sqrtf(dot(r.x,r.x)):s.x;
    pos[i]={x.x,x.y,x.z,sqrtf(extent2)*ext};
    float3 u=cmul(s,r.x.x,r.y.x,r.z.x);
    float3 v=cmul(s,r.x.y,r.y.y,r.z.y);
    float3 w=cmul(s,r.x.z,r.y.z,r.z.z);
    float Y=(int(a[5*n])-128)*p.ys+.5f;
    float U=(int(a[6*n])-128)*p.cs;
    float V=(int(a[7*n])-128)*p.cs;
    float3 c=applied?detail::color(updates+6*i):float3{};
    cov[i]={{dot(u,u),dot(u,v),dot(u,w),dot(v,v)},
            {dot(v,w),dot(w,w),hpack(loga,Y+U-V+c.x),hpack(Y+V+c.y,Y-U-V+c.z)}};
    int j=3*(int(a[8*n])*256+a[9*n]);
    int slot=96*(i>>5)+(i&31);
    if(applied){
        int t=3*(k+int(updates[6*i+3]));
        sh[slot]=addTable(tab[j],tab[t]);
        sh[slot+32]=addTable(tab[j+1],tab[t+1]);
        sh[slot+64]=addTable(tab[j+2],tab[t+2]);
    }else{
        sh[slot]=tab[j]; sh[slot+32]=tab[j+1]; sh[slot+64]=tab[j+2];
    }
}
extern "C" int expandRefined(cudaStream_t stream,int n,int k,const Parameters *p,const Key *keys,
                        const Byte *a,const Byte *book,uint4 *table,float4 *pos,Cov *cov,uint4 *sh,
                        int extra,const Byte *updates,const Byte *finer){
    precalc<<<(k+127)/128,128,0,stream>>>(k,book,table);
    precalc<<<2,128,0,stream>>>(256,finer,table+3*k);
    build<true><<<(n+255)/256,256,0,stream>>>(n,*p,keys,a,table,pos,cov,sh,extra,updates,k);
    return cudaGetLastError();
}
extern "C" int expandCoded(cudaStream_t stream,int n,int k,const Parameters *p,const Key *keys,
                            const Byte* a,const Byte *book,uint4 *table,float4 *pos,Cov *cov,uint4 *sh) {
    precalc<<<(k+127)/128,128,0,stream>>>(k,book,table);
    build<false><<<(n+255)/256,256,0,stream>>>(n,*p,keys,a,table,pos,cov,sh);
    return cudaGetLastError();
}
}
