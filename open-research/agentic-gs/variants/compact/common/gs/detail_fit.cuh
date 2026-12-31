#pragma once
#include "correction.cuh"

namespace rd::detail {
__device__ inline unsigned geometry(float4 old,float4 pos,const float *z,Parameters p,
                                    int d,int a,int b,int alpha,int rot){
    p.step*=1<<width::spacing(p.extra,d,a,b);
    auto ijk=[&](float v,float r,float c){
        float step=p.step*sqrtf(p.unit*p.unit+(r-c)*(r-c));
        return quant((v-r)/(step*.286f),3);
    };
    int cell=ijk(old.x,pos.x,p.cx)|(ijk(old.y,pos.y,p.cy)<<2)|(ijk(old.z,pos.z,p.cz)<<4);
    float ratio=fmaxf(.001f,z[13])/opacity(alpha,p);
    cell|=quant(__log2f(ratio)/.088f,3)<<6;
    // Express the unrounded covariance in units of the coded major axis.
    Axes r=rotation(rot,d,a,b,p);
    float3 a0={z[4],z[5],z[6]},a1={z[7],z[8],z[9]},a2={z[10],z[11],z[12]};
    float x0=p.delta*(d-z[0]),x1=p.delta*(d-z[1]),x2=p.delta*(d-z[2]);
    float s0=__expf(x0),s1=__expf(x1),s2=__expf(x2);
    auto project=[&](float3 q){
        return float3{s0*inner(q,a0),s1*inner(q,a1),s2*inner(q,a2)};
    };
    float3 u=project(r.x),v=project(r.y),w=project(r.z);
    float e0=sqrtf(fmaxf(1.e-18f,inner(u,u)));
    u=mul(u,1.f/e0);
    float l10=inner(v,u),l20=inner(w,u);
    v=add(v,mul(u,-l10));
    float e1=sqrtf(fmaxf(1.e-18f,inner(v,v)));
    float l21=inner(w,v)/e1;
    float l0=__logf(e0),l1=__logf(e1);
    float l2=x0+x1+x2-l0-l1;
    int A=a+(a==p.cap?p.cap*2/3:0),B=b+(b==p.cap?p.cap*2/3:0);
    int logs=quant0(l0/.041f,3)|(quant0((l1+p.delta*A)/.053f,3)<<3)
            |(quant0((l2+p.delta*(A+B))/.153f,1)<<6);
    float3 step=shearStep(p,d,a,b);
    int shear=quant0(l10/step.x,3)|(quant0(l20/step.y,3)<<3)
             |(quant0(l21*__expf(p.delta*A)/(step.z*1.55f),1)<<6);
    return cell|(logs<<8)|(shear<<16);
}
__global__ void measure(int n,Model m,Parameters p,const float4 *old,const float *pool,
    const int *codes,const float *info,const int *labels,const Byte *book,
    float4 *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int label=labels[i];
    unsigned packed=geometry(old[i],m.pos[i],pool+16*i,p,codes[i],codes[n+i],codes[2*n+i],
                             codes[3*n+i],codes[4*n+i]);
    // Adding angular detail should retain the fitted mean radiance in
    // directions in which this point was actually observed.
    float y=0.f,r=0.f,b=0.f;
    float inv=-.945f/fmaxf(1.e-5f,info[i]);
    #pragma unroll
    for(int j=0;j<21;j++){
        int t=j<15?j:j<18?j-15:j-18;
        float value=harmonic(book[label*21+j])*info[(t+1)*n+i];
        if(j<15)y+=value;
        else if(j<18)r+=value;
        else b+=value;
    }
    float green=y-.30f*r-.15f*b;
    out[i]={inv*(green+r),inv*green,inv*(green+b),__uint_as_float(packed|(unsigned(label)<<24))};
}
__global__ void encode(int n,const float4 *dc,const float4 *error,const Key *ids,
                        const Byte *color,float ys,float cs,Byte *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int id=ids[i];
    float4 c=dc[id],d=error[id];
    float x=c.x*.28209479177f+d.x,y=c.y*.28209479177f+d.y,z=c.z*.28209479177f+d.z;
    float Y=.25f*(x+z)+.5f*y;
    float dy=Y-ys*(int(color[i])-128);
    float du=.5f*(x-z)-cs*(int(color[i+n])-128);
    float dv=y-Y-cs*(int(color[i+2*n])-128);
    unsigned col=quant0(9.f*asinhf(dy/.0106f),31)
                |(quant0(5.f*asinhf(du/.0078f),15)<<6)
                |(quant0(5.f*asinhf(dv/.0078f),15)<<11);
    unsigned code=__float_as_uint(d.w);
    dst+=6*i;
    dst[0]=Byte(code);dst[1]=Byte(code>>8);dst[2]=Byte(code>>16);
    dst[3]=Byte(code>>24);dst[4]=Byte(col);dst[5]=Byte(col>>8);
}
extern "C" int refinementMeasure(int n,const Data *d,const Parameters *p,const float4 *old,
             const float *pool,const int *codes,const float *info,const int *labels,
             const Byte *book,float4 *out){
    measure<<<(n+255)/256,256>>>(n,d->param,*p,old,pool,codes,info,labels,book,out);
    return cudaGetLastError();
}
extern "C" int refinementEncode(int n,const float4 *dc,const float4 *error,const Key *ids,
                                const Byte *color,float ys,float cs,Byte *dst){
    encode<<<(n+255)/256,256>>>(n,dc,error,ids,color,ys,cs,dst);
    return cudaGetLastError();
}
}
