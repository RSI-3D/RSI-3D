#pragma once
#include "quant.cuh"
#include "footprint.cuh"

// The encoder stores the integer code beside each rounded parameter, so
// the last few hundred camera visits see the deployed lattice exactly.
namespace rd {
// For a unit direction d, the adjugate of the blurred 2D covariance,
// lifted back to world coordinates, is [d]x^T S [d]x. Here [d]x is the
// cross product matrix and S is the 3D covariance with a filter floor.
// Its expectation only needs E[dd^T], already accumulated for palette
// fitting. Normalize the trace per splat and retain an isotropic prior.
__global__ void shapeProjection(int n,Model model,const float *src,float *dst,float gain){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    src+=i;dst+=i;
    float w=src[0];
    dst[0]=w;
    if(!(w>1.e-6f))return;
    float norm=w*.238732415f;
    float xx=src[21*n],yy=src[16*n],zz=src[18*n];
    float xy=src[19*n],xz=-src[20*n],yz=-src[17*n];
    float inv;
    Rotation r(normalize4(model.quat[i],inv));
    float3 s=xyz(model.scale[i]);
    float blur=.275f*__expf(-2.f*src[22*n]/w);
    float3 a={__expf(2.f*s.x)+blur,__expf(2.f*s.y)+blur,__expf(2.f*s.z)+blur};
    auto cov=[&](float u,float v,float z,float h,float j,float k){
        return a.x*u*h+a.y*v*j+a.z*z*k;
    };
    float A=cov(r.x.x,r.y.x,r.z.x,r.x.x,r.y.x,r.z.x);
    float B=cov(r.x.y,r.y.y,r.z.y,r.x.y,r.y.y,r.z.y);
    float C=cov(r.x.z,r.y.z,r.z.z,r.x.z,r.y.z,r.z.z);
    float D=cov(r.x.x,r.y.x,r.z.x,r.x.y,r.y.y,r.z.y);
    float E=cov(r.x.x,r.y.x,r.z.x,r.x.z,r.y.z,r.z.z);
    float F=cov(r.x.y,r.y.y,r.z.y,r.x.z,r.y.z,r.z.z);
    float hxx=yy*C+zz*B-2.f*yz*F, hyy=zz*A+xx*C-2.f*xz*E;
    float hzz=xx*B+yy*A-2.f*xy*D;
    float hxy=yz*E-xy*C-zz*D+xz*F;
    float hxz=xy*F-yy*E-xz*B+yz*D;
    float hyz=xz*D-yz*A-xx*F+xy*E;
    float t=2.f*norm/fmaxf(1.e-24f,hxx+hyy+hzz);
    float b=gain*t;
    // projectedCode subtracts these entries from I plus a prior.
    // Only the private position-cost buffer is modified.
    dst[21*n]=xx+gain*(norm-xx)-b*hxx;
    dst[16*n]=yy+gain*(norm-yy)-b*hyy;
    dst[18*n]=zz+gain*(norm-zz)-b*hzz;
    dst[19*n]=(1.f-gain)*xy-b*hxy;
    dst[20*n]=-(1.f-gain)*xz+b*hxz;
    dst[17*n]=-(1.f-gain)*yz+b*hyz;
}
extern "C" int projectedMoments(int n,const Data *d,const float *src,float *dst,float gain){
    shapeProjection<<<(n+255)/256,256>>>(n,d->param,src,dst,gain);
    return int(cudaGetLastError());
}

// First degree SH moments store (-y,z,-x) on the sphere, up to
// normalization. Project world-space error onto planes normal to the
// observed rays. A depth penalty covers occlusion and unseen directions.
__device__ Key projectedCode(int n,float4 v,Parameters p,const float *r,float prior) {
    float weight=(1.f+prior)*.238732415f*r[0];
    float xx=weight-r[21*n],yy=weight-r[16*n],zz=weight-r[18*n];
    float xy=-2*r[19*n],xz=2*r[20*n],yz=2*r[17*n];
    int x=max(-262144,min(262142,__float2int_rd(asinhf((v.x-p.cx)/p.unit)/p.step)));
    int y=max(-262144,min(262142,__float2int_rd(asinhf((v.y-p.cy)/p.unit)/p.step)));
    int z=max(-262144,min(262142,__float2int_rd(asinhf((v.z-p.cz)/p.unit)/p.step)));
    float xa=sinhf(x*p.step)*p.unit+p.cx-v.x,xb=sinhf((x+1)*p.step)*p.unit+p.cx-v.x;
    float ya=sinhf(y*p.step)*p.unit+p.cy-v.y,yb=sinhf((y+1)*p.step)*p.unit+p.cy-v.y;
    float za=sinhf(z*p.step)*p.unit+p.cz-v.z,zb=sinhf((z+1)*p.step)*p.unit+p.cz-v.z;
    float lowest=1.e38f;
    int code=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        float u=j&1?xb:xa,vv=j&2?yb:ya,w=j&4?zb:za;
        float q=u*(xx*u+xy*vv+xz*w)+vv*(yy*vv+yz*w)+w*w*zz;
        if(q<lowest){code=j;lowest=q;}
    }
    return spread(262144+x+(code&1))|(spread(262144+y+((code>>1)&1))<<1)
          |(spread(262144+z+(code>>2))<<2);
}
// Grid coarsening is per axis. Expand indices back onto the fine grid
// so one Morton order and one position transform serve every footprint.
__device__ Key snapVariable(int i,int n,Parameters p,float4 v,const float *info,float prior,int shift){
    Parameters q=p;
    q.step*=1<<shift;
    Key a;
    if(info && info[i]>1.e-6f && prior>=0.f){
        a=projectedCode(n,v,q,info+i,prior);
    }else{
        Key x=quantize(v.x,p.cx,q),y=quantize(v.y,p.cy,q),z=quantize(v.z,p.cz,q);
        a=x|(y<<1)|(z<<2);
    }
    if(shift){
        int scale=1<<shift;
        auto axis=[&](Key x) {
            int u=recover(x)*scale;
            return spread(262144+min(262144-scale,max(-262144,u)));
        };
        a=axis(a)|(axis(a>>1)<<1)|(axis(a>>2)<<2);
    }
    return a;
}
__global__ void snapCenters(int n,Model m,Parameters p,Key *codes,const float *info,float prior) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    float4 v=m.pos[i];
    int shift=0;
    if(p.extra>=1<<26){
        float3 s=xyz(m.scale[i]);
        float lo=fminf(s.x,fminf(s.y,s.z));
        float mid=fmaxf(fminf(s.x,s.y),fminf(fmaxf(s.x,s.y),s.z));
        float ref=radius(xyz(v),p);
        int x=__float2int_rn((ref-mid)/p.delta)+32;
        int b=__float2int_rn((mid-lo)/p.delta);
        shift=width::spacing(p.extra,x,0,b);
    }
    Key a=snapVariable(i,n,p,v,info,prior,shift);
    codes[i]=a;
    m.pos[i]=make4(center(a,p),v.w);
}
__global__ void adaptCenters(int n,float4 *positions,const float4 *source,const int *shape,
              Parameters p,Key *codes,const float *info,float prior){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int shift=width::spacing(p.extra,shape[i],shape[n+i],shape[2*n+i]);
    Key a=snapVariable(i,n,p,source[i],info,prior,shift);
    codes[i]=a;
    if(positions)positions[i]=make4(center(a,p),positions[i].w);
}
extern "C" int adaptXYZ(int n,float4 *positions,const float4 *source,const int *shape,
                 const Parameters *p,Key *keys,const float *info,float prior){
    adaptCenters<<<(n+255)/256,256>>>(n,positions,source,shape,*p,keys,info,prior);
    return cudaGetLastError();
}

__device__ void orderPair(float& a,float& b,float3& v,float3& w) {
    if(a<b){
        float tmp=a;a=b;b=tmp;
        float3 t=v;v=w;w=t;
    }
}
__global__ void shapeInput(int n,Model m,Parameters p,float *dst,const float *info,
                            float cover,int first,int second){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float inv;
    Rotation r(normalize4(m.quat[i],inv));
    float3 s=xyz(m.scale[i]);
    orderPair(s.x,s.y,r.x,r.y);
    orderPair(s.y,s.z,r.y,r.z);
    orderPair(s.x,s.y,r.x,r.y);
    float4 pos=m.pos[i];
    float ref=radius(xyz(pos),p);
    float lk=(info && info[i]>1.e-6f)?-info[22*n+i]/info[i]:ref-7.14f;
    dst+=16*i;
    dst[0]=(ref-s.x)/p.delta+32.f;
    dst[1]=(ref-s.y)/p.delta+32.f;
    dst[2]=(ref-s.z)/p.delta+32.f;
    dst[3]=p.delta;
    dst[4]=r.x.x;dst[5]=r.x.y;dst[6]=r.x.z;
    dst[7]=r.y.x;dst[8]=r.y.y;dst[9]=r.y.z;
    dst[10]=r.z.x;dst[11]=r.z.y;dst[12]=r.z.z;
    dst[13]=1.f/(1.f+__expf(-pos.w));
    dst[14]=.275f*__expf(2.f*(lk-s.x));
    // Trade a little orientation precision for more spatial coverage
    // in the two most constrained groups of textured scenes.
    dst[15]=1.f+cover*(i<first?.25f:i<second?.1675f:0.f);
}
__global__ void shapeOutput(int n,Model m,Parameters p,const int *codes){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int base=codes[i],a=codes[n+i],b=codes[2*n+i],al=codes[3*n+i],r=codes[4*n+i];
    float4 x=m.pos[i];
    float v=opacity(al,p);
    m.pos[i].w=__logf(v/(1.f-v));
    m.scale[i]=make4(lengths(radius(xyz(x),p),base,a,b,p),m.scale[i].w);
    m.quat[i]=asQuaternion(rotation(r,base,a,b,p));
}
extern "C" int snapXYZ(int n,const Data *d,const Parameters *p,Key *codes,const float *info,float prior) {
    snapCenters<<<(n+255)/256,256>>>(n,d->param,*p,codes,info,prior);
    return cudaGetLastError();
}
extern "C" int snapCohortShape(int n,const Data *d,const Parameters *p,int *codes,float *pool,const float *info,
                           int mode,float price,float reg,float cover,int first,int second) {
    int blocks=(n+127)/128;
    shapeInput<<<blocks,128>>>(n,d->param,*p,pool,info,cover,first,second);
    shapeRounding<<<blocks,128>>>(n,pool,info,codes,int(p->levels),p->extra,p->cap,mode,price,reg);
    shapeOutput<<<blocks,128>>>(n,d->param,*p,codes);
    return cudaGetLastError();
}
extern "C" int snapShape(int n,const Data *d,const Parameters *p,int *codes,float *pool,const float *info,
                           int mode,float price,float reg) {
    return snapCohortShape(n,d,p,codes,pool,info,mode,price,reg,0.f,0,0);
}
}

namespace rd {
__global__ void orderColumns(int n,int count,const Key *keys,const Key *ids,const int *shape,
                              const int *label,int extra,Byte *planes,Key *raw){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int j=ids[i];
    Key gap=keys[i]-(i?keys[i-1]:0)+1;
    int e=63-__clzll(gap);
    int base=shape[j],a=shape[n+j],b=shape[2*n+j];
    int u,r;
    width::select(extra,base,a,b,u,r);
    planes[i]=e;
    planes[count+i]=base;
    planes[count*2+i]=a;
    planes[count*3+i]=b;
    planes[count*4+i]=shape[3*n+j];
    planes[count*5+i]=label[j]>>8;
    planes[count*6+i]=label[j];
    planes[count*7+i]=u+r;
    // The exponent still describes the full gap. A centre snapped to a
    // 2^d grid has 3d trailing zero bits in its interleaved Morton key.
    int drop=min(e,3*width::spacing(extra,base,a,b));
    planes[count*8+i]=e-drop;
    raw[i]=(gap-(1ull<<e))>>drop;
    raw[i+count]=shape[4*n+j];
}
extern "C" int ordered(int n,int count,const Key *keys,const Key *ids,const int* shape,const int* label,
                         int extra,Byte *planes,Key *raw) {
    orderColumns<<<(count+255)/256,256>>>(n,count,keys,ids,shape,label,extra,planes,raw);
    return cudaGetLastError();
}
__device__ inline Byte roundColor(float x) {
    return Byte(min(255,max(0,128+__float2int_rn(x))));
}
__global__ void quantColor(int n,const Key *ids,const float4 *dc,Byte *a,float ys,float cs){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 c=dc[ids[i]];
    float y=.25f*(c.x+c.z)+.5f*c.y;
    float v=(c.y-y)*.28209479177f;
    y*=.28209479177f;
    // Luma and green chroma are not orthogonal in RGB. Search the
    // four adjacent lattice points using their induced RGB loss.
    int y0=min(126,max(-128,__float2int_rd(y/ys)));
    int v0=min(126,max(-128,__float2int_rd(v/cs)));
    float best=1.e38f;
    int index=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        float dy=ys*(y0+(j&1))-y,dv=cs*(v0+(j>>1))-v;
        float loss=3.f*(dy*dy+dv*dv)-1.62f*dy*dv;
        if(loss<best){index=j;best=loss;}
    }
    a[i]=128+y0+(index&1);
    a[n+i]=roundColor((c.x-c.z)*(.1410473959f/cs));
    a[2*n+i]=128+v0+(index>>1);
}
extern "C" int sortedColor(int n,const Key *ids,const float4 *dc,Byte *a,float ys,float cs){
    quantColor<<<(n+255)/256,256>>>(n,ids,dc,a,ys,cs);
    return cudaGetLastError();
}
}
#include "detail_fit.cuh"
