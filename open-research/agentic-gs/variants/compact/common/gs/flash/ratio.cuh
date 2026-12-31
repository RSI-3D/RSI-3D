// Local coupling of pair lengths via the image features shared by edges.
// Direction vectors and all depth ratios are geometric quantities.
#pragma once
#include "common.h"
namespace ratios {
struct Entry {
    int key,next,other;
    float z,base,h,inv;
};
DEV float3 bearing(float4 point,float2 pp,float f) {
    float x=(point.x-pp.x)/f,y=(point.y-pp.y)/f;
    float t=rsqrtf(1.f+x*x+y*y);
    return {x*t,y*t,t};
}
DEV float inner(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
DEV void insert(int id,int key,int other,float z,float w,int *head,Entry *a){
    int prev=atomicExch(head+key,id);
    a[id]={key,prev,other,logf(z),w,w,0.f};
}
__global__ void fill(int P,int K,int M,int cap,const float4 *kp,const float *foc,const float2 *pp,
                     const int2 *pairs,const int2 *matches,const unsigned char *mask,const float3 *R,
                     const float3 *t,const float *weights,int *head,Entry *a,int *number){
    int e=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;
    if(e>=P || !(weights[e]>0.f))return;
    int2 b=pairs[e];
    int done=0,valid=0;
    for(int first=0;first<M && done<cap;first+=32){
        int q=first+l;
        bool use=q<M && mask[e*M+q];
        unsigned m=__ballot_sync(0xffffffff,use);
        int pos=done+__popc(m&((1u<<l)-1u));
        done+=__popc(m);
        if(use && pos<cap){
            int2 ab=matches[e*M+q];
            int i=b.x*K+ab.x, j=b.y*K+ab.y;
            float3 x=bearing(kp[i],pp[b.x],foc[b.x]);
            float3 y=bearing(kp[j],pp[b.y],foc[b.y]);
            x={inner(x,R[3*e]),inner(x,R[3*e+1]),inner(x,R[3*e+2])};
            float g=inner(x,y),u=inner(t[e],x),v=inner(t[e],y);
            float3 c={x.y*y.z-x.z*y.y,x.z*y.x-x.x*y.z,x.x*y.y-x.y*y.x};
            float d=inner(c,c);
            float zi=(g*v-u)/d,zj=(v-g*u)/d;
            if(d>1.e-4f && zi>0.f && zj>0.f){
                float h=fminf(1.f,100.f*d);
                int id=2*(e*cap+pos);
                insert(id,i,b.y,zi,h,head,a);
                insert(id+1,j,b.x,zj,h,head,a);
                ++valid;
            }
        }
    }
    for(int d=16;d;d/=2)valid+=__shfl_down_sync(0xffffffff,valid,d);
    if(!l)number[e]=valid;
}
// For observations of one feature in image i, each baseline contributes
// (x_i+x_j)/2 to the coarse solve. Subtracting the feature mean cancels
// x_i exactly. Assemble the Laplacian over the OTHER images directly.
// The matrix below is four times the normal matrix of the half sums.
__global__ void normal(int n,int N,const int *head,Entry *a,float *mat){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n || !a[r].base)return;
    float total=0.f;
    for(int s=head[a[r].key];s!=-1;s=a[s].next)total+=a[s].h;
    float inv=1.f/fmaxf(1.e-12f,total);
    a[r].inv=inv;
    int i=a[r].other;
    float w=a[r].h*inv;
    for(int s=a[r].next;s!=-1;s=a[s].next){
        int j=a[s].other;
        if(j!=i){
            float b=w*a[s].h;
            atomicAdd(mat+i*N+i,b);
            atomicAdd(mat+j*N+j,b);
            atomicAdd(mat+i*N+j,-b);
            atomicAdd(mat+j*N+i,-b);
        }
    }
}
template<int mode> __global__ void evaluate(int P,int width,const int *head,Entry *a,
                                             const float *x,float *y,float *diag){
    int e=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;
    if(e>=P)return;
    float sum=0.f,mass=0.f;
    for(int p=l;p<width;p+=32){
        int id=width*e+p;
        Entry q=a[id];
        if(!q.base)continue;
        float t=0.f;
        for(int s=head[q.key];s!=-1;s=a[s].next){
            Entry b=a[s];
            t+=b.h*(x[s/width]+(mode?b.z:0.f));
        }
        float diff=(x[e]+(mode?q.z:0.f))-q.inv*t;
        if(mode==2){
            y[id]=q.base*rsqrtf(diff*diff+.0025f);
        }else{
            sum+=q.h*diff;
            mass+=q.h;
        }
    }
    if(mode==2)return;
    for(int d=16;d;d/=2){
        sum+=__shfl_down_sync(0xffffffff,sum,d);
        mass+=__shfl_down_sync(0xffffffff,mass,d);
    }
    if(!l){
        y[e]=mode?-sum:sum;
        if(mode)diag[e]=mass;
    }
}
__global__ void replaceWeights(int n,Entry *a,const float *w){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && a[i].base)a[i].h=w[i];
}
}
API void fs_ratio_begin(int P,int K,int M,int per,const float4 *kp,const float *f,const float2 *pp,
                       const int2 *pairs,const int2 *matches,const unsigned char *ok,const float3 *R,
                       const float3 *t,const float *weights,int *head,ratios::Entry *a,int *nb){
    ratios::fill<<<(P+3)/4,128>>>(P,K,M,per,kp,f,pp,pairs,matches,ok,R,t,weights,head,a,nb);
}
API void fs_ratio_normal(int P,int N,int per,const int *head,ratios::Entry *a,const float *x,
                     float *mat,float *b,float *mass,float *w){
    int n=P*2*per;
    if(w){
        ratios::evaluate<2><<<(P+3)/4,128>>>(P,per*2,head,a,x,w,nullptr);
        ratios::replaceWeights<<<(n+255)/256,256>>>(n,a,w);
    }
    ratios::normal<<<(n+255)/256,256>>>(n,N,head,a,mat);
    ratios::evaluate<1><<<(P+3)/4,128>>>(P,per*2,head,a,x,b,mass);
}
API void fs_ratio_apply(int P,int per,const int *head,ratios::Entry *a,const float *x,float *b){
    ratios::evaluate<0><<<(P+3)/4,128>>>(P,per*2,head,a,x,b,nullptr);
}
