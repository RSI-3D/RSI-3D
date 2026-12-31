#pragma once
#include "blend.cuh"
#include "moments.cuh"

// Estimate the distribution of spherical harmonics only along lines of
// sight which see this Gaussian. Write as planes for coalesced updates.
template<bool higher> __global__ void accumulateDirection(int n, Camera cam, const Data data,
                                     Workspace w, Schedule s){
    if(s.failed && unsigned(*w.count)>unsigned(w.capacity))return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || !w.visible[i])return;
    float hit=__high2float(w.grad[i].extra)*64.f;
    if(!(hit>0.f))return;
    float weight=__powf(fminf(hit,4096.f),.78f);
    float3 point=xyz(data.param.pos[i]);
    if constexpr(higher){
        if(s.covariance==2){
            float z=dot(cam.z,point)+cam.trans.z;
            float focal=cam.fx*(cam.filter<.1f?2.f:1.f);
            directions::save(n,i,normalize3(point-cam.center),weight,logf(focal/fmaxf(.01f,z)),s.angular);
            return;
        }
    }
    float x[15];
    basis(normalize3(point-cam.center),3,x);
    float* d=s.angular+i;
    d[0]+=weight;
    float z=dot(cam.z,point)+cam.trans.z;
    float focal=cam.fx*(cam.filter<.1f?2.f:1.f);
    d[22*n]+=weight*logf(focal/fmaxf(.01f,z));
    // The compact path needs three second moments along each axis.
    // The visible-ray objective uses the rest of the covariance too.
    #pragma unroll
    for(int j=0;j<15;j++)d[(j+1)*n]+=weight*x[j];
    int p=16;
    #pragma unroll
    for(int j=0;j<3;j++){
        #pragma unroll
        for(int k=0;k<=j;k++)d[(p++)*n]+=weight*x[j]*x[k];
    }
    if constexpr(higher){
        p=23;
        #pragma unroll
        for(int j=3;j<15;j++){
            #pragma unroll
            for(int k=0;k<=j;k++)d[(p++)*n]+=weight*x[j]*x[k];
        }
    }
}
