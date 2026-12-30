#pragma once
#include "blend.cuh"

// Estimate the distribution of spherical harmonics only along lines of
// sight which see this Gaussian. Write as planes for coalesced updates.
__global__ void accumulateDirection(int n, Camera cam, const Data data,
                                     Workspace w, Schedule s){
    if(s.failed && unsigned(*w.count)>unsigned(w.capacity))return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || !w.visible[i])return;
    float hit=__high2float(w.grad[i].extra)*64.f;
    if(!(hit>0.f))return;
    float weight=__powf(fminf(hit,4096.f),.78f);
    float3 point=xyz(data.param.pos[i]);
    float x[15];
    basis(normalize3(point-cam.center),3,x);
    float* d=s.angular+i;
    d[0]+=weight;
    float z=dot(cam.z,point)+cam.trans.z;
    float focal=cam.fx*(cam.filter<.1f?2.f:1.f);
    d[136*n]+=weight*logf(focal/fmaxf(.01f,z));
    // Metric for center perturbations in units of the visible ellipse.
    // J maps a world offset to pixels. Q is the inverse covariance of
    // the anti-aliased splat. Accumulate the six entries of J^T Q J.
    float iz=1.f/z;
    float3 u=(cam.x-cam.z*((dot(cam.x,point)+cam.trans.x)*iz))*(cam.fx*iz);
    float3 v=(cam.y-cam.z*((dot(cam.y,point)+cam.trans.y)*iz))*(cam.fy*iz);
    float4 q=w.splat[i].shape;
    float t=weight*(.2f+.8f*q.w);
    float3 a=(u*q.x+v*q.y)*t, b=(u*q.y+v*q.z)*t;
    d[137*n]+=a.x*u.x+b.x*v.x;
    d[138*n]+=a.y*u.y+b.y*v.y;
    d[139*n]+=a.z*u.z+b.z*v.z;
    d[140*n]+=a.x*u.y+b.x*v.y;
    d[141*n]+=a.x*u.z+b.x*v.z;
    d[142*n]+=a.y*u.z+b.y*v.z;
    #pragma unroll
    for(int j=0;j<15;j++)d[(j+1)*n]+=weight*x[j];
    int p=16;
    #pragma unroll
    for(int j=0;j<15;j++){
        #pragma unroll
        for(int k=0;k<=j;k++){
            d[p*n]+=weight*x[j]*x[k];
            ++p;
        }
    }
}
