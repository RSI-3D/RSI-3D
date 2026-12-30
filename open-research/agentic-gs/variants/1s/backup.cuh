#pragma once
#include "walsh.cuh"
// The final dense solve is paced by the clock. During optimization,
// maintain a low-cost online estimate in the same representation for
// the bases that the dense pass might not reach.
__global__ void updateBasis(Camera cam,Workspace w,Lens lens,Schedule s){
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int v=blockIdx.y*blockDim.y+threadIdx.y;
    if(u>=s.cols||v>=s.rows)return;
    auto cell=s.backup+(v*s.cols+u)*s.channels;
    float4 adj=*cam.offset;
    int plane=cam.width*cam.height;
    float a=cell[0]==-128?0.f:.53f,b=1.f-a;
    float sx=s.phase&1?1.f:-1.f, sy=s.phase&2?1.f:-1.f;
    float ar=0,ab=0,red[4],blue[4];
    auto qt=[](float x){return (signed char)max(-127,min(127,__float2int_rn(x)));};
    auto decode=[](int q){float u=q-7;return u*fabsf(u)*.52f;};
    auto encode=[](float x){return max(0,min(14,7+__float2int_rn(copysignf(sqrtf(fabsf(x)/.52f),x))));};
    #pragma unroll
    for(int k=0;k<4;k++){
        int x=min(cam.width-1,2*u+(k&1)), y=min(cam.height-1,2*v+(k>>1));
        int j=y*cam.width+x;
        float3 raw={float(cam.image[j]),float(cam.image[j+plane]),float(cam.image[j+2*plane])};
        float3 target=lens.compensate(cam,raw,x,y);
        target=target+xyz(adj)+(target-float3{.45f,.45f,.45f})*adj.w;
        float4 p=w.colors[j];
        float3 d=target-xyz(p);
        float m=512.f*(.3f*d.x+.55f*d.y+.15f*d.z)*__saturatef(2.f-2.f*p.w);
        red[k]=1024.f*(d.x-d.y);
        blue[k]=1024.f*(d.z-d.y);
        ar+=red[k]*.25f;
        ab+=blue[k]*.25f;
        float dc=cell[k];
        if(s.basis>=2){
            float v=int(cell[k]&63)-32;
            dc=v*fabsf(v)*(1.f/7.55f);
        }
        int tag=0;
        if(s.basis==3){
            int code=(unsigned char)cell[6+k]|(((unsigned char)cell[k]>>6)<<8);
            float3 g=walsh::decode(code);
            float diff=m-dc-(g.x*sx+g.y*sy+g.z*sx*sy);
            float gx=a?.94f*g.x+.15f*diff*sx:0.f;
            float gy=a?.94f*g.y+.15f*diff*sy:0.f;
            float xy=a?.90f*g.z+.11f*diff*sx*sy:0.f;
            code=walsh::encode(gx,gy,xy);
            tag=code>>8;
            cell[6+k]=code&255;
        }else if(s.basis){
            unsigned c=(unsigned char)cell[6+k];
            float gx=decode(c&15),gy=decode(c>>4);
            float diff=m-dc-(gx*sx+gy*sy);
            gx=a?.94f*gx+.175f*diff*sx:0.f;
            gy=a?.94f*gy+.175f*diff*sy:0.f;
            cell[6+k]=encode(gx)|(encode(gy)<<4);
        }
        float value=a*dc+b*m;
        cell[k]=s.basis>=2?(tag<<6)+32+max(-31,min(31,__float2int_rn(copysignf(sqrtf(fabsf(value)*7.55f),value)))):qt(value);
    }
    if(s.basis){
        #pragma unroll
        for(int k=0;k<3;k++){
            unsigned c=(unsigned char)cell[10+k];
            float r=a*walsh::chroma(c&15)+b*walsh::contrast(red,k);
            float z=a*walsh::chroma(c>>4)+b*walsh::contrast(blue,k);
            cell[10+k]=walsh::quant(r)|(walsh::quant(z)<<4);
        }
    }else{
        auto chroma=cell+6;
        #pragma unroll
        for(int k=0;k<4;k++){
            unsigned c=(unsigned char)chroma[k];
            float r=a*decode(c&15)+b*(red[k]-ar);
            float z=a*decode(c>>4)+b*(blue[k]-ab);
            chroma[k]=encode(r)|(encode(z)<<4);
        }
    }
    cell[4]=qt(a*cell[4]+b*ar);
    cell[5]=qt(a*cell[5]+b*ab);
    if(!s.basis)for(int k=0;k<3;k++)cell[10+k]=0;
}
