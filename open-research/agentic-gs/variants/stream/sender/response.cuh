// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Training-only camera response. Integrate by sampled area, with optional
// bounded influence based on chromatic exposure at white and model slope.
namespace response {
__device__ float warpTotal(float a){
    #pragma unroll
    for(int gap=16;gap;gap/=2)a+=__shfl_xor_sync(0xffffffffu,a,gap);
    return a;
}
__global__ void estimate(const float *table,const float *prior,float *out,int n,
                          int iterations,float temp,float tint,float lum){
    int lane=threadIdx.x;
    float C[4][3],fit[4][3];
    float a=lane<n?prior[lane]:0.f;
    #pragma unroll
    for(int i=0;i<4;i++)
    #pragma unroll
        for(int j=0;j<3;j++)C[i][j]=lane<n?table[lane*12+3*i+j]:0.f;
    float mass=a;
    for(int iter=0;iter<=iterations;iter++){
        float inv=1.f/fmaxf(1.e-6f,warpTotal(mass));
        float cost=1.6e-5f;
        #pragma unroll
        for(int j=0;j<3;j++){
            float delta=0.f;
            #pragma unroll
            for(int i=0;i<4;i++){
                float mu=warpTotal(C[i][j]*mass)*inv;
                fit[i][j]=mu;
                float e=C[i][j]-mu;
                delta+=e;
                if(i!=3)cost+=(.056f/3.f)*e*e;
            }
            cost+=delta*delta/3.f;
        }
        mass=a*rsqrtf(cost);
    }
    if(!lane){
        #pragma unroll
        for(int i=0;i<4;i++){
            float r=fit[i][0],g=fit[i][1],b=fit[i][2];
            float k=(r+g+b)*(lum/3.f),u=(r-b)*(.5f*temp),v=(r+b-2.f*g)*(tint/6.f);
            out[i*3]=k+u+v;
            out[i*3+1]=k-2.f*v;
            out[i*3+2]=k-u+v;
        }
    }
}
extern "C" int estimateResponse(const float *table,const float *prior,float *out,int n,
                                int iterations,float temp,float tint,float lum){
    estimate<<<1,32>>>(table,prior,out,n,iterations,temp,tint,lum);
    return int(cudaGetLastError());
}
}
