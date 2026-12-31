#pragma once
// Motion coefficients in nearby cameras need not vary monotonically.
// Compute ordinary kriging weights with a small diagonal noise term.
// Use a separate pose metric from the one for lighting and exposure.
namespace local_color {
constexpr int MotionBases=12;
constexpr float forwardScale=.271f;
constexpr float rightScale=.165f;
constexpr float distancePower=.70f;
constexpr float regularity=.269f;
constexpr float signedMix=1.f;

DEV float distance(const Basis& a,const Basis& b,float invRadius){
    float3 t=sub(a.eye,b.eye),z=sub(a.z,b.z),x=sub(a.x,b.x);
    return (dot(t,t)*invRadius*invRadius+dot(z,z)*forwardScale*forwardScale+dot(x,x)*rightScale*rightScale);
}
DEV void predict(Settings f,const float* view,const float* eye){
    constexpr int threads=256;
    __shared__ float distances[1024],minimum[8],values[MotionBases],g[MotionBases],weights[MotionBases];
    __shared__ int index[8],ids[MotionBases];
    int t=threadIdx.x;
    Basis origin={{view[0],view[4],view[8],0.f},{},{view[2],view[6],view[10],0.f},{eye[0],eye[1],eye[2],0.f}};
    for(int j=t;j<f.n;j+=threads)
        distances[j]=f.omit==j+1?1.e16f:distance(f.basis[j],origin,f.iradius);
    __syncthreads();
    int count=min(MotionBases,f.n-int(f.omit>0));
    for(int j=0;j<count;j++){
        float d=1.e18f;
        int id=0;
        for(int i=t;i<f.n;i+=threads)if(distances[i]<d){d=distances[i];id=i;}
        #pragma unroll
        for(int k=0;k<2;k++){
            if(!k || t<32){
                if(k){
                    d=t<8?minimum[t]:1.e18f;
                    id=t<8?index[t]:0;
                }
                #pragma unroll
                for(int delta=16;delta;delta/=2){
                    float b=__shfl_down_sync(0xffffffff,d,delta);
                    int i=__shfl_down_sync(0xffffffff,id,delta);
                    if(b<d){d=b;id=i;}
                }
                if(!k && !(t&31)){minimum[t>>5]=d;index[t>>5]=id;}
            }
            __syncthreads();
        }
        if(!t){
            ids[j]=id;
            distances[id]=1.e18f;
            values[j]=d;
            g[j]=powf(d,distancePower);
        }
        __syncthreads();
    }
    if(t>=32)return;
    if(t<count){
        float h[MotionBases];
        Basis a=f.basis[ids[t]];
        #pragma unroll
        for(int j=0;j<MotionBases;j++){
            int i=min(j,count-1);
            float d=distance(a,f.basis[ids[i]],f.iradius);
            h[j]=g[t]+g[i]-powf(d,distancePower)+(t==i?1.e-7f+regularity*g[0]:0.f);
        }
        float y=1.f;
        unsigned mask=(1u<<count)-1;
        #pragma unroll
        for(int j=0;j<MotionBases;j++){
            if(j<count){
                float inv=1.f/fmaxf(1.e-10f,__shfl_sync(mask,h[j],j));
                float factor=h[j]*inv;
                #pragma unroll
                for(int k=j+1;k<MotionBases;k++){
                    float v=__shfl_sync(mask,h[k],j);
                    h[k]=t==j?inv*v:h[k]-factor*v;
                }
                float rhs=__shfl_sync(mask,y,j);
                y=t==j?rhs*inv:y-factor*rhs;
            }
        }
        weights[t]=y;
    }
    __syncwarp();
    float sum=0.f,prior=0.f;
    for(int j=0;j<count;j++){
        sum+=weights[j];
        if constexpr(signedMix<1.f)prior+=powf(values[j]+1.e-7f,-1.3f);
    }
    float4 acc={};
    for(int j=0;j<count;j++){
        float4 a=f.motion[ids[j]*32+t];
        float u=weights[j]/fmaxf(1.e-12f,sum);
        if constexpr(signedMix<1.f)u=signedMix*u+(1.f-signedMix)*powf(values[j]+1.e-7f,-1.3f)/prior;
        u*=f.warpGain;
        acc.x+=u*a.x;acc.y+=u*a.y;acc.z+=u*a.z;acc.w+=u*a.w;
    }
    f.motion[f.n*32+t]=acc;
}
}

// These two estimators use different pose metrics. They only share the
// read-only camera bases, so independent thread blocks can run together.
__global__ void estimateView(local_color::Settings field,const float* view,const float* eye){
    if(blockIdx.x==0)local_color::query(field,view,eye);
    else local_color::predict(field,view,eye);
}
