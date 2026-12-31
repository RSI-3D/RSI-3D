// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Camera-averaged energy and the effect of removing a splat distinguish
// coverage from detail. Change only the encoder's copy. Keep the solver
// on its own temporal path and make the packet selector see every change.
struct ShapeControl {float bias,high,low,move,conserve,fade,scale;};
__global__ void splitBandwidth(int n,const float *src,float *p,const float2 *cost,const float *act,
                   const Angular *a,float *hist,float var,int t,ShapeControl s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float *v=src+i;float *w=p+i;
    float2 m=cost[i];
    float contrast=m.y/(m.x+.00025f);
    float detail=contrast/(contrast+.011f);
    float motion=__saturatef(.16f*act[i]);
    float gate=detail;
    if(t){
        float memory=s.fade*(1.f-.68f*motion);
        gate+=(hist[i]-gate)*memory;
    }
    hist[i]=gate;
    float dz=s.low+(s.high-s.low)*gate+s.move*motion;
    float mass=0.f;
    if(s.conserve!=0.f){
        // Ratio of projected areas before and after the footprint change.
        // Preserve optical thickness over area, including the 0.24 floor.
        float3 x=a->axis[0],y=a->axis[1],z={x.y*y.z-x.z*y.y,x.z*y.x-x.x*y.z,x.x*y.y-x.y*y.x};
        float3 view=offset({v[0],v[n],v[n*2]},a->center,1.f);
        float depth=fmaxf(.5f,angularDot(z,view));
        float3 gx=offset(x,z,bound(angularDot(x,view)/depth,-1.f,1.f));
        float3 gy=offset(y,z,bound(angularDot(y,view)/depth,-1.f,1.f));
        float blur=fmaxf(1.e-13f,var)*depth*depth;
        Ellipse e=projectEllipse(v,n,quat(v,n),gx,gy,0.f);
        float area=e.det(),c=blur*(e.xx+e.yy);
        float ratio=s.scale*s.scale*__expf(2.f*dz);
        float r=sqrtf((area+c+blur*blur)/(area*ratio*ratio+c*ratio+blur*blur));
        float logit=v[13*n];
        float depth0=__logf(1.f+__expf(bound(logit,-9.f,9.f)));
        float diff=__logf(fmaxf(1.e-7f,__expf(depth0*bound(r,.5f,2.f))-1.f))-bound(logit,-9.f,9.f);
        mass=s.conserve*bound(diff,-.75f,.75f);
    }
    w[13*n]=v[13*n]+mass+s.bias;
    #pragma unroll
    for(int j=6;j<9;j++)w[j*n]=v[j*n]+dz;
}
extern "C" int adaptShape(int n,const float *src,float *dst,const float2 *cost,const float *act,
                      const Angular *ang,float *hist,float var,int t,const ShapeControl *c){
    splitBandwidth<<<(n+255)/256,256>>>(n,src,dst,cost,act,ang,hist,var,t,*c);
    return int(cudaGetLastError());
}
