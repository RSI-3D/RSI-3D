// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Redistribute a fixed capacity toward splats with high 2D gradients.
// Parents and victims are disjoint. Their two children have the parent's
// color and a shorter long axis, shifted symmetrically along that axis.
namespace growth {
__global__ void split(Frame f,const long long* donor,const long long* victim,int k,
                      float *stable,float cutoff){
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=k) return;
    int p=donor[id],v=victim[id],n=f.n;
    // gradSum now holds an immutable pre-split opacity snapshot.
    // The test remains valid even if an empty score tail contains ties.
    if(f.gradSum[v]>cutoff||f.gradSum[p]<=cutoff) return;
    Axes axes(f,p);
    float3 r=axes.s2;
    int axis=r.z>fmaxf(r.x,r.y)?2:(r.y>r.x);
    float s=sqrtf(fmaxf(r.x,fmaxf(r.y,r.z)));
    float alpha=sigmoid(f.p[n*OP+p]);
    float newA=fminf(.97f,1.f-sqrtf(1.f-alpha));
    float logit=__logf(newA/(1.f-newA))+.15f;
    float3 delta=axes.toWorld(make_float3(float(axis==0),float(axis==1),float(axis==2)));
    // Velocity Adam moments are repurposed for correspondence history.
    for(int j=0;j<3;j++) f.m[(VEL+j)*n+v]=0.f;
    for(int j=14;j<=15;j++){
        f.p[j*n+v]=f.p[j*n+p];
        f.m[j*n+v]=0.f;
        f.v[j*n+v]=f.v[j*n+p];
        if(stable)stable[j*n+v]=stable[j*n+p];
    }
    float2 cost=f.impact[p];
    f.impact[p]=f.impact[v]={.36f*cost.x,.36f*cost.y};
    int channels[14]={0,1,2,6,7,8,9,10,11,12,13,17,18,19};
    #pragma unroll
    for(int j=0;j<14;++j){
        int c=channels[j],i=c*n+p,ii=c*n+v;
        float value=f.p[i];
        if(c==OP) value=logit;
        if(c==LOGS+axis)value-=.25f;
        float step=c<3?.50f*s*(c==0?delta.x:(c==1?delta.y:delta.z)):0.f;
        f.p[i]=value-step;f.p[ii]=value+step;
        if constexpr(COMPRESS_ADAM){
            // Reset momentum, retain half the second moment in each child.
            unsigned *mom=reinterpret_cast<unsigned*>(f.m);
            unsigned bits=unsigned(max(0,int(mom[i]>>16)-693))<<16;
            mom[i]=bits;mom[ii]=bits;
        }else{
            f.m[i]=0;f.m[ii]=0;
            f.v[i]*=.5f;f.v[ii]=f.v[i];
        }
        if(stable){
            stable[i]=value-step;
            stable[ii]=value+step;
        }
    }
}
extern "C" int splitPass(const Options *opt,const View *view,const Buffers* buf,
                         const long long* donor,const long long* victim,int k,float* stable,
                         float cutoff){
    Frame f(*opt,*view,*buf);
    split<<<(k+127)/128,128>>>(f,donor,victim,k,stable,cutoff);
    CHECK(cudaGetLastError());
    return 0;
}
} // namespace growth
