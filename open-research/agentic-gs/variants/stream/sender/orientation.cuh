// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Derivative of normalized luminance subband agreement on overlapping
// square neighborhoods. A block sum in the DC direction vanishes. Work
// at two scales so a flat region and a pronounced edge use different gains.
namespace bands {
struct BandParams {float real,virt,magnitude,phase,contrast,diagonal,wide,floor;};
D float3 coeff(const float* p,int n,int i,int r,int skip){
    float a=details::luma(p,n,i),b=details::luma(p,n,i+r);
    float c=details::luma(p,n,i+skip),d=details::luma(p,n,i+skip+r);
    return {.5f*(a+c-b-d),.5f*(a+b-c-d),.5f*(a+d-b-c)};
}
__global__ void response(Frame f,float4 *buffer,BandParams s,int r){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int n=f.w*f.h;
    if(i>=n)return;
    int x=i%f.w,y=i/f.w;
    if(x+r>=f.w||y+r>=f.h){buffer[i]={};return;}
    float3 a=coeff(f.image,n,i,r,r*f.w);
    float3 b=coeff(f.target,n,i,r,r*f.w);
    a.z*=s.diagonal;b.z*=s.diagonal;
    float eps=s.floor,eps2=eps*eps;
    float a2=mix3(a,a),b2=mix3(b,b);
    float da=sqrtf(a2+eps2),db=sqrtf(b2+eps2);
    float cosAB=(mix3(a,b)+eps2)/(da*db);
    float target=db+s.contrast*b2*rsqrtf((b2+eps2)*(1.f+72.f*b2));
    // Contrast: smooth L1 on magnitudes. Phase: derivative of 1-cosine
    // with a constant stabilizing channel on very quiet patches.
    float amp=s.magnitude*details::soft(da-target,eps2);
    float3 delta=(amp/da)*a+(s.phase*eps/da)*((cosAB/da)*a-(1.f/db)*b);
    delta.z*=s.diagonal;
    float g=.125f*(r==1?1.f:s.wide);
    buffer[i]=make_float4(g*(delta.x+delta.y+delta.z),g*(-delta.x+delta.y-delta.z),
                          g*(delta.x-delta.y-delta.z),g*(-delta.x-delta.y+delta.z));
}
__global__ void fold(Frame f,const float4 *buf,float *grad,float factor,int r){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int n=f.w*f.h;
    if(i>=n)return;
    int x=i%f.w,y=i/f.w;
    float g=buf[i].x;
    if(x>=r)g+=buf[i-r].y;
    if(y>=r)g+=buf[i-r*f.w].z;
    if(y>=r && x>=r)g+=buf[i-r*f.w-r].w;
    g*=factor;
    grad[i]+=.75f*g;grad[i+n]+=1.5f*g;grad[i+2*n]+=.75f*g;
}
extern "C" int orient(const Options *opt,const View *view,const Buffers *buf,float4 *tmp,
                      float *grad,const BandParams *s){
    Frame f(*opt,*view,*buf);
    float scale=(f.cam<f.cams?s->real:s->virt)*f.l1;
    if(scale==0.f || f.t<=0.f)return 0;
    int blocks=(f.w*f.h+255)/256;
    response<<<blocks,256>>>(f,tmp,*s,1);
    fold<<<blocks,256>>>(f,tmp,grad,scale,1);
    if(s->wide!=0.f){
        response<<<blocks,256>>>(f,tmp,*s,3);
        fold<<<blocks,256>>>(f,tmp,grad,scale,3);
    }
    return int(cudaGetLastError());
}
}
