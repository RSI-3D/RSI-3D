// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Sender-only feature loss for the projected quantized parameters.
// Edges contribute a signed gradient error and a contrast error.
// A symmetric stencil includes both endpoints so shifts do not bias DC.
namespace details {
D float luma(const float *a,int n,int p){
    return .25f*(a[p]+a[p+2*n])+.5f*a[p+n];
}
D float soft(float v,float e2){ return v*rsqrtf(v*v+e2); }
D float derivative(const Frame& f,int n,int i,int delta,float z,float y){
    const auto& a=*f.angular;
    int j=i+delta;
    float d=z-luma(f.image,n,j);
    float t=y-luma(f.target,n,j);
    float h=t*(1.f+a.gain*rsqrtf(1.f+180.f*t*t));
    float tv=sqrtf(h*h+.000196f),dv=sqrtf(d*d+.000196f);
    float signedGrad=soft(d-h,.000324f);
    float amplitude=soft(dv-tv,.000196f)*(d/dv);
    float q=f.surface[i].y-f.surface[j].y;
    return (signedGrad+a.energy*amplitude)*rsqrtf(1.f+10.f*q*q);
}
D float strength(const Frame& f,int i,int n){
    const auto& a=*f.angular;
    float s=(f.cam>=f.cams?a.virtualEdge:a.realEdge)*f.l1;
    if(f.t<=0.f || !s)return 0.f;
    int x=i%f.w,y=i/f.w;
    if(x<3||x>=f.w-3||y<3||y>=f.h-3)return 0.f;
    float z=luma(f.image,n,i),t=luma(f.target,n,i),sum=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        int delta=(j>=2?f.w:1)*(j%2?-1:1);
        sum+=derivative(f,n,i,delta,z,t);
        sum+=a.coarse*derivative(f,n,i,delta*3,z,t);
    }
    return .25f*s*sum;
}
}
