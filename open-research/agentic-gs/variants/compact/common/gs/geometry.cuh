#pragma once
// Estimate local sampling density and surface orientation on the *combined*
// reconstruction. Use a bounded interval in Morton order for the neighborhood.
namespace bootstrap {
constexpr int window=124,block=128;
__device__ __forceinline__ float3 fitNormal(float3 u,float3 v,float3 w,float &flat) {
    float3 a=cross3(v,w), b=cross3(w,u), c=cross3(u,v);
    float3 t=a.x>b.y && a.x>c.z ? a : b.y>c.z ? b : c;
    #pragma unroll
    for(int q=0;q<3;q++) t=normalize3(a*t.x+b*t.y+c*t.z);
    float trace=u.x+v.y+w.z;
    float e=dot(t,u*t.x+v*t.y+w*t.z);
    float shape=dot(t,a*t.x+b*t.y+c*t.z)*4.f/(trace*trace+1.e-12f);
    flat=__saturatef((shape-.13f)*2.7f)*__saturatef(1.12f-7.f*e/(trace+1.e-12f));
    return t;
}
__global__ void geometry(int n,Model m, const int *order,int anchors,float adapt,float align,float thin,float adjust){
    __shared__ float3 local[block+2*window];
    int k=blockIdx.x*block;
    for(int a=threadIdx.x;a<block+2*window;a+=block){
        int id=k+a-window;
        local[a]=id>=0 && id<n?xyz(m.pos[id]):float3{1.e8f,1.e8f,1.e8f};
    }
    __syncthreads();
    int i=k+threadIdx.x;
    if(i>=n)return;
    bool anchor=order[i]<anchors;
    float3 center=local[threadIdx.x+window];
    float4 logs=m.scale[i];
    float4 q=m.quat[i];
    float size=__expf(logs.x);
    float a=1.e6f,b=a,c=a,d=a;
    // Three nearest distinct neighbors and the center itself.
    #pragma unroll 8
    for(int j=0;j<=2*window;j++){
        float3 v=local[threadIdx.x+j]-center;
        float f=dot(v,v);
        float g=fmaxf(a,f);a=fminf(a,f);
        float h=fmaxf(b,g);b=fminf(b,g);
        d=fminf(d,fmaxf(c,h));c=fminf(c,h);
    }
    float spacing=sqrtf(fmaxf(1.e-12f,(b+c+d)/3.f));
    float band=fmaxf(size*.32f,fminf(spacing,2.f*size));
    float3 x={},y={},z={},mean={};
    float wt=0.f;
    #pragma unroll 8
    for(int j=0;j<=2*window;j++){
        float3 delta=(local[threadIdx.x+j]-center)*(1.f/band);
        float w=__expf(-dot(delta,delta)*.17f);
        x=x+delta*(delta.x*w);
        y=y+delta*(delta.y*w);
        z=z+delta*(delta.z*w);
        mean=mean+delta*w;
        wt+=w;
    }
    // Estimate the plane from the centered local covariance. Reduce
    // bias from the individual center, especially on sparse planes.
    float bias=.93f/fmaxf(wt,1.f);
    x=x-mean*(bias*mean.x);
    y=y-mean*(bias*mean.y);
    z=z-mean*(bias*mean.z);
    float quality;
    float3 normal=fitNormal(x,y,z,quality);
    quality*=__saturatef((wt-4.f)*.18f);
    float3 old=Rotation(q).z;
    if(dot(normal,old)<0.f) normal=normal*(-1.f);
    float factor=__saturatef(align*quality);
    if(factor>.01f) {
        float3 t=normalize3(old*(1-factor)+normal*factor);
        if(t.z<0) t=t*(-1.f);
        float r=sqrtf(.5f*(1+t.z));
        m.quat[i]={r,-t.y*(.5f/r),t.x*(.5f/r),0};
    }
    float ratio=spacing*(anchor?1.14f:1.23f)/size;
    float scale=logs.x+adapt*__logf(fmaxf(.36f,fminf(anchor?1.08f:1.72f,ratio)));
    float flat=logs.x-logs.z;
    if(anchor)flat=fmaxf(0.f,flat-thin*quality);
    m.scale[i]={scale,scale,scale-flat-thin*quality,0};
    // Bring uncertain stereo points a fraction of the way towards a
    // supported plane. Preserve the original landmark positions.
    if(!anchor && quality>0.f){
        float3 c=center+normal*(.60f*band*quality*dot(normal,mean)/wt);
        m.pos[i].x=c.x;
        m.pos[i].y=c.y;
        m.pos[i].z=c.z;
    }
    // Opacity is not part of the shared position neighborhood.
    if(adjust && !anchor)m.pos[i].w+=adjust*(quality-.45f);
}
}
extern "C" void geometry(int n,const Data *data,const int *ids,int anchors,
                         float adapt,float align,float thin,float adjust){
    bootstrap::geometry<<<(n+127)/128,128>>>(n,data->param,ids,anchors,adapt,align,thin,adjust);
}
