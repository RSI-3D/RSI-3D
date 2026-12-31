#pragma once
// Sparse-to-dense depth initialization from the calibrated training images.
// Pixel coordinates here are centered on integer texels of the reduced image.
namespace stereo {
using U64 = unsigned long long;
constexpr int K=4;
struct Grid {
    int w,h,step,ncams;
    int pitch,height;
    Camera *cams;
    int *nbr;
    uchar4 *images;
    U64 *zbuf;
    int *nearest, *scratch;
    float4 *depth, *tmp;
    float4 *position,*color,*normal;
    cudaTextureObject_t tex;
    __device__ inline int cells() const { return w*h; }
    __device__ inline float2 atlas(int j) const {
        return {float((j%16)*(pitch/16))+.5f,float((j/16)*height)+.5f};
    }
    __device__ inline float4 sample(int j,float u,float v) const {
        float2 off=atlas(j);
        return tex2D<float4>(tex,off.x+u,off.y+v);
    }
    __device__ inline float2 coord(int k) const {
        int x=k%w,y=k/w;
        return {step*(x+.5f)-.5f,step*(y+.5f)-.5f};
    }
};
__device__ inline float sat(float x) {return __saturatef(x);}
__device__ inline float clip(float x,float m) {return fmaxf(-m,fminf(m,x));}
__device__ inline float square(float x) {return x*x;}
__device__ inline float3 ray(Camera c,float2 uv) {
    return c.z+c.x*((uv.x-.5f*(c.width-1))/c.fx)+c.y*((uv.y-.5f*(c.height-1))/c.fy);
}
__device__ inline float3 rotate(Camera c,float3 x) {
    return {dot(c.x,x),dot(c.y,x),dot(c.z,x)};
}
__device__ inline float2 project(Camera c,float3 p) {
    return {p.x*c.fx/p.z+.5f*(c.width-1),p.y*c.fy/p.z+.5f*(c.height-1)};
}
__device__ inline unsigned char byte(float x) {return __float2uint_rn(sat(x)*255);}
__global__ void pack(Grid g) {
    int j=blockIdx.y;
    Camera c=g.cams[j];
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int n=c.width*c.height;
    if(k>=n) return;
    int x=k%c.width,y=k/c.width;
    float r=c.image[k],b=c.image[k+2*n],a=c.image[k+n];
    float l=.28f*r+.57f*a+.15f*b;
    g.images[((j/16)*g.height+y)*g.pitch+(j%16)*(g.pitch/16)+x]={byte(r),byte(a),byte(b),byte(l)};
}
// Estimate pairwise visibility from the training landmark z-buffer.
// One block samples a 16 x 16 lattice across a single image pair. The
// depth tests account for the finite cell size and imperfect geometry.
__global__ void sharedSurface(Grid g,const float4* pos,float* scores){
    int a=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
    Camera A=g.cams[a],B=g.cams[b];
    int x=min(g.w-1,((t&15)*2+1)*g.w/32);
    int y=min(g.h-1,((t>>4)*2+1)*g.h/32);
    int off=a*g.cells();
    int p=g.nearest[off+y*g.w+x];
    float q=0.f;
    if(p>=0){
        int id=int(g.zbuf[off+p]);
        float3 u=xyz(pos[id])-A.center;
        float3 v=xyz(pos[id])-B.center;
        float3 z=rotate(B,v);
        if(z.z>.2f){
            float2 uv=project(B,z);
            int i=__float2int_rd((uv.x+.5f)/g.step);
            int j=__float2int_rd((uv.y+.5f)/g.step);
            if(unsigned(i)<g.w && unsigned(j)<g.h){
                int other=b*g.cells();
                int h=g.nearest[other+j*g.w+i];
                if(h>=0){
                    float d=__uint_as_float(unsigned(g.zbuf[other+h]>>32));
                    float dz=(d-z.z)/fmaxf(z.z,.2f);
                    float visible=1.f/(1.f+100.f*dz*dz);
                    float c=dot(u,v)*rsqrtf(fmaxf(dot(u,u)*dot(v,v),1.e-12f));
                    float theta2=fmaxf(0.f,2.f-2.f*c);
                    float weight=rsqrtf(1.f+32.f*theta2+.00019f/(theta2+.00005f));
                    q=(.36f+.64f*visible)*weight;
                }
            }
        }
    }
    __shared__ float partial[8];
    #pragma unroll
    for(int k=16;k;k>>=1)q+=__shfl_xor_sync(0xffffffff,q,k);
    if(!(t&31))partial[t/32]=q;
    __syncthreads();
    if(!t){
        float s=0.f;
        #pragma unroll
        for(int k=0;k<8;k++)s+=partial[k];
        scores[a*g.ncams+b]=s*(1.f/256);
    }
}

// Choose nearby cameras that see similar directions, favor transverse baselines.
__global__ void neighbors(Grid g,float radius,const float* scores) {
    int j=blockIdx.x;
    Camera c=g.cams[j];
    int lane=threadIdx.x;
    __shared__ float costs[512];
    __shared__ int ids[512];
    int i=lane;
    Camera other=g.cams[min(i,g.ncams-1)];
    float3 d=(other.center-c.center)*(1.f/radius);
    float len=sqrtf(dot(d,d));
    float a=fmaxf(0.f,1.f-dot(c.z,other.z));
    float axial=fabsf(dot(c.z,d));
    float cost=.90f*len+1.6f*a+.38f*axial + .0002f/(.001f+len);
    if(i<g.ncams){
        float shared=scores[j*g.ncams+i]+.23f*scores[i*g.ncams+j];
        cost=.6724f*cost-.2275f*shared;
    }
    if(i==j || i>=g.ncams || len<.001f) cost=1.e7f;
    #pragma unroll 1
    for(int k=0;k<K;k++){
        costs[lane]=cost;
        ids[lane]=i;
        __syncthreads();
        for(int sz=256;sz;sz>>=1) {
            if(lane<sz && costs[lane+sz]<costs[lane]) {
                costs[lane]=costs[lane+sz];
                ids[lane]=ids[lane+sz];
            }
            __syncthreads();
        }
        int chosen=ids[0];
        if(!lane)g.nbr[j*K+k]=chosen;
        float3 r=normalize3(g.cams[chosen].center-c.center);
        cost+=.0331f*fmaxf(0,dot(r,d)/(len+.00001f));
        if(i==chosen)cost=1.e7f;
        __syncthreads();
    }
}
__global__ void sparse(Grid g,int n,const float4 *pos) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>=n) return;
    Camera c=g.cams[j];
    float3 p=rotate(c,xyz(pos[i])-c.center);
    if(p.z<=.2f) return;
    float2 uv=project(c,p);
    int x=__float2int_rd((uv.x+.5f)/g.step),y=__float2int_rd((uv.y+.5f)/g.step);
    if(unsigned(x)>=g.w || unsigned(y)>=g.h) return;
    int idx=j*g.cells()+y*g.w+x;
    atomicMin(g.zbuf+idx,(U64(__float_as_uint(p.z))<<32)|i);
}
__global__ void propagate(Grid g,int stride,const int* in,int *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(k>=g.cells())return;
    int x=k%g.w,y=k/g.w,base=j*g.cells();
    int mind=10000000,best=-1;
    #pragma unroll
    for(int a=-1;a<=1;a++){
        #pragma unroll
        for(int b=-1;b<=1;b++){
            int u=x+a*stride,v=y+b*stride;
            if(unsigned(u)>=g.w || unsigned(v)>=g.h)continue;
            int m=v*g.w+u;
            int t=in ? in[base+m] : (g.zbuf[base+m]!=~U64(0) ? m : -1);
            if(t<0) continue;
            int dx=t%g.w-x,dy=t/g.w-y;
            int dist=dx*dx+dy*dy;
            if(dist<mind){mind=dist;best=t;}
        }
    }
    out[base+k]=best;
}
// A plane is (inverse depth, horizontal and vertical slopes in normalized
// image coordinates, cost), so propagation evaluates a single linear form.
__global__ void planes(Grid g,Model model,float radius) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(k>=g.cells())return;
    Camera c=g.cams[j];
    int idx=j*g.cells()+k;
    int selected=g.nearest[idx];
    float4 plane={1.f/(2.8f*radius),0,0,10};
    if(selected>=0) {
        int id=int(g.zbuf[j*g.cells()+selected]);
        float3 p=xyz(model.pos[id])-c.center;
        float z=dot(c.z,p);
        float3 normal=Rotation(model.quat[id]).z;
        float cos=dot(normal,p)/z;
        float3 logs=xyz(model.scale[id]);
        plane.x=1/z;
        if(logs.z<logs.x-.26f && fabsf(cos)>.28f){
            float3 d=ray(c,g.coord(k));
            float t=dot(d,normal)/cos;
            if(fabsf(t-1)<.24f){
                plane.x=t/z;
                plane.y=dot(c.x,normal)/(cos*z);
                plane.z=dot(c.y,normal)/(cos*z);
            }
        }
    }
    g.depth[idx]=plane;
}
constexpr float gap=2.0f;
struct Reference {
    float4 center;
    float a,b,c,d,texture;
    __device__ void load(Grid g,int j,float2 p){
        center=g.sample(j,p.x,p.y);
        a=g.sample(j,p.x-gap,p.y).w;
        b=g.sample(j,p.x+gap,p.y).w;
        c=g.sample(j,p.x,p.y-gap).w;
        d=g.sample(j,p.x,p.y+gap).w;
        texture=.25f*(fabsf(center.w-a)+fabsf(center.w-b)+fabsf(center.w-c)+fabsf(center.w-d));
    }
};
struct Correspondence {
    float3 d,t,dx,dy;
    float fx,fy,cx,cy;
    int index;
    __device__ void setup(Grid g,int i,Camera r,float3 direction) {
        Camera s=g.cams[i];
        index=i;
        t=rotate(s,r.center-s.center);
        d=rotate(s,direction);
        dx=rotate(s,r.x);
        dy=rotate(s,r.y);
        fx=s.fx; fy=s.fy;
        cx=.5f*(s.width-1); cy=.5f*(s.height-1);
    }
    __device__ float error(Grid g,const Reference &r,float4 plane,float rx,float ry) const {
        float3 pt=d+t*plane.x;
        float inv=1/pt.z;
        float x=pt.x*inv,y=pt.y*inv;
        float u=fx*x+cx,v=fy*y+cy;
        if(!(pt.z>.15f && u>2 && v>2 && u<2*cx-2 && v<2*cy-2))return .6f;
        float3 du=dx+t*plane.y,dv=dy+t*plane.z;
        float ax=(du.x-x*du.z)*fx*rx*inv, ay=(du.y-y*du.z)*fy*rx*inv;
        float bx=(dv.x-x*dv.z)*fx*ry*inv, by=(dv.y-y*dv.z)*fy*ry*inv;
        float4 m=g.sample(index,u,v);
        float a=g.sample(index,u-ax,v-ay).w-r.a;
        float b=g.sample(index,u+ax,v+ay).w-r.b;
        float c=g.sample(index,u-bx,v-by).w-r.c;
        float h=g.sample(index,u+bx,v+by).w-r.d;
        float e=m.w-r.center.w;
        float3 dc=xyz(m)-xyz(r.center);
        float mean=.16f*(a+b+c+h+e);
        float color=fabsf(dc.x)+fabsf(dc.y)+fabsf(dc.z);
        float diff=fabsf(a-mean)+fabsf(b-mean)+fabsf(c-mean)+fabsf(h-mean);
        return .16f*diff+.24f*fabsf(e-mean)+.065f*color+.09f*fabsf(mean);
    }
};

__device__ inline float4 offset(Camera c,float4 p,int dx,int dy,int step){
    p.x-=p.y*(step*dx/c.fx)+p.z*(step*dy/c.fy);
    return p;
}
template<int mode,int N> __global__ void search(Grid g,const float4 *in,float4* out,int stride,float depthStep){
    int k=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(k>=g.cells())return;
    int x=k%g.w,y=k/g.w,idx=j*g.cells()+k;
    Camera c=g.cams[j];
    float2 uv=g.coord(k);
    float3 dir=ray(c,uv);
    Reference r;
    r.load(g,j,uv);
    float4 initial=in[idx],best=initial;
    float4 proposals[N];
    if constexpr(mode==0){
        proposals[0]=initial;
        proposals[1]={initial.x,0,0,0};
    }
    if constexpr(mode==1){
        int shift=(k+j*13+stride)%2;
        #pragma unroll
        for(int l=0;l<4;l++){
            int dx=((l==0)-(l==1))*stride,dy=((l==2)-(l==3))*stride;
            if(shift && stride>1) {int t=dx+dy;dy=dx-dy;dx=t;}
            int u=max(0,min(g.w-1,x+dx)),v=max(0,min(g.h-1,y+dy));
            float4 neighbor=in[idx+u-x+(v-y)*g.w];
            float4 test=offset(c,neighbor,u-x,v-y,g.step);
            proposals[l]=(test.x>.66f*neighbor.x && test.x<1.5f*neighbor.x)?test:neighbor;
        }
    }
    if constexpr(mode==2){
        #pragma unroll
        for(int l=0;l<N;l++){
            float f=(l&1?1.f:-1.f)*depthStep*(l<2?1.f:3.f);
            proposals[l]={initial.x*(1+f),initial.y,initial.z,0};
        }
    }
    float score[N]={};
    float second[N]={},worst[N]={};
    #pragma unroll 1
    for(int h=0;h<K;h++){
        Correspondence s;
        s.setup(g,g.nbr[j*K+h],c,dir);
        #pragma unroll
        for(int l=0;l<N;l++){
            float cost=s.error(g,r,proposals[l],gap/c.fx,gap/c.fy);
            second[l]=fmaxf(second[l],fminf(worst[l],cost));
            worst[l]=fmaxf(worst[l],cost);
            score[l]+=cost;
        }
    }
    #pragma unroll
    for(int l=0;l<N;l++){
        float cost=(score[l]-worst[l]-.85f*second[l])*.46511628f;
        proposals[l].w=cost;
        if(cost<best.w)best=proposals[l];
    }
    if constexpr(mode==2 && N==2){
        if(best.x==initial.x){
            float a=proposals[0].w-initial.w,b=proposals[1].w-initial.w;
            best.x*=1.f+.5f*depthStep*(a-b)/(a+b+1.e-6f);
        }
    }
    out[idx]=best;
}
__device__ inline float random01(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
    return (float(x)+1.f)*2.32830643654e-10f;
}
// Cross-check candidate surface samples with independent depth estimates,
// and prefer textured areas and cells not represented by an input point.
struct Config{
    float voxel,repeat,contrast,trust,loss,support,anchor,floor,mixing,tone,gain,offset;
    float massPower,lod,base,temp,loose,confidence,agreement;
};
constexpr int slots=1<<22;
__device__ inline float3 canonical(float3 c,float2 uv,Camera cam,Lens lens) {
    float x=(uv.x-.5f*(cam.width-1))/cam.width;
    float y=(uv.y-.5f*(cam.height-1))/cam.width,r=x*x+y*y;
    float v=1.f/(1.f+lens.a*(.119f-r)+lens.b*(.022f-r*r));
    float3 d={lens.pedestal,lens.pedestal,lens.pedestal};
    return (c+d)*v-d;
}
__global__ void validate(Grid g,float radius,float scale,float opacity,float texPower,float supportPower,float bias,
            Config cfg,const float *response,Lens lens,unsigned int *best){
    int k=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(k>=g.cells())return;
    Camera c=g.cams[j];
    int idx=j*g.cells()+k;
    float4 plane=g.depth[idx];
    float2 uv=g.coord(k);
    float3 dir=ray(c,uv);
    float z=1.f/plane.x;
    float3 world=c.center+dir*z;
    Reference r;
    r.load(g,j,uv);
    int support=0;
    if(cfg.tone && response) {
        float strength=cfg.tone*fminf(.85f,fmaxf(0.f,response[0]*cfg.gain+cfg.offset));
        lens.a*=strength;
        lens.b*=strength;
    }
    float3 base=cfg.tone?canonical(xyz(r.center),uv,c,lens):xyz(r.center);
    float3 col=base*2.f;
    float w=2;
    #pragma unroll 1
    for(int h=0;h<K;h++){
        int other=g.nbr[j*K+h];
        Camera s=g.cams[other];
        float3 p=rotate(s,world-s.center);
        float2 q=project(s,p);
        int x=__float2int_rd((q.x+.5f)/g.step),y=__float2int_rd((q.y+.5f)/g.step);
        if(p.z<.2f || unsigned(x)>=g.w || unsigned(y)>=g.h) continue;
        int m=y*g.w+x;
        float4 d=g.depth[other*g.cells()+m];
        float2 center=g.coord(m);
        float dep=d.x+d.y*((q.x-center.x)/s.fx)+d.z*((q.y-center.y)/s.fy);
        float err=fabsf(dep*p.z-1);
        float3 obs=xyz(g.sample(other,q.x,q.y));
        float3 diff=obs-xyz(r.center);
        float a=1.f/(1.f+dot(diff,diff)*110);
        if(err<cfg.agreement) support++;
        if(cfg.tone)obs=canonical(obs,q,s,lens);
        a*=cfg.mixing;
        col=col+obs*a;
        w+=a;
    }
    int near=g.nearest[idx];
    float dist=near<0 ? 100.f : sqrtf(square(float(near%g.w-k%g.w))+square(float(near/g.w-k/g.w)));
    float texture=fminf(r.texture,.15f);
    float confidence=(.014f+.65f*texture)/(.005f+plane.w);
    float quality=powf(fminf(2.f,confidence),cfg.loss)*powf(.42f+.26f*support,cfg.support);
    float merit=powf(cfg.floor+texture,texPower)*powf(quality,supportPower)
                 *(cfg.anchor+(1.f-cfg.anchor)*sat(dist*.67f));
    float key=powf(merit,cfg.temp)/(-__logf(random01(idx))+.01f);
    bool valid=plane.w<(.037f+.55f*texture)*cfg.loose && (support>=1 || confidence>cfg.confidence) && z>.24f && z<radius*25 && uv.x<c.width-2 && uv.y<c.height-2;
    float3 normal=normalize3(c.x*plane.y+c.y*plane.z+c.z*(plane.x-dot(c.x,dir)*plane.y-dot(c.y,dir)*plane.z));
    if(normal.z<0)normal=normal*(-1.f);
    float size=scale*z/c.fx;
    if(cfg.voxel && valid){
        // Multiscale stochastic sampling. Keep each cell's strongest
        // candidate and discount the others before the global selection.
        float ref=cfg.base?cfg.base*radius:1.f;
        int lod=__float2int_rn(cfg.lod*__log2f(size/ref));
        float inv=(cfg.lod>0?exp2f(-float(lod)/cfg.lod):1.f)/(cfg.voxel*ref);
        uint32_t x=__float2int_rd(world.x*inv);
        uint32_t y=__float2int_rd(world.y*inv);
        uint32_t h=__float2int_rd(world.z*inv);
        uint32_t hash=(x*73856093u)^(y*19349663u)^(h*83492791u)^(uint32_t(lod)*2654435761u);
        int index=hash&(slots-1);
        g.scratch[idx]=index;
        atomicMax(best+index,__float_as_uint(key));
        if(cfg.massPower)atomicAdd(best+slots+index,1u);
    }
    size*=fminf(2.8f,fmaxf(.55f,powf(.073f/(texture+.017f),cfg.contrast)));
    opacity+=cfg.trust*clip(__logf(fmaxf(.1f,quality)),1.1f);
    g.position[idx]=make4(world-dir*(z*bias),valid?key:0.f);
    g.normal[idx]=make4(normal,size);
    g.color[idx]=make4(col*(1.f/w),opacity);
}
__global__ void discount(Grid g,int n,const uint32_t *best,float ratio,float massPower) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && g.position[i].w>0) {
        int id=g.scratch[i];
        float t=__float_as_uint(g.position[i].w)<best[id]?ratio:1.f;
        if(massPower)t*=powf(1.f+float(best[id+slots]),-massPower);
        g.position[i].w*=t;
    }
}

__global__ void gather(Grid g,const int *ids,int count,Model model,int offset,float thin) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    int idx=ids[k],i=k+offset;
    float4 normal=g.normal[idx],color=g.color[idx];
    float r=sqrtf(.5f*(1+normal.z));
    float a=logf(normal.w);
    model.pos[i]=make4(xyz(g.position[idx]),color.w);
    model.quat[i]={r,-normal.y*(.5f/r),normal.x*(.5f/r),0};
    model.scale[i]={a,a,a-thin,0};
    model.dc[i]=make4((xyz(color)-float3{.5f,.5f,.5f})*(1.f/c0),0);
}

} // namespace stereo
#include "calibration.cuh"
extern "C" int matchDepth(const Camera* host,int views,const Data *data,int n,
        float radius,int step,int width,int height,void* camBuf,void* aux,void* packBuf,
        void* src,void* output,float scale,float opacity,int rounds,float texture,float support,float bias,
        void* scratch,float* result,float linear,float quartic,float pedestal,const stereo::Config* opt,uint32_t *best) {
    using namespace stereo;
    int nx=width/step,ny=height/step;
    Grid g={nx,ny,step,views,16*width,height};
    int count=nx*ny*views;
    g.cams=(Camera*)camBuf;
    g.nbr=(int*)(g.cams+views);
    cudaMemcpyAsync(g.cams,host,views*sizeof(Camera),cudaMemcpyHostToDevice);
    g.images=(uchar4*)packBuf;
    g.zbuf=(U64*)aux;
    g.nearest=(int*)(g.zbuf+count);
    g.scratch=g.nearest+count;
    g.depth=(float4*)src;
    g.tmp=g.depth+count;
    g.position=(float4*)output;
    g.color=g.position+count;
    g.normal=g.color+count;
    cudaResourceDesc res={};
    res.resType=cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr=g.images;
    res.res.pitch2D.desc=cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width=g.pitch;
    res.res.pitch2D.height=height*((views+15)/16);
    res.res.pitch2D.pitchInBytes=g.pitch*4;
    cudaTextureDesc tex={};
    tex.filterMode=cudaFilterModeLinear;
    tex.readMode=cudaReadModeNormalizedFloat;
    tex.addressMode[0]=cudaAddressModeClamp;
    tex.addressMode[1]=cudaAddressModeClamp;
    int status=cudaCreateTextureObject(&g.tex,&res,&tex,nullptr);
    if(status!=0)return status;
    cudaMemsetAsync(g.zbuf,0xff,count*8);
    pack<<<dim3((width*height+255)/256,views),256>>>(g);
    sparse<<<dim3((n+255)/256,views),256>>>(g,n,data->param.pos);
    dim3 grid((nx*ny+127)/128,views);
    propagate<<<grid,128>>>(g,1,nullptr,g.nearest);
    for(int s : {2,4,8,16,8,4,2,1}){
        propagate<<<grid,128>>>(g,s,g.nearest,g.scratch);
        auto tmp=g.nearest;g.nearest=g.scratch;g.scratch=tmp;
    }
    // Reuse plane scratch. There are four floats per stereo cell.
    if(4*nx*ny<views){ cudaDestroyTextureObject(g.tex);return -1; }
    float *scores=(float*)g.tmp;
    sharedSurface<<<dim3(views,views),256>>>(g,data->param.pos,scores);
    neighbors<<<views,512>>>(g,radius,scores);
    planes<<<grid,128>>>(g,data->param,radius);
    search<0,2><<<grid,128>>>(g,g.depth,g.tmp,0,0);
    if(rounds>0) {
        search<1,4><<<grid,128>>>(g,g.tmp,g.depth,3,0);
        search<2,4><<<grid,128>>>(g,g.depth,g.tmp,0,.026f);
    }
    search<1,4><<<grid,128>>>(g,g.tmp,g.depth,1,0);
    search<2,4><<<grid,128>>>(g,g.depth,g.tmp,0,.0085f);
    if(rounds>1) {
        search<1,4><<<grid,128>>>(g,g.tmp,g.depth,1,0);
        search<2,2><<<grid,128>>>(g,g.depth,g.tmp,0,.005f);
    }
    search<2,2><<<grid,128>>>(g,g.tmp,g.depth,0,.0029f);
    if(rounds>2){
        search<1,4><<<grid,128>>>(g,g.depth,g.tmp,1,0);
        search<2,2><<<grid,128>>>(g,g.tmp,g.depth,0,.0012f);
    }
    if(scratch)
        calibration::fit(g,data->param,n,scratch,result,linear,quartic,pedestal);
    if(best)cudaMemsetAsync(best,0,slots*sizeof(uint32_t)*(opt->massPower?2:1));
    Lens lens={linear,quartic,pedestal,0.f};
    validate<<<grid,128>>>(g,radius,scale,opacity,texture,support,bias,*opt,result,lens,best);
    if(best)discount<<<(count+255)/256,256>>>(g,count,best,opt->repeat,opt->massPower);
    status=cudaDeviceSynchronize();
    cudaDestroyTextureObject(g.tex);
    return status;
}
extern "C" void gatherSeeds(void* output,int cells,const int* ids,int n,int offset,const Data* data,float thin) {
    stereo::Grid g={};
    g.position=(float4*)output;
    g.color=g.position+cells;
    g.normal=g.color+cells;
    stereo::gather<<<(n+127)/128,128>>>(g,ids,n,data->param,offset,thin);
}

namespace distant {
__global__ void estimate(const Camera *cams, int n, const float4 *depth, const int *nearest,
        int nx,int ny,int step,float4 *out,int count,float radius,float distance,
        float width,float cutoff,float opacity,float maxSD,float edge,float light){
    // Approximately equal-area directions on a sphere, with center at the
    // mean training pose. Estimate one background color per direction
    // favoring observations with a distant plane and few nearby landmarks.
    __shared__ float3 center;
    if(!threadIdx.x){
        float3 m={};
        for(int j=0;j<n;j++) m=m+cams[j].center;
        center=m*(1.f/n);
    }
    __syncthreads();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float y=1.f-2.f*(i+.5f)/count;
    float r=sqrtf(fmaxf(0.f,1.f-y*y));
    float a=6.2831853f*float(double(i)*.618033988749895-floor(double(i)*.618033988749895));
    float3 dir={__sinf(a)*r,y,__cosf(a)*r};
    float size=radius*distance*width*sqrtf(12.56637f/count);
    float3 p=center+dir*(radius*distance);
    float3 color={};
    float votes=0.f,views=0.f,weight=0,second=0;
    for(int j=0;j<n;j++){
        Camera cam=cams[j];
        float3 pt=stereo::rotate(cam,p-cam.center);
        if(pt.z<.2f)continue;
        float2 uv=stereo::project(cam,pt);
        int u=__float2int_rn(uv.x),v=__float2int_rn(uv.y);
        if(unsigned(u)>=nx*step || unsigned(v)>=ny*step)continue;
        int x=u/step,yy=v/step;
        int idx=x+nx*(yy+ny*j);
        int near=nearest[idx];
        float disparity=depth[idx].x;
        float range=__saturatef(2.4f-6.6f*radius*disparity);
        float dx=x-near%nx,dy=yy-near/nx;
        float lack=near<0?1.f:__saturatef(.040f*(dx*dx+dy*dy)-.32f);
        float prior=range+.56f*lack*(1.f-range);
        float w=prior*prior+.008f;
        int pitch=cam.width*cam.height;
        int k=u+cam.width*v;
        float3 c={cam.image[k],cam.image[k+pitch],cam.image[k+2*pitch]};
        if(edge){
            float green=c.y;
            const __half *j=cam.image+pitch;
            float dist=fabsf(green-float(j[min(u+2,cam.width-1)+cam.width*v]))+
                       fabsf(green-float(j[max(u-2,0)+cam.width*v]))+
                       fabsf(green-float(j[u+cam.width*min(v+2,cam.height-1)]))+
                       fabsf(green-float(j[u+cam.width*max(v-2,0)]));
            float trust=1.f/(1.f+edge*dist*dist);
            w*=trust;
            prior*=trust;
        }
        color=color+c*w;
        second+=dot(c,c)*w;
        weight+=w;
        views+=1.f;
        votes+=prior;
    }
    float3 norm=dir.z<0.f?dir*(-1.f):dir;
    float inv=1.f/fmaxf(.001f,weight);
    float var=(second-dot(color,color)*inv)*(inv/3.f);
    float intensity=(color.x+color.y+color.z)*(inv/3.f);
    bool reliable=(!maxSD || var<maxSD*maxSD) && intensity>=light;
    out[i]=make4(p,(reliable && views>=2.f && votes>=cutoff*views)?1.f:0.f);
    out[i+count]=make4(color*(1.f/fmaxf(.001f,weight)),opacity);
    out[i+2*count]=make4(norm,size);
}
}
extern "C" void distantSeeds(const Camera *cams,int n,float4 *depth,uint64_t *table,
              int nx,int ny,int step,float4 *out,int count,float radius,
              float distance,float width,float cutoff,float opacity,float maxSD,float edge,float light){
    const int *nearest=(const int*)(table+nx*ny*n);
    distant::estimate<<<(count+127)/128,128>>>(cams,n,depth,nearest,nx,ny,step,out,count,radius,distance,width,cutoff,opacity,maxSD,edge,light);
}
