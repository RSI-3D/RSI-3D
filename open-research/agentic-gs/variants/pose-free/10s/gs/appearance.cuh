#pragma once
#include "walsh.cuh"

namespace local_color {
constexpr int K=5;
constexpr int Candidates=16;
struct Support {
    // Parameters are shared across all cameras and scenes.
    static constexpr float balance=0.830000f;
    static constexpr float axial=0.310000f;
    static constexpr float align=0.500000f;
    static constexpr float blend=0.650000f;
    static constexpr float fov=19.000000f;
    static constexpr float cutoff=0.300000f;
    static constexpr float smooth=32.000000f;
    static constexpr float margin=-8.000000f;
    static constexpr float damping=0.180000f;
    static constexpr float switchdist=0.190000f;
    static constexpr float switchmin=0.025000f;
    static constexpr float depend=0.550000f;
    static constexpr float anglepow=0.230000f;
};
// Approximate the angle between rays towards a common scene point.
// Reduce sensitivity to motion along the optical axis. Balance the
// appearance weights to avoid sampling only one side of the query.
constexpr bool balanced=true;
struct Basis {
    float4 x,y,z,eye;
};
struct Sample {
    float4 x,y,z,eye;
};
struct Neighborhood {
    Sample taps[K];
    float4 exposure;
};
struct Settings {
    cudaTextureObject_t field;
    const Basis *basis;
    const float4 *offsets;
    Neighborhood *active;
    int n,cols,rows;
    float iradius,orient,power,amount,directional,level,exposure;
    float tscale,tbias,coherence,gate,second,mix,scale,occlude,slack,extrude,chroma;
    float local,transport;
    cudaTextureObject_t geometry;
    float2* choice;
    Neighborhood* tiles;
    registration::Frame* frames;
    registration::Frame* interpolation;
    float2* motion;
    const float4* calibration;
    cudaTextureObject_t warp;
    int gridX,gridY;
};
DEV float3 sub(float4 a, float4 b) {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
DEV float3 unit(float3 a){
    float r=rsqrtf(1.e-12f+dot(a,a));
    return {a.x*r,a.y*r,a.z*r};
}
DEV float mul(float4 a,float3 p){
    return a.x*p.x+a.y*p.y+a.z*p.z;
}

// Select nearby camera bases on the GPU. Use both centers and optical
// axes to distinguish views from opposite sides of a surface.
__global__ void query(Settings s,const float *view,const float *center){
    constexpr int threads=256;
    __shared__ float dist[1024];
    __shared__ float mind[32];
    __shared__ int best[32];
    __shared__ int found[Candidates];
    int t=threadIdx.x;
    float4 origin={center[0],center[1],center[2],0};
    float4 zaxis={view[2],view[6],view[10],0};
    float4 xaxis={view[0],view[4],view[8],0};
    for(int j=t;j<s.n;j+=threads){
        Basis b=s.basis[j];
        float3 step=sub(b.eye,origin), z=sub(b.z,zaxis), x=sub(b.x,xaxis);
        float d=dot(step,step)*s.iradius*s.iradius+s.orient*s.orient*(dot(z,z)+.1f*dot(x,x));
        if constexpr(balanced){
            float ax=mul(zaxis,step)*s.iradius;
            d+=s.orient*s.iradius*dot(step,z)-.45f*ax*ax;
        }
        dist[j]=fmaxf(0.f,d)+1.e-7f;
    }
    __syncthreads();
    for(int k=0;k<Candidates;k++){
        float d=1.e20f;
        int id=0;
        for(int j=t;j<s.n;j+=threads)if(dist[j]<d) d=dist[j],id=j;
        #pragma unroll
        for(int pass=0;pass<2;pass++){
            if(!pass || t<32){
                if(pass){
                    d=t<threads/32?mind[t]:1.e20f;
                    id=t<threads/32?best[t]:0;
                }
                #pragma unroll
                for(int offset=16;offset;offset/=2){
                    float alt=__shfl_down_sync(0xffffffff,d,offset);
                    int r=__shfl_down_sync(0xffffffff,id,offset);
                    if(alt<d) d=alt,id=r;
                }
                if(!pass && (t&31)==0)mind[t/32]=d,best[t/32]=id;
            }
            __syncthreads();
        }
        if(!t){
            found[k]=id;
            dist[id]=1.e20f;
            mind[16+k]=d;
        }
        __syncthreads();
    }
    if(t<Candidates) s.choice[t]={float(found[t]),mind[16+t]};
    // Keep the camera exposure constant across the image. Local angular
    // weights for appearance are evaluated after binning the Gaussians.
    if(!t){
        float4 mix={};
        float length=0.f;
        #pragma unroll
        for(int k=0;k<K;k++){
            float4 a=s.offsets[found[k]];
            float weight=k<s.n?powf(mind[16]/mind[16+k],s.power-.05f):0.f;
            length+=weight;
            mix.x+=weight*a.x; mix.y+=weight*a.y; mix.z+=weight*a.z; mix.w+=weight*a.w;
        }
        float u=-s.exposure/length;
        s.active->exposure={mix.x*u,mix.y*u,mix.z*u,mix.w*u};
    }
}

// For a fixed camera, registration is quadratic in bounded inverse depth.
// The constant and linear terms vary smoothly over the sensor. Tabulate
// them every 24 pixels, including a border. The quadratic term is affine
// in image position and can be recovered from just three numbers.
constexpr int spacing=24;
__global__ void coefficients(Settings s,char4* table) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=s.gridX || y>=s.gridY)return;
    int i=blockIdx.z;
    const float4* reg=s.calibration+32*i;
    Basis b=s.basis[i];
    int w=int(2*b.z.w),h=int(2*b.eye.w);
    float u=(2.f*x*spacing-w)/w,v=(2.f*y*spacing-h)/w;
    float2 bias=registration::offset(x*spacing-.5f,y*spacing-.5f,w,h,1.f,reg[0],reg+1,
                                      reinterpret_cast<const float2*>(reg+8));
    float2 slope=depthMotion(u,v,float(h)/w,1.f,reg[5],reg[6],float4{});
    auto pack=[](float x){return (signed char)max(-127,min(127,__float2int_rn(x*127.f)));};
    int index=x+(i&15)*s.gridX+16*s.gridX*(y+(i>>4)*s.gridY);
    table[index]=make_char4(pack(bias.x/5.f),pack(bias.y/5.f),pack(slope.x/2.f),pack(slope.y/2.f));
}
extern "C" int coefficientCache(cudaStream_t stream,Settings s,char4* table){
    coefficients<<<dim3((s.gridX+31)/32,(s.gridY+7)/8,s.n),dim3(32,8),0,stream>>>(s,table);
    return int(cudaGetLastError());
}

// Interpolate only over bases that contain the projected center. Distant
// rays carry less evidence. A weak zero prior limits extrapolation.
DEV float4 correct(const Settings &s, float4 position, const float *eye, float3 color){
    float3 ray=unit({position.x-eye[0],position.y-eye[1],position.z-eye[2]});
    float3 v={};
    float total=0,energy=0,squares=0;
    #pragma unroll 2
    for(int k=0;k<K;k++){
        Sample b=s.active->taps[k];
        float3 r=sub(position,b.eye);
        float z=mul(b.z,r);
        float x=mul(b.x,r)/z+b.x.w;
        float y=mul(b.y,r)/z+b.y.w;
        // Evaluate the original sensor basis at the calibrated coordinates
        // of the surface point. This includes differential parallax.
        if(s.calibration && z>.05f){
            int camera=int(b.z.w);
            float at=(camera&15)*s.gridX+.5f+x*(1.f/spacing);
            float bt=(camera>>4)*s.gridY+.5f+y*(1.f/spacing);
            float4 d=tex2D<float4>(s.warp,at,bt);
            float k=depthBasis(z*s.iradius*(1.f/1.1f));
            float4 curve=s.calibration[camera*32+7];
            float u=(x-b.x.w)/b.x.w, v=(y-b.y.w)/b.x.w;
            x+=5.f*d.x+k*(2.f*d.z+.5f*k*(curve.x+u*curve.z));
            y+=5.f*d.y+k*(2.f*d.w+.5f*k*(curve.y+v*curve.z));
        }
        if(z>.05f && x>=0 && y>=0 && x<2.f*b.x.w && y<2.f*b.y.w && b.eye.w>.006f){
            float u=float((int(b.z.w)&15)*s.cols)+fmaxf(.5f,fminf(s.cols-.5f,x));
            float t=float((int(b.z.w)>>4)*s.rows)+fmaxf(.5f,fminf(s.rows-.5f,y));
            float4 cell=tex2D<float4>(s.field,u,t);
            float cosine=dot(ray,unit(r));
            float w=b.eye.w/(1.f+s.directional*fmaxf(0,2.f-2.f*cosine));
            // Reject illumination corrections projected onto unrelated
            // surfaces using the brightness of the uncorrected model.
            float observed=.30f*color.x+.55f*color.y+.15f*color.z;
            float key=.5f+.5f*cell.w;
            float diff=observed-key;
            float4 aux=tex2D<float4>(s.geometry,.5f*u,.5f*t);
            float z1=__log2f(z*s.iradius*(1.f/1.1f))-aux.x*(127.f/28.f);
            float back=fmaxf(0.f,z1-s.slack);
            float front=fmaxf(0.f,-z1-s.slack);
            float cr=(color.x-color.y)-aux.y*(127.f/220.f);
            float cb=(color.z-color.y)-aux.z*(127.f/220.f);
            float penalty=s.occlude*back*back+s.extrude*front*front;
            w*=rsqrtf(1.f+s.gate*diff*diff+s.chroma*(cr*cr+cb*cb)+penalty);
            float f=1.f+s.local*(aux.w-.36f);
            float d=s.transport*diff*(512.f/127.f);
            cell.x=f*cell.x-d;
            cell.y=f*cell.y-d;
            cell.z=f*cell.z-d;
            float3 delta={cell.x,cell.y,cell.z};
            float d2=dot(delta,delta);
            energy+=w*d2;
            squares+=w*w;
            v.x+=w*cell.x;
            v.y+=w*cell.y;
            v.z+=w*cell.z;
            total+=w;
        }
    }
    float gain=(127.f/512.f)*s.amount/(s.level+(1.f-s.level)*total);
    float mag=dot(v,v);
    // The ratio is the fraction of the second moment explained
    // by disagreement among source colors. Shrink uncertain estimates.
    float spread=fmaxf(0.f,total*energy-mag);
    gain*=1.f+s.coherence*(.40f-spread/(total*energy+.0038f));
    // Concentrated projections have less independent evidence for detail.
    // The sum of squared normalized weights is the inverse effective count.
    float concentration=squares/(total*total+1.e-6f);
    gain*=1.f-0.3500f*(concentration-0.4700f);
    return {gain*v.x,gain*v.y,gain*v.z,total};
}

__global__ void expandBias(const signed char* grid,char4* target,int width,int height,float slope,float dc,float mid,float low,float band,float strength,float shrink,int mode,int channels){
    int u=blockIdx.x*blockDim.x+threadIdx.x, v=blockIdx.y*blockDim.y+threadIdx.y;
    int z=blockIdx.z;
    if(u>=width || v>=height)return;
    const signed char* group=grid+((z*height+v)*width+u)*channels;
    float r=group[4]*.5f,b=group[5]*.5f;
    int x=4*(u+width*(z&15)), y=4*(v+height*(z>>4));
    auto qt=[](float x){ return (signed char)max(-127,min(127,__float2int_rn(x))); };
    float avg=0.f, var=0.f;
    float center[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        float u=int(group[j]&63)-32;
        center[j]=(mode>=2)?u*fabsf(u)*(1.f/7.55f):float(group[j]);
        avg+=center[j]*.25f;
        var+=center[j]*center[j]*.25f;
    }
    var=fmaxf(0.f,var-avg*avg)*(1.f/(512*512));
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned bits=(unsigned char)group[6+j];
        float gx=int(bits&15)-7,gy=int(bits>>4)-7;
        gx*=fabsf(gx)*.52f;
        gy*=fabsf(gy)*.52f;
        float diag=0.f;
        int tag=(unsigned char)group[j]>>6;
        if(mode==3){
            float3 v=walsh::decode(bits|(tag<<8));
            gx=v.x; gy=v.y; diag=v.z;
        }else if(mode==2){
            if(tag==1) diag=gx,gx=0.f;
            if(tag==2) diag=gy,gy=0.f;
        }
        float red=r,blue=b;
        if(mode){
            float sx=(j&1)?1.f:-1.f,sy=(j&2)?1.f:-1.f;
            #pragma unroll
            for(int k=0;k<3;k++){
                unsigned c=(unsigned char)group[10+k];
                float f=.62f*(k==0?sx:k==1?sy:(sx*sy));
                red+=f*walsh::chroma(c&15);
                blue+=f*walsh::chroma(c>>4);
            }
        }
        if(slope<0.f){
            red+=.5f*gx;
            blue+=.5f*gy;
            gx=0.f;
            gy=0.f;
        }
        float speed=(gx*gx+gy*gy)*(1.f/(512*512));
        float illumination=dc*rsqrtf(fmaxf(.1f,1.f+low*var));
        float detail=mid*rsqrtf(fmaxf(.1f,1.f+band*var));
        float amp=slope*rsqrtf(fmaxf(.1f,1.f+strength*var+shrink*speed));
        gx*=amp;
        gy*=amp;
        #pragma unroll
        for(int i=0;i<4;i++){
            float d=(i&1?gx:-gx)+(i&2?gy:-gy)+(i==0||i==3?diag:-diag)*amp;
            float g=illumination*avg+detail*(center[j]-avg)-.3f*red-.15f*blue+d;
            char4 rgb=make_char4(qt(g+red),qt(g),qt(g+blue),0);
            int a=x+(j&1)*2+(i&1), h=y+(j>>1)*2+(i>>1);
            target[h*(64*width)+a]=group[0]==-128?char4{}:rgb;
        }
    }
}
extern "C" void expandField(cudaStream_t stream,const signed char *grid,char4 *target,int n,int w,int h,float slope,float dc,float mid,float low,float band,float strength,float shrink,int mode,int channels) {
    expandBias<<<dim3((w+31)/32,(h+7)/8,n),dim3(32,8),0,stream>>>(grid,target,w,h,slope,dc,mid,low,band,strength,shrink,mode,channels);
}
extern "C" int createField(void *grid, int width,int height,cudaTextureObject_t *out){
    cudaResourceDesc rd={};
    rd.resType=cudaResourceTypePitch2D;
    auto &pitch=rd.res.pitch2D;
    pitch.devPtr=grid;
    pitch.desc=cudaCreateChannelDesc<char4>();
    pitch.width=width;
    pitch.height=height;
    pitch.pitchInBytes=width*4;
    cudaTextureDesc td={};
    td.filterMode=cudaFilterModeLinear;
    td.readMode=cudaReadModeNormalizedFloat;
    td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
    return int(cudaCreateTextureObject(out,&rd,&td,nullptr));
}
extern "C" void closeField(cudaTextureObject_t obj){
    cudaDestroyTextureObject(obj);
}
}
