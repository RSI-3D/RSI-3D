// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Semi-global initialization adapted from C 246.
// First-frame multi-view matching. Project a uniform inverse-depth lattice,
// aggregate costs in reference patches, then initialize a mixed population of
// coverage and detail points. Images in the texture are stacked by camera.
namespace stereo {
constexpr float P2 = 1.f;
constexpr int P1 = 18;
constexpr float CENTER_WEIGHT = .32f;
constexpr float DETAIL_SCALE = .48f;
constexpr float COVER_SCALE = .78f;
constexpr int PLANES = 128;
constexpr int STRIDE = 4;
constexpr int K = 4;
struct Camera {
    float4 P[3];       // K [R|t] rows
    float3 dx,dy,d0;   // world rays per u and v, world ray at image origin
    float3 origin;
    int near[K];
};
struct Selection{
    float colorMix,diversity,disagreement,depthGain,power,footprint,coverage,trust;
};
struct Params {
    int w,h,sw,sh,nc;
    float focus,step,near;
    const Camera* cams;
    cudaTextureObject_t image;
    Selection select;
};
D float gray(float3 a){ return .299f*a.x+.587f*a.y+.114f*a.z; }
D float dist(float3 a){ return .33333f*(fabsf(a.x)+fabsf(a.y)+fabsf(a.z)); }
D int clampi(int x,int n){return min(n-1,max(0,x));}
__global__ void halve(const uchar3* rgb,uchar4* out,int w,int h,int pitch){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w/2||y>=h/2) return;
    const uchar3* p=rgb+(blockIdx.z*h+2*y)*w+2*x;
    int r=0,g=0,b=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        uchar3 a=p[(j>>1)*w+(j&1)];
        r+=a.x;g+=a.y;b+=a.z;
    }
    out[(blockIdx.z*(h/2)+y)*pitch+x]=make_uchar4((r+2)>>2,(g+2)>>2,(b+2)>>2,128);
}
__global__ void contrast(const uchar4* src,uchar4* dst,int w,int h,int pitch) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int offset=blockIdx.z*h;
    int i=(offset+y)*pitch+x;
    uchar4 rgb=src[i];
    int sum=0;
    #pragma unroll
    for(int k=-2;k<=2;k++){
        #pragma unroll
        for(int l=-2;l<=2;l++){
            uchar4 a=src[(offset+clampi(y+k,h))*pitch+clampi(x+l,w)];
            sum+=a.x+2*a.y+a.z;
        }
    }
    float d=.25f*(rgb.x+2*rgb.y+rgb.z)-.01f*sum;
    rgb.w=clampi(__float2int_rn(128+2.f*d),256);
    dst[i]=rgb;
}
D float4 read(const Params& a,int c,float x,float y) {
    // Coordinates in original pixels, origin at the image corner.
    return tex2D<float4>(a.image,.5f*x,c*(a.h/2)+.5f*y);
}
D float3 ray(const Camera& c,float x,float y) {
    return x*c.dx+y*c.dy+c.d0;
}
D float3 proj(const Camera& c,float3 p) {
    return {mix3(p,xyz(c.P[0]))+c.P[0].w,mix3(p,xyz(c.P[1]))+c.P[1].w,mix3(p,xyz(c.P[2]))+c.P[2].w};
}
D float err(float4 a,float4 b){
    float e=dist(xyz(a)-xyz(b))+.65f*fabsf(a.w-b.w);
    return e/(1.f+e*5.f);
}
__global__ void sweep(Params a,unsigned char *cost) {
    int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,c=blockIdx.y;
    if(i>=a.sw*a.sh) return;
    const Camera& ref=a.cams[c];
    float x=(i%a.sw+.5f)*STRIDE,y=(i/a.sw+.5f)*STRIDE;
    float4 pix=read(a,c,x,y);
    float3 r=ray(ref,x,y);
    float sum[4]={},bad[4]={},best[4]={1,1,1,1};
    #pragma unroll 1
    for(int k=0;k<K;k++) {
        int j=ref.near[k];
        const Camera& v=a.cams[j];
        float3 org=proj(v,ref.origin);
        float3 dir={mix3(r,xyz(v.P[0])),mix3(r,xyz(v.P[1])),mix3(r,xyz(v.P[2]))};
        #pragma unroll
        for(int q=0;q<4;q++){
            float inv=a.near+(lane+q*32)*a.step;
            float3 p=dir+inv*org;
            float u=p.x/p.z,vv=p.y/p.z;
            float4 m=read(a,j,u,vv);
            float e=(p.z>.01f && u>=1 && vv>=1 && u<=a.w-1 && vv<=a.h-1)?err(pix,m):.14f;
            sum[q]+=e;
            bad[q]=fmaxf(bad[q],e);
            best[q]=fminf(best[q],e);
        }
    }
    #pragma unroll
    for(int q=0;q<4;q++) {
        float value=.25f*(sum[q]-.8f*bad[q]+.8f*best[q]);
        cost[(c*a.sh*a.sw+i)*PLANES+q*32+lane]=clampi(__float2int_rn(value*1500.f),256);
    }
}
__global__ void aggregate(Params a,const unsigned char* cost,unsigned char* smoothed){
    int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,c=blockIdx.y;
    if(i>=a.sw*a.sh) return;
    int x=i%a.sw,y=i/a.sw;
    float4 ref=read(a,c,(x+.5f)*STRIDE,(y+.5f)*STRIDE);
    float sums[4]={},ws=0;
    int halfblock=blockIdx.z;
    #pragma unroll 1
    for(int q=0;q<25;q++){
        int u=clampi(x+q%5-2,a.sw),v=clampi(y+q/5-2,a.sh);
        float4 m=read(a,c,(u+.5f)*STRIDE,(v+.5f)*STRIDE);
        float d=dist(xyz(m)-xyz(ref));
        float weight=(.28f+.72f/(1+14.f*d))/(1.f+.47f*((u-x)*(u-x)+(v-y)*(v-y)));
        const unsigned char* p=cost+((c*a.sh+v)*a.sw+u)*PLANES;
        uchar4 costs=reinterpret_cast<const uchar4*>(p)[lane+32*halfblock];
        sums[0]+=weight*costs.x;
        sums[1]+=weight*costs.y;
        sums[2]+=weight*costs.z;
        sums[3]+=weight*costs.w;
        ws+=weight;
    }
    int base=(c*a.sw*a.sh+i)*32+32*halfblock+lane;
    reinterpret_cast<uchar4*>(smoothed)[base]=
        make_uchar4(__float2int_rn(sums[0]/ws),__float2int_rn(sums[1]/ws),
                    __float2int_rn(sums[2]/ws),__float2int_rn(sums[3]/ws));
}

// Four axial paths of semi-global matching. A warp owns one image path and
// one 4-tuple per lane holds all 128 predecessor costs.
template<int DX,int DY,bool first>
__global__ void path(Params a,const uchar4* input,ushort4* totals) {
    int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,c=blockIdx.y;
    constexpr bool horizontal=DX!=0;
    if(i>=(horizontal?a.sh:a.sw)) return;
    int x=horizontal?(DX>0?0:a.sw-1):i;
    int y=horizontal?i:(DY>0?0:a.sh-1);
    int px=(c*a.sh+y)*a.sw+x;
    int len=horizontal?a.sw:a.sh;
    int prev[4]={};int bottom=0;
    float3 old=xyz(read(a,c,STRIDE*(x+.5f),STRIDE*(y+.5f)));
    #pragma unroll 1
    for(int j=0;j<len;j++) {
        int idx=px*32+lane;
        const unsigned char* e=reinterpret_cast<const unsigned char*>(input+idx);
        unsigned short* sum=reinterpret_cast<unsigned short*>(totals+idx);
        float3 cur=xyz(read(a,c,STRIDE*(x+.5f),STRIDE*(y+.5f)));
        int jump=bottom+__float2int_rn(P2*(49.f+170.f/(1.f+26.f*dist(cur-old))));
        old=cur;
        constexpr int slope=P1;
        int left=__shfl_up_sync(MASK,prev[3],1);
        int right=__shfl_down_sync(MASK,prev[0],1);
        if(!lane) left=jump;
        if(lane==31) right=jump;
        int now[4],best=10000;
        #pragma unroll
        for(int q=0;q<4;q++){
            int l=q?prev[q-1]:left,r=q==3?right:prev[q+1];
            now[q]=int(e[q])+min(min(prev[q],jump),min(l,r)+slope)-bottom;
            best=min(best,now[q]);
        }
        bottom=__reduce_min_sync(MASK,best);
        #pragma unroll
        for(int q=0;q<4;q++){
            prev[q]=now[q];
            sum[q]=now[q]+(first?0:sum[q]);
        }
        px+=DY*a.sw+DX;
        x+=DX; y+=DY;
    }
}

__global__ void finish(Params a,const ushort4* totals,float2* estimates){
    int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,c=blockIdx.y;
    if(i>=a.sw*a.sh) return;
    int idx=(c*a.sw*a.sh+i)*32+lane;
    float sums[4];
    #pragma unroll
    for(int q=0;q<4;++q) sums[q]=reinterpret_cast<const unsigned short*>(totals+idx)[q];
    float ws=4.f;
    float left=__shfl_up_sync(MASK,sums[3],1);
    float right=__shfl_down_sync(MASK,sums[0],1);
    float best=1.e6f,z=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        float mid=sums[j];
        if(mid<best) {
            int plane=4*lane+j;
            float l=j?sums[j-1]:left, r=j<3?sums[j+1]:right;
            float offset=plane==0||plane+1==PLANES?0.f:fminf(.5f,fmaxf(-.5f,.5f*(l-r)/fmaxf(.1f,l+r-2*mid)));
            z=a.near+(plane+offset)*a.step;
            best=mid;
        }
    }
    #pragma unroll
    for(int j=16;j;j>>=1){
        float e=__shfl_down_sync(MASK,best,j),p=__shfl_down_sync(MASK,z,j);
        if(e<best){best=e;z=p;}
    }
    if(!lane) estimates[c*a.sw*a.sh+i]={1.f/z,best/(1500.f*ws)};
}

// A local inverse-depth plane. Robust differences reject the other side
// of a depth discontinuity before the least squares normal fit.
D float2 slope(Params a,const float2* depth,int c,int x,int y,float z){
    float xx=2.f,xy=0,yy=2.f,xz=0,yz=0;
    #pragma unroll 1
    for(int j=0;j<25;j++){
        int u=clampi(x+j%5-2,a.sw),v=clampi(y+j/5-2,a.sh);
        float2 p=depth[(c*a.sh+v)*a.sw+u];
        float d=z/p.x-1.f;
        if(fabsf(d)>.065f)continue;
        float x1=u-x,y1=v-y;
        float weight=1.f/(1.f+2500.f*d*d+20.f*p.y);
        xx+=weight*x1*x1;xy+=weight*x1*y1;yy+=weight*y1*y1;
        xz+=weight*x1*d;yz+=weight*y1*d;
    }
    float iz=1.f/((xx*yy-xy*xy)*STRIDE);
    return {iz*(yy*xz-xy*yz),iz*(xx*yz-xy*xz)};
}
__global__ void refine(Params a,const float2* depth,float4* refined){
    int i=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(i>=a.sw*a.sh)return;
    int x=i%a.sw,y=i/a.sw,k=c*a.sw*a.sh+i;
    float2 point=depth[k],r=slope(a,depth,c,x,y,point.x);
    float px=(x+.5f)*STRIDE,py=(y+.5f)*STRIDE;
    const Camera& ref=a.cams[c];
    float3 dir=ray(ref,px,py);
    constexpr int samples=9;
    float cost[samples]={},worst[samples]={};
    #pragma unroll 1
    for(int j=0;j<K;j++){
        int cam=ref.near[j];
        const Camera& v=a.cams[cam];
        float3 origin=proj(v,ref.origin);
        float aggregate[samples]={};
        #pragma unroll 1
        for(int h=0;h<5;h++){
            float dx=2.75f*((h==0)-(h==1)),dy=2.75f*((h==2)-(h==3));
            float x0=fminf(a.w-1.f,fmaxf(1.f,px+dx));
            float y0=fminf(a.h-1.f,fmaxf(1.f,py+dy));
            float3 raydir=dir+dx*ref.dx+dy*ref.dy;
            float3 base={mix3(raydir,xyz(v.P[0])),mix3(raydir,xyz(v.P[1])),mix3(raydir,xyz(v.P[2]))};
            float4 color=read(a,c,x0,y0);
            float inv0=(1.f+dx*r.x+dy*r.y)/point.x;
            #pragma unroll
            for(int q=0;q<samples;q++){
                float inv=inv0+(q-4)*(.32f*a.step);
                float3 pos=base+inv*origin;
                float u=pos.x/pos.z,t=pos.y/pos.z;
                float e=err(color,read(a,cam,u,t));
                if(!(u>=1.f&&t>=1.f&&u<a.w-1&&t<a.h-1&&pos.z>.05f))e=.14f;
                aggregate[q]+=(h==4?.44f:.14f)*e;
            }
        }
        #pragma unroll
        for(int q=0;q<samples;q++){
            cost[q]+=aggregate[q];
            worst[q]=fmaxf(worst[q],aggregate[q]);
        }
    }
    float best=1.e8f;
    int idx=4;
    #pragma unroll
    for(int q=0;q<samples;q++){
        cost[q]=(cost[q]-.85f*worst[q])/3.15f+.00024f*(q-4)*(q-4);
        if(cost[q]<best){idx=q;best=cost[q];}
    }
    float adjust=0;
    #pragma unroll
    for(int q=1;q<samples-1;q++){
        if(idx==q)adjust=.5f*(cost[q-1]-cost[q+1])/fmaxf(.0001f,cost[q-1]+cost[q+1]-2.f*cost[q]);
    }
    float inv=1.f/point.x+(idx-4+adjust)*(.32f*a.step);
    refined[k]={1.f/fmaxf(a.near,inv),.5f*(point.y+best),r.x,r.y};
}

D unsigned hash(unsigned x){
    x ^= x >> 16;x *= 0x7feb352du;x ^= x >> 15;x *= 0x846ca68bu;return x^(x>>16);
}
struct Candidate {
    float3 position;
    float scale;
    float3 dc;
    float opacity;
    float4 quaternion;
};
__global__ void select(Params a,const float4* estimates,float* score,Candidate* points,float* coverage) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(i>=a.sw*a.sh) return;
    int id=c*a.sw*a.sh+i;
    const Camera& ref=a.cams[c];
    int ix=i%a.sw,iy=i/a.sw;
    float x=(ix+.5f)*STRIDE,y=(iy+.5f)*STRIDE;
    float4 result=estimates[id];
    float3 p=ref.origin+result.x*ray(ref,x,y);
    float3 color=xyz(read(a,c,x,y));
    float contrast=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        float u=x+((j==0)-(j==1))*3.f,v=y+((j==2)-(j==3))*3.f;
        contrast+=.25f*dist(color-xyz(read(a,c,fmaxf(1.f,fminf(a.w-1.f,u)),fmaxf(1.f,fminf(a.h-1.f,v)))));
    }
    float votes=0.f,front=0.f,good=0.f;
    float3 col_sum={};
    float col_weight=0;
    float spread=0,depthSum=0,depthWeight=0;
    const Selection& params=a.select;
    for(int cam=0;cam<a.nc;cam++){
        float3 q=proj(a.cams[cam],p);
        float x1=q.x/q.z,y1=q.y/q.z;
        int u=__float2int_rd(x1/STRIDE),v=__float2int_rd(y1/STRIDE);
        if(q.z<.2f||u<0||v<0||u>=a.sw||v>=a.sh) continue;
        float4 other=estimates[(cam*a.sh+v)*a.sw+u];
        float r=(other.x/q.z-1.f)*32.f;
        float3 test=xyz(read(a,cam,x1,y1));
        float error=dist(test-color);
        float agree=1.f/(1.f+r*r);
        float same=1.f/(1.f+error*error*400.f);
        float reliability=1.f/(1.f+14.f*other.y);
        votes+=agree*(.25f+.75f*same);
        if(r>1.f)front+=(1.f-same)*reliability;
        if(r>-.85f) good+=same*reliability;
        float weight=agree*same;
        col_sum=col_sum+weight*test;
        col_weight+=weight;
        // Reliability of the initial triangulation around the intersection.
        float wk=weight*reliability/(1.f+9.f*r*r);
        depthSum+=wk*r;
        depthWeight+=wk;
        spread+=weight*error*error;
    }
    float support=(.65f*votes+.35f*good);
    float confidence=__saturatef((support-.45f)/5.f)*(.35f+.65f/(1.f+14.f*result.y));
    float safety=(support+.12f)/(support+.12f+2.1f*front);
    confidence*=safety;
    float edge=__saturatef(contrast*12.f);
    // Sample additional details in proportion to gradient and visibility.
    float importance=(.006f+edge*edge+.36f*edge)*(.07f+confidence);
    float random=float(hash(id))*(1.f/4294967296.f);
    float variance=spread/fmaxf(.01f,col_weight);
    float texture=__saturatef(variance*1700.f);
    float diversity=__powf(6.f/(2.f+support),params.diversity);
    importance=__powf(importance,params.power)*diversity*(1.f+params.disagreement*texture);
    score[id]=importance/fmaxf(1.e-6f,random);
    float shift=depthSum/fmaxf(.01f,depthWeight);
    result.x*=1.f+params.depthGain*shift*(1.f/32.f);
    p=ref.origin+result.x*ray(ref,x,y);
    float noise=float(hash(id+1237))*(1.f/4294967296.f);
    coverage[id]=(.18f+confidence)*(.8f+.4f*noise)*(1.f-.6f*edge);
    float size=1.65f-.62f*edge;
    float scale=__logf(result.x*size/a.focus);
    float opacity=-.66f+.94f*confidence-.75f*(1.f-safety);
    float3 avg=(1.f/fmaxf(.01f,col_weight))*col_sum;
    float blend=__saturatef(params.colorMix+params.trust*(confidence-.42f));
    color=color+blend*(avg-color);
    float3 local=ray(ref,x,y);
    float3 du=ref.dx-result.z*local,dv=ref.dy-result.w*local;
    float3 normal=unit(make_float3(du.y*dv.z-du.z*dv.y,du.z*dv.x-du.x*dv.z,du.x*dv.y-du.y*dv.x));
    if(normal.z<0.f)normal=-1.f*normal;
    float f=rsqrtf(2.f+2.f*normal.z);
    float4 quat={f*(1.f+normal.z),-f*normal.y,f*normal.x,0};
    scale+=params.footprint;
    points[id]={p,scale,(1.f/Y00)*(color-float3{.5f,.5f,.5f}),opacity,quat};
}

// Select one reliable base per cell to maintain coverage, even on flat walls.
__global__ void cover(Params a,const float* priority,float* score,Candidate* points) {
    int i=blockIdx.x*8+threadIdx.x/16,local=threadIdx.x%16,c=blockIdx.y;
    int cw=(a.sw+3)/4,ch=(a.sh+3)/4;
    if(i>=cw*ch)return;
    int x=(i%cw)*4+local%4,y=(i/cw)*4+local/4;
    int k=(c*a.sh+y)*a.sw+x;
    float b=x<a.sw&&y<a.sh?priority[k]:-1.f;
    unsigned mask=__activemask();
    #pragma unroll
    for(int j=8;j;j>>=1){
        float v=__shfl_down_sync(mask,b,j,16);
        int id=__shfl_down_sync(mask,k,j,16);
        if(v>b){b=v;k=id;}
    }
    if(!local){
        score[k]=1.e8f;
        points[k].scale+=a.select.coverage;
        points[k].opacity+=.2f;
    }
}
// Populate visibility in all training views, including views
// that have not yet been visited by the incremental global fit.
constexpr float RELAX_DEPTH = 0.f;
constexpr float EDGE_BLEND = 1.f;
__global__ void prime(Params a,const float4* refined,float* support){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    int cam=blockIdx.z;
    if(x>=a.w/2||y>=a.h/2)return;
    float fx=(2*x+1.f)/STRIDE-.5f,fy=(2*y+1.f)/STRIDE-.5f;
    int u=clampi(__float2int_rn(fx),a.sw),v=clampi(__float2int_rn(fy),a.sh);
    float4 d=refined[(cam*a.sh+v)*a.sw+u];
    float z=d.x;
    if constexpr(EDGE_BLEND>0.f){
        float accum=0.f,total=0.f;
        int ix=__float2int_rd(fx),iy=__float2int_rd(fy);
        #pragma unroll
        for(int i=ix;i<=ix+1;i++){
            #pragma unroll
            for(int j=iy;j<=iy+1;j++){
                float q=refined[(cam*a.sh+clampi(j,a.sh))*a.sw+clampi(i,a.sw)].x;
                float e=(q/d.x-1.f)*20.f;
                float weight=(1.f-fabsf(fx-i))*(1.f-fabsf(fy-j))/(1.f+e*e);
                accum+=weight*q;
                total+=weight;
            }
        }
        z+=EDGE_BLEND*(accum/fmaxf(1.e-6f,total)-z);
    }
    float bias=1.f+RELAX_DEPTH*fminf(.2f,d.y);
    support[(cam*(a.h/2)+y)*(a.w/2)+x]=1.f/(1.f+.1f*z*bias);
}
} // stereo

extern "C" int stereoInit(const stereo::Camera* cams,const uchar3* rgb,int w,int h,int nc,float depth,float focus,
                  uchar4 *raw,uchar4 *pixels,int pitch,unsigned char* costs,float2* depths,unsigned char* filtered,ushort4* totals,
                  float* scores,stereo::Candidate* output,float* support,const stereo::Selection *selection){
    using namespace stereo;
    cudaResourceDesc res{};
    res.resType=cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr=pixels;
    res.res.pitch2D.desc=cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width=w/2;
    res.res.pitch2D.height=(h/2)*nc;
    res.res.pitch2D.pitchInBytes=pitch*sizeof(uchar4);
    cudaTextureDesc tex{};
    tex.addressMode[0]=tex.addressMode[1]=cudaAddressModeClamp;
    tex.filterMode=cudaFilterModeLinear;
    tex.readMode=cudaReadModeNormalizedFloat;
    cudaTextureObject_t image;
    CHECK(cudaCreateTextureObject(&image,&res,&tex,nullptr));
    Params a{w,h,w/STRIDE,h/STRIDE,nc,focus,2.38f/(127.f*depth),.08f/depth,cams,image,*selection};
    dim3 threads(32,8),blocks((w/2+31)/32,(h/2+7)/8,nc);
    halve<<<blocks,threads>>>(rgb,raw,w,h,pitch);
    contrast<<<blocks,threads>>>(raw,pixels,w/2,h/2,pitch);
    int n=a.sw*a.sh;
    sweep<<<dim3((n+3)/4,nc),128>>>(a,costs);
    aggregate<<<dim3((n+3)/4,nc,1),128>>>(a,costs,filtered);
    const uchar4* smoothed=reinterpret_cast<uchar4*>(filtered);
    dim3 row((a.sh+3)/4,nc),col((a.sw+3)/4,nc);
    path< 1, 0,true ><<<row,128>>>(a,smoothed,totals);
    path<-1, 0,false><<<row,128>>>(a,smoothed,totals);
    path< 0, 1,false><<<col,128>>>(a,smoothed,totals);
    path< 0,-1,false><<<col,128>>>(a,smoothed,totals);
    finish<<<dim3((n+3)/4,nc),128>>>(a,totals,depths);
    float4* refined=reinterpret_cast<float4*>(filtered);
    refine<<<dim3((n+127)/128,nc),128>>>(a,depths,refined);
    float* coverage=reinterpret_cast<float*>(costs);
    select<<<dim3((n+127)/128,nc),128>>>(a,refined,scores,output,coverage);
    int cells=((a.sw+3)/4)*((a.sh+3)/4);
    cover<<<dim3((cells+7)/8,nc),128>>>(a,coverage,scores,output);
    prime<<<blocks,threads>>>(a,refined,support);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(0));
    CHECK(cudaDestroyTextureObject(image));
    return 0;
}
