// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Online textures are part of the sealed scene. The training cameras,
// calibration and denoised source views are identical for all query poses.
// A 244 temporal luminance gate, with B 329's source depth channel.
constexpr float HISTORY_RATE = .0015f;
constexpr float CHROMA_GATE = 0.f;
constexpr float PRE_DETAIL = 0.f;
// D. Reuse the multiview change estimate in source denoising
// and in selection of radiance and depth from the committed state.
constexpr float ACTIVITY_CONTEXT = .6f;
constexpr float ACTIVE_GAIN = 1.30f;
constexpr float ACTIVE_GUIDE = .57f;
constexpr float ACTIVE_COHERENCE = .52f;
constexpr float ACTIVE_SPREAD = .55f;
constexpr float DYNAMIC_RATE = .9f;
constexpr float DYNAMIC_CUTOFF = 1.f;
constexpr float DYNAMIC_CAP = 4.f;
constexpr float COLOR_FOLLOW = .35f;
constexpr float STATIC_COLOR = 0.f;
constexpr float DYNAMIC_DETAIL = 0.f;
constexpr float FILTER_CUTOFF = 4.f;
constexpr float FILTER_RANGE = 11.f;
constexpr float FILTER_LUMA = .61f;
constexpr float FILTER_KEEP = .82f;
constexpr float VIEW_POWER = 2.f;
constexpr float VIEW_ANGLE = 8.f;
constexpr float VIEW_OFF = .5f;
constexpr float NEAREST = .0f;
constexpr float EDGE_THRESHOLD = .014f;
constexpr float DEPTH_MATCH = 0.f;
constexpr float DEPTH_TOL = .015f;
constexpr float VISIBLE_ONLY = .0f;
constexpr float ROBUST_MATCH = 0.f;
constexpr float PRIOR_SPREAD = 0.f;
constexpr float VIS_WEIGHT = 1700.f;
constexpr float VIS_TOL = .018f;
constexpr float VIS_FLOOR = .08f;
constexpr float GUIDE = 66.f;
constexpr float Z_RATIO = .0022f;
constexpr float Z_POWER = .15f;
constexpr float Z_EXTRA = .48f;
constexpr float AGREEMENT = .00019f;
constexpr float GUIDANCE = .16f;
constexpr float EDGE_GAIN = .46f;
constexpr float EDGE_POWER = 500.f;
constexpr float SWITCH = 0.f;
constexpr float SMOOTH_CHROMA = .61f;
constexpr float SHARP = .93f;
constexpr float SHARP_LIMIT = 2520.f;
constexpr float SHARP_COARSE = 0.f;
constexpr float LENS_GAIN = 1.f;
constexpr float TINT = 1.f;
constexpr float TRANSFER = .72f;
constexpr float CURVE = 2.f;
constexpr float RELIABILITY = 1.45f;
constexpr float VARIANCE = 50.f;
namespace transfer {
using Tex=cudaTextureObject_t;
constexpr int SOURCES=6;
struct Source {
    float4 x,y,z;
    float cc[12];
    float weight;
    float fx,fy,cx,cy;
};
struct Training {
    float r[12],center[3],fx,fy,cx,cy,time,scale,ref;
    D float3 axis(int j)const{return {r[4*j],r[4*j+1],r[4*j+2]};}
};

D unsigned char quant(float x){return __float2uint_rn(__saturatef(x*(1.f/255.f))*255.f);}
__global__ void smooth(const uchar3 *rgb,ushort4 *history,uchar4 *tex,
                       int w,int lines,int stride,bool start,const float *map,int height,
                       const float *score,const unsigned char *selection,const float *motion){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=lines) return;
    int i=y*w+x;
    uchar3 obs=rgb[i];
    float3 val={float(obs.x),float(obs.y),float(obs.z)};
    float moving=0.f;
    int c=y/height,b=y%height;
    int nx=(w+15)/16,ny=(height+15)/16;
    int tile=(c*ny+b/16)*nx+x/16;
    if(!start){
        ushort4 h=history[i];
        float3 old=(1.f/256.f)*make_float3(h.x,h.y,h.z);
        float3 d=val-old;
        if constexpr(HISTORY_RATE<0.f){
            float delta=fmaxf(fabsf(d.x),fmaxf(fabsf(d.y),fabsf(d.z)));
            val=old+(.025f+.975f*__saturatef((delta-5.f)*(1.f/16)))*d;
        }else{
            float luma=.25f*(d.x+d.z)+.5f*d.y;
            float edge=FILTER_LUMA*fabsf(luma);
            // Four adjacent sensor pixels. Width is divisible by four.
            unsigned lanes=__activemask();
            luma+=__shfl_xor_sync(lanes,luma,1);
            luma+=__shfl_xor_sync(lanes,luma,2);
            float chroma=CHROMA_GATE*fmaxf(fabsf(d.x-d.y),fabsf(d.z-d.y));
            float a=__saturatef((fmaxf(chroma,fmaxf(edge,fabsf(luma)*.25f))-FILTER_CUTOFF)/FILTER_RANGE);
            a=a*a*(3.f-2.f*a);
            moving=fmaxf(a,h.w*(FILTER_KEEP/65535.f));
            float speed=HISTORY_RATE+(.951f-HISTORY_RATE)*fmaxf(a,.55f*moving);
            float activity=selection[tile]?__saturatef((score[tile]-DYNAMIC_CUTOFF)/DYNAMIC_CAP):0.f;
            activity=fmaxf(activity,ACTIVITY_CONTEXT*motion[tile]);
            float current=__saturatef((fmaxf(fabsf(d.x),fmaxf(fabsf(d.y),fabsf(d.z)))-5.f)/16.f);
            // Increase the bandwidth for weak changes adjacent to
            // confident motion, preserving A's stable texture elsewhere.
            speed+=(1.f-speed)*activity*(DYNAMIC_RATE+DYNAMIC_DETAIL*current);
            val=old+speed*d;
            float gray=.25f*(d.x+d.z)+.5f*d.y;
            float3 tint=d-make_float3(gray,gray,gray);
            val=val+((1.f-speed)*(STATIC_COLOR+COLOR_FOLLOW*activity))*tint;
            val={fminf(255.f,fmaxf(0.f,val.x)),fminf(255.f,fmaxf(0.f,val.y)),
                 fminf(255.f,fmaxf(0.f,val.z))};
        }
    }
    history[i]=make_ushort4(__float2uint_rn(val.x*256),__float2uint_rn(val.y*256),
                            __float2uint_rn(val.z*256),__float2uint_rn(moving*65535.f));
    int row0=c*(height/2)+b/2;
    int row1=c*(height/2)+min(height/2-1,max(0,b/2+(b%2?1:-1)));
    int col0=x/2,col1=min(w/2-1,max(0,col0+(x%2?1:-1)));
    float first=.75f*map[row0*(w/2)+col0]+.25f*map[row0*(w/2)+col1];
    float second=.75f*map[row1*(w/2)+col0]+.25f*map[row1*(w/2)+col1];
    float q=.75f*first+.25f*second;
    if constexpr(NEAREST>0.f){
        float observed=map[row0*(w/2)+col0];
        float delta=fabsf(q-observed);
        float nearest=NEAREST*__saturatef((delta-EDGE_THRESHOLD)*100.f);
        q+=nearest*(observed-q);
    }
    tex[y*stride+x]=make_uchar4(quant(val.x),quant(val.y),quant(val.z),quant(q*255.f));
}
// A's restrained inverse filtering before bilinear texture lookup.
D float3 read(uchar4 v){return make_float3(v.x,v.y,v.z);}
__global__ void prefilter(const uchar4 *src,uchar4 *dst,int w,int h,int pitch) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h)return;
    int p=(blockIdx.z*h+y)*pitch+x;
    uchar4 c=src[p];
    float3 v=read(c);
    float3 avg=.25f*(read(src[p-(x>0)])+read(src[p+(x<w-1)])+
                     read(src[p-(y>0)*pitch])+read(src[p+(y<h-1)*pitch]));
    float3 delta=v-avg;
    float gain=PRE_DETAIL*rsqrtf(1.f+.00065f*mix3(delta,delta));
    float3 u=v+gain*delta;
    dst[p]=make_uchar4(quant(u.x),quant(u.y),quant(u.z),c.w);
}

extern "C" int smoothRGB(const uchar3 *rgb,ushort4 *history,uchar4 *tex,
                          int w,int lines,int stride,int start,const float *map,int height,uchar4 *tmp,const float *score,const unsigned char *selection,const float *motion){
    smooth<<<dim3((w+31)/32,(lines+7)/8),dim3(32,8)>>>(rgb,history,PRE_DETAIL>0?tmp:tex,w,lines,stride,start,map,height,score,selection,motion);
    if constexpr(PRE_DETAIL>0.f)
        prefilter<<<dim3((w+31)/32,(height+7)/8,lines/height),dim3(32,8)>>>(tmp,tex,w,height,stride);
    CHECK(cudaGetLastError());
    return 0;
}

D float4 transform(const View &q, float3 src,float t){
    float sx=mix3(src,xyz(q.view[0]))/q.fx, sy=mix3(src,xyz(q.view[1]))/q.fy;
    return {sx,sy,mix3(src,xyz(q.view[2]))-sx*q.cx-sy*q.cy,mix3(src,q.center)+t};
}
D float4 mad(float s,float4 a,float t,float4 b){
    return {s*a.x+t*b.x,s*a.y+t*b.y,s*a.z+t*b.z,s*a.w+t*b.w};
}
__global__ void makeSources(View q,const Training* cameras, const float *colors,int n,Source *src){
    int c=threadIdx.x;
    __shared__ float dist[32];
    if(c<n){
        const Training &cam=cameras[c];
        float3 diff=make_float3(cam.center[0],cam.center[1],cam.center[2])-q.center;
        float a=fmaxf(1.f-mix3(xyz(q.view[2]),cam.axis(2)),0.f);
        dist[c]=mix3(diff,diff)+VIEW_ANGLE*a;
    }
    __syncthreads();
    if(c>=n) return;
    int rank=0;
    for(int j=0;j<n;++j)
        rank+=dist[j]<dist[c]||(dist[j]==dist[c]&&j<c);
    if(rank>=SOURCES)return;
    const Training &cam=cameras[c];
    Source out;
    float4 z=transform(q,cam.axis(2),cam.r[11]);
    out.x=mad(cam.fx,transform(q,cam.axis(0),cam.r[3]),cam.cx,z);
    out.y=mad(cam.fy,transform(q,cam.axis(1),cam.r[7]),cam.cy,z);
    out.z=z;
    out.fx=cam.fx;out.fy=cam.fy;out.cx=cam.cx;out.cy=cam.cy;
    out.weight=2.f*__powf(dist[c]+VIEW_OFF,-VIEW_POWER);
    #pragma unroll
    for(int k=0;k<12;k++)out.cc[k]=colors[12*c+k];
    src[rank]=out;
    reinterpret_cast<int*>(src+SOURCES)[rank]=c;
}
D float3 undo(float3 a,const float *cc){
    float3 b=a-TINT*get3(cc,1,9);
    return b-TINT*(b.x*get3(cc,1,0)+b.y*get3(cc,1,3)+b.z*get3(cc,1,6));
}
D float project(float4 row,float u,float v,float d){
    return row.x*u+row.y*v+row.z+row.w*d;
}
D float sq(float v){return v*v;}

constexpr int EXTRA_GRID = 0;
constexpr int CENTER_GRID = 4;
constexpr float OFFSET_GROWTH = 0.f;
constexpr float PITCH_BLEND = 0.f;
constexpr float Z_OFFSET = 0.f;
constexpr int STEPS=2*CENTER_GRID+1+2*(1+2*EXTRA_GRID);
__global__ void blend(int w,int h,float *image,const float4 *surface,
                      const Source *src,Tex tex,float blendRate,const float *lens,View q,const float *active,int sw,int sh,const float *rear,float multi,float moving,float visible){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    int i=y*w+x,n=w*h;
    float u=x+.5f,v=y+.5f;
    float3 g=get3(image,n,i);
    float4 raw=surface[i];
    float4 dep={raw.w,raw.z,rear[i],raw.y};
    if(!(dep.y>0)) return;
    float3 rgb={};
    float sum=0,reliable=0;
    // One step can be based on a fixed inverse-depth fraction or
    // a disparity in the source closest to the requested pose.
    float baseline=sqrtf(fmaxf(.25f,1.41421356237f*rsqrtf(src[0].weight)-VIEW_OFF));
    float interval=(1.f-PITCH_BLEND)*dep.y*Z_RATIO+PITCH_BLEND*.38f/(q.fx*baseline);
    #pragma unroll 1
    for(int iter=0;iter<STEPS;iter++){
        constexpr int main=2*CENTER_GRID+1;
        if(multi<.5f && iter!=CENTER_GRID)continue;
        int ext=iter-main;
        float center=ext<0?dep.y:(ext<=2*EXTRA_GRID?dep.x:dep.z);
        int k=ext<0?iter-CENTER_GRID:ext%(2*EXTRA_GRID+1)-EXTRA_GRID;
        float offset=float(k)*(1.f+OFFSET_GROWTH*abs(k));
        float d=fmaxf(1.e-5f,center+(offset+Z_OFFSET)*interval);
        float3 val={};
        float valid=0,wt=0,sqsum=0,visibility=0.f,changes=0.f;
        #pragma unroll
        for(int j=0;j<SOURCES;j++){
            Source s=src[j];
            int c=reinterpret_cast<const int*>(src+SOURCES)[j];
            float iz=1.f/fmaxf(1.e-6f,project(s.z,u,v,d));
            float a=project(s.x,u,v,d)*iz,b=project(s.y,u,v,d)*iz;
            float4 sample=tex2D<float4>(tex,a,sh*c+b);
            float3 p=xyz(sample);
            float r=sq((a-s.cx)/s.fx)+sq((b-s.cy)/s.fy)-.4f;
            float3 obs=(1.f/fmaxf(.45f,1.f+r*lens[0]))*undo(p,s.cc);
            bool in=a>=.5f&&b>=.5f&&a<=sw-.5f&&b<=sh-.5f;
            float z=in?s.weight:0.f;
            float err=mix3(obs-g,obs-g)*(1.f/3);
            float expected=d*iz;
            float measured=.10f*sample.w/fmaxf(.001f,1.f-sample.w);
            float e=fmaxf(0.f,measured/fmaxf(.001f,expected)-(1.f+VIS_TOL));
            float vis=VIS_FLOOR+(1.f-VIS_FLOOR)/(1.f+e*e*VIS_WEIGHT);
            vis=1.f-visible*(1.f-vis);
            float diff=fabsf(measured/fmaxf(.001f,expected)-1.f);
            float keep=1.f/(1.f+DEPTH_MATCH*sq(fmaxf(diff-DEPTH_TOL,0.f)));
            constexpr bool adaptive=ACTIVE_GUIDE!=1.f||ACTIVE_GAIN!=1.f||ACTIVE_COHERENCE!=1.f||ACTIVE_SPREAD!=1.f;
            float move=0.f;
            if constexpr(adaptive){
                int nx=(sw+15)/16,ny=(sh+15)/16;
                int tx=max(0,min(nx-1,int(a/16))),ty=max(0,min(ny-1,int(b/16)));
                move=moving*active[(c*ny+ty)*nx+tx];
            }
            float robust=1.f/(1.f+err*GUIDE*(1.f+move*(ACTIVE_GUIDE-1.f)));
            float weight=z*vis*robust*(1.f-ROBUST_MATCH*(1.f-robust))*(.25f+.75f*keep);
            changes+=move*weight;
            visibility+=z*vis;
            val=val+weight*obs;
            sqsum+=weight*mix3(obs,obs);
            wt+=weight;
            valid+=z;
        }
        float denom=1.f/fmaxf(1.e-6f,wt);
        val=denom*val;
        float var=fmaxf(0.f,(sqsum*denom-mix3(val,val))*(1.f/3));
        float delta=mix3(val-g,val-g)*(1.f/3);
        float rel=wt/fmaxf(valid+VISIBLE_ONLY*(visibility-valid),1.e-5f);
        float prior=(ext>=0?Z_EXTRA:1.f)/(1.f+Z_POWER*sq(float(k)));
        if constexpr(PRIOR_SPREAD>0.f){
            if(ext>=0) prior/=1.f+PRIOR_SPREAD*sq((center-dep.y)/dep.y);
        }
        float change=__saturatef(changes*denom);
        float coherence=GUIDANCE*(1.f+change*(ACTIVE_COHERENCE-1.f));
        prior/=1.f+change*(ACTIVE_SPREAD-1.f)*(1.f-prior);
        float likelihood=prior*__powf(rel/(AGREEMENT+var+coherence*delta),CURVE);
        float confidence=__saturatef(RELIABILITY*rel)*__saturatef(valid*2.f)/(1.f+var*VARIANCE);
        confidence*=1.f+change*(ACTIVE_GAIN-1.f);
        sum+=likelihood;
        reliable+=likelihood*confidence;
        rgb=rgb+(likelihood*confidence)*val;
    }
    float3 val=g+(blendRate/fmaxf(1.e-6f,sum))*(rgb-reliable*g);
    float radius=sq((u-q.cx)/q.fx)+sq((v-q.cy)/q.fy)-.4f;
    val=(1.f+LENS_GAIN*radius*lens[0])*val;
    image[i]=__saturatef(val.x);image[n+i]=__saturatef(val.y);image[2*n+i]=__saturatef(val.z);
}

__global__ void details(int w,int h,const float *in,float *out,float sharpen,float chroma){
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h) return;
    int id=(blockIdx.z*h+y)*w+x;
    float b[5]={.0625f,.25f,.375f,.25f,.0625f};
    float val=in[id],low=0,sqval=0;
    #pragma unroll
    for(int j=0;j<5;++j){
        int row=(blockIdx.z*h+min(h-1,max(0,y-2+j)))*w;
        #pragma unroll
        for(int k=0;k<5;k++){
            float v=in[row+min(w-1,max(0,x-2+k))];
            float t=b[j]*b[k];
            low+=v*t;
            sqval+=v*v*t;
        }
    }
    float diff=val-low;
    // Compensate for lost texture while limiting edge ringing
    // near silhouettes. Estimate local variation to control the gain.
    float var=fmaxf(0.f,sqval-low*low);
    float gate=1.f/(1.f+EDGE_POWER*var);
    float gain=EDGE_GAIN+(SHARP-EDGE_GAIN)*gate;
    float lift=gain*diff*rsqrtf(1.f+diff*diff*SHARP_LIMIT);
    if constexpr(SWITCH>0.f)
        lift*=__saturatef(1.f-SWITCH*fabsf(diff));
    if constexpr(SHARP_COARSE>0.f){
        float wide=0;
        #pragma unroll
        for(int j=0;j<5;++j){
            int row=(blockIdx.z*h+min(h-1,max(0,y-4+2*j)))*w;
            #pragma unroll
            for(int k=0;k<5;k++) wide+=in[row+min(w-1,max(0,x-4+2*k))]*b[j]*b[k];
        }
        float mid=low-wide;
        lift+=SHARP_COARSE*mid*rsqrtf(1.f+mid*mid*SHARP_LIMIT);
    }
    lift*=sharpen;
    if constexpr(SMOOTH_CHROMA>0.f){
        float luma=0.f;
        #pragma unroll
        for(int c=0;c<3;c++){
            int idx=(c*h+y)*w+x;
            float cross=.25f*(in[idx-(x>0)]+in[idx+(x<w-1)]+in[idx-w*(y>0)]+in[idx+w*(y<h-1)]);
            luma+=(c==1?.5f:.25f)*(in[idx]-cross);
        }
        float cross=.25f*(in[id-(x>0)]+in[id+(x<w-1)]+in[id-w*(y>0)]+in[id+w*(y<h-1)]);
        lift+=chroma*SMOOTH_CHROMA*(luma-val+cross);
    }
    out[id]=__saturatef(val+lift);
}

// Produce a supervision image at the fit resolution. Preserve the original
// render in b->image for backprop and sample observations at their full size.
extern "C" int superviseFrame(const Options *opts,const View *view,const Buffers *b,
                     const Training *cams, uchar4 *img,int stride,int sh,const float *activity,
                     float multi,float moving,float visible,float blendRate,float sharpen,float chroma){
    int w=opts->w,h=opts->h,n=opts->cams;
    cudaResourceDesc res{};
    res.resType=cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr=img;
    res.res.pitch2D.desc=cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width=opts->sourceW;
    res.res.pitch2D.height=sh*n;
    res.res.pitch2D.pitchInBytes=stride*sizeof(uchar4);
    cudaTextureDesc td{};
    td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
    td.filterMode=cudaFilterModeLinear;
    td.readMode=cudaReadModeNormalizedFloat;
    Tex tex;
    CHECK(cudaCreateTextureObject(&tex,&res,&td,nullptr));
    auto src=reinterpret_cast<Source*>(b->scratch);
    makeSources<<<1,32>>>(*view,cams,b->cc,n,src);
    float *tmp=reinterpret_cast<float*>(src+SOURCES+1);
    CHECK(cudaMemcpyAsync(tmp,b->image,w*h*3*sizeof(float),cudaMemcpyDeviceToDevice));
    blend<<<dim3((w+31)/32,(h+3)/4),dim3(32,4)>>>(w,h,tmp,b->surface,src,tex,blendRate,b->lens,*view,activity,opts->sourceW,sh,b->target,multi,moving,visible);
    CHECK(cudaGetLastError());
    details<<<dim3((w+31)/32,(h+7)/8,3),dim3(32,8)>>>(w,h,tmp,b->target,sharpen,chroma);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(nullptr));
    CHECK(cudaDestroyTextureObject(tex));
    return 0;
}
} // namespace transfer
