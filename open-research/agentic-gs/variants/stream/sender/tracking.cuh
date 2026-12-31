// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Motion proposal from current and previous RGB only. The flow grid is
// evaluated only inside the change budget. Estimation uses two scales.
namespace track {
struct Pyramid {
    float *coarse,*fine;
    int w,h;
    D float get(int c,int x,int y,bool hi) const {
        int W=hi?2*w:w,H=hi?2*h:h;
        return (hi?fine:coarse)[(c*H+min(H-1,max(0,y)))*W+min(W-1,max(0,x))];
    }
};

__global__ void luminance(Pyramid p,const uchar3* rgb,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,c=blockIdx.z;
    if(x>=p.w||y>=p.h) return;
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        int xx=4*x+(j%2)*2,yy=4*y+(j/2)*2;
        float s=0.f;
        #pragma unroll
        for(int k=0;k<4;k++){
            uchar3 v=rgb[(c*h+min(h-1,yy+k/2))*w+xx+k%2];
            s+=.25f*(v.x+v.z)+.5f*v.y;
        }
        p.fine[((c*p.h+y)*2+j/2)*2*p.w+2*x+j%2]=s*.25f;
        sum+=s;
    }
    p.coarse[(c*p.h+y)*p.w+x]=sum*(1.f/16);
}

D unsigned reduce(unsigned x){
    #pragma unroll
    for(int s=16;s;s>>=1) x=min(x,__shfl_xor_sync(MASK,x,s));
    return x;
}
D float subpixel(float x,float center,float z){
    return fminf(.5f,fmaxf(-.5f,.5f*(x-z)/fmaxf(.02f,x+z-2*center)));
}
D float err(float x,float y){
    return fminf(35.f,fabsf(x-y));
}
__global__ void patch(Pyramid prev, Pyramid next, const long long *tiles, float4 *flow, int cols,int rows){
    int g=blockIdx.x,c=blockIdx.y,tid=threadIdx.x;
    int id=tiles[c*(gridDim.x/4)+g/4];
    if(id<0)return;
    int x=2*(id%cols)+(g%2),y=2*(id/cols)+(g%4)/2;
    int u=2*x+1,v=2*y+1;
    __shared__ float base[64],search[16*16];
    __shared__ unsigned cost[4];
    __shared__ float second[32];
    // 11x11 candidate translations at quarter scale, 6x6 robust SAD.
    if(tid<36) base[tid]=prev.get(c,u-3+tid%6,v-3+tid/6,false);
    #pragma unroll
    for(int k=tid;k<16*16;k+=128)
        search[k]=next.get(c,u-8+k%16,v-8+k/16,false);
    __syncthreads();
    int a=min(120,tid),dx=a%11-5,dy=a/11-5;
    float score=0;
    #pragma unroll
    for(int i=0;i<36;++i)
        score+=err(base[i],search[(a/11+i/6)*16+a%11+i%6]);
    score+=.18f*36.f*(abs(dx)+abs(dy));
    unsigned best=reduce((__float2uint_rn(score*128.f)<<8)|a);
    if(!(tid%32)) cost[tid/32]=best;
    __syncthreads();
    if(tid>=32) return;
    a=min(min(cost[0],cost[1]),min(cost[2],cost[3]))&255;
    dx=2*(a%11-5);dy=2*(a/11-5);
    // Refine at half scale, explicitly testing no motion.
    int j=min(tid,24),tx=tid>=25?0:dx+j%5-2,ty=tid>=25?0:dy+j/5-2;
    float s=0;
    int pu=2*u,pv=2*v;
    #pragma unroll 4
    for(int k=0;k<64;++k){
        int xx=pu-4+k%8,yy=pv-4+k/8;
        float l=prev.get(c,xx,yy,true);
        float r=next.get(c,xx+tx,yy+ty,true);
        s+=err(l,r);
    }
    s*=1.f/64;
    second[tid]=s;
    s+=.07f*(abs(tx)+abs(ty));
    int k=reduce((__float2uint_rn(s*2048.f)<<8)|tid)&255;
    __syncwarp();
    if(tid) return;
    float2 motion={};
    float zero=second[25],loss=second[k],weight=0.f;
    if(k<25 && zero>loss){
        int px=k%5, py=k/5;
        motion.x=2.f*(dx+px-2+(px>0 && px<4?subpixel(second[k-1],loss,second[k+1]):0.f));
        motion.y=2.f*(dy+py-2+(py>0 && py<4?subpixel(second[k-5],loss,second[k+5]):0.f));
        weight=__saturatef((zero-loss-.6f)*.32f)*__saturatef((zero-loss)*2.f/(zero+1.f));
        weight*=__saturatef(1.5f-.06f*loss);
    }
    flow[(c*2*rows+y)*2*cols+x]={motion.x,motion.y,weight,zero};
}

struct TrainingCam {
    float view[12],center[3],fx,fy,cx,cy,t,scale,ref;
    D float3 axis(int j) const {return {view[4*j],view[4*j+1],view[4*j+2]};}
};
// The field is sparse as in B 329. The warp solver, luminance
// alignment and motion hypothesis test are adapted from C 246.
constexpr float PHOTO_WEIGHT = .025f;
constexpr float WARP_COST = 1.6f;
constexpr float ALIGN = .82f;
constexpr float PRIOR = .83f;
constexpr float PREDICT = .40f;
constexpr float STILL = .19f;
constexpr float BLIND = 1.40f;
constexpr float DEPTH_GATE = 0.f;
constexpr float SUPPORT_GAIN = 1.f;
constexpr float STILL_OBS = .0f;
constexpr float SMOOTH_FLOW = .0f;

D float sq(float a) {return a*a;}
D float sum_all(float a) {
    #pragma unroll
    for(int j=16;j;j>>=1) a+=__shfl_xor_sync(MASK,a,j);
    return a;
}
D float3 crossprod(float3 a,float3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
// A warp represents one Gaussian. Each camera supplies two linearized equations
// in the three unknowns of the displacement. A small prior prevents the solution
// from departing along a viewing ray when most of the cameras are occluded.
D float3 solve(float3 x,float3 y,float u,float v,float weight,float3 prior,float ridge){
    float xx=sum_all(weight*(x.x*x.x+y.x*y.x));
    float yy=sum_all(weight*(x.y*x.y+y.y*y.y));
    float zz=sum_all(weight*(x.z*x.z+y.z*y.z));
    float xy=sum_all(weight*(x.x*x.y+y.x*y.y));
    float xz=sum_all(weight*(x.x*x.z+y.x*y.z));
    float yz=sum_all(weight*(x.y*x.z+y.y*y.z));
    float reg=(xx+yy+zz)*ridge+.001f;
    float3 a={xx+reg,xy,xz},b={xy,yy+reg,yz},c={xz,yz,zz+reg};
    float3 g={sum_all(weight*(x.x*u+y.x*v)),sum_all(weight*(x.y*u+y.y*v)),
              sum_all(weight*(x.z*u+y.z*v))};
    g=g+reg*prior;
    float3 p=crossprod(b,c);
    float inv=1.f/fmaxf(1.e-10f,mix3(p,a));
    return inv*float3{mix3(g,p),mix3(g,crossprod(c,a)),mix3(g,crossprod(a,b))};
}

// Values and image-space derivatives of the half-resolution interpolant.
// Derivative units are full-resolution sensor pixels.
D float3 grayJac(const float *image,int w,float x,float y){
    int u=int(x),v=int(y);
    float a=x-u,b=y-v;
    const float* p=image+v*w+u;
    float dx=p[1]-p[0],dy=p[w]-p[0];
    float cross=p[w+1]-p[w]-dx;
    return {p[0]+a*dx+b*dy+a*b*cross,.5f*(dx+b*cross),.5f*(dy+a*cross)};
}
// One robust photometric correction in world coordinates. Each warp evaluates
// five samples in each view, then solves a shared 3x3 normal equation.
D float3 alignLuma(int cam,int w,int h,const float* prev,const float* cur,
                   float2 pixel,float reliability,float3 Jx,float3 Jy,float3 v){
    int sw=w/2,sh=h/2;
    float x=.5f*pixel.x-.5f,y=.5f*pixel.y-.5f;
    float u=x+.5f*mix3(Jx,v),t=y+.5f*mix3(Jy,v);
    float a=0,b=0,c=0,e=0,f=0;
    if(reliability>0.f && x>2 && x<sw-3 && y>2 && y<sh-3 &&
       u>2 && u<sw-3 && t>2 && t<sh-3){
        #pragma unroll
        for(int k=0;k<5;k++) {
            float dx=(k==0)-(k==1),dy=(k==2)-(k==3);
            float3 lhs=grayJac(prev+cam*sw*sh,sw,x+dx,y+dy);
            float3 rhs=grayJac(cur+cam*sw*sh,sw,u+dx,t+dy);
            float d=lhs.x-rhs.x;
            float gx=.5f*(lhs.y+rhs.y),gy=.5f*(lhs.z+rhs.z);
            // Downweight the aperture problem, photometric outliers and
            // gradients which change sign between the registered patches.
            float norm=16.f+gx*gx+gy*gy;
            float err=d*d+.4f*(sq(lhs.y-rhs.y)+sq(lhs.z-rhs.z));
            float w=reliability/(norm+err);
            a+=w*gx*gx;b+=w*gx*gy;c+=w*gy*gy;e+=w*d*gx;f+=w*d*gy;
        }
    }
    float3 gx=a*Jx+b*Jy, gy=b*Jx+c*Jy;
    float xx=sum_all(Jx.x*gx.x+Jy.x*gy.x),xy=sum_all(Jx.x*gx.y+Jy.x*gy.y),xz=sum_all(Jx.x*gx.z+Jy.x*gy.z);
    float yy=sum_all(Jx.y*gx.y+Jy.y*gy.y),yz=sum_all(Jx.y*gx.z+Jy.y*gy.z),zz=sum_all(Jx.z*gx.z+Jy.z*gy.z);
    float3 g=e*Jx+f*Jy;
    g={sum_all(g.x),sum_all(g.y),sum_all(g.z)};
    float ridge=.06f*(xx+yy+zz)+.1f;
    float3 A={xx+ridge,xy,xz},B={xy,yy+ridge,yz},C={xz,yz,zz+ridge};
    float3 p=crossprod(B,C);
    float inv=1.f/fmaxf(1.e-9f,mix3(p,A));
    float3 dv=inv*float3{mix3(p,g),mix3(g,crossprod(C,A)),mix3(g,crossprod(A,B))};
    return (ALIGN*rsqrtf(1.f+mix3(dv,dv)*4800.f))*dv;
}

// Score displacement hypotheses by robust photometric agreement at exactly
// the same support around the previous projection. Units are 8-bit luma.
D float warpLoss(int cam,int w,int h,const float *prev,const float *cur,float2 pixel,
                 float3 x,float3 y,float3 d){
    float px=pixel.x*.5f-.5f,py=pixel.y*.5f-.5f;
    float u=px+.5f*mix3(x,d),v=py+.5f*mix3(y,d);
    int sw=w/2,sh=h/2;
    if(px<2||py<2||px>=sw-3||py>=sh-3)return 0.f;
    if(u<2||v<2||u>=sw-3||v>=sh-3)return 12.f;
    float error=0;
    #pragma unroll
    for(int r=0;r<5;r++){
        float sx=(r==0)-(r==1),sy=(r==2)-(r==3);
        float a=grayJac(prev+cam*sw*sh,sw,px+sx,py+sy).x;
        float b=grayJac(cur+cam*sw*sh,sw,u+sx,v+sy).x;
        float delta=fabsf(a-b);
        error+=delta/(1.f+.04f*delta);
    }
    return .2f*error;
}


D float4 sampleFlow(const float4* f,int nx,int ny,float x,float y,float amount){
    float4 val=f[int(y)*nx+int(x)];
    if(amount>0.f){
        x=fmaxf(.0f,x-.5f); y=fmaxf(.0f,y-.5f);
        int u=int(x),v=int(y);
        float wx=x-u,wy=y-v;
        float3 v0={};
        #pragma unroll
        for(int k=0;k<4;k++){
            float4 a=f[min(v+k/2,ny-1)*nx+min(u+k%2,nx-1)];
            float w=(k&1?wx:1.f-wx)*(k>1?wy:1.f-wy);
            v0=v0+(w*a.z)*make_float3(a.x,a.y,1.f);
        }
        float mass=amount*v0.z+(1.f-amount)*val.z;
        float inv=1.f/fmaxf(.001f,mass);
        val.x=inv*(amount*v0.x+(1.f-amount)*val.z*val.x);
        val.y=inv*(amount*v0.y+(1.f-amount)*val.z*val.y);
        val.z=mass;
    }
    return val;
}

// One lane per training view. Compare predicted and observed velocities
// using only patches from the current and preceding RGB groups.
__global__ void move(Buffers buf, float *stable,int n,const TrainingCam *cams,int nc,
                     const float4 *flow,int cols,int rows,float rate,Pyramid prev,Pyramid next,int height,float occ,float visibleMix,float smooth,float gain,
                     float check,float tolerance,float blend,float recover,float unknown){
    int i=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(i>=n)return;
    float* moment=buf.m+VEL*n;
    float *p=buf.p;
    float3 prior=get3(moment,n,i);
    float3 w=get3(p,n,i);
    float3 x={},y={};
    float4 a={};
    float2 pixel={};
    float support=0.f;
    int W=prev.w*4,H=prev.h*4;
    if(lane<nc && p[OP*n+i]>-5.4f){
        const TrainingCam &cam=cams[lane];
        float3 ax=cam.axis(0),ay=cam.axis(1),az=cam.axis(2);
        float dep=mix3(w,az)+cam.view[11];
        float iz=1.f/fmaxf(dep,.2f);
        float nx=(mix3(w,ax)+cam.view[3])*iz,ny=(mix3(w,ay)+cam.view[7])*iz;
        float u=nx*cam.fx+cam.cx,v=ny*cam.fy+cam.cy;
        if(dep>.2f && u>=0 && v>=0 && u<W && v<height){
            pixel={u,v};
            x=(cam.fx*iz)*(ax-nx*az);
            y=(cam.fy*iz)*(ay-ny*az);
            a=sampleFlow(flow+lane*rows*cols,cols,rows,u*.125f,v*.125f,smooth);
            if(check>0.f){
                // Both searches use just the current and last observations.
                // Reverse evidence is sparse. An absent measurement by itself
                // is weak evidence of occlusion, unlike a contradicting match.
                bool missing=a.z<.01f;
                float mx=missing?mix3(x,prior):a.x;
                float my=missing?mix3(y,prior):a.y;
                float uu=u+mx,vv=v+my;
                if(uu>=0.f && vv>=0.f && uu<W && vv<height && (!missing||recover>0.f)){
                    float4 b=sampleFlow(flow+(lane+nc)*rows*cols,cols,rows,uu*.125f,vv*.125f,.88f);
                    float err=sq(mx+b.x)+sq(my+b.y);
                    float agree=1.f/(1.f+err/(tolerance+.055f*(sq(mx)+sq(my))));
                    if(missing){
                        a.x=-b.x;a.y=-b.y;
                        a.z=b.z*recover*(.20f+.8f*agree);
                    }else{
                        float pull=blend*b.z*agree;
                        a.x-=pull*(a.x+b.x);
                        a.y-=pull*(a.y+b.y);
                        a.z*=1.f-check*((1.f-agree)*b.z+unknown*(1.f-b.z));
                    }
                }else a.z*=1.f-check*.5f;
            }
            float gray=prev.get(lane,int(.5f*u),int(.5f*v),true);
            float3 dc=get3(p,n,DC*n+i);
            float luma=127.5f+255.f*Y00*(.25f*(dc.x+dc.z)+.5f*dc.y);
            support=1.f/(1.f+sq((gray-luma)*PHOTO_WEIGHT));
            if(occ>0.f){
                float z=buf.support[(lane*(height/2)+int(.5f*v))*(W/2)+int(.5f*u)];
                float err=fmaxf(0.f,(.10f*z*dep)/fmaxf(.01f,1.f-z)-1.045f);
                support*=.12f+.88f/(1.f+occ*err*err);
            }
            if(visibleMix>0.f){
                // Competition in compositing is more informative than the
                // center-pixel occlusion flag across moving silhouettes.
                float seen=buf.visible[lane*n+i];
                float typical=buf.impact[i].x;
                float weight=(seen+.005f)/(.24f*typical+seen+.01f);
                support*=1.f+visibleMix*(1.28f*weight-1.f);
            }
        }
    }
    float measured=sum_all(a.z*support);
    float visible=sum_all(support);
    float3 motion={};
    float3 pred=PRIOR*prior;
    if(measured>1.15f){
        float weight=support*(a.z>.01f?a.z:STILL_OBS);
        float3 raw=solve(x,y,a.x,a.y,weight,pred,.013f);
        float err=sq(mix3(x,raw)-a.x)+sq(mix3(y,raw)-a.y);
        float robust=weight/(1.f+err/(4.f+.08f*(sq(a.x)+sq(a.y))));
        float3 vel=solve(x,y,a.x,a.y,robust,pred,.009f);
        float supportCount=sum_all(robust*float(a.z>.01f));
        float gate=__saturatef((supportCount-.12f*visible-.4f)*.48f*gain);
        float trust=__saturatef(mix3(vel,prior)/(mix3(vel,vel)+1.e-5f));
        gate=fminf(1.08f,gate+.28f*trust);
        motion=gate*vel+(PREDICT*(1.f-gate))*pred;
        if constexpr(ALIGN>0.f)
            motion=motion+gate*alignLuma(lane,W,H,prev.fine,next.fine,pixel,robust,x,y,motion);
        if constexpr(WARP_COST>0.f){
            float test=support*(.2f+.8f*a.z);
            float scale=WARP_COST/(.2f+sum_all(test));
            float stop=sum_all(test*warpLoss(lane,W,H,prev.fine,next.fine,pixel,x,y,{}))*scale;
            float blind=sum_all(test*warpLoss(lane,W,H,prev.fine,next.fine,pixel,x,y,pred))*scale;
            float track=sum_all(test*warpLoss(lane,W,H,prev.fine,next.fine,pixel,x,y,motion))*scale;
            float best=fminf(track,fminf(stop,blind));
            float previous=BLIND*__expf(best-blind);
            float still=STILL*__expf(best-stop);
            float now=__expf(best-track);
            motion=(1.f/(still+previous+now))*(previous*pred+now*motion);
        }
        motion=fminf(1.f,.45f*rsqrtf(1.e-12f+mix3(motion,motion)))*motion;
    }
    if(!lane){
        moment[i]=motion.x;moment[n+i]=motion.y;moment[2*n+i]=motion.z;
        float3 dw=rate*motion;
        p[i]+=dw.x;p[n+i]+=dw.y;p[2*n+i]+=dw.z;
        stable[i]+=dw.x;stable[n+i]+=dw.y;stable[2*n+i]+=dw.z;
    }
}

extern "C" int trackPoints(const Buffers *b,const uchar3 *rgb,const TrainingCam *cams,
                           int n,int nc,int w,int h,float *now,float *before,
                           const long long *tiles,int k,float4 *flow,float *stable,float rate,float occ,float visibleMix,float smooth,float gain,
                     float check,float tolerance,float blend,float recover,float unknown){
    int wc=w/4,hc=(h+3)/4,off=nc*wc*hc;
    Pyramid next{now,now+off,wc,hc},prev{before,before+off,wc,hc};
    luminance<<<dim3((wc+31)/32,(hc+7)/8,nc),dim3(32,8)>>>(next,rgb,w,h);
    if(k){
        int cols=(w/2+7)/8,rows=(h/2+7)/8;
        CHECK(cudaMemset(flow,0,nc*cols*rows*4*sizeof(float4)));
        patch<<<dim3(k*4,nc),128>>>(prev,next,tiles,flow,cols,rows);
        if(check>0.f){
            float4 *back=flow+nc*cols*rows*4;
            CHECK(cudaMemset(back,0,nc*cols*rows*4*sizeof(float4)));
            patch<<<dim3(k*4,nc),128>>>(next,prev,tiles,back,cols,rows);
        }
        move<<<(n+3)/4,128>>>(*b,stable,n,cams,nc,flow,cols*2,rows*2,rate,prev,next,h,occ,visibleMix,smooth,gain,check,tolerance,blend,recover,unknown);
    }
    CHECK(cudaGetLastError());
    return 0;
}
} // namespace track
