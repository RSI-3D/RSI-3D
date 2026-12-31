// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// LGS1 sender. All history is reconstructed from the actual numeric records.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
namespace codec {
using Byte=unsigned char;
using Bits=unsigned long long;
constexpr int BINS=8192;
constexpr int K=256;
constexpr float SH=.282094792f;
#define D __device__ __forceinline__
#include "angular.cuh"
struct Grid {
    float lo[3], step[3], unit;
    float visPower, floor2, shapeGain, tempGain, motionGain, colorGain;
    float birthGain, actGain, oldGain, minScore;
    float pixelVar,projMix,massMix,motionMix,iterations,bookMix,priceGain,nominal;
    float enableFit,rotSteps,axisPrior,areaPrior,otherView,footScale;
};
struct Record {
    int4 pose; // integer position displacement and logit displacement
    int4 color;
};
struct Item {
    float4 pos, rgb; // requested displacement in code units
    float4 weight; // position, opacity, color, base weight
    float4 scores; // overall distortion, abs, delta, sparse sampling weight
};
struct Buffers {
    const float *p;
    const float2 *cost;
    const float *activity;
    float *q;
    Item *items;
    Record *book;
    int *hist;
    int4 *price;
    Bits *counts, *prefix;
    Byte *body;
    const Angular *angular;
    char4 *feat,*proposal;
    int *featurePrice,*fc,*fp;
    const float *visible,*rig;
};
struct Frame: Buffers,Grid {
    int n,t,k,budget,cams;
    __host__ Frame(const Buffers &b,const Grid &g,int n,int t,int k,int budget):
        Buffers(b),Grid(g),n(n),t(t),k(k),budget(budget){}
};
D float sq(float x){return x*x;}
D float norm3(float x,float y,float z){return x*x+y*y+z*z;}
D float ipow(float x,float p){return __powf(fmaxf(1.e-20f,x),p);}
D float sigmoid(float x){return 1.f/(1.f+__expf(-x));}
D int ui(float x){return min(255,max(0,__float2int_rn(x)));}
D int si(float x){return min(127,max(-128,__float2int_rn(x)));}
D int u16(float x){return min(65535,max(0,__float2int_rn(x)));}
D float dc(float x){return fminf(127.f/56.f,fmaxf(-.5f/SH,x));}
D int axis(const Frame &f,float x,int j){return u16((x-f.lo[j])/f.step[j]);}
D float coord(const Frame &f,int x,int j){return f.lo[j]+x*f.step[j];}
D float col(int x){return .5f+(x-128)*(SH/56.f);}
D int quantC(float c){return ui(56.f*dc(c)+128.f);}
D float4 quat(const float *p,int n) {
    float4 v={p[9*n],p[10*n],p[11*n],p[12*n]};
    float inv=rsqrtf(fmaxf(1.e-20f,v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w));
    return {v.x*inv,v.y*inv,v.z*inv,v.w*inv};
}
D float dot(float4 a,float4 b){return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
D float shape(float4 now,float4 old){
    return 1.f-fminf(1.f,sq(dot(now,old)));
}
D unsigned hash(unsigned i){
    i ^= i>>16; i*=0x7feb352d; i^=i>>15;i*=0x846ca68b;i^=i>>16;return i;
}
D float penalty(float r) {return r/(1.f+.50f*r);}
D float colored(float r,float g,float b){return .24f*norm3(r,g,b)+.28f*sq(.25f*r+.5f*g+.25f*b);}
D Record roundCode(float4 d,float4 c){
    return {{si(d.x),si(d.y),si(d.z),si(d.w)},{si(c.x),si(c.y),si(c.z),0}};
}
D float distance(float4 d,float4 c,float4 w,Record a){
    float x=d.x-a.pose.x, y=d.y-a.pose.y, z=d.z-a.pose.z;
    float r=c.x-a.color.x,g=c.y-a.color.y,b=c.z-a.color.z;
    return w.x*norm3(x,y,z)+w.y*sq(d.w-a.pose.w)+w.z*colored(r,g,b);
}
D int bin(float gain){
    return gain>0.f?max(1,min(BINS-1,6144+__float2int_rd(96.f*__log2f(gain)))):0;
}
// The upper hull of the four available rate/distortion points at each slot.
// Every edge contributes its incremental length to a global slope histogram.
D void price(const Frame &f,int i,float a,float d,float v,int id){
    float pv=v*.25f;
    float pd=fminf(d*.1f,(d-v)/6.f);
    float pa=fminf(a*.05f,fminf((a-v)/16.f,(a-d)*.1f));
    int V=(pv>fmaxf(d*.1f,a*.05f))?bin(pv):0;
    int Dp=(pd>(a-d)*.1f)?bin(pd):0;
    int A=bin(pa);
    f.price[i]={A,Dp,V,id};
    if(V)atomicAdd(f.hist+V,4);
    if(Dp)atomicAdd(f.hist+Dp,V?6:10);
    if(A)atomicAdd(f.hist+A,Dp?10:V?16:20);
}
#include "projected_cost.cuh"
D float lamp(float x,float v) {
    return copysignf(1.f,x)*fminf(fabsf(x),fmaxf(-fabsf(x),v));
}
// Compare the exact previous feature and its rounded replacement on
// the same rays. Separate the variance from the constant offset to
// account for DC already priced in color updates. No held poses enter.
D float angularGain(const Angular &a,float3 dir,const float* p,int n,char4 old,char4 next){
    float sum=0.f,avg=0.f;
    #pragma unroll
    for(int j=0;j<2;j++){
        float pivot1=(j?next.w:next.z)*(1.f/127.f);
        float pivot0=(j?old.w:old.z)*(1.f/127.f);
        float center=angularDot(a.axis[j],dir);
        float w=a.span[j],g=a.strength[j];
        float orig=w*p[(14+j)*n];
        float before=w*(j?old.y:old.x)*(1.f/127.f);
        float after=w*(j?next.y:next.x)*(1.f/127.f);
        float v=0.f,mean=0.f;
        #pragma unroll
        for(int k=0;k<6;k++){
            float d=center+((k&1)?-w:w)*(k<2?.135f:k<4?.54f:1.12f);
            float exact=lamp(d-pivot1,orig);
            float e0=exact-lamp(d-pivot0,before);
            float e1=exact-lamp(d-pivot1,after);
            v+=e0*e0-e1*e1;
            mean+=e0-e1;
        }
        mean*=g/6.f;
        sum+=g*g*(v/6.f)-mean*mean;
        avg+=mean;
    }
    return fmaxf(0.f,sum+.60f*avg*avg);
}

__global__ void propose(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.n;
    if(i>=n)return;
    const float *p=f.p+i,*q=f.q+i;
    float2 obs=f.cost[i];
    float alpha=sigmoid(p[13*n]);
    float act=__saturatef(f.activity[i]*.15f);
    float2 old={q[14*n],q[15*n]};
    bool seen=q[16*n]!=0.f;
    float mass=fmaxf(obs.x,old.x*f.oldGain);
    float del=fmaxf(obs.y,old.y*f.oldGain);
    float contrast=fminf(.22f,del/(mass+1.e-7f))+f.floor2;
    float area=__expf(fminf(3.f,fmaxf(-3.f,p[6*n]+p[7*n]+8.f)));
    float b=seen?sigmoid(q[13*n]):0.f;
    float op=fmaxf(alpha,b);
    float coverage=mass+.007f*op*op*(area+.035f);
    float weight=ipow(coverage,f.visPower)*(1.f+f.actGain*act);
    float impact=weight*contrast;
    float absolute=f.birthGain*impact;
    // New slots cannot be addressed by a residual. Inactive points cost nothing.
    if(!seen || !f.t){
        f.featurePrice[i]=0;
        if(!f.t){
            price(f,i,alpha>.004f?absolute:0.f,0,0,0);
        }else{
            Item s={};s.scores.y=alpha>.004f?absolute:0.f;
            f.items[i]=s;
        }
        return;
    }
    f.featurePrice[i]=0;
    if(f.angular->rate>0.f){
        const Angular &ang=*f.angular;
        float3 dir=ray({p[0],p[n],p[2*n]},ang.center);
        char4 old=f.feat[i];
        char4 next=make_char4(fixed8(p[14*n]),fixed8(p[15*n]),pivot(ang,dir,0),pivot(ang,dir,1));
        f.proposal[i]=next;
        float change=sq((next.x-old.x)*ang.span[0]*ang.strength[0])+sq((next.y-old.y)*ang.span[1]*ang.strength[1]);
        change+=.12f*(sq(fminf(fabsf(next.z-old.z),fabsf(old.x)*ang.span[0]))+
                       sq(fminf(fabsf(next.w-old.w),fabsf(old.y)*ang.span[1])));
        float prior=change*(1.f/(127*127));
        float loss=(.16f*prior+.84f*angularGain(ang,dir,p,n,old,next))*weight*f.tempGain;
        int code=bin(loss/7.f);
        f.featurePrice[i]=code;
        if(code)atomicAdd(f.hist+code,7);
    }
    float4 d{},c{};
    float rel=fabsf(alpha-b)/fmaxf(.001f,op);
    bool different=false;
    float dl=8.f*(fminf(15.875f,fmaxf(-16.f,p[13*n]))-q[13*n]);
    d.w=dl;
    float r2=0.f,ds=0.f,rotError=0.f,scaleError=0.f,roundPos=0.f,roundCol=0.f;
    #pragma unroll
    for(int j=0;j<3;j++){
        float x=p[j*n],z=p[(6+j)*n],color=p[(17+j)*n];
        different |= coord(f,axis(f,x,j),j)!=q[j*n] ||
                     (ui(z*12.f+156.f)-156)/12.f!=q[(6+j)*n] ||
                     col(quantC(color))!=q[(17+j)*n];
        float pc=255.f*(.5f+SH*dc(color)-q[(17+j)*n]);
        float px=(x-q[j*n])/f.unit;
        if(j==0){c.x=pc;d.x=px;}
        if(j==1){c.y=pc;d.y=px;}
        if(j==2){c.z=pc;d.z=px;}
        ds+=sq(z-q[(6+j)*n]);
        r2+=__expf(2.f*z);
        roundPos+=sq(x-coord(f,axis(f,x,j),j));
        roundCol+=sq(.5f+SH*dc(color)-col(quantC(color)));
        scaleError+=sq(z-(ui(z*12.f+156.f)-156)/12.f);
    }
    float4 r=quat(p,n),o=quat(q,n);
    rotError=shape(r,o);
    float invScale=1.f/(.000054f+.42f*r2);
    float absLogit=dl;
    float sh=ds*.68f+rotError*4.f;
    if(f.projMix>0.f||f.massMix>0.f||f.motionMix>0.f){
        footprint(f,p,q,r,o,alpha,b,op,sh,invScale,rel,dl);
        d.w=dl;
    }
    float Eshape=f.shapeGain*impact*penalty(sh);
    float Ep=f.motionGain*impact*invScale;
    float Ec=f.colorGain*weight;
    float Ea=impact*.84f;
    float4 w={Ep*sq(f.unit),Ea*sq(rel/fmaxf(.4f,fabsf(dl))),Ec/(255.f*255.f),weight};
    float move=norm3(d.x,d.y,d.z);
    float E=Ep*sq(f.unit)*move+w.y*sq(dl)+w.z*colored(c.x,c.y,c.z);
    float EaRound=Ep*roundPos+.33333f*Ec*roundCol+Ea*sq((1.f-alpha)*(absLogit-rintf(absLogit))*.125f);
    EaRound+=f.shapeGain*impact*(scaleError*.68f+.000042f);
    float EdRound=distance(d,c,w,roundCode(d,c));
    // Bound the weight of distant outliers while retaining the cost ordering.
    float gain=fminf(1.f,5.f*impact/(E+Eshape+1.e-15f));
    if(op<.0039f)gain=0.f;
    different |= ui(p[13*n]*8.f+128.f)!=int(q[13*n]*8.f+128.f) ||
            ui(r.x*127.f+128)-128!=q[9*n] || ui(r.y*127.f+128)-128!=q[10*n] ||
            ui(r.z*127.f+128)-128!=q[11*n] || ui(r.w*127.f+128)-128!=q[12*n];
    float absSave=different?fmaxf(0.f,E+Eshape-EaRound)*gain:0.f;
    float residual=fmaxf(0.f,E-EdRound)*gain;
    float sample=residual*ipow((float(hash(i+f.t*104729u))+.5f)*(1.f/4294967296.f),-.9f);
    f.items[i]={d,c,w,{E,absSave,residual,sample}};
}
// Stratified importance sample, high-displacement candidates and frequent
// low-amplitude corrections share the packet's one-frame vector dictionary.
__global__ void dictionary(Frame f){
    int j=blockIdx.x, lane=threadIdx.x;
    float best=-1;int index=j;
    for(int i=j+lane*f.k;i<f.n;i+=blockDim.x*f.k){
        float score=f.items[i].scores.w;
        if(score>best){best=score;index=i;}
    }
    __shared__ int slot[128];
    __shared__ float merit[128];
    slot[lane]=index;merit[lane]=best;
    __syncthreads();
    #pragma unroll
    for(int h=64;h;h>>=1){
        if(lane<h&&merit[lane+h]>merit[lane]){
            merit[lane]=merit[lane+h];slot[lane]=slot[lane+h];
        }
        __syncthreads();
    }
    if(lane==0){
        Item s=f.items[slot[0]];
        f.book[j]=roundCode(s.pos,s.rgb);
    }
}
#include "dictionary.cuh"
__global__ void rankSlots(Frame f){
    __shared__ Record book[K];
    int j=threadIdx.x,i=blockIdx.x*blockDim.x+j;
    if(j<f.k)book[j]=f.book[j];
    __syncthreads();
    if(i>=f.n)return;
    Item s=f.items[i];
    int id=0;
    float best=s.scores.x;
    if(s.scores.z>0.f){
        #pragma unroll 4
        for(int k=0;k<f.k;k++){
            float cost=distance(s.pos,s.rgb,s.weight,book[k]);
            if(cost<best){best=cost;id=k;}
        }
    }
    float gain=fminf(1.f,s.scores.z/fmaxf(1.e-15f,s.scores.x-distance(s.pos,s.rgb,s.weight,roundCode(s.pos,s.rgb))));
    float v=fmaxf(0.f,s.scores.x-best)*gain;
    price(f,i,s.scores.y,s.scores.z,v,id);
}
__global__ void threshold(Frame f,bool second){
    __shared__ int x[256];
    int j=threadIdx.x;
    int sum=0;
    #pragma unroll
    for(int a=0;a<BINS/256;a++)sum+=f.hist[BINS-1-(j*32+a)];
    x[j]=sum;
    __syncthreads();
    #pragma unroll
    for(int step=1;step<256;step*=2){
        int v=j>=step?x[j-step]:0;
        __syncthreads();
        x[j]+=v;
        __syncthreads();
    }
    int prev=j?x[j-1]:0;
    int limit=(second?f.hist[BINS+1]:int(f.nominal))-7*f.k;
    if(!j)f.hist[BINS]=bin(f.minScore);
    __syncthreads();
    if(prev<=limit&&x[j]>limit){
        int k=BINS-1-32*j;
        while(k>0&&prev+f.hist[k]<=limit){prev+=f.hist[k--];}
        f.hist[BINS]=max(bin(f.minScore),k);
    }
}
// A pilot threshold estimates marginal distortion saved at the
// nominal spend. Compare with a smoothed local trend in log space.
// Spend extra on unexpected activity now and recompute the balance
// on subsequent frames. All observations are from the current prefix.
__global__ void adapt(Frame f){
    int price=f.hist[BINS];
    int reference=f.hist[BINS+2];
    int diff=f.hist[BINS+3];
    if(f.t==10){reference=price;diff=0;}
    int innovation=max(-256,min(256,price-reference-diff));
    float taper=__saturatef((299.f-f.t)*.03333333f);
    float mult=exp2f(bound(f.priceGain*(innovation/96.f),-.74f,.73f)*taper);
    int ask=__float2int_rn(f.nominal*mult);
    f.hist[BINS+1]=min(f.budget,max(7*f.k+100,ask));
    // Store the fast level and a slower estimate of drift. Keep
    // a finite response even during sustained motion or convergence.
    f.hist[BINS+2]=reference+__float2int_rn(.10f*(price-reference));
    f.hist[BINS+3]=__float2int_rn(.963f*diff+.037f*(price-reference));
    f.hist[BINS+4]=price;
}
constexpr Bits V=1ull<<40,DELTA=1ull<<20,ABS=1ull;
constexpr int M=(1<<20)-1;
__global__ void decide(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n)return;
    int h=f.hist[BINS];
    int4 p=f.price[i];
    // At initialization no features are sent. Mark all points on
    // the price boundary for an ordered prefix selection.
    f.fc[i]=f.t?int(f.featurePrice[i]>h):int(h>0&&p.x==h);
    f.counts[i]=p.x>h?ABS:p.y>h?DELTA:p.z>h?V:0;
}
D void encodeRecord(Byte* a,Record r){
    a[0]=r.pose.x;a[1]=r.pose.y;a[2]=r.pose.z;
    a[3]=r.color.x;a[4]=r.color.y;a[5]=r.color.z;a[6]=r.pose.w;
}
D void putId(Byte *a,int i){a[0]=i;a[1]=i>>8;a[2]=i>>16;}
// Generalize visible_palette.adjustment to the clipped LGS1 basis.
// Use the actual persistent feature, including non-refresh and first use.
D float lobe(float x,float w){
    return copysignf(1.f,x)*fminf(fabsf(x),fmaxf(-fabsf(x),w));
}
D float visibleDC(const Frame &f,int i){
    if(!f.t || f.angular->rate==0.f)return 0.f;
    const Angular &a=*f.angular;
    int n=f.n;
    const float *p=f.p+i;
    float3 X={p[0],p[n],p[2*n]},mid=ray(X,a.center);
    char4 rec=f.feat[i];
    float px=pivot(a,mid,0)/127.f,py=pivot(a,mid,1)/127.f;
    float sx=p[14*n]*a.span[0],sy=p[15*n]*a.span[1];
    float sum=.035f,err=0.f;
    for(int c=0;c<f.cams;c++){
        const float *r=f.rig+22*c+12;
        float3 d=ray(X,{r[0],r[1],r[2]});
        float x=angularDot(a.axis[0],d),y=angularDot(a.axis[1],d);
        float ex=lobe(x-px,sx)-lobe(x-rec.z/127.f,rec.x*(a.span[0]/127.f));
        float ey=lobe(y-py,sy)-lobe(y-rec.w/127.f,rec.y*(a.span[1]/127.f));
        float w=f.visible[c*n+i];
        err+=w*(ex*a.strength[0]+ey*a.strength[1]); sum+=w;
    }
    return bound(.80f*err/sum,-.024f,.024f);
}
#include "ellipsoid.cuh"
__global__ void pack(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.n;
    if(i>=n)return;
    Bits total=f.prefix[n-1];
    int na=total&M,nd=(total>>20)&M,nv=(total>>40)&M;
    if(nv&&i<f.k)encodeRecord(f.body+7*i,f.book[i]);
    Bits kind=f.counts[i];
    Byte* start=f.body+(nv?7*f.k:0);
    if(f.fc[i]){
        Byte *a=start+20*na+10*nd+4*nv+7*(f.fp[i]-1);
        putId(a,i);
        char4 feat=f.proposal[i];
        a[3]=feat.x;a[4]=feat.y;a[5]=feat.z;a[6]=feat.w;
        f.feat[i]=feat;
    }
    if(!kind)return;
    const float *p=f.p+i;
    float *q=f.q+i;
    Bits id=f.prefix[i]-kind;
    float correction=kind==V?0.f:visibleDC(f,i);
    if(kind==ABS){
        Byte *a=start+20*(id&M);
        putId(a,i);
        #pragma unroll
        for(int j=0;j<3;j++){
            int x=axis(f,p[j*n],j);
            a[3+j]=x;a[6+j]=x>>8;
            q[j*n]=coord(f,x,j);
            a[9+j]=ui(p[(6+j)*n]*12.f+156.f);
            q[(6+j)*n]=(a[9+j]-156)/12.f;
            a[17+j]=quantC(p[(17+j)*n]+correction/SH);
            q[(17+j)*n]=col(a[17+j]);
        }
        float4 r=quat(p,n);
        a[12]=ui(r.x*127.f+128);a[13]=ui(r.y*127.f+128);
        a[14]=ui(r.z*127.f+128);a[15]=ui(r.w*127.f+128);
        if(!(a[12]-128||a[13]-128||a[14]-128||a[15]-128))a[12]=255;
        #pragma unroll
        for(int j=0;j<4;j++)q[(9+j)*n]=a[12+j]-128;
        a[16]=ui(p[13*n]*8.f+128);
        q[13*n]=(a[16]-128)*.125f;
        if((f.enableFit||f.rotSteps)&&f.t)chooseShape(f,i,a);
        q[16*n]=1;
    }else{
        Record r;
        if(kind==DELTA){
            Item s=f.items[i];
            s.rgb.x+=255.f*correction;s.rgb.y+=255.f*correction;s.rgb.z+=255.f*correction;
            r=roundCode(s.pos,s.rgb);
            Byte *a=start+20*na+10*((id>>20)&M);
            putId(a,i);encodeRecord(a+3,r);
        }else{
            int index=f.price[i].w;
            r=f.book[index];
            Byte *a=start+20*na+10*nd+4*((id>>40)&M);
            putId(a,i);a[3]=index;
        }
        q[0]+=f.unit*r.pose.x;q[n]+=f.unit*r.pose.y;q[2*n]+=f.unit*r.pose.z;
        q[17*n]+=r.color.x/255.f;q[18*n]+=r.color.y/255.f;q[19*n]+=r.color.z/255.f;
        q[13*n]=fminf(16.f,fmaxf(-16.f,q[13*n]+r.pose.w*.125f));
    }
    float2 obs=f.cost[i];
    q[14*n]=obs.x;q[15*n]=obs.y;
}
extern "C" int lgsChoose(const Buffers *b,const Grid *g,int n,int t,int k,int budget,int cams){
    Frame f(*b,*g,n,t,k,budget);f.cams=cams;
    cudaMemset(f.hist,0,(BINS+(t?1:5))*sizeof(int));
    int blocks=(n+255)/256;
    propose<<<blocks,256>>>(f);
    if(t){
        if(k)dictionary<<<k,128>>>(f);
        for(int rep=0;k && rep<int(f.iterations);rep++){
            // Rank storage is scratch until the final assignment pass.
            cudaMemset(f.price,0,sizeof(Centroid)*k);
            fitBook<<<blocks,256>>>(f);
            setBook<<<1,256>>>(f);
        }
        rankSlots<<<blocks,256>>>(f);
    }
    threshold<<<1,256>>>(f,false);
    if(f.t>=10&&f.priceGain>0.f){
        adapt<<<1,1>>>(f);
        threshold<<<1,256>>>(f,true);
    }
    decide<<<blocks,256>>>(f);
    return int(cudaGetLastError());
}
extern "C" int lgsPack(const Buffers *b,const Grid *g,int n,int t,int k,int budget,int cams){
    Frame f(*b,*g,n,t,k,budget);f.cams=cams;
    pack<<<(n+255)/256,256>>>(f);
    return int(cudaGetLastError());
}
#include "mass.cuh"
} // namespace codec
#include "response.cuh"
