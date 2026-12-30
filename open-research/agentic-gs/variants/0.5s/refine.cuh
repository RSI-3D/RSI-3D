#pragma once

// Copy and optionally split selected Gaussians in Morton or selection order.
// The two children are displaced symmetrically along the selected axis.
__global__ void copyGeometry(const Data src, Data dst, const int *order,
                             int n, int parents, int reset, float sep,
                             float contract,float other,float ceiling,float alpha,float aspect,float splitRMS) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int id=order[i];
    float4 x=src.param.pos[id];
    float4 s=src.param.scale[id];
    float4 q=src.param.quat[id];
    float4 d=src.param.dc[id];
    bool child=i>=n-2*parents;
    int inherit=reset>>1;
    reset&=1;
    if(child) {
        float inv;
        Rotation r(normalize4(q,inv));
        // Combine extent with the recent RMS derivative along each
        // local scale axis. The second moments have log2 storage, so
        // a code difference gives the log of the relative RMS directly.
        float3 rank=xyz(s);
        if(splitRMS){
            ushort4 v=src.second.scale[id];
            int top=max(max(int(v.x),int(v.y)),int(v.z));
            float gain=splitRMS*.0005002f;
            rank.x+=gain*max(-3000,int(v.x)-top);
            rank.y+=gain*max(-3000,int(v.y)-top);
            rank.z+=gain*max(-3000,int(v.z)-top);
        }
        bool a=rank.x>=rank.y && rank.x>=rank.z;
        bool b=!a && rank.y>=rank.z;
        float3 axis=a?r.x:(b?r.y:r.z);
        float sign=i<n-parents ? 1.f:-1.f;
        float median=a?fmaxf(s.y,s.z):b?fmaxf(s.x,s.z):fmaxf(s.x,s.y);
        float major=fmaxf(s.x,fmaxf(s.y,s.z));
        float shape=__saturatef(major-median)-.35f;
        // Axis splitting of nearly round and highly eccentric splats.
        sep+=aspect*shape;
        contract+=aspect*shape*.7f;
        x.w+=alpha*(.5f-1.f/(1.f+expf(-x.w)));
        float span=a?s.x:b?s.y:s.z;
        float shift=sep*sign*__expf(span);
        x=make4(xyz(x)+axis*shift,x.w);
        s.x-=a?contract:other;
        s.y-=b?contract:other;
        s.z-=a||b?other:contract;
    }
    if(reset) x.w=fminf(ceiling,x.w);
    s.w=0.f;
    dst.param.pos[i]=x;
    dst.param.scale[i]=s;
    dst.param.quat[i]=q;
    dst.param.dc[i]=d;
    #pragma unroll
    for(int t=0;t<2;t++){
        Moments from=t?src.second:src.first, to=t?dst.second:dst.first;
        bool clear=child && !(inherit&(1<<t));
        ushort4 m=clear?ushort4{}:from.pos[id];
        if(reset)m.w=0;
        to.pos[i]=m;
        to.scale[i]=clear?ushort4{}:from.scale[id];
        to.quat[i]=clear?ushort4{}:from.quat[id];
        to.dc[i]=clear?ushort4{}:from.dc[id];
    }
    dst.stats[i]={};
}
__global__ void copySH(const Data src, Data dst, const int *order,
                        int old_n,int n,int parents,int bands) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    // Transfer brightness. Chroma starts at zero after the last split.
    int group=blockIdx.y*3;
    if(group==0) {
        // The final compaction (bands==7) preserves accumulated chroma.
        int ci=old_n+order[i];
        reinterpret_cast<uint4*>(dst.param.sh)[n+i]=bands==7?reinterpret_cast<uint4*>(src.param.sh)[ci]:uint4{};
        reinterpret_cast<uint4*>(dst.first.sh)[n+i]=bands==7?reinterpret_cast<uint4*>(src.first.sh)[ci]:uint4{};
        reinterpret_cast<uint4*>(dst.second.sh)[n+i]=bands==7?reinterpret_cast<uint4*>(src.second.sh)[ci]:uint4{};
        reinterpret_cast<uint4*>(dst.shGrad)[n+i]=bands==7?reinterpret_cast<uint4*>(src.shGrad)[ci]:uint4{};
    }
    int id=order[i]+group*old_n;
    int out=i+group*n;
    bool clear=i>=n-2*parents || group>=bands;
    ((uint4*)dst.param.sh)[out]=group<bands ? ((uint4*)src.param.sh)[id]:uint4{};
    ((uint4*)dst.first.sh)[out]=clear ? uint4{}:((uint4*)src.first.sh)[id];
    ((uint4*)dst.second.sh)[out]=clear ? uint4{}:((uint4*)src.second.sh)[id];
    ((uint4*)dst.shGrad)[out]=bands==7?((uint4*)src.shGrad)[id]:uint4{};
}
extern "C" void copyModel(const Data* from,Data* to,const int* order,int old_n,int n,
                          int parents,int reset,int bands,float sep,float shrink,float other,
                          float ceiling,float alpha,float aspect,float splitRMS) {
    copyGeometry<<<(n+127)/128,128>>>(*from,*to,order,n,parents,reset,sep,shrink,other,ceiling,alpha,aspect,splitRMS);
    copySH<<<dim3((n+255)/256,2),256>>>(*from,*to,order,old_n,n,parents,bands);
}

// Use quaternion direction for the standard rotation. The common length
// stores 1 plus the calibrated lens strength. This is the only additional
// parameter used by the photometric camera model.
__global__ void finalize(Model m,int n,float length,int mono,int chroma) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float scale;
    float4 q=normalize4(m.quat[i],scale);
    m.quat[i]={q.x*length,q.y*length,q.z*length,q.w*length};
    if(mono){
        auto coeffs=reinterpret_cast<uint4 *>(m.sh);
        uint4 a=coeffs[i],b=coeffs[i+3*n];
        if(chroma){
            auto sh=reinterpret_cast<Harmonics *>(m.sh);
            Harmonics rb=sh[i+n];
            Harmonics r=sh[i],g=r,b0=r;
            #pragma unroll
            for(int k=0;k<3;k++){
                float cr=rb.coeff[k],cb=rb.coeff[k+4];
                float y=float(r.coeff[k])-.3f*cr-.15f*cb;
                r.coeff[k]=y+cr;
                g.coeff[k]=y;
                b0.coeff[k]=y+cb;
            }
            sh[i]=r;sh[i+n]=g;sh[i+2*n]=b0;
        }else{
            coeffs[i+n]=a;
            coeffs[i+2*n]=a;
        }
        coeffs[i+4*n]=b;
        coeffs[i+5*n]=b;
    }
}

// The model stores shared directional brightness as two half-precision
// arrays. Expand directly into the PLY channel-major layout so that
// exporting the three channels needs no additional transpose copy.
__global__ void expandDirectional(const __half *src,int n,float *dst,int chroma){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*15)return;
    int i=k/15;
    int term=k-i*15;
    int address=(i+(term>=8?3*n:0))*8+(term&7);
    float v=__half2float(src[address]);
    int j=i*45+term;
    float r=0.f,b=0.f;
    if(chroma && term<3){
        int idx=(i+n)*8+term;
        r=__half2float(src[idx]);
        b=__half2float(src[idx+4]);
        v-=.30f*r+.15f*b;
    }
    dst[j]=v+r;
    dst[j+15]=v;
    dst[j+30]=v+b;
}
extern "C" void finishModel(const Data *data,int n,float length,int mono,int chroma,float *dst) {
    finalize<<<(n+255)/256,256>>>(data->param,n,length,dst?0:mono,chroma);
    if(dst)expandDirectional<<<(n*15+255)/256,256>>>(data->param.sh,n,dst,chroma);
}

// Compute the ranking in one pass. A negative score marks a point
// to retire, zero retains a point without considering it for splitting.
struct RankOptions {
    float hitPower, viewBias, offset, absMix, opacityBias, radiusBias;
    float minSupport, gradFloor, opacityFloor, minVisibility, multiplier, cancellation;
};
__global__ void rankSplats(Data data, int n, RankOptions p, float *scores) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    Stats stat = data.stats[i];
    float count = stat.views;
    float visibility = stat.hits*p.multiplier;
    float opacity = data.param.pos[i].w;
    float score = -1.f;
    if (opacity > p.opacityFloor &&
        (p.minVisibility <= 0 || visibility > p.minVisibility || count < 5)) {
        score = 0.f;
        if (visibility > .1f && count >= p.minSupport &&
            stat.absGrad+.5f*stat.grad > p.gradFloor*(count+4.f)) {
            float4 scale = data.param.scale[i];
            score = (stat.absGrad+p.absMix*stat.grad)*powf(visibility,p.hitPower)
                    *powf(count+p.offset,-p.viewBias);
            score *= powf(1.f+expf(-opacity),-p.opacityBias);
            score *= expf(fmaxf(scale.x,fmaxf(scale.y,scale.z))*p.radiusBias);
            // Opposing pixel gradients cancel on unresolved detail.
            // A large sum of magnitudes but a small net force suggests
            // splitting this splat will help more than translating it.
            float ratio=stat.grad/fmaxf(1.e-8f,stat.absGrad);
            score*=powf(.08f+ratio,-p.cancellation);
            score = fmaxf(score,0.f);
        }
    }
    scores[i]=score;
}
extern "C" void rankModel(const Data *data, int n, const RankOptions *opts, float *scores) {
    rankSplats<<<(n+255)/256,256>>>(*data,n,*opts,scores);
}

// Reuse the seed selection format to compact surviving points in place
// in the Morton ordering. No further refinement needs these statistics.
__global__ void retention(Data m,int n,float power,float prior) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float opacity=1.f/(1.f+expf(-m.param.pos[i].w));
    m.stats[i].hits=opacity*powf(prior+m.param.scale[i].w,power);
}
extern "C" void retentionScores(const Data *m,int n,float power,float prior){
    retention<<<(n+255)/256,256>>>(*m,n,power,prior);
}
