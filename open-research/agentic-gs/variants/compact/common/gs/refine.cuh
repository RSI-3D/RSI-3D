#pragma once

// Copy and optionally split selected Gaussians in Morton or selection order.
// The two children are displaced symmetrically along the selected axis.
__global__ void copyGeometry(const Data src, Data dst, const int *order,
                             int n, int parents, int reset, float sep,
                             float contract,float other,float ceiling,float alpha,float aspect,float rms) {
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
        // Early in training scale derivatives indicate unresolved detail.
        // The signed difference in the stored log variances is proportional
        // to the log ratio of RMS derivatives of the two local axes.
        float3 rank=xyz(s);
        if(rms){
            ushort4 v=src.second.scale[id];
            int top=max(max(int(v.x),int(v.y)),int(v.z));
            float gain=rms*.0005002f;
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
        // Splitting of nearly round and highly eccentric splats.
        sep+=aspect*shape;
        contract+=aspect*shape*.7f;
        x.w+=alpha*(.5f-1.f/(1.f+expf(-x.w)));
        float shift=sep*sign*__expf(a?s.x:b?s.y:s.z);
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
    // Transfer shared brightness. First-order color residuals are
    // cleared at refinement and trained only after the last split.
    int group=blockIdx.y==2?1:blockIdx.y*3;
    if(group==0 && bands<7) {
        reinterpret_cast<uint4*>(dst.param.sh)[n+i]=uint4{};
        reinterpret_cast<uint4*>(dst.first.sh)[n+i]=uint4{};
        reinterpret_cast<uint4*>(dst.second.sh)[n+i]=uint4{};
        reinterpret_cast<uint4*>(dst.shGrad)[n+i]=uint4{};
    }
    int id=order[i]+group*old_n;
    int out=i+group*n;
    bool clear=i>=n-2*parents || group>=bands;
    ((uint4*)dst.param.sh)[out]=group<bands ? ((uint4*)src.param.sh)[id]:uint4{};
    ((uint4*)dst.first.sh)[out]=clear ? uint4{}:((uint4*)src.first.sh)[id];
    ((uint4*)dst.second.sh)[out]=clear ? uint4{}:((uint4*)src.second.sh)[id];
    // Reordering within the same topology keeps the harmonic gradient
    // accumulated since the preceding, less frequent appearance update.
    ((uint4*)dst.shGrad)[out]=(!parents && bands==7)?((uint4*)src.shGrad)[id]:uint4{};
}
extern "C" void copyModel(const Data* from,Data* to,const int* order,int old_n,int n,
                          int parents,int reset,int bands,float sep,float shrink,float other,
                          float ceiling,float alpha,float aspect,float rms) {
    copyGeometry<<<(n+127)/128,128>>>(*from,*to,order,n,parents,reset,sep,shrink,other,ceiling,alpha,aspect,rms);
    copySH<<<dim3((n+255)/256,bands==7 ? 3:2),256>>>(*from,*to,order,old_n,n,parents,bands);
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
// arrays. Write the three color planes consecutively for each point.
// Transposing back to RGB triples in the model needs only a tensor view.
__global__ void expandDirectional(const __half *src,int n,float *dst,int chroma){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*15)return;
    int i=k/15;
    int term=k-i*15;
    int address=(i+(term>=8?3*n:0))*8+(term&7);
    float v=__half2float(src[address]);
    float r=0.f,b=0.f;
    if(chroma && term<3) {
        int j=(i+n)*8+term;
        r=__half2float(src[j]);
        b=__half2float(src[j+4]);
        v-=.30f*r+.15f*b;
    }
    int offset=i*45+term;
    dst[offset]=v+r;
    dst[offset+15]=v;
    dst[offset+30]=v+b;
}
extern "C" void finishModel(const Data *data,int n,float length,int mono,int chroma,float *dst) {
    finalize<<<(n+255)/256,256>>>(data->param,n,length,dst?0:mono,chroma);
    if(dst)expandDirectional<<<(n*15+255)/256,256>>>(data->param.sh,n,dst,chroma);
}

// Average a short sequence of snapshots after final densification.
// Scratch reuses the storage reserved for SH expansion at export.
template<bool last>
__global__ void averageTail(int n,Model m,float4* buf,float old,float geo,float color,float sh) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 *p[4]={m.pos,m.scale,m.quat,m.dc};
    #pragma unroll
    for(int k=0;k<4;k++){
        float4 v=p[k][i];
        if(old>0.f) {
            float4 z=buf[k*n+i];
            float t=old*(last?(k==3?color:geo):1.f);
            v.x+=t*(z.x-v.x);
            v.y+=t*(z.y-v.y);
            v.z+=t*(z.z-v.z);
            v.w+=t*(z.w-v.w);
        }
        if constexpr(last)p[k][i]=v;
        else buf[k*n+i]=v;
    }
    if(sh) {
        #pragma unroll
        for(int k=0;k<2;++k) {
            Harmonics* band=reinterpret_cast<Harmonics*>(m.sh)+(3*k*n+i);
            Harmonics x=*band;
            #pragma unroll
            for(int j=0;j<2;j++) {
                int idx=(4+k*2+j)*n+i;
                float4 hist=old>0.f ? buf[idx]:float4{};
                float4 out;
                #pragma unroll
                for(int l=0;l<4;l++) {
                    float a=__half2float(x.coeff[j*4+l]);
                    float t=old*(last?sh:1.f);
                    float y=a+t*(reinterpret_cast<float*>(&hist)[l]-a);
                    reinterpret_cast<float*>(&out)[l]=y;
                    if constexpr(last)x.coeff[j*4+l]=__float2half(y);
                }
                if constexpr(!last)buf[idx]=out;
            }
            if constexpr(last)*band=x;
        }
    }
}
extern "C" void sampleTail(int n,const Data *data,float4* buf,int last,float old,float geo,float color,float sh){
    if(last) averageTail<true><<<(n+255)/256,256>>>(n,data->param,buf,old,geo,color,sh);
    else averageTail<false><<<(n+255)/256,256>>>(n,data->param,buf,old,geo,color,sh);
}

// Column-major streams, one column per Gaussian. Preserve the native
// precision of the shared SH field and both first-order color differences.
template<bool small>
__global__ void encodeScene(Model m,int n,float *geometry,__half *coefficients,signed char *codes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float4 p=m.pos[i], q=m.quat[i], s=m.scale[i], d=m.dc[i];
    float g[]={p.x,p.y,p.z,p.w,s.x,s.y,s.z,q.x,q.y,q.z,q.w,d.x,d.y,d.z};
    #pragma unroll
    for(int j=0;j<(small?3:14);j++) geometry[n*j+i]=g[j];
    const auto *sh=reinterpret_cast<const Harmonics*>(m.sh);
    Harmonics a=sh[i], b=sh[3*n+i], c=sh[n+i];
    if constexpr(small){
        // Full precision centers, half precision attributes. One scale per
        // Gaussian maps the directional brightness and color to signed bytes.
        #pragma unroll
        for(int j=0;j<11;j++)coefficients[n*j+i]=__float2half_rn(g[j+3]);
        float h[21], peak=1.e-4f;
        #pragma unroll
        for(int j=0;j<15;j++) h[j]=__half2float(j<8?a.coeff[j]:b.coeff[j-8]);
        #pragma unroll
        for(int j=0;j<3;j++) {
            h[15+j]=__half2float(c.coeff[j]);
            h[18+j]=__half2float(c.coeff[4+j]);
        }
        #pragma unroll
        for(int j=0;j<21;j++)peak=fmaxf(peak,fabsf(h[j]));
        coefficients[n*11+i]=__float2half_rn(peak);
        #pragma unroll
        for(int j=0;j<21;j++) codes[n*j+i]=(signed char)__float2int_rn(h[j]*(127.f/peak));
    } else {
        #pragma unroll
        for(int j=0;j<15;j++) coefficients[n*j+i]=j<8?a.coeff[j]:b.coeff[j-8];
        #pragma unroll
        for(int j=0;j<3;j++){
            coefficients[n*(15+j)+i]=c.coeff[j];
            coefficients[n*(18+j)+i]=c.coeff[4+j];
        }
    }
}
extern "C" void encodeSceneCUDA(const Data *data,int n,float *geometry,__half *coefficients){
    encodeScene<false><<<(n+255)/256,256>>>(data->param,n,geometry,coefficients,nullptr);
}
extern "C" void encodeSmallCUDA(const Data *data,int n,float *geometry,__half *attributes,signed char *codes){
    encodeScene<true><<<(n+255)/256,256>>>(data->param,n,geometry,attributes,codes);
}
