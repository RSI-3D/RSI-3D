#pragma once

// Copy and optionally split selected Gaussians in Morton or selection order.
// The two children are displaced symmetrically along the major axis.
__global__ void copyGeometry(const Data src, Data dst, const int *order,
                             int n, int parents, int reset, float sep,
                             float contract,float other,float ceiling,float alpha,float aspect,float color) {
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
        bool a=s.x>=s.y && s.x>=s.z;
        bool b=!a && s.y>=s.z;
        float3 axis=a?r.x:(b?r.y:r.z);
        float sign=i<n-parents ? 1.f:-1.f;
        float median=a?fmaxf(s.y,s.z):b?fmaxf(s.x,s.z):fmaxf(s.x,s.y);
        float major=fmaxf(s.x,fmaxf(s.y,s.z));
        float shape=__saturatef(major-median)-.35f;
        // Major-axis splitting of nearly round and highly eccentric splats.
        sep+=aspect*shape;
        contract+=aspect*shape*.7f;
        x.w+=alpha*(.5f-1.f/(1.f+expf(-x.w)));
        if(color){
            float k=color*sign;
            d.x+=k;d.y+=k;d.z+=k;
        }
        float shift=sep*sign*__expf(fmaxf(s.x,fmaxf(s.y,s.z)));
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
    // Both bands include two chromatic residual vectors.
    int group=blockIdx.y;
    int id=order[i]+group*old_n;
    int out=i+group*n;
    bool clear=i>=n-2*parents || group>=bands;
    ((uint4*)dst.param.sh)[out]=group<bands ? ((uint4*)src.param.sh)[id]:uint4{};
    ((uint4*)dst.first.sh)[out]=clear ? uint4{}:((uint4*)src.first.sh)[id];
    ((uint4*)dst.second.sh)[out]=clear ? uint4{}:((uint4*)src.second.sh)[id];
    ((uint4*)dst.shGrad)[out]={};
}
extern "C" void copyModel(const Data* from,Data* to,const int* order,int old_n,int n,
                          int parents,int reset,int bands,float sep,float shrink,float other,
                          float ceiling,float alpha,float aspect,float color) {
    copyGeometry<<<(n+127)/128,128>>>(*from,*to,order,n,parents,reset,sep,shrink,other,ceiling,alpha,aspect,color);
    copySH<<<dim3((n+255)/256,6),256>>>(*from,*to,order,old_n,n,parents,bands);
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
            Harmonics rb=sh[i+n],bb=sh[i+2*n];
            Harmonics r=sh[i],g=r,b0=r;
            #pragma unroll
            for(int k=0;k<8;k++){
                float cr=rb.coeff[k],cb=bb.coeff[k];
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
// arrays. Expand the color planes in the channel order used by PLY.
__global__ void expandDirectional(const __half *src,int n,float *dst,int chroma){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*15)return;
    int i=k/15;
    int term=k-i*15;
    int address=(i+(term>=8?3*n:0))*8+(term&7);
    float v=__half2float(src[address]);
    float red=0.f,blue=0.f;
    if (chroma && (term<8 || chroma==2)) {
        int rb=address+8*n;
        red=__half2float(src[rb]);
        blue=__half2float(src[rb+8*n]);
        v-=.30f*red+.15f*blue;
    }
    int offset=i*45+term;
    dst[offset]=v+red;
    dst[offset+15]=v;
    dst[offset+30]=v+blue;
}
extern "C" void finishModel(const Data *data,int n,float length,int mono,int chroma,float *dst) {
    finalize<<<(n+255)/256,256>>>(data->param,n,length,dst?0:mono,chroma);
    if(dst)expandDirectional<<<(n*15+255)/256,256>>>(data->param.sh,n,dst,chroma);
}

// Compact export for the dense angular basis.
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
