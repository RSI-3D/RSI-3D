#pragma once
// Lossless: 14 FP32 geometry/DC and 21 FP16 directional coefficients.
// Compact: 3 FP32 coordinates, 11 FP16 base attributes, 8 luminance
// coefficients at 8 bits each, and an 8-bit scale.
template<bool pooled, int terms=21>
__global__ void encodeSceneKernel(Model m, int n, float *dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float4 p=m.pos[i],s=m.scale[i],q=m.quat[i],c=m.dc[i];
    float vals[]={p.x,p.y,p.z,p.w,s.x,s.y,s.z,q.x,q.y,q.z,q.w,c.x,c.y,c.z};
    __half coeff[21];
    #pragma unroll
    for(int k=0;k<15;k++) coeff[k]=m.sh[(i+(k<8?0:3*n))*8+(k&7)];
    #pragma unroll
    for(int k=0;k<6;k++) coeff[k+15]=m.sh[(i+n)*8+k+(k>=3)];
    if constexpr(pooled){
        dst[i]=p.x;dst[n+i]=p.y;dst[2*n+i]=p.z;
        auto halfDst=reinterpret_cast<__half*>(dst+3*n);
        #pragma unroll
        for(int k=0;k<11;k++) halfDst[k*n+i]=__float2half(vals[k+3]);
        auto block=reinterpret_cast<signed char*>(halfDst+11*n);
        float maxAbs=1.e-6f;
        #pragma unroll
        for(int k=0;k<terms;k++) maxAbs=fmaxf(maxAbs,fabsf(float(coeff[k])));
        int power=min(255,max(0,224+__float2int_ru(__log2f(maxAbs)*16.f)));
        reinterpret_cast<unsigned char*>(block)[terms*n+i]=power;
        float quant=127.f*exp2f((224-power)*(1.f/16));
        #pragma unroll
        for(int k=0;k<terms;k++) block[k*n+i]=max(-127,min(127,__float2int_rn(float(coeff[k])*quant)));
    }else{
        #pragma unroll
        for(int k=0;k<14;k++) dst[k*n+i]=vals[k];
        __half* h=reinterpret_cast<__half*>(dst+14*n);
        #pragma unroll
        for(int k=0;k<21;k++) h[k*n+i]=coeff[k];
    }
}

template<bool pooled, int terms=21>
__global__ void decodeSceneKernel(const float* src,int n,float* rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float* r=rows+62*i;
    const int slots[]={0,1,2,54,55,56,57,58,59,60,61,6,7,8};
    r[3]=r[4]=r[5]=0.f;
    float coeff[21];
    if constexpr(pooled){
        const auto m=reinterpret_cast<const __half*>(src+3*n);
        r[0]=src[i];r[1]=src[n+i];r[2]=src[2*n+i];
        #pragma unroll
        for(int k=0;k<11;k++) r[slots[k+3]]=m[k*n+i];
        const auto b=reinterpret_cast<const signed char*>(m+11*n);
        int power=reinterpret_cast<const unsigned char*>(b)[terms*n+i];
        float unit=exp2f((power-224)*(1.f/16))/127.f;
        #pragma unroll
        for(int k=0;k<21;k++) coeff[k]=k<terms ? b[k*n+i]*unit : 0.f;
    }else{
        #pragma unroll
        for(int k=0;k<14;k++) r[slots[k]]=src[k*n+i];
        const __half* h=reinterpret_cast<const __half*>(src+14*n);
        #pragma unroll
        for(int k=0;k<21;k++) coeff[k]=h[k*n+i];
    }
    #pragma unroll
    for(int k=0;k<15;k++){
        float v=coeff[k], red=0, blue=0;
        if(k<3){
            red=coeff[15+k];blue=coeff[18+k];
            v-=.30f*red+.15f*blue;
        }
        r[9+k]=v+red; r[24+k]=v; r[39+k]=v+blue;
    }
}

extern "C" void encodeScene(const Data *d,int n,float *dst,int pooled) {
    if(pooled==2)encodeSceneKernel<true,8><<<(n+127)/128,128>>>(d->param,n,dst);
    else if(pooled)encodeSceneKernel<true><<<(n+127)/128,128>>>(d->param,n,dst);
    else encodeSceneKernel<false><<<(n+127)/128,128>>>(d->param,n,dst);
}
extern "C" void decodeScene(cudaStream_t stream,const float *src,int n,float *dst,int pooled) {
    if(pooled==2)decodeSceneKernel<true,8><<<(n+127)/128,128,0,stream>>>(src,n,dst);
    else if(pooled)decodeSceneKernel<true><<<(n+127)/128,128,0,stream>>>(src,n,dst);
    else decodeSceneKernel<false><<<(n+127)/128,128,0,stream>>>(src,n,dst);
}

// Additional coefficient packing, after the final regression update.
// Each 4x4 region has four brightness corrections, two chroma corrections,
// an approximate log depth, and a local estimate of model contrast.
// We keep an explicit symbol for missing rays and do not entropy-code.
template<int bits> __device__ int encodeDeviation(int x) {
    constexpr int range=(1<<(bits-1))-1;
    constexpr float c=bits==6 ? 14.f:(bits==5?4.f:1.8f);
    if(x==-128)return 2*range+1;
    float a=__log2f(1.f+float(abs(x))/c)*(float(range)/__log2f(1.f+127.f/c));
    return range+(x<0?-1:1)*min(range,__float2int_rn(a));
}
template<int bits> __device__ int decodeDeviation(unsigned code) {
    constexpr int range=(1<<(bits-1))-1;
    constexpr float c=bits==6 ? 14.f:(bits==5?4.f:1.8f);
    int x=int(code&((1<<bits)-1))-range;
    if(x>range)return -128;
    float v=c*(exp2f(float(abs(x))*(__log2f(1.f+127.f/c)/range))-1.f);
    return (x<0?-1:1)*min(127,__float2int_rn(v));
}
// Joint polar quantizer for the two central differences. Preserve a
// unique zero, 4 small axis slopes and 8 directions at each larger radius.
// Store the fitted color/depth field and all slopes in 72 bits per region.
__device__ int planeSlope(int x){
    int y=(x&15)-7;
    return y<0?-int(exp2f(float(-y)/1.36f)*100.f-100.f):int(exp2f(float(y)/1.36f)*100.f-100.f);
}
__device__ int quantSlope(unsigned packed){
    int x=planeSlope(packed),y=planeSlope(packed>>4);
    int ax=abs(x),ay=abs(y);
    int length=ax*ax+ay*ay;
    if(length<40*40)return 0;
    int axis=ax>=ay ? (x<0?2:0):(y<0?3:1);
    if(length<210*210)return 1+axis;
    int dir=2414*min(ax,ay)>1000*max(ax,ay)? 4+(x<0)+2*(y<0) : axis;
    int level=(length>570*570)+(length>1280*1280);
    return 5+8*level+dir;
}
__device__ int restoreSlope(int key){
    if(!key)return 0x77;
    int level=key<=4?0:1+((key-5)>>3);
    int dir=key<=4?key-1:(key-5)&7;
    int v=level==0?2:level==1?3:level==2?4:6;
    if(dir<4) {
        int delta=dir>=2?-v:v;
        return 0x77+delta*((dir&1)?16:1);
    }
    // Lower the per-axis component for a diagonal.
    int a=level==1?2:level==2?4:5;
    return 0x77+a*((dir&1)?-1:1)+16*a*((dir&2)?-1:1);
}
template<int bits> __global__ void squeezeField(const signed char* src,unsigned char* dst,int area,int pixels,unsigned char* side) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned lanes=__ballot_sync(0xffffffffu,i<pixels);
    if(i>=pixels)return;
    int view=i/area,u=i-view*area;
    src+=13*view*area+u;dst+=9*view*area+u;
    unsigned data=0,grad=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        data|=unsigned(encodeDeviation<bits>(src[area*j]))<<(j*bits);
        grad|=unsigned(quantSlope(src[(9+j)*area]))<<(j*5);
    }
    unsigned cc=encodeDeviation<4>(src[4*area])|(encodeDeviation<4>(src[5*area])<<4);
    if constexpr(bits==6) {
        data|=cc<<24;
        // Four additional bits per cell. Neighboring lanes combine
        // nibbles to write one contiguous byte per pair.
        unsigned adjacent=__shfl_xor_sync(lanes,grad,1);
        if(!(i&1))side[i>>1]=(grad>>16)|(i+1<pixels ? (adjacent>>16)<<4:0);
        grad<<=4;
    }else{
        data|=cc<<20;
        data|=grad<<28;
    }
    #pragma unroll
    for(int j=0;j<4;j++)dst[j*area]=data>>(8*j);
    dst[4*area]=grad>>4;
    dst[5*area]=grad>>12;
    #pragma unroll
    for(int j=6;j<9;j++)dst[j*area]=src[j*area];
}
template<int bits> __global__ void expandField(const unsigned char* src,signed char* dst,int area,int pixels,const unsigned char* side){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels)return;
    int view=i/area,u=i-view*area;
    src+=9*view*area+u;dst+=13*view*area+u;
    unsigned data=0;
    #pragma unroll
    for(int j=0;j<4;j++)data|=unsigned(src[area*j])<<(8*j);
    unsigned grad=(src[4*area]<<4)|(src[5*area]<<12);
    if constexpr(bits==6){
        unsigned extra=(side[i>>1]>>((i&1)*4))&15;
        grad=(grad>>4)|(extra<<16);
    }else grad|=data>>28;
    #pragma unroll
    for(int j=0;j<4;j++){
        dst[j*area]=decodeDeviation<bits>(data>>(j*bits));
        dst[(9+j)*area]=restoreSlope((grad>>(j*5))&31);
    }
    dst[4*area]=decodeDeviation<4>(data>>(4*bits));
    dst[5*area]=decodeDeviation<4>(data>>(4*bits+4));
    #pragma unroll
    for(int j=6;j<9;j++)dst[j*area]=src[j*area];
}
extern "C" void squeeze(const signed char *src,unsigned char *dst,int area,int pixels,unsigned char* side){
    if(side)squeezeField<6><<<(pixels+255)/256,256>>>(src,dst,area,pixels,side);
    else squeezeField<5><<<(pixels+255)/256,256>>>(src,dst,area,pixels,side);
}
extern "C" void unsqueeze(cudaStream_t stream,const unsigned char *src,signed char *dst,int area,int pixels,const unsigned char* side){
    if(side)expandField<6><<<(pixels+255)/256,256,0,stream>>>(src,dst,area,pixels,side);
    else expandField<5><<<(pixels+255)/256,256,0,stream>>>(src,dst,area,pixels,side);
}

// The decoded Gaussian scene supplies luminance and depth guidance.
// Reuse the 24 bits for a higher precision tangent and two curvature
// coefficients at each of the four grid nodes. Shared opponent chroma.
#include "vector_codes.cuh"
template<bool swap> __global__ void packDirectional(const signed char* src,unsigned char* dst,
                                                   int area,int cells,unsigned char* side) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned lanes=__ballot_sync(0xffffffffu,i<cells);
    if(i>=cells)return;
    int view=i/area,j=i-view*area;
    src+=view*18*area+j;
    dst+=view*9*area+j;
    unsigned luma=0;
    unsigned long long detail=0;
    #pragma unroll
    for(int k=0;k<4;k++) {
        luma|=unsigned(encodeDeviation<6>(src[k*area]))<<(6*k);
        unsigned a=(unsigned char)src[(9+k)*area],b=(unsigned char)src[(13+k)*area];
        unsigned d=swap?(encode32[a]|(encode64[b]<<5)):(encode64[a]|(encode32[b]<<6));
        detail|=static_cast<unsigned long long>(d)<<(11*k);
    }
    luma|=unsigned(encodeDeviation<4>(src[4*area]))<<24;
    luma|=unsigned(encodeDeviation<4>(src[5*area]))<<28;
    #pragma unroll
    for(int k=0;k<4;k++)dst[k*area]=luma>>(8*k);
    #pragma unroll
    for(int k=0;k<5;k++)dst[(k+4)*area]=detail>>(8*k);
    unsigned top=detail>>40;
    unsigned pair=__shfl_xor_sync(lanes,top,1);
    if(!(i&1))side[i>>1]=top|(i+1<cells?pair<<4:0);
}

template<bool swap> __global__ void unpackDirectional(const unsigned char* src,signed char* dst,
                                                     int area,int cells,const unsigned char* side) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells)return;
    int view=i/area,j=i-view*area;
    src+=view*9*area+j;
    dst+=view*17*area+j;
    unsigned luma=0;
    unsigned extra=(side[i>>1]>>((i&1)*4))&15;
    unsigned long long detail=static_cast<unsigned long long>(extra)<<40;
    #pragma unroll
    for(int k=0;k<4;k++)luma|=unsigned(src[k*area])<<(8*k);
    #pragma unroll
    for(int k=0;k<5;k++)detail|=static_cast<unsigned long long>(src[(k+4)*area])<<(8*k);
    #pragma unroll
    for(int k=0;k<4;k++){
        unsigned pair=(detail>>(11*k))&2047;
        dst[k*area]=decodeDeviation<6>(luma>>(6*k));
        dst[(9+k)*area]=swap?decode32[pair&31]:decode64[pair&63];
        dst[(13+k)*area]=swap?decode64[pair>>5]:decode32[pair>>6];
    }
    dst[4*area]=decodeDeviation<4>(luma>>24);
    dst[5*area]=decodeDeviation<4>(luma>>28);
    dst[6*area]=dst[7*area]=dst[8*area]=0;
}
extern "C" void packShells(const signed char *src,unsigned char *dst,int area,int cells,unsigned char *side,int swap){
    if(swap)packDirectional<true><<<(cells+255)/256,256>>>(src,dst,area,cells,side);
    else packDirectional<false><<<(cells+255)/256,256>>>(src,dst,area,cells,side);
}
extern "C" void unpackShells(cudaStream_t stream,const unsigned char *src,signed char *dst,int area,int cells,const unsigned char* side,int swap){
    if(swap)unpackDirectional<true><<<(cells+255)/256,256,0,stream>>>(src,dst,area,cells,side);
    else unpackDirectional<false><<<(cells+255)/256,256,0,stream>>>(src,dst,area,cells,side);
}

#include "entropy.cuh"
