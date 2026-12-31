// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.

// Gradient of spatially averaged, channel-weighted distance between two
// normalized feature maps. Each warp reduces a pair of channel vectors.
template<int C>
__global__ void featureGradient(const __half2 *left, const __half2 *right,
                                const float *weight, __half2 *out, int pixels, float scale){
    int lane=threadIdx.x%32;
    int pixel=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(pixel>=pixels) return;
    int start=pixel*(C/2)+lane;
    constexpr int groups=C/64;
    float2 a[groups], b[groups], v[groups];
    float l=0,r=0;
    #pragma unroll
    for(int k=0;k<groups;++k){
        a[k]=__half22float2(left[start+32*k]);
        b[k]=__half22float2(right[start+32*k]);
        l+=a[k].x*a[k].x+a[k].y*a[k].y;
        r+=b[k].x*b[k].x+b[k].y*b[k].y;
    }
    #pragma unroll
    for(int d=16;d;d>>=1) {
        l+=__shfl_xor_sync(MASK,l,d);
        r+=__shfl_xor_sync(MASK,r,d);
    }
    l=rsqrtf(l+1.e-8f);
    r=rsqrtf(r+1.e-8f);
    float proj=0;
    #pragma unroll
    for(int k=0;k<groups;++k){
        a[k].x*=l;
        a[k].y*=l;
        v[k].x=weight[2*lane+64*k]*(a[k].x-r*b[k].x);
        v[k].y=weight[2*lane+64*k+1]*(a[k].y-r*b[k].y);
        proj+=a[k].x*v[k].x+a[k].y*v[k].y;
    }
    #pragma unroll
    for(int d=16;d;d>>=1) proj+=__shfl_xor_sync(MASK,proj,d);
    float g=scale*2.f*l/pixels;
    #pragma unroll
    for(int k=0;k<groups;++k){
        float x=g*(v[k].x-proj*a[k].x);
        float y=g*(v[k].y-proj*a[k].y);
        out[start+32*k]=__floats2half2_rn(x,y);
    }
}
extern "C" int featureGrad(const __half2 *left,const __half2 *right,const float *weight,
                           __half2 *out,int pixels,int channels,float scale,cudaStream_t stream){
    int blocks=(pixels+3)/4;
    switch(channels){
        case 64: featureGradient<64><<<blocks,128,0,stream>>>(left,right,weight,out,pixels,scale); break;
        case 192: featureGradient<192><<<blocks,128,0,stream>>>(left,right,weight,out,pixels,scale); break;
        case 256: featureGradient<256><<<blocks,128,0,stream>>>(left,right,weight,out,pixels,scale); break;
        case 384: featureGradient<384><<<blocks,128,0,stream>>>(left,right,weight,out,pixels,scale); break;
        default: return -1;
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Represent AlexNet's stride-4 11x11 input convolution as a dense 3x3
// convolution on 4x4 pixel groups. The final filter row and column are
// zero. Scale and pack both images directly into the native NHWC layout.
__global__ void packFeatures(const float* in, const float* gt, const float* scale,
                             const float* bias, __half* image, __half* target,
                             int h,int w,int ph,int pw){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=ph*pw*16) return;
    int q=k/16;
    int x=4*(q%pw)+(k%4)-2, y=4*(q/pw)+((k/4)%4)-2;
    bool valid=(unsigned)x<(unsigned)w && (unsigned)y<(unsigned)h;
    #pragma unroll
    for(int c=0;c<3;c++){
        int i=(c*h+y)*w+x;
        int j=q*48+c*16+k%16;
        float a=valid?__saturatef(in[i])*scale[c]+bias[c]:0.f;
        float b=valid?gt[i]*scale[c]+bias[c]:0.f;
        image[j]=__float2half(a);
        target[j]=__float2half(b);
    }
}
extern "C" int packFeaturesCUDA(const float* in, const float* gt, const float* scale,
                                 const float* bias, __half* image, __half* target,
                                 int h,int w,int ph,int pw,cudaStream_t stream){
    packFeatures<<<(ph*pw+7)/8,128,0,stream>>>(in,gt,scale,bias,image,target,h,w,ph,pw);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void unpackFeatures(const float* in,const __half* dx, const float* scale,
                               float* out, int h,int w,int ph,int pw,float factor){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*w) return;
    int x=i%w+2, y=i/w+2;
    int j=((y/4)*pw+x/4)*48+(y%4)*4+x%4;
    #pragma unroll
    for(int c=0;c<3;c++){
        int id=i+c*h*w;
        float v=in[id];
        bool valid=v>=0.f && v<=1.f && x<4*pw && y<4*ph;
        out[id]=valid ? __half2float(dx[j+c*16])*scale[c]*factor:0.f;
    }
}
extern "C" int unpackFeaturesCUDA(const float* in, const __half* dx,const float* scale,
                                   float* out, int h,int w,int ph,int pw,float factor,cudaStream_t stream){
    unpackFeatures<<<(h*w+127)/128,128,0,stream>>>(in,dx,scale,out,h,w,ph,pw,factor);
    CHECK(cudaGetLastError());
    return 0;
}

// SSIM on the valid interior. Blur the five local moments and form
// derivatives with respect to E[x], E[x^2] and E[xy]. Applying the same
// symmetric filter to these three fields gives the pixel derivative.
namespace local_ssim {
constexpr int W=32,H=8,P=W+10,Q=H+10;
constexpr int AREA=W*H;
__device__ __constant__ float gaussian[11]={
    .0010283801f,.0075987582f,.03600077213f,.1093606895f,.21300553771f,
    .2660117249f,
    .21300553771f,.1093606895f,.03600077213f,.0075987582f,.0010283801f};

template<bool backward>
__global__ void filter(const float *image,const float *target,float *tmp,
                       float *score,float *out,int h,int w,float factor,float l1,float squared,float smooth,float4 shape){
    constexpr int IN=backward?3:2;
    constexpr int MID=backward?3:5;
    __shared__ float samples[IN][Q][P];
    __shared__ float vertical[MID][H][P];
    int x0=blockIdx.x*W,y0=blockIdx.y*H;
    int channel=blockIdx.z, n=w*h*3;
    int t=threadIdx.x;
    #pragma unroll
    for(int j=t;j<P*Q;j+=AREA){
        int col=j%P,row=j/P;
        int x=x0+col-5,y=y0+row-5;
        int i=(channel*h+y)*w+x;
        bool in=(unsigned)x<(unsigned)w && (unsigned)y<(unsigned)h;
        if constexpr(backward) {
            #pragma unroll
            for(int m=0;m<IN;++m) samples[m][row][col]=in?tmp[m*n+i]:0.f;
        } else {
            samples[0][row][col]=in?image[i]:0.f;
            samples[1][row][col]=in?target[i]:0.f;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=t;j<P*H;j+=AREA){
        int row=j/P,col=j%P;
        float accum[MID]={};
        #pragma unroll
        for(int k=0;k<11;++k){
            float r=gaussian[k];
            float a=samples[0][row+k][col], b=samples[1][row+k][col];
            accum[0]+=a*r; accum[1]+=b*r;
            if constexpr(backward){
                accum[2]+=r*samples[2][row+k][col];
            }else{
                accum[2]+=r*(a*a); accum[3]+=r*(b*b); accum[4]+=r*(a*b);
            }
        }
        #pragma unroll
        for(int m=0;m<MID;++m) vertical[m][row][col]=accum[m];
    }
    __syncthreads();
    int row=t/W,col=t%W;
    int x=x0+col,y=y0+row;
    if(x>=w || y>=h) return;
    int id=(channel*h+y)*w+x;
    float s[MID]={};
    #pragma unroll
    for(int k=0;k<11;++k){
        float r=gaussian[k];
        #pragma unroll
        for(int m=0;m<MID;++m) s[m]+=r*vertical[m][row][col+k];
    }
    if constexpr(backward){
        // The reconstruction term shares both pixel reads with SSIM.
        float delta=image[id]-target[id];
        float dl=smooth>0.f ? delta*rsqrtf(delta*delta+smooth*smooth)
                            : float((delta>0)-(delta<0));
        float structural=__fmul_rn(s[0]+(s[1]*image[id]+s[2]*target[id]),factor);
        out[id]=l1*(dl+squared*delta)+structural;
    }else{
        float u=s[0],v=s[1], varX=s[2]-u*u, varY=s[3]-v*v, cov=s[4]-u*v;
        // Match contrast separately from signed correlation. A texture
        // that drifts by a fraction of a pixel can retain its local energy.
        float lift=1.f+shape.y*rsqrtf(1.f+shape.w*fmaxf(0.f,varY));
        float mix=shape.x, noise=shape.z;
        float X=fmaxf(1.e-8f,varX+.5f*noise);
        float Y=fmaxf(1.e-8f,varY*lift*lift+.5f*noise);
        float root=sqrtf(X*Y);
        float a=2.f*u*v+.0001f;
        float b=(1.f-mix)*(2.f*lift*cov+noise)+2.f*mix*root;
        float c=u*u+v*v+.0001f, d=X+Y;
        float det=1.f/(c*d);
        float value=a*b*det;
        if(score) score[id]=value;
        float g=2.f*(value/d-mix*a*det*root/X);
        float j=2.f*a*det*(1.f-mix)*lift;
        float l=2.f*(v*b*det-u*value/c) + (u*g-v*j);
        bool valid=x>=5 && y>=5 && x<w-5 && y<h-5;
        tmp[id]=valid?l:0.f;
        tmp[n+id]=valid?-g:0.f;
        tmp[2*n+id]=valid?j:0.f;
    }
}
}
extern "C" int ssimGrad(const float *image,const float* target,float *tmp,float *score,
                         float *out,int h,int w,float factor,float l1,float squared,float smooth,const float4 *param) {
    float4 shape=param?*param:make_float4(0.f,0.f,.0009f,0.f);
    using namespace local_ssim;
    dim3 grid((w+W-1)/W,(h+H-1)/H,3);
    filter<false><<<grid,local_ssim::AREA>>>(image,target,tmp,score,out,h,w,factor,l1,squared,smooth,shape);
    filter<true><<<grid,local_ssim::AREA>>>(image,target,tmp,score,out,h,w,factor,l1,squared,smooth,shape);
    CHECK(cudaGetLastError());
    return 0;
}
