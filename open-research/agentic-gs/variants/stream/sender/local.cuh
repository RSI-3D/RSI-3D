// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Compare each 4x4 patch against two lagging intensity estimates. One
// thread group of 16 covers an 8x8 tile on the stride-two raster.
__global__ void changeKernel(const uchar3 *__restrict__ rgb,
                             float2 *__restrict__ history,
                             float *__restrict__ score,
                             int w,int h,int cols,int rows,bool reset){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=i/16,c=blockIdx.y;
    if(tile>=cols*rows) return;
    int x=(tile%cols)*16+4*(i%4),y=(tile/cols)*16+4*((i/4)%4);
    float s=0.f;
    #pragma unroll
    for(int j=0;j<4;++j){
        int pos=(c*h+min(h-1,y+j))*w+min(w-4,x);
        #pragma unroll
        for(int k=0;k<4;++k) {
            uchar3 v=rgb[pos+k];
            s+=.25f*(v.x+v.z)+.5f*v.y;
        }
    }
    s*=1.f/16;
    int id=c*cols*rows*16+i;
    float2 p=reset?float2{s,s}:history[id];
    float d=s-p.x, slow=s-p.y;
    history[id]={p.x+.46f*d,p.y+.066f*slow};
    // A weak color fluctuation must occupy more pixels to compete
    // with a moving edge. Saturate large errors to limit outliers.
    float a=fminf(80.f,fabsf(d))+0.36f*fminf(80.f,fabsf(slow));
    float b=a;
    unsigned m=__activemask();
    #pragma unroll
    for(int k=8;k;k>>=1){
        a+=__shfl_xor_sync(m,a,k,16);
        b=fmaxf(b,__shfl_xor_sync(m,b,k,16));
    }
    if(!(i%16)) score[c*cols*rows+tile]=a*(1.f/16)+.18f*b;
}

extern "C" int change(const uchar3 *rgb, float2 *history, float *score,
                      int n,int w,int h,int reset){
    int cols=(w/2+7)/8,rows=(h/2+7)/8;
    changeKernel<<<dim3((cols*rows+7)/8,n),128>>>(rgb,history,score,w,h,cols,rows,reset);
    CHECK(cudaGetLastError());
    return 0;
}

// Slowly bring initial geometry into use. Moving points can
// change more rapidly using camera support as in B329.
__global__ void averageKernel(const float *p,float *out,const float *activity,int n,float cam_inv,
                              float floor,float extra,float positional){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=20*n) return;
    float active=__saturatef(activity[i%n]*cam_inv*2.f);
    float mix=__saturatef(floor+extra*active+(i<3*n?positional:0.f));
    out[i]+=mix*(p[i]-out[i]);
}
extern "C" int average(const Buffers *buf,float *out,int n,int views,float floor,float extra,float positional){
    averageKernel<<<(20*n+255)/256,256>>>(buf->p,out,buf->activity,n,1.f/views,floor,extra,positional);
    CHECK(cudaGetLastError());
    return 0;
}
