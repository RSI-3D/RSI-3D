#pragma once

// Fit a small tensor product basis for radiometric errors on each optical
// plane. Use the moving residual of the actual model, robust to occlusion.
__global__ void updateField(Camera c, Workspace w, Lens lens, float4 *grid,
                            int width, int height, float mix, float balance,
                            float robustness, const float4 *warp) {
    int u=blockIdx.x*blockDim.x+threadIdx.x, v=blockIdx.y*blockDim.y+threadIdx.y;
    if(u>=width || v>=height || unsigned(*w.count)>unsigned(w.capacity))return;
    float dx=float(c.width)/width, dy=float(c.height)/height;
    float cx=(u+.5f)*dx+c.dx-.5f,cy=(v+.5f)*dy+c.dy-.5f;
    if(warp){
        float2 p=alignPoint({cx,cy},c,warp,.5f);
        cx=p.x; cy=p.y;
    }
    // Integrate over the cell at the subpixel phase of this update.
    float rx=.5f*fmaxf(1.f,dx)+.5f,ry=.5f*fmaxf(1.f,dy)+.5f;
    int x0=max(0,__float2int_ru(cx-rx)),y0=max(0,__float2int_ru(cy-ry));
    int x1=min(c.width,__float2int_ru(cx+rx)),y1=min(c.height,__float2int_ru(cy+ry));
    float4 o=*c.offset;
    int sz=c.width*c.height;
    float3 weighted={};
    float mass=0, strength=0;
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
        int k=x+y*c.width;
        float3 t=lens.compensate(c,{__half2float(c.image[k]),__half2float(c.image[k+sz]),
                                    __half2float(c.image[k+2*sz])},x,y);
        float3 correction=xyz(o)+(t-float3{.45f,.45f,.45f})*o.w;
        float4 p=w.colors[k];
        float3 residual=t-xyz(p)+correction*(1.f-balance);
        float support=__saturatef(rx-fabsf(x-cx))*__saturatef(ry-fabsf(y-cy));
        float a=support*__saturatef(2.f-2.f*p.w)*rsqrtf(1.f+robustness*dot(residual,residual));
        weighted=weighted+residual*a;
        mass+=a;
        strength+=support;
    }
    float4 old=grid[v*width+u];
    float3 delta=weighted*(1.f/(mass+.01f));
    float rate=old.w>0 ? mix : 1.f;
    float conf=mass/fmaxf(1.f,strength);
    grid[v*width+u]=make4(xyz(old)+(delta-xyz(old))*rate, old.w+(conf-old.w)*rate);
}

extern "C" int recordError(const Camera *cam,const Schedule *s,const Workspace *work,float4* field,
                           int width,int height,float mix,float balance,float robust){
    Lens lens={s->linear,s->quartic,s->pedestal,s->curve};
    updateField<<<dim3((width+31)/32,(height+7)/8),dim3(32,8)>>>(*cam,*work,lens,field,
                            width,height,mix,balance,robust,s->warp);
    return int(cudaGetLastError());
}

__global__ void encode(int n,const __half* sh,unsigned char* data){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float coeff[45];
    float maxabs=1.e-7f;
    #pragma unroll
    for(int k=0;k<15;++k) {
        int address=(i+(k>=8?3*n:0))*8+(k&7);
        float v=__half2float(sh[address]);
        float r=__half2float(sh[address+8*n]), b=__half2float(sh[address+16*n]);
        v-=.3f*r+.15f*b;
        coeff[k]=v+r;
        coeff[k+15]=v;
        coeff[k+30]=v+b;
        maxabs=fmaxf(maxabs,fmaxf(fabsf(v),fmaxf(fabsf(v+r),fabsf(v+b))));
    }
    #pragma unroll
    for(int k=0;k<31;k++){
        // R[0:15], G[0:8], B[0:8]. The other two high bands
        // repeat R[8:15] exactly with upper_chroma disabled.
        int src=k<23 ? k:k+7;
        data[k*n+i]=128+__float2int_rn(coeff[src]*(127.f/maxabs));
    }
    unsigned scale=__float_as_uint(maxabs*(1.f/127.f));
    #pragma unroll
    for(int j=0;j<3;j++)data[(j==0?31:73+j)*n+i]=(scale>>(8*(j+1)))&255;
}

extern "C" int encodeGrid(int n,const __half* sh,unsigned char* out){
    encode<<<(n+255)/256,256>>>(n,sh,out);
    return int(cudaGetLastError());
}

// A signed square-root code keeps extra precision near zero. Half of
// the per-cell storage buys twice as many samples at fixed byte count.
__device__ inline unsigned char compandGrid(float x) {
    float v=copysignf(sqrtf(2.f*fabsf(x)),x);
    return (unsigned char)(128+__float2int_rn(fminf(1.f,fmaxf(-1.f,v))*127.f));
}
__global__ void quantizeGrid(int n,const float4* src,uchar4* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 p=src[i];
    dst[i]=make_uchar4(compandGrid(p.x),compandGrid(p.y),compandGrid(p.z),
                       __float2int_rn(255.f*__saturatef(p.w)));
}
extern "C" int packGrid(int n,const float4* src,uchar4* dst){
    quantizeGrid<<<(n+255)/256,256>>>(n,src,dst);
    return int(cudaGetLastError());
}
