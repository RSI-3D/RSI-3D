#pragma once
// Fit the appearance field to the final Gaussians. Use the same projection
// and compositing implementation used to render a novel view, in linearized
// camera space. These scratch images never leave the fitting process.
namespace solve {
__global__ void packNative(int n,const float4* xyz,const float4* size,const float4* rotation,
                          const float4* color,const uint4* coeffs,float4* pos,Cov* cov,uint4* sh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 p=xyz[i],sc=size[i],q=rotation[i],c=color[i];
    float3 s={__expf(sc.x),__expf(sc.y),__expf(sc.z)};
    float loga=-__log2f(1.f+__expf(-p.w));
    float extent2=(2.f/LOG2E)*fmaxf(0.f,LOG255+loga+.004f);
    float ext=sqrtf(extent2)*fmaxf(s.x,fmaxf(s.y,s.z));
    pos[i]={p.x,p.y,p.z,ext};
    float f=rsqrtf(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
    float r=f*q.x,x=f*q.y,y=f*q.z,z=f*q.w;
    float3 u=cmul(s,1-2*(y*y+z*z),2*(x*y-r*z),2*(x*z+r*y));
    float3 v=cmul(s,2*(x*y+r*z),1-2*(x*x+z*z),2*(y*z-r*x));
    float3 w=cmul(s,2*(x*z-r*y),2*(y*z+r*x),1-2*(x*x+y*y));
    constexpr float k=.2820947918f;
    cov[i]={{dot(u,u),dot(u,v),dot(u,w),dot(v,v)},
            {dot(v,w),dot(w,w),hpack(loga,c.x*k+.5f),hpack(c.y*k+.5f,c.z*k+.5f)}};
    uint4 a=coeffs[i],b=coeffs[i+3*n],d=coeffs[i+n];
    const float factors[16]={0.f,-.4886025119f,.4886025119f,-.4886025119f,
        1.0925484306f,-1.0925484306f,.3153915653f,-1.0925484306f,.5462742153f,
        -.5900435899f,2.8906114426f,-.4570457995f,.3731763326f,
        -.4570457995f,1.4453057213f,-.5900435899f};
    uint4 lo={},hi={},diff={};
    #pragma unroll
    for(int j=0;j<15;j++){
        float y0=__half2float(j<8?((half*)&a)[j]:((half*)&b)[j-8]);
        if(j<3){
            float cr=__half2float(((half*)&d)[j]);
            float cb=__half2float(((half*)&d)[j+4]);
            y0+=.7f*cr-.15f*cb;
            ((half*)&diff)[j]=__float2half(-cr*factors[j+1]);
            ((half*)&diff)[j+4]=__float2half((cb-cr)*factors[j+1]);
        }
        if(j<7)((half*)&lo)[j+1]=__float2half(y0*factors[j+1]);
        else ((half*)&hi)[j-7]=__float2half(y0*factors[j+1]);
    }
    int slot=96*(i>>5)+(i&31);
    sh[slot]=lo; sh[slot+32]=hi; sh[slot+64]=diff;
}

extern "C" int packNativeCUDA(cudaStream_t stream,int n,const float4* pos,const float4* size,
                              const float4* rot,const float4* col,const uint4* sh,
                              float4* dst,Cov* cov,uint4* coeffs){
    packNative<<<(n+255)/256,256,0,stream>>>(n,pos,size,rot,col,sh,dst,cov,coeffs);
    return int(cudaGetLastError());
}

DEV float linearize(float s,float q,Tune t){
    auto delta=[&](float c){float p=c*c;return c+t.pedestal+t.curve*(c*.25f-.98f*p*p);};
    return s+q*delta(s+q*delta(s));
}

// Bilinear interpolation keeps the per-view fit linear in brightness.
DEV float read(const half* pix,int w,int h,float x,float y){
    x=fminf(w-1.001f,fmaxf(0.f,x));
    y=fminf(h-1.001f,fmaxf(0.f,y));
    int u=int(x),v=int(y);
    pix+=v*w+u;
    float a=__half2float(pix[0]),b=__half2float(pix[1]);
    float c=__half2float(pix[w]),d=__half2float(pix[w+1]);
    a+=(x-u)*(b-a);c+=(x-u)*(d-c);
    return a+(y-v)*(c-a);
}

__global__ void fit(int w,int h,int pitch,Tune t,const float4* pred,const half* target,
                    const float4* offset,signed char* grid,int slopes,int channels,const float4* calibration,float gain){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int v=blockIdx.y*blockDim.y+threadIdx.y;
    if(4*u>=w || 4*v>=h)return;
    int cell=v*pitch+u;
    grid+=channels*cell;
    float4 off=*offset;
    auto qt=[](float x){return (signed char)max(-127,min(127,__float2int_rn(x)));};
    auto code=[](float x){return min(14,max(0,7+__float2int_rn(copysignf(sqrtf(fabsf(x)/.52f),x))));};
    float red[4],blue[4];
    float sumr=0.f,sumb=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        float lum[4];
        float ar=0.f,ab=0.f;
        #pragma unroll
        for(int i=0;i<4;i++){
            int x=min(w-1,4*u+2*(j&1)+(i&1)),y=min(h-1,4*v+2*(j>>1)+(i>>1));
            int k=y*w+x;
            float4 p=pred[k];
            float dx=(x-.5f*(w-1))/w,dy=(y-.5f*(h-1))/w;
            float r=dx*dx+dy*dy;
            float q=t.linear*(r-.119f)+t.quartic*(r*r-.022f);
            float2 d=registration::offset(x,y,w,h,p.w,calibration[0],calibration+1,
                                            reinterpret_cast<const float2*>(calibration+8));
            float u=x+gain*d.x,v=y+gain*d.y;
            float a=linearize(read(target,w,h,u,v),q,t);
            float b=linearize(read(target+w*h,w,h,u,v),q,t);
            float c=linearize(read(target+2*w*h,w,h,u,v),q,t);
            a+=off.x+(a-.45f)*off.w-p.x;
            b+=off.y+(b-.45f)*off.w-p.y;
            c+=off.z+(c-.45f)*off.w-p.z;
            lum[i]=(.30f*a+.55f*b+.15f*c)*128.f;
            ar+=a-b;
            ab+=c-b;
        }
        grid[j]=qt(lum[0]+lum[1]+lum[2]+lum[3]);
        red[j]=ar*256.f;
        blue[j]=ab*256.f;
        sumr+=red[j]*.25f;
        sumb+=blue[j]*.25f;
        if(slopes){
            float center=lum[0]+lum[1]+lum[2]+lum[3];
            float gx=lum[1]+lum[3]-lum[0]-lum[2];
            float gy=lum[2]+lum[3]-lum[0]-lum[1];
            float diag=lum[0]+lum[3]-lum[1]-lum[2];
            int tag=0;
            if(slopes>=2){
                // Two bits above the mean select the retained pair in
                // mode 2, or extend the range code in mode 3.
                float x=fabsf(gx),y=fabsf(gy),d=fabsf(diag);
                if(slopes==3){
                    int id=walsh::encode(gx,gy,diag);
                    grid[6+j]=id&255;
                    tag=id>>8;
                }else if(x<d && x<y) gx=diag,tag=1;
                else if(y<d) gy=diag,tag=2;
                int value=max(-31,min(31,__float2int_rn(copysignf(sqrtf(fabsf(center)*7.55f),center))));
                grid[j]=(value+32)|(tag<<6);
            }
            if(slopes!=3)grid[6+j]=code(gx)|(code(gy)<<4);
        }
    }
    if(slopes){
        #pragma unroll
        for(int j=0;j<3;j++){
            int a=walsh::quant(walsh::contrast(red,j));
            int b=walsh::quant(walsh::contrast(blue,j));
            grid[10+j]=a|(b<<4);
        }
    }else{
        signed char* out=grid+6;
        #pragma unroll
        for(int j=0;j<4;j++)out[j]=code(red[j]-sumr)|(code(blue[j]-sumb)<<4);
    }
    grid[4]=qt(sumr);
    grid[5]=qt(sumb);
    if(!slopes)for(int j=0;j<3;j++)grid[10+j]=0;
}
extern "C" void fitCUDA(cudaStream_t stream,int w,int h,int pitch,Tune t,const float4* pred,
                        const half* target,const float4* offset,signed char* grid,int slopes,int channels,const float4* calibration,float gain){
    fit<<<dim3((w+63)/64,(h+31)/32),dim3(16,8),0,stream>>>(w,h,pitch,t,pred,target,offset,grid,slopes,channels,calibration,gain);
}
}
