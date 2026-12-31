#pragma once
// Encode one ellipsoid per thread. Plane-major bytes make the transfers
// coalesced and let the decoder parse the fields without stride padding.
namespace dense {
using Byte=unsigned char;
__device__ int quant(float x,int hi){
    return min(hi,max(0,__float2int_rn(x)));
}
__global__ void pack(int n,const float4 *pos,const float4 *sc,const float4 *quat,
                     const float4 *color,const half *sh,const int *label,int compact,
                     float3 origin,float radius,Byte *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 p=pos[i],s=sc[i],q=quat[i],rgb=color[i];
    out+=i;
    float unit=radius*.72f;
    #pragma unroll
    for(int j=0;j<3;j++){
        int a=quant(32768.f+asinhf((((float*)&p)[j]-((float*)&origin)[j])/unit)*7168.f,65535);
        out[2*j*n]=a;
        out[(2*j+1)*n]=a>>8;
        out[(6+j)*n]=quant((12.f+((float*)&s)[j]-__logf(radius))*20.f,255);
    }
    // Retain the three smaller coordinates of a unit quaternion. Its
    // sign is arbitrary. The first remaining component has 8 bits, the
    // next two 7 bits each and the index of the largest takes 2 bits.
    int k=0;
    #pragma unroll
    for(int j=1;j<4;j++)if(fabsf(((float*)&q)[j])>fabsf(((float*)&q)[k]))k=j;
    float inv=rsqrtf(fmaxf(1.e-20f,q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w));
    float sign=copysignf(1.41421356237f*inv,((float*)&q)[k]);
    int a=quant(128.f+127.f*sign*((float*)&q)[(k+1)&3],255);
    int b=quant(64.f+63.f*sign*((float*)&q)[(k+2)&3],127);
    int c=quant(64.f+63.f*sign*((float*)&q)[(k+3)&3],127);
    out[9*n]=a;
    out[10*n]=b|(c<<7);
    out[11*n]=(c>>1)|(k<<6);
    out[12*n]=max(1,quant(255.f/(1.f+__expf(-p.w)),255));
    float y=.25f*(rgb.x+rgb.z)+.5f*rgb.y;
    out[13*n]=quant(128.f+y*(.2820947918f/.00625f),255);
    out[14*n]=quant(128.f+(rgb.x-rgb.z)*(.1410473959f/.00375f),255);
    out[15*n]=quant(128.f+(rgb.y-y)*(.2820947918f/.00375f),255);
    if(label){
        out[16*n]=label[i];
        return;
    }
    // 8*5 + 7*4 + 6*6 = 104 bits. Compand the higher orders
    // and the two chromatic differences independently.
    // DGS2 uses 3*5 + 5*4 + 7*3 + 6*4 = 80 bits on more
    // textured scenes. Spend the saving on spatial samples.
    unsigned bits=0;
    int cnt=0,col=16;
    #pragma unroll
    for(int j=0;j<21;j++){
        int channel=j<8?0:j<15?3:1;
        int offset=j<8?j:j<15?j-8:j<18?j-15:j-14;
        float v=__half2float(sh[8*(channel*n+i)+offset]);
        int width=compact?(j<3?5:j<8?4:j<15?3:4):(j<8?5:j<15?4:6);
        int z=1<<(width-1);
        float gain=compact?(j<3?5.7f:j<8?3.25f:j<15?1.70f:3.35f):
                          (j<8?5.7f:j<15?3.0f:11.5f);
        float mul=j<15?(compact && j>=8?32.f:24.f):46.f;
        int code=quant(z+asinhf(v*mul)*gain,2*z-1);
        bits|=unsigned(code)<<cnt;
        cnt+=width;
        if(cnt>=8){
            out[(col++)*n]=bits;
            bits>>=8;
            cnt-=8;
        }
    }
}
}
API void dense_pack(int n,const float4 *pos,const float4 *sc,const float4 *quat,
                    const float4 *rgb,const half *sh,const int *label,int compact,
                    float x,float y,float z,float radius,unsigned char *out){
    dense::pack<<<(n+255)/256,256>>>(n,pos,sc,quat,rgb,sh,label,compact,{x,y,z},radius,out);
}
