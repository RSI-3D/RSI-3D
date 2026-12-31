#pragma once
// Fit red and blue registration relative to green. Isolate the high
// spatial frequencies to avoid fitting broad color changes at edges.
namespace chromatic {
constexpr int views=20;
struct Images {
    int width,height,n;
    const __half *p[views];
};
__device__ inline float high(const __half *p,int w){
    return float(p[0])-.25f*(float(p[-w])+float(p[w])+float(p[-1])+float(p[1]));
}
__global__ void moments(Images im,float *dst){
    int w=im.width,h=im.height;
    int x=8*(blockIdx.x*32+threadIdx.x)+3;
    int y=8*(blockIdx.y*4+threadIdx.y)+3;
    float a[4]={},v[6]={};
    if(x<w-3 && y<h-3) {
        const __half *g=im.p[blockIdx.z]+w*h+y*w+x;
        float d=high(g,w);
        float red=high(g-w*h,w)-d, blue=high(g+w*h,w)-d;
        float gx=.5f*(float(g[1])-float(g[-1]));
        float gy=.5f*(float(g[w])-float(g[-w]));
        float hx=.5f*(high(g+1,w)-high(g-1,w));
        float hy=.5f*(high(g+w,w)-high(g-w,w));
        float weight=powf(1.f+2200.f*(red*red+blue*blue)+13.f*(gx*gx+gy*gy),-.65f);
        float u=(2.f*x+1.f-w)/w,t=(2.f*y+1.f-h)/w;
        float r=u*u+t*t-.45f;
        a[0]=gx*weight; a[1]=gy*weight;
        a[2]=weight*(gx*u+gy*t); a[3]=a[2]*r;
        v[0]=hx; v[1]=hy;
        v[2]=hx*u+hy*t; v[3]=v[2]*r;
        v[4]=red;v[5]=blue;
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<6;j++){
            float q=sumWarp(a[i]*v[j]);
            if(!threadIdx.x)atomicAdd(dst+6*i+j,q);
        }
    }
}
} // namespace chromatic

extern "C" int chromaticFit(const Camera *c,int count,float *dst){
    chromatic::Images im={};
    im.width=c->width; im.height=c->height;
    for(int i=0;i<count && im.n<chromatic::views;i++){
        if(c[i].width==im.width && c[i].height==im.height)
            im.p[im.n++]=c[i].image;
    }
    dim3 blocks((im.width+255)/256,(im.height+31)/32,im.n);
    chromatic::moments<<<blocks,dim3(32,4)>>>(im,dst);
    return int(cudaGetLastError());
}
