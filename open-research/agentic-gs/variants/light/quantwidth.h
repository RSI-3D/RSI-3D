#pragma once
#ifdef __CUDACC__
#define WIDTH_FN __device__ __host__ __forceinline__
#else
#define WIDTH_FN inline
#endif
namespace width {
WIDTH_FN int smaller(int a,int b){return a<b?a:b;}
WIDTH_FN int larger(int a,int b){return a>b?a:b;}
WIDTH_FN int clip(int t,int a,int b){return smaller(larger(t,a),b);}
// Axis-angle precision from projected eccentricity. Units for the
// intermediate quantities are 1/128 octave. For a thin surface use
// the limiting apparent aspect at the anti-aliasing scale. This limits
// the number of bits for a normal that projects almost identically.
WIDTH_FN void select(int ex,int base,int a,int b,int &u,int &v) {
    int mid=smaller(a,b);
    if(ex<32){
        u=(a+b)?clip(8+ex+(a+b+1)/3,5,19):0;
        v=mid?clip(2+((ex+1)>>1)+(mid+2)/2,1,9):0;
        return;
    }
    int step=(ex>>5)&63;
    int size=(ex>>11)&31;
    int bias=(ex&31)-16;
    int roll=((ex>>16)&31)-16;
    int offset=((ex>>21)&31)-16;
    int x=a*step,y=b*step;
    int head=larger(0,128*size-(base-32)*step);
    int aspect=2*smaller(x,head)+smaller(y,larger(32,head-x));
    u=(a+b)?clip((1056+128*bias+16*offset+aspect+64)>>7,5,19):0;
    int r=a>=b?smaller(480,(y*23+16)>>5):x;
    v=mid?clip((461+64*(bias+1)+16*roll+r+64)>>7,1,9):0;
}
}
#undef WIDTH_FN
