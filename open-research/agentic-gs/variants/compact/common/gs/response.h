#pragma once
// Compact Gauss-Newton system for changing one quantized 3D Gaussian
// with the current visibility order and other primitives held constant.
#include "footprint.cuh"
#ifdef __CUDACC__
#define RESP __device__ __forceinline__
#else
#define RESP inline
#endif
namespace response {
using footprint::V;
using footprint::Frame;
using footprint::limit;
using footprint::sq;
using footprint::hi;
using footprint::lo;

constexpr int M=10,T=M+M*(M+1)/2;
RESP int index(int i,int j) {
    return i>=j?i*(i+1)/2+j:j*(j+1)/2+i;
}
// s stores all unique monomials through degree four, in total degree
// order and with the power of y increasing inside each group.
RESP int mono(int degree,int y) {return degree*(degree+1)/2+y;}
RESP int degree(int i){return i==0?0:i<3?1:2;}
RESP int power(int i){return i-mono(degree(i),0);}

struct Metric {
    float g[M],h[M*(M+1)/2];
    RESP void read(int n,int i,const float *array){
        #pragma unroll
        for(int k=0;k<M;k++)g[k]=array[k*n+i];
        #pragma unroll
        for(int k=0;k<T-M;k++)h[k]=array[(M+k)*n+i];
    }
    RESP void write(int n,int i,float *array)const{
        #pragma unroll
        for(int k=0;k<M;k++)array[k*n+i]+=g[k];
        #pragma unroll
        for(int k=0;k<T-M;k++)array[(M+k)*n+i]+=h[k];
    }
    // Unchanged camera intrinsics over a local point displacement.
    // Image attenuation is exp(-.5 t^T Q t). In the coordinates
    // (u,v)=W t, its relative derivative for a whitened perturbation
    // dC is .5 [u v] dC [u v]^T plus a determinant correction.
    RESP void project(const float *s,const float *x,const float *y,
                      const float *a,const float *b,const float *dc) {
        float J[M][6]={};
        J[0][0]=1.f;
        #pragma unroll
        for(int i=0;i<3;i++){
            J[i+1][1]=x[i];J[i+1][2]=y[i];
        }
        #pragma unroll
        for(int i=0;i<6;i++){
            int u=i<3?i:(i==5?1:0),v=i<3?i:(i==3?1:2);
            float f=u==v?1.f:2.f;
            float A=.5f*f*a[u]*a[v];
            float B=.5f*f*(a[u]*b[v]+a[v]*b[u]);
            float C=.5f*f*b[u]*b[v];
            J[i+4][0]=A*dc[0]+B*dc[1]+C*dc[2];
            J[i+4][3]=A;
            J[i+4][4]=B;
            J[i+4][5]=C;
        }
        #pragma unroll
        for(int i=0;i<M;i++){
            float grad=0.f,t[6]={};
            #pragma unroll
            for(int j=0;j<6;j++){
                grad+=s[j]*J[i][j];
                #pragma unroll
                for(int k=0;k<6;k++){
                    int id=mono(degree(j)+degree(k),power(j)+power(k));
                    t[k]+=J[i][j]*s[6+id];
                }
            }
            g[i]=grad;
            #pragma unroll
            for(int j=0;j<=i;j++){
                float sum=0.f;
                #pragma unroll
                for(int k=0;k<6;k++)sum+=J[j][k]*t[k];
                h[index(i,j)]=sum;
            }
        }
    }
};

struct Code {
    int base,a,b,op,rot,shift;
};
RESP float widthBits(int extra,int base,int a,int b){
    int u,r;
    width::select(extra,base,a,b,u,r);
    int grid=hi(1,int(sqrtf(float((1<<u)/3))));
    return u?log2f(float(3*grid*grid))+r:0.f;
}
struct Fit {
    Metric Q;
    Code initial,best;
    int levels,nonlinear,cap,extra,flags;
    float step,alpha,iH,strength,regular,cost,directionPrice,baseBits;
    Frame reference;
    RESP float opacity(int c)const{
        float x=float(c)/levels;
        return nonlinear==2?x*x:(nonlinear==1?x*sqrtf(x):x);
    }
    RESP int choose(float delta)const{
        if(!(flags&1))return initial.op;
        float x=fmaxf(0.f,alpha*(1.f+delta));
        if(nonlinear==2)x=sqrtf(x);
        if(nonlinear==1)x=powf(x,2.f/3.f);
        return limit(int(rintf(fminf(1.f,x)*levels)),hi(1,initial.op-2),lo(levels,initial.op+2));
    }
    RESP int stretch(int a)const{return a+(a==cap?cap*2/3:0);}
    // Minimize over opacity for the proposed fixed displacement
    // or shape, accounting for all cross terms with the opacity.
    RESP void evaluate(Code code,float cross,float score,float size) {
        int op=choose((strength*Q.g[0]-cross)*iH);
        float da=opacity(op)/alpha-1.f;
        float q=score+da*(Q.h[0]*da+2.f*(cross-strength*Q.g[0]));
        float price=directionPrice*size;
        float check=q*iH+price+regular*da*da;
        if(check<cost && check>-.22f){
            cost=check;
            best=code;
            best.op=op;
        }
    }
    RESP void move(int idx,float amount,int shift){
        Code code=initial;
        code.shift=shift;
        float v=amount*(Q.h[index(idx,idx)]*amount-2.f*strength*Q.g[idx]);
        evaluate(code,Q.h[index(0,idx)]*amount,v,0.f);
    }
    RESP void shape(Code code,Frame axes,float bits) {
        V old[3]={reference.i,reference.j,reference.k};
        V alt[3]={axes.i,axes.j,axes.k};
        int u=initial.base;
        int v=u+stretch(initial.a);
        int x=code.base;
        int y=x+stretch(code.a);
        int l[3]={u,v,v+stretch(initial.b)},r[3]={x,y,y+stretch(code.b)};
        float F[3][3];
        #pragma unroll
        for(int i=0;i<3;i++){
            #pragma unroll
            for(int j=0;j<3;j++){
                float scale=expf(step*float(l[i]-r[j]));
                F[i][j]=old[i].dot(alt[j])*scale;
            }
        }
        float ds[6];
        #pragma unroll
        for(int k=0;k<6;k++){
            int i=k<3?k:(k==5?1:0),j=k<3?k:(k==3?1:2);
            float v=0.f;
            #pragma unroll
            for(int t=0;t<3;t++)v+=F[i][t]*F[j][t];
            ds[k]=v-(i==j?1.f:0.f);
        }
        float cross=0.f,linear=0.f,quad=0.f;
        #pragma unroll
        for(int i=0;i<6;i++){
            cross+=ds[i]*Q.h[index(0,i+4)];
            linear+=ds[i]*Q.g[i+4];
            float a=0.f;
            #pragma unroll
            for(int j=0;j<6;j++)a+=ds[j]*Q.h[index(i+4,j+4)];
            quad+=ds[i]*a;
        }
        if(!(quad>=-.00001f*Q.h[0] && quad<.25f*Q.h[0]))return;
        evaluate(code,cross,quad-2.f*strength*linear,bits-baseBits);
    }
    RESP void attempt(int base,int a,int b,int sx,int sy,int turn) {
        if(base<0||base>255||a<0||b<0||a>cap||b>cap||(a==cap&&b))return;
        bool major=a>=b;
        V p=major?reference.i:reference.k;
        V target=major?reference.k:reference.i;
        int u,r;
        width::select(extra,base,a,b,u,r);
        int g=hi(1,int(sqrtf(float((1<<u)/3))));
        int face=u?p.face():0;
        V loc=p.cycle(face);
        int x=u?limit(int((loc.y/loc.x+1.f)*(.5f*g))+sx,0,g-1):0;
        int y=u?limit(int((loc.z/loc.x+1.f)*(.5f*g))+sy,0,g-1):0;
        float hx=(2*x+1.f)/g-1.f,hy=(2*y+1.f)/g-1.f;
        V n=V{1.f,hx,hy}.normalize().cycle(face?3-face:0);
        V v=V{-hx,1.f,0.f}.normalize().cycle(face?3-face:0);
        V w=n.cross(v);
        float phi=atan2f(target.dot(w),target.dot(v));
        int code=(int(rintf(phi*((1<<r)/3.14159265359f)))+turn)&((1<<r)-1);
        int rot=(face*g+x)*g+y+(code<<u);
        if(base==initial.base && a==initial.a && b==initial.b && rot==initial.rot)return;
        float angle=code*(3.14159265359f/(1<<r));
        V other=v*cosf(angle)+w*sinf(angle);
        Frame axes=major?Frame{n,other.cross(n),other}:Frame{other,n.cross(other),n};
        shape(Code{base,a,b,initial.op,rot,0},axes,u?log2f(float(3*g*g))+r:0.f);
    }
    RESP void optimize(float *stride){
        best=initial;
        cost=0.f;
        if(!(Q.h[0]>1.e-7f))return;
        iH=1.f/Q.h[0];
        alpha=opacity(initial.op);
        evaluate(initial,0.f,0.f,0.f);
        if(flags&2){
            #pragma unroll
            for(int i=0;i<3;i++){
                move(i+1,stride[i],i+1);
                move(i+1,-stride[i],-(i+1));
            }
        }
        if(flags&12){
            const int x=initial.base,y=initial.a,z=initial.b;
            baseBits=widthBits(extra,x,y,z);
            #pragma unroll 1
            for(int i=0;i<16;i++){
                int t=i/2,d=(i&1)?1:-1;
                if(t<3 ? !(flags&4) : !(flags&8))continue;
                int X=x+((t==3||t==4)?d:0);
                int A=y+(t==4?-d:(t==5||t==6)?d:0);
                int B=z+(t==6?-d:t==7?d:0);
                attempt(X,A,B,t==0?d:0,t==1?d:0,t==2?d:0);
            }
        }
    }
};
RESP void optimize(int i,int n,const float *metric,const float *axes,const int *input,int *output,
                   int levels,int extra,int cap,int flags,float step,float strength,float damping,float price) {
    Fit fit;
    fit.Q.read(n,i,metric);
    fit.initial={input[i],input[i+n],input[i+2*n],input[i+3*n],input[i+4*n],0};
    fit.levels=levels>0?levels:(-levels)&255;
    fit.nonlinear=levels>0?0:levels<-255?2:1;
    fit.extra=extra;
    fit.cap=cap;
    fit.flags=flags;
    fit.step=step;
    fit.strength=strength;
    fit.regular=damping;
    fit.directionPrice=price;
    const float* p=axes+12*i;
    fit.reference={{p[0],p[1],p[2]},{p[3],p[4],p[5]},{p[6],p[7],p[8]}};
    float stride[3]={p[9],p[10],p[11]};
    fit.optimize(stride);
    output[i]=fit.best.base;output[i+n]=fit.best.a;output[i+2*n]=fit.best.b;
    output[i+3*n]=fit.best.op;output[i+4*n]=fit.best.rot;output[i+5*n]=fit.best.shift;
}
}
#undef RESP
