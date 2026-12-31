#pragma once
// Joint rounding of axis lengths, orientation and opacity. The objective
// compares anti-aliased 2D Gaussian functions under the directions from
// which the 3D Gaussian was actually visible in the training images.
#include <math.h>
#include "quantwidth.h"
#ifdef __CUDACC__
#define EL_FN __device__ __forceinline__
#else
#define EL_FN inline
#endif

namespace footprint {
EL_FN int lo(int a,int b){return a<b?a:b;}
EL_FN int hi(int a,int b){return a>b?a:b;}
EL_FN int limit(int a,int l,int h){return lo(h,hi(a,l));}
EL_FN float sq(float x){return x*x;}
struct V {
    float x,y,z;
    EL_FN float dot(V v) const {return x*v.x+y*v.y+z*v.z;}
    EL_FN V cross(V v)const{return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
    EL_FN V operator*(float s) const {return {x*s,y*s,z*s};}
    EL_FN V operator+(V v) const {return {x+v.x,y+v.y,z+v.z};}
    EL_FN V normalize() const {return *this*(1.f/sqrtf(dot(*this)));}
    EL_FN V cycle(int i) const {return i==0?*this:(i==1?V{y,z,x}:V{z,x,y});}
    EL_FN int face() const {
        float a=fabsf(x),b=fabsf(y),c=fabsf(z);
        return a>=b && a>=c?0:(b>=c?1:2);
    }
};
struct Frame {
    V i,j,k;
};
struct Moment {
    // E[v v^T], regularized and normalized to trace 1.
    float xx,yy,zz,xy,xz,yz;
    EL_FN float norm(V t) const {
        return t.x*(xx*t.x+2*xy*t.y)+t.y*(yy*t.y+2*yz*t.z)+t.z*(zz*t.z+2*xz*t.x);
    }
};
struct Ellipse {
    Frame basis;
    V eig;
    float trace2,det2;
    // For an orthographic projection with normal d the determinant of
    // the projected covariance is d^T adj(C) d. Both this determinant
    // and the projected trace have exact expectations under Moment.
    EL_FN void from(Frame axes,V v,const Moment& m) {
        basis=axes;
        eig=v;
        float a=m.norm(axes.i),b=m.norm(axes.j),c=m.norm(axes.k);
        trace2=v.x*(1-a)+v.y*(1-b)+v.z*(1-c);
        det2=v.y*v.z*a+v.x*v.z*b+v.x*v.y*c;
    }
    EL_FN float area2(float k)const {return det2+k*(trace2+k);}
    EL_FN float joint(const Moment& m,V t)const {
        return eig.x*m.norm(t.cross(basis.i))+eig.y*m.norm(t.cross(basis.j))+eig.z*m.norm(t.cross(basis.k));
    }
    EL_FN float midpoint(const Moment& m,const Ellipse& b,float blur)const {
        float cross=b.eig.x*joint(m,b.basis.i)+b.eig.y*joint(m,b.basis.j)+b.eig.z*joint(m,b.basis.k);
        return .25f*(det2+b.det2+cross)+blur*(blur+.5f*(trace2+b.trace2));
    }
};

struct Result {int base,a,b,alpha,rot; float cost;};
struct Fit {
    Moment m;
    Ellipse ref;
    float blur,area,mass,step,q0,q1,q2,alpha,price,reg;
    int levels,extra,cap,nonlinear,group;
    Result best;

    EL_FN void attempt(int base,int a,int b,int sx,int sy,int turn,int precision){
        bool major=a>=b;
        V p=major?ref.basis.i:ref.basis.k;
        V target=major?ref.basis.k:ref.basis.i;
        int offset=extra<=-16?extra+32:extra;
        offset-=precision*2;
        int u,r;
        width::select(offset,base,a,b,u,r);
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
        float angle=code*(3.14159265359f/(1<<r));
        V other=v*cosf(angle)+w*sinf(angle);
        Frame axes=major?Frame{n,other.cross(n),other}:Frame{other,n.cross(other),n};
        int ca=(a==cap)?a+(cap*2/3):a, cb=(b==cap)?b+(cap*2/3):b;
        float variance=expf(2.f*step*(q0-base));
        float minor=variance*expf(-2.f*step*ca);
        Ellipse e;
        e.from(axes,V{variance,minor,minor*expf(-2.f*step*cb)},m);
        float barea=sqrtf(fmaxf(1.e-15f,e.area2(blur)));
        float minv=1.f/sqrtf(fmaxf(1.e-15f,ref.midpoint(m,e,blur)));
        float f=sqrtf(fmaxf(1.e-15f,e.area2(blur*.036f)))/mass;
        float linear=f*area*minv;
        float quad=f*f*area/barea;
        // Approximate normalized squared distance between the filtered
        // functions. The opacity penalty protects occlusion boundaries.
        float ratio=fmaxf(.72f,fminf(1.34f,(linear+reg)/(quad+reg)));
        float raw=ratio*alpha;
        if(nonlinear==1)raw=powf(raw,2.f/3.f);
        if(nonlinear==2)raw=sqrtf(raw);
        int out=limit(int(rintf(raw*levels)),1,levels);
        // Check the nearest even opacity code under the same projected
        // Gaussian objective, including the explicit opacity penalty.
        if(extra>=(1<<26) && (out&1) && levels>=2){
            int alt=limit(int(rintf(raw*levels*.5f))*2,2,levels);
            float u0=float(alt)/levels,u1=float(out)/levels;
            if(nonlinear==1){u0*=sqrtf(u0);u1*=sqrtf(u1);}
            if(nonlinear==2){u0*=u0;u1*=u1;}
            u0/=alpha;u1/=alpha;
            float delta=(u0-u1)*((u0+u1)*(quad+reg)-2.f*(linear+reg));
            if(delta<5.f*price)out=alt;
        }
        float decoded=float(out)/float(levels);
        if(nonlinear==1)decoded*=sqrtf(decoded);
        if(nonlinear==2)decoded*=decoded;
        float gain=decoded/alpha;
        float shape=1.f+gain*(gain*quad-2.f*linear)+reg*sq(gain-1.f);
        float radius=sq(step*(base-q0))+sq(step*fminf(2.f,fmaxf(-2.f,base+a-q1)));
        float bits=u?log2f(float(3*g*g))+r:0.f;
        // Favor a shared even sublattice when the fitted appearance
        // changes little. All ordinary codes are still representable.
        if(extra>=(1<<26))bits+=float((a&1)+(b&1)+5*(out&1));
        float cost=shape+.012f*radius+price*(bits+(extra<=-16 && u?1.6f:0.f));
        if(cost<best.cost){
            int ori=(face*g+x)*g+y;
            best={base,a,b,out,ori+(code<<u)+(precision<<28),cost};
        }
    }
    EL_FN void test(int base,int a,int b,int sx,int sy,int turn) {
        // Quantize the final log ratio more coarsely as the
        // surface gets thinner. The precision setting limits only
        // the candidate set. No extra symbol is sent.
        if(group && b!=cap && a<cap){
            int spacing=group==2 ? (b<3?1:b<8?2:b<16?4:8)
                                 : (b<6?1:b<12?2:b<17?4:8);
            b=lo(cap,((b+spacing/2)/spacing)*spacing);
            if(group==1 && b>=cap-4)b=cap;
        }
        // Width zero means a sphere. Every other Gaussian chooses one
        // of four precision budgets for the two direction angles
        // and the roll. Keep the choice with the lowest priced distortion.
        int count=extra<=-16 && (a|b)?4:1;
        #pragma unroll 1
        for(int l=0;l<count;l++)attempt(base,a,b,sx,sy,turn,l);
    }
    EL_FN void optimize(int mode){
        int a0=limit(int(rintf(q0)),0,255),a1=limit(int(rintf(q1)),a0,255),a2=limit(int(rintf(q2)),a1,255);
        int A=lo(cap,a1-a0);
        int B=A==cap?0:lo(cap,a2-a1);
        best={a0,A,B,1,0,1.e20f};
        test(a0,A,B,0,0,0);
        if(mode>=2) {
            // Search a small lattice near the independently rounded scales.
            for(int i=-1;i<=1;i++)
                for(int j=-1;j<=1;j++)
                    for(int k=-1;k<=1;k++){
                        if(!(i|j|k))continue;
                        int x=a0+i, y=a1+j, z=a2+k;
                        if(x<0 || z>255 || x>y || y>z)continue;
                        if(a2-a1>cap+1 && k)continue;
                        int a=lo(cap,y-x),b=a==cap?0:lo(cap,z-y);
                        test(x,a,b,0,0,0);
                    }
        }
        if(mode>=3){
            int x=best.base,a=best.a,b=best.b;
            for(int i=-1;i<=1;i+=2){
                test(x,a,b,i,0,0);
                test(x,a,b,0,i,0);
                test(x,a,b,0,0,i);
            }
        }
    }
};
EL_FN void quantize(int i,int n,const float* params,const float* info,int* dst,
                     int levels,int extra,int cap,int mode,float cost,float stabilizer) {
    const float* a=params+i*16;
    Fit fit;
    float h=info?info[i]:0.f;
    float norm=h>1.e-6f?.89f*4.188790205f/h:0.f;
    float prior=norm?.11f/3.f:1.f/3.f;
    if(norm){
        fit.m=Moment{prior+info[21*n+i]*norm,prior+info[16*n+i]*norm,prior+info[18*n+i]*norm,
                     info[19*n+i]*norm,-info[20*n+i]*norm,-info[17*n+i]*norm};
    }else fit.m=Moment{prior,prior,prior,0,0,0};
    fit.q0=a[0];fit.q1=a[1];fit.q2=a[2];
    fit.step=a[3];
    Frame axes={{a[4],a[5],a[6]},{a[7],a[8],a[9]},{a[10],a[11],a[12]}};
    fit.nonlinear=levels>0?0:levels<-255?2:1;
    levels=levels>0?levels:(-levels)&255;
    float bottom=1.f/levels;
    if(fit.nonlinear==1)bottom*=sqrtf(bottom);
    if(fit.nonlinear==2)bottom*=bottom;
    fit.alpha=fmaxf(bottom,a[13]);
    fit.blur=fminf(2.e3f,fmaxf(.000001f,a[14]));
    fit.price=cost*a[15];
    fit.reg=stabilizer;
    fit.levels=levels;fit.extra=extra;fit.cap=cap;
    fit.ref.from(axes,V{1.f,expf(2.f*fit.step*(fit.q0-fit.q1)),expf(2.f*fit.step*(fit.q0-fit.q2))},fit.m);
    fit.area=sqrtf(fmaxf(1.e-15f,fit.ref.area2(fit.blur)));
    fit.mass=sqrtf(fmaxf(1.e-15f,fit.ref.area2(fit.blur*.036f)));
    fit.group=mode>>8;
    fit.optimize(mode&255);
    dst[i]=fit.best.base;
    dst[i+n]=fit.best.a;
    dst[i+2*n]=fit.best.b;
    dst[i+3*n]=fit.best.alpha;
    dst[i+4*n]=fit.best.rot;
}
} // namespace footprint

#ifdef __CUDACC__
__global__ void shapeRounding(int n,const float* params,const float* info,int* dst,
                              int levels,int extra,int cap,int mode,float cost,float stabilizer) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)footprint::quantize(i,n,params,info,dst,levels,extra,cap,mode,cost,stabilizer);
}
extern "C" int roundShapes(cudaStream_t stream,int n,const float* params,const float* info,int* dst,
                         int levels,int extra,int cap,int mode,float cost,float stabilizer) {
    shapeRounding<<<(n+127)/128,128,0,stream>>>(n,params,info,dst,levels,extra,cap,mode,cost,stabilizer);
    return cudaGetLastError();
}
#endif
#undef EL_FN
