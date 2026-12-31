// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Approximate overlap of two quantized/update proposals in the tangent
// plane of the rig. Each footprint is a non-normalized Gaussian profile.
struct Ellipse {
    float xx,xy,yy;
    D float det()const{return fmaxf(1.e-17f,xx*yy-xy*xy);}
};
D float3 offset(float3 p,float3 k,float a){
    return {p.x-a*k.x,p.y-a*k.y,p.z-a*k.z};
}
D float3 localAxis(float4 r,float3 a){
    float w=r.x,x=r.y,y=r.z,z=r.w;
    return {a.x*(1-2*(y*y+z*z))+2*a.y*(x*y+w*z)+2*a.z*(x*z-w*y),
            2*a.x*(x*y-w*z)+a.y*(1-2*(x*x+z*z))+2*a.z*(y*z+w*x),
            2*a.x*(x*z+w*y)+2*a.y*(y*z-w*x)+a.z*(1-2*(x*x+y*y))};
}
D Ellipse projectEllipse(const float *p,int n,float4 r,float3 gx,float3 gy,float blur){
    float3 x=localAxis(r,gx),y=localAxis(r,gy);
    float a=__expf(2.f*p[6*n]),b=__expf(2.f*p[7*n]),c=__expf(2.f*p[8*n]);
    return {a*x.x*x.x+b*x.y*x.y+c*x.z*x.z+blur,
            a*x.x*y.x+b*x.y*y.y+c*x.z*y.z,
            a*y.x*y.x+b*y.y*y.y+c*y.z*y.z+blur};
}
D float bound(float v,float lo,float hi){return fminf(hi,fmaxf(lo,v));}

D void footprint(const Frame &f,const float *p,const float *q,float4 r,float4 o,
                 float alpha,float b,float op,float &sh,float &move,float &rel,float &dl){
    const Angular &a=*f.angular;
    const int n=f.n;
    const float3 x=a.axis[0],y=a.axis[1];
    float3 z={x.y*y.z-x.z*y.y,x.z*y.x-x.x*y.z,x.x*y.y-x.y*y.x};
    float3 view=offset({p[0],p[n],p[n*2]},a.center,1);
    float depth=fmaxf(1.f,angularDot(z,view));
    float3 gx=offset(x,z,bound(angularDot(x,view)/depth,-1.f,1.f));
    float3 gy=offset(y,z,bound(angularDot(y,view)/depth,-1.f,1.f));
    // Include the fixed player's 0.24-pixel-squared footprint floor.
    float blur=f.pixelVar*depth*depth;
    Ellipse A=projectEllipse(p,n,r,gx,gy,blur),B=projectEllipse(q,n,o,gx,gy,blur);
    Ellipse C={A.xx+B.xx,A.xy+B.xy,A.yy+B.yy};
    float aa=sqrtf(A.det()),bb=sqrtf(B.det()),det=C.det();
    // <new,old>/<old,old> is the peak amplitude to apply while leaving
    // the old shape in place. This is possible even in a 4-byte vector.
    float k=2.f*aa*rsqrtf(det);
    float target=bound(alpha*(1.f+f.massMix*(bound(k,.5f,2.f)-1.f)),1.e-7f,.9999998f);
    float ratio=target/fmaxf(1.e-7f,alpha);
    float area=bound(bb/aa,.015625f,64.f);
    float err=fmaxf(0.f,1.f+area*ratio*(ratio-2.f*k));
    sh+=f.projMix*(err-sh);
    if(f.massMix>0.f){
        dl=8.f*(bound(__logf(target/(1.f-target)),-16.f,15.875f)-q[13*n]);
        rel=fabsf(target-b)/fmaxf(.001f,op)*sqrtf(bound(area,.4f,2.5f));
    }
    float3 drift={p[0]-q[0],p[n]-q[n],p[2*n]-q[2*n]};
    float u=angularDot(drift,gx),v=angularDot(drift,gy);
    float norm=angularDot(drift,drift);
    float mahal=(u*u*C.yy+v*v*C.xx-2.f*u*v*C.xy)/det;
    float mean=bound(mahal/fmaxf(norm,1.e-13f),.08f*move,12.f*move);
    move+=f.motionMix*(mean-move);
}
