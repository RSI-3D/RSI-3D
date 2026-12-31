// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Select LGS1 absolute shape symbols in projected space. The profile
// integrals include the reader's fixed pixel floor and the quantized
// rotation. All alternatives cost exactly 20 bytes.
struct FlatProfile {
    float3 x,y;
    Ellipse target;
    float floor,invArea,weight;
};
D float4 integerUnit(float4 a){
    float t=rsqrtf(fmaxf(1.f,dot(a,a)));
    return {t*a.x,t*a.y,t*a.z,t*a.w};
}
D float4 bestRotation(float4 r,int steps){
    float maximum=fmaxf(fmaxf(fabsf(r.x),fabsf(r.y)),fmaxf(fabsf(r.z),fabsf(r.w)));
    float high=126.94f/fmaxf(.5f,maximum);
    float4 best={127,0,0,0};
    float score=1.e30f;
    for(int j=0;j<=steps;j++){
        float s=j?high-(j-1)*4.618034f:127.f;
        float4 v={rintf(s*r.x),rintf(s*r.y),rintf(s*r.z),rintf(s*r.w)};
        float4 u=integerUnit(v);
        float cost=sq(r.x-u.x)+sq(r.y-u.y)+sq(r.z-u.z)+sq(r.w-u.w);
        if(cost<score && dot(v,v)>0){score=cost;best=v;}
    }
    return best;
}
// Representatives are chosen from cameras which saw this point in the
// causal fit. Include both a strong view and a separated view.
D FlatProfile profile(const Frame &f,const float *p,float4 r,float4 q,int cam,float weight){
    const float *m=f.rig+cam*22;
    const float3 a={m[0],m[1],m[2]},b={m[4],m[5],m[6]},z={m[8],m[9],m[10]};
    float3 view={p[0]-m[12],p[f.n]-m[13],p[2*f.n]-m[14]};
    float depth=fmaxf(.5f,angularDot(z,view));
    float3 gx=offset(a,z,bound(angularDot(a,view)/depth,-1.f,1.f));
    float3 gy=offset(b,z,bound(angularDot(b,view)/depth,-1.f,1.f));
    float blur=f.pixelVar*depth*depth/sq(f.footScale);
    Ellipse A=projectEllipse(p,f.n,r,gx,gy,blur);
    return {localAxis(q,gx),localAxis(q,gy),A,blur,rsqrtf(A.det()),weight};
}
D void integrate(const FlatProfile &g,float3 v,float &ratio,float &product){
    const float3 x=g.x,y=g.y;
    Ellipse B={v.x*x.x*x.x+v.y*x.y*x.y+v.z*x.z*x.z+g.floor,
               v.x*x.x*y.x+v.y*x.y*y.y+v.z*x.z*y.z,
               v.x*y.x*y.x+v.y*y.y*y.y+v.z*y.z*y.z+g.floor};
    const Ellipse A=g.target;
    Ellipse C={A.xx+B.xx,A.xy+B.xy,A.yy+B.yy};
    float area=g.weight*sqrtf(B.det());
    ratio+=area*g.invArea;
    product+=2.f*area*rsqrtf(C.det());
}
__device__ __noinline__ void chooseShape(Frame f,int i,Byte *a){
    int n=f.n;
    const float *p=f.p+i;
    float *q=f.q+i;
    float4 r=quat(p,n),rot=bestRotation(r,int(f.rotSteps));
    float4 quant=integerUnit(rot);
    if(f.rotSteps>0.f){
        q[9*n]=rot.x;q[10*n]=rot.y;q[11*n]=rot.z;q[12*n]=rot.w;
        a[12]=128+int(rot.x);a[13]=128+int(rot.y);a[14]=128+int(rot.z);a[15]=128+int(rot.w);
    }
    if(!f.enableFit)return;
    int seen=0,other=0;
    float peak=0.f,alt=0.f;
    for(int c=0;c<f.cams;c++){
        float v=f.visible[c*n+i];
        if(v>peak){seen=c;peak=v;}
    }
    if(peak<1.e-5f)return;
    const float *base=f.rig+22*seen;
    for(int c=0;c<f.cams;c++){
        const float *m=f.rig+22*c;
        float range=norm3(m[12]-base[12],m[13]-base[13],m[14]-base[14]);
        float v=f.visible[c*n+i]*range;
        if(v>alt){other=c;alt=v;}
    }
    float second=alt>0.f?f.otherView:0.f;
    FlatProfile g=profile(f,p,r,quant,seen,1.f-second);
    FlatProfile h=profile(f,p,r,quant,other,second);
    int lo[3];
    float before[3],lower[3],higher[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        float z=bound(p[(6+j)*n]*12.f,-156.f,99.f);
        before[j]=z;
        lo[j]=min(98,__float2int_rd(z));
        lower[j]=__expf(lo[j]*(1.f/6));
        higher[j]=lower[j]*1.181360413f;
    }
    float best=1.e10f;
    int choice=0,code=a[16];
    float alpha=fmaxf(1.e-7f,sigmoid(p[13*n]));
    #pragma unroll 1
    for(int k=0;k<8;k++){
        float3 v={k&1?higher[0]:lower[0],k&2?higher[1]:lower[1],k&4?higher[2]:lower[2]};
        float ratio=0,product=0;
        integrate(g,v,ratio,product);
        integrate(h,v,ratio,product);
        float prior=f.areaPrior;
        float newA=bound(alpha*(product+prior)/(ratio+prior),1.e-7f,.9999998f);
        int op=ui(__logf(newA/(1.f-newA))*8.f+128.f);
        float t=sigmoid((op-128)*.125f)/alpha;
        float error=1.f+t*(ratio*t-2.f*product)+prior*sq(t-1.f);
        #pragma unroll
        for(int j=0;j<3;j++)error+=f.axisPrior*sq((lo[j]+((k>>j)&1)-before[j])*(1.f/12));
        if(error<best){best=error;choice=k;code=op;}
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        int value=lo[j]+((choice>>j)&1);
        a[9+j]=value+156;
        q[(6+j)*n]=value/12.f;
    }
    a[16]=code;q[13*n]=(code-128)*.125f;
}
