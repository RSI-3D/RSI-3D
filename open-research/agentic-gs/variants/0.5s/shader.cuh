#pragma once
namespace photo {
constexpr int K=8;
struct CameraData {
    float3 r,u,z,t,o;
    float fx,fy;
};
struct Projection {
    float4 x,y,z,o;
};
struct Neighbors {
    Projection a[K];
    float confidence;
};
struct Field {
    const CameraData* poses;
    Neighbors *list;
    cudaTextureObject_t tex;
    int count,w,h;
    float invRadius,orient,exponent,weight,direction,normalize,regularizer;
    int pixel;
    float balance,coherence,phase,depthMix,depthFocus,edgeFade,matching,transfer,alignBase,occlusion,tol,fineWidth,fineGain,fineBalance,fineCorr,rangeGate,spread,bump,tangent,fade,plane,curvature,power,warp,reach,guard,zBias,scatter,alignWarp,alignEpi,contrastFloor,window,angleClamp,lightMix,exponentGain,exponentBase,darkLimit,nudge;
    cudaTextureObject_t gainGrid;
};

DEV float3 sub(float3 a, float3 b){
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
DEV float3 xyz(float4 a){return {a.x,a.y,a.z};}
DEV float4 row(float3 a,float s,float w){return {a.x*s,a.y*s,a.z*s,w};}
DEV float norm2(float3 a){return dot(a,a);}

// Choose projective bases on device by distance between optical centers
// and axes. No camera IDs or ordering of target poses are involved.
__global__ void neighbors(Field f,const float *eye,const float *view) {
    float3 o={eye[0],eye[1],eye[2]},z={view[2],view[6],view[10]};
    constexpr int W=256;
    __shared__ Key candidates[W];
    __shared__ int ids[K];
    int i=threadIdx.x;
    for(int k=0;k<K;k++){
        Key best=~Key(0);
        for(int j=i;j<f.count;j+=W){
            bool used=false;
            for(int r=0;r<k;r++)used|=ids[r]==j;
            if(used)continue;
            CameraData c=f.poses[j];
            float d=norm2(sub(c.o,o))*f.invRadius*f.invRadius+norm2(sub(c.z,z))*f.orient*f.orient;
            Key key=(Key(__float_as_uint(fmaxf(1e-7f,d)))<<32)|unsigned(j);
            if(key<best)best=key;
        }
        candidates[i]=best;
        __syncthreads();
        #pragma unroll
        for(int s=W/2;s>0;s>>=1){
            if(i<s && candidates[i+s]<candidates[i])candidates[i]=candidates[i+s];
            __syncthreads();
        }
        if(!i) {
            int id=ids[k]=int(candidates[0]);
            CameraData c=f.poses[max(0,id)];
            float d=__uint_as_float(unsigned(candidates[0]>>32));
            f.list->a[k]={row(c.r,c.fx*.25f,float((id&15)*f.w)),
                row(c.u,c.fy*.25f,float((id>>4)*f.h)),row(c.z,1.f,d),row(c.o,1.f,0.f)};
        }
        __syncthreads();
    }
    if(!i){
        float d0=f.list->a[0].z.w;
        float total=0.f;
        for(int j=0;j<min(K,f.count);j++){
            float w=powf(d0/f.list->a[j].z.w,f.exponent);
            f.list->a[j].o.w=w;
            total+=w;
        }
        for(int j=0;j<K;j++)f.list->a[j].o.w/=total;
        // Correct a lopsided neighborhood by increasing the influence
        // of samples on the opposite side of the pose being shaded.
        if(f.balance){
            float3 d={},rot={};
            float3 deltas[K],axes[K];
            for(int j=0;j<min(K,f.count);j++){
                auto q=f.list->a[j];
                float scale=rsqrtf(q.z.w);
                float3 v=sub(xyz(q.o),o),r=sub(xyz(q.z),z);
                deltas[j]=xyz(row(v,scale*f.invRadius,0));
                axes[j]=xyz(row(r,scale*f.orient,0));
                float w=q.o.w;
                d.x+=w*deltas[j].x;d.y+=w*deltas[j].y;d.z+=w*deltas[j].z;
                rot.x+=w*axes[j].x;rot.y+=w*axes[j].y;rot.z+=w*axes[j].z;
            }
            float norm=0;
            for(int j=0;j<min(K,f.count);j++){
                float bias=dot(deltas[j],d)+dot(axes[j],rot);
                float a=f.list->a[j].o.w*__expf(-bias*f.balance);
                f.list->a[j].o.w=a;
                norm+=a;
            }
            for(int j=0;j<K;j++)f.list->a[j].o.w/=norm;
        }
        if(f.phase) for(int j=0;j<min(K,f.count);j++){
            CameraData c=f.poses[ids[j]];
            f.list->a[j].z.w=hpack(f.phase*c.t.x,f.phase*c.t.y);
        }
        f.list->confidence=__saturatef(1.25f-3.f*d0);
    }
}

// Interpolate a local estimate of the residual over rays arriving at
// one Gaussian. Distant or unsupported rays revert to the harmonic fit.
DEV float3 shade(const Field& f,float4 p,float3 rgb,const float* eye) {
    float3 v=sub(xyz(p),{eye[0],eye[1],eye[2]});
    float inv=rsqrtf(norm2(v)+1.e-18f);
    float3 sum={};
    float mass=0,energy=0;
    float ey=0.f,ey2=0.f,ey3=0.f;
    float original=0.f,high=0.f,den=0.f,total=0.f,sq=0.f;
    #pragma unroll 2
    for(int i=0;i<K;i++) {
        Projection a=f.list->a[i];
        float w=a.o.w;
        if(w<.008f) continue;
        float3 q=sub(xyz(p),xyz(a.o));
        float z=dot(xyz(a.z),q);
        if(z<.2f) continue;
        float x=dot(xyz(a.x),q)/z+.5f*f.w;
        float y=dot(xyz(a.y),q)/z+.5f*f.h;
        float u0=x-.5f*f.w,v0=y-.5f*f.h;
        if(f.phase){
            float2 shift=hunpack(a.z.w);
            x+=shift.x;
            y+=shift.y;
        }
        if(x<0 || y<0 || x>=f.w || y>=f.h) continue;
        x=fminf(f.w-.5f,fmaxf(.5f,x))+a.x.w;
        y=fminf(f.h-.5f,fmaxf(.5f,y))+a.y.w;
        float4 aux={};
        if(f.phase){
            y+=(f.curvature?2.f:1.f)*a.y.w;
            aux=tex2D<float4>(f.tex,x,y+f.h);
            // The point on the destination ray suggested by the source
            // depth lies on the epipolar line. Limit the displacement
            // separately in relative depth and in texture pixels.
            if(f.warp && aux.x>.015f){
                float dz=1.f+f.zBias-z*f.invRadius/aux.x;
                float vv=dot(xyz(a.z),v);
                float den=1.f/fmaxf(vv,z*.6f);
                float dx=(dot(xyz(a.x),v)*den-u0)*dz;
                float dy=(dot(xyz(a.y),v)*den-v0)*dz;
                float damp=1.f+f.guard*dz*dz;
                float ratio=f.warp*rsqrtf(damp+(dx*dx+dy*dy)/(f.reach*f.reach))*rsqrtf(damp);
                x=fminf(a.x.w+f.w-.5f,fmaxf(a.x.w+.5f,x+ratio*dx));
                float oy=(f.curvature?3.f:2.f)*a.y.w;
                y=fminf(oy+f.h-.5f,fmaxf(oy+.5f,y+ratio*dy));
            }
            // The brightness of the exact same splats seen from a
            // different basis gives a local signal for small offsets.
            // Estimate displacement with the directional derivative in
            // the epipolar plane. Limit changes near occlusion edges.
            if(f.alignWarp){
                float4 g=tex2D<float4>(f.tex,x,y+2.f*f.h);
                float4 brightness=tex2D<float4>(f.tex,x,y);
                float3 ly={.3f,.55f,.15f};
                float dl=(brightness.w-1.f)*(1.f/254.f)-dot(rgb,ly)+f.lightMix*dot(xyz(brightness),ly);
                float vv=dot(xyz(a.z),v);
                float ex=dot(xyz(a.x),v)-u0*vv;
                float ey=dot(xyz(a.y),v)-v0*vv;
                float shift=(g.z*ex+g.w*ey)/(ex*ex+ey*ey+1.e-7f);
                float sx=g.z+f.alignEpi*(ex*shift-g.z),sy=g.w+f.alignEpi*(ey*shift-g.w);
                float depth=fabsf(z*f.invRadius/fmaxf(aux.x,.01f)-1.f);
                float factor=-f.alignWarp*dl/(sx*g.z+sy*g.w+f.contrastFloor+f.window*dl*dl);
                factor*=rsqrtf(1.f+f.angleClamp*depth*depth);
                float oy=3.f*a.y.w;
                x=fminf(a.x.w+f.w-.5f,fmaxf(a.x.w+.5f,x+sx*factor));
                y=fminf(oy+f.h-.5f,fmaxf(oy+.5f,y+sy*factor));
            }
            if(f.occlusion && aux.x>.015f){
                float dz=fmaxf(0.f,z*f.invRadius/aux.x-1.f-f.tol);
                w*=rsqrtf(1.f+f.occlusion*dz*dz);
            }
        }
        // Joint upsampling using the modeled brightness contrast
        // within the projected footprint to discount incompatible rays.
        float4 d={};
        if(f.rangeGate>0.f){
            float u=floorf(x-.5f)+.5f,v=floorf(y-.5f)+.5f;
            float dx=x-u,dy=y-v;
            dx+=f.bump*dx*(1.f-dx)*(dx-.5f);
            dy+=f.bump*dy*(1.f-dy)*(dy-.5f);
            float norm=0;
            float guide=1.f+254.f*dot(rgb,float3{.30f,.55f,.15f});
            #pragma unroll
            for(int j=0;j<4;j++){
                float4 a=tex2D<float4>(f.tex,u+(j&1),v+(j>>1));
                float g=(a.w-guide)*(1.f/254.f);
                float weight=(j&1?dx:1-dx)*(j>>1?dy:1-dy);
                weight*=rsqrtf(1.f+f.rangeGate*g*g);
                float4 slopes=tex2D<float4>(f.tex,u+(j&1),v+f.h+(j>>1));
                float du=x-u-(j&1),dv=y-v-(j>>1);
                float tx=slopes.z*du*(1.f-f.fade*fabsf(du));
                float ty=slopes.w*dv*(1.f-f.fade*fabsf(dv));
                float tilt=(tx+ty)*f.tangent;
                if(f.curvature){
                    float4 curv=tex2D<float4>(f.tex,u+(j&1),v+2.f*f.h+(j>>1));
                    float ux=fabsf(du),uy=fabsf(dv);
                    float gx=4.f*ux*(1.f-ux),gy=4.f*uy*(1.f-uy);
                    gx=gx*(1.f-f.power+f.power*gx);
                    gy=gy*(1.f-f.power+f.power*gy);
                    tilt+=f.curvature*(gx*curv.x+gy*curv.y);
                }
                a.x+=tilt;a.y+=tilt;a.z+=tilt;
                norm+=weight;
                d.x+=weight*a.x;d.y+=weight*a.y;d.z+=weight*a.z;d.w+=weight*a.w;
            }
            float k=1.f/fmaxf(.00001f,norm);
            d.x*=k;d.y*=k;d.z*=k;d.w*=k;
            w*=1.f+f.spread*(norm-1.f);
        }else d=tex2D<float4>(f.tex,x,y);
        if(d.w<=0.f)continue;
        float cosTheta=dot(v,q)*inv*rsqrtf(norm2(q));
        w/=1.f+f.direction*fmaxf(0.f,2-2*cosTheta);
        float3 lum={.30f,.55f,.15f};
        float dl=(d.w-1.f)*(1.f/254.f)-dot(rgb,lum);
        float distance=dl+f.alignBase*dot(xyz(d),lum);
        w*=rsqrtf(1.f+f.matching*distance*distance);
        float tweak=f.transfer*dl*rsqrtf(1+125.f*dl*dl);
        d.x+=tweak;d.y+=tweak;d.z+=tweak;
        float scale=w*rsqrtf(1+f.regularizer*norm2(xyz(d)));
        energy+=scale*scale*norm2(xyz(d))/fmaxf(1.e-8f,w);
        mass+=w*float(d.w>0);
        float signal=dot(xyz(d),lum);
        ey+=w*signal;
        ey2+=w*signal*signal;
        ey3+=w*signal*signal*signal;
        float detail=signal-aux.y;
        // A large local residual is more likely at an ambiguous or
        // changing surface. Favor a narrower angular interpolation there.
        int gw=(f.w+3)/4,gh=(f.h+3)/4;
        float gx=a.x.w/f.w*gw+fminf(gw-.5f,fmaxf(.5f,(x-a.x.w)*.25f));
        float gy=a.y.w/f.h*gh+fminf(gh-.5f,fmaxf(.5f,(y-3*a.y.w)*.25f));
        float4 local=tex2D<float4>(f.gainGrid,gx,gy);
        float adjust=fmaxf(-f.darkLimit,f.exponentGain*local.x+f.exponentBase*local.y);
        float aFine=powf(fmaxf(1.e-10f,w),fmaxf(.14f,f.fineWidth+adjust));
        aFine*=1.f+f.nudge*local.x;
        original+=scale*detail;
        high+=aFine*(scale/fmaxf(w,1.e-8f))*detail;
        den+=aFine;
        total+=aFine*detail*detail;
        sq+=aFine*aFine;
        sum.x+=scale*d.x;sum.y+=scale*d.y;sum.z+=scale*d.z;
    }
    float k=f.list->confidence*f.weight/(1.f+f.normalize*(mass-1.f));
    float consistency=(norm2(sum)+.000012f)/(mass*energy+.000012f);
    k*=fmaxf(.04f,1.f+f.coherence*(fminf(1.f,consistency)-.74f));
    float coeff=rsqrtf(fmaxf(1.e-12f,sq))*den;
    float sharp=high*mass/fmaxf(1.e-7f,den);
    float c=(high*high+1.e-6f)/(total*den+1.e-6f);
    float gain=f.fineGain*(1.f+f.fineBalance*(coeff-1.f))*(1.f+f.fineCorr*(c-.5f));
    // Robustify brightness when a single neighbor disagrees.
    // The signed third central moment moves the mean away from
    // asymmetric outliers, normalized by a regularized variance.
    float invMass=1.f/fmaxf(1.e-7f,mass);
    float avg=ey*invMass;
    float var=fmaxf(0.f,ey2*invMass-avg*avg);
    // The residual can matter more at positions with large angular
    // variation. Apply a modest change to the blend strength.
    k*=1.f+f.scatter*(.74f-rsqrtf(1.f+1800.f*var));
    float skew=ey3*invMass-avg*(3.f*var+avg*avg);
    float delta=gain*sharp-original-.128f*mass*skew/(var+.00045f);
    sum.x+=delta;sum.y+=delta;sum.z+=delta;
    return {fmaxf(0.f,rgb.x+k*sum.x),fmaxf(0.f,rgb.y+k*sum.y),fmaxf(0.f,rgb.z+k*sum.z)};
}
}
extern "C" int openTable(void* data,int width,int height,cudaTextureObject_t *tex) {
    cudaResourceDesc r={};
    r.resType=cudaResourceTypePitch2D;
    auto &t=r.res.pitch2D;
    t.devPtr=data;t.width=width;t.height=height;
    t.pitchInBytes=size_t(width)*8;
    t.desc=cudaCreateChannelDesc(16,16,16,16,cudaChannelFormatKindFloat);
    cudaTextureDesc desc={};
    desc.filterMode=cudaFilterModeLinear;
    return int(cudaCreateTextureObject(tex,&r,&desc,nullptr));
}
extern "C" int closeTable(cudaTextureObject_t tex) {return cudaDestroyTextureObject(tex);}
