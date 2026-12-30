// A subgroup updates contiguous SH bands for each contributing Gaussian.
template<int Width,int Bands>
__global__ void directional_backward(int n,int stored,const float3* xyz,const float3* eye,
        const float3* sh,const bool* clamped,const float3* color_grad,float3* xyz_grad,
        float3* dc_grad,float3* sh_grad) {
    int t=blockIdx.x*blockDim.x+threadIdx.x, g=t/Width,lane=t%Width;
    if(g>=n) return;
    float3 grad=color_grad[g];
    if(!(grad.x || grad.y || grad.z)) return;
    if(clamped[3*g]) grad.x=0.f;
    if(clamped[3*g+1]) grad.y=0.f;
    if(clamped[3*g+2]) grad.z=0.f;
    if(!lane) dc_grad[g]=make_float3(.2820947918f*grad.x,.2820947918f*grad.y,.2820947918f*grad.z);
    if constexpr (Bands==0) return;
    float3 p=xyz[g],e=eye[0];
    float x=p.x-e.x,y=p.y-e.y,z=p.z-e.z;
    float inv=rsqrtf(fmaxf(1.e-20f,x*x+y*y+z*z));
    x*=inv;y*=inv;z*=inv;
    float b=0.f,bx=0.f,by=0.f,bz=0.f;
    if(lane<Bands) {
        switch(lane) {
        case 0: b=(-4.886025119e-01f)*y; bx=0.f; by=(-4.886025119e-01f); bz=0.f; break;
        case 1: b=(4.886025119e-01f)*z; bx=0.f; by=0.f; bz=(4.886025119e-01f); break;
        case 2: b=(-4.886025119e-01f)*x; bx=(-4.886025119e-01f); by=0.f; bz=0.f; break;
        case 3: b=(1.092548431e+00f)*x*y; bx=(1.092548431e+00f)*y; by=(1.092548431e+00f)*x; bz=0.f; break;
        case 4: b=(-1.092548431e+00f)*y*z; bx=0.f; by=(-1.092548431e+00f)*z; bz=(-1.092548431e+00f)*y; break;
        case 5: b=(-3.153915653e-01f)*x*x+(-3.153915653e-01f)*y*y+(6.307831305e-01f)*z*z; bx=(-6.307831305e-01f)*x; by=(-6.307831305e-01f)*y; bz=(1.261566261e+00f)*z; break;
        case 6: b=(-1.092548431e+00f)*x*z; bx=(-1.092548431e+00f)*z; by=0.f; bz=(-1.092548431e+00f)*x; break;
        case 7: b=(5.462742153e-01f)*x*x+(-5.462742153e-01f)*y*y; bx=(1.092548431e+00f)*x; by=(-1.092548431e+00f)*y; bz=0.f; break;
        case 8: b=(-1.770130770e+00f)*x*x*y+(5.900435899e-01f)*y*y*y; bx=(-3.540261540e+00f)*x*y; by=(-1.770130770e+00f)*x*x+(1.770130770e+00f)*y*y; bz=0.f; break;
        case 9: b=(2.890611443e+00f)*x*y*z; bx=(2.890611443e+00f)*y*z; by=(2.890611443e+00f)*x*z; bz=(2.890611443e+00f)*x*y; break;
        case 10: b=(4.570457995e-01f)*x*x*y+(4.570457995e-01f)*y*y*y+(-1.828183198e+00f)*y*z*z; bx=(9.140915989e-01f)*x*y; by=(4.570457995e-01f)*x*x+(1.371137398e+00f)*y*y+(-1.828183198e+00f)*z*z; bz=(-3.656366396e+00f)*y*z; break;
        case 11: b=(-1.119528998e+00f)*x*x*z+(-1.119528998e+00f)*y*y*z+(7.463526652e-01f)*z*z*z; bx=(-2.239057996e+00f)*x*z; by=(-2.239057996e+00f)*y*z; bz=(-1.119528998e+00f)*x*x+(-1.119528998e+00f)*y*y+(2.239057996e+00f)*z*z; break;
        case 12: b=(4.570457995e-01f)*x*x*x+(4.570457995e-01f)*x*y*y+(-1.828183198e+00f)*x*z*z; bx=(1.371137398e+00f)*x*x+(4.570457995e-01f)*y*y+(-1.828183198e+00f)*z*z; by=(9.140915989e-01f)*x*y; bz=(-3.656366396e+00f)*x*z; break;
        case 13: b=(1.445305721e+00f)*x*x*z+(-1.445305721e+00f)*y*y*z; bx=(2.890611443e+00f)*x*z; by=(-2.890611443e+00f)*y*z; bz=(1.445305721e+00f)*x*x+(-1.445305721e+00f)*y*y; break;
        case 14: b=(-5.900435899e-01f)*x*x*x+(1.770130770e+00f)*x*y*y; bx=(-1.770130770e+00f)*x*x+(1.770130770e+00f)*y*y; by=(3.540261540e+00f)*x*y; bz=0.f; break;
        }
        int k=g*stored+lane;
        float3 previous=sh_grad[k];
        sh_grad[k]=make_float3(previous.x+b*grad.x,previous.y+b*grad.y,previous.z+b*grad.z);
        float3 coeff=sh[k];
        float scalar=grad.x*coeff.x+grad.y*coeff.y+grad.z*coeff.z;
        bx*=scalar;by*=scalar;bz*=scalar;
    }
    const unsigned mask=__activemask();
    #pragma unroll
    for(int offset=Width/2;offset;offset/=2) {
        bx+=__shfl_down_sync(mask,bx,offset,Width);
        by+=__shfl_down_sync(mask,by,offset,Width);
        bz+=__shfl_down_sync(mask,bz,offset,Width);
    }
    if(!lane) {
        float radial=x*bx+y*by+z*bz;
        xyz_grad[g].x+=(bx-x*radial)*inv;
        xyz_grad[g].y+=(by-y*radial)*inv;
        xyz_grad[g].z+=(bz-z*radial)*inv;
    }
}
