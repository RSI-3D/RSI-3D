// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Two clipped signed angular slopes. On LGS1 each one is implemented
// exactly by four shared ReLU units and two persistent numbers per slot.
struct Angular {
    float3 center,axis[2];
    float span[2],strength[2],rate,penalty,order,logit,size,quat,dc,slope,base,onset,realEdge,virtualEdge,energy,gain,coarse;
};
__device__ __forceinline__ float angularDot(float3 a,float3 b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ __forceinline__ float3 ray(float3 p,float3 c){
    float3 v={p.x-c.x,p.y-c.y,p.z-c.z};
    float w=rsqrtf(fmaxf(angularDot(v,v),1.e-15f));
    return make_float3(w*v.x,w*v.y,w*v.z);
}
__device__ __forceinline__ int fixed8(float x){
    return min(127,max(-127,__float2int_rn(127.f*x)));
}
__device__ __forceinline__ int pivot(const Angular &ang,float3 direction,int j){
    return fixed8(angularDot(ang.axis[j],direction));
}
