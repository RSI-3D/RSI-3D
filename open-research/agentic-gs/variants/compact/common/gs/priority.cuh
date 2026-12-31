#pragma once
// Ordered selection at a known exact rate. Retain the relative ordering
// of the survivors to keep locality through the next training pass.
namespace priority {
__global__ void key(int n,Data d,const float4 *impact,const float *history,int *scores,int *indices,
                    float mix,float memory,float bias,float align){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float score;
    if(impact){
        float4 t=impact[i];
        float energy=fmaxf(0.f,t.z)+1.e-7f;
        if(align)energy=fmaxf(.20f*energy,energy-align*t.w);
        float delta=fmaxf(0.f,t.y)+1.e-5f;
        score=__powf(energy,mix)*__powf(delta,1.f-mix);
        if(bias!=0.f)score*=__powf(t.x+.05f,bias);
    }else{
        // A lower cost estimate from coverage, opacity and derivatives
        // retained by the regular geometry optimizer.
        float color=fmaxf(.02f,d.param.scale[i].w+.02f);
        float opacity=1.f/(1.f+__expf(-d.param.pos[i].w));
        Stats s=d.stats[i];
        score=__powf(opacity+.01f,.82f)*__powf(color,.68f)*__powf(s.hits+.5f,.16f)*__powf(s.absGrad+.01f,.13f);
    }
    if(history)score+=memory*history[i];
    scores[i]=__float_as_int(fmaxf(score,0.f));
    indices[i]=i;
}
__global__ void change(int n,Model m,float factor){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float a=fminf(.9999f,fmaxf(.0001f,factor/(1.f+__expf(-m.pos[i].w))));
    m.pos[i].w=__logf(a/(1.f-a));
}
extern "C" int selectBudget(int n,const Data *d,const float4 *impact,const float *old,int k,int *order,
                             float *weights,int *scratch,float mix,float memory,float bias,float align) {
    int *scores=scratch,*ids=scores+n,*rank=ids+n,*perm=rank+n;
    key<<<(n+255)/256,256>>>(n,*d,impact,old,k<n?scores:reinterpret_cast<int*>(weights),
                              k<n?ids:order,mix,memory,bias,align);
    if(k<n){
        sortPairs(scores,rank,ids,perm,n);
        sortPairs(perm+n-k,order,rank+n-k,reinterpret_cast<int*>(weights),k);
    }
    return int(cudaGetLastError());
}
extern "C" int changePeak(int n,const Data *d,float factor){
    change<<<(n+255)/256,256>>>(n,d->param,factor);
    return int(cudaGetLastError());
}
}
