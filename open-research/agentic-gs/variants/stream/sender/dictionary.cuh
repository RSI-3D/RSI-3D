// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Weighted Lloyd updates for numeric LGS1 vectors. Each dimension has
// a different local conversion from code error to observable distortion.
struct Centroid {
    float dx,dy,dz,dl,dr,dg,db,wx,wo,wc;
};
__global__ void fitBook(Frame f){
    __shared__ Record book[K];
    int j=threadIdx.x,i=blockIdx.x*blockDim.x+j;
    if(j<f.k)book[j]=f.book[j];
    __syncthreads();
    if(i>=f.n)return;
    Item s=f.items[i];
    if(s.scores.z<=0.f)return;
    int id=-1;
    float best=s.scores.x;
    #pragma unroll 4
    for(int k=0;k<f.k;k++){
        float cost=distance(s.pos,s.rgb,s.weight,book[k]);
        if(cost<best){best=cost;id=k;}
    }
    if(id<0)return;
    // Very distant vectors will take a delta/absolute record. Trim
    // their influence and favor competitive index assignments.
    float w=__saturatef(1.5f-2.f*best/(s.scores.x+1.e-17f));
    if(w<=0.f)return;
    float wx=w*s.weight.x,wo=w*s.weight.y,wc=w*s.weight.z;
    Centroid *b=reinterpret_cast<Centroid*>(f.price)+id;
    atomicAdd(&b->wx,wx);atomicAdd(&b->wo,wo);atomicAdd(&b->wc,wc);
    atomicAdd(&b->dx,wx*s.pos.x);atomicAdd(&b->dy,wx*s.pos.y);
    atomicAdd(&b->dz,wx*s.pos.z);atomicAdd(&b->dl,wo*s.pos.w);
    atomicAdd(&b->dr,wc*s.rgb.x);atomicAdd(&b->dg,wc*s.rgb.y);atomicAdd(&b->db,wc*s.rgb.z);
}
D int averageCode(int was,float s,float den,float fraction){
    return den>1.e-16f?si(was+fraction*(s/den-was)):was;
}
__global__ void setBook(Frame f){
    int j=threadIdx.x;if(j>=f.k)return;
    Centroid b=reinterpret_cast<Centroid*>(f.price)[j];
    Record r=f.book[j];
    float a=f.bookMix;
    r.pose.x=averageCode(r.pose.x,b.dx,b.wx,a);
    r.pose.y=averageCode(r.pose.y,b.dy,b.wx,a);
    r.pose.z=averageCode(r.pose.z,b.dz,b.wx,a);
    r.pose.w=averageCode(r.pose.w,b.dl,b.wo,a);
    r.color.x=averageCode(r.color.x,b.dr,b.wc,a);
    r.color.y=averageCode(r.color.y,b.dg,b.wc,a);
    r.color.z=averageCode(r.color.z,b.db,b.wc,a);
    f.book[j]=r;
}
