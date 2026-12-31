// Streaming batch of RootSIFT search problems. Each warp keeps 32 queries
// and both best hits in registers. No K by K score tensor or cuBLAS dispatch.
// For u8 descriptors the full dot product and a 13 bit ID fit in one word.
namespace search128 {
using U=unsigned;
__global__ void layout(int n,const uint8_t *in,uint4 *out) {
    int row=blockIdx.x*32+threadIdx.x/4;
    if(row>=n)return;
    int col=threadIdx.x%4;
    const U *p=(const U*)in+row*32+col;
    uint4 *q=out+(row/8)*64+4*(row%8)+col;
    q[0]={p[0],p[4],p[8],p[12]};
    q[32]={p[16],p[20],p[24],p[28]};
}

DEV void mad(uint4 a, U b0, U b1, uint4 &c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        :"+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
DEV void insert2(U &mx,U &mx2,U v,U w){
    U m=max(v,w),y=min(v,w);
    mx2=max(max(mx2,y),min(mx,m));mx=max(m,mx);
}
// k elements per image used, stride = all descriptors per frame
template<bool votes>
__global__ void scan(int k,int stride,int n,const uint4 *data,const int* cnt,
                     const int2 *__restrict__ pairs,float ratio,float cut,
                     U *col,U *best,int *V) {
    int lane=threadIdx.x%32,wp=threadIdx.x/32;
    int p=blockIdx.y;
    int2 ij=pairs[p];
    int q0=blockIdx.x*128+32*wp;
    if(q0>=min(k,cnt[ij.x]))return;
    uint4 a[2][4];
    const uint4 *ptr=data+8*(stride*ij.x+q0)+lane;
    #pragma unroll
    for(int i=0;i<2;i++){
        const uint4 *u=ptr+i*128;
        auto b=u[0],c=u[64],d=u[32],e=u[96];
        a[i][0]={b.x,c.x,b.y,c.y};
        a[i][1]={b.z,c.z,b.w,c.w};
        a[i][2]={d.x,e.x,d.y,e.y};
        a[i][3]={d.z,e.z,d.w,e.w};
    }
    U hi[4]={},lo[4]={};
    const uint4 *other=data+8*stride*ij.y+lane;
    int step=min(k,cnt[ij.y]);
    for(int t=0;t<step;t+=32) {
        #pragma unroll
        for(int j=0;j<4;j++){
            auto b=other[(t+8*j)*8],d=other[(t+8*j)*8+32];
            U r=t+8*j+2*(lane%4);
            #pragma unroll
            for(int i=0;i<2;i++){
                uint4 v={};
                mad(a[i][0],b.x,b.y,v);
                mad(a[i][1],b.z,b.w,v);
                mad(a[i][2],d.x,d.y,v);
                mad(a[i][3],d.z,d.w,v);
                insert2(hi[i*2],lo[i*2],(v.x<<13)|r,(v.y<<13)|(r+1));
                insert2(hi[i*2+1],lo[i*2+1],(v.z<<13)|r,(v.w<<13)|(r+1));
            }
        }
    }
    int v=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        U x=hi[i],y=lo[i];
        #pragma unroll
        for(int bit=1;bit<=2;bit*=2){
            U a=__shfl_xor_sync(0xffffffff,x,bit),b=__shfl_xor_sync(0xffffffff,y,bit);
            y=max(max(y,b),min(x,a));x=max(x,a);
        }
        int r=q0+lane/4+8*i;
        int j=x&8191;
        float sim=(x>>13)*(1.f/262144);
        float sec=(y>>13)*(1.f/262144);
        if(lane%4==0 && r<cnt[ij.x] && sim>cut && acosf(fminf(1.f,sim))<ratio*acosf(fminf(1.f,sec))){
            if constexpr(votes)v++;
            else{
                best[p*k+r]=x;
                atomicMax(col+p*k+j,(x&~8191u)|r);
            }
        }
    }
    if constexpr(votes){
        v+=__shfl_down_sync(0xffffffff,v,16);
        v+=__shfl_down_sync(0xffffffff,v,8);
        v+=__shfl_down_sync(0xffffffff,v,4);
        if(lane==0 && v>0)atomicAdd(V+n*ij.x+ij.y,v);
    }
}

__global__ void collect(int k,const U *best,const U *cols,int2 *matches,int *count,int m){
    int p=blockIdx.x,tid=threadIdx.x;
    __shared__ int top;
    if(!tid)top=0;
    __syncthreads();
    for(int r=tid;r<k;r+=blockDim.x) {
        U val=best[p*k+r];
        int j=val&8191;
        if(val && (cols[p*k+j]&8191)==r) {
            int idx=atomicAdd(&top,1);
            if(idx<m)matches[p*m+idx]={r,j};
        }
    }
    __syncthreads();
    if(!tid)count[p]=min(top,m);
}

API void permuteSIFT(int n,uint8_t *src,uint4 *dst){
    layout<<<(n+31)/32,128>>>(n,src,dst);
}
API void voteSIFT(int n,int stride,int k,int P,uint4 *data,int *cnt,int2 *pairs,float ratio,float cut,int *V){
    scan<true><<<dim3(k/128,P),128>>>(k,stride,n,data,cnt,pairs,ratio,cut,nullptr,nullptr,V);
}
API void matchSIFT(int stride,int k,int P,int m,uint4 *data,int *cnt,int2 *pairs,float ratio,float cut,
                    U *col,U *best,int2 *out,int *num){
    scan<false><<<dim3(k/128,P),128>>>(k,stride,0,data,cnt,pairs,ratio,cut,col,best,nullptr);
    collect<<<P,256>>>(k,best,col,out,num,m);
}
}
