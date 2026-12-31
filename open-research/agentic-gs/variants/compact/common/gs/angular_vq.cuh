#pragma once
// Estimate the directional error that will remain after adjusting DC.
// A row of the matching matrix is a weighted quadratic form in a code
// vector. Split that form into 120 upper triangle terms and 21 linear
// terms. The two chroma channels share the linear SH block.
namespace rd::view {
constexpr int D=144;
// These weights affect training distances. The serialized coefficients
// and all render-time basis functions retain their original units.
__device__ inline float channelWeight(int j,bool shared) {
    return j<15?1.f:(shared?0.66f:.52f);
}
__device__ inline int triangle(int i,int j) {
    int r=max(i,j), c=min(i,j);
    return (r*(r+1))/2+c;
}

__global__ void descriptors(int n,Model m,const float *info,half *desc,float norm,float ridge,float shrink,float power,bool shared,float cover,int first,int second,bool balanced){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;
    if(i>=n)return;
    __shared__ float cov[4][15][16],means[4][16],h[4][24];
    int w=threadIdx.x>>5;
    float total=info[i];
    float inv=1.f/fmaxf(1.e-6f,total);
    float importance=__powf(total*norm,power);
    if(shared){
        // The visibility sum includes fewer training visits in later
        // bands of the progressive cloud. Estimate the visit probability
        // from the four nominal cutoffs and the eight-rate cycle. The
        // smooth rank factor also accounts for variation within each band.
        float visits=i<55200?1.f:i<113000?.875f:i<229000?.625f:
                     i<min(417000,n-16000)?.375f:.25f;
        importance*=__powf((.28f*n)/(i+.04f*n),-.30f);
        importance*=__powf(.625f/visits,.8f);
    }
    // A single rate observes all surviving primitives equally often.
    // Favor opaque regions and stabilize poorly constrained harmonics
    // without the visit or rank compensation for a progressive model.
    if(shared||balanced){
        float opacity=1.f/(1.f+__expf(-m.pos[i].w));
        importance*=__powf(fmaxf(.125f,1.60f*opacity),0.4f);
    }
    float weight=fminf(9.f,fmaxf(.10f,importance));
    if(lane<15)means[w][lane]=info[(lane+1)*n+i]*inv;
    if(lane<21)h[w][lane]=fminf(.48f,fmaxf(-.48f,__half2float(m.sh[shIndex(lane,n,i)])))*channelWeight(lane,shared||balanced);
    __syncwarp();
    if(shared||balanced){
        // The first-order harmonic mean measures the concentration
        // of visible rays. Stabilize higher orders in the broad cones.
        float x=means[w][0],y=means[w][1],z=means[w][2];
        float spread=fminf(1.f,fmaxf(0.f,1.f-4.1887902f*(x*x+y*y+z*z)));
        ridge*=__powf(.1f+4.f*spread,0.6f);
    }
    half *out=desc+D*i;
    #pragma unroll
    for(int k=lane;k<120;k+=32) {
        int j=int(sqrtf(2.f*k+.25f)-.49995f),l=k-j*(j+1)/2;
        float v=info[(16+k+(k>=6))*n+i]*inv;
        float a=12.566370614f*(v-(1.f-shrink)*means[w][j]*means[w][l]);
        float t=weight*(a+(j==l?(total>0.f?ridge*((shared||balanced)?1.f+0.8f*(j<3?0.f:j<8?.5f:1.f):1.f):.18f):0.f));
        cov[w][j][l]=t;
        if(j!=l)cov[w][l][j]=t;
        out[k]=__float2half(j==l?t:2.f*t);
    }
    __syncwarp();
    if(lane<21) {
        int row=lane<15?lane:(lane-15)%3,start=lane-row;
        float b=0;
        #pragma unroll
        for(int l=0;l<15;l++)if(lane<15||l<3)b+=cov[w][row][l]*h[w][start+l];
        out[120+lane]=__float2half(-2.f*b);
    }
    // Use the constant term of the assignment metric to charge a
    // steeper price for angular labels in the first two cohorts.
    float fee=1.f+cover*(i<first?2.f:i<second?1.55f:0.f);
    if(lane>=21 && lane<24)out[120+lane]=__float2half(lane==21?fee:0.f);
}
__global__ void maximum(int k,const float *sums,float *out) {
    float acc=0;
    for(int j=threadIdx.x;j<k;j+=blockDim.x)acc=fmaxf(acc,sums[j*D+141]);
    #pragma unroll
    for(int u=16;u>0;u/=2)acc=fmaxf(acc,__shfl_down_sync(0xffffffff,acc,u));
    if(!(threadIdx.x&31))atomicMax(reinterpret_cast<int*>(out),__float_as_int(acc));
}
// One warp solves three regularized systems for a single atom. Lanes
// 0-14 are the rows of the luma system. Lanes 16-18 and 20-22 are the
// rows of the red-green and blue-green systems.
__device__ inline float solve(int lane,const float *s){
    int start=lane<16?0:(lane&~3);
    int size=lane<16?15:3;
    int i=lane-start;
    int index=start==0?i:start==16?15+i:18+i;
    float a[15]={};
    float b=i<size?-s[120+index]*.5f:0.f;
    #pragma unroll
    for(int k=0;k<15;k++)if(k<size && i<size)
        a[k]=s[triangle(i,k)]*(k==i?1.f:.5f)+(k==i?.00042f:0.f);
    #pragma unroll
    for(int k=0;k<15;k++){
        int src=start+(k<size?k:0);
        float inv=1.f/fmaxf(.0001f,__shfl_sync(0xffffffff,a[k],src));
        float u=i<size && k<size?a[k]*inv:0.f;
        #pragma unroll
        for(int l=k+1;l<15;l++){
            float v=__shfl_sync(0xffffffff,a[l],src);
            a[l]=k==i?v*inv:a[l]-v*u;
        }
        float v=__shfl_sync(0xffffffff,b,src);
        b=i==k && i<size?v*inv:b-v*u;
    }
    return b;
}
// Training keeps the progressively activated cohorts near the front.
// A monotone warp of uniform indices emphasizes those earlier cohorts.
__device__ inline int sample(int n,int token,float tilt){
    int q=mixer(token)%n;
    if(tilt==0.f)return q;
    return min(n-1,int(q*(1.f-tilt*(1.f-float(q)/n))));
}
__global__ void centers(int n,Model m,half *atoms,const float *sums,const float *highest,float price,bool final,Byte *book,float tilt,bool coarse,bool shared) {
    int i=blockIdx.x,lane=threadIdx.x;
    __shared__ float val[21];
    float z=0;
    float count=sums?sums[i*D+141]:0;
    if(count>0.f && i!=0)z=solve(lane,sums+i*D);
    int col=lane<15?lane:lane>=16 && lane<19?lane-1:lane>=20 && lane<23?lane-2:-1;
    if(col>=0){
        if(count<=0.f){
            int from=sample(n,i+8712,tilt);
            z=__half2float(m.sh[shIndex(col,n,from)])*channelWeight(col,shared);
        }
        if(i==0)z=0.f;
        z=fminf(.48f*channelWeight(col,shared),fmaxf(-.48f*channelWeight(col,shared),z));
        if(final){
            int code=max(0,min(255,128+__float2int_rn(40.f*asinhf(z*(32.f/channelWeight(col,shared))))));
            // Restrict the common book to 32 values on textured inputs.
            // The ordinary byte entropy code captures the smaller alphabet.
            if(coarse)code=min(248,max(0,int(rintf((code-128)*.125f))*8+128));
            z=harmonic(code)*channelWeight(col,shared);
            book[21*i+col]=code;
        }
        val[col]=z;
        atoms[i*D+120+col]=__float2half(z);
    }
    if(lane>=21 && lane<24) {
        float cost=lane==21 && sums && i ? price*__log2f((*highest+.25f)/(count+.25f)):0.f;
        atoms[i*D+120+lane]=__float2half(cost);
    }
    __syncwarp();
    #pragma unroll
    for(int k=lane;k<120;k+=32){
        int j=int(sqrtf(2.f*k+.25f)-.49995f),l=k-j*(j+1)/2;
        float x=val[j]*val[l];
        if(k<6)x+=val[j+15]*val[l+15]+val[j+18]*val[l+18];
        atoms[i*D+k]=__float2half(x);
    }
}

__global__ void closest(int n,int rows,int k,const unsigned *desc,const unsigned *code,int *label,float tilt,int seed) {
    int warp=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int row=g+warp*16;
    if(warp*16>=rows)return;
    int ia=rows==n?row:sample(n,row+seed,tilt);
    int ib=rows==n?row+8:sample(n,row+8+seed,tilt);
    unsigned reg[D/4];
    #pragma unroll
    for(int i=0;i<D/8;i++){
        reg[2*i]=desc[min(n-1,ia)*(D/2)+t+4*i];
        reg[2*i+1]=desc[min(n-1,ib)*(D/2)+t+4*i];
    }
    float best[2]={1.e30f,1.e30f};
    int which[2]={0,0};
    for(int j=0;j<k;j+=8){
        float a[4]={};
        const unsigned *b=code+(j+g)*(D/2)+t;
        #pragma unroll
        for(int f=0;f<D/16;f++)mma(a,reg+f*4,b+f*8);
        #pragma unroll
        for(int r=0;r<2;r++){
            #pragma unroll
            for(int c=0;c<2;c++){
                int i=j+t*2+c;
                float d=a[2*r+c];
                if(d<best[r]){best[r]=d;which[r]=i;}
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        for(int mask=1;mask<=2;mask*=2){
            float d=__shfl_xor_sync(0xffffffff,best[r],mask);
            int i=__shfl_xor_sync(0xffffffff,which[r],mask);
            if(d<best[r] || (d==best[r] && i<which[r])){best[r]=d;which[r]=i;}
        }
        if(!t && row+8*r<rows)label[row+8*r]=which[r];
    }
}
__global__ void accumulate(int n,int rows,const half *desc,const int *labels,float *totals,float tilt,int seed) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;
    if(i>=rows)return;
    int label=labels[i],id=rows==n?i:sample(n,i+seed,tilt);
    if(!lane)atomicAdd(totals+label*D+141,1.f);
    if(!label)return;
    #pragma unroll
    for(int j=lane;j<141;j+=32)atomicAdd(totals+label*D+j,__half2float(desc[id*D+j]));
}
inline int fitVisible(int n,const Data *d,int k,int it,int *labels,Byte *book,half *x,
                           half *code,float *totals,float *highest,const float *info,float norm,
                           float ridge,float shrink,float price,float compensate,bool shared,float cover,int first,int second,bool balanced=false) {
    float power=shared?1.20f:(balanced?.945f:.625f);
    float tilt=shared?.80f:0.f;
    if(k%8 || k<8)return -1;
    descriptors<<<(n+3)/4,128>>>(n,d->param,info,x,norm,ridge,shrink,power,shared,cover,first,second,balanced);
    int rows=min(n,max(24576,k*(shared?162:38)));
    if(balanced)rows=min(n,max(40960,k*(it>=8?176:64)));
    for(int j=0;j<=it;j++){
        // Change the sample between assignment passes, using the same
        // sample for accumulation within one pass.
        int seed=2234+((shared||balanced)?j*700035:0);
        if(j){
            cudaMemsetAsync(highest,0,sizeof(float));
            maximum<<<1,256>>>(k,totals,highest);
        }
        centers<<<k,32>>>(n,d->param,code,j?totals:nullptr,highest,price,j==it,book,tilt,cover>=.40f,shared||balanced);
        if(j==it)rows=n;
        closest<<<(rows+63)/64,128>>>(n,rows,k,(unsigned*)x,(unsigned*)code,labels,tilt,seed);
        if(j==it)break;
        cudaMemsetAsync(totals,0,D*k*sizeof(float));
        accumulate<<<(rows+3)/4,128>>>(n,rows,x,labels,totals,tilt,seed);
    }
    applyBook<<<(n+127)/128,128>>>(n,d->param,labels,book,info,compensate);
    return cudaGetLastError();
}
extern "C" int snapVisible(int n,const Data *d,int k,int it,int *labels,Byte *book,half *x,
                           half *code,float *totals,float *highest,const float *info,float norm,
                           float ridge,float shrink,float price,float compensate) {
    return fitVisible(n,d,k,it,labels,book,x,code,totals,highest,info,norm,ridge,shrink,price,compensate,false,0.f,0,0);
}
extern "C" int snapBalanced(int n,const Data *d,int k,int it,int *labels,Byte *book,half *x,
                           half *code,float *totals,float *highest,const float *info,float norm,
                           float ridge,float shrink,float price,float compensate) {
    return fitVisible(n,d,k,it,labels,book,x,code,totals,highest,info,norm,ridge,shrink,price,compensate,false,0.f,0,0,true);
}
extern "C" int snapProgressive(int n,const Data *d,int k,int it,int *labels,Byte *book,half *x,
                           half *code,float *totals,float *highest,const float *info,float norm,
                           float ridge,float shrink,float price,float compensate,float cover,int first,int second) {
    return fitVisible(n,d,k,it,labels,book,x,code,totals,highest,info,norm,ridge,shrink,price,compensate,true,cover,first,second);
}
}
