// Scene-local adaptive range coding. All models are constructed from the
// stream prefix. The exact same traversal works for reading and writing.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include "quantwidth.h"

namespace {
using namespace std;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

template<bool write> struct Range {
    u8 *p, *end, *start;
    u32 span=0xffffffffu, code=0;
    u64 low=0;
    u8 cache=0;
    int count=1;
    void put(u8 a) {if(p>=end)throw 1; *p++=a;}
    void get() {if(p>=end)throw 1; code=(code<<8)|(*p++);}
    Range(u8 *out,int cap): p(out),end(p+cap),start(out) {
        if(!write) for(int i=0;i<5;i++)get();
    }
    inline void shift() {
        if(write){
            u32 b=low;
            u32 carry=low>>32;
            if(b<0xff000000u || carry){
                put(cache+carry);
                while(--count>0)put(255+carry);
                cache=b>>24;
            }
            count++;
            low=b<<8;
        } else get();
    }
    inline void norm(){
        while(span<(1u<<24)) {shift(); span<<=8;}
    }
    inline int bit(int v, int p1) {
        u32 cut=u64(span)*(65536-p1)>>16;
        if(!write)v=code>=cut;
        if(v) {
            if(write)low+=cut;else code-=cut;
            span-=cut;
        }else span=cut;
        norm();
        return v;
    }
    inline unsigned uniform(unsigned v,unsigned base) {
        u32 s=span/base;
        if(!write)v=min(base-1,code/s);
        if(write)low+=v*s;else code-=v*s;
        span=(v+1==base)?span-s*v:s;
        norm();
        return v;
    }
    inline u64 raw(u64 v,int b) {
        int i=0;
        u64 x=0;
        for(;b>14;i+=14,b-=14)x|=u64(uniform((v>>i)&16383,16384))<<i;
        if(b)x|=u64(uniform((v>>i)&((1<<b)-1),1<<b))<<i;
        return x;
    }
    int size(){return p-start;}
    int finish(){if(write)for(int i=0;i<5;i++)shift(); return size();}
};

inline int lg(int i){return i==0?0:31-__builtin_clz(unsigned(i));}
struct Counts {
    uint16_t k[2]={0,0};
    inline void add(int b,int threshold){
        if(++k[b]>=threshold){k[0]=(k[0]+1)>>1;k[1]=(k[1]+1)>>1;}
    }
};
struct Table {
    int16_t logits[4097];
    uint16_t probs[8193];
    Table(){
        for(int i=0;i<=4096;i++)logits[i]=lround(64.*log(i+0.28));
        for(int i=0;i<=8192;i++)probs[i]=clamp<long>(lround(65536./(1.+exp((4096.-i)/316.))),1,65535);
    }
};
const Table tab;

// Each feature chooses a histogram of the current partial symbol. Adapt
// a small logistic model separately for each bit position. The model sees
// both the unconditional symbol distribution and several contextual ones.
template<int nc,int bits=8> struct Tree {
    static constexpr int stride=1<<bits;
    static constexpr int K=nc+2;
    vector<Counts> bins[K];
    int weights[bits][K]={};
    // Pool evidence about each context across the symbol.
    int pooled[K]={};
    // The local histogram forgets observations most quickly. Give
    // context-specific histograms more memory, and the global prior
    // the longest. Adapt their weights faster on the first symbols.
    int elapsed=0;
    Tree(array<int,nc> sizes) {
        bins[0].resize(stride);
        for(int i=1;i<K-1;i++)bins[i].resize(stride*sizes[i-1]);
        bins[K-1].resize(stride);
        for(int j=0;j<bits;j++) {
            weights[j][0]=2436;
            weights[j][K-1]=19100;
            for(int k=1;k<K-1;k++)weights[j][k]=44000/nc;
        }
    }
    template<bool write>
    inline int code(Range<write>& r, int v, const array<int,nc>& ctx) {
        Counts* ptr[K];
        ptr[0]=bins[0].data();
        ptr[K-1]=bins[K-1].data();
        for(int k=1;k<K-1;k++){
            if(unsigned(ctx[k-1])>=bins[k].size()/stride) throw 2;
            ptr[k]=&bins[k][ctx[k-1]*stride];
        }
        int speed=62+165000/(++elapsed+1320);
        int ix=1;
        for(int j=bits-1;j>=0;j--){
            int *w=weights[j],d[K];
            i64 y=0;
            for(int k=0;k<K;k++){
                Counts t=ptr[k][ix];
                d[k]=tab.logits[t.k[1]]-tab.logits[t.k[0]];
                int scale=w[k]+pooled[k];
                y+=i64(scale)*d[k];
            }
            int p=tab.probs[clamp(4096+((y*5LL)>>16),0LL,8192LL)];
            int b=r.bit((v>>j)&1,p);
            int err=(b<<16)-p;
            for(int k=0;k<K;k++){
                ptr[k][ix].add(b,k==K-1?6:k==0?250:27);
                auto add=[&](int& weight,int rate){
                    int delta=int((d[k]*err*i64(rate)+1048576)>>21);
                    weight=clamp(weight+delta,-160000,160000);
                };
                add(w[k],speed);
                add(pooled[k],93);
            }
            ix=ix*2+b;
        }
        return ix-stride;
    }
};

inline int axis(u64 x) {
    x&=0x1249249249249249ULL;
    x=(x^(x>>2)) & 0x10c30c30c30c30c3ULL;
    x=(x^(x>>4)) & 0x100f00f00f00f00fULL;
    x=(x^(x>>8)) & 0x1f0000ff0000ffULL;
    x=(x^(x>>16)) & 0x1f00000000ffffULL;
    return (x^(x>>32)) & 0x7ffff;
}
struct Point {
    int x,y,z,tag;
    inline i64 dist(Point const &other)const {
        i64 a=x-other.x,b=y-other.y,c=z-other.z;
        return a*a+b*b+c*c;
    }
};

struct Context {
    int dx[4];
    int radial;
    int dist,extent;
    int nearest(u8 *x)const{return x[dx[0]];}
    int avg(u8 *x)const{return (x[dx[0]]+x[dx[1]]+x[dx[2]]+x[dx[3]]+2)>>2;}
    int spread(u8 *x)const{
        int l=min(x[dx[0]],x[dx[1]]),h=max(x[dx[0]],x[dx[1]]);
        l=min<int>(l,min(x[dx[2]],x[dx[3]]));
        h=max<int>(h,max(x[dx[2]],x[dx[3]]));
        return lg(h-l+1);
    }
};
inline Context nearby(int i,const Point* pt,int n) {
    Context z={{max(i-1,0),max(i-1,0),max(i-1,0),max(i-1,0)},0};
    i64 d[4]={INT64_MAX,INT64_MAX,INT64_MAX,INT64_MAX};
    for(int k=i-1;k>=max(0,i-82);k--){
        i64 m=pt[i].dist(pt[k]);
        if(m>=d[3])continue;
        int j=3;
        while(j>0 && m<d[j-1]){
            d[j]=d[j-1];
            z.dx[j]=z.dx[j-1];
            j--;
        }
        d[j]=m;z.dx[j]=k;
    }
    // Positions are available on both sides in Morton order.
    // Keep the earlier indices for attribute prediction. Use both
    // sides only for distance statistics.
    for(int k=i+1;k<min(n,i+1+82);k++){
        i64 m=pt[i].dist(pt[k]);
        if(m>=d[3])continue;
        int j=3;
        while(j>0 && m<d[j-1]){
            d[j]=d[j-1];
            j--;
        }
        d[j]=m;
    }
    auto size=[](i64 d){return d==INT64_MAX?0:64-__builtin_clzll(1+d);};
    z.dist=size(d[0]);
    z.extent=size(d[3]);
    int x=abs(pt[i].x-262144),y=abs(pt[i].y-262144),r=abs(pt[i].z-262144);
    int t=max({x,y,r});
    z.radial=min(63,3*lg(1+t)+((3*t)>>lg(1+t)));
    return z;
}
// Decode integer positions jointly with a binary subdivision of the
// grid. The number of entries at the root is the point count already
// transmitted in the header. Only the bin count in one child is needed.
struct GridNode {
    u64 code;
    int start,n,alone;
    int face[6],prior[3];
    int left,child[2];
};
template<bool write>
void points(Range<write>& r,int count,u64* key) {
    Tree<5,1> edge({64,512,128,256,256});
    Tree<10,1> where({256,256,256,512,256,128,256,512,512,512});
    Tree<5,1> middle({512,512,512,512,512});
    vector<GridNode> a(count+1),b(count+1);
    // Node 0 stands for any empty neighbor. Child links are built
    // only after the parent level has been decoded in full.
    int active=1;
    a[1].n=count;
    for(int depth=60;depth>0 && active;depth--){
        int axis=(depth-1)%3,m=0;
        u64 unit=u64(1)<<(depth-1);
        for(int i=1;i<=active;i++){
            GridNode& s=a[i];
            int n=s.n;
            int l=0;
            if(write){
                while(l<n && !(key[s.start+l]&unit))l++;
            }
            int p=a[s.face[axis*2]].n,q=a[s.face[axis*2+1]].n;
            int around=0,area=0,up=0,down=0;
            for(int j=0;j<6;j++){
                if(j/2==axis || !s.face[j])continue;
                int ix=s.face[j];
                int size=a[ix].n;
                around++;
                area+=size;
                if(ix<i){
                    up+=a[ix].left;
                    down+=size-a[ix].left;
                }
            }
            int u=lg(n),v=lg(1+n+p+q+area),amount=min(n,15);
            int d=min(15,depth/2),parity=(s.code>>(depth+2))&1;
            if(n>=64){
                l=r.uniform(l,n+1);
            }else{
                int side=l<n-l;
                int small=min(l,n-l);
                // Fold counts about n/2. Empty halves occur frequently,
                // and exact ties have no orientation to transmit.
                bool end=n==1 || edge.code(r,small==0,{
                    n,amount*32+min(v,31),u*16+min(15,p+q),amount*16+min(15,around+(p>0)+(q>0)),u*16+d});
                if(!end){
                    int lo=1,hi=n/2;
                    int node=1;
                    while(lo<hi){
                        int mid=(lo+hi)>>1;
                        int avail=n/2;
                        int x=middle.code(r,small>mid,{
                            min(31,avail)*16+min(15,node),
                            32*u+node, min(15,mid*16/n)*32+min(31,avail),
                            min(15,mid*16/n)*32+min(31,v),min(15,mid*16/n)*32+min(31,p+q)});
                        if(x)lo=mid+1;else hi=mid;
                        node=2*node+x;
                    }
                    small=lo;
                }else small=0;
                if(2*small>n)throw 7;
                if(2*small!=n){
                    // Mirror the side bit and the population features
                    // consistently. This shares statistics across sides.
                    int mirror=p==q?(up==down?parity:up<down):p<q;
                    if(mirror){swap(up,down);swap(p,q);}
                    int gap=(p!=q?0:1)+(p+q==0);
                    int sideFeatures=(up>down?0:up==down?1:2)+3*((up+down)>0);
                    int dist=lg(1+p+q);
                    // Density contrast on this same axis one octave ago.
                    // Encode it in the same coordinate frame as the split.
                    int gradient=s.prior[axis]*(mirror?-1:1);
                    int hist=clamp(gradient,-7,7)+7;
                    int prior=n==1?min(s.alone,7):7+min(8,u+1);
                    int left=min(3,lg(1+p)),right=min(3,lg(1+q));
                    side=mirror^where.code(r,side^mirror,{
                        prior*16+4*left+right, min(11,v)*18+gap*6+sideFeatures,
                        min(15,abs(p-q))*16+min(15,dist), 32*prior+gap*8+sideFeatures,
                        prior*16+gap*5+around,32*gap+16*(parity^mirror)+4*min(3,lg(up+1))+min(3,lg(down+1)),
                        hist*16+prior, 32*hist+gap*6+min(5,sideFeatures),
                        hist*32+min(v,31),hist*32+min(7,around)*4+(parity^mirror)});
                }
                l=side?small:n-small;
            }
            s.left=l;
            for(int j=0;j<2;j++) {
                int size=j?n-l:l;
                s.child[j]=0;
                if(!size)continue;
                int only=size==1&&n==1?s.alone+1:0;
                u64 base=s.code|(j?unit:0);
                int start=s.start+(j?l:0);
                if(depth==1){
                    if(!write)for(int k=0;k<size;k++)key[start+k]=base;
                }else if(size==1 && (only>=5 || depth<=4)){
                    // The last coordinates of isolated points have
                    // little predictability. Send their suffix directly.
                    u64 bits=r.raw(write?key[start]:0,depth-1);
                    if(!write)key[start]=base|bits;
                }else{
                    GridNode& t=b[++m];
                    s.child[j]=m;
                    t.start=start;
                    t.n=size;
                    t.code=base;
                    t.alone=only;
                }
            }
        }
        for(int i=1;i<=active;i++){
            GridNode& s=a[i];
            for(int j=0;j<2;j++){
                if(!s.child[j])continue;
                GridNode& t=b[s.child[j]];
                for(int dim=0;dim<3;dim++){
                    if(dim==axis) {
                        int u=a[s.face[axis*2]].n,v=a[s.face[axis*2+1]].n;
                        int gradient=lg(1+u)-lg(1+v);
                        // Sibling counts have more local scope than those
                        // on the far face of the parent.
                        int drift=(j?1:-1)*(lg(1+s.n-t.n)-lg(1+t.n));
                        t.prior[dim]=gradient+drift;
                    }else t.prior[dim]=s.prior[dim];
                }
                for(int k=0;k<6;k++)
                    t.face[k]=k/2!=axis?a[s.face[k]].child[j]:((k&1)==j?a[s.face[k]].child[1-j]:s.child[1-j]);
            }
        }
        active=m;
        a.swap(b);
    }
}

template<bool write>
int process(u8* bytes,int size,u8* x,i64* raw,int n,int extra,int *offsets,u64 base_key) {
    Range<write> R(bytes,size);
    auto E=x, S=x+n, A=x+2*n, B=x+3*n, O=x+4*n, Y=x+5*n, U=x+6*n, V=x+7*n;
    vector<Point> pt(n);
    vector<Context> ctx(n);
    {
        u64 m=base_key;
        vector<u64> xyz(n);
        if(write)for(int i=0;i<n;i++){
            m+=(1ULL<<E[i])+raw[i]-1;
            xyz[i]=m;
        }
        points(R,n,xyz.data());
        m=base_key;
        for(int i=0;i<n;i++){
            u64 s=xyz[i];
            if(!write){
                if(s<m)throw 3;
                u64 delta=s-m+1;
                int exponent=63-__builtin_clzll(delta);
                E[i]=exponent;
                raw[i]=delta-(1ULL<<exponent);
            }
            m=s;
            pt[i]={axis(m),axis(m>>1),axis(m>>2),int(m>>57)-2};
        }
        offsets[0]=R.size();
    }
    for(int i=0;i<n;i++)ctx[i]=nearby(i,pt.data(),n);
    {
        Tree<6> alpha({64,128,64,64,64,512});
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            int a=i?z.avg(O):0;
            O[i]=alpha.code(R,O[i],{z.radial,a/2,i?z.spread(O)*4+a%4:0,z.dist,z.extent,z.extent*8+min(7,a/4)});
        }
        offsets[1]=R.size();
    }
    {
        Tree<8> small({64,64,64,128,64,64,512,512});
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            B[i]=small.code(R,B[i],{z.radial,min<int>(O[i],63),i?z.avg(B)/4:0,i?z.nearest(B)/2:0,
                z.extent,z.dist,z.radial*8+min(7,O[i]/4),z.extent*8+(i?min(7,z.spread(B)):0)});
        }
        Tree<7> large({64,64,64,128,64,64,512});
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            A[i]=large.code(R,A[i],{z.radial,min<int>(O[i],63),i?z.avg(A)/4:0,min<int>(B[i],127),
                z.dist,z.extent,min(31,B[i]/2)*16+min(15,O[i]/2)});
        }
        Tree<10> scale({64,64,64,128,128,512,64,64,512,512});
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            int a=min<int>(A[i],31);
            int h=i?z.avg(S):0;
            S[i]=scale.code(R,S[i],{z.radial,min<int>(O[i],63),a,B[i]/2,h/2,(h/8)*16+a/2,z.extent,z.dist,z.dist*8+min(7,a/2),z.extent*8+min(7,O[i]/4)});
        }
        offsets[2]=R.size();
    }
    {
        // Coarse direction in an 8x8 tile on one of three faces.
        // For a regular grid there are at most ceil(g/8) possibilities
        // for each residual coordinate given the tile.
        Tree<9> model({20,192,64,32,32,192,192,384,512});
        Tree<6,4> roll({10,24,20,192,20,192});
        Tree<5,2> accuracy({64,64,64,32,32});
        vector<u8> direction(n),angles(n);
        auto prefix=[](int x) {return ((x&4)<<2)|((x&2)<<1)|(x&1);};
        auto coord=[](int x) {return ((x&16)>>2)|((x&4)>>1)|(x&1);};
        for(int i=0;i<n;i++){
            int a=A[i],b=B[i],ex=extra-pt[i].tag;
            int level=0;
            if(ex<=-16 && (a|b)){
                level=accuracy.code(R,raw[n+i]>>28,{min(a,63),min(b,63),min<int>(63,S[i]/2),min<int>(31,O[i]),min(31,(a+b)/2)});
                ex+=32-2*level;
            }
            int u,v;
            width::select(ex,S[i],a,b,u,v);
            if(!u){raw[n+i]=0;continue;}
            int g=max(1,int(sqrt((1<<u)/3)));
            int code=raw[n+i]&((1<<u)-1);
            if(code>=3*g*g)throw 4;
            int f=code/(g*g);
            int x0=code/g%g,x1=code%g;
            int symbol=(f<<6)|(prefix(8*x0/g)<<1)|prefix(8*x1/g);
            int near=ctx[i].dx[0],prev=direction[near];
            int kind=(a>=b);
            
            int matches=0;
            for(int j:ctx[i].dx)matches+=(direction[j]>>6)==(prev>>6);
            int q=model.code(R,symbol,{u,prev,kind*32+(prev>>3),8*(prev>>6)+matches,kind*16+min(15,(a+b)/2),direction[ctx[i].dx[1]],direction[ctx[i].dx[2]],kind*192+prev,8*(S[i]/4)+min(7,b/3)});
            direction[i]=q;
            auto residual=[&](int value,int t) {
                int lo=(g*t+7)/8,hi=(g*(t+1)+7)/8;
                if(hi<=lo)throw 5;
                return lo+(hi>lo+1?int(R.uniform(value-lo,hi-lo)):0);
            };
            int y=((q>>6)*g+residual(x0,coord(q>>1)))*g+residual(x1,coord(q));
            int angle=(raw[n+i]&((1<<28)-1))>>u;
            if(v){
                int z=angle>>max(0,v-4);
                int high=roll.code(R,z,{v,q>>3,angles[near],q,angles[ctx[i].dx[1]],kind*96+q/2});
                angles[i]=high;
                angle=(high<<max(0,v-4))|R.raw(angle,max(0,v-4));
            }
            raw[n+i]=y+(angle<<u)+(level<<28);
        }
        offsets[3]=R.size();
    }
    {
        Tree<9> luma({128,64,512,64,64,128,128,512,512});
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            int a=i?z.avg(Y):0;
            int sp=i?min(7,z.spread(Y)):0;
            Y[i]=luma.code(R,Y[i],{a/2,i?z.nearest(Y)/4:0,a/4+64*sp,min<int>(O[i],63),z.radial,
                i?z.nearest(Y)/2:0,S[i]/2,(i?z.nearest(Y)/4:0)+64*sp,a/4+64*min(7,O[i]/4)});
        }
        offsets[4]=R.size();
    }
    for(int j=0;j<2;j++){
        Tree<10> chroma({128,64,512,128,128,512,512,128,512,512});
        auto d=j?V:U;
        for(int i=0;i<n;i++){
            auto& z=ctx[i];
            int a=i?z.avg(d):0;
            int sp=i?min(7,z.spread(d)):0;
            int close=z.dx[0];
            for(int k=1;k<4;k++){
                int idx=z.dx[k];
                int dif=abs(Y[i]-Y[idx]),prev=abs(Y[i]-Y[close]);
                if(dif<prev)close=idx;
            }
            int l=Y[i];
            int u=j?U[i]:O[i];
            int mix=clamp(a-112,0,31);
            int pred=i?d[close]:0;
            d[i]=chroma.code(R,d[i],{a/2,pred/4,min(63,a/4)+64*sp,l/2,u/2,l/16+16*mix,(u/16)+16*mix,pred/2,pred/4+64*sp,(l/16)+16*clamp(pred-112,0,31)});
        }
        offsets[5+j]=R.size();
    }
    {
        Tree<9> high({64,64,64,64,64,64,64,128,512});
        Tree<8> low({32,64,64,64,64,64,64,64});
        for(int i=0;i<n;i++){
            int o=min<int>(O[i],63);
            int k=ctx[i].dx[0];
            int near=i?lg(1+((x[8*n+k]<<8)+x[9*n+k])):0;
            int lum=Y[i]/4;
            x[n*8+i]=high.code(R,x[n*8+i],{o,near,lum,S[i]/4,min(63,int(A[i])),min(63,int(B[i])),ctx[i].radial,U[i]/2,o*8+lum/8});
            x[n*9+i]=low.code(R,x[n*9+i],{min<int>(31,x[n*8+i]),o,near,lum,S[i]/4,ctx[i].extent,U[i]/4,V[i]/4});
        }
        offsets[7]=R.finish();
    }
    return R.size();
}
}
extern "C" int arithmetic(int direction, u8* bytes,int size,u8* x,i64* raw,int n,int extra,int *offsets,u64 base_key) {
    if(n<1||n>10000000)return -2;
    try{
        if(direction)return process<true>(bytes,size,x,raw,n,extra,offsets,base_key);
        return process<false>(bytes,size,x,raw,n,extra,offsets,base_key);
    }catch(int e){return -e;}catch(...){return -10;}
}

// A local binary arithmetic code for multiscale view parameters.
// At each subband, code presence on a 4 x 4 grid. In occupied blocks
// condition each significance bit on already known surrounding samples,
// luma for chroma coefficients, and its parent at the coarser scale.
namespace {
using Coef=int8_t;
struct Bernoulli {
    unsigned n=1,m=1;
    template<bool write>
    inline int operator()(Range<write>& coder, int value) {
        const unsigned p=((m*2-1)<<15)/(n+m-1);
        int b=coder.bit(value,p);
        n+=1-b;
        m+=b;
        if(n+m>4096){n=n/2+1;m=m/2+1;}
        return b;
    }
};
struct WaveModel {
    Bernoulli present[6][3];
    Bernoulli pixel[5][4][4];
    Bernoulli first[8][8],tail[7][6][3],sign[5][3];
    template<bool write>
    inline int value(Range<write>& coder,int v,int activity,int prediction,int light) {
        int bin=0,size=abs(v);
        while(bin<6 && first[activity][bin](coder,size>=(2<<bin)))++bin;
        int level=1;
        for(int j=bin-1;j>=0;--j) {
            int b=(size>>j)&1;
            if(bin-j<=2)b=tail[bin][j][min(2,activity/3)](coder,b);
            else b=coder.bit(b,32768);
            level=level*2+b;
        }
        int a=2+clamp(prediction,-2,2);
        int c=(light>0)-(light<0);
        return sign[a][c+1](coder,v<0)?-level:level;
    }
};

template<bool write>
int waveStream(u8 *bytes,int cap,Coef *coeff,int n,int h,int w,int depth) {
    Range<write> coder(bytes,cap);
    Coef *base=coeff,*prev=nullptr;
    for(int band=0;band<=depth;++band) {
        int shift=depth-max(0,band-1);
        int W=w>>shift,H=h>>shift,planes=band?3:1;
        int B=H*W;
        int N=n*planes*B;
        WaveModel models[2]={};
        for(int c=0;c<3;++c){
            WaveModel &m=models[!!c];
            for(int k=0;k<n*planes;++k) {
                Coef *p=base+c*N+k*B;
                const Coef *luma=c?base+k*B:nullptr;
                const Coef *parent=band>1?prev+(c*n*3+k)*(B/4):
                    (band==1?prev+(c*n+k/3)*B:nullptr);
                for(int y0=0;y0<H;y0+=4)for(int x0=0;x0<W;x0+=4){
                    int x1=min(W,x0+4),y1=min(H,y0+4);
                    int any=0;
                    if constexpr(write){
                        for(int y=y0;y<y1;++y)
                            for(int x=x0;x<x1;++x)any|=int(p[y*W+x]);
                    }
                    int neighbors=0;
                    if(y0)for(int x=x0;x<x1;++x)neighbors+=p[(y0-1)*W+x]!=0;
                    if(x0)for(int y=y0;y<y1;++y)neighbors+=p[y*W+x0-1]!=0;
                    int support=0;
                    if(parent && band>1) {
                        auto a=parent+(y0/2)*(W/2)+x0/2;
                        if(y1-y0==4 && x1-x0==4){
                            support=abs(a[0])+abs(a[1])+abs(a[W/2])+abs(a[W/2+1]);
                        }else support=abs(*a);
                    }
                    if(!m.present[min(neighbors,5)][(support>0)+(support>4)](coder,any!=0))continue;
                    int seen=0;
                    for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x) {
                        int i=y*W+x;
                        int l=x?p[i-1]:0;
                        int u=y?p[i-W]:0;
                        int d=(y && x)?p[i-W-1]:0;
                        int b=parent?parent[band>1?(y/2)*(W/2)+x/2:i]:0;
                        int a=luma?luma[i]:0;
                        int local=abs(l)+abs(u)+abs(d);
                        int prior=abs(b)+(abs(a)+1)/2;
                        int v=p[i];
                        int left=(y1-y-1)*(x1-x0)+x1-x;
                        int g=seen?0:(1+(left<=6)+(left<=2));
                        int ix=(local!=0)+(local>=2)+(local>=4)+(local>=9);
                        int jx=(prior!=0)+(prior>=3)+(prior>=8);
                        if((seen||left>1)&&!m.pixel[ix][jx][g](coder,v!=0))continue;
                        int power=lg(1+2*local+prior);
                        int pred=band?2*(l+u):l+u+d;
                        p[i]=m.value(coder,v,min(7,power),pred,a);
                        seen++;
                    }
                }
            }
        }
        prev=base;
        base+=N*3;
    }
    if(base!=coeff+3*n*h*w)throw 3;
    return coder.finish();
}
}
extern "C" int wave(int mode, u8* bytes,int size,int8_t *values,int n,int h,int w,int depth){
    if(n<1||h<1||w<1||n>1024||h>1024||w>1024||depth<1||depth>8||((h|w)&((1<<depth)-1)))return -1;
    try {
        if(mode)return waveStream<true>(bytes,size,values,n,h,w,depth);
        return waveStream<false>(bytes,size,values,n,h,w,depth);
    }catch(int e){return -e;}catch(...){return -10;}
}

// Inline directional dictionary. Its rows are sorted by decreasing
// frequency, and coding contexts track variation within and across rows.
namespace {
template<bool write>
int dictionaryStream(u8* bytes,int cap,u8* table,int rows){
    Range<write> R(bytes,cap);
    Tree<4> model({21,16,16,16});
    for(int i=0;i<rows;++i){
        int energy=0;
        for(int j=0;j<21;++j) {
            int tier=lg(i+1);
            int last=j?lg(abs(int(table[21*i+j-1])-128)+1):0;
            auto &x=table[21*i+j];
            x=model.code(R,x,{j,min(15,tier),lg(1+energy/(j+1)),last});
            energy+=abs(int(x)-128);
        }
    }
    return R.finish();
}
}
extern "C" int directionTable(int mode,u8* data,int cap,u8* table,int n){
    if(n<1||n>65536)return -1;
    try {
        if(mode)return dictionaryStream<true>(data,cap,table,n);
        return dictionaryStream<false>(data,cap,table,n);
    }catch(int e){return -e;}catch(...){return -10;}
}
