#pragma once
#include "history.h"
// Integer causal filters on the Morton-sorted planes. A compact
// exponential average estimates the local scale, gap and base colors.
// Scale and color predictions shrink toward the in-file mean.
namespace trend {
struct Predictor {
    int mean,decay,strength,local;
    Predictor(int code,int bias) : mean(bias*32),decay(code==1?1:code),
        strength(code==1?8:code==2?6:7),local(mean) {}
    inline int predict() const {
        return (mean*(8-strength)+local*strength+128)>>8;
    }
    inline void push(int v){local+=((32*v-local)*decay+4)>>3;}
};
inline double savings(const uint32_t* counts){
    double bits=0;
    for(int i=0;i<256;i++)if(counts[i])bits+=counts[i]*std::log2(double(counts[i]));
    return bits;
}
// Four adjacent Morton records form one symbol group. Their absolute
// activity updates a running estimate for the next group. A quartile of
// that estimate selects one of four rANS distributions. Values 9 to 11
// use the colour prediction error, 5 to 8 use the integer level itself.
inline int factor(int code){return code==7?48:code==8?1:code==9?4:code==10?12:code==11?24:8;}
inline int cls(int v,const int* t){return int(v>t[0])+int(v>t[1])+int(v>t[2]);}
struct alignas(4) Quad {uint8_t x[4];};
template<bool dc>
void classWrite(Output& out,const uint8_t* src,int n,int code){
    uint64_t total=0;
    if(dc)for(int i=0;i<n;i++)total+=src[i];
    int mean=(total+n/2)/n;
    Predictor p(3,mean);
    int m=n/4;
    std::vector<Quad> raw(m),sorted(m);
    std::vector<uint8_t> kind(m);
    int hist[256]={};
    int scale=factor(code),noise=0;
    for(int i=0;i<m;i++){
        int key=std::min(255,(noise+4)>>3);
        kind[i]=key;
        ++hist[key];
        int sum=0;
        #pragma GCC unroll 4
        for(int j=0;j<4;j++){
            int x=src[4*i+j];
            int r=dc?x-p.predict():x;
            p.push(x);
            sum+=dc?std::abs(r):r;
            raw[i].x[j]=uint8_t(r);
        }
        noise+=sum*scale-((noise+1)>>1);
    }
    // The non-photometric contexts use the absolute symbol. Their
    // initial predictor is always zero, so identify them with 14..17
    // and omit the DC predictor header component.
    out.put(dc?code:code+9);
    if(dc)out.put(mean);
    int pos=0,sum=hist[0],thresholds[3],at[4]={};
    for(int j=0;j<3;j++){
        while(sum<m*(j+1)/4)sum+=hist[++pos];
        thresholds[j]=pos;
        out.put(pos);out.putvar(sum);
        at[j+1]=sum;
    }
    for(int i=0;i<m;i++)sorted[at[cls(kind[i],thresholds)]++]=raw[i];
    int start=0;
    for(int i=0;i<4;i++){
        if(at[i]>start)encode(out,(const uint8_t*)(sorted.data()+start),4*(at[i]-start));
        start=at[i];
    }
    // An incomplete final group is transmitted literally.
    for(int i=4*m;i<n;i++)out.put(src[i]);
}
template<bool dc>
void classRead(Input& in,uint8_t* dst,int n,int code){
    int mean=0;
    if(code>=14)code-=9;
    else{
        mean=in.get();
        if(!dc && mean!=0)throw 1;
    }
    Predictor p(3,mean);
    int m=n/4;
    int t[3],stop[4],at[4]={};
    for(int i=0;i<3;i++){
        t[i]=in.get();
        at[i+1]=stop[i]=in.getvar();
        if(stop[i]<at[i]||stop[i]>m)throw 1;
    }
    stop[3]=m;
    std::vector<Quad> sorted(m);
    for(int i=0;i<4;i++)if(stop[i]>at[i])decode(in,(uint8_t*)(sorted.data()+at[i]),4*(stop[i]-at[i]));
    int noise=0,scale=factor(code);
    for(int i=0;i<m;i++){
        int j=cls(std::min(255,(noise+4)>>3),t);
        if(at[j]>=stop[j])throw 1;
        Quad q=sorted[at[j]++];
        int sum=0;
        #pragma GCC unroll 4
        for(int k=0;k<4;k++){
            int pred=dc?p.predict():0;
            int v=uint8_t(q.x[k]+pred);
            dst[4*i+k]=uint8_t(v);
            p.push(v);
            sum+=dc?std::abs(v-pred):v;
        }
        noise+=scale*sum-((noise+1)>>1);
    }
    for(int i=4*m;i<n;i++)dst[i]=in.get();
}

// The first aspect ratio is distributed differently for broad and narrow
// splats. Stable partitioning by the decoded major scale requires no
// extra thresholds or counts in the packet.
inline void groupFeature(const uint8_t* scale,int n,int* cuts,int* end){
    int count[256]={};
    for(int i=0;i<n;i++)++count[scale[i]];
    int at=0,c=count[0];
    for(int i=0;i<3;i++){
        while(c<n*(i+1)/4)c+=count[++at];
        cuts[i]=at;
        end[i+1]=c;
    }
}
inline void neighborWrite(Output& out,const uint8_t* src,const uint8_t* scale,int n){
    int cuts[3],end[4]={};
    groupFeature(scale,n,cuts,end);
    std::vector<uint8_t> sorted(n);
    for(int i=0;i<n;i++)sorted[end[cls(scale[i],cuts)]++]=src[i];
    out.put(12);
    int start=0;
    for(int i=0;i<4;i++){
        if(end[i]>start)encode(out,sorted.data()+start,end[i]-start);
        start=end[i];
    }
}
inline void neighborRead(Input& in,uint8_t* dst,const uint8_t* scale,int n){
    int cuts[3],at[5]={};
    groupFeature(scale,n,cuts,at);
    at[4]=n;
    std::vector<uint8_t> sorted(n);
    for(int i=0;i<4;i++)if(at[i+1]>at[i])decode(in,sorted.data()+at[i],at[i+1]-at[i]);
    for(int i=0;i<n;i++)dst[i]=sorted[at[cls(scale[i],cuts)]++];
}

inline int method(int planes,int idx){
    constexpr int geometry[]={1,2,12,5,6,7,8};
    if(planes==7)return geometry[idx];
    return planes==3?9+idx:0;
}
inline void writePlane(Output& out,const uint8_t* src,int n,int code) {
    if(code==13){
        if(n>=8192){
            out.put(13);
            locality::put(out,src,n);
            return;
        }
        code=8;
    }
    if(code>=4){
        if(n>=8192){
            int saved=out.pos;
            try{
                if(code==12)neighborWrite(out,src,src-n,n);
                else if(code>=9)classWrite<true>(out,src,n,code);
                else classWrite<false>(out,src,n,code);
                return;
            }catch(int){
                // A nearly uniform group can cost more in tables than it
                // saves in symbols. Revert to a single distribution if
                // the grouped coder exhausts its scratch allocation.
                out.pos=saved;
            }
        }
        code=code>=9 && code<=11?3:0;
    }
    std::vector<uint8_t> delta;
    if(code && n>=1024){
        uint64_t mass=0;
        for(int i=0;i<n;i++)mass+=src[i];
        int mean=int((mass+n/2)/n);
        Predictor p(code,mean);
        uint32_t direct[256]={},diff[256]={};
        delta.resize(n);
        for(int i=0;i<n;i++){
            int v=src[i];
            delta[i]=uint8_t(v-p.predict());
            p.push(v);
            ++direct[v];++diff[delta[i]];
        }
        if(savings(diff)>savings(direct)+256.){
            out.put(code);out.put(mean);
            encode(out,delta.data(),n);
            return;
        }
    }
    out.put(0);
    encode(out,src,n);
}
inline void readPlane(Input& in,uint8_t* dst,int n,bool dependent){
    int code=in.get();
    if(code==13){locality::get(in,dst,n);return;}
    if(code==12 && dependent){neighborRead(in,dst,dst-n,n);return;}
    if(code>=14 && code<=17){classRead<false>(in,dst,n,code);return;}
    if(code==4 || code>11)throw 1;
    if(code>=9){classRead<true>(in,dst,n,code);return;}
    if(code>=4){classRead<false>(in,dst,n,code);return;}
    if(!code){decode(in,dst,n);return;}
    Predictor p(code,in.get());
    decode(in,dst,n);
    for(int i=0;i<n;i++){
        uint8_t x=uint8_t(dst[i]+p.predict());
        dst[i]=x;
        p.push(x);
    }
}
}

// Frequent directional atoms get compact two-byte index distributions.
// The dictionary is stored in permuted order, so the client has no
// additional table to load. Atoms unused by this file are omitted.
extern "C" int order_book(uint8_t* hi,uint8_t* lo,int n,const uint8_t* book,int k,uint8_t *dest){
    if(k<1 || k>65536 || n<1)return -1;
    std::vector<int> freq(k),rank(k),label;
    for(int i=0;i<n;i++){
        int x=hi[i]*256+lo[i];
        if(x>=k)return -1;
        ++freq[x];
    }
    for(int i=0;i<k;i++)if(freq[i])label.push_back(i);
    std::stable_sort(label.begin(),label.end(),[&](int i,int j){return freq[i]>freq[j];});
    int m=(int)label.size();
    std::vector<int> symbols(m);
    for(int i=0;i<m;i++)symbols[i]=i;
    // Minimize cross entropy under a product of byte marginals by
    // alternating frequency estimation and monotone assignment.
    for(int j=0;j<4 && m>256;j++){
        uint64_t a[256]={},b[256]={};
        for(int i=0;i<m;i++){
            int x=symbols[i],w=freq[label[i]];
            a[x>>8]+=w;
            b[x&255]+=w;
        }
        std::sort(symbols.begin(),symbols.end(),[&](int x,int y){
            uint64_t u=a[x>>8]*b[x&255],v=a[y>>8]*b[y&255];
            return u==v?x<y:u>v;
        });
    }
    for(int i=0;i<m;i++){
        rank[label[i]]=symbols[i];
        std::memcpy(dest+21*symbols[i],book+21*label[i],21);
    }
    for(int i=0;i<n;i++){
        int x=rank[hi[i]*256+lo[i]];
        hi[i]=uint8_t(x>>8);lo[i]=uint8_t(x);
    }
    return m;
}
