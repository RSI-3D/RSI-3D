// Four-way interleaved rANS with 16-bit renormalization, with one empirical distribution per plane, and a separate
// variable-width stream for bits which are approximately uniform.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace {
constexpr uint32_t bits=12, total=1u<<bits, mask=total-1, low=1u<<15;
struct Output {
    uint8_t* data;
    int space;
    int pos=0;
    void put(int x) {
        if (pos>=space) throw 1;
        data[pos++]=uint8_t(x);
    }
    void putvar(uint32_t x) {
        while (x>127) {
            put((x&127)|128);
            x>>=7;
        }
        put(x);
    }
};
struct Input {
    const uint8_t* data;
    int bytes;
    int pos=0;
    uint32_t get() {
        if (pos>=bytes) throw 1;
        return data[pos++];
    }
    uint32_t getvar() {
        uint32_t v=0;
        for (int i=0;i<28;i+=7){
            uint32_t x=get();
            v|=(x&127)<<i;
            if (!(x&128))return v;
        }
        throw 1;
    }
};
void encode(Output& out,const uint8_t* src,int n){
    uint32_t count[256]={},base[256],freq[256]={},limit[256];
    uint64_t reciprocal[256];
    for (int i=0;i<n;i++)count[src[i]]++;
    int nz=0;
    for (int i=0;i<256;i++)nz+=count[i]>0;
    out.put(nz-1);
    int prev=0;
    // Make every occupied bin nonempty. Keep following the empirical CDF
    // as closely as possible, rescaling by the remaining probability.
    uint32_t rem=total,m=n;
    for(int k=0;k<256;k++) if(count[k]){
        uint32_t f=std::min(rem-(nz-1),std::max(1u,uint32_t((uint64_t(count[k])*rem+m/2)/m)));
        base[k]=total-rem;
        freq[k]=f;
        limit[k]=f*((low>>bits)<<16);
        // After renormalization a < f * 2^19. Thus a * reciprocal
        // fits 63 bits. Rounding the reciprocal up changes a/f by
        // less than 2^-12, preserving the quotient for f <= 4096.
        reciprocal[k]=((uint64_t(1)<<43)+f-1)/f;
        out.put(k);
        if (--nz)out.putvar(f);
        m-=count[k];
        rem-=f;
    }
    uint32_t state[4]={low,low,low,low};
    int begin=out.pos;
    if(out.pos+2*n+16>out.space)throw 1;
    uint8_t *dst=out.data+out.pos;
    for(int i=n-1;i>=0;i--){
        int k=src[i];
        uint32_t a=state[i&3];
        uint32_t renorm=(a>=limit[k]);
        // The two speculative bytes are included only on renormalization.
        dst[0]=uint8_t(a);dst[1]=uint8_t(a>>8);
        dst+=renorm*2;
        a>>=renorm*16;
        uint32_t q=uint32_t((a*reciprocal[k])>>43);
        state[i&3]=(q<<bits)+a-q*freq[k]+base[k];
    }
    out.pos=int(dst-out.data);
    for(int j=3;j>=0;j--){
        uint32_t a=state[j];
        for(int i=0;i<4;i++){out.put(a);a>>=8;}
    }
    std::reverse(out.data+begin,out.data+out.pos);
}
void decode(Input& in,uint8_t* dst,int n){
    // 16 KiB lookup table with symbol, residue and frequency minus one.
    uint32_t table[total];
    int nz=in.get()+1;
    uint32_t rem=total;
    int last=-1;
    for (int i=0;i<nz;i++){
        int k=in.get();
        uint32_t f=i==nz-1 ? rem : in.getvar();
        if(k<=last || !f || f>rem)throw 1;
        last=k;
        uint32_t t=k|((f-1)<<(8+bits));
        for(unsigned j=0;j<f;j++)table[total-rem+j]=t+(j<<8);
        rem-=f;
    }
    uint32_t state[4]={};
    for(int j=0;j<4;j++){
        for(int i=0;i<4;i++)state[j]=(state[j]<<8)|in.get();
        if(state[j]<low || state[j]>=(low<<16))throw 1;
    }
    const uint8_t *p=in.data+in.pos,*end=in.data+in.bytes;
    int i=0;
    for(;i<=n-4 && end-p>=8;i+=4) {
        uint32_t v[4],a[4];
        #pragma GCC unroll 4
        for(int j=0;j<4;j++)v[j]=table[state[j]&mask];
        #pragma GCC unroll 4
        for(int j=0;j<4;j++){
            dst[i+j]=v[j];
            a[j]=(state[j]>>bits)*((v[j]>>(8+bits))+1)+((v[j]>>8)&mask);
        }
        #pragma GCC unroll 4
        for(int j=0;j<4;j++){
            bool carry=a[j]<low;
            // The loop guard makes both input bytes valid without a branch.
            uint32_t next=(a[j]<<16)+(uint32_t(p[0])<<8)+p[1];
            state[j]=carry?next:a[j];
            p+=int(carry)*2;
        }
    }
    in.pos=int(p-in.data);
    for(;i<n;i++){
        uint32_t &a=state[i&3],v=table[a&mask];
        dst[i]=v;
        a=(a>>bits)*((v>>(8+bits))+1)+((v>>8)&mask);
        if(a<low){
            uint32_t hi=in.get();
            a=(a<<16)+(hi<<8)+in.get();
        }
    }
    for(auto x:state)if(x!=low)throw 1;
}
}
// Independent plane lengths permit parallel decoding on a fresh client.
#include "predict.h"
#include <thread>
#include <atomic>
template<bool parallel=true,class Fn> bool process(int planes,int n,Fn fn){
    std::atomic<bool> ok{true};
    int jobs=!parallel || n<22500?1:std::min(planes,4);
    auto worker=[&](int t) {
        try{
            // The seven-plane format decodes scale before aspect ratio.
            // The same worker owns both for one or four worker threads.
            constexpr int order[]={0,1,3,6,4,2,5};
            for(int i=t;i<planes;i+=jobs)fn(planes==7?order[i]:i);
        }catch(...){ok=false;}
    };
    std::thread pool[3];
    for(int j=1;j<jobs;j++)pool[j-1]=std::thread(worker,j);
    worker(0);
    for(int j=1;j<jobs;j++)pool[j-1].join();
    return ok;
}
static int compressPlanes(const uint8_t* src,int planes,int n,uint8_t* data,int len,int* sizes,bool local){
    int stride=len/planes;
    // Shape coding is already concurrent with the final GPU updates.
    // Serialize the small plane groups in the encoder so no thread
    // creation or scheduling barrier is needed on the delivery path.
    bool ok=process<false>(planes,n,[&](int i){
        Output out{data+i*stride+4,stride-4};
        int method=local && planes==7 && i==6?13:trend::method(planes,i);
        trend::writePlane(out,src+i*n,n,method);
        sizes[i]=out.pos+4;
        std::memcpy(data+i*stride,&out.pos,4);
    });
    if(!ok)return -1;
    int size=0;
    for(int i=0;i<planes;i++){
        if(i)std::memmove(data+size,data+i*stride,sizes[i]);
        size+=sizes[i];
    }
    return size;
}
extern "C" int ans_compress(const uint8_t* src,int planes,int n,uint8_t* data,int len,int* sizes){
    return compressPlanes(src,planes,n,data,len,sizes,false);
}
extern "C" int ans_local(const uint8_t* src,int planes,int n,uint8_t* data,int len,int* sizes){
    return compressPlanes(src,planes,n,data,len,sizes,true);
}
extern "C" int ans_decompress(const uint8_t* src,int len,int planes,int n,uint8_t* dst){
    std::vector<Input> inputs;
    int off=0;
    for(int i=0;i<planes;i++){
        if(len-off<4)return -1;
        int size;
        std::memcpy(&size,src+off,4);
        off+=4;
        if(size<=0 || size>len-off)return -1;
        inputs.push_back(Input{src+off,size});
        off+=size;
    }
    bool ok=process(planes,n,[&](int i){
        trend::readPlane(inputs[i],dst+i*n,n,planes==7 && i==2);
        if(inputs[i].pos!=inputs[i].bytes)throw 1;
    });
    return ok?off:-1;
}
// Up to 63 low bits per item, in little-endian bit order.
extern "C" int raw_pack(const uint64_t* values,const uint8_t* widths,int n,uint8_t* dst,int len){
    uint64_t v=0;
    int p=0,b=0;
    // For short fields update only a byte-sized carry, writing a whole
    // machine word speculatively. Leave the tail to the generic loop.
    int i=0;
    while(i<n && p+8<=len){
        int k=widths[i];
        if(k>57)break;
        uint64_t x=values[i]&((1ull<<k)-1);
        uint64_t u=v|(x<<b);
        std::memcpy(dst+p,&u,8);
        b+=k;
        i++;
        p+=b>>3;
        v=u>>(b&56);
        b&=7;
        v&=(1ull<<b)-1;
    }
    for(;i<n;i++){
        int k=widths[i];
        if(k>63)return -1;
        uint64_t x=values[i]&((uint64_t(1)<<k)-1);
        v|=x<<b;
        b+=k;
        if(b>=64){
            if(p+8>len)return -1;
            std::memcpy(dst+p,&v,8);
            p+=8;
            b-=64;
            v=x>>(k-b);
        }
    }
    int r=(b+7)>>3;
    if(p+r>len)return -1;
    std::memcpy(dst+p,&v,r);
    return p+r;
}
extern "C" int raw_unpack(const uint8_t* src,int len,const uint8_t* widths,int n,uint64_t* dst){
    uint64_t offset=0,limit=uint64_t(len)*8;
    if(len<0)return -1;
    for(int i=0;i<n;i++){
        int k=widths[i];
        if(k>57 || offset+k>limit)return -1;
        int idx=int(offset>>3);
        uint64_t x=0;
        if(idx+8<=len)std::memcpy(&x,src+idx,8);
        else std::memcpy(&x,src+idx,len-idx);
        dst[i]=(x>>(offset&7))&((uint64_t(1)<<k)-1);
        offset+=k;
    }
    return (offset+7)>>3;
}

#include "quantwidth.h"
extern "C" int read_geometry(const uint8_t* src,int len,const uint8_t* a,int n,int ex,uint64_t* dst){
    std::vector<uint8_t> bits(n);
    int off;
    if(ex>=1<<26){
        for(int i=0;i<n;i++){
            int shift=3*width::spacing(ex,a[n+i],a[n*2+i],a[n*3+i]);
            if(a[i]>57)return -1;
            bits[i]=a[i]>shift?a[i]-shift:0;
        }
        off=raw_unpack(src,len,bits.data(),n,dst);
        if(off<0)return -1;
        // Each current key is a multiple of 2^shift. The omitted low
        // bits of key-last+1 therefore come directly from 1-last.
        uint64_t last=0;
        for(int i=0;i<n;i++){
            int shift=a[i]-bits[i];
            uint64_t pattern=(uint64_t(1)<<shift)-1;
            dst[i]=(dst[i]<<shift)|((1-last)&pattern);
            last+=(uint64_t(1)<<a[i])+dst[i]-1;
        }
    }else{
        off=raw_unpack(src,len,a,n,dst);
        if(off<0)return -1;
    }
    for(int i=0;i<n;i++){
        int u,v;
        width::select(ex,a[n+i],a[2*n+i],a[3*n+i],u,v);
        bits[i]=u+v;
    }
    int r=raw_unpack(src+off,len-off,bits.data(),n,dst+n);
    return r<0?-1:off+r;
}

extern "C" int restore_keys(const uint8_t* a,int n,int k,uint64_t* dst) {
    uint64_t key=0;
    for(int i=0;i<n;i++) {
        if(a[i]>60 || a[8*n+i]*256+a[9*n+i]>=k)return -1;
        key+=(1ull<<a[i])+dst[i]-1;
        dst[i]=key;
    }
    return 0;
}
#include "sparse.h"

// High-rate lighting. The sparse weighted pyramid already comes out of the
// GPU in key order. Encode each positive gap as unsigned LEB128, followed
// by a signed minifloat with three explicit mantissa bits. Grouping the
// subbands in the key puts coarse terms ahead of the finest frequencies.
extern "C" int packBright(const lighting_codec::Entry *x,int n,int volume,uint8_t* out,int budget) {
    if(n<=0 || volume<=0 || budget<6)return 0;
    int prev=-1,pos=4,m=0;
    for(int i=0;i<n;i++) {
        int key=x[i].pos;
        if(key<=prev || key>=volume)return -1;
        uint32_t a;
        std::memcpy(&a,&x[i].amp,4);
        uint32_t sign=a>>31;
        a&=0x7fffffff;
        if(!a)continue;
        if(a>=0x7f800000)return -1;
        int v=int((a+0x80000)>>20)-117*8;
        uint32_t d=unsigned(key-prev);
        int len=(31-__builtin_clz(d))/7+2;
        if(pos+len>budget)break;
        while(d>=128){out[pos++]=uint8_t(128|(d&127));d>>=7;}
        out[pos++]=d;
        out[pos++]=(sign<<7)|std::clamp(v,0,127);
        prev=key;
        ++m;
    }
    uint32_t count=uint32_t(m)|0x80000000u;
    std::memcpy(out,&count,4);
    return m?pos:0;
}
extern "C" int readBright(const uint8_t *src,int size,int volume,int count,lighting_codec::Entry *x) {
    int pos=4;
    int64_t key=-1;
    for(int i=0;i<count;i++) {
        uint32_t delta=0;
        for(int sh=0;;sh+=7) {
            if(sh>28 || pos>=size)return -1;
            unsigned b=src[pos++];
            if(sh==28 && b>=16)return -1;
            delta|=(b&127)<<sh;
            if(!(b&128))break;
        }
        key+=delta;
        if(!delta || key>=volume || pos>=size)return -1;
        unsigned code=src[pos++];
        uint32_t bits=((code&127)+117*8u)<<20 | ((code>>7)<<31);
        x[i].pos=int(key);
        std::memcpy(&x[i].amp,&bits,4);
    }
    return pos==size?count:-1;
}
