#pragma once
#include <array>
// A label byte has one global mass and an extra allocation for each
// recent occurrence. The extra slots are laid out in ring-buffer order.
// One symbol owns disjoint intervals. A chronological index within each
// symbol maps between the rANS residue and these physical slots in O(1).
namespace locality {
constexpr int extent=1024;
constexpr int shift=1,quantum=1<<shift;
constexpr int small=64,log_a=4,unit=1<<log_a;
constexpr int top_a=total-small*unit;
constexpr int prior=top_a-extent*quantum;
static_assert(prior==1024 && (extent&(extent-1))==0 && (small&(small-1))==0);
using Index=uint16_t;

// Of the 4096 rANS slots, 1024 use the packet histogram, 2048
// point to a place in the last 1024 records, and 1024 to a place
// in the last 64. Both histories start with zeros. No encoder state
// survives between packets. Use the same exact reciprocal as encode().
constexpr auto inverse=[]{
    std::array<uint64_t,total+1> result{};
    for(uint32_t i=1;i<=total;i++)result[i]=((uint64_t(1)<<43)+i-1)/i;
    return result;
}();
void put(Output &out,const uint8_t *x,int n){
    uint32_t mass[256]={},base[256]={},freq[256]={};
    for(int i=0;i<n;i++)mass[x[i]]++;
    int used=0;
    for(int k=0;k<256;k++)used+=mass[k]>0;
    out.put(used-1);
    uint32_t left=prior,pop=n;
    for(int k=0;k<256;k++)if(mass[k]){
        uint32_t f=std::min(left-(used-1),std::max(1u,uint32_t((uint64_t(mass[k])*left+pop/2)/pop)));
        freq[k]=f;
        base[k]=prior-left;
        left-=f;
        pop-=mass[k];
        out.put(k);
        if(--used)out.putvar(f);
    }
    // Arrange ring-buffer positions by symbol, in chronological order.
    std::vector<Index> pos(size_t(n)+extent);
    int top[256]={};
    for(int k=1;k<256;k++)top[k]=top[k-1]+mass[k-1]+(k==1?extent:0);
    for(int i=0;i<extent;i++)pos[top[0]++]=i;
    for(int i=0;i<n;i++)pos[top[x[i]]++]=i&(extent-1);
    uint32_t live[256]={},close[256]={};
    for(int i=n-small;i<n;i++)close[i<0?0:x[i]]++;
    for(int i=n-extent;i<n;i++)live[i<0?0:x[i]]++;
    uint32_t state[4]={low,low,low,low};
    int begin=out.pos;
    if(out.space-out.pos<2*n+16)throw 1;
    uint8_t* dst=out.data+out.pos;
    // Remove the current occurrence, then add the occurrence at
    // the far edge of each window to recover the decoder's counts.
    for(int i=n-1;i>=0;i--){
        int k=x[i];
        --top[k];
        --close[k];
        ++close[i<small?0:x[i-small]];
        --live[k];
        ++live[i<extent?0:x[i-extent]];
        uint32_t f=freq[k]+live[k]*quantum+close[k]*unit;
        uint32_t a=state[i&3];
        uint32_t carry=a>=f*((low>>bits)<<16);
        dst[0]=uint8_t(a);dst[1]=uint8_t(a>>8);
        dst+=2*carry;
        a>>=16*carry;
        uint32_t d=uint32_t((a*inverse[f])>>43),r=a-d*f;
        uint32_t slot=base[k]+r;
        if(r>=freq[k]){
            uint32_t extra=r-freq[k];
            bool nearby=extra>=live[k]*quantum;
            uint32_t part=extra-live[k]*quantum;
            int index=nearby?int(part>>log_a)-int(close[k]):int(extra>>shift)-int(live[k]);
            int w=pos[top[k]+index];
            slot=nearby?top_a+unit*(w&(small-1))+(part&(unit-1)):
                        prior+quantum*w+(extra&(quantum-1));
        }
        state[i&3]=(d<<bits)+slot;
    }
    out.pos=int(dst-out.data);
    for(int j=3;j>=0;j--){
        uint32_t a=state[j];
        for(int i=0;i<4;i++){out.put(a);a>>=8;}
    }
    std::reverse(out.data+begin,out.data+out.pos);
}
void get(Input &in,uint8_t *y,int n){
    int nz=in.get()+1;
    uint32_t table[prior],freq[256]={};
    uint32_t rem=prior;
    int last=-1;
    for(int i=0;i<nz;i++){
        int k=in.get();
        uint32_t f=i==nz-1?rem:in.getvar();
        if(k<=last || !f || f>rem)throw 1;
        freq[k]=f;
        for(uint32_t j=0;j<f;j++)table[prior-rem+j]=(j<<8)+k;
        last=k;
        rem-=f;
    }
    uint32_t state[4]={};
    for(int j=0;j<4;j++){
        for(int i=0;i<4;i++)state[j]=(state[j]<<8)|in.get();
        if(state[j]<low || state[j]>=(low<<16))throw 1;
    }
    uint8_t ring[extent]={};
    uint32_t rank[extent],head[256]={},live[256]={},close[256]={};
    close[0]=small;
    live[0]=extent;
    for(int i=0;i<extent;i++)rank[i]=i;
    for(int i=0;i<n;i++){
        uint32_t &a=state[i&3],slot=a&mask;
        // Each ring entry records the cumulative occurrence number
        // for its symbol. Subtracting the oldest live number recovers
        // its rank in the active window without scanning the ring.
        uint32_t t=table[slot&(prior-1)];
        uint32_t w=(slot-top_a)>>log_a;
        uint32_t farpos=((slot-prior)>>shift)&(extent-1);
        uint32_t nearpos=(i-1-((i-1-w)&(small-1)))&(extent-1);
        uint32_t idx=slot>=top_a?nearpos:farpos;
        uint32_t k=slot<prior?t&255:ring[idx];
        uint32_t diff=rank[idx]-head[k];
        uint32_t ra=freq[k]+quantum*live[k]+unit*(diff-live[k]+close[k])+(slot&(unit-1));
        uint32_t rb=freq[k]+quantum*diff+(slot&(quantum-1));
        uint32_t r=slot<prior?t>>8:slot>=top_a?ra:rb;
        y[i]=k;
        a=(a>>bits)*(freq[k]+live[k]*quantum+close[k]*unit)+r;
        if(a<low){
            uint32_t hi=in.get();
            a=(a<<16)+(hi<<8)+in.get();
        }
        close[ring[(i-small)&(extent-1)]]--;
        ++close[k];
        int pos=i&(extent-1);
        uint8_t prev=ring[pos];
        head[prev]++;
        live[prev]--;
        rank[pos]=head[k]+live[k]++;
        ring[pos]=k;
    }
    for(auto x:state)if(x!=low)throw 1;
}
}
