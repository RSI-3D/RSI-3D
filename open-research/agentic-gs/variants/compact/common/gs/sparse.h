#pragma once
// Encode only nonzero wavelet coefficients. The index order groups
// scales, subbands and channels, then cameras and neighboring samples.
// Header is the coefficient count and the common dead zone in weighted
// units. Magnitudes are companded. Position suffixes use exact raw bits.
namespace lighting_codec {
struct Entry {int pos;float amp;};
static constexpr int bins=4096;
static constexpr float curve=2.64f;
static constexpr float offset=.114f;
static int bucket(float x) {
    uint32_t v;
    std::memcpy(&v,&x,4);
    int b=((v&0x7fffffff)>>16)-107*128;
    return std::max(0,std::min(bins-1,b));
}
static float threshold(int b){
    uint32_t bits=(b+107*128)<<16;
    float v;
    std::memcpy(&v,&bits,4);
    return v;
}
static int code(float x,float t) {
    int mag=int(curve*(std::sqrt(std::abs(x)*t)-1.f)+.5f);
    return 2*std::min(127,std::max(mag,0))+(x<0);
}
// Estimate the two code lengths from small contiguous windows distributed
// throughout the ranked sequence. Preserve the local spacing distribution
// by excluding gaps between the windows. Refine against the measured bytes.
static int estimate(const Entry *x,int n,int want,int budget,const int *levels){
    constexpr int run=64;
    int step=std::max(1,n/32768)*run;
    for(int pass=0;pass<3;pass++){
        int b=bins,len=0;
        while(b && len<want)len+=levels[--b];
        float t=threshold(b),inv=1.f/t;
        int gaps[32]={},vals[256]={};
        int ng=0,nv=0;
        for(int i=0;i<n;i+=step){
            int last=-1;
            for(int j=i;j<std::min(i+run,n);j++){
                if(std::abs(x[j].amp)<t)continue;
                if(last>=0){
                    unsigned gap=x[j].pos-last;
                    gaps[31-__builtin_clz(gap)]++;
                    ng++;
                }
                last=x[j].pos;
                vals[code(x[j].amp,inv)]++;
                nv++;
            }
        }
        if(ng<128)return want;
        double e=0.;
        for(int k=0;k<32;k++)if(gaps[k]){
            double p=double(gaps[k])/ng;
            e+=p*(k-std::log2(p));
        }
        for(int k=0;k<256;k++)if(vals[k]){
            double p=double(vals[k])/nv;
            e-=p*std::log2(p);
        }
        double need=e*len/8.+215.;
        double factor=.981*budget/std::max(need,1.);
        if(factor>.975 && factor<1.017)break;
        want=std::min(n,std::max(1,int(len*std::pow(factor,1.10))));
    }
    return want;
}
// Calibrate the count using the actual encoded lengths. Empty and nearly
// constant fields are allowed, and all threshold trials pay their cost.
extern "C" int packLight(Entry *x,int n,int volume,uint8_t *out,int budget){
    if(!n || volume>=(1<<28) || budget<256)return 0;
    std::vector<uint8_t> bytes(2*n),ans(4*n+1800),raw(4*n+8);
    std::vector<uint64_t> suffix(n);
    int levels[bins]={};
    for(int i=0;i<n;i++){
        if(x[i].pos<0 || x[i].pos>=volume || (i && x[i].pos<=x[i-1].pos))return -1;
        levels[bucket(x[i].amp)]++;
    }
    int want=std::max(1,std::min(n,int(budget*8./(std::log2(double(volume)/budget)+4.0))));
    if(n>30000)want=estimate(x,n,want,budget,levels);
    int best=0,old=0;
    for(int trial=0;trial<6;trial++){
        int b=bins, cnt=0;
        while(cnt<want && b)cnt+=levels[--b];
        if(!cnt)break;
        if(old==cnt){
            if(best)break;
            if(cnt==levels[b])return 0;
            cnt-=levels[b++];
        }
        old=cnt;
        float t=threshold(b);
        float inv=1.f/t;
        int len=0,last=-1;
        auto a=bytes.data(), val=a+cnt;
        for(int i=0;i<n;i++){
            float v=x[i].amp;
            if(std::abs(v)<t)continue;
            if(len>=cnt)return -1;
            unsigned gap=x[i].pos-last;
            if(!gap)return -1;
            int k=31-__builtin_clz(gap);
            a[len]=k;
            val[len]=code(v,inv);
            suffix[len]=gap-(1u<<k);
            last=x[i].pos;
            len++;
        }
        if(len!=cnt)return -1;
        int sizes[2]={};
        int m=ans_compress(a,2,len,ans.data(),int(ans.size()),sizes);
        int r=raw_pack(suffix.data(),a,len,raw.data(),int(raw.size()));
        if(m<0 || r<0)return -1;
        int size=8+m+r;
        if(size<=budget && size>best){
            std::memcpy(out,&cnt,4);std::memcpy(out+4,&t,4);
            std::memcpy(out+8,ans.data(),m);
            std::memcpy(out+8+m,raw.data(),r);
            best=size;
            if(size>.91*budget || cnt==n)break;
        }else if(best)break;
        double factor=std::pow((trial>=2?.89:.963)*budget/size,1.105);
        want=std::max(1,std::min(n,int(cnt*factor)));
    }
    return best;
}
extern "C" int readLight(const uint8_t* data,int length,int volume,int n,Entry *x){
    if(length<8 || n<1 || n>volume)return -1;
    float t;
    std::memcpy(&t,data+4,4);
    if(!(t>0.f && std::isfinite(t)))return -1;
    std::vector<uint8_t> codes(2*n);
    int m=ans_decompress(data+8,length-8,2,n,codes.data());
    if(m<0)return -1;
    // Restore the positions directly from the suffix bits, without a
    // second coefficient-sized scratch allocation or a second pass.
    const uint8_t *raw=data+8+m;
    int bytes=length-8-m;
    uint64_t bit=0,limit=uint64_t(bytes)*8,count=0;
    float amplitude[256];
    for(int q=0;q<256;q++) {
        float v=1.f+((q>>1)+offset)/curve;
        amplitude[q]=v*v*(q&1?-t:t);
    }
    for(int i=0;i<n;i++) {
        uint32_t k=codes[i];
        if(k>28 || bit+k>limit)return -1;
        int idx=int(bit>>3);
        uint64_t packed=0;
        if(idx+8<=bytes)std::memcpy(&packed,raw+idx,8);
        else std::memcpy(&packed,raw+idx,bytes-idx);
        uint32_t high=1u<<k;
        count+=high+(uint32_t(packed>>(bit&7))&(high-1));
        bit+=k;
        if(count>uint64_t(volume))return -1;
        x[i]={int(count-1),amplitude[codes[i+n]]};
    }
    if((bit+7)/8!=uint64_t(bytes))return -1;
    return n;
}
}

// Group the common wavelet analysis into disjoint cuts. Scan the full
// set for a cheap histogram, then send just the top of the remaining
// distribution through the entropy coder. The exact last threshold
// becomes the exclusive upper bound for the following packet.
namespace lighting_codec {
extern "C" int packSeriesProgress(Entry *x,int n,int volume,int count,const int *budgets,
                                uint8_t *out,int *sizes,void(*emit)(int)) {
    if(n<0 || count<1 || count>16)return -1;
    int hist[bins]={};
    for(int i=0;i<n;i++)++hist[bucket(x[i].amp)];
    int high=bins;
    std::vector<Entry> selected;
    selected.reserve(n);
    for(int j=0;j<count;j++){
        int budget=budgets[j];
        sizes[j]=0;
        if(budget<512 || !n)continue;
        int target=std::min(n,int(.84*budget)+512);
        int b=high,possible=0;
        while(b && possible<target)possible+=hist[--b];
        if(!possible)break;
        selected.clear();
        float lo=threshold(b),hi=threshold(high);
        for(int i=0;i<n;i++){
            float a=std::abs(x[i].amp);
            if(a>=lo && (high==bins || a<hi))
                selected.push_back(x[i]);
        }
        int length=packLight(selected.data(),(int)selected.size(),volume,out,budget);
        if(length<0)return -1;
        if(length){
            float limit;
            std::memcpy(&limit,out+4,4);
            high=bucket(limit);
            sizes[j]=length;
            out+=length;
        }
        if(emit)emit(j);
    }
    return 0;
}
extern "C" int packSeries(Entry *x,int n,int volume,int count,const int *budgets,
                           uint8_t *out,int *sizes){
    return packSeriesProgress(x,n,volume,count,budgets,out,sizes,nullptr);
}
}
