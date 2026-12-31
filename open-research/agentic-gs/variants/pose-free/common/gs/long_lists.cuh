// From the supplied Agentic GS #20009 renderer.
// One block has exclusive ownership of a list. Form 4096-element sorted
// runs, merge neighboring pairs into per-block scratch, and write only
// indices in the last merge. The scratch can be reused by the next tile.
template<bool last>
__device__ __forceinline__ void merge_pass(const Key *a, int n, int width, void *out) {
    constexpr int W=4;
    int tx=threadIdx.x;
    for(int k=tx*W; k<n; k+=W*512) {
        int start=k&(-2*width);
        int mid=min(n,start+width);
        int end=min(n,mid+width);
        int diag=k-start;
        int i=mid==end ? diag :
            cub::MergePath<Key>(a+start,a+mid,mid-start,end-mid,diag,Less{});
        int j=mid+diag-i;
        i+=start;
        #pragma unroll
        for(int t=0; t<W; t++) {
            Key x=i<mid ? a[i] : ~Key(0);
            Key y=j<end ? a[j] : ~Key(0);
            Key v=x<y ? x:y;
            i+=x<y;
            j+=x>=y;
            if(k+t<end) {
                if constexpr(last) ((unsigned *)out)[k+t]=unsigned(v);
                else ((Key *)out)[k+t]=v;
            }
        }
    }
}

__device__ __noinline__ void sort_long(Key *base, int n, Key *scratch, unsigned *out){
    constexpr int M=4096;
    #pragma unroll 1
    for(int h=0; h<n; h+=M) {
        order_keys<512,8,true>(base+h,min(n-h,M));
        __syncthreads();
    }
    merge_pass<false>(base,n,M,scratch);
    __syncthreads();
    merge_pass<true>(scratch,n,2*M,out);
    __syncthreads();
}
