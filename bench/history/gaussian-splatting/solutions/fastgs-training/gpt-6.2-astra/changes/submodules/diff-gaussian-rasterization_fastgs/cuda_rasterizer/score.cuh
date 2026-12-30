// Count high-error pixels for the splats which contributed to their rendered color.
namespace {
__global__ void score_tiles(int w,int h,const uint2* ranges,const uint32_t* ids,
        const uint32_t* offsets,const uint32_t* bucket_tile,const uint32_t* last,
        const uint32_t* maximum,const float2* positions,const float4* conics,
        const bool* mask,int* counts) {
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    const int nx=(w+BLOCK_X-1)/BLOCK_X, ny=(h+BLOCK_Y-1)/BLOCK_Y;
    int bucket=4*blockIdx.x+warp;
    if(bucket>=offsets[nx*ny-1]) return;
    int tile=bucket_tile[bucket],first=32*(bucket-(tile?offsets[tile-1]:0));
    if(first>=maximum[tile]) return;
    int left=tile%nx*BLOCK_X,top=tile/nx*BLOCK_Y;
    __shared__ uint32_t pixel[4][BLOCK_SIZE];
    for(int j=lane;j<BLOCK_SIZE;j+=32) {
        int x=left+j%BLOCK_X,y=top+j/BLOCK_X, k=y*w+x;
        pixel[warp][j]=(x<w && y<h && mask[k])?last[k]:0U;
    }
    __syncwarp();
    uint2 range=ranges[tile];
    int splat=first+lane;
    if(range.x+splat>=range.y) return;
    int g=ids[range.x+splat];
    float2 pos=positions[g]; float4 con=conics[g];
    float bound=2.f*__logf(con.w*255.f);
    int sum=0;
    #pragma unroll 4
    for(int j=0;j<BLOCK_SIZE;++j) {
        if(pixel[warp][j]<=splat) continue;
        float dx=pos.x-(left+j%BLOCK_X),dy=pos.y-(top+j/BLOCK_X);
        float q=con.x*dx*dx+con.z*dy*dy+2.f*con.y*dx*dy;
        sum+=q>=0.f && q<=bound;
    }
    if(sum) atomicAdd(counts+g,sum);
}
}
extern "C" void score_view(int n,int w,int h,int overlaps,int buckets,char** buffers,
                           const bool* mask,int* counts) {
    using namespace CudaRasterizer;
    int tiles=((w+BLOCK_X-1)/BLOCK_X)*((h+BLOCK_Y-1)/BLOCK_Y);
    char *g=buffers[0],*b=buffers[1],*i=buffers[2],*s=buffers[3];
    auto geom=GeometryState::fromChunk(g,n);
    auto bin=BinningState::fromChunk(b,overlaps);
    auto img=ImageState::fromChunk(i,w*h,tiles);
    auto sample=SampleState::fromChunk(s,buckets);
    if(buckets) score_tiles<<<(buckets+3)/4,128>>>(w,h,img.ranges,bin.point_list,img.bucket_offsets,
        sample.bucket_to_tile,img.n_contrib,img.max_contrib,geom.means2D,geom.conic_opacity,mask,counts);
}
