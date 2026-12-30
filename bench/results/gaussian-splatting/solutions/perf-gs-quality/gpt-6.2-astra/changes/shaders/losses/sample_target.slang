#ifndef TRAINER_SAMPLE_TARGET_SLANG
#define TRAINER_SAMPLE_TARGET_SLANG

// Pixel-centered bilinear filtering averages 2x2 target texels at half resolution.
float4 sampleTarget(RWTexture2D<float4> image, uint2 p, uint2 frame_dim, uint2 target_dim, uint pixel_phase)
{
    if (all(frame_dim == target_dim)) return image[p];
    if (pixel_phase == 4u)
    {
        uint2 start = min(2u*p, target_dim-1u);
        uint2 end = min(start+1u, target_dim-1u);
        return 0.25*(image[start]+image[uint2(start.x,end.y)]+image[uint2(end.x,start.y)]+image[end]);
    }
    uint2 offset = uint2(pixel_phase & 1u, (pixel_phase >> 1u) & 1u);
    return image[min(2u*p + offset, target_dim-1u)];
}

float imageAreaRatio(uint2 frame_dim, uint2 target_dim)
{
    return float(target_dim.x * target_dim.y) / float(frame_dim.x * frame_dim.y);
}
#endif
