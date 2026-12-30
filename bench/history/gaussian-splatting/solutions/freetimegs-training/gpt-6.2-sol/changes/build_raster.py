# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Patch the FastGS CUDA source used by the training renderer."""



def replacement(code, old, new):
    if code.count(old) != 1:
        raise ValueError("Unexpected FastGS source layout")
    return code.replace(old, new)


def patched_raster(root, vendor):
    target = root / "raster_build"
    target.mkdir(exist_ok=True)
    source = vendor / "cuda_rasterizer"

    forward = (source / "forward.cu").read_text()
    forward = replacement(
        forward,
        "tiles_touched[idx] = 0;\n\n\t// Perform near culling",
        "tiles_touched[idx] = 0;\n"
        "\t// FastGS's tile ellipse has no area below the alpha cutoff.\n"
        "\tif (!prefiltered && mult > 0.0f && opacities[idx] * 255.0f < 1.0f)\n"
        "\t\treturn;\n\n\t// Perform near culling",
    )
    (target / "forward.cu").write_text(forward)

    backward = (source / "backward.cu").read_text()
    interface = (source / "backward.h").read_text()
    signature = "const uint32_t *sorted_occurrence, float *partials,"
    addition = signature + "\n        uint32_t *long_rows, uint32_t *long_count,"
    backward = replacement(backward, signature, addition)
    interface = replacement(interface, signature, addition)
    (target / "backward.h").write_text(interface)

    start = backward.index("template <int C>\n__global__ void reduceTileGradients")
    end = backward.index("// Backward version of the rendering procedure.", start)
    backward = backward[:start] + (root / "tile_reduction.cuh").read_text() + "\n" + backward[end:]
    old_launch = (
        "    if (gaussian_count > 0)\n"
        "        reduceTileGradients<NUM_CHAFFELS><<<(gaussian_count + 127)/128, 128>>>(\n"
        "            gaussian_count, point_offsets, partials, dL_dmean2D, dL_dconic2D, dL_dopacity, dL_dcolors);"
    )
    new_launch = """
    if (gaussian_count > 0) {
        cudaMemset(long_count, 0, sizeof(uint32_t));
        sumShortTileRanges<NUM_CHAFFELS><<<(gaussian_count + 127) / 128, 128>>>(
            gaussian_count, point_offsets, partials, dL_dmean2D, dL_dconic2D,
            dL_dopacity, dL_dcolors, long_rows, long_count);
        if (R > kSmallTileRange) {
            sumLongTileRanges<NUM_CHAFFELS><<<256, 128>>>(
                point_offsets, partials, dL_dmean2D, dL_dconic2D,
                dL_dopacity, dL_dcolors, long_rows, long_count);
        }
    }"""
    backward = replacement(backward, old_launch, new_launch)
    # Map blocks to a known upper bound on the number of occupied buckets.
    backward = replacement(
        backward, "tile_id = bucket_to_tile[global_bucket_idx];",
        "tile_id = bucket_to_tile[global_bucket_idx];\n"
        "    if (tile_id == UINT32_MAX) return;",
    )
    start = backward.index("PerGaussianRenderCUDA(")
    end = backward.index("constexpr int kSmallTileRange", start)
    warp_render = backward[start:end]
    warp_render = replacement(
        warp_render, "__shared__ float Shared_sampled_ar[32 * C + 1];",
        "__shared__ float shared_samples[4][32 * C + 1];\n"
        "  float* Shared_sampled_ar = shared_samples[my_warp.meta_group_rank()];",
    )
    warp_render = replacement(
        warp_render, "__shared__ float Shared_pixels[32 * C];",
        "__shared__ float shared_colors[4][32 * C];\n"
        "  float* Shared_pixels = shared_colors[my_warp.meta_group_rank()];\n"
        "  __shared__ float shared_grad[4][32 * C];\n"
        "  __shared__ float shared_transmittance[4][32];\n"
        "  __shared__ float shared_final[4][32];\n"
        "  __shared__ uint32_t shared_last[4][32];\n"
        "  const unsigned warp = my_warp.meta_group_rank();\n"
        "  const unsigned lane = my_warp.thread_rank();",
    )
    warp_render = warp_render.replace("block.thread_rank()", "my_warp.thread_rank()")
    warp_render = replacement(warp_render, "block.sync();", "my_warp.sync();")
    warp_render = replacement(
        warp_render,
        "      my_warp.sync();",
        """      if (local_id < BLOCK_SIZE && pix.x < W && pix.y < H) {
        shared_transmittance[warp][lane] = sampled_T[global_bucket_idx * BLOCK_SIZE + local_id];
        shared_final[warp][lane] = final_Ts[id];
        shared_last[warp][lane] = n_contrib[id];
        for (int ch = 0; ch < C; ++ch)
          shared_grad[warp][ch * 32 + lane] = dL_dpixels[ch * H * W + id];
      }
      my_warp.sync();""",
    )
    warp_render = replacement(
        warp_render,
        "T = sampled_T[global_bucket_idx * BLOCK_SIZE + idx];",
        "T = shared_transmittance[warp][i % 32];",
    )
    warp_render = replacement(warp_render, "T_final = final_Ts[pix_id];", "T_final = shared_final[warp][ii];")
    warp_render = replacement(warp_render, "last_contributor = n_contrib[pix_id];", "last_contributor = shared_last[warp][ii];")
    warp_render = replacement(warp_render, "dL_dpixel[ch] = dL_dpixels[ch * H * W + pix_id];", "dL_dpixel[ch] = shared_grad[warp][ch * 32 + ii];")
    warp_render = replacement(warp_render, "\t\tconst uint32_t pix_id = W * pix.y + pix.x;\n", "")
    warp_render = replacement(warp_render, "#pragma unroll\n\tfor (int i", "#pragma unroll 8\n\tfor (int i")
    backward = backward[:start] + warp_render + backward[end:]
    backward = replacement(backward, "const int THREADS = 32;", "const int THREADS = 128;")
    (target / "backward.cu").write_text(backward)

    impl = (source / "rasterizer_impl.cu").read_text()
    impl = replacement(
        impl,
        "P, geomState.point_offsets, binningState.sorted_occurrence, binningState.partials,",
        "P, geomState.point_offsets, binningState.sorted_occurrence, binningState.partials,\n"
        "        binningState.occurrence, geomState.tiles_touched,",
    )
    impl = replacement(
        impl,
        "unsigned int bucket_sum;\n\tCHECK_CUDA(cudaMemcpy(&bucket_sum, imgState.bucket_offsets + num_tiles - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost), debug);",
        "const unsigned int bucket_sum = std::min(num_rendered, num_rendered / 32 + num_tiles);",
    )
    impl = replacement(
        impl,
        "SampleState sampleState = SampleState::fromChunk(sample_chunkptr, bucket_sum);",
        "SampleState sampleState = SampleState::fromChunk(sample_chunkptr, bucket_sum);\n"
        "    if (bucket_sum) cudaMemset(sampleState.bucket_to_tile, 0xff, bucket_sum * sizeof(uint32_t));",
    )
    impl = replacement(impl, "sample.bucket_to_tile, C * BLOCK_SIZE, 128", "sample.bucket_to_tile, C, 128")
    (target / "rasterizer_impl.cu").write_text(impl)
    return target
