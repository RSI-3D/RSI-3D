#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

extern "C" {
uint32_t fastgs_higher_msb(uint32_t n);
void launch_cov3d_setup(const float* scales, const float* rots, float mod, float* cov, int P, cudaStream_t stream);
void launch_preprocess(int P, int D, int M, const float* xyz, const float* op, const float* dc, const float* sh, const float4* packed_sh, const float* cov, const float* vm, const float* pm, int vm_s0, int vm_s1, int pm_s0, int pm_s1, const float* cp, float mult, int W, int H, float tanx, float tany, uint2* ranges, int num_tiles, float2* m2d, float* depths, float4* rgb, float4* co, uint32_t* tt, uint32_t* aux_stats, dim3 grid, cudaStream_t stream);
void launch_duplicate(int P, float mult, const float2* xy, const float* depths, const uint32_t* offsets, uint64_t* keys, uint32_t* vals, const float4* co, const uint32_t* tt, uint32_t shift, uint32_t dmask, dim3 grid, cudaStream_t stream);
void launch_ranges(int L, const uint64_t* keys, uint2* ranges, uint32_t shift, cudaStream_t stream);
void launch_render(const uint2* ranges, const uint32_t* pl, int W, int H, const float2* xy, const float4* rgb, const float4* co, const float* bg, float* out, int mode, cudaStream_t stream);
size_t fastgs_scan_temp_bytes(int P);
size_t fastgs_sort_temp_bytes(int R, int end_bit);
void fastgs_scan_exec(void* temp, size_t bytes, const unsigned int* src, unsigned int* dst, int P, cudaStream_t stream);
void fastgs_sort_exec(void* temp, size_t bytes, const unsigned long long* k_in, unsigned long long* k_out, const unsigned int* v_in, unsigned int* v_out, int R, int end_bit, cudaStream_t stream);
}

struct ModelStore {
    bool ready = false;
    int P = 0, M = 0;
    torch::Tensor xyz, op, dc, sh, cov, packed_sh;
};
static ModelStore& g_model = *new ModelStore();

struct WorkStore {
    torch::Tensor geom, bin, scan, sort;
    int64_t cap_R = 0, geom_bytes = 0;
    int* h_num = nullptr;
    WorkStore() { cudaMallocHost((void**)&h_num, 64); }
};
static WorkStore& g_ws = *new WorkStore();
static int g_mode = 0;
void set_mode(int64_t m) { g_mode = (int)m; }

static torch::Tensor render_impl(
    const torch::Tensor& bg, const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    const torch::Tensor& campos, double tan_fovx, double tan_fovy, int64_t H, int64_t W,
    int64_t degree, double mult, int mode)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int P = g_model.P;
    auto float_opts = g_model.xyz.options().dtype(torch::kFloat32);
    auto byte_opts = g_model.xyz.options().dtype(torch::kUInt8);
    torch::Tensor out_color = torch::empty({3, H, W}, float_opts);

    auto cp_c = campos.contiguous();
    auto bg_c = bg.contiguous();

    dim3 tile_grid((W + 15) / 16, (H + 15) / 16, 1);
    int num_tiles = tile_grid.x * tile_grid.y;

    int64_t need_geom = (int64_t)P * 64 + (int64_t)num_tiles * 16 + 65536;
    if (g_ws.geom_bytes < need_geom) {
        g_ws.geom = torch::empty({need_geom}, byte_opts);
        g_ws.geom_bytes = need_geom;
    }
    if (!g_ws.scan.defined()) {
        int64_t sb = (int64_t)fastgs_scan_temp_bytes(P) + 65536;
        g_ws.scan = torch::empty({sb}, byte_opts);
    }

    uintptr_t p = (uintptr_t)g_ws.geom.data_ptr();
    auto align_up = [](uintptr_t x) { return (x + 127) & ~(uintptr_t)127; };
    auto carve = [&](size_t bytes) { p = align_up(p); void* ptr = (void*)p; p += bytes; return ptr; };
    float2* means2D = (float2*)carve(sizeof(float2) * P);
    float* depths = (float*)carve(sizeof(float) * P);
    float4* rgb = (float4*)carve(sizeof(float4) * P);
    float4* con_o = (float4*)carve(sizeof(float4) * P);
    uint32_t* tiles_touched = (uint32_t*)carve(sizeof(uint32_t) * P);
    uint32_t* point_offsets = (uint32_t*)carve(sizeof(uint32_t) * (P + 16));
    uint32_t* aux_stats = point_offsets + P;
    uint2* ranges = (uint2*)carve(sizeof(uint2) * num_tiles);

    cudaMemsetAsync(aux_stats, 0, 2 * sizeof(uint32_t), stream);
    launch_preprocess(P, (int)degree, g_model.M,
        g_model.xyz.data_ptr<float>(), g_model.op.data_ptr<float>(),
        g_model.dc.data_ptr<float>(), g_model.sh.data_ptr<float>(),
        reinterpret_cast<const float4*>(g_model.packed_sh.data_ptr<float>()), g_model.cov.data_ptr<float>(), viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(),
        (int)viewmatrix.stride(0), (int)viewmatrix.stride(1), (int)projmatrix.stride(0), (int)projmatrix.stride(1), cp_c.data_ptr<float>(),
        (float)mult, (int)W, (int)H, (float)tan_fovx, (float)tan_fovy,
        ranges, num_tiles, means2D, depths, rgb, con_o, tiles_touched, aux_stats, tile_grid, stream);

    size_t scan_bytes = (size_t)g_ws.scan.numel();
    fastgs_scan_exec(g_ws.scan.data_ptr(), scan_bytes, tiles_touched, point_offsets, P, stream);
    cudaMemcpyAsync(g_ws.h_num, point_offsets + P - 1, 3 * sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = *g_ws.h_num;

    if (num_rendered > 0) {
        if (num_rendered > g_ws.cap_R) {
            int64_t newR = std::max<int64_t>((int64_t)num_rendered + num_rendered/2, (int64_t)P * 8);
            g_ws.bin = torch::empty({newR * 24 + 4096}, byte_opts);
            int64_t sort_bytes = (int64_t)fastgs_sort_temp_bytes((int)newR, 64) + 65536;
            g_ws.sort = torch::empty({sort_bytes}, byte_opts);
            g_ws.cap_R = newR;
        }
        uintptr_t bp = align_up((uintptr_t)g_ws.bin.data_ptr());
        uint64_t* keys_unsorted = (uint64_t*)bp; bp += (size_t)num_rendered * 8;
        uint64_t* keys = (uint64_t*)bp; bp += (size_t)num_rendered * 8;
        uint32_t* vals_unsorted = (uint32_t*)bp; bp += (size_t)num_rendered * 4;
        uint32_t* vals = (uint32_t*)bp;

        uint32_t dmin = 0xffffffffu - (uint32_t)g_ws.h_num[1];
        uint32_t dmax = (uint32_t)g_ws.h_num[2];
        uint32_t diff = dmin ^ dmax;
        int shift = (diff == 0) ? 1 : (32 - __builtin_clz(diff));
        uint32_t dmask = (shift >= 32) ? 0xffffffffu : ((1u << shift) - 1u);
        launch_duplicate(P, (float)mult, means2D, depths, point_offsets, keys_unsorted, vals_unsorted, con_o, tiles_touched, (uint32_t)shift, dmask, tile_grid, stream);

        int bit = fastgs_higher_msb((uint32_t)num_tiles);
        fastgs_sort_exec(g_ws.sort.data_ptr(), (size_t)g_ws.sort.numel(),
            (const unsigned long long*)keys_unsorted, (unsigned long long*)keys,
            (const unsigned int*)vals_unsorted, (unsigned int*)vals, num_rendered, shift + bit, stream);

        launch_ranges(num_rendered, keys, ranges, (uint32_t)shift, stream);

        launch_render(ranges, vals, (int)W, (int)H, means2D, rgb, con_o, bg_c.data_ptr<float>(), out_color.data_ptr<float>(), mode, stream);
    } else {
        cudaMemsetAsync(out_color.data_ptr<float>(), 0, sizeof(float) * 3 * W * H, stream);
    }
    return out_color;
}

void set_model(
    const torch::Tensor& xyz, const torch::Tensor& dc, const torch::Tensor& sh,
    const torch::Tensor& op, const torch::Tensor& scales, const torch::Tensor& rots,
    double scale_mod)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(xyz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto sc_c = scales.contiguous();
    g_model.xyz = xyz.contiguous();
    g_model.dc = dc.contiguous();
    g_model.sh = sh.contiguous();
    g_model.op = op.contiguous();
    g_model.P = (int)g_model.xyz.size(0);
    g_model.M = (int)g_model.sh.size(1);
    g_model.cov = torch::empty({g_model.P, 6}, g_model.xyz.options().dtype(torch::kFloat32));
    g_model.packed_sh = torch::zeros({g_model.P, 48}, g_model.xyz.options().dtype(torch::kFloat32));
    g_model.packed_sh.narrow(1, 0, 3).copy_(g_model.dc.view({g_model.P, 3}));
    g_model.packed_sh.narrow(1, 3, g_model.M * 3).copy_(g_model.sh.view({g_model.P, g_model.M * 3}));
    launch_cov3d_setup(sc_c.data_ptr<float>(), rots.contiguous().data_ptr<float>(), (float)scale_mod, g_model.cov.data_ptr<float>(), g_model.P, stream);
    g_model.ready = true;
}

torch::Tensor render(
    const torch::Tensor& bg, const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    const torch::Tensor& campos, double tan_fovx, double tan_fovy, int64_t H, int64_t W,
    int64_t degree, double mult)
{
    TORCH_CHECK(g_model.ready, "model not set");
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(g_model.xyz));
    return render_impl(bg, viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, H, W, degree, mult, g_mode);
}

void autotune(
    const torch::Tensor& bg, const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    const torch::Tensor& campos, double tan_fovx, double tan_fovy, int64_t H, int64_t W,
    int64_t degree, double mult)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(g_model.xyz));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    render_impl(bg, viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, H, W, degree, mult, 0);
    cudaStreamSynchronize(stream);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f; int best_mode = 0;
    for (int m = 0; m < 13; m++) {
        for (int w = 0; w < 2; w++) render_impl(bg, viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, H, W, degree, mult, m);
        float best_trial = 1e30f;
        for (int tr = 0; tr < 3; tr++) {
            cudaEventRecord(e0, stream);
            for (int r = 0; r < 6; r++) {
                render_impl(bg, viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, H, W, degree, mult, m);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            ms /= 6.0f;
            if (ms < best_trial) best_trial = ms;
        }
        if (best_trial < best) { best = best_trial; best_mode = m; }
    }
    g_mode = best_mode;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_model", &set_model);
    m.def("render", &render);
    m.def("set_mode", &set_mode);
    m.def("autotune", &autotune);
}
