// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include "raster_common.cuh"

// Packed GaussGrad layout: 9 floats/Gaussian = 36 bytes (1 cache line vs 4 scattered arrays!)
// [0]=dmx, [1]=dmy, [2]=dcx, [3]=dcy, [4]=dcw, [5]=dop, [6]=dcr, [7]=dcg, [8]=dcb

struct FusedAdamState {
    float* m_means;  float* v_means;  float ss_means;
    float* m_vel;    float* v_vel;    float ss_vel;
    float* m_times;  float* v_times;  float ss_times;
    float* m_dur;    float* v_dur;    float ss_dur;
    float* m_gates;  float* v_gates;  float ss_gates;
    float* m_opac;   float* v_opac;   float ss_opac;
    float* m_scales; float* v_scales; float ss_scales;
    float* m_quats;  float* v_quats;  float ss_quats;
    float* m_dc;     float* v_dc;     float ss_dc;
    float* m_sh;     float* v_sh;     float ss_sh;
    float b1, b2, ob1, ob2, eps_bc2;
};

__device__ __forceinline__ void adam_update_1(
    float& p, float g, float& m, float& v,
    float b1, float b2, float ob1, float ob2, float ss, float eps_bc2
) {
    float mv = b1 * m + ob1 * g;
    float vv = b2 * v + ob2 * g * g;
    p -= ss * mv / (sqrtf(vv) + eps_bc2);
    m = mv;
    v = vv;
}

// Ultra-fast 2x2-quad-per-thread (4px/t) pixel-parallel backward!
// - 64 threads (2 warps) per 16x16 tile -> 4x fewer shuffles, 4x fewer atomics, 4x fewer smem reads!
// - Eliminates redundant lr/lg/lb/la via direct accum_rec recurrence (saves 16 regs/thread!).
// - 16-float (64-byte cache-line aligned) dL_dgrad eliminates sector straddling!
// - power >= -5.542f skips __expf outside the 1/255 ellipse!
// - Warp-level warp_max_lc skips finished rounds and splats!
__global__ void __launch_bounds__(64)
ftgs_render_bwd_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const uint32_t* __restrict__ max_contrib,
    const float* __restrict__ dL_dpixels_hwc,
    const uint8_t* __restrict__ out_clamped_mask,
    float* __restrict__ dL_dgrad
) {
    constexpr int ROUND_SZ = 64;
    const uint32_t hblocks = (W + FTGS_BX - 1) / FTGS_BX;
    const uint32_t tile_id = blockIdx.y * hblocks + blockIdx.x;
    const uint2 range = ranges[tile_id];
    const int mc = int(max_contrib[tile_id]);
    const int num_splats = min(int(range.y - range.x), mc);
    if (num_splats <= 0) return;

    const int rounds = (num_splats + ROUND_SZ - 1) / ROUND_SZ;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int px_a[4], py_a[4];
    bool ins[4];
    float T[4];
    int lc[4];
    float gpr[4], gpg[4], gpb[4];
    float ar[4], ag[4], ab[4];
    int warp_max_lc = 0;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int lx = (lane & 7) * 2 + (p & 1);
        int ly = warp * 8 + (lane >> 3) * 2 + (p >> 1);
        int gx = blockIdx.x * FTGS_BX + lx;
        int gy = blockIdx.y * FTGS_BY + ly;
        px_a[p] = gx;
        py_a[p] = gy;
        bool in = (gx < W && gy < H);
        ins[p] = in;
        uint32_t pix_id = gy * W + gx;
        T[p] = in ? final_Ts[pix_id] : 0.f;
        lc[p] = in ? int(n_contrib[pix_id]) : 0;
        if (lc[p] > warp_max_lc) warp_max_lc = lc[p];
        if (in) {
            uint8_t cm = out_clamped_mask[pix_id];
            int p3 = pix_id * 3;
            gpr[p] = (cm & 1) ? 0.f : dL_dpixels_hwc[p3 + 0];
            gpg[p] = (cm & 2) ? 0.f : dL_dpixels_hwc[p3 + 1];
            gpb[p] = (cm & 4) ? 0.f : dL_dpixels_hwc[p3 + 2];
        } else {
            gpr[p] = gpg[p] = gpb[p] = 0.f;
        }
        ar[p] = ag[p] = ab[p] = 0.f;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        warp_max_lc = max(warp_max_lc, __shfl_xor_sync(0xffffffff, warp_max_lc, off));
    }

    __shared__ int collected_id[ROUND_SZ];
    __shared__ float2 collected_xy[ROUND_SZ];
    __shared__ float4 collected_co[ROUND_SZ];
    __shared__ float3 collected_rgb[ROUND_SZ];

    const float ddelx_dx = 0.5f * float(W);
    const float ddely_dy = 0.5f * float(H);
    int toDo = num_splats;
    uint32_t contributor = uint32_t(num_splats);
    const uint32_t end_idx = range.x + uint32_t(num_splats);

    for (int i = 0; i < rounds; ++i, toDo -= ROUND_SZ) {
        __syncthreads();
        int progress = i * ROUND_SZ + tid;
        if (progress < num_splats) {
            int coll_id = point_list[end_idx - 1 - progress];
            collected_id[tid] = coll_id;
            collected_xy[tid] = points_xy[coll_id];
            collected_co[tid] = conic_opacity[coll_id];
            int c3 = coll_id * 3;
            collected_rgb[tid] = make_float3(colors[c3 + 0], colors[c3 + 1], colors[c3 + 2]);
        }
        __syncthreads();

        int lim = min(ROUND_SZ, toDo);
        if (int(contributor) - lim >= warp_max_lc) {
            contributor -= uint32_t(lim);
            continue;
        }

        for (int j = 0; j < lim; ++j) {
            --contributor;
            if (int(contributor) >= warp_max_lc) continue;

            float2 xy = collected_xy[j];
            float4 co = collected_co[j];
            float3 col = collected_rgb[j];

            float dcr = 0.f, dcg = 0.f, dcb = 0.f;
            float dmx = 0.f, dmy = 0.f;
            float dcx = 0.f, dcy = 0.f, dcw = 0.f;
            float dop = 0.f;
            bool has_pos = false;
            bool has_geo = false;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (ins[p] && int(contributor) < lc[p]) {
                    float dx = xy.x - float(px_a[p]);
                    float dy = xy.y - float(py_a[p]);
                    float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                    if (power <= 0.f && power >= -5.542f) {
                        float G = __expf(power);
                        float raw_alpha = co.w * G;
                        float alpha = fminf(0.99f, raw_alpha);
                        if (alpha >= (1.0f / 255.0f)) {
                            has_pos = true;
                            T[p] *= __frcp_rn(1.0f - alpha);
                            float dch = alpha * T[p];
                            dcr += dch * gpr[p];
                            dcg += dch * gpg[p];
                            dcb += dch * gpb[p];

                            if (raw_alpha <= 0.99f) {
                                has_geo = true;
                                float dL_dalpha = ((col.x - ar[p]) * gpr[p] + (col.y - ag[p]) * gpg[p] + (col.z - ab[p]) * gpb[p]) * T[p];
                                float dL_dG = co.w * dL_dalpha;
                                float gdx = G * dx;
                                float gdy = G * dy;
                                dmx += dL_dG * (-gdx * co.x - gdy * co.y) * ddelx_dx;
                                dmy += dL_dG * (-gdy * co.z - gdx * co.y) * ddely_dy;
                                dcx += -0.5f * gdx * dx * dL_dG;
                                dcy += -0.5f * gdx * dy * dL_dG;
                                dcw += -0.5f * gdy * dy * dL_dG;
                                dop += G * dL_dalpha;
                            }
                            float oma = 1.0f - alpha;
                            ar[p] = alpha * col.x + oma * ar[p];
                            ag[p] = alpha * col.y + oma * ag[p];
                            ab[p] = alpha * col.z + oma * ab[p];
                        }
                    }
                }
            }

            unsigned int mask = __ballot_sync(0xffffffff, has_pos);
            if (mask != 0) {
                int global_id = collected_id[j];
                float* gd = dL_dgrad + size_t(global_id) * 16;
                unsigned int gmask = __ballot_sync(0xffffffff, has_geo);
                if ((mask & (mask - 1)) == 0) {
                    if (has_pos) {
                        atomicAdd(&gd[6], dcr);
                        atomicAdd(&gd[7], dcg);
                        atomicAdd(&gd[8], dcb);
                        if (has_geo) {
                            atomicAdd(&gd[0], dmx);
                            atomicAdd(&gd[1], dmy);
                            atomicAdd(&gd[2], dcx);
                            atomicAdd(&gd[3], dcy);
                            atomicAdd(&gd[4], dcw);
                            atomicAdd(&gd[5], dop);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dcr += __shfl_down_sync(0xffffffff, dcr, off);
                        dcg += __shfl_down_sync(0xffffffff, dcg, off);
                        dcb += __shfl_down_sync(0xffffffff, dcb, off);
                    }
                    if (gmask != 0) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            dmx += __shfl_down_sync(0xffffffff, dmx, off);
                            dmy += __shfl_down_sync(0xffffffff, dmy, off);
                            dcx += __shfl_down_sync(0xffffffff, dcx, off);
                            dcy += __shfl_down_sync(0xffffffff, dcy, off);
                            dcw += __shfl_down_sync(0xffffffff, dcw, off);
                            dop += __shfl_down_sync(0xffffffff, dop, off);
                        }
                    }
                    if (lane == 0) {
                        atomicAdd(&gd[6], dcr);
                        atomicAdd(&gd[7], dcg);
                        atomicAdd(&gd[8], dcb);
                        if (gmask != 0) {
                            atomicAdd(&gd[0], dmx);
                            atomicAdd(&gd[1], dmy);
                            atomicAdd(&gd[2], dcx);
                            atomicAdd(&gd[3], dcy);
                            atomicAdd(&gd[4], dcw);
                            atomicAdd(&gd[5], dop);
                        }
                    }
                }
            }
        }
    }
}

// Fully fused backward preprocess + optional in-place Adam!
// When FUSE_ADAM=true, updates params/m/v directly in registers — ZERO DRAM round-trip for g_means..g_sh!
template<bool FUSE_ADAM>
__global__ void ftgs_preprocess_bwd_fused_kernel(
    int P, int D, int M,
    float t_val, float max_dur_div6, bool inf_dur,
    float reg_op_coeff, float reg_sc_coeff, float reg_gt_coeff,
    bool update_reloc, bool write_inactive_sh_zero,
    float* __restrict__ means,
    float* __restrict__ vel,
    float* __restrict__ times,
    float* __restrict__ durations,
    float* __restrict__ gates_raw,
    float* __restrict__ opac_raw,
    float* __restrict__ scales_raw,
    float* __restrict__ quats_raw,
    float* __restrict__ dc,
    float* __restrict__ shs,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const uint8_t* __restrict__ clamped_rgb,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float3 campos,
    float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    const float* __restrict__ dL_dgrad,
    float* __restrict__ g_means,
    float* __restrict__ g_vel,
    float* __restrict__ g_times,
    float* __restrict__ g_durations,
    float* __restrict__ g_gates,
    float* __restrict__ g_opac,
    float* __restrict__ g_scales,
    float* __restrict__ g_quats,
    float* __restrict__ g_dc,
    float* __restrict__ g_sh,
    float* __restrict__ reloc_grad2d,
    float* __restrict__ reloc_count,
    FusedAdamState adam
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    int i3 = idx * 3;
    int i4 = idx * 4;
    float ti = times[idx];
    float dt = t_val - ti;

    float gr = gates_raw[idx];
    float gate = 1.0f / (1.0f + expf(-20.0f * gr));
    float dr = durations[idx];
    float sig_d = 1.0f / (1.0f + expf(-dr));
    float tscale = inf_dur ? expf(dr) : (max_dur_div6 * sig_d);
    float u = dt / tscale;
    float e = expf(-0.5f * u * u);
    float top = gate + (1.0f - gate) * e;
    float op_r = opac_raw[idx];
    float op = 1.0f / (1.0f + expf(-op_r));

    float sr0 = scales_raw[i3 + 0], sr1 = scales_raw[i3 + 1], sr2 = scales_raw[i3 + 2];
    float sx = expf(sr0), sy = expf(sr1), sz = expf(sr2);

    if (radii[idx] <= 0) {
        float gg = (-reg_gt_coeff) * 20.0f * gate * (1.0f - gate);
        float go = (reg_op_coeff * top) * op * (1.0f - op);
        float gs0 = reg_sc_coeff * sx, gs1 = reg_sc_coeff * sy, gs2 = reg_sc_coeff * sz;
        if constexpr (FUSE_ADAM) {
            float b1 = adam.b1, b2 = adam.b2, ob1 = adam.ob1, ob2 = adam.ob2, ep = adam.eps_bc2;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                adam_update_1(means[i3+k], 0.f, adam.m_means[i3+k], adam.v_means[i3+k], b1, b2, ob1, ob2, adam.ss_means, ep);
                adam_update_1(vel[i3+k],   0.f, adam.m_vel[i3+k],   adam.v_vel[i3+k],   b1, b2, ob1, ob2, adam.ss_vel,   ep);
                adam_update_1(dc[i3+k],    0.f, adam.m_dc[i3+k],    adam.v_dc[i3+k],    b1, b2, ob1, ob2, adam.ss_dc,    ep);
            }
            adam_update_1(times[idx],     0.f, adam.m_times[idx], adam.v_times[idx], b1, b2, ob1, ob2, adam.ss_times, ep);
            adam_update_1(durations[idx], 0.f, adam.m_dur[idx],   adam.v_dur[idx],   b1, b2, ob1, ob2, adam.ss_dur,   ep);
            adam_update_1(gates_raw[idx], gg,  adam.m_gates[idx], adam.v_gates[idx], b1, b2, ob1, ob2, adam.ss_gates, ep);
            adam_update_1(opac_raw[idx],  go,  adam.m_opac[idx],  adam.v_opac[idx],  b1, b2, ob1, ob2, adam.ss_opac,  ep);
            adam_update_1(scales_raw[i3+0], gs0, adam.m_scales[i3+0], adam.v_scales[i3+0], b1, b2, ob1, ob2, adam.ss_scales, ep);
            adam_update_1(scales_raw[i3+1], gs1, adam.m_scales[i3+1], adam.v_scales[i3+1], b1, b2, ob1, ob2, adam.ss_scales, ep);
            adam_update_1(scales_raw[i3+2], gs2, adam.m_scales[i3+2], adam.v_scales[i3+2], b1, b2, ob1, ob2, adam.ss_scales, ep);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                adam_update_1(quats_raw[i4+k], 0.f, adam.m_quats[i4+k], adam.v_quats[i4+k], b1, b2, ob1, ob2, adam.ss_quats, ep);
            }
        } else {
            g_means[i3+0]=0.f; g_means[i3+1]=0.f; g_means[i3+2]=0.f;
            g_vel[i3+0]=0.f;   g_vel[i3+1]=0.f;   g_vel[i3+2]=0.f;
            g_times[idx]=0.f;  g_durations[idx]=0.f;
            g_gates[idx]=gg;   g_opac[idx]=go;
            g_scales[i3+0]=gs0; g_scales[i3+1]=gs1; g_scales[i3+2]=gs2;
            g_quats[i4+0]=0.f; g_quats[i4+1]=0.f; g_quats[i4+2]=0.f; g_quats[i4+3]=0.f;
            g_dc[i3+0]=0.f;    g_dc[i3+1]=0.f;    g_dc[i3+2]=0.f;
            if (write_inactive_sh_zero && D > 0) {
                int active_m = ((D + 1) * (D + 1) - 1) * 3;
                float* gsh = g_sh + size_t(idx) * M * 3;
                for (int k = 0; k < active_m; ++k) gsh[k] = 0.f;
            }
        }
        return;
    }

    const float* gd = dL_dgrad + size_t(idx) * 16;
    float2 g2d = make_float2(gd[0], gd[1]);
    float3 dcon = make_float3(gd[2], gd[3], gd[4]);
    float go_t = gd[5];
    float3 dcol_in = make_float3(gd[6], gd[7], gd[8]);

    float3 mean = make_float3(means[i3+0] + dt * vel[i3+0], means[i3+1] + dt * vel[i3+1], means[i3+2] + dt * vel[i3+2]);
    if (update_reloc) {
        reloc_grad2d[idx] += sqrtf(g2d.x * g2d.x + g2d.y * g2d.y);
        reloc_count[idx] += 1.0f;
    }

    const float* c3d = cov3Ds + idx * 6;
    float3 t = transformPoint4x3(mean, viewmatrix);
    const float limx = 1.3f * tan_fovx, limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z, tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;
    float xg_mul = (txtz < -limx || txtz > limx) ? 0.f : 1.f;
    float yg_mul = (tytz < -limy || tytz > limy) ? 0.f : 1.f;

    Mat3 J = Mat3::zero();
    float tz = 1.0f / t.z, tz2 = tz * tz, tz3 = tz2 * tz;
    J.c[0][0] = focal_x * tz; J.c[0][2] = -(focal_x * t.x) * tz2;
    J.c[1][1] = focal_y * tz; J.c[1][2] = -(focal_y * t.y) * tz2;

    Mat3 W;
    W.c[0][0]=viewmatrix[0]; W.c[0][1]=viewmatrix[4]; W.c[0][2]=viewmatrix[8];
    W.c[1][0]=viewmatrix[1]; W.c[1][1]=viewmatrix[5]; W.c[1][2]=viewmatrix[9];
    W.c[2][0]=viewmatrix[2]; W.c[2][1]=viewmatrix[6]; W.c[2][2]=viewmatrix[10];

    Mat3 Vrk;
    Vrk.c[0][0]=c3d[0]; Vrk.c[0][1]=c3d[1]; Vrk.c[0][2]=c3d[2];
    Vrk.c[1][0]=c3d[1]; Vrk.c[1][1]=c3d[3]; Vrk.c[1][2]=c3d[4];
    Vrk.c[2][0]=c3d[2]; Vrk.c[2][1]=c3d[4]; Vrk.c[2][2]=c3d[5];

    Mat3 T = mul(W, J);
    Mat3 cov2D = mul(mul(T.transpose(), Vrk.transpose()), T);
    float a = cov2D.c[0][0] + 0.3f, b = cov2D.c[0][1], c = cov2D.c[1][1] + 0.3f;
    float denom = a * c - b * b;
    float denom2inv = 1.0f / ((denom * denom) + 1e-7f);

    float dL_da = denom2inv * (-c*c*dcon.x + 2.f*b*c*dcon.y + (denom - a*c)*dcon.z);
    float dL_dc = denom2inv * (-a*a*dcon.z + 2.f*a*b*dcon.y + (denom - a*c)*dcon.x);
    float dL_db = denom2inv * 2.f * (b*c*dcon.x - (denom + 2.f*b*b)*dcon.y + a*b*dcon.z);

    float dc3[6];
    dc3[0] = T.c[0][0]*T.c[0][0]*dL_da + T.c[0][0]*T.c[1][0]*dL_db + T.c[1][0]*T.c[1][0]*dL_dc;
    dc3[3] = T.c[0][1]*T.c[0][1]*dL_da + T.c[0][1]*T.c[1][1]*dL_db + T.c[1][1]*T.c[1][1]*dL_dc;
    dc3[5] = T.c[0][2]*T.c[0][2]*dL_da + T.c[0][2]*T.c[1][2]*dL_db + T.c[1][2]*T.c[1][2]*dL_dc;
    dc3[1] = 2.f*T.c[0][0]*T.c[0][1]*dL_da + (T.c[0][0]*T.c[1][1]+T.c[0][1]*T.c[1][0])*dL_db + 2.f*T.c[1][0]*T.c[1][1]*dL_dc;
    dc3[2] = 2.f*T.c[0][0]*T.c[0][2]*dL_da + (T.c[0][0]*T.c[1][2]+T.c[0][2]*T.c[1][0])*dL_db + 2.f*T.c[1][0]*T.c[1][2]*dL_dc;
    dc3[4] = 2.f*T.c[0][2]*T.c[0][1]*dL_da + (T.c[0][1]*T.c[1][2]+T.c[0][2]*T.c[1][1])*dL_db + 2.f*T.c[1][1]*T.c[1][2]*dL_dc;

    float v0=T.c[0][0]*Vrk.c[0][0]+T.c[0][1]*Vrk.c[0][1]+T.c[0][2]*Vrk.c[0][2];
    float v1=T.c[0][0]*Vrk.c[1][0]+T.c[0][1]*Vrk.c[1][1]+T.c[0][2]*Vrk.c[1][2];
    float v2=T.c[0][0]*Vrk.c[2][0]+T.c[0][1]*Vrk.c[2][1]+T.c[0][2]*Vrk.c[2][2];
    float w0=T.c[1][0]*Vrk.c[0][0]+T.c[1][1]*Vrk.c[0][1]+T.c[1][2]*Vrk.c[0][2];
    float w1=T.c[1][0]*Vrk.c[1][0]+T.c[1][1]*Vrk.c[1][1]+T.c[1][2]*Vrk.c[1][2];
    float w2=T.c[1][0]*Vrk.c[2][0]+T.c[1][1]*Vrk.c[2][1]+T.c[1][2]*Vrk.c[2][2];

    float dT00=2.f*v0*dL_da+w0*dL_db, dT01=2.f*v1*dL_da+w1*dL_db, dT02=2.f*v2*dL_da+w2*dL_db;
    float dT10=2.f*w0*dL_dc+v0*dL_db, dT11=2.f*w1*dL_dc+v1*dL_db, dT12=2.f*w2*dL_dc+v2*dL_db;
    float dJ00=W.c[0][0]*dT00+W.c[0][1]*dT01+W.c[0][2]*dT02;
    float dJ02=W.c[2][0]*dT00+W.c[2][1]*dT01+W.c[2][2]*dT02;
    float dJ11=W.c[1][0]*dT10+W.c[1][1]*dT11+W.c[1][2]*dT12;
    float dJ12=W.c[2][0]*dT10+W.c[2][1]*dT11+W.c[2][2]*dT12;

    float3 dL_dmean_t = transformVec4x3Transpose(make_float3(
        xg_mul * -focal_x * tz2 * dJ02,
        yg_mul * -focal_y * tz2 * dJ12,
        -focal_x * tz2 * dJ00 - focal_y * tz2 * dJ11 + (2.f*focal_x*t.x)*tz3*dJ02 + (2.f*focal_y*t.y)*tz3*dJ12
    ), viewmatrix);

    float4 m_hom = transformPoint4x4(mean, projmatrix);
    float m_w = 1.0f / (m_hom.w + 1e-7f);
    float mul1 = (projmatrix[0]*mean.x + projmatrix[4]*mean.y + projmatrix[8]*mean.z + projmatrix[12]) * m_w * m_w;
    float mul2 = (projmatrix[1]*mean.x + projmatrix[5]*mean.y + projmatrix[9]*mean.z + projmatrix[13]) * m_w * m_w;
    dL_dmean_t.x += (projmatrix[0]*m_w - projmatrix[3]*mul1)*g2d.x + (projmatrix[1]*m_w - projmatrix[3]*mul2)*g2d.y;
    dL_dmean_t.y += (projmatrix[4]*m_w - projmatrix[7]*mul1)*g2d.x + (projmatrix[5]*m_w - projmatrix[7]*mul2)*g2d.y;
    dL_dmean_t.z += (projmatrix[8]*m_w - projmatrix[11]*mul1)*g2d.x + (projmatrix[9]*m_w - projmatrix[11]*mul2)*g2d.y;

    uint8_t cm = clamped_rgb[idx];
    float3 dRGB = make_float3((cm & 1) ? 0.f : dcol_in.x, (cm & 2) ? 0.f : dcol_in.y, (cm & 4) ? 0.f : dcol_in.z);
    float gdc0 = SH_C0 * dRGB.x, gdc1 = SH_C0 * dRGB.y, gdc2 = SH_C0 * dRGB.z;

    if (D > 0) {
        float dir_x = mean.x - campos.x, dir_y = mean.y - campos.y, dir_z = mean.z - campos.z;
        float sum2 = dir_x*dir_x + dir_y*dir_y + dir_z*dir_z;
        float inv_len = rsqrtf(sum2);
        float x = dir_x * inv_len, y = dir_y * inv_len, z = dir_z * inv_len;
        size_t sh_base = size_t(idx) * M * 3;
        float* sh = shs + sh_base;
        float* msh = FUSE_ADAM ? (adam.m_sh + sh_base) : nullptr;
        float* vsh = FUSE_ADAM ? (adam.v_sh + sh_base) : nullptr;
        float* gsh = FUSE_ADAM ? nullptr : (g_sh + sh_base);
        float ab1=adam.b1, ab2=adam.b2, aob1=adam.ob1, aob2=adam.ob2, ass=adam.ss_sh, aep=adam.eps_bc2;
        auto upd_sh = [&](int k, float bk) {
            if constexpr (FUSE_ADAM) {
                adam_update_1(sh[k*3+0], bk*dRGB.x, msh[k*3+0], vsh[k*3+0], ab1, ab2, aob1, aob2, ass, aep);
                adam_update_1(sh[k*3+1], bk*dRGB.y, msh[k*3+1], vsh[k*3+1], ab1, ab2, aob1, aob2, ass, aep);
                adam_update_1(sh[k*3+2], bk*dRGB.z, msh[k*3+2], vsh[k*3+2], ab1, ab2, aob1, aob2, ass, aep);
            } else {
                gsh[k*3+0] = bk * dRGB.x; gsh[k*3+1] = bk * dRGB.y; gsh[k*3+2] = bk * dRGB.z;
            }
        };

        float dxr = -SH_C1*sh[6], dxg = -SH_C1*sh[7], dxb = -SH_C1*sh[8];
        float dyr = -SH_C1*sh[0], dyg = -SH_C1*sh[1], dyb = -SH_C1*sh[2];
        float dzr =  SH_C1*sh[3], dzg =  SH_C1*sh[4], dzb =  SH_C1*sh[5];
        upd_sh(0, -SH_C1*y); upd_sh(1, SH_C1*z); upd_sh(2, -SH_C1*x);

        if (D > 1) {
            float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
            float f0=SH_C2[0]*y, f1=SH_C2[2]*(-2.f*x), f2=SH_C2[3]*z, f3=SH_C2[4]*(2.f*x);
            dxr += f0*sh[9]+f1*sh[15]+f2*sh[18]+f3*sh[21];
            dxg += f0*sh[10]+f1*sh[16]+f2*sh[19]+f3*sh[22];
            dxb += f0*sh[11]+f1*sh[17]+f2*sh[20]+f3*sh[23];
            f0=SH_C2[0]*x; f1=SH_C2[1]*z; f2=SH_C2[2]*(-2.f*y); f3=SH_C2[4]*(-2.f*y);
            dyr += f0*sh[9]+f1*sh[12]+f2*sh[15]+f3*sh[21];
            dyg += f0*sh[10]+f1*sh[13]+f2*sh[16]+f3*sh[22];
            dyb += f0*sh[11]+f1*sh[14]+f2*sh[17]+f3*sh[23];
            f0=SH_C2[1]*y; f1=SH_C2[2]*(4.f*z); f2=SH_C2[3]*x;
            dzr += f0*sh[12]+f1*sh[15]+f2*sh[18];
            dzg += f0*sh[13]+f1*sh[16]+f2*sh[19];
            dzb += f0*sh[14]+f1*sh[17]+f2*sh[20];
            upd_sh(3, SH_C2[0]*xy); upd_sh(4, SH_C2[1]*yz); upd_sh(5, SH_C2[2]*(2.f*zz-xx-yy));
            upd_sh(6, SH_C2[3]*xz); upd_sh(7, SH_C2[4]*(xx-yy));

            if (D > 2) {
                float g0=SH_C3[0]*6.f*xy, g1=SH_C3[1]*yz, g2=SH_C3[2]*(-2.f*xy), g3=SH_C3[3]*(-6.f*xz);
                float g4=SH_C3[4]*(-3.f*xx+4.f*zz-yy), g5=SH_C3[5]*(2.f*xz), g6=SH_C3[6]*3.f*(xx-yy);
                dxr += g0*sh[24]+g1*sh[27]+g2*sh[30]+g3*sh[33]+g4*sh[36]+g5*sh[39]+g6*sh[42];
                dxg += g0*sh[25]+g1*sh[28]+g2*sh[31]+g3*sh[34]+g4*sh[37]+g5*sh[40]+g6*sh[43];
                dxb += g0*sh[26]+g1*sh[29]+g2*sh[32]+g3*sh[35]+g4*sh[38]+g5*sh[41]+g6*sh[44];

                g0=SH_C3[0]*3.f*(xx-yy); g1=SH_C3[1]*xz; g2=SH_C3[2]*(-3.f*yy+4.f*zz-xx);
                g3=SH_C3[3]*(-6.f*yz); g4=SH_C3[4]*(-2.f*xy); g5=SH_C3[5]*(-2.f*yz); g6=SH_C3[6]*(-6.f*xy);
                dyr += g0*sh[24]+g1*sh[27]+g2*sh[30]+g3*sh[33]+g4*sh[36]+g5*sh[39]+g6*sh[42];
                dyg += g0*sh[25]+g1*sh[28]+g2*sh[31]+g3*sh[34]+g4*sh[37]+g5*sh[40]+g6*sh[43];
                dyb += g0*sh[26]+g1*sh[29]+g2*sh[32]+g3*sh[35]+g4*sh[38]+g5*sh[41]+g6*sh[44];

                g0=SH_C3[1]*xy; g1=SH_C3[2]*8.f*yz; g2=SH_C3[3]*3.f*(2.f*zz-xx-yy);
                g3=SH_C3[4]*8.f*xz; g4=SH_C3[5]*(xx-yy);
                dzr += g0*sh[27]+g1*sh[30]+g2*sh[33]+g3*sh[36]+g4*sh[39];
                dzg += g0*sh[28]+g1*sh[31]+g2*sh[34]+g3*sh[37]+g4*sh[40];
                dzb += g0*sh[29]+g1*sh[32]+g2*sh[35]+g3*sh[38]+g4*sh[41];
                upd_sh(8, SH_C3[0]*y*(3.f*xx-yy)); upd_sh(9, SH_C3[1]*xy*z); upd_sh(10, SH_C3[2]*y*(4.f*zz-xx-yy));
                upd_sh(11, SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy)); upd_sh(12, SH_C3[4]*x*(4.f*zz-xx-yy));
                upd_sh(13, SH_C3[5]*z*(xx-yy)); upd_sh(14, SH_C3[6]*x*(xx-3.f*yy));
            }
        }

        float ddx = dxr*dRGB.x + dxg*dRGB.y + dxb*dRGB.z;
        float ddy = dyr*dRGB.x + dyg*dRGB.y + dyb*dRGB.z;
        float ddz = dzr*dRGB.x + dzg*dRGB.y + dzb*dRGB.z;
        float invsum32 = inv_len / sum2;
        dL_dmean_t.x += ((sum2 - dir_x*dir_x)*ddx - dir_y*dir_x*ddy - dir_z*dir_x*ddz) * invsum32;
        dL_dmean_t.y += (-dir_x*dir_y*ddx + (sum2 - dir_y*dir_y)*ddy - dir_z*dir_y*ddz) * invsum32;
        dL_dmean_t.z += (-dir_x*dir_z*ddx - dir_y*dir_z*ddy + (sum2 - dir_z*dir_z)*ddz) * invsum32;
    }

    // 4. Cov3D backward
    float q0=quats_raw[i4+0], q1=quats_raw[i4+1], q2=quats_raw[i4+2], q3=quats_raw[i4+3];
    float qnorm2 = q0*q0 + q1*q1 + q2*q2 + q3*q3;
    float qnorm = sqrtf(qnorm2);
    float iq = 1.0f / fmaxf(qnorm, 1e-12f);
    float qr=q0*iq, qx=q1*iq, qy=q2*iq, qz=q3*iq;

    Mat3 R;
    R.c[0][0]=1.f-2.f*(qy*qy+qz*qz); R.c[0][1]=2.f*(qx*qy-qr*qz);     R.c[0][2]=2.f*(qx*qz+qr*qy);
    R.c[1][0]=2.f*(qx*qy+qr*qz);     R.c[1][1]=1.f-2.f*(qx*qx+qz*qz); R.c[1][2]=2.f*(qy*qz-qr*qx);
    R.c[2][0]=2.f*(qx*qz-qr*qy);     R.c[2][1]=2.f*(qy*qz+qr*qx);     R.c[2][2]=1.f-2.f*(qx*qx+qy*qy);

    Mat3 S = Mat3::zero();
    S.c[0][0]=sx; S.c[1][1]=sy; S.c[2][2]=sz;
    Mat3 Mmat = mul(S, R);
    Mat3 dSig;
    dSig.c[0][0]=dc3[0];     dSig.c[0][1]=0.5f*dc3[1]; dSig.c[0][2]=0.5f*dc3[2];
    dSig.c[1][0]=0.5f*dc3[1]; dSig.c[1][1]=dc3[3];     dSig.c[1][2]=0.5f*dc3[4];
    dSig.c[2][0]=0.5f*dc3[2]; dSig.c[2][1]=0.5f*dc3[4]; dSig.c[2][2]=dc3[5];
    Mat3 dM = mul(Mmat, dSig);
    #pragma unroll
    for (int col=0; col<3; ++col)
        #pragma unroll
        for (int row=0; row<3; ++row) dM.c[col][row] *= 2.0f;

    Mat3 Rt = R.transpose();
    Mat3 dMt = dM.transpose();
    float gsx = Rt.c[0][0]*dMt.c[0][0]+Rt.c[0][1]*dMt.c[0][1]+Rt.c[0][2]*dMt.c[0][2];
    float gsy = Rt.c[1][0]*dMt.c[1][0]+Rt.c[1][1]*dMt.c[1][1]+Rt.c[1][2]*dMt.c[1][2];
    float gsz = Rt.c[2][0]*dMt.c[2][0]+Rt.c[2][1]*dMt.c[2][1]+Rt.c[2][2]*dMt.c[2][2];
    #pragma unroll
    for (int k=0; k<3; ++k) { dMt.c[0][k]*=sx; dMt.c[1][k]*=sy; dMt.c[2][k]*=sz; }

    float gqr = 2.f*qz*(dMt.c[0][1]-dMt.c[1][0])+2.f*qy*(dMt.c[2][0]-dMt.c[0][2])+2.f*qx*(dMt.c[1][2]-dMt.c[2][1]);
    float gqx = 2.f*qy*(dMt.c[1][0]+dMt.c[0][1])+2.f*qz*(dMt.c[2][0]+dMt.c[0][2])+2.f*qr*(dMt.c[1][2]-dMt.c[2][1])-4.f*qx*(dMt.c[2][2]+dMt.c[1][1]);
    float gqy = 2.f*qx*(dMt.c[1][0]+dMt.c[0][1])+2.f*qr*(dMt.c[2][0]-dMt.c[0][2])+2.f*qz*(dMt.c[1][2]+dMt.c[2][1])-4.f*qy*(dMt.c[2][2]+dMt.c[0][0]);
    float gqz = 2.f*qr*(dMt.c[0][1]-dMt.c[1][0])+2.f*qx*(dMt.c[2][0]+dMt.c[0][2])+2.f*qy*(dMt.c[1][2]+dMt.c[2][1])-4.f*qz*(dMt.c[1][1]+dMt.c[0][0]);

    float gv0=dL_dmean_t.x*dt, gv1=dL_dmean_t.y*dt, gv2=dL_dmean_t.z*dt;
    float g_t_from_means = -(dL_dmean_t.x*vel[i3+0]+dL_dmean_t.y*vel[i3+1]+dL_dmean_t.z*vel[i3+2]);
    float g_op_out = (go_t*top + reg_op_coeff*top) * op * (1.0f - op);
    float g_top = go_t * op;
    float g_gt_out = (g_top*(1.0f-e) - reg_gt_coeff) * 20.0f * gate * (1.0f - gate);
    float g_u = g_top * (1.0f - gate) * e * (-u);
    float g_tm_out = g_t_from_means - g_u / tscale;
    float g_tscale = g_u * (-dt / (tscale * tscale));
    float g_dr_out = inf_dur ? (g_tscale * tscale) : (g_tscale * max_dur_div6 * sig_d * (1.0f - sig_d));
    float gsc0=(gsx+reg_sc_coeff)*sx, gsc1=(gsy+reg_sc_coeff)*sy, gsc2=(gsz+reg_sc_coeff)*sz;
    float gqo0, gqo1, gqo2, gqo3;
    if (qnorm < 1e-12f) {
        gqo0=gqr*iq; gqo1=gqx*iq; gqo2=gqy*iq; gqo3=gqz*iq;
    } else {
        float dot = (q0*gqr + q1*gqx + q2*gqy + q3*gqz) / qnorm2;
        gqo0=(gqr-q0*dot)*iq; gqo1=(gqx-q1*dot)*iq; gqo2=(gqy-q2*dot)*iq; gqo3=(gqz-q3*dot)*iq;
    }

    if constexpr (FUSE_ADAM) {
        float b1=adam.b1, b2=adam.b2, ob1=adam.ob1, ob2=adam.ob2, ep=adam.eps_bc2;
        adam_update_1(means[i3+0], dL_dmean_t.x, adam.m_means[i3+0], adam.v_means[i3+0], b1, b2, ob1, ob2, adam.ss_means, ep);
        adam_update_1(means[i3+1], dL_dmean_t.y, adam.m_means[i3+1], adam.v_means[i3+1], b1, b2, ob1, ob2, adam.ss_means, ep);
        adam_update_1(means[i3+2], dL_dmean_t.z, adam.m_means[i3+2], adam.v_means[i3+2], b1, b2, ob1, ob2, adam.ss_means, ep);
        adam_update_1(vel[i3+0], gv0, adam.m_vel[i3+0], adam.v_vel[i3+0], b1, b2, ob1, ob2, adam.ss_vel, ep);
        adam_update_1(vel[i3+1], gv1, adam.m_vel[i3+1], adam.v_vel[i3+1], b1, b2, ob1, ob2, adam.ss_vel, ep);
        adam_update_1(vel[i3+2], gv2, adam.m_vel[i3+2], adam.v_vel[i3+2], b1, b2, ob1, ob2, adam.ss_vel, ep);
        adam_update_1(times[idx], g_tm_out, adam.m_times[idx], adam.v_times[idx], b1, b2, ob1, ob2, adam.ss_times, ep);
        adam_update_1(durations[idx], g_dr_out, adam.m_dur[idx], adam.v_dur[idx], b1, b2, ob1, ob2, adam.ss_dur, ep);
        adam_update_1(gates_raw[idx], g_gt_out, adam.m_gates[idx], adam.v_gates[idx], b1, b2, ob1, ob2, adam.ss_gates, ep);
        adam_update_1(opac_raw[idx], g_op_out, adam.m_opac[idx], adam.v_opac[idx], b1, b2, ob1, ob2, adam.ss_opac, ep);
        adam_update_1(scales_raw[i3+0], gsc0, adam.m_scales[i3+0], adam.v_scales[i3+0], b1, b2, ob1, ob2, adam.ss_scales, ep);
        adam_update_1(scales_raw[i3+1], gsc1, adam.m_scales[i3+1], adam.v_scales[i3+1], b1, b2, ob1, ob2, adam.ss_scales, ep);
        adam_update_1(scales_raw[i3+2], gsc2, adam.m_scales[i3+2], adam.v_scales[i3+2], b1, b2, ob1, ob2, adam.ss_scales, ep);
        adam_update_1(quats_raw[i4+0], gqo0, adam.m_quats[i4+0], adam.v_quats[i4+0], b1, b2, ob1, ob2, adam.ss_quats, ep);
        adam_update_1(quats_raw[i4+1], gqo1, adam.m_quats[i4+1], adam.v_quats[i4+1], b1, b2, ob1, ob2, adam.ss_quats, ep);
        adam_update_1(quats_raw[i4+2], gqo2, adam.m_quats[i4+2], adam.v_quats[i4+2], b1, b2, ob1, ob2, adam.ss_quats, ep);
        adam_update_1(quats_raw[i4+3], gqo3, adam.m_quats[i4+3], adam.v_quats[i4+3], b1, b2, ob1, ob2, adam.ss_quats, ep);
        adam_update_1(dc[i3+0], gdc0, adam.m_dc[i3+0], adam.v_dc[i3+0], b1, b2, ob1, ob2, adam.ss_dc, ep);
        adam_update_1(dc[i3+1], gdc1, adam.m_dc[i3+1], adam.v_dc[i3+1], b1, b2, ob1, ob2, adam.ss_dc, ep);
        adam_update_1(dc[i3+2], gdc2, adam.m_dc[i3+2], adam.v_dc[i3+2], b1, b2, ob1, ob2, adam.ss_dc, ep);
    } else {
        g_means[i3+0]=dL_dmean_t.x; g_means[i3+1]=dL_dmean_t.y; g_means[i3+2]=dL_dmean_t.z;
        g_vel[i3+0]=gv0; g_vel[i3+1]=gv1; g_vel[i3+2]=gv2;
        g_times[idx]=g_tm_out; g_durations[idx]=g_dr_out;
        g_gates[idx]=g_gt_out; g_opac[idx]=g_op_out;
        g_scales[i3+0]=gsc0; g_scales[i3+1]=gsc1; g_scales[i3+2]=gsc2;
        g_quats[i4+0]=gqo0; g_quats[i4+1]=gqo1; g_quats[i4+2]=gqo2; g_quats[i4+3]=gqo3;
        g_dc[i3+0]=gdc0; g_dc[i3+1]=gdc1; g_dc[i3+2]=gdc2;
    }
}

extern "C" {

void ftgs_launch_backward(
    cudaStream_t stream,
    int P, int D, int M, int W, int H,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc, bool write_inactive_sh_zero,
    const uint2* ranges, const uint32_t* point_list,
    const float2* points_xy, const float4* conic_opacity, const float* rgb,
    const float* final_Ts, const uint32_t* n_contrib, const uint32_t* max_contrib,
    const float* dL_dpixels_hwc, const uint8_t* out_clamped_mask,
    float* dL_dgrad,
    float* means, float* vel, float* times, float* durations,
    float* gates_raw, float* opac_raw, float* scales_raw, float* quats_raw,
    float* dc, float* shs,
    const int* radii, const float* cov3Ds, const uint8_t* clamped_rgb,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    float tan_fovx, float tan_fovy,
    float* g_means, float* g_vel, float* g_times, float* g_durations,
    float* g_gates, float* g_opac, float* g_scales, float* g_quats,
    float* g_dc, float* g_sh,
    float* reloc_grad2d, float* reloc_count
) {
    dim3 grid((W + FTGS_BX - 1) / FTGS_BX, (H + FTGS_BY - 1) / FTGS_BY);
    ftgs_render_bwd_kernel<<<grid, 64, 0, stream>>>(
        ranges, point_list, W, H,
        points_xy, conic_opacity, rgb,
        final_Ts, n_contrib, max_contrib,
        dL_dpixels_hwc, out_clamped_mask, dL_dgrad
    );
    float focal_x = W / (2.0f * tan_fovx), focal_y = H / (2.0f * tan_fovy);
    bool inf_dur = !isfinite(max_duration);
    float md6 = inf_dur ? 0.f : (max_duration / 6.0f);
    FusedAdamState dummy{};
    ftgs_preprocess_bwd_fused_kernel<false><<<(P + 255) / 256, 256, 0, stream>>>(
        P, D, M, t_val, md6, inf_dur,
        w_reg_op / float(P), w_reg_sc / float(3 * P), w_gate / float(P),
        update_reloc, write_inactive_sh_zero,
        means, vel, times, durations, gates_raw, opac_raw, scales_raw, quats_raw,
        dc, shs, radii, cov3Ds, clamped_rgb,
        viewmatrix, projmatrix, make_float3(cx, cy, cz),
        focal_x, focal_y, tan_fovx, tan_fovy, dL_dgrad,
        g_means, g_vel, g_times, g_durations, g_gates, g_opac, g_scales, g_quats,
        g_dc, g_sh, reloc_grad2d, reloc_count, dummy
    );
}

void ftgs_launch_backward_fused_adam(
    cudaStream_t stream,
    int P, int D, int M, int W, int H,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc,
    const uint2* ranges, const uint32_t* point_list,
    const float2* points_xy, const float4* conic_opacity, const float* rgb,
    const float* final_Ts, const uint32_t* n_contrib, const uint32_t* max_contrib,
    const float* dL_dpixels_hwc, const uint8_t* out_clamped_mask,
    float* dL_dgrad,
    float* means, float* vel, float* times, float* durations,
    float* gates_raw, float* opac_raw, float* scales_raw, float* quats_raw,
    float* dc, float* shs,
    const int* radii, const float* cov3Ds, const uint8_t* clamped_rgb,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    float tan_fovx, float tan_fovy,
    float* reloc_grad2d, float* reloc_count,
    FusedAdamState adam
) {
    dim3 grid((W + FTGS_BX - 1) / FTGS_BX, (H + FTGS_BY - 1) / FTGS_BY);
    ftgs_render_bwd_kernel<<<grid, 64, 0, stream>>>(
        ranges, point_list, W, H,
        points_xy, conic_opacity, rgb,
        final_Ts, n_contrib, max_contrib,
        dL_dpixels_hwc, out_clamped_mask, dL_dgrad
    );
    float focal_x = W / (2.0f * tan_fovx), focal_y = H / (2.0f * tan_fovy);
    bool inf_dur = !isfinite(max_duration);
    float md6 = inf_dur ? 0.f : (max_duration / 6.0f);
    ftgs_preprocess_bwd_fused_kernel<true><<<(P + 255) / 256, 256, 0, stream>>>(
        P, D, M, t_val, md6, inf_dur,
        w_reg_op / float(P), w_reg_sc / float(3 * P), w_gate / float(P),
        update_reloc, false,
        means, vel, times, durations, gates_raw, opac_raw, scales_raw, quats_raw,
        dc, shs, radii, cov3Ds, clamped_rgb,
        viewmatrix, projmatrix, make_float3(cx, cy, cz),
        focal_x, focal_y, tan_fovx, tan_fovy, dL_dgrad,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, reloc_grad2d, reloc_count, adam
    );
}

} // extern "C"
