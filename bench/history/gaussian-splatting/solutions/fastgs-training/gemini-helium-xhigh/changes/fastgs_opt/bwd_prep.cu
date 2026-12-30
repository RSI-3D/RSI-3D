#include "rasterizer_internal.cuh"
using namespace fgs;
namespace {
template<int DEG, bool ACCUM, bool UPDATE_STATS>
__global__ void __launch_bounds__(256, 4)
fusedBackwardPreprocessRawSoACUDA(
    int P,
    const float* __restrict__ means3D,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ dc,
    const float* __restrict__ shs_soa,
    const uint8_t* __restrict__ clamped,
    const float* __restrict__ raw_scales,
    float scale_modifier,
    const float* __restrict__ raw_rotations,
    const float* __restrict__ raw_opacities,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float3* __restrict__ campos,
    float h_x, float h_y, float tan_fovx, float tan_fovy,
    const float4* __restrict__ dL_dmean2D,
    const float* __restrict__ dL_dconic3,
    const float* __restrict__ dL_dopacity,
    const float* __restrict__ dL_dcolors,
    const uint8_t* __restrict__ touched_flag,
    float* __restrict__ g_mean3D,
    float* __restrict__ g_dc,
    float* __restrict__ g_sh_soa,
    float* __restrict__ g_raw_opacity,
    float* __restrict__ g_raw_scale,
    float* __restrict__ g_raw_rot,
    float* __restrict__ max_radii2D,
    float* __restrict__ grad_accum,
    float* __restrict__ grad_accum_abs,
    float* __restrict__ denom)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    int r_val = radii[idx];
    if (r_val <= 0) return;

    if (!touched_flag[idx]) {
        if constexpr (UPDATE_STATS) {
            float rf = (float)r_val;
            if (rf > max_radii2D[idx]) max_radii2D[idx] = rf;
            denom[idx] += 1.0f;
        }
        return;
    }

    float4 dm2 = dL_dmean2D[idx];
    if constexpr (UPDATE_STATS) {
        float rf = (float)r_val;
        if (rf > max_radii2D[idx]) max_radii2D[idx] = rf;
        grad_accum[idx] += sqrtf(dm2.x * dm2.x + dm2.y * dm2.y);
        grad_accum_abs[idx] += sqrtf(dm2.z * dm2.z + dm2.w * dm2.w);
        denom[idx] += 1.0f;
    }

    float3 m = { means3D[3 * idx], means3D[3 * idx + 1], means3D[3 * idx + 2] };
    const float* c3 = cov3Ds + size_t(idx) * 6;
    float dc0 = dL_dconic3[3 * idx + 0];
    float dc1 = dL_dconic3[3 * idx + 1];
    float dc2 = dL_dconic3[3 * idx + 2];

    float3 t = transformPoint4x3(m, viewmatrix);
    float limx = 1.3f * tan_fovx, limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z, tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;
    float x_gm = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    float y_gm = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    float tz = 1.0f / t.z, tz2 = tz * tz, tz3 = tz2 * tz;
    float j00 = h_x * tz, j02 = -h_x * t.x * tz2;
    float j11 = h_y * tz, j12 = -h_y * t.y * tz2;

    float w00 = viewmatrix[0], w01 = viewmatrix[4], w02 = viewmatrix[8];
    float w10 = viewmatrix[1], w11 = viewmatrix[5], w12 = viewmatrix[9];
    float w20 = viewmatrix[2], w21 = viewmatrix[6], w22 = viewmatrix[10];

    float T00 = w00*j00 + w20*j02, T01 = w01*j00 + w21*j02, T02 = w02*j00 + w22*j02;
    float T10 = w10*j11 + w20*j12, T11 = w11*j11 + w21*j12, T12 = w12*j11 + w22*j12;

    float v00 = c3[0]*T00 + c3[1]*T01 + c3[2]*T02;
    float v01 = c3[1]*T00 + c3[3]*T01 + c3[4]*T02;
    float v02 = c3[2]*T00 + c3[4]*T01 + c3[5]*T02;
    float v10 = c3[0]*T10 + c3[1]*T11 + c3[2]*T12;
    float v11 = c3[1]*T10 + c3[3]*T11 + c3[4]*T12;
    float v12 = c3[2]*T10 + c3[4]*T11 + c3[5]*T12;

    float a = T00*v00 + T01*v01 + T02*v02 + 0.3f;
    float b = T00*v10 + T01*v11 + T02*v12;
    float c = T10*v10 + T11*v11 + T12*v12 + 0.3f;

    float denom_cov = a * c - b * b;
    float denom2inv = 1.0f / (denom_cov * denom_cov + 0.0000001f);
    float dL_da = denom2inv * (-c*c*dc0 + 2.f*b*c*dc1 + (denom_cov - a*c)*dc2);
    float dL_dc = denom2inv * (-a*a*dc2 + 2.f*a*b*dc1 + (denom_cov - a*c)*dc0);
    float dL_db = denom2inv * 2.f * (b*c*dc0 - (denom_cov + 2.f*b*b)*dc1 + a*b*dc2);

    float dcov0 = T00*T00*dL_da + T00*T10*dL_db + T10*T10*dL_dc;
    float dcov3 = T01*T01*dL_da + T01*T11*dL_db + T11*T11*dL_dc;
    float dcov5 = T02*T02*dL_da + T02*T12*dL_db + T12*T12*dL_dc;
    float dcov1 = 2.f*T00*T01*dL_da + (T00*T11 + T01*T10)*dL_db + 2.f*T10*T11*dL_dc;
    float dcov2 = 2.f*T00*T02*dL_da + (T00*T12 + T02*T10)*dL_db + 2.f*T10*T12*dL_dc;
    float dcov4 = 2.f*T02*T01*dL_da + (T01*T12 + T02*T11)*dL_db + 2.f*T11*T12*dL_dc;

    float dT00 = 2.f*v00*dL_da + v10*dL_db;
    float dT01 = 2.f*v01*dL_da + v11*dL_db;
    float dT02 = 2.f*v02*dL_da + v12*dL_db;
    float dT10 = 2.f*v10*dL_dc + v00*dL_db;
    float dT11 = 2.f*v11*dL_dc + v01*dL_db;
    float dT12 = 2.f*v12*dL_dc + v02*dL_db;

    float dJ00 = w00*dT00 + w01*dT01 + w02*dT02;
    float dJ02 = w20*dT00 + w21*dT01 + w22*dT02;
    float dJ11 = w10*dT10 + w11*dT11 + w12*dT12;
    float dJ12 = w20*dT10 + w21*dT11 + w22*dT12;

    float dtx = x_gm * -h_x * tz2 * dJ02;
    float dty = y_gm * -h_y * tz2 * dJ12;
    float dtz = -h_x*tz2*dJ00 - h_y*tz2*dJ11 + 2.f*h_x*t.x*tz3*dJ02 + 2.f*h_y*t.y*tz3*dJ12;
    float3 dm3 = transformVec4x3Transpose({dtx, dty, dtz}, viewmatrix);

    float4 m_hom = transformPoint4x4(m, projmatrix);
    float m_w = 1.0f / (m_hom.w + 0.0000001f);
    float mul1 = m_hom.x * m_w * m_w;
    float mul2 = m_hom.y * m_w * m_w;
    dm3.x += (projmatrix[0]*m_w - projmatrix[3]*mul1)*dm2.x + (projmatrix[1]*m_w - projmatrix[3]*mul2)*dm2.y;
    dm3.y += (projmatrix[4]*m_w - projmatrix[7]*mul1)*dm2.x + (projmatrix[5]*m_w - projmatrix[7]*mul2)*dm2.y;
    dm3.z += (projmatrix[8]*m_w - projmatrix[11]*mul1)*dm2.x + (projmatrix[9]*m_w - projmatrix[11]*mul2)*dm2.y;

    float dR = clamped[3 * idx + 0] ? 0.f : dL_dcolors[3 * idx + 0];
    float dG = clamped[3 * idx + 1] ? 0.f : dL_dcolors[3 * idx + 1];
    float dB = clamped[3 * idx + 2] ? 0.f : dL_dcolors[3 * idx + 2];

    if constexpr (ACCUM) {
        g_dc[3 * idx + 0] += SH_C0 * dR;
        g_dc[3 * idx + 1] += SH_C0 * dG;
        g_dc[3 * idx + 2] += SH_C0 * dB;
    } else {
        g_dc[3 * idx + 0] = SH_C0 * dR;
        g_dc[3 * idx + 1] = SH_C0 * dG;
        g_dc[3 * idx + 2] = SH_C0 * dB;
    }

    if constexpr (DEG > 0) if (dR != 0.f || dG != 0.f || dB != 0.f) {
        float3 cam = *campos;
        float3 dir_orig = { m.x - cam.x, m.y - cam.y, m.z - cam.z };
        float inv_len = rsqrtf(dir_orig.x*dir_orig.x + dir_orig.y*dir_orig.y + dir_orig.z*dir_orig.z);
        float x = dir_orig.x * inv_len, y = dir_orig.y * inv_len, z = dir_orig.z * inv_len;
        const float* s = shs_soa + idx;
        float* ds = g_sh_soa ? (g_sh_soa + idx) : nullptr;
        const size_t st = (size_t)P;

        if (ds) {
            float b0 = -SH_C1 * y, b1 = SH_C1 * z, b2 = -SH_C1 * x;
            ds[0*st] += b0*dR; ds[1*st] += b0*dG; ds[2*st] += b0*dB;
            ds[3*st] += b1*dR; ds[4*st] += b1*dG; ds[5*st] += b1*dB;
            ds[6*st] += b2*dR; ds[7*st] += b2*dG; ds[8*st] += b2*dB;
        }

        float gx0 = -SH_C1*s[6*st], gx1 = -SH_C1*s[7*st], gx2 = -SH_C1*s[8*st];
        float gy0 = -SH_C1*s[0*st], gy1 = -SH_C1*s[1*st], gy2 = -SH_C1*s[2*st];
        float gz0 =  SH_C1*s[3*st], gz1 =  SH_C1*s[4*st], gz2 =  SH_C1*s[5*st];

        if constexpr (DEG > 1) {
            float xx = x*x, yy = y*y, zz = z*z, xy = x*y, yz = y*z, xz = x*z;
            if (ds) {
                float s3 = SH_C2[0]*xy, s4 = SH_C2[1]*yz, s5 = SH_C2[2]*(2.f*zz - xx - yy), s6 = SH_C2[3]*xz, s7 = SH_C2[4]*(xx - yy);
                ds[9*st]  += s3*dR; ds[10*st] += s3*dG; ds[11*st] += s3*dB;
                ds[12*st] += s4*dR; ds[13*st] += s4*dG; ds[14*st] += s4*dB;
                ds[15*st] += s5*dR; ds[16*st] += s5*dG; ds[17*st] += s5*dB;
                ds[18*st] += s6*dR; ds[19*st] += s6*dG; ds[20*st] += s6*dB;
                ds[21*st] += s7*dR; ds[22*st] += s7*dG; ds[23*st] += s7*dB;
            }

            float f3x = SH_C2[0]*y, f5x = -2.f*SH_C2[2]*x, f6x = SH_C2[3]*z, f7x = 2.f*SH_C2[4]*x;
            float f3y = SH_C2[0]*x, f4y = SH_C2[1]*z, f5y = -2.f*SH_C2[2]*y, f7y = -2.f*SH_C2[4]*y;
            float f4z = SH_C2[1]*y, f5z = 4.f*SH_C2[2]*z, f6z = SH_C2[3]*x;
            gx0 += f3x*s[9*st]  + f5x*s[15*st] + f6x*s[18*st] + f7x*s[21*st];
            gx1 += f3x*s[10*st] + f5x*s[16*st] + f6x*s[19*st] + f7x*s[22*st];
            gx2 += f3x*s[11*st] + f5x*s[17*st] + f6x*s[20*st] + f7x*s[23*st];
            gy0 += f3y*s[9*st]  + f4y*s[12*st] + f5y*s[15*st] + f7y*s[21*st];
            gy1 += f3y*s[10*st] + f4y*s[13*st] + f5y*s[16*st] + f7y*s[22*st];
            gy2 += f3y*s[11*st] + f4y*s[14*st] + f5y*s[17*st] + f7y*s[23*st];
            gz0 += f4z*s[12*st] + f5z*s[15*st] + f6z*s[18*st];
            gz1 += f4z*s[13*st] + f5z*s[16*st] + f6z*s[19*st];
            gz2 += f4z*s[14*st] + f5z*s[17*st] + f6z*s[20*st];

            if constexpr (DEG > 2) {
                if (ds) {
                    float e8  = SH_C3[0]*y*(3.f*xx - yy);
                    float e9  = SH_C3[1]*xy*z;
                    float e10 = SH_C3[2]*y*(4.f*zz - xx - yy);
                    float e11 = SH_C3[3]*z*(2.f*zz - 3.f*xx - 3.f*yy);
                    float e12 = SH_C3[4]*x*(4.f*zz - xx - yy);
                    float e13 = SH_C3[5]*z*(xx - yy);
                    float e14 = SH_C3[6]*x*(xx - 3.f*yy);
                    ds[24*st] += e8*dR;  ds[25*st] += e8*dG;  ds[26*st] += e8*dB;
                    ds[27*st] += e9*dR;  ds[28*st] += e9*dG;  ds[29*st] += e9*dB;
                    ds[30*st] += e10*dR; ds[31*st] += e10*dG; ds[32*st] += e10*dB;
                    ds[33*st] += e11*dR; ds[34*st] += e11*dG; ds[35*st] += e11*dB;
                    ds[36*st] += e12*dR; ds[37*st] += e12*dG; ds[38*st] += e12*dB;
                    ds[39*st] += e13*dR; ds[40*st] += e13*dG; ds[41*st] += e13*dB;
                    ds[42*st] += e14*dR; ds[43*st] += e14*dG; ds[44*st] += e14*dB;
                }

                float g8x = SH_C3[0]*6.f*xy, g9x = SH_C3[1]*yz, g10x = SH_C3[2]*(-2.f*xy), g11x = SH_C3[3]*(-6.f*xz), g12x = SH_C3[4]*(-3.f*xx + 4.f*zz - yy), g13x = SH_C3[5]*2.f*xz, g14x = SH_C3[6]*3.f*(xx - yy);
                float g8y = SH_C3[0]*3.f*(xx - yy), g9y = SH_C3[1]*xz, g10y = SH_C3[2]*(-3.f*yy + 4.f*zz - xx), g11y = SH_C3[3]*(-6.f*yz), g12y = SH_C3[4]*(-2.f*xy), g13y = SH_C3[5]*(-2.f*yz), g14y = SH_C3[6]*(-6.f*xy);
                float g9z = SH_C3[1]*xy, g10z = SH_C3[2]*8.f*yz, g11z = SH_C3[3]*3.f*(2.f*zz - xx - yy), g12z = SH_C3[4]*8.f*xz, g13z = SH_C3[5]*(xx - yy);

                gx0 += g8x*s[24*st] + g9x*s[27*st] + g10x*s[30*st] + g11x*s[33*st] + g12x*s[36*st] + g13x*s[39*st] + g14x*s[42*st];
                gx1 += g8x*s[25*st] + g9x*s[28*st] + g10x*s[31*st] + g11x*s[34*st] + g12x*s[37*st] + g13x*s[40*st] + g14x*s[43*st];
                gx2 += g8x*s[26*st] + g9x*s[29*st] + g10x*s[32*st] + g11x*s[35*st] + g12x*s[38*st] + g13x*s[41*st] + g14x*s[44*st];
                gy0 += g8y*s[24*st] + g9y*s[27*st] + g10y*s[30*st] + g11y*s[33*st] + g12y*s[36*st] + g13y*s[39*st] + g14y*s[42*st];
                gy1 += g8y*s[25*st] + g9y*s[28*st] + g10y*s[31*st] + g11y*s[34*st] + g12y*s[37*st] + g13y*s[40*st] + g14y*s[43*st];
                gy2 += g8y*s[26*st] + g9y*s[29*st] + g10y*s[32*st] + g11y*s[35*st] + g12y*s[38*st] + g13y*s[41*st] + g14y*s[44*st];
                gz0 += g9z*s[27*st] + g10z*s[30*st] + g11z*s[33*st] + g12z*s[36*st] + g13z*s[39*st];
                gz1 += g9z*s[28*st] + g10z*s[31*st] + g11z*s[34*st] + g12z*s[37*st] + g13z*s[40*st];
                gz2 += g9z*s[29*st] + g10z*s[32*st] + g11z*s[35*st] + g12z*s[38*st] + g13z*s[41*st];
            }
        }
        float3 dL_ddir = { gx0*dR + gx1*dG + gx2*dB, gy0*dR + gy1*dG + gy2*dB, gz0*dR + gz1*dG + gz2*dB };
        float3 dsh_m = dnormvdv3(dir_orig, dL_ddir);
        dm3.x += dsh_m.x; dm3.y += dsh_m.y; dm3.z += dsh_m.z;
    }

    if constexpr (ACCUM) {
        g_mean3D[3 * idx + 0] += dm3.x;
        g_mean3D[3 * idx + 1] += dm3.y;
        g_mean3D[3 * idx + 2] += dm3.z;
    } else {
        g_mean3D[3 * idx + 0] = dm3.x;
        g_mean3D[3 * idx + 1] = dm3.y;
        g_mean3D[3 * idx + 2] = dm3.z;
    }

    // Fused sigmoid backward for opacity!
    float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
    float dop_raw = dL_dopacity[idx] * op * (1.0f - op);
    if constexpr (ACCUM) {
        g_raw_opacity[idx] += dop_raw;
    } else {
        g_raw_opacity[idx] = dop_raw;
    }

    // Recompute normalized rotation and exp scales
    float4 qr = reinterpret_cast<const float4*>(raw_rotations)[idx];
    float q2 = qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w;
    float q_inv = rsqrtf(fmaxf(q2, 1e-24f));
    float r = qr.x * q_inv, qx = qr.y * q_inv, qy = qr.z * q_inv, qz = qr.w * q_inv;

    float R00 = 1.f - 2.f*(qy*qy + qz*qz), R01 = 2.f*(qx*qy - r*qz),         R02 = 2.f*(qx*qz + r*qy);
    float R10 = 2.f*(qx*qy + r*qz),         R11 = 1.f - 2.f*(qx*qx + qz*qz), R12 = 2.f*(qy*qz - r*qx);
    float R20 = 2.f*(qx*qz - r*qy),         R21 = 2.f*(qy*qz + r*qx),         R22 = 1.f - 2.f*(qx*qx + qy*qy);

    float sc_x = expf(raw_scales[3 * idx + 0]);
    float sc_y = expf(raw_scales[3 * idx + 1]);
    float sc_z = expf(raw_scales[3 * idx + 2]);
    float sx = scale_modifier * sc_x;
    float sy = scale_modifier * sc_y;
    float sz = scale_modifier * sc_z;

    float M00 = sx*R00, M10 = sy*R01, M20 = sz*R02;
    float M01 = sx*R10, M11 = sy*R11, M21 = sz*R12;
    float M02 = sx*R20, M12 = sy*R21, M22 = sz*R22;

    float S00 = dcov0, S01 = 0.5f*dcov1, S02 = 0.5f*dcov2;
    float S11 = dcov3, S12 = 0.5f*dcov4, S22 = dcov5;

    float dM00 = 2.f*(M00*S00 + M01*S01 + M02*S02);
    float dM01 = 2.f*(M00*S01 + M01*S11 + M02*S12);
    float dM02 = 2.f*(M00*S02 + M01*S12 + M02*S22);
    float dM10 = 2.f*(M10*S00 + M11*S01 + M12*S02);
    float dM11 = 2.f*(M10*S01 + M11*S11 + M12*S12);
    float dM12 = 2.f*(M10*S02 + M11*S12 + M12*S22);
    float dM20 = 2.f*(M20*S00 + M21*S01 + M22*S02);
    float dM21 = 2.f*(M20*S01 + M21*S11 + M22*S12);
    float dM22 = 2.f*(M20*S02 + M21*S12 + M22*S22);

    // Fused exp backward: dL/d(raw_scale) = dL/d(scale) * scale
    float ds0 = (R00*dM00 + R10*dM01 + R20*dM02) * sc_x;
    float ds1 = (R01*dM10 + R11*dM11 + R21*dM12) * sc_y;
    float ds2 = (R02*dM20 + R12*dM21 + R22*dM22) * sc_z;
    if constexpr (ACCUM) {
        g_raw_scale[3 * idx + 0] += ds0;
        g_raw_scale[3 * idx + 1] += ds1;
        g_raw_scale[3 * idx + 2] += ds2;
    } else {
        g_raw_scale[3 * idx + 0] = ds0;
        g_raw_scale[3 * idx + 1] = ds1;
        g_raw_scale[3 * idx + 2] = ds2;
    }

    float t00 = dM00*sx, t01 = dM01*sx, t02 = dM02*sx;
    float t10 = dM10*sy, t11 = dM11*sy, t12 = dM12*sy;
    float t20 = dM20*sz, t21 = dM21*sz, t22 = dM22*sz;

    float dq0 = 2.f*qz*(t01 - t10) + 2.f*qy*(t20 - t02) + 2.f*qx*(t12 - t21);
    float dq1 = 2.f*qy*(t10 + t01) + 2.f*qz*(t20 + t02) + 2.f*r*(t12 - t21) - 4.f*qx*(t22 + t11);
    float dq2 = 2.f*qx*(t10 + t01) + 2.f*r*(t20 - t02) + 2.f*qz*(t12 + t21) - 4.f*qy*(t22 + t00);
    float dq3 = 2.f*r*(t01 - t10) + 2.f*qx*(t20 + t02) + 2.f*qy*(t12 + t21) - 4.f*qz*(t11 + t00);

    // Fused F.normalize backward: dL/dq_raw = (dq - qn * dot(qn, dq)) / ||q_raw||
    float qdot = r*dq0 + qx*dq1 + qy*dq2 + qz*dq3;
    float dr0 = (dq0 - r * qdot) * q_inv;
    float dr1 = (dq1 - qx * qdot) * q_inv;
    float dr2 = (dq2 - qy * qdot) * q_inv;
    float dr3 = (dq3 - qz * qdot) * q_inv;
    if constexpr (ACCUM) {
        g_raw_rot[4 * idx + 0] += dr0;
        g_raw_rot[4 * idx + 1] += dr1;
        g_raw_rot[4 * idx + 2] += dr2;
        g_raw_rot[4 * idx + 3] += dr3;
    } else {
        reinterpret_cast<float4*>(g_raw_rot)[idx] = make_float4(dr0, dr1, dr2, dr3);
    }
}


} // anonymous namespace

namespace fgs {
void launch_bwd_prep(
    int degree, int P,
    const float* means3D, const int* radii, const float* cov3Ds,
    const float* dc, const float* shs_soa, const uint8_t* clamped,
    const float* raw_scales, float scale_modifier,
    const float* raw_rotations, const float* raw_opacities,
    const float* viewmatrix, const float* projmatrix, const float3* campos,
    float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    const float4* dL_dmean2D, const float* dL_dconic3,
    const float* dL_dopacity, const float* dL_dcolors, const uint8_t* touched_flag,
    float* g_mean3D, float* g_dc, float* g_sh_soa,
    float* g_raw_opacity, float* g_raw_scale, float* g_raw_rot,
    bool accum, bool update_stats,
    float* max_radii2D, float* grad_accum, float* grad_accum_abs, float* denom,
    cudaStream_t stream)
{
    int p_blocks = (P + 255) / 256;
    #define LAUNCH_BP(D, AC, US) fusedBackwardPreprocessRawSoACUDA<D, AC, US><<<p_blocks, 256, 0, stream>>>( \
        P, means3D, radii, cov3Ds, dc, shs_soa, clamped, raw_scales, scale_modifier, \
        raw_rotations, raw_opacities, viewmatrix, projmatrix, campos, \
        focal_x, focal_y, tan_fovx, tan_fovy, dL_dmean2D, dL_dconic3, dL_dopacity, dL_dcolors, touched_flag, \
        g_mean3D, g_dc, g_sh_soa, g_raw_opacity, g_raw_scale, g_raw_rot, \
        max_radii2D, grad_accum, grad_accum_abs, denom)

    if (!accum && update_stats) {
        switch (degree) {
            case 0: LAUNCH_BP(0, false, true); break;
            case 1: LAUNCH_BP(1, false, true); break;
            case 2: LAUNCH_BP(2, false, true); break;
            default: LAUNCH_BP(3, false, true); break;
        }
    } else if (!accum && !update_stats) {
        switch (degree) {
            case 0: LAUNCH_BP(0, false, false); break;
            case 1: LAUNCH_BP(1, false, false); break;
            case 2: LAUNCH_BP(2, false, false); break;
            default: LAUNCH_BP(3, false, false); break;
        }
    } else {
        switch (degree) {
            case 0: LAUNCH_BP(0, true, false); break;
            case 1: LAUNCH_BP(1, true, false); break;
            case 2: LAUNCH_BP(2, true, false); break;
            default: LAUNCH_BP(3, true, false); break;
        }
    }
    #undef LAUNCH_BP
}
} // namespace fgs
