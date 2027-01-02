// Cycle 44 (Overnight Wave 3): Blackwell sm_120 (RTX 5060 Ti ONLY, GPU 0 guard!)
// GPU Port of fq.rs's Kink-Free Per-Pair Separating-Line (x, y, theta, phi, d, s)
// C^1 PHR-ALM + Soft Aspect-Ratio Rectangles (a_i = eps * tanh(b_i)).
//
// MAX_N = 1024 (covers 100% of n = 1..1000!).
// One CUDA block (128 threads) independently optimizes one complete replica.
//
// Stage A (Soft-Aspect Annealing, fix_s = 1): 12 steps eps: a0 -> 0.0, 60 damped
//   momentum steps per eps with dynamic neighbor-list rebuilds so squares glide
//   smoothly past jammed arches without box blow-up (NO --soft-compress).
// Stage B (Rigid Separating-Line PHR-ALM, eps = 0.0, fix_s = 0): 10 outer PHR
//   updates (mu: 4.0 * 2.2^outer, cap 8000), 100 damped momentum steps per outer
//   jointly over (x, y, theta, phi, d, s).
//
// Input binary (little-endian):
//   int32 n, int32 reps, int32 n_out, float32 s0, uint32 seed
//   followed by n * (float32 x, float32 y, float32 angle_rad) shifted to [0, s0]^2.
// Output binary (little-endian):
//   int32 n, int32 kept
//   followed by kept * (float32 s_meas, float32 max_ov, int32 init_mode, float32 a0,
//                       n * (float32 x, float32 y, float32 angle_rad)).

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define MAX_N 1024
#define MAX_PAIRS 8192
#define THREADS 128
#define PI_F 3.14159265358979323846f
#define PI_HALF 1.5707963267948966f

__device__ __constant__ float CS_X[4] = { 1.0f, -1.0f, -1.0f,  1.0f };
__device__ __constant__ float CS_Y[4] = { 1.0f,  1.0f, -1.0f, -1.0f };

__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float rand_u01(uint32_t &s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rand_gauss(uint32_t &s) {
    float u1 = fmaxf(rand_u01(s), 1e-6f);
    float u2 = rand_u01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
}

__device__ __forceinline__ void corner_wh(
    float c, float sn, int k, float w, float h,
    float &ox, float &oy, float &dox_da, float &doy_da
) {
    float sx = CS_X[k];
    float sy = CS_Y[k];
    ox = 0.5f * (c * sx * w - sn * sy * h);
    oy = 0.5f * (sn * sx * w + c * sy * h);
    dox_da = 0.25f * (c * sx * w + sn * sy * h);
    doy_da = 0.25f * (sn * sx * w - c * sy * h);
}

// Match fq.rs::init_sep: pick best of 4 face normals + center line oriented i -> j.
__device__ __forceinline__ void init_sep_dev(
    float xi, float yi, float ti,
    float xj, float yj, float tj,
    float &bphi, float &bd
) {
    float mx = 0.5f * (xi + xj);
    float my = 0.5f * (yi + yj);
    float dx = xj - xi;
    float dy = yj - yi;
    float ci = cosf(ti), si = sinf(ti);
    float cj = cosf(tj), sj = sinf(tj);

    float cands[5] = { ti, ti + PI_HALF, tj, tj + PI_HALF, atan2f(dy, dx) };
    bphi = cands[4];
    bd = 0.0f;
    float bg = -1e9f;

    #pragma unroll
    for (int ci_idx = 0; ci_idx < 5; ++ci_idx) {
        float t = cands[ci_idx];
        float ux = cosf(t), uy = sinf(t);
        if (dx * ux + dy * uy < 0.0f) {
            t += PI_F;
            ux = -ux;
            uy = -uy;
        }
        float ihi = -1e9f, jlo = 1e9f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sx = CS_X[k], sy = CS_Y[k];
            float oix = 0.5f * (ci * sx - si * sy);
            float oiy = 0.5f * (si * sx + ci * sy);
            float pi = ux * (xi + oix - mx) + uy * (yi + oiy - my);
            if (pi > ihi) ihi = pi;
            float ojx = 0.5f * (cj * sx - sj * sy);
            float ojy = 0.5f * (sj * sx + cj * sy);
            float pj = ux * (xj + ojx - mx) + uy * (yj + ojy - my);
            if (pj < jlo) jlo = pj;
        }
        float gap = jlo - ihi;
        if (gap > bg) {
            bg = gap;
            bphi = t;
            bd = 0.5f * (jlo + ihi);
        }
    }
}

// Exact sharp SAT overlap (positive => overlapping, <= 0 => separated)
__device__ __forceinline__ float sat_overlap_dev(
    float xi, float yi, float ti,
    float xj, float yj, float tj
) {
    float dx = xj - xi;
    float dy = yj - yi;
    if (dx * dx + dy * dy >= 2.02f) return -1.0f;
    float si = sinf(ti), ci = cosf(ti);
    float sj = sinf(tj), cj = cosf(tj);
    float cdt = fabsf(cj * ci + sj * si);
    float sdt = fabsf(sj * ci - cj * si);
    float limit = 0.5f * (1.0f + cdt + sdt);
    float o0 = limit - fabsf(dx * ci + dy * si);
    float o1 = limit - fabsf(-dx * si + dy * ci);
    float o2 = limit - fabsf(dx * cj + dy * sj);
    float o3 = limit - fabsf(-dx * sj + dy * cj);
    return fminf(fminf(o0, o1), fminf(o2, o3));
}

struct RepState {
    uint16_t pair_i[MAX_PAIRS];
    uint16_t pair_j[MAX_PAIRS];
    float pair_phi[MAX_PAIRS];
    float pair_d[MAX_PAIRS];
    float pair_vphi[MAX_PAIRS];
    float pair_vd[MAX_PAIRS];
    float pair_lam[MAX_PAIRS * 8];
    float wlam[MAX_N * 16];
    float vx[MAX_N], vy[MAX_N], vth[MAX_N], vb[MAX_N];
};

__global__ void gpu_fq_alm_kernel(
    int n,
    int n_reps,
    int batch_mode,
    int n_seeds,
    int reps_per_seed,
    float s0,
    uint32_t seed,
    const float* __restrict__ base_x,
    const float* __restrict__ base_y,
    const float* __restrict__ base_th,
    RepState* __restrict__ reps,
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_th,
    float* __restrict__ out_s,
    float* __restrict__ out_ov,
    int* __restrict__ out_mode,
    float* __restrict__ out_a0
) {
    int rid = blockIdx.x;
    int tid = threadIdx.x;
    RepState* R = &reps[rid];

    __shared__ float sx[MAX_N], sy[MAX_N], sth[MAX_N], sb[MAX_N];
    __shared__ float gx[MAX_N], gy[MAX_N], gth[MAX_N], gb[MAX_N];
    __shared__ float s_side, s_gs, s_vs;
    __shared__ int s_npairs, s_init_mode, s_base_off;
    __shared__ float s_a0;
    __shared__ float s_min_x, s_max_x, s_min_y, s_max_y, s_max_ov;

    if (tid == 0) {
        if (batch_mode) {
            int sid = (reps_per_seed > 0) ? (rid / reps_per_seed) : 0;
            if (sid >= n_seeds) sid = n_seeds - 1;
            int rsub = (reps_per_seed > 0) ? (rid % reps_per_seed) : 0;
            const float ba0[4] = { 0.06f, 0.10f, 0.14f, 0.18f };
            s_a0 = ba0[rsub & 3];
            s_side = s0 * (1.000f + 0.002f * (float)(rsub & 1));
            s_vs = 0.0f;
            s_init_mode = sid;
            s_base_off = sid * n;
        } else {
            uint32_t rng = seed ^ (uint32_t)(rid * 2654435761u + 1013904223u);
            int mode = 0;
            if (rid < n_reps / 2) mode = 0;           // global/localized soft kick
            else if (rid < (3 * n_reps) / 4) mode = 1; // slanted band cut shrink
            else mode = 2;                             // dual-hotspot melt

            const float a0_tab[4] = { 0.10f, 0.16f, 0.22f, 0.28f };
            float a0 = (mode == 0) ? a0_tab[rid & 3] : (mode == 1 ? ((rid & 1) ? 0.22f : 0.14f) : ((rid & 1) ? 0.28f : 0.18f));
            float loosen = 1.0f;
            if (mode == 0) {
                loosen = 0.996f + 0.010f * rand_u01(rng);
            } else if (mode == 1) {
                float sh = (rid % 3 == 0) ? 0.003f : ((rid % 3 == 1) ? 0.006f : 0.010f);
                loosen = 1.0f - sh;
            } else {
                loosen = 0.997f + 0.008f * rand_u01(rng);
            }
            s_side = s0 * loosen;
            s_vs = 0.0f;
            s_init_mode = mode;
            s_base_off = 0;
            s_a0 = a0;
        }
    }
    __syncthreads();

    // Initialize coordinates & perturbations in parallel
    int mode = s_init_mode;
    int boff = s_base_off;
    float s_init = s_side;
    float sc = s_init / s0;
    int rsub_b = (batch_mode && reps_per_seed > 0) ? (rid % reps_per_seed) : 0;
    float b_ks = 0.004f * (float)(1 + (rsub_b % 4));
    float b_ka = 0.015f * (float)(1 + (rsub_b % 3));
    float s_max_clamp = s0 * (batch_mode ? 1.008f : 1.015f);

    // Deterministic per-replica hotspot centers derived from seed + rid
    uint32_t r0 = seed ^ (uint32_t)(rid * 747796405u + 2891336453u);
    float hx1 = (0.15f + 0.70f * rand_u01(r0)) * s0;
    float hy1 = (0.15f + 0.70f * rand_u01(r0)) * s0;
    float hr1 = 4.0f + 4.0f * rand_u01(r0);
    float hx2 = (0.15f + 0.70f * rand_u01(r0)) * s0;
    float hy2 = (0.15f + 0.70f * rand_u01(r0)) * s0;
    float hr2 = 3.5f + 3.5f * rand_u01(r0);
    float sig_g = 0.015f + 0.065f * rand_u01(r0);
    float ang_deg_k = (rid % 3 == 0) ? 5.0f : ((rid % 3 == 1) ? 15.0f : 35.0f);
    float sig_a = ang_deg_k * (PI_F / 180.0f);
    float cut_ang = (((rid % 4) == 0) ? 22.0f : (((rid % 4) == 1) ? -22.0f : (((rid % 4) == 2) ? 28.0f : -28.0f))) * (PI_F / 180.0f);
    float cca = cosf(cut_ang), sca = sinf(cut_ang);
    float cut_pos = (0.30f + 0.40f * rand_u01(r0)) * s0 * (cca + sca);
    float cut_d = s0 - s_init;

    for (int i = tid; i < n; i += THREADS) {
        uint32_t trng = seed ^ (uint32_t)(rid * 1664525u + i * 1013904223u + 17u);
        float x = base_x[boff + i];
        float y = base_y[boff + i];
        float t = base_th[boff + i];

        if (batch_mode) {
            x = x * sc + b_ks * rand_gauss(trng);
            y = y * sc + b_ks * rand_gauss(trng);
            t = t + b_ka * rand_gauss(trng);
        } else if (mode == 0) {
            bool in_disk = ((x - hx1) * (x - hx1) + (y - hy1) * (y - hy1)) < hr1 * hr1;
            float ks = (rid % 2 == 0) ? sig_g : (in_disk ? sig_g : 0.008f);
            float ka = (rid % 2 == 0) ? (0.4f * sig_a) : (in_disk ? sig_a : 0.03f);
            x = x * sc + ks * rand_gauss(trng);
            y = y * sc + ks * rand_gauss(trng);
            t = t + ka * rand_gauss(trng);
        } else if (mode == 1) {
            float u = x * cca + y * sca;
            if (u > cut_pos) {
                x -= cut_d * cca;
                y -= cut_d * sca;
            }
            x += 0.015f * rand_gauss(trng);
            y += 0.015f * rand_gauss(trng);
            t += 0.06f * rand_gauss(trng);
        } else {
            bool d1 = ((x - hx1) * (x - hx1) + (y - hy1) * (y - hy1)) < hr1 * hr1;
            bool d2 = ((x - hx2) * (x - hx2) + (y - hy2) * (y - hy2)) < hr2 * hr2;
            float ks = (d1 || d2) ? 0.07f : 0.006f;
            float ka = (d1 || d2) ? 0.45f : 0.02f;
            x = x * sc + ks * rand_gauss(trng);
            y = y * sc + ks * rand_gauss(trng);
            t = t + ka * rand_gauss(trng);
        }

        float he = 0.5f * (fabsf(cosf(t)) + fabsf(sinf(t)));
        sx[i] = fminf(fmaxf(x, he), fmaxf(he, s_init - he));
        sy[i] = fminf(fmaxf(y, he), fmaxf(he, s_init - he));
        sth[i] = t;
        sb[i] = 0.0f;
        R->vx[i] = R->vy[i] = R->vth[i] = R->vb[i] = 0.0f;
    }
    for (int w = tid; w < n * 16; w += THREADS) R->wlam[w] = 0.0f;
    __syncthreads();

    // Helper lambda via macro to rebuild neighbor pair list (dist < 1.85f)
    auto rebuild_pairs = [&](bool reset_lam) {
        if (tid == 0) s_npairs = 0;
        __syncthreads();
        const float r2_cut = 1.85f * 1.85f;
        for (int i = tid; i < n; i += THREADS) {
            float xi = sx[i], yi = sy[i], ti = sth[i];
            for (int j = i + 1; j < n; ++j) {
                float dx = sx[j] - xi;
                if (fabsf(dx) >= 1.85f) continue;
                float dy = sy[j] - yi;
                if (dx * dx + dy * dy >= r2_cut) continue;
                int pk = atomicAdd(&s_npairs, 1);
                if (pk < MAX_PAIRS) {
                    R->pair_i[pk] = (uint16_t)i;
                    R->pair_j[pk] = (uint16_t)j;
                    float phi, d;
                    init_sep_dev(xi, yi, ti, sx[j], sy[j], sth[j], phi, d);
                    R->pair_phi[pk] = phi;
                    R->pair_d[pk] = d;
                    R->pair_vphi[pk] = 0.0f;
                    R->pair_vd[pk] = 0.0f;
                    if (reset_lam) {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) R->pair_lam[pk * 8 + k] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0 && s_npairs > MAX_PAIRS) s_npairs = MAX_PAIRS;
        __syncthreads();
    };

    // Helper lambda for one inner gradient + clipped-momentum update
    auto inner_step = [&](float eps, float mu, int fix_s, float step_scale) {
        int np = s_npairs;
        float s = s_side;
        for (int i = tid; i < n; i += THREADS) {
            gx[i] = gy[i] = gth[i] = gb[i] = 0.0f;
        }
        if (tid == 0) s_gs = (fix_s ? 0.0f : 2.0f);
        __syncthreads();

        // 1) Wall PHR terms
        for (int i = tid; i < n; i += THREADS) {
            float xi = sx[i], yi = sy[i], ti = sth[i], bi = sb[i];
            float c = cosf(ti), sn = sinf(ti);
            float tb = (eps > 0.0f) ? tanhf(bi) : 0.0f;
            float ai = eps * tb;
            float wi = (eps > 0.0f) ? expf(0.5f * ai) : 1.0f;
            float hi = (eps > 0.0f) ? expf(-0.5f * ai) : 1.0f;
            float dadb = eps * (1.0f - tb * tb);

            float gxi = 0.0f, gyi = 0.0f, gti = 0.0f, gbi = 0.0f, gs_loc = 0.0f;
            int base_w = i * 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float ox, oy, dox_da, doy_da;
                corner_wh(c, sn, k, wi, hi, ox, oy, dox_da, doy_da);
                float px = xi + ox, py = yi + oy;
                float gw[4] = { -px, px - s, -py, py - s };
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float dg = fmaxf(0.0f, R->wlam[base_w + 4 * k + w] + mu * gw[w]);
                    if (dg > 0.0f) {
                        if (w == 0) {
                            gxi -= dg;
                            gti += dg * oy;
                            gbi -= dg * dox_da * dadb;
                        } else if (w == 1) {
                            gxi += dg;
                            gti -= dg * oy;
                            gbi += dg * dox_da * dadb;
                            gs_loc -= dg;
                        } else if (w == 2) {
                            gyi -= dg;
                            gti -= dg * ox;
                            gbi -= dg * doy_da * dadb;
                        } else {
                            gyi += dg;
                            gti += dg * ox;
                            gbi += dg * doy_da * dadb;
                            gs_loc -= dg;
                        }
                    }
                }
            }
            gx[i] += gxi;
            gy[i] += gyi;
            gth[i] += gti;
            gb[i] += gbi;
            if (!fix_s && gs_loc != 0.0f) atomicAdd(&s_gs, gs_loc);
        }

        // 2) Pair separating-line PHR terms + direct (phi, d) update
        float inv_scale = 1.0f / fmaxf(mu, 1.0f);
        float alpha_phi = fminf(0.04f, step_scale * inv_scale * 2.5f);
        float alpha_d   = fminf(0.03f, step_scale * inv_scale * 2.0f);

        for (int pk = tid; pk < np; pk += THREADS) {
            int i = (int)R->pair_i[pk];
            int j = (int)R->pair_j[pk];
            float phi = R->pair_phi[pk];
            float d = R->pair_d[pk];
            float ux = cosf(phi), uy = sinf(phi);
            float hx = 0.5f * (sx[i] - sx[j]);
            float hy = 0.5f * (sy[i] - sy[j]);

            float ci = cosf(sth[i]), si = sinf(sth[i]);
            float cj = cosf(sth[j]), sj = sinf(sth[j]);
            float tbi = (eps > 0.0f) ? tanhf(sb[i]) : 0.0f;
            float tbj = (eps > 0.0f) ? tanhf(sb[j]) : 0.0f;
            float wi = (eps > 0.0f) ? expf(0.5f * eps * tbi) : 1.0f;
            float hi = (eps > 0.0f) ? expf(-0.5f * eps * tbi) : 1.0f;
            float wj = (eps > 0.0f) ? expf(0.5f * eps * tbj) : 1.0f;
            float hj = (eps > 0.0f) ? expf(-0.5f * eps * tbj) : 1.0f;
            float dadbi = eps * (1.0f - tbi * tbi);
            float dadbj = eps * (1.0f - tbj * tbj);

            float gx_p = 0.0f, gti = 0.0f, gtj = 0.0f, gbi = 0.0f, gbj = 0.0f;
            float gphi = 0.0f, gd = 0.0f;
            int lp = pk * 8;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float ox, oy, dox_da, doy_da;
                corner_wh(ci, si, k, wi, hi, ox, oy, dox_da, doy_da);
                float rx = hx + ox, ry = hy + oy;
                float g1 = ux * rx + uy * ry - d;
                float dg1 = fmaxf(0.0f, R->pair_lam[lp + k] + mu * g1);
                if (dg1 > 0.0f) {
                    gx_p += dg1;
                    gti += dg1 * (-ux * oy + uy * ox);
                    gbi += dg1 * (ux * dox_da + uy * doy_da) * dadbi;
                    gphi += dg1 * (-uy * rx + ux * ry);
                    gd -= dg1;
                }

                corner_wh(cj, sj, k, wj, hj, ox, oy, dox_da, doy_da);
                rx = -hx + ox;
                ry = -hy + oy;
                float g2 = d - (ux * rx + uy * ry);
                float dg2 = fmaxf(0.0f, R->pair_lam[lp + 4 + k] + mu * g2);
                if (dg2 > 0.0f) {
                    gx_p += dg2;
                    gtj -= dg2 * (-ux * oy + uy * ox);
                    gbj -= dg2 * (ux * dox_da + uy * doy_da) * dadbj;
                    gphi -= dg2 * (-uy * rx + ux * ry);
                    gd += dg2;
                }
            }

            if (gx_p != 0.0f) {
                float fx = 0.5f * gx_p * ux;
                float fy = 0.5f * gx_p * uy;
                atomicAdd(&gx[i], fx);
                atomicAdd(&gy[i], fy);
                atomicAdd(&gx[j], -fx);
                atomicAdd(&gy[j], -fy);
            }
            if (gti != 0.0f) atomicAdd(&gth[i], gti);
            if (gtj != 0.0f) atomicAdd(&gth[j], gtj);
            if (eps > 0.0f) {
                if (gbi != 0.0f) atomicAdd(&gb[i], gbi);
                if (gbj != 0.0f) atomicAdd(&gb[j], gbj);
            }
            // Clipped momentum update on (phi, d)
            float vp = fminf(fmaxf(0.5f * R->pair_vphi[pk] - alpha_phi * gphi, -0.04f), 0.04f);
            float vd = fminf(fmaxf(0.5f * R->pair_vd[pk] - alpha_d * gd, -0.03f), 0.03f);
            R->pair_vphi[pk] = vp;
            R->pair_vd[pk] = vd;
            R->pair_phi[pk] = phi + vp;
            R->pair_d[pk] = d + vd;
        }
        __syncthreads();

        // 3) Clipped momentum update on (x, y, th, b) and s
        float a_xy = fminf(0.02f, step_scale * inv_scale * 1.4f);
        float a_th = fminf(0.03f, step_scale * inv_scale * 1.8f);
        float a_b  = fminf(0.08f, step_scale * inv_scale * 3.0f);

        for (int i = tid; i < n; i += THREADS) {
            float vx = fminf(fmaxf(0.55f * R->vx[i] - a_xy * gx[i], -0.02f), 0.02f);
            float vy = fminf(fmaxf(0.55f * R->vy[i] - a_xy * gy[i], -0.02f), 0.02f);
            float vt = fminf(fmaxf(0.55f * R->vth[i] - a_th * gth[i], -0.03f), 0.03f);
            sx[i] += vx;
            sy[i] += vy;
            sth[i] += vt;
            R->vx[i] = vx;
            R->vy[i] = vy;
            R->vth[i] = vt;
            if (eps > 0.0f) {
                float vb = fminf(fmaxf(0.50f * R->vb[i] - a_b * gb[i], -0.10f), 0.10f);
                sb[i] = fminf(fmaxf(sb[i] + vb, -2.5f), 2.5f);
                R->vb[i] = vb;
            }
        }
        if (tid == 0 && !fix_s) {
            float a_s = fminf(0.002f, step_scale * inv_scale * 0.35f);
            float vs = fminf(fmaxf(0.45f * s_vs - a_s * s_gs, -0.0025f), 0.0025f);
            s_vs = vs;
            s_side = fmaxf(sqrtf((float)n) * 0.99f, fminf(s_max_clamp, s_side + vs));
        }
        __syncthreads();
    };

    // Helper lambda for PHR Lagrange multiplier update
    auto phr_update = [&](float eps, float mu) {
        int np = s_npairs;
        float s = s_side;
        for (int i = tid; i < n; i += THREADS) {
            float xi = sx[i], yi = sy[i], ti = sth[i], bi = sb[i];
            float c = cosf(ti), sn = sinf(ti);
            float ai = eps * ((eps > 0.0f) ? tanhf(bi) : 0.0f);
            float wi = (eps > 0.0f) ? expf(0.5f * ai) : 1.0f;
            float hi = (eps > 0.0f) ? expf(-0.5f * ai) : 1.0f;
            int base_w = i * 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float ox, oy, d1, d2;
                corner_wh(c, sn, k, wi, hi, ox, oy, d1, d2);
                float px = xi + ox, py = yi + oy;
                float gw[4] = { -px, px - s, -py, py - s };
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    R->wlam[base_w + 4 * k + w] = fminf(1e4f, fmaxf(0.0f, R->wlam[base_w + 4 * k + w] + mu * gw[w]));
                }
            }
        }
        for (int pk = tid; pk < np; pk += THREADS) {
            int i = (int)R->pair_i[pk];
            int j = (int)R->pair_j[pk];
            float phi = R->pair_phi[pk];
            float d = R->pair_d[pk];
            float ux = cosf(phi), uy = sinf(phi);
            float hx = 0.5f * (sx[i] - sx[j]);
            float hy = 0.5f * (sy[i] - sy[j]);
            float ci = cosf(sth[i]), si = sinf(sth[i]);
            float cj = cosf(sth[j]), sj = sinf(sth[j]);
            float wi = (eps > 0.0f) ? expf(0.5f * eps * tanhf(sb[i])) : 1.0f;
            float hi = (eps > 0.0f) ? expf(-0.5f * eps * tanhf(sb[i])) : 1.0f;
            float wj = (eps > 0.0f) ? expf(0.5f * eps * tanhf(sb[j])) : 1.0f;
            float hj = (eps > 0.0f) ? expf(-0.5f * eps * tanhf(sb[j])) : 1.0f;
            int lp = pk * 8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float ox, oy, d1, d2;
                corner_wh(ci, si, k, wi, hi, ox, oy, d1, d2);
                float g1 = ux * (hx + ox) + uy * (hy + oy) - d;
                R->pair_lam[lp + k] = fminf(1e4f, fmaxf(0.0f, R->pair_lam[lp + k] + mu * g1));

                corner_wh(cj, sj, k, wj, hj, ox, oy, d1, d2);
                float g2 = d - (ux * (-hx + ox) + uy * (-hy + oy));
                R->pair_lam[lp + 4 + k] = fminf(1e4f, fmaxf(0.0f, R->pair_lam[lp + 4 + k] + mu * g2));
            }
        }
        __syncthreads();
    };

    // --- STAGE A: Soft-Aspect Annealing (fix_s = 1, 12 steps eps: a0 -> 0.0) ---
    float a0 = s_a0;
    const int A_STEPS = 12;
    for (int st = 0; st < A_STEPS; ++st) {
        if (st % 3 == 0) rebuild_pairs(true);
        float frac = (float)st / (float)(A_STEPS - 1);
        float eps = a0 * (1.0f - frac);
        float mu = 10.0f * powf(20.0f, frac); // 10 -> 200
        for (int it = 0; it < 60; ++it) {
            inner_step(eps, mu, 1, 1.0f);
        }
        phr_update(eps, mu);
    }

    // --- STAGE B: Rigid Separating-Line PHR-ALM (eps = 0.0, fix_s = 0 -> s FREE!) ---
    for (int i = tid; i < n; i += THREADS) {
        sb[i] = 0.0f;
        R->vb[i] = 0.0f;
    }
    __syncthreads();
    rebuild_pairs(true);
    float mu_b = 4.0f;
    for (int out = 0; out < 12; ++out) {
        if (out == 3 || out == 6 || out == 9) rebuild_pairs(true);
        for (int it = 0; it < 160; ++it) {
            inner_step(0.0f, mu_b, 0, 0.90f);
        }
        phr_update(0.0f, mu_b);
        mu_b = fminf(8000.0f, mu_b * 2.1f);
    }

    // Measure final exact bounding box & SAT max overlap
    if (tid == 0) {
        s_min_x = 1e9f; s_max_x = -1e9f;
        s_min_y = 1e9f; s_max_y = -1e9f;
        s_max_ov = 0.0f;
    }
    __syncthreads();

    float lminx = 1e9f, lmaxx = -1e9f, lminy = 1e9f, lmaxy = -1e9f;
    for (int i = tid; i < n; i += THREADS) {
        float he = 0.5f * (fabsf(cosf(sth[i])) + fabsf(sinf(sth[i])));
        lminx = fminf(lminx, sx[i] - he);
        lmaxx = fmaxf(lmaxx, sx[i] + he);
        lminy = fminf(lminy, sy[i] - he);
        lmaxy = fmaxf(lmaxy, sy[i] + he);
    }
    float lmov = 0.0f;
    int np = s_npairs;
    for (int pk = tid; pk < np; pk += THREADS) {
        int i = (int)R->pair_i[pk];
        int j = (int)R->pair_j[pk];
        float ov = sat_overlap_dev(sx[i], sy[i], sth[i], sx[j], sy[j], sth[j]);
        if (ov > lmov) lmov = ov;
    }

    // Simple atomic float reductions using integer CAS helper
    auto atomicMinF = [](float* addr, float val) {
        int* ia = (int*)addr;
        int old = *ia, assumed;
        while (val < __int_as_float(old)) {
            assumed = old;
            old = atomicCAS(ia, assumed, __float_as_int(val));
            if (assumed == old) break;
        }
    };
    auto atomicMaxF = [](float* addr, float val) {
        int* ia = (int*)addr;
        int old = *ia, assumed;
        while (val > __int_as_float(old)) {
            assumed = old;
            old = atomicCAS(ia, assumed, __float_as_int(val));
            if (assumed == old) break;
        }
    };
    atomicMinF(&s_min_x, lminx);
    atomicMaxF(&s_max_x, lmaxx);
    atomicMinF(&s_min_y, lminy);
    atomicMaxF(&s_max_y, lmaxy);
    atomicMaxF(&s_max_ov, lmov);
    __syncthreads();

    float min_x = s_min_x, min_y = s_min_y;
    float s_meas = fmaxf(s_max_x - s_min_x, s_max_y - s_min_y);
    int out_off = rid * n;
    for (int i = tid; i < n; i += THREADS) {
        out_x[out_off + i] = sx[i] - min_x;
        out_y[out_off + i] = sy[i] - min_y;
        out_th[out_off + i] = sth[i];
    }
    if (tid == 0) {
        out_s[rid] = s_meas;
        out_ov[rid] = s_max_ov;
        out_mode[rid] = s_init_mode;
        out_a0[rid] = s_a0;
    }
}

int main(int argc, char** argv) {
    int batch_mode = 0;
    const char* in_path = nullptr;
    const char* out_path = nullptr;
    if (argc >= 4 && strcmp(argv[1], "--batch") == 0) {
        batch_mode = 1;
        in_path = argv[2];
        out_path = argv[3];
    } else if (argc >= 3) {
        in_path = argv[1];
        out_path = argv[2];
    } else {
        fprintf(stderr, "usage: %s [--batch] <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    // MANDATORY GPU 0 (RTX 5060 Ti) HARDWARE GUARD — NEVER touch GPU 1 (RTX 3060)!
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "ABORT: cudaSetDevice(0) failed: %s\n", cudaGetErrorString(err));
        return 2;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (strstr(prop.name, "5060") == NULL) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060 Ti!\n", prop.name);
        return 2;
    }

    FILE* fin = fopen(in_path, "rb");
    if (!fin) { perror("fopen in"); return 1; }
    int32_t n = 0, n_seeds = 1, reps_per_seed = 0, n_reps = 0, n_out = 0;
    float s0 = 0.0f;
    uint32_t seed = 0;
    if (batch_mode) {
        if (fread(&n, 4, 1, fin) != 1 || fread(&n_seeds, 4, 1, fin) != 1 ||
            fread(&reps_per_seed, 4, 1, fin) != 1 || fread(&n_out, 4, 1, fin) != 1 ||
            fread(&s0, 4, 1, fin) != 1 || fread(&seed, 4, 1, fin) != 1) {
            fprintf(stderr, "bad batch header\n"); fclose(fin); return 1;
        }
        if (n_seeds <= 0 || reps_per_seed <= 0) {
            fprintf(stderr, "invalid n_seeds=%d reps_per_seed=%d\n", n_seeds, reps_per_seed);
            fclose(fin); return 1;
        }
        n_reps = n_seeds * reps_per_seed;
    } else {
        if (fread(&n, 4, 1, fin) != 1 || fread(&n_reps, 4, 1, fin) != 1 ||
            fread(&n_out, 4, 1, fin) != 1 || fread(&s0, 4, 1, fin) != 1 ||
            fread(&seed, 4, 1, fin) != 1) {
            fprintf(stderr, "bad header\n"); fclose(fin); return 1;
        }
        n_seeds = 1;
        reps_per_seed = n_reps;
    }
    if (n <= 0 || n > MAX_N || n_reps <= 0 || n_reps > 1024) {
        fprintf(stderr, "invalid n=%d or reps=%d\n", n, n_reps); fclose(fin); return 1;
    }
    size_t total_in = (size_t)n_seeds * (size_t)n;
    std::vector<float> hx(total_in), hy(total_in), hth(total_in);
    for (size_t i = 0; i < total_in; ++i) {
        if (fread(&hx[i], 4, 1, fin) != 1 || fread(&hy[i], 4, 1, fin) != 1 || fread(&hth[i], 4, 1, fin) != 1) {
            fprintf(stderr, "short input\n"); fclose(fin); return 1;
        }
    }
    fclose(fin);

    float *dx, *dy, *dth, *dout_x, *dout_y, *dout_th, *dout_s, *dout_ov, *dout_a0;
    int *dout_mode;
    RepState* dreps;
    cudaMalloc(&dx, total_in * sizeof(float));
    cudaMalloc(&dy, total_in * sizeof(float));
    cudaMalloc(&dth, total_in * sizeof(float));
    cudaMalloc(&dreps, (size_t)n_reps * sizeof(RepState));
    cudaMalloc(&dout_x, (size_t)n_reps * n * sizeof(float));
    cudaMalloc(&dout_y, (size_t)n_reps * n * sizeof(float));
    cudaMalloc(&dout_th, (size_t)n_reps * n * sizeof(float));
    cudaMalloc(&dout_s, n_reps * sizeof(float));
    cudaMalloc(&dout_ov, n_reps * sizeof(float));
    cudaMalloc(&dout_mode, n_reps * sizeof(int));
    cudaMalloc(&dout_a0, n_reps * sizeof(float));

    cudaMemcpy(dx, hx.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dth, hth.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);

    gpu_fq_alm_kernel<<<n_reps, THREADS>>>(
        n, n_reps, batch_mode, n_seeds, reps_per_seed, s0, seed, dx, dy, dth, dreps,
        dout_x, dout_y, dout_th, dout_s, dout_ov, dout_mode, dout_a0
    );
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(err));
        return 3;
    }

    std::vector<float> ox((size_t)n_reps * n), oy((size_t)n_reps * n), oth((size_t)n_reps * n);
    std::vector<float> os(n_reps), oov(n_reps), oa0(n_reps);
    std::vector<int> om(n_reps);
    cudaMemcpy(ox.data(), dout_x, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oy.data(), dout_y, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oth.data(), dout_th, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(os.data(), dout_s, n_reps * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oov.data(), dout_ov, n_reps * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(om.data(), dout_mode, n_reps * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(oa0.data(), dout_a0, n_reps * sizeof(float), cudaMemcpyDeviceToHost);

    // Filter finite survivors (raised ceiling to s0 + 1.5f so large n=900..1000 survive!)
    int n_groups = batch_mode ? n_seeds : 3;
    std::vector<std::vector<int>> by_grp(n_groups);
    for (int r = 0; r < n_reps; ++r) {
        if (std::isfinite(os[r]) && std::isfinite(oov[r]) && os[r] > 0.5f && os[r] < s0 + 1.5f) {
            int g = (om[r] >= 0 && om[r] < n_groups) ? om[r] : 0;
            by_grp[g].push_back(r);
        }
    }
    auto cmp = [&](int a, int b) {
        bool fa = oov[a] > 0.015f;
        bool fb = oov[b] > 0.015f;
        if (fa != fb) return !fa;
        return (os[a] + 2.0f * oov[a]) < (os[b] + 2.0f * oov[b]);
    };
    for (int g = 0; g < n_groups; ++g) std::sort(by_grp[g].begin(), by_grp[g].end(), cmp);
    std::vector<int> order;
    if (batch_mode) {
        // Max 2 best per seed first (ordered by best seed quality at each round-robin slot)
        std::vector<int> g_ord;
        for (int g = 0; g < n_groups; ++g) {
            if (!by_grp[g].empty()) g_ord.push_back(g);
        }
        std::sort(g_ord.begin(), g_ord.end(), [&](int a, int b) { return cmp(by_grp[a][0], by_grp[b][0]); });
        for (int slot = 0; slot < 2 && (int)order.size() < n_out; ++slot) {
            for (int g : g_ord) {
                if (slot < (int)by_grp[g].size() && (int)order.size() < n_out) {
                    order.push_back(by_grp[g][slot]);
                }
            }
        }
        for (int slot = 2; slot < reps_per_seed && (int)order.size() < n_out; ++slot) {
            for (int g : g_ord) {
                if (slot < (int)by_grp[g].size() && (int)order.size() < n_out) {
                    order.push_back(by_grp[g][slot]);
                }
            }
        }
    } else {
        for (int slot = 0; slot < n_out && (int)order.size() < n_out; ++slot) {
            for (int g = 0; g < n_groups && (int)order.size() < n_out; ++g) {
                if (slot < (int)by_grp[g].size()) order.push_back(by_grp[g][slot]);
            }
        }
    }
    std::sort(order.begin(), order.end(), cmp);
    int32_t kept = (int32_t)std::min((size_t)n_out, order.size());

    FILE* fout = fopen(out_path, "wb");
    if (!fout) { perror("fopen out"); return 1; }
    fwrite(&n, 4, 1, fout);
    fwrite(&kept, 4, 1, fout);
    for (int k = 0; k < kept; ++k) {
        int r = order[k];
        fwrite(&os[r], 4, 1, fout);
        fwrite(&oov[r], 4, 1, fout);
        fwrite(&om[r], 4, 1, fout);
        fwrite(&oa0[r], 4, 1, fout);
        size_t off = (size_t)r * n;
        for (int i = 0; i < n; ++i) {
            fwrite(&ox[off + i], 4, 1, fout);
            fwrite(&oy[off + i], 4, 1, fout);
            fwrite(&oth[off + i], 4, 1, fout);
        }
    }
    fclose(fout);

    cudaFree(dx); cudaFree(dy); cudaFree(dth); cudaFree(dreps);
    cudaFree(dout_x); cudaFree(dout_y); cudaFree(dout_th);
    cudaFree(dout_s); cudaFree(dout_ov); cudaFree(dout_mode); cudaFree(dout_a0);
    return 0;
}
